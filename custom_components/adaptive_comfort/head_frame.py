"""Room-frame commands to head device setpoints, and back: the one translation.

Heads regulate on their internal sensor; the controller speaks signed depth.
Cool device setpoint = ``internal + depth``, heat = ``internal - depth``.
Negative depth chases and re-anchors on the live internal reading. Positive
depth is a frozen hold **per physical head** (plan A9): each head keeps its
own last commanded setpoint and a depth step moves that setpoint by Δdepth,
so a falling supply-air reading never walks the hold down and mirrors at
different internals keep their own references (20/24 °C at +1 K cool enter
at 21/25 °C). The same functions translate dispatch and annotate observed
mismatch, so frame arithmetic exists nowhere else.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

from .core.controller import quantize_setpoint
from .core.heads import HeadObservation, HeadTarget
from .core.response import ZoneLimits
from .core.types import MODE_COOL, MODE_FAN, MODE_HEAT, MODE_OFF, Command

# Chase / zero-hold device setpoint error that makes a re-send worthwhile.
REANCHOR_EPS_K = 0.5


@dataclass(frozen=True, slots=True)
class DeviceLimits:
    """What one head accepts, from its own HA attributes."""

    min_c: float = 16.0
    max_c: float = 30.0
    step_c: float = 0.5
    modes: frozenset[str] = frozenset()

    @property
    def tolerance_k(self) -> float:
        return self.step_c / 2.0

    def quantize(self, value: float) -> float:
        return quantize_setpoint(value, self.min_c, self.max_c, self.step_c)

    def saturates(self, value: float) -> bool:
        stepped = round(value / self.step_c) * self.step_c
        return not self.min_c - 1e-9 <= stepped <= self.max_c + 1e-9


def command_depth(command: Command) -> float | None:
    """Signed depth of a command (tracking-only commands chase at -delta)."""
    if command.head_depth_k is not None:
        return float(command.head_depth_k)
    if command.track_delta is not None:
        return -float(command.track_delta)
    return None


def _realize(mode: str, internal_c: float, depth_k: float) -> float:
    return internal_c + depth_k if mode == MODE_COOL else internal_c - depth_k


def translate(
    command: Command,
    obs: HeadObservation,
    frozen: HeadTarget | None,
    limits: DeviceLimits,
    fallback_sp_c: float,
) -> HeadTarget | None:
    """Device target for one head, or None when this head cannot express it.

    ``frozen`` is this head's last positive-depth target. ``fallback_sp_c``
    is the drift-translated room setpoint, used only without depth or
    without an internal reading for a chase; a hold never falls back.
    """
    mode = command.hvac_mode
    if mode == MODE_OFF:
        return HeadTarget(MODE_OFF)
    if mode == MODE_FAN:
        return HeadTarget(MODE_FAN) if MODE_FAN in limits.modes else None
    if mode not in (MODE_HEAT, MODE_COOL):
        return None
    depth = command_depth(command)
    internal = obs.internal_c
    if depth is not None and depth > 0.0:
        trim = float(command.hold_trim_k)
        if frozen is not None and frozen.frozen and frozen.mode == mode:
            # A trim shifts the frozen setpoint like a depth step, without
            # changing the depth: the hold follows the head's reading as its
            # output falls, one decided step at a time.
            step = depth - float(frozen.depth_k) + trim - frozen.trim_k
            if step == 0.0:
                return frozen
            raw = float(frozen.device_sp_c) + frozen.rounding_k
            raw += step if mode == MODE_COOL else -step
        elif internal is not None:
            raw = _realize(mode, internal, depth)
        else:
            return None
        # Carry rounding across steps. Repeatedly adding 0.5 to a rounded
        # whole degree can otherwise leave the device at that value forever.
        sp = limits.quantize(raw)
        clipped = limits.saturates(raw)
        # A clipped hold keeps the part the device could not express in its
        # carry, so stepping back starts from the intended reference rather
        # than the range edge. A fresh anchor already sits on the live
        # reading: adopt the trim as its baseline so only later trims move it.
        return HeadTarget(mode, sp, depth, clipped, raw - sp, trim)
    elif depth is not None and internal is not None:
        return _live_target(mode, internal, depth, limits)
    else:
        depth, raw = None, fallback_sp_c
    return HeadTarget(mode, limits.quantize(raw), depth, limits.saturates(raw))


def _live_target(mode: str, internal: float, depth: float, limits: DeviceLimits) -> HeadTarget:
    """Quantize a chase without rounding it onto (or past) the live internal.

    A gentle 0.5 K chase on a 1 K device step would otherwise round to a
    neutral setpoint half the time (no demand at all). Step once more toward
    demand when the nearest step is not on the demand side; device limits
    still clamp.
    """
    raw = _realize(mode, internal, depth)
    sp = limits.quantize(raw)
    demand_side = sp < internal - 1e-9 if mode == MODE_COOL else sp > internal + 1e-9
    if depth < 0.0 and not demand_side:
        raw = sp - limits.step_c if mode == MODE_COOL else sp + limits.step_c
        sp = limits.quantize(raw)
    return HeadTarget(mode, sp, depth, limits.saturates(raw))


def annotate(
    obs: HeadObservation, target: HeadTarget | None, limits: DeviceLimits
) -> HeadObservation:
    """Per-head frame error against the head's current target."""
    achieved = None
    if (
        obs.available
        and obs.selected_mode in (MODE_HEAT, MODE_COOL)
        and obs.internal_c is not None
        and obs.device_sp_c is not None
    ):
        achieved = round(
            obs.device_sp_c - obs.internal_c
            if obs.selected_mode == MODE_COOL
            else obs.internal_c - obs.device_sp_c,
            3,
        )
    directed = target is not None and target.direction is not None
    reanchor = (
        directed
        and not target.frozen
        and target.depth_k is not None
        and obs.internal_c is not None
        and obs.device_sp_c is not None
        and _reanchor_error(obs, target.mode, target.depth_k, limits)
    )
    return replace(
        obs,
        achieved_depth_k=achieved,
        saturated=directed and target.saturated,
        reanchor_due=reanchor,
    )


def _reanchor_error(obs: HeadObservation, mode: str, depth: float, limits: DeviceLimits) -> bool:
    """Has the live chase drifted a re-send's worth from the device setpoint?

    On a device coarser than ``REANCHOR_EPS_K`` a reading wobbling across a
    rounding boundary flips the quantized ideal by a whole step every tick;
    judge the unquantized ideal against a step plus margin there instead.
    """
    if limits.step_c <= REANCHOR_EPS_K + 1e-9:
        ideal = _live_target(mode, obs.internal_c, depth, limits).device_sp_c
        return abs(obs.device_sp_c - ideal) >= REANCHOR_EPS_K
    raw = _realize(mode, obs.internal_c, depth)
    return abs(obs.device_sp_c - raw) >= limits.step_c + REANCHOR_EPS_K / 2.0


def attainable_depth(
    obs: HeadObservation, limits: DeviceLimits, direction: str | None
) -> ZoneLimits:
    """Feasible depth relative to the live head, conservative across undecided modes."""
    internal = obs.internal_c
    if internal is None:
        return ZoneLimits(0.0, 0.0)
    up = max(0.0, limits.max_c - internal)
    down = max(0.0, internal - limits.min_c)
    if direction == MODE_HEAT:
        return ZoneLimits(up, down)
    if direction == MODE_COOL:
        return ZoneLimits(down, up)
    return ZoneLimits(min(up, down), min(up, down))
