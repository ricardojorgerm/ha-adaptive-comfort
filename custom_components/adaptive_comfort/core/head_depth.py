"""Signed head depth: the 0.5 K grid, its limits and the one writer of a room's setting.

Signed depth is the one modulation variable of a running head: negative asks
for more than its live reading, zero sits at the reading, positive is a frozen
setpoint on the satisfied side of it (less output). Crossing zero is not an
on/off transition. ``park`` uses "margin" for a positive depth.
"""

from __future__ import annotations

from .park import MARGIN_BIN_K, MARGIN_MAX_K
from .types import MODE_HEAT, ControllerState, HeadSetting, ZoneState

DEPTH_STEP_K = MARGIN_BIN_K
DEPTH_MIN_K = -2.5
PARK_MARGIN_MAX_K = MARGIN_MAX_K
# Heating may sit one step further under: field heads still moved heat there.
DEPTH_MAX_K = PARK_MARGIN_MAX_K + DEPTH_STEP_K
# The gentle request a clearly under-conditioned room starts with.
GENTLE_DEPTH_K = -DEPTH_STEP_K


def quantize_depth(depth_k: float) -> float:
    return round(float(depth_k) / DEPTH_STEP_K) * DEPTH_STEP_K


def clamp_depth(depth_k: float, lo: float = DEPTH_MIN_K, hi: float = DEPTH_MAX_K) -> float:
    return min(max(quantize_depth(depth_k), lo), hi)


def deepest_k(mode: str) -> float:
    """Largest positive depth this mode may ask for."""
    return DEPTH_MAX_K if mode == MODE_HEAT else PARK_MARGIN_MAX_K


def set_depth(
    room: ZoneState, setting: HeadSetting, now: float | None, temp: float | None = None
) -> None:
    """Record the setting the heads are being asked for (the only writer).

    ``now`` starts the response wait; None leaves it to be adopted at the next
    tick. ``temp`` is the room reading later level moves are judged against.
    """
    depth = clamp_depth(setting.depth_k)
    room.setting = HeadSetting(depth, setting.trim_k if depth > 0.0 else 0.0)
    room.depth_changed_ts = now
    room.ref_temp = temp


def release_hold(state: ControllerState, zid: str) -> None:
    """The heads leave adaptive modulation: stopped, disabled, Manual or inexpressible."""
    room = state.zone(zid)
    room.setting = room.depth_changed_ts = room.ref_temp = room.last_setpoint = None
    room.last_less = None
    room.flat_steps = 0
    room.opening = False


def quantize_setpoint(
    value: float,
    minimum: float = 16.0,
    maximum: float = 30.0,
    step: float = 0.5,
) -> float:
    """Round to the device's temperature step, clamped to device limits."""
    step = 0.5 if step is None or step <= 0.0 else float(step)
    rounded = round(value / step) * step
    # Avoid binary float dust (e.g. 22.0000000002) before HA serialises.
    decimals = max(0, min(4, len(f"{step:.4f}".rstrip("0").split(".")[-1])))
    rounded = round(rounded, decimals)
    return min(max(rounded, minimum), maximum)
