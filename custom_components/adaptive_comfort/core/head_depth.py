"""Signed head depth plus distinct chase-floor and kept-loaded session clocks.

Signed depth is the one modulation variable of a running head: negative
chases (active demand), zero holds at the live internal reading, positive
is a reduced-output (frozen) hold. Crossing zero is **not** an on/off
transition and never ends a session by itself.

``ZoneState.parked_since`` (legacy name) marks a *kept-loaded* session: a head
nobody wants on that stays running (anchor, pack, probe, run-out, sibling
exploit). It starts and ends explicitly (``_start_hold`` in the controller,
:meth:`HeadDepth.end_session`, :func:`release_hold`), whatever the sign.

The setting (``types.HeadSetting``: depth plus a hold's trim) has one writer:
:meth:`HeadDepth.sync`, :func:`release_hold` or, on restore,
:func:`restore_depths`. "Park margin" is only a view of a positive depth.
Chase floor (``track_delta``), hold_ref (room reading at the last applied
change), and probe / abort clocks stay separate.
"""

from __future__ import annotations

from collections.abc import Mapping

from .park import MARGIN_BIN_K, MARGIN_MAX_K, MARGIN_MIN_K
from .types import ControllerState, HeadSetting, ZoneSnapshot

PARK_MARGIN_K = MARGIN_MIN_K
PARK_MARGIN_MAX_K = MARGIN_MAX_K
PARK_MARGIN_STEP_K = MARGIN_BIN_K

TRACK_DELTA_MIN_K = 0.5
TRACK_DELTA_MAX_K = 2.5
TRACK_DELTA_DEFAULT_K = 0.5

DEPTH_STEP_K = PARK_MARGIN_STEP_K
# One additional heating step is reserved for observed excessive warming.
# Preserve it in live depth, saved state and response bins, never as an entry hint.
DEPTH_MAX_K = PARK_MARGIN_MAX_K + DEPTH_STEP_K
DEPTH_MIN_K = -TRACK_DELTA_MAX_K
# Shallowest positive hold: one grid step. Learned or supported +0.5 K holds
# are kept; PARK_MARGIN_K (1 K) is only the unlearned initial estimate.
HOLD_MIN_K = DEPTH_STEP_K


class HeadDepth:
    """One room's setting and hold session; the only writer of ``ZoneState.setting``."""

    def __init__(self, state: ControllerState, zid: str) -> None:
        self.zone = state.zone(zid)

    @property
    def current(self) -> float | None:
        return self.zone.head_depth_k

    @property
    def trim_k(self) -> float:
        return 0.0 if self.zone.setting is None else self.zone.setting.trim_k

    @property
    def chase_floor(self) -> float:
        chase = self.zone.track_delta
        chase = TRACK_DELTA_DEFAULT_K if chase is None else float(chase)
        return -quantize_depth(min(max(chase, TRACK_DELTA_MIN_K), TRACK_DELTA_MAX_K))

    @property
    def hold_since(self) -> float | None:
        return self.zone.parked_since

    @property
    def hold_ref(self) -> float | None:
        return self.zone.park_ref

    def sync(self, depth_k: float, *, trim_k: float | None = None) -> float:
        """Set the signed depth (and trim; None keeps it) and the chase floor.

        Sessions are untouched: a kept-loaded head may step through zero into
        a gentle chase and back without ending (or starting) its session. A
        trim exists only on a positive hold, so leaving one drops it.
        """
        depth = clamp_depth(depth_k)
        zone = self.zone
        if depth > 0.0:
            zone.setting = HeadSetting(depth, self.trim_k if trim_k is None else trim_k)
            zone.track_delta = max(
                TRACK_DELTA_DEFAULT_K if zone.track_delta is None else zone.track_delta,
                TRACK_DELTA_MIN_K,
            )
        else:
            zone.setting = HeadSetting(depth)
            zone.track_delta = abs(depth) if depth < 0.0 else TRACK_DELTA_MIN_K
        return depth

    def end_session(self, snapshot: ZoneSnapshot | None = None, now: float = 0.0) -> None:
        """End the kept-loaded session (probe bookkeeping) but keep the setting.

        A held head that is wanted again continues from its live depth; the
        demand path modulates it from there instead of jumping.
        """
        self._charge_probe(snapshot, now)
        self.zone.parked_since = None

    def _charge_probe(self, snapshot: ZoneSnapshot | None, now: float) -> None:
        zone = self.zone
        entry_samples, zone.park_probe_entry = zone.park_probe_entry, None
        if entry_samples is None:
            return
        if snapshot is not None and snapshot.park_samples > entry_samples:
            zone.last_park_probe, zone.last_park_abort = now, None
        else:
            zone.last_park_probe, zone.last_park_abort = None, now

    def clear_hold(self, snapshot: ZoneSnapshot | None = None, now: float = 0.0) -> None:
        """Drop the session and the setting itself (the head is being released)."""
        self.end_session(snapshot, now)
        self.zone.park_ref = None
        self.zone.setting = None
        self.zone.depth_changed_ts = None


def quantize_depth(depth_k: float) -> float:
    return round(float(depth_k) / DEPTH_STEP_K) * DEPTH_STEP_K


def clamp_depth(depth_k: float, lo: float | None = None, hi: float | None = None) -> float:
    stepped = quantize_depth(depth_k)
    lo_b = DEPTH_MIN_K if lo is None else float(lo)
    hi_b = DEPTH_MAX_K if hi is None else float(hi)
    if lo_b > hi_b:
        lo_b, hi_b = hi_b, lo_b
    return min(max(stepped, lo_b), hi_b)


def release_hold(
    state: ControllerState, zid: str, now: float, zone: ZoneSnapshot | None = None
) -> None:
    """End one zone's hold session (charging probe / abort clocks) and drop depth.

    The public cleanup for adapter lifecycle edges (Manual, zone disable,
    a hold the device cannot express).
    """
    HeadDepth(state, zid).clear_hold(zone, now)


def restore_depths(
    state: ControllerState, depths: Mapping[str, float], margins: Mapping[str, float]
) -> None:
    """Restore each room's setting from the stored depth and hold-margin maps.

    Older saves carried a margin without depth (pre signed depth), a margin
    beside a negative depth (session timestamp lost), or off-grid depths.
    Depth wins when present; a lone margin becomes the depth only inside a
    live hold session (otherwise it is an orphan and is dropped). Chase
    floor, probe and abort clocks are left alone except that a negative
    depth is its own chase floor.
    """
    for zid in margins.keys() | depths.keys():
        zone = state.zone(str(zid))
        raw = depths.get(zid)
        if raw is None and zone.parked_since is not None:
            raw = margins.get(zid)
        if raw is None:
            continue
        depth = clamp_depth(float(raw))
        zone.setting = HeadSetting(depth)
        if depth < 0.0:
            zone.track_delta = abs(depth)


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
