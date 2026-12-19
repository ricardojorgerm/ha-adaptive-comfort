"""Signed head depth plus distinct chase-floor and kept-loaded session clocks.

Signed depth is the one modulation variable of a running head: negative
chases (active demand), zero holds at the live internal reading, positive
is a reduced-output (frozen) hold. Crossing zero is **not** an on/off
transition and never ends a session by itself.

``zone_parked_since`` (legacy name) marks a *kept-loaded* session: a head
nobody wants on that stays running (anchor, pack, probe, run-out, sibling
exploit). It starts and ends explicitly (``_start_hold`` in the controller,
:meth:`HeadDepth.end_session`, :func:`release_hold`), whatever the sign.

``zone_park_margin`` is the only redundant mirror: it exists exactly while
depth is positive and equals it (an observational view kept for entities,
diagnostics and saved state). Chase floor (``zone_track_delta``), hold_ref
(room reading at the last applied change), and probe / abort clocks stay
separate. Every write goes through :meth:`HeadDepth.sync`,
:func:`release_hold` or (on restore) :func:`canonicalize_depths`, so the
mirror cannot drift from depth.
"""

from __future__ import annotations

from .park import MARGIN_BIN_K, MARGIN_MAX_K, MARGIN_MIN_K
from .types import ControllerState, ZoneSnapshot

PARK_MARGIN_K = MARGIN_MIN_K
PARK_MARGIN_MAX_K = MARGIN_MAX_K
PARK_MARGIN_STEP_K = MARGIN_BIN_K

TRACK_DELTA_MIN_K = 0.5
TRACK_DELTA_MAX_K = 2.5
TRACK_DELTA_STEP_K = 0.5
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
    """Per-zone view over ControllerState depth / hold / probe fields."""

    def __init__(self, state: ControllerState, zid: str) -> None:
        self.state = state
        self.zid = zid

    @property
    def current(self) -> float | None:
        return self.state.zone_head_depth_k.get(self.zid)

    @property
    def chase_floor(self) -> float:
        chase = self.state.zone_track_delta.get(self.zid, TRACK_DELTA_DEFAULT_K)
        chase = min(max(float(chase), TRACK_DELTA_MIN_K), TRACK_DELTA_MAX_K)
        return -quantize_depth(chase)

    @property
    def hold_since(self) -> float | None:
        return self.state.zone_parked_since.get(self.zid)

    @property
    def hold_ref(self) -> float | None:
        return self.state.zone_park_ref.get(self.zid)

    def sync(
        self,
        depth_k: float,
        now: float,
        *,
        lo: float | None = None,
        hi: float | None = None,
        zone: ZoneSnapshot | None = None,
    ) -> float:
        """Persist signed depth and mirror the park_margin / track_delta views.

        Sessions are untouched: a kept-loaded head may step through zero into
        a gentle chase and back without ending (or starting) its session.
        ``now`` and ``zone`` are kept for call-site symmetry.
        """
        del now, zone
        depth = clamp_depth(depth_k, lo, hi)
        zid = self.zid
        state = self.state
        state.zone_head_depth_k[zid] = depth
        if depth > 0.0:
            state.zone_park_margin[zid] = depth
            state.zone_track_delta[zid] = max(
                state.zone_track_delta.get(zid, TRACK_DELTA_DEFAULT_K), TRACK_DELTA_MIN_K
            )
        else:
            state.zone_park_margin.pop(zid, None)
            state.zone_track_delta[zid] = abs(depth) if depth < 0.0 else TRACK_DELTA_MIN_K
        return depth

    def end_session(self, zone: ZoneSnapshot | None = None, now: float = 0.0) -> None:
        """End the kept-loaded session (probe bookkeeping) but keep the depth.

        A held head that is wanted again continues from its live depth; the
        demand path modulates it from there instead of jumping.
        """
        self._charge_probe(zone, now)
        self.state.zone_parked_since.pop(self.zid, None)

    def _charge_probe(self, zone: ZoneSnapshot | None, now: float) -> None:
        zid = self.zid
        state = self.state
        entry_samples = state.zone_park_probe_entry.pop(zid, None)
        if entry_samples is not None:
            if zone is not None and zone.park_samples > entry_samples:
                state.zone_last_park_probe[zid] = now
                state.zone_last_park_abort.pop(zid, None)
            else:
                state.zone_last_park_abort[zid] = now
                state.zone_last_park_probe.pop(zid, None)

    def clear_hold(self, zone: ZoneSnapshot | None = None, now: float = 0.0) -> None:
        """Drop the session and the depth itself (the head is being released)."""
        zid = self.zid
        state = self.state
        self._charge_probe(zone, now)
        state.zone_parked_since.pop(zid, None)
        state.zone_park_ref.pop(zid, None)
        state.zone_park_margin.pop(zid, None)
        state.zone_head_depth_k.pop(zid, None)
        state.zone_depth_changed_ts.pop(zid, None)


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


def canonicalize_depths(state: ControllerState) -> None:
    """Restore invariant: margin exists exactly for positive depth.

    Older saves carried a margin without depth (pre signed depth), a margin
    beside a negative depth (session timestamp lost), or off-grid depths.
    Depth wins when present; a lone margin becomes the depth only inside a
    live hold session (otherwise it is an orphan and is dropped). Chase
    floor, probe and abort clocks are left alone except that a negative
    depth is its own chase floor.
    """
    for zid in set(state.zone_park_margin) | set(state.zone_head_depth_k):
        raw = state.zone_head_depth_k.get(zid)
        if raw is None and zid in state.zone_parked_since:
            raw = state.zone_park_margin[zid]
        if raw is None:
            state.zone_park_margin.pop(zid, None)
            continue
        depth = clamp_depth(raw)
        state.zone_head_depth_k[zid] = depth
        if depth > 0.0:
            state.zone_park_margin[zid] = depth
            continue
        state.zone_park_margin.pop(zid, None)
        if depth < 0.0:
            state.zone_track_delta[zid] = abs(depth)
