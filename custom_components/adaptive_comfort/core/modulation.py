"""Responsive signed-depth modulation: the one path that moves a running head.

Demand, kept-loaded holds (anchor, pack, probe, run-out), helpers and
overshoot walks all move one 0.5 K step at a time, only after the equipment
had time to respond to the last *issued* change and only on room evidence
that arrived since. Demand steps toward more output while recovery is
credibly inadequate and tapers on approach; holds ease (through zero into a
gentle chase when the head must stay loaded) while output is credibly
insufficient and deepen while it is credibly excessive. A learned depth is
only the initial estimate. ``_apply_step`` alone commits a step.
"""

from __future__ import annotations

from dataclasses import dataclass

from . import comfort, regime
from .band_edges import _far_edge_slack_k, _known, _sign
from .head_depth import (
    DEPTH_MAX_K,
    DEPTH_STEP_K,
    PARK_MARGIN_MAX_K,
    HeadDepth,
    clamp_depth,
)
from .hold_limits import _compressing_hold_k, _depth_saturated, _extraction_none_at_depth
from .room_evidence import TREND_MIN_SPAN_S
from .tick_context import _Plan
from .types import (
    MODE_COOL,
    MODE_HEAT,
    ControllerState,
    HeadSetting,
    SeekProbe,
    ZoneSnapshot,
    ZoneState,
)

# Helper walk: 0 → 0.5 → 1.0 → 1.5 … one step per response wait. Stop
# deepening when the room is stable; deepen when it credibly heads for the
# far edge (or arrives fast), but only while the next step still looks like
# compression. Prefer lingering in-band over peeling off.
HELPER_EDGE_FAST_S = 45.0 * 60.0


def _helper_too_fast_to_edge(
    zone: ZoneSnapshot,
    lo: float,
    hi: float,
    mode: str,
    toward_k_h: float | None,
) -> bool:
    """The far edge arrives within ``HELPER_EDGE_FAST_S`` (trusted forecast or trend)."""
    slack = _far_edge_slack_k(zone, lo, hi, mode)
    if slack is None:
        return False
    if zone.pred_60m is not None and comfort.forecast_trusted(zone):
        if mode == MODE_COOL and zone.pred_60m <= lo + 0.2:
            return True
        if mode == MODE_HEAT and zone.pred_60m >= hi - 0.2:
            return True
    if toward_k_h is None or toward_k_h <= DRIFT_TOL_K_H:
        return False
    return slack / toward_k_h * 3600.0 < HELPER_EDGE_FAST_S


def _helper_still_compressing(zone: ZoneSnapshot, depth_k: float) -> bool:
    if depth_k <= 0.0:
        return True
    if zone.park_current_is_fan_type is True:
        return False
    return not _extraction_none_at_depth(zone, depth_k)


def _helper_walk_depth(
    state: ControllerState,
    zone: ZoneSnapshot,
    lo: float,
    hi: float,
    mode: str,
    now: float,
    *,
    max_depth_k: float | None = None,
    adapt: bool = True,
) -> float:
    """0, then +0.5 K per response wait while useful; hold when stable.

    First command is zero-hold (SP = live reading). After the response wait
    the helper enters a +0.5 K hold. Further steps only when the room
    credibly heads for the far edge (or arrives too fast) and the next bin
    should still compress. Stable in-band helpers stay put so the pack can
    linger. Tevap-loading helpers pass ``max_depth_k=TEVAP_HOLD_MAX_K`` so
    they never chase and never walk past one hold step. ``adapt=False`` (a
    same-sample callback) holds the current step.
    """
    zid = zone.zone_id
    cap = _compressing_hold_k(zone)
    if max_depth_k is not None:
        cap = min(cap, max(0.0, float(max_depth_k)))
    current = state.zone(zid).head_depth_k
    if current is not None and max_depth_k is not None:
        current = min(max(current, 0.0), cap)
    if current is None:
        return 0.0
    resp = _response(state, zone, mode, now)
    if not adapt or not resp.paced:
        return current
    toward = None if resp.rate_k_h is None else -resp.rate_k_h
    too_fast = _helper_too_fast_to_edge(zone, lo, hi, mode, toward)
    slack = _far_edge_slack_k(zone, lo, hi, mode)
    heading = (
        toward is not None
        and toward - resp.sigma_k_h > DRIFT_TOL_K_H
        and slack is not None
        and slack < toward * HOLD_HORIZON_H
    )
    cap = _warming_ceiling_k(zone, mode, current, cap, hi, resp)
    nxt = min(current + DEPTH_STEP_K, cap)
    if not _helper_still_compressing(zone, current) and current > 0.0:
        return max(current - DEPTH_STEP_K, 0.0)
    if current < DEPTH_STEP_K - 1e-9 and _helper_still_compressing(zone, DEPTH_STEP_K):
        return min(DEPTH_STEP_K, cap)
    if (heading or too_fast) and nxt > current and _helper_still_compressing(zone, nxt):
        return nxt
    return current


# Response wait after an issued change: measured delivery delay plus the
# span a trend needs, bounded; this fallback without a learned delay.
RESPONSE_WAIT_DEFAULT_S = 480.0
RESPONSE_WAIT_MIN_S = 240.0
RESPONSE_WAIT_MAX_S = 900.0
# Evidence is read from this long after the change (output still moving).
RESPONSE_DEAD_DEFAULT_S = 180.0
RESPONSE_DEAD_MAX_S = 600.0
# Demand: close the error within RECOVERY_H, at no less than this rate.
DEMAND_DEAD_K = 0.1
MIN_RECOVERY_K_H = 0.4
RECOVERY_H = 0.75
# Hold: act when the trend credibly leaves the band within the horizon.
HOLD_HORIZON_H = 0.75
HOLD_EDGE_MARGIN_K = 0.1
DRIFT_TOL_K_H = 0.15
# Level-only fallback (no trend): a net move this large since the change.
LEVEL_MIN_K = 0.2
# Bounded path: after this many waits the point estimate alone may act.
PERSISTENT_WAITS = 3.0
# "Seek lower" probe of a steady hold (see ``_seek_lower``).
SEEK_BACKOFF_S = 3 * 3600.0  # rest after the hold had to give output back
SEEK_CUTOFF_S = 24 * 3600.0  # how long a point that stopped the compressor is avoided
SEEK_CUTOFF_MARGIN_K = DEPTH_STEP_K / 2.0  # head readings wobble by a tenth or two
SEEK_HEADROOM_K = 0.3  # room must sit this far inside its need edge
SEEK_DRAW_MARGIN = 1.1  # within 10 % of the owner's minimum draw: nothing to gain
SEEK_TRIM_MAX_K = 8.0  # total frozen-setpoint shift one hold may accumulate
SEEK_SEEN_GAP_S = 150.0  # a hold unseen this long restarts its probe clock
SEEK_PENDING_MAX_S = 2 * 3600.0  # a probe with no verdict by then lapses


def _response_dead_s(zone: ZoneSnapshot) -> float:
    if zone.response_delay_s is None:
        return RESPONSE_DEAD_DEFAULT_S
    return min(max(float(zone.response_delay_s), 60.0), RESPONSE_DEAD_MAX_S)


def _response_wait_s(zone: ZoneSnapshot) -> float:
    if zone.response_delay_s is None:
        return RESPONSE_WAIT_DEFAULT_S
    wait = _response_dead_s(zone) + TREND_MIN_SPAN_S
    return min(max(wait, RESPONSE_WAIT_MIN_S), RESPONSE_WAIT_MAX_S)


@dataclass(frozen=True)
class _Response:
    """Room response since the last issued depth change (normalized: + = need-ward)."""

    rate_k_h: float | None
    sigma_k_h: float
    source: str  # trend | level | none | adopting
    elapsed_s: float
    wait_s: float

    @property
    def paced(self) -> bool:
        return self.source not in ("adopting", "await_report") and self.elapsed_s >= self.wait_s

    @property
    def persistent(self) -> bool:
        return self.paced and self.elapsed_s >= PERSISTENT_WAITS * self.wait_s


def _response(state: ControllerState, zone: ZoneSnapshot, mode: str, now: float) -> _Response:
    """Trend of reports since the change (after the response delay), else net level move."""
    zid = zone.zone_id
    wait = _response_wait_s(zone)
    changed = state.zone(zid).depth_changed_ts
    if changed is None or zone.temp is None or mode not in (MODE_HEAT, MODE_COOL):
        return _Response(None, 0.0, "adopting", 0.0, wait)
    elapsed = max(0.0, now - changed)
    sign = _sign(mode)
    if zone.evidence is not None:
        ev = zone.evidence
        if ev.latest_ts is None or ev.latest_ts <= changed or ev.suspect is not None:
            return _Response(None, 0.0, "await_report", elapsed, wait)
        trend = ev.trend(since=changed + _response_dead_s(zone), now=now)
        if trend is not None:
            return _Response(sign * trend.slope_k_h, trend.sigma_k_h, "trend", elapsed, wait)
    ref = state.zone(zid).park_ref
    # Level differences cannot straddle a switch to a differently biased sensor.
    switched = zone.evidence.switched_ts if zone.evidence is not None else None
    if ref is not None and elapsed >= wait and (switched is None or switched <= changed):
        moved = sign * (zone.temp - ref)
        if abs(moved) >= LEVEL_MIN_K - 1e-9:
            hours = elapsed / 3600.0
            return _Response(moved / hours, 0.5 * LEVEL_MIN_K / hours, "level", elapsed, wait)
    return _Response(None, 0.0, "none", elapsed, wait)


@dataclass(frozen=True)
class _Step:
    """One modulation decision: the depth to apply and why."""

    depth: float
    action: str  # wait | steady | more | less | at_floor | at_ceiling | adopt
    reason: str
    trim_k: float | None = None  # a hold's trim to set with it; None keeps it

    def changed_from(self, depth: float) -> bool:
        return abs(self.depth - depth) > 1e-9


def _more(depth: float, floor: float, reason: str) -> _Step:
    if depth <= floor + 1e-9:
        return _Step(depth, "at_floor", reason)
    return _Step(clamp_depth(max(depth - DEPTH_STEP_K, floor)), "more", reason)


def _less(depth: float, ceiling: float, reason: str) -> _Step:
    if depth >= ceiling - 1e-9:
        return _Step(depth, "at_ceiling", reason)
    return _Step(clamp_depth(min(depth + DEPTH_STEP_K, ceiling)), "less", reason)


def _demand_step(
    zone: ZoneSnapshot,
    mode: str,
    depth: float,
    goal: float,
    *,
    floor: float,
    ceiling: float,
    resp: _Response,
) -> _Step:
    """Demand toward ``goal``: step up only on inadequate recovery, taper on approach."""
    if resp.source == "adopting":
        return _Step(depth, "adopt", "await_evidence")
    if not resp.paced:
        return _Step(depth, "wait", "response_wait")
    if zone.temp is None:
        return _Step(depth, "steady", "no_reading")
    err = _sign(mode) * (zone.temp - goal)
    rate = resp.rate_k_h
    if err > DEMAND_DEAD_K:
        if rate is None:
            if resp.persistent:
                return _more(depth, floor, "persistent_need")
            return _Step(depth, "steady", "no_evidence")
        required = max(MIN_RECOVERY_K_H, err / RECOVERY_H)
        closing = -rate
        if closing + resp.sigma_k_h < required or (resp.persistent and closing < required):
            return _more(depth, floor, "recovery_inadequate")
        if closing > 0.0 and err / closing * 3600.0 <= resp.wait_s:
            return _less(depth, ceiling, "approaching_goal")
        return _Step(depth, "steady", "recovering")
    if err < -DEMAND_DEAD_K:
        if rate is None or rate <= 0.0:
            return _less(depth, ceiling, "past_goal")
        return _Step(depth, "steady", "returning")
    if rate is not None and -rate - resp.sigma_k_h > DRIFT_TOL_K_H:
        return _less(depth, ceiling, "at_goal")
    return _Step(depth, "steady", "at_goal")


def _excessive_output(u: float, far: float, resp: _Response) -> bool:
    """Measured movement toward the far edge, in need-positive coordinates."""
    rate = resp.rate_k_h
    if rate is None:
        return False
    credible = rate + resp.sigma_k_h < -DRIFT_TOL_K_H or (rate < -DRIFT_TOL_K_H and resp.persistent)
    return (credible and u + rate * HOLD_HORIZON_H < far) or (
        u < far and rate + resp.sigma_k_h < 0.0
    )


def _warming_ceiling_k(
    zone: ZoneSnapshot,
    mode: str,
    depth: float,
    ceiling: float,
    hi: float,
    resp: _Response,
    *,
    solo_idle: bool = False,
) -> float:
    """Allow one extra heating step only from a useful hold at the ordinary limit."""
    fan = zone.park_fan_type_min_margin_k
    if (
        mode == MODE_HEAT
        and depth == PARK_MARGIN_MAX_K
        and ceiling >= PARK_MARGIN_MAX_K
        and not solo_idle
        and resp.paced
        and zone.temp is not None
        and _excessive_output(-zone.temp, -hi + HOLD_EDGE_MARGIN_K, resp)
        and (fan is None or fan > DEPTH_MAX_K)
        and not _depth_saturated(zone)
        and not _extraction_none_at_depth(zone, depth)
        and not _extraction_none_at_depth(zone, DEPTH_MAX_K)
    ):
        return DEPTH_MAX_K
    return ceiling


def _hold_step(
    zone: ZoneSnapshot,
    mode: str,
    depth: float,
    lo: float,
    hi: float,
    *,
    floor: float,
    ceiling: float,
    resp: _Response,
    solo_idle: bool = False,
) -> _Step:
    """Keep the room inside the band: ease on credible shortfall, deepen on excess.

    ``solo_idle``: the head is alone on the plant and the settled electrical
    side shows no compression, so a need-ward trend alone (point estimate)
    is credible that it is not delivering. A sibling's compression proves
    nothing about this head, so shared holds need the room trend.
    """
    if resp.source == "adopting":
        return _Step(depth, "adopt", "await_evidence")
    if not resp.paced:
        return _Step(depth, "wait", "response_wait")
    if zone.temp is None:
        return _Step(depth, "steady", "no_reading")
    sign = _sign(mode)
    u = sign * zone.temp
    need = sign * (hi if mode == MODE_COOL else lo) - HOLD_EDGE_MARGIN_K
    far = sign * (lo if mode == MODE_COOL else hi) + HOLD_EDGE_MARGIN_K
    rate = resp.rate_k_h
    if rate is None:
        if resp.persistent and u > need:
            return _more(depth, floor, "persistent_need")
        if resp.persistent and u < far:
            return _less(depth, ceiling, "persistent_excess")
        return _Step(depth, "steady", "no_evidence")
    proj = u + rate * HOLD_HORIZON_H
    need_credible = rate - resp.sigma_k_h > DRIFT_TOL_K_H or (
        rate > DRIFT_TOL_K_H and (solo_idle or resp.persistent)
    )
    if (need_credible and proj > need) or (u > need and rate - resp.sigma_k_h > 0.0):
        return _more(depth, floor, "no_delivery" if solo_idle else "output_insufficient")
    if _excessive_output(u, far, resp):
        ceiling = _warming_ceiling_k(zone, mode, depth, ceiling, hi, resp, solo_idle=solo_idle)
        return _less(depth, ceiling, "output_excessive")
    return _Step(depth, "steady", "equilibrium")


def _seek_lower(
    plan: _Plan,
    state: ControllerState,
    zone: ZoneSnapshot,
    mode: str,
    step: _Step,
    lo: float,
    hi: float,
    *,
    floor: float,
    ceiling: float,
    resp: _Response,
    solo_idle: bool,
) -> _Step:
    """Probe a steady hold for less output; returns the step to apply.

    A heavy room holds its temperature at almost any output, so "steady" does
    not mean the compressor is at its lowest useful speed. After a long
    steady wait (``resp.persistent``) with the compressor proven running,
    give up one half step: follow the head's own reading when it has moved
    toward the frozen setpoint (a trim), else deepen within the
    ceiling. Never below the owner's minimum draw, never while the room is
    near its need edge. If the compressor stops after a probe while this
    head is alone, that step is undone at once and the probe rests. The gap
    between reading and setpoint that stopped it is the head's own cutoff:
    it is not approached again for ``SEEK_CUTOFF_S``, because a restart
    costs more than a slightly slower compressor saves.
    """
    zid = zone.zone_id
    now = plan.ctx.now
    room = state.zone(zid)
    depth = step.depth
    trim = HeadDepth(state, zid).trim_k
    # The probe clock starts when this hold is first seen: a demand-to-hold
    # change keeps the depth and response clock, which must not count.
    if room.seek_seen_ts is None or now - room.seek_seen_ts > SEEK_SEEN_GAP_S:
        room.seek_hold_ts = now
    room.seek_seen_ts = now
    if step.action == "more":
        room.seek_backoff_ts = now
        room.seek = None
        return step
    if room.seek is not None:
        live = 0.0 if room.setting is None else room.setting.offset_k
        if not 0.0 < live - room.seek.before.offset_k <= DEPTH_STEP_K + 1e-9:
            room.seek = None  # another step moved the hold: not ours to undo
    if room.seek is not None and solo_idle:
        # The probe stopped the compressor: restore exactly what it changed.
        before, gap = room.seek.before, room.seek.gap_k
        # An unknown gap avoids every probe.
        room.seek_cutoff = (mode, now, float("-inf") if gap is None else gap)
        room.seek = None
        room.seek_backoff_ts = now
        return _Step(before.depth_k, "more", "seek_stopped_compressor", before.trim_k)
    if zid in state.shed or (room.seek is not None and now - room.seek.ts > SEEK_PENDING_MAX_S):
        room.seek = None  # shed, or no verdict in time: the probe lapses
    wait = resp.wait_s
    started = max(room.seek_hold_ts, _known(room.depth_changed_ts, now))
    if (
        step.reason != "equilibrium"
        or mode not in (MODE_HEAT, MODE_COOL)
        or depth <= 0.0
        or not resp.persistent
        or now - started < PERSISTENT_WAITS * wait
        or resp.rate_k_h is None
        or zone.temp is None
        or zid in state.shed
        or (room.seek_backoff_ts is not None and now - room.seek_backoff_ts < SEEK_BACKOFF_S)
    ):
        return step
    snap = plan.ctx.snap
    ev = snap.electrical
    if ev is None or not ev.qualified or ev.compressing is not True or ev.settled_above is not True:
        return step
    # Every configured head must report and have taken the last step: a lost
    # or deaf mirror could be the one the next step would stop.
    if not zone.heads or not all(h.available and not h.delivery_failed for h in zone.heads):
        return step
    room.seek = None  # the last probe kept the compressor running
    draw_floor = regime.min_draw_w(
        snap.settings, mode, None if snap.t_out_synthetic else snap.t_out
    )
    if draw_floor is not None and ev.p_ac_w <= draw_floor * SEEK_DRAW_MARGIN:
        return _Step(depth, "steady", "at_minimum_draw")
    sign = _sign(mode)
    u = sign * zone.temp
    need = sign * (hi if mode == MODE_COOL else lo) - HOLD_EDGE_MARGIN_K
    rate = resp.rate_k_h
    if rate > DRIFT_TOL_K_H or u + max(rate, 0.0) * HOLD_HORIZON_H > need - SEEK_HEADROOM_K:
        return step
    if _depth_saturated(zone):
        return step
    achieved = [h.achieved_depth_k for h in zone.heads]
    known = all(a is not None for a in achieved)
    gap = max(achieved) + DEPTH_STEP_K if known else None
    cut = room.seek_cutoff
    if (
        cut is not None
        and cut[0] == mode
        and 0.0 <= now - cut[1] < SEEK_CUTOFF_S
        and (gap is None or gap >= cut[2] - SEEK_CUTOFF_MARGIN_K)
    ):
        return _Step(depth, "steady", "near_cutoff")
    probe = SeekProbe(now, HeadSetting(depth, trim), gap)
    if known and max(achieved) <= depth - DEPTH_STEP_K + 1e-9 and trim < SEEK_TRIM_MAX_K:
        room.seek = probe
        return _Step(depth, "less", "seek_lower_follow", trim + DEPTH_STEP_K)
    fan = zone.park_fan_type_min_margin_k
    if fan is not None and depth + DEPTH_STEP_K >= fan - 1e-9:
        return step  # the next step is a known no-compression shelf
    if depth < ceiling - 1e-9:
        room.seek = probe
        return _less(depth, ceiling, "seek_lower")
    return step


def _end_seek_session(room: ZoneState) -> None:
    """End a hold's probe. Its trim stays: it is part of the live setting."""
    room.seek = None
    room.seek_hold_ts = None
    room.seek_seen_ts = None


def _apply_step(
    state: ControllerState,
    zone: ZoneSnapshot,
    step: _Step,
    now: float,
    diag: dict | None = None,
    *,
    role: str,
    resp: _Response | None = None,
) -> bool:
    """Commit a decided depth; True when it changed (the caller must send it now)."""
    zid = zone.zone_id
    head = HeadDepth(state, zid)
    before, trim = head.current, head.trim_k
    depth = head.sync(step.depth, trim_k=step.trim_k)
    changed = before is None or abs(depth - before) > 1e-9
    if changed:
        head.zone.depth_changed_ts = now
        if zone.temp is not None:
            head.zone.park_ref = zone.temp
    elif abs(head.trim_k - trim) > 1e-9:
        changed = True
        head.zone.depth_changed_ts = now
    if diag is not None:
        entry = {
            "role": role,
            "depth_k": depth,
            "action": step.action,
            "reason": step.reason,
        }
        if resp is not None:
            entry["evidence"] = resp.source
            if resp.rate_k_h is not None:
                entry["need_rate_k_h"] = round(resp.rate_k_h, 2)
                entry["sigma_k_h"] = round(resp.sigma_k_h, 2)
            if not resp.paced and resp.source not in ("adopting", "await_report"):
                entry["next_s"] = round(resp.wait_s - resp.elapsed_s)
        diag.setdefault("modulation", {})[zid] = entry
    return changed


def _solo_idle(plan: _Plan, state: ControllerState, zid: str) -> bool:
    """This head alone loads the plant and the settled electrical side shows no compression.

    Attributable only while solo: a sibling's compression proves nothing
    about whether this head delivers. Debounced evidence, never a dip.
    """
    ev = plan.ctx.snap.electrical
    if ev is None or not ev.qualified or ev.settled_above is not False:
        return False
    return not any(
        z.is_on or state.zone(z.zone_id).on for z in plan.ctx.snap.zones if z.zone_id != zid
    )


def _adopt_clock(state: ControllerState, zone: ZoneSnapshot, now: float) -> None:
    """A depth without a change clock (restart, older state): re-observe before stepping."""
    zid = zone.zone_id
    if state.zone(zid).head_depth_k is not None and state.zone(zid).depth_changed_ts is None:
        state.zone(zid).depth_changed_ts = now
        if zone.temp is not None:
            state.zone(zid).park_ref = zone.temp
