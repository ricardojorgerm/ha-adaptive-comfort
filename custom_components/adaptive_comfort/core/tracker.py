"""Room level: one running head follows its room.

Leaning toward the under-conditioned edge raises output, leaning toward the
over-conditioned edge lowers it. One 0.5 K step at a time, each only after the
room had time to answer the previous one, judged on reports that arrived since.
The house level (``house``) decides who runs and what each room aims for; this
module alone decides and records how far a running head is set from its own
reading.

A head stops far below its setpoint and only starts again much higher, so the
lowest usable output is remembered as the gap between the head's *reading* and
its setpoint at which it stopped, not as a depth to return to.
"""

from __future__ import annotations

from dataclasses import dataclass
from statistics import median

from .head_depth import (
    DEPTH_MIN_K,
    DEPTH_STEP_K,
    GENTLE_DEPTH_K,
    clamp_depth,
    deepest_k,
    quantize_depth,
    quantize_setpoint,
    set_depth,
)
from .need import Need, recent, sign
from .park import depth_is_idle
from .regime import min_draw_w
from .room_evidence import TREND_MIN_SPAN_S
from .tick_context import COMMAND_SPACING_S, Context, Dispatch, spacing_elapsed
from .types import Command, HeadSetting, HouseSnapshot, ZoneSnapshot, ZoneState

RESPONSE_WAIT_DEFAULT_S = 480.0  # until a start has shown this room's delay
RESPONSE_WAIT_MIN_S = 240.0
RESPONSE_DEAD_DEFAULT_S = 180.0
RESPONSE_DEAD_MIN_S = 60.0
RESPONSE_DEAD_MAX_S = 600.0
CLEAR_SPAN_S = 120.0  # readings a movement this far above its own noise needs
CLEAR_SIGMAS = 3.0
DELAY_KEPT = 5
DELAY_WATCH_S = 3000.0  # within the report history
ANSWERED_K = 0.2  # a start has reached the sensor for certain
UNMOVED_K = 0.1  # and until this it had not
PERSISTENT_WAITS = 3.0  # after this many waits the point estimate alone may act
LEVEL_MIN_K = 0.2  # level-only fallback: a net move this large since the change

LOOK_AHEAD_H = 0.5  # about as long as the next step needs to show
AIM_TOLERANCE_K = 0.15
# One 0.1 K sensor tick can fake 0.2 K of projected movement: exceed it.
AIM_MARGIN_K = 0.3
STALL_K_H = 0.1
MIN_RECOVERY_K_H = 0.2
RECOVERY_H = 0.75

CUTOFF_MEMORY_S = 24 * 3600.0  # how long a point that stopped the compressor is avoided
CUTOFF_MARGIN_K = DEPTH_STEP_K / 2.0  # head readings wobble by a tenth or two
CUTOFF_WINDOW_S = 1200.0  # a stop this soon after a step down is blamed on it
DRAW_MARGIN = 1.1  # within 10 % of the owner's minimum draw there is nothing to gain
FLAT_STEPS_MAX = 4  # output raised this often without the reading moving at all

START_SHORT_K = 0.4  # clearly under-conditioned: start with a gentle request
START_DEPTH_K = 2.0  # otherwise well past the reading; halved each time nothing starts
TOO_FAST_K_H = 1.0  # a room falling this fast needs its head, not a fan or a trial
RATE_WINDOW_S = 1200.0
START_SETTLE_S = 180.0  # the head's fan has replaced the stagnant air at its sensor
START_RETRY_S = 7 * 86400.0
HEAD_REANCHOR_MIN_S = 60.0
HOLD_RETRY_MAX_S = 1800.0  # longest wait between retries of a failed hold send
SETPOINT_EPSILON_K = 0.25


@dataclass(frozen=True)
class Run:
    """How the house wants one room's heads to run this tick."""

    reason: str
    aim_c: float
    economy: bool = False  # cycling: the lowest output that still recovers the room
    ease: bool = False  # give output up: the room is served and another suffers


@dataclass(frozen=True)
class Plant:
    """The shared compressor as every running room sees it."""

    on: frozenset[str]
    watts: float | None = None  # qualified draw
    stopped: bool = False  # settled proof of no compression, however short
    idle: bool = False  # stopped although the heads were asked for a while
    compressing: bool | None = None
    resumed_ts: float = 0.0  # end of the last pause: no head delivered before it
    running_since: float = 0.0  # start of the present compressor run

    def solo(self, zid: str) -> bool:
        return self.on <= {zid}


# -- evidence ------------------------------------------------------------------


@dataclass(frozen=True)
class Timing:
    """How one room answers a change of output, counted from the change.

    The defaults wait in full: without a measured delay nothing says which
    readings already belong to the change.
    """

    dead_s: float = RESPONSE_DEAD_DEFAULT_S  # earlier readings are not evidence
    clear_s: float = RESPONSE_WAIT_DEFAULT_S  # a movement far above its noise may be judged
    wait_s: float = RESPONSE_WAIT_DEFAULT_S  # any movement may be judged

    @classmethod
    def of(cls, room: ZoneState, mode: str) -> Timing:
        kept = room.delay_s.get(mode)
        if not kept:
            return cls()
        dead = min(max(median(kept), RESPONSE_DEAD_MIN_S), RESPONSE_DEAD_MAX_S)
        clear = max(dead + CLEAR_SPAN_S, RESPONSE_WAIT_MIN_S)
        return cls(dead, clear, dead + TREND_MIN_SPAN_S)


def learn_delay(room: ZoneState, zone: ZoneSnapshot, plant: Plant, now: float) -> None:
    """Measure how long a real start took to reach this room's sensor.

    Read back from the reports once the room has clearly left the course it was
    on: the last one still on it. What a neighbour's head already gave the room
    is part of that course, so only its own heads' effect is timed.
    """
    if room.start_course is None:
        return
    mode, level, rate = room.start_course
    began = max(room.since or now, plant.running_since)
    if not room.on or now - began > DELAY_WATCH_S:
        room.start_course = None
        return
    if zone.evidence is None or plant.compressing is not True:
        return
    s = sign(mode)
    moved = [
        (ts, s * v - level - rate * (ts - began) / 3600.0)
        for ts, v in zone.evidence.reports
        if ts >= began
    ]
    if len(moved) < 2 or min(k for _ts, k in moved[-2:]) < ANSWERED_K:
        return
    unmoved = max((ts for ts, k in moved if k <= UNMOVED_K), default=began)
    room.delay_s[mode] = [*room.delay_s.get(mode, []), round(unmoved - began)][-DELAY_KEPT:]
    room.start_course = None


@dataclass(frozen=True)
class Response:
    """How the room moved since the last issued change (positive = conditioned)."""

    rate_k_h: float | None
    sigma_k_h: float
    source: str  # trend | level | none | adopting | await_report
    elapsed_s: float
    timing: Timing

    @property
    def ready(self) -> bool:
        """Judged as soon as the movement stands clear of its noise, else after the wait."""
        if self.source in ("adopting", "await_report"):
            return False
        clear = self.rate_k_h is not None and abs(self.rate_k_h) >= CLEAR_SIGMAS * self.sigma_k_h
        return self.elapsed_s >= (self.timing.clear_s if clear else self.timing.wait_s)

    @property
    def persistent(self) -> bool:
        return self.ready and self.elapsed_s >= PERSISTENT_WAITS * self.timing.wait_s

    @property
    def credible_k_h(self) -> float | None:
        """The rate less its own uncertainty; after long enough, the estimate itself."""
        rate = self.rate_k_h
        if rate is None:
            return 0.0 if self.persistent else None
        if self.persistent:
            return rate
        shrunk = max(0.0, abs(rate) - self.sigma_k_h)
        return shrunk if rate > 0.0 else -shrunk


def response(
    room: ZoneState, zone: ZoneSnapshot, mode: str, now: float, resumed_ts: float = 0.0
) -> Response:
    """Trend of the reports since the change (after the dead time), else the net move."""
    timing = Timing.of(room, mode)
    changed = room.depth_changed_ts
    if changed is None or zone.temp is None:
        return Response(None, 0.0, "adopting", 0.0, timing)
    changed = max(changed, resumed_ts)
    elapsed = max(0.0, now - changed)
    s = sign(mode)
    ev = zone.evidence
    if ev is not None:
        if ev.latest_ts is None or ev.latest_ts <= changed or ev.suspect is not None:
            return Response(None, 0.0, "await_report", elapsed, timing)
        since = changed + timing.dead_s
        trend = ev.trend(since=since, now=now, min_span_s=CLEAR_SPAN_S)
        if trend is not None:
            return Response(s * trend.slope_k_h, trend.sigma_k_h, "trend", elapsed, timing)
    # Level differences cannot straddle a switch to a differently biased sensor.
    switched = None if ev is None else ev.switched_ts
    if (
        room.ref_temp is not None
        and elapsed >= timing.wait_s
        and (switched is None or switched <= changed)
    ):
        moved = s * (zone.temp - room.ref_temp)
        if abs(moved) >= LEVEL_MIN_K - 1e-9:
            hours = elapsed / 3600.0
            return Response(moved / hours, 0.5 * LEVEL_MIN_K / hours, "level", elapsed, timing)
    return Response(None, 0.0, "none", elapsed, timing)


def room_rate(zone: ZoneSnapshot, mode: str, since: float, now: float) -> float | None:
    """Credible speed (K/h, positive = conditioned) of any room, running or not."""
    trend = None if zone.evidence is None else zone.evidence.trend(since=since, now=now)
    if trend is None:
        return None
    return Response(
        sign(mode) * trend.slope_k_h, trend.sigma_k_h, "trend", 0.0, Timing()
    ).credible_k_h


def _gap_k(zone: ZoneSnapshot) -> float | None:
    """How far the least-calling head's setpoint sits past its reading, if all report."""
    gaps = [h.achieved_depth_k if h.available else None for h in zone.heads]
    return max(gaps) if gaps and None not in gaps else None


# -- lowest output -------------------------------------------------------------


def lowest_output(
    snap: HouseSnapshot, room: ZoneState, zone: ZoneSnapshot, mode: str, plant: Plant
) -> str | None:
    """Why this head cannot usefully give more output up; None while it can."""
    depth = 0.0 if room.setting is None else room.setting.depth_k
    if not snap.settings.tracking:
        return "no_depth"
    if depth < 0.0:
        return None
    if not snap.settings.park_learning:
        return "no_holds"
    if any(h.available and h.saturated for h in zone.heads) and depth > 0.0:
        return "saturated"
    gap = _gap_k(zone)
    reach = (depth if gap is None else gap) + DEPTH_STEP_K
    if depth > 0.0 and reach > deepest_k(mode) + CUTOFF_MARGIN_K:
        return "deepest"
    if room.cutoff is not None:
        cut_mode, ts, cut_gap = room.cutoff
        if (
            cut_mode == mode
            and recent(ts, snap.now_ts, CUTOFF_MEMORY_S)
            and reach >= cut_gap - CUTOFF_MARGIN_K
        ):
            return "stops_compressor"
    if depth_is_idle(zone.park_margin_bins, reach):
        return "moves_no_heat"
    if plant.compressing is False and plant.solo(zone.zone_id):
        return "compressor_off"
    floor = min_draw_w(snap.settings, mode, None if snap.t_out_synthetic else snap.t_out)
    if (
        floor is not None
        and plant.watts is not None
        and plant.compressing
        and plant.solo(zone.zone_id)
        and plant.watts <= DRAW_MARGIN * floor
    ):
        return "minimum_draw"
    return None


def learn_from_plant(room: ZoneState, zid: str, mode: str, plant: Plant, now: float) -> None:
    """Attribute a proven stop or start of the compressor to the head that caused it.

    Only a head running alone can have stopped or started it; when several
    asked and nothing started, none of their requests was enough.
    """
    solo = plant.solo(zid)
    if solo and plant.stopped and room.last_less is not None:
        ts, gap = room.last_less
        if recent(ts, now, CUTOFF_WINDOW_S):
            room.cutoff = (mode, now, gap)
        room.last_less = None
    if room.start_trial is None or not (plant.idle or plant.compressing):
        return
    tried, room.start_trial = room.start_trial, None
    depth, failed = room.start_depths.get(mode, (0.0, None))
    if plant.idle:
        room.start_depths[mode] = (quantize_depth(tried / 2.0), now)
    elif solo:
        room.start_depths[mode] = (max(depth, tried), failed)


def first_depth_k(
    room: ZoneState, need: Need | None, now: float, *, holds: bool, rate: float | None = None
) -> float:
    """Depth a start opens with, from how short the room will be once it can be judged.

    Nothing is known of this start until a response wait has passed, so the
    room's course over that wait counts as much as where it stands. Barely
    short opens at the gentlest depth that has not failed to start the
    compressor, clearly short at the gentle request, in between in proportion.
    """
    if need is None:
        return 0.0
    ahead = need.short_k - min(rate or 0.0, 0.0) * Timing.of(room, need.mode).wait_s / 3600.0
    proven, failed = room.start_depths.get(need.mode, (START_DEPTH_K, None))
    if failed is None:
        proven = START_DEPTH_K
    elif not recent(failed, now, START_RETRY_S):
        proven = min(proven + DEPTH_STEP_K, START_DEPTH_K)
    easiest = proven if holds else 0.0
    share = min(max(ahead / START_SHORT_K, 0.0), 1.0)
    return quantize_depth(easiest + share * (GENTLE_DEPTH_K - easiest))


# -- the step rule -------------------------------------------------------------


def lean(need: Need, rate: float, run: Run, *, settled: bool = True) -> tuple[int, str]:
    """More output (+1), less (-1) or hold, from where the room is and where it is going.

    ``settled``: the last change had several response waits to show. Without
    it, a comfortable room that is not falling is given that time first.
    """
    level, aim = need.level, need.aim
    lands = level + rate * LOOK_AHEAD_H
    if run.ease and need.short_k < -0.2:
        return -1, "easing"
    if need.short_k > 0.0:
        wanted = max(MIN_RECOVERY_K_H, need.short_k / RECOVERY_H)
        return (1, "recovery_inadequate") if rate < wanted else (0, "recovering")
    if run.economy:
        if need.short_k > -0.1 and rate < MIN_RECOVERY_K_H:
            return 1, "recovery_inadequate"
        if rate > 2 * MIN_RECOVERY_K_H and need.short_k < -0.2:
            return -1, "recovering_fast"
        if level <= aim + AIM_TOLERANCE_K:
            return 0, "cycling"
    if level < aim - AIM_TOLERANCE_K:
        if rate < STALL_K_H:
            return int(settled or rate < 0.0), "not_closing"
        return (-1, "will_pass_aim") if lands > aim + AIM_MARGIN_K else (0, "closing")
    if level > aim + AIM_TOLERANCE_K:
        if rate > -STALL_K_H:
            return -1, "past_aim"
        return (1, "will_fall_past_aim") if lands < aim - AIM_MARGIN_K else (0, "returning")
    if lands < aim - AIM_MARGIN_K:
        return 1, "will_fall_past_aim"
    if lands > aim + AIM_MARGIN_K:
        return -1, "will_pass_aim"
    return 0, "at_aim"


def stepped(setting: HeadSetting, gap: float | None, direction: int, mode: str) -> HeadSetting:
    """One step of output, never moving a frozen setpoint the wrong way.

    A frozen hold moves by its offset and takes the depth its heads then
    realize. Its reading may have fallen far below the setpoint since; when the
    step would leave the satisfied side, the live request continues from that
    realized distance instead of jumping back to the reading.
    """
    depth = setting.depth_k
    target = depth - direction * DEPTH_STEP_K
    if depth <= 0.0:
        return HeadSetting(clamp_depth(target))
    realized = target if gap is None else gap - direction * DEPTH_STEP_K
    if realized <= 1e-9:
        if target <= 0.0:
            return HeadSetting(clamp_depth(realized, hi=0.0))
        realized = target  # the head already calls: raise its setpoint, no more
    label = clamp_depth(realized, DEPTH_STEP_K, deepest_k(mode))
    return HeadSetting(label, setting.offset_k - direction * DEPTH_STEP_K - label)


# -- one room, one tick --------------------------------------------------------


def track(
    ctx: Context,
    zone: ZoneSnapshot,
    need: Need | None,
    run: Run,
    mode: str,
    plant: Plant,
    out: Dispatch,
    *,
    starting: bool,
) -> None:
    """Run one wanted room: decide its step and send what is due."""
    room = out.state.zone(zone.zone_id)
    room.fan_since = None
    if not ctx.settings.tracking:
        _send_setpoint(zone, run, mode, room, out, starting)
        return
    now = ctx.now
    note: dict = {"action": "wait", "reason": "same_sample"}
    changed = starting
    anchor = False
    if starting:
        rate = room_rate(zone, mode, now - RATE_WINDOW_S, now)
        depth = first_depth_k(room, need, now, holds=ctx.settings.park_learning, rate=rate)
        room.start_course = None if need is None else (mode, need.level, rate or 0.0)
        room.start_trial = None if plant.on else depth
        room.opening = depth > 0.0
        set_depth(room, HeadSetting(depth), now, zone.temp)
        note = {"action": "start", "reason": run.reason}
    elif room.setting is None:
        # Running before we knew it (restart, older state): adopt what it does.
        gap = _gap_k(zone)
        if gap is None:
            gap = GENTLE_DEPTH_K if need is not None and need.short_k > 0.0 else 0.0
        set_depth(room, HeadSetting(clamp_depth(gap, hi=deepest_k(mode))), now, zone.temp)
        note = {"action": "adopt", "reason": "running_without_depth"}
    elif room.depth_changed_ts is None:
        room.depth_changed_ts, room.ref_temp = now, zone.temp
        note = {"action": "adopt", "reason": "await_evidence"}
    elif ctx.snap.adapt and room.opening and now - room.depth_changed_ts >= START_SETTLE_S:
        room.opening = False
        gaps = [h.achieved_depth_k for h in zone.heads if h.achieved_depth_k is not None]
        if gaps and min(gaps) <= room.setting.depth_k - DEPTH_STEP_K:
            # The reading moved toward the room: the frozen setpoint asks for too much.
            changed = anchor = True
            set_depth(room, HeadSetting(room.setting.depth_k), now, zone.temp)
        note = {"action": "anchor" if anchor else "wait", "reason": "reading_settled"}
    elif ctx.snap.adapt:
        setting, note = _decide(ctx, room, zone, need, run, mode, plant)
        changed = setting != room.setting
        if changed:
            _remember_step(room, zone, note["action"], now)
            room.opening = False
            set_depth(room, setting, now, zone.temp)
    out.diag.setdefault("modulation", {})[zone.zone_id] = {
        "role": run.reason,
        "depth_k": room.setting.depth_k,
        **note,
    }
    if changed or _refresh_due(room, zone, now):
        out.send(_command(zone.zone_id, mode, run, room.setting, anchor))


def _decide(
    ctx: Context,
    room: ZoneState,
    zone: ZoneSnapshot,
    need: Need | None,
    run: Run,
    mode: str,
    plant: Plant,
) -> tuple[HeadSetting, dict]:
    """The setting to ask for now and why."""
    setting = room.setting
    if need is None:
        return setting, {"action": "wait", "reason": "no_reading"}
    if any(h.available and h.reported_action == "defrosting" for h in zone.heads):
        room.depth_changed_ts = ctx.now
        return setting, {"action": "wait", "reason": "defrost"}
    resp = response(room, zone, mode, ctx.now, plant.resumed_ts)
    gap = _gap_k(zone)
    evidence = {
        "evidence": resp.source,
        "rate_k_h": None if resp.rate_k_h is None else round(resp.rate_k_h, 2),
    }

    def result(new: HeadSetting, action: str, reason: str) -> tuple[HeadSetting, dict]:
        return new, {"action": action, "reason": reason, **evidence}

    suspect = zone.evidence is not None and zone.evidence.suspect is not None
    if need.short_k >= need.large_k and setting.depth_k > GENTLE_DEPTH_K and not suspect:
        # A credible large shortfall does not wait for a hold to ease step by step.
        live = GENTLE_DEPTH_K if gap is None else min(GENTLE_DEPTH_K, gap - DEPTH_STEP_K)
        return result(HeadSetting(clamp_depth(live)), "more", "large_shortfall")
    silent = plant.idle and setting.depth_k > GENTLE_DEPTH_K and resp.source != "await_report"
    if silent and need.level < need.aim - AIM_TOLERANCE_K:
        # A gentle request restarts it; asking for more meanwhile would restart it hard.
        failed = room.start_depths.get(mode, (0.0, None))[1]
        if setting.depth_k > 0.0 and failed is not None and failed >= (room.since or 0.0):
            return result(HeadSetting(0.0), "more", "start_failed")  # the room has waited enough
        direction, reason = 1, "no_compression"
    elif not resp.ready:
        evidence["next_s"] = round(max(0.0, resp.timing.wait_s - resp.elapsed_s))
        return result(setting, "wait", "response_wait")
    else:
        rate = resp.credible_k_h
        if rate is None:
            return result(setting, "steady", "no_evidence")
        direction, reason = lean(need, rate, run, settled=resp.persistent)
    if direction == 0:
        return result(setting, "steady", reason)
    if direction > 0:
        blocked = setting.depth_k <= DEPTH_MIN_K or (
            setting.depth_k <= 0.0 and any(h.available and h.saturated for h in zone.heads)
        )
        if room.flat_steps >= FLAT_STEPS_MAX:
            return result(setting, "steady", "reading_never_moves")
        if blocked:
            return result(setting, "at_highest", reason)
        return result(stepped(setting, gap, 1, mode), "more", reason)
    lowest = lowest_output(ctx.snap, room, zone, mode, plant)
    if lowest is not None:
        return result(setting, "at_lowest", lowest)
    return result(stepped(setting, gap, -1, mode), "less", reason)


def _remember_step(room: ZoneState, zone: ZoneSnapshot, action: str, now: float) -> None:
    """What a later stop, or a reading that never answers, is judged against."""
    gap = _gap_k(zone)
    if action == "less":
        before = room.setting.depth_k if gap is None else gap
        room.last_less = (now, before + DEPTH_STEP_K)
        room.flat_steps = 0
        return
    room.last_less = None
    moved = room.ref_temp is None or zone.temp is None or abs(zone.temp - room.ref_temp) >= 0.05
    room.flat_steps = 0 if moved else room.flat_steps + 1


# -- sending -------------------------------------------------------------------


def _command(zid: str, mode: str, run: Run, setting: HeadSetting, anchor: bool = False) -> Command:
    depth = setting.depth_k
    if depth > 0.0:
        offset = setting.offset_k if setting.trim_k else None
        return Command(
            zid, mode, None, run.reason, head_depth_k=depth, hold_offset_k=offset, anchor=anchor
        )
    # The room setpoint only serves a head that lost its internal reading.
    return Command(zid, mode, quantize_setpoint(run.aim_c), run.reason, head_depth_k=depth)


def _send_setpoint(
    zone: ZoneSnapshot, run: Run, mode: str, room: ZoneState, out: Dispatch, starting: bool
) -> None:
    """Without live tracking the head gets the room aim, translated by its learned offset."""
    setpoint = quantize_setpoint(run.aim_c)
    moved = room.last_setpoint is None or abs(setpoint - room.last_setpoint) >= SETPOINT_EPSILON_K
    if starting or (
        (moved or not zone.is_on) and spacing_elapsed(out.state, zone.zone_id, out.now)
    ):
        out.send(Command(zone.zone_id, mode, setpoint, run.reason))
        room.last_setpoint = setpoint


def _refresh_due(room: ZoneState, zone: ZoneSnapshot, now: float) -> bool:
    """Is an unchanged setting due again?

    A positive depth is frozen on the device: repeating it on a falling reading
    would walk the setpoint down, so it is sent again only after a head's send
    failed, less often after every failure. A live request follows the reading
    on spacing, or sooner once a head drifted from it.
    """
    elapsed = now - (room.last_cmd or 0.0)
    if room.setting.depth_k > 0.0:
        failed = [h.delivery_attempts for h in zone.heads if h.delivery_failed]
        if not failed:
            return not zone.is_on and not zone.heads and elapsed >= COMMAND_SPACING_S
        doublings = min(max(min(failed) - 1, 0), 10)
        return elapsed >= min(COMMAND_SPACING_S * 2.0**doublings, HOLD_RETRY_MAX_S)
    if elapsed >= COMMAND_SPACING_S:
        return True
    drifted = any(h.available and h.reanchor_due for h in zone.heads)
    return room.setting.depth_k < 0.0 and drifted and elapsed >= HEAD_REANCHOR_MIN_S
