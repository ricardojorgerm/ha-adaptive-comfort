"""House level: which rooms run, what each aims for, and when a run ends.

Rooms state their need; this module resolves them on one shared compressor:
the fewest heads that keep the rooms comfortable, running on while the
compressor can go low enough and otherwise cycling with as few restarts as the
rooms allow. ``tracker`` moves the heads of the rooms chosen here.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping
from dataclasses import dataclass, field
from statistics import median

from . import comfort, night
from .need import Need, forecast_shortfall, recent, running, sign, wants_run
from .tick_context import Context
from .tracker import (
    RATE_WINDOW_S,
    Plant,
    Run,
    Timing,
    learn_delay,
    learn_from_plant,
    lowest_output,
    room_rate,
)
from .types import (
    MODE_COOL,
    MODE_HEAT,
    PRESET_AWAY,
    PRESET_BOOST,
    PRESET_ECO,
    ControllerState,
    ZoneSnapshot,
    ZoneState,
)

# Heads asked to run but nothing compressing for this long: the request is too
# gentle to start (or keep) the compressor.
START_DELAY_S = 240.0
MIN_RUN_S = 600.0  # a joining head runs at least this long
STOP_EARLY_K = 0.1  # a room another head can take over stops just short of its edge
COAST_S = 300.0  # coil heat has reached the room by then: when both futures are read
COAST_PRIOR_H = 2.0 / 60.0  # until this room's own stops say
COAST_KEPT = 5
COAST_MAX_H = 0.25
COAST_MIN_K_H = 1.0  # slower rooms coast by less than their readings resolve
PACE_WINDOW_S = 600.0
OVERRUN_K = 0.3  # past the edge even with output left to give up: stop anyway
FALLING_K_H = 0.15
# A neighbour may bring a room back within this fixed time; watching it longer
# does not extend it.
COVER_S = 1800.0
CARRY_S = 900.0  # a neighbour's air takes this long to arrive
CARRY_FRACTION = 0.6
RESUME_S = 1800.0  # a power limit pauses a run for at most this long
RESTART_SOON_H = 2.0  # a stop this short was not worth it
QUIET_KEPT = 5
QUIET_NEEDED = 3
SETTLED_RUN_S = 3 * 3600.0  # a cycling run this long shows the load sustains it


@dataclass
class HousePlan:
    """The house's decision this tick: a ``Run`` per wanted room, a reason for all."""

    plant: Plant
    needs: dict[str, Need | None]
    runs: dict[str, Run] = field(default_factory=dict)
    why: dict[str, str] = field(default_factory=dict)

    def decide(self, zid: str, run: Run | None, reason: str | None = None) -> None:
        self.runs.pop(zid, None)
        if run is not None:
            self.runs[zid] = run
        self.why[zid] = reason or (run.reason if run is not None else "off")


# -- inputs --------------------------------------------------------------------


def _mode_of(ctx: Context, zone: ZoneSnapshot) -> str:
    """The direction this room's heads work in, also while the house has gone idle."""
    return ctx.mode if ctx.conditioning else (zone.head_mode or ctx.mode)


def aim_c(ctx: Context, zone: ZoneSnapshot, mode: str) -> float:
    """Where in its band a running room should settle."""
    s, zid = ctx.settings, zone.zone_id
    lo, hi = ctx.bands.active[zid]
    if ctx.preset != PRESET_BOOST:
        hour = ctx.snap.local_hour
        if (
            ctx.bands.timing == "advance"
            or night.banking(s, zid, hour)
            or night.quieter(s, zid, hour)
        ):
            return comfort.hold_edge_setpoint(mode, lo, hi, conditioning=True)
        if ctx.bands.timing == "defer":
            return comfort.hold_edge_setpoint(mode, lo, hi, conditioning=False)
    return comfort.demand_setpoint(
        mode, ctx.bands.centers[zid], lo, hi, zone.occupied, ctx.preset, s
    )


def room_need(ctx: Context, zone: ZoneSnapshot) -> Need | None:
    mode = _mode_of(ctx, zone)
    return Need.of(zone, ctx.bands.active[zone.zone_id], aim_c(ctx, zone, mode), mode)


def _observe_plant(ctx: Context, state: ControllerState) -> Plant:
    """Who runs, and whether the shared compressor answers them."""
    now, ev = ctx.now, ctx.snap.electrical
    on = frozenset(z.zone_id for z in ctx.zones if running(state.zone(z.zone_id).on, z))
    quiet = None if ev is None or not ev.qualified else ev.settled_above
    if quiet is False and on:
        state.plant_idle_since = state.plant_idle_since or now
    elif quiet or not on:
        if state.plant_idle_since:
            state.plant_resumed_ts = now
        state.plant_idle_since = 0.0
    asked = [state.zone(z).depth_changed_ts or state.zone(z).since or 0.0 for z in on]
    since = max([state.plant_idle_since, *asked])
    return Plant(
        on,
        None if ev is None else ev.p_ac_w,
        stopped=quiet is False and bool(on),
        idle=quiet is False and bool(on) and now - since >= START_DELAY_S,
        compressing=None if ev is None else ev.compressing,
        resumed_ts=state.plant_resumed_ts,
        running_since=state.plant_compress_since,
    )


def _observe_quiet(ctx: Context, state: ControllerState) -> None:
    """Keep the length of recent compressor pauses: how soon a restart usually follows."""
    compressing = state.plant_compress_since > 0.0
    if not compressing:
        state.quiet_since = state.quiet_since or ctx.now
    elif state.quiet_since:
        lasted = (ctx.now - state.quiet_since) / 3600.0
        state.quiet_h = [*state.quiet_h, round(lasted, 2)][-QUIET_KEPT:]
        state.quiet_since = 0.0


def restart_expected_h(ctx: Context, state: ControllerState) -> float | None:
    """How long a stop now would last; None when nothing says."""
    if ctx.zones and all(comfort.forecast_trusted(z) for z in ctx.zones):
        first = [
            forecast_shortfall(z, ctx.bands.active[z.zone_id], ctx.mode, 2 * RESTART_SOON_H)[1]
            for z in ctx.zones
        ]
        return min((h for h in first if h is not None), default=2 * RESTART_SOON_H)
    return median(state.quiet_h) if len(state.quiet_h) >= QUIET_NEEDED else None


def _spare_k(ctx: Context, state: ControllerState, zone: ZoneSnapshot, need: Need) -> float:
    """How far past its edge an empty room may run on when that saves a restart."""
    s = ctx.settings
    if not s.coordination or comfort.effective_zone_occupied(s, zone.occupied) is not False:
        return 0.0
    sleeping = any(night.quiet_hours(s, z.zone_id, ctx.snap.local_hour) for z in ctx.zones)
    expected = restart_expected_h(ctx, state)
    if not sleeping and (expected is None or expected > RESTART_SOON_H):
        return 0.0
    lo, hi = comfort.house_envelope(s)
    outer = hi if need.mode == MODE_HEAT else -lo
    return max(0.0, min(s.vacant_allowance_k, outer - need.over))


# -- the two futures of a run -------------------------------------------------


@dataclass(frozen=True)
class Outlook:
    """A running room's level ``COAST_S`` from now if its heads keep on, and if they stop."""

    on: float
    off: float


def pace_k_h(zone: ZoneSnapshot, mode: str, now: float) -> float:
    """Measured speed for predicting: the plain estimate, zero when it is only noise.

    ``room_rate`` leans toward zero, which suits deciding on a step but would
    place every prediction too low.
    """
    trend = (
        None if zone.evidence is None else zone.evidence.trend(since=now - PACE_WINDOW_S, now=now)
    )
    if trend is None or abs(trend.slope_k_h) <= trend.sigma_k_h:
        return 0.0
    return sign(mode) * trend.slope_k_h


def outlook(room: ZoneState, zone: ZoneSnapshot, need: Need, now: float) -> Outlook:
    """Running on continues the measured speed; stopping leaves only what coasts in.

    The two are learned apart: the speed from this run, the coasting only from
    stops that happened (``learn_coast``). A falling room gets no credit from either.
    """
    pace = pace_k_h(zone, need.mode, now)
    kept = room.coast_h.get(need.mode)
    coast_h = min(max(median(kept), 0.0), COAST_MAX_H) if kept else COAST_PRIOR_H
    return Outlook(
        need.level + pace * COAST_S / 3600.0,
        need.level + max(pace, 0.0) * coast_h,
    )


def learn_coast(room: ZoneState, zone: ZoneSnapshot, need: Need | None, now: float) -> None:
    """Measure what a real, undisturbed stop still brought.

    Read once at a fixed delay, never at the peak: the highest of several noisy
    readings is always too high. A stop cut short by a restart or a fan says
    nothing and is dropped, not counted as zero.
    """
    if need is None:
        room.pace = None
        return
    if room.on:
        room.pace = (need.mode, now, need.level, pace_k_h(zone, need.mode, now))
        return
    if room.pace is None or now - (room.since or now) < COAST_S:
        return
    (mode, ts, level, pace), room.pace = room.pace, None
    disturbed = zone.is_on or room.fan_since is not None or zone.head_state == "fan_only"
    timely = now - ts <= COAST_S + 180.0
    if mode == need.mode and timely and not disturbed and pace >= COAST_MIN_K_H:
        hours = round((need.level - level) / pace, 4)
        room.coast_h[mode] = [*room.coast_h.get(mode, []), hours][-COAST_KEPT:]


# -- who asks ------------------------------------------------------------------


def asks(ctx: Context, state: ControllerState) -> dict[str, str]:
    """Rooms whose own band asks for a run, and why; silent rooms are left out."""
    s = ctx.settings
    out: dict[str, str] = {}
    if not ctx.conditioning:
        return out
    for zone in ctx.zones:
        zid = zone.zone_id
        need = room_need(ctx, zone)
        if need is None or night.silent(s, zid, ctx.snap.local_hour):
            continue
        lead_h = Timing.of(state.zone(zid), ctx.mode).wait_s / 3600.0
        band = ctx.bands.active[zid]
        reason = wants_run(zone, need, band, s.min_on_min, lead_h, ctx.bands.timing)
        if reason is None and night.banking(s, zid, ctx.snap.local_hour) and need.level < need.aim:
            reason = "bank"
        if reason is not None:
            out[zid] = reason
    return out


def _energy_wait(ctx: Context, wanting: Mapping[str, str], plan: HousePlan) -> bool:
    """Eco/Away start only once every room needs it; a far excursion does not wait."""
    if ctx.preset not in (PRESET_ECO, PRESET_AWAY) or plan.plant.on:
        return False
    if all(z.zone_id in wanting for z in ctx.zones):
        return False
    return not any(n and n.short_k > comfort.OVERRIDE_DELTA_K for n in plan.needs.values())


def _carried_by_mixing(zone: ZoneSnapshot, mode: str) -> bool:
    """The learned air exchange already covers most of what this room loses."""
    if zone.mixing_gain_w is None or zone.standing_load_w is None:
        return False
    load = zone.standing_load_w / max(1, zone.n_rooms)
    return sign(mode) * zone.mixing_gain_w >= CARRY_FRACTION * load


def _covered(
    ctx: Context,
    state: ControllerState,
    zone: ZoneSnapshot,
    need: Need,
    reason: str,
    plan: HousePlan,
) -> bool:
    """Another running head is credibly bringing this room back, within a fixed time."""
    room = state.zone(zone.zone_id)
    others = [z for z in ctx.zones if z.zone_id in plan.runs and z.zone_id != zone.zone_id]
    if not ctx.settings.coordination or not any(z.is_on for z in others):
        room.covered_since = None
        return False
    room.covered_since = room.covered_since or ctx.now
    left_h = (room.covered_since + COVER_S - ctx.now) / 3600.0
    rate = room_rate(zone, need.mode, ctx.now - RATE_WINDOW_S, ctx.now)
    carried = rate is None and _carried_by_mixing(zone, need.mode)
    if reason == "forecast":  # it is the all-off path: a neighbour's heat is not in it
        return carried or (rate is not None and rate >= 0.0)
    if left_h <= 0.0 or need.short_k > comfort.OVERRIDE_DELTA_K:
        return False
    if rate is not None:
        return rate > FALLING_K_H and need.level + rate * left_h >= need.under
    if carried and any(ctx.now - (state.zone(z.zone_id).since or 0.0) < CARRY_S for z in others):
        return True  # its air has not arrived yet
    if not comfort.forecast_trusted(zone):
        return False
    return sign(need.mode) * comfort.sample_path(zone.free_float, left_h) >= need.under


# -- the decision --------------------------------------------------------------


def _stop_reason(
    ctx: Context,
    state: ControllerState,
    zone: ZoneSnapshot,
    need: Need | None,
    plan: HousePlan,
    *,
    wanted: bool,
    economy: bool,
    suffering: bool,
) -> str | None:
    """Why a running head should stop now; None to keep it running."""
    zid, now = zone.zone_id, ctx.now
    room = state.zone(zid)
    mode = _mode_of(ctx, zone)
    if zid in state.shed:
        return "shed"
    if not ctx.conditioning:
        return "idle"
    if zone.head_mode in (MODE_HEAT, MODE_COOL) and zone.head_mode != ctx.mode and not wanted:
        return "direction"  # its run belongs to the other direction
    if night.silent(ctx.settings, zid, ctx.snap.local_hour):
        return "silent"
    if need is None:
        return "no_reading"
    served = need.under + 0.2 if economy else need.aim
    if plan.plant.idle and need.level >= served:
        return "compressor_stopped"
    since = max(room.depth_changed_ts or 0.0, now - RATE_WINDOW_S)
    rate = room_rate(zone, mode, since, now)
    if rate is not None and rate < -FALLING_K_H:
        return None
    # Heat already on its way arrives whatever is decided now.
    excess_k = outlook(room, zone, need, now).off - need.over
    others = [z for z in ctx.zones if z.zone_id in plan.runs and z.zone_id != zid and z.is_on]
    if others and ctx.settings.coordination:
        long_enough = now - (room.since or 0.0) >= MIN_RUN_S
        return "handed_over" if long_enough and excess_k >= -STOP_EARLY_K else None
    lowest = lowest_output(ctx.snap, room, zone, mode, plan.plant)
    if economy and excess_k >= -STOP_EARLY_K:
        return "cycled"
    if suffering and lowest and need.level > need.aim:
        return "neighbour_overconditioned"
    spare = _spare_k(ctx, state, zone, need)
    if excess_k >= spare + OVERRUN_K or (lowest and excess_k >= spare):
        if lowest and not others:
            state.cycling = mode  # proven: the lowest output is still too much
        return "overconditioned"
    return None


def decide(
    ctx: Context,
    state: ControllerState,
    wanting: Mapping[str, str],
    waiting: Collection[str],
    *,
    sustained: bool,
    diag: dict,
) -> HousePlan:
    """Who runs this tick, most over-conditioned room judged first."""
    s, now = ctx.settings, ctx.now
    needs = {z.zone_id: room_need(ctx, z) for z in ctx.zones}
    plan = HousePlan(_observe_plant(ctx, state), needs)
    plant = plan.plant
    if ctx.snap.adapt:
        _observe_quiet(ctx, state)
        for zone in ctx.zones:
            learn_coast(state.zone(zone.zone_id), zone, needs[zone.zone_id], now)
            learn_delay(state.zone(zone.zone_id), zone, plant, now)
            if zone.zone_id in plant.on:
                mode = _mode_of(ctx, zone)
                learn_from_plant(state.zone(zone.zone_id), zone.zone_id, mode, plant, now)
    _review_cycling(ctx, state, plant)
    run_on = s.prefer_continuous if ctx.snap.run_on is None else ctx.snap.run_on
    economy = not (run_on or sustained) or state.cycling == ctx.mode
    suffering = any(
        n is not None
        and zid not in plant.on
        and n.excess_k > (s.vacant_allowance_k if _vacant(ctx, zid) else 0.0)
        for zid, n in needs.items()
    )

    def level(zone: ZoneSnapshot) -> float:
        need = needs[zone.zone_id]
        return -1e9 if need is None else need.excess_k

    def run(zone: ZoneSnapshot, reason: str, *, ease: bool = False) -> Run:
        aim = aim_c(ctx, zone, _mode_of(ctx, zone))
        return Run(reason, aim, economy=economy, ease=ease)

    on = sorted((z for z in ctx.zones if z.zone_id in plant.on), key=level, reverse=True)
    for zone in on:
        plan.decide(zone.zone_id, run(zone, wanting.get(zone.zone_id, "run_on"), ease=suffering))
    for zone in on:
        zid = zone.zone_id
        reason = _stop_reason(
            ctx,
            state,
            zone,
            needs[zid],
            plan,
            wanted=zid in wanting,
            economy=economy,
            suffering=suffering,
        )
        if reason is None:
            continue
        # The compressor owes its minimum run: its last head eases instead.
        if ctx.plant_min_on and set(plan.runs) == {zid} and reason not in ("shed", "direction"):
            plan.decide(zid, run(zone, "min_on", ease=True))
        else:
            plan.decide(zid, None, reason)

    wait = _energy_wait(ctx, wanting, plan)
    diag["energy_wait"] = wait
    for zone in ctx.zones:
        zid = zone.zone_id
        if zid in plant.on:
            continue
        room, need = state.zone(zid), needs[zid]
        reason = wanting.get(zid)
        if _resumes(ctx, state, room, need, economy) and reason is None:
            reason = "resume"
        if zid in state.shed:
            plan.decide(zid, None, "shed")
        elif reason is None:
            quiet = night.silent(s, zid, ctx.snap.local_hour) and need and need.short_k > 0.0
            plan.decide(zid, None, "silent" if quiet else "off")
            room.covered_since = None
        elif wait:
            plan.decide(zid, None, "energy_wait")
        elif zid in waiting:
            plan.decide(zid, None, "window")
        elif _covered(ctx, state, zone, need, reason, plan):
            plan.decide(zid, None, "covered")
        else:
            plan.decide(zid, run(zone, reason))
    diag["strategy"] = "cycling" if economy else "continuous"
    diag["plant_idle"] = plant.idle
    diag["outlook"] = {
        z.zone_id: {
            "if_on_c": round(abs(ahead.on), 2),
            "if_off_c": round(abs(ahead.off), 2),
            "stops_measured": len(state.zone(z.zone_id).coast_h.get(need.mode, [])),
            "delays_s": list(state.zone(z.zone_id).delay_s.get(need.mode, [])),
        }
        for z in on
        if (need := needs[z.zone_id]) is not None
        for ahead in [outlook(state.zone(z.zone_id), z, need, now)]
    }
    return plan


def _vacant(ctx: Context, zid: str) -> bool:
    zone = next(z for z in ctx.zones if z.zone_id == zid)
    return comfort.effective_zone_occupied(ctx.settings, zone.occupied) is False


def _review_cycling(ctx: Context, state: ControllerState, plant: Plant) -> None:
    """Return to continuous once a run settles, or needs more than the lowest output."""
    if state.cycling is None:
        return
    rooms = [state.zone(zid) for zid in plant.on]
    settled = any(ctx.now - (r.since or ctx.now) >= SETTLED_RUN_S for r in rooms)
    pushed = any(r.setting is not None and r.setting.depth_k <= -1.0 for r in rooms)
    if state.cycling != ctx.mode or settled or pushed:
        state.cycling = None


def _resumes(
    ctx: Context, state: ControllerState, room: ZoneState, need: Need | None, economy: bool
) -> bool:
    """A power limit paused this continuous run: take it up again while it still helps."""
    if not recent(room.paused_ts, ctx.now, RESUME_S):
        room.paused_ts = None
        return False
    return not economy and need is not None and need.level < need.aim


def review_changes(
    ctx: Context, state: ControllerState, plan: HousePlan, changes: Mapping[str, bool]
) -> None:
    """Commit the planner's run/stop choices the house level allows.

    It may start a room earlier or hold a start back. It may not stop a run
    that still has to reach its aim, nor cancel the resumption of one.
    """
    for zid, run_now in changes.items():
        zone = next((z for z in ctx.zones if z.zone_id == zid), None)
        need = plan.needs.get(zid)
        if zone is None or need is None or zid in state.shed:
            continue
        if run_now:
            if zid not in plan.runs and not night.silent(ctx.settings, zid, ctx.snap.local_hour):
                plan.decide(zid, Run("planned", aim_c(ctx, zone, ctx.mode)))
        elif zid in plan.plant.on:
            if need.level >= need.aim and not (ctx.plant_min_on and set(plan.runs) == {zid}):
                plan.decide(zid, None, "planned")
        elif plan.why.get(zid) != "resume":
            plan.decide(zid, None, "planned")
