"""Where the receding-horizon planner may replace the first action."""

from __future__ import annotations

from collections.abc import Collection, Mapping

from . import comfort, planning, plant
from .band_edges import _known
from .head_depth import (
    TRACK_DELTA_DEFAULT_K,
    HeadDepth,
)
from .hold_limits import _depth_saturated
from .model import ZoneAction
from .quiet_night import _quiet_night_active
from .tick_context import COIL_DRY_S, _Context
from .types import (
    MODE_COOL,
    MODE_HEAT,
    MODE_OFF,
    ControllerState,
    HouseSnapshot,
    ZoneSnapshot,
)


def _planning_blocked(zones: list[ZoneSnapshot], mode: str, prev_mode: str) -> str | None:
    """Why no single-direction continuation can be planned this tick, if none can."""
    if mode not in (MODE_HEAT, MODE_COOL):
        return "idle"
    if prev_mode not in (mode, MODE_OFF):
        return "reversal"
    if any(z.head_mode not in (None, mode) for z in zones):
        return "direction_handoff"
    return None


def _plan_zone(
    snap: HouseSnapshot,
    state: ControllerState,
    zone: ZoneSnapshot,
    band: tuple[float, float],
    mode: str,
    *,
    wanted: bool,
    demand: bool,
    stages: frozenset[planning.Stage],
    equilibrium_k: float | None,
) -> planning.ZoneContext:
    """One zone as the planner sees it: observed action, this tick's baseline, limits."""
    s = snap.settings
    zid = zone.zone_id
    head = HeadDepth(state, zid)
    running = _known(state.zone(zid).on, zone.is_on)
    run_now = ZoneAction.condition(head.chase_floor if head.current is None else head.current)
    start = ZoneAction.condition(-TRACK_DELTA_DEFAULT_K)
    last_cool = state.zone(zid).last_cool or 0.0
    wet_s = max(0.0, last_cool + COIL_DRY_S - snap.now_ts) if last_cool > 0.0 else 0.0
    restrictions = (
        (planning.Restriction.SHED, zid in state.shed),
        (planning.Restriction.NO_HELPER, _quiet_night_active(s, zid, snap.local_hour, mode)),
        (planning.Restriction.COIL_WET, wet_s > 0.0),
        (planning.Restriction.SATURATED, _depth_saturated(zone)),
    )
    return planning.ZoneContext(
        zone_id=zid,
        n_rooms=zone.n_rooms,
        temp_c=zone.temp,
        bands=planning.BandSchedule.constant(planning.Band(*band)),
        occupied=comfort.effective_zone_occupied(s, zone.occupied),
        demand=demand,
        current=run_now if running else ZoneAction.off(),
        baseline=(run_now if running else start) if wanted else ZoneAction.off(),
        clock=plant.zone_clock(state, zid, on=running),
        chase_floor_k=head.chase_floor if running else -TRACK_DELTA_DEFAULT_K,
        restrictions=frozenset(r for r, hit in restrictions if hit),
        stages=stages,
        equilibrium_depth_k=equilibrium_k,
        coil_wet_until_s=wet_s,
    )


def _review_plan(
    ctx: _Context,
    state: ControllerState,
    planner: planning.PlanningInputs,
    want_on: Mapping[str, bool],
    demand_ids: Collection[str],
) -> planning.PlanReview:
    """Plan this tick's continuation from the conservative baseline (pure).

    Each zone is planned against the active band the controller itself acts
    on (a COP-timed widen included), so the plan and the baseline judge the
    same edges; its skill gate keeps the base half-band. Each zone is
    authorized only for the approved stages its own scored
    evidence supports; without authority the chosen first action is the
    baseline's, so shadow changes nothing.
    """
    snap = ctx.snap
    mode = ctx.mode
    gates: dict[str, dict[planning.Stage, planning.GateResult]] = {}
    contexts = []
    for zone in ctx.zones:
        zid = zone.zone_id
        base = ctx.bands.base[zid]
        band = ctx.bands.active[zid]
        gates[zid], stages = planner.stages(
            zid, mode, half_band_k=(base[1] - base[0]) / 2.0, now_ts=ctx.now
        )
        if zone.evidence and (
            zone.evidence.suspect is not None
            or (zone.evidence.level is not None and zone.temp != zone.evidence.level)
        ):
            stages = frozenset()
        contexts.append(
            _plan_zone(
                snap,
                state,
                zone,
                band,
                mode,
                wanted=want_on.get(zid, False),
                demand=zid in demand_ids,
                stages=stages,
                equilibrium_k=planner.equilibrium(zid, mode),
            )
        )
    plan_ctx = planning.PlanningContext(
        now_ts=ctx.now,
        direction=mode,
        zones=tuple(contexts),
        rails=planning.Band(*comfort.house_envelope(ctx.settings)),
        limits=ctx.limits,
        plant_clock=plant.plant_clock(state),
        coil_dry_s=COIL_DRY_S,
        energy_trusted=bool(snap.electrical and snap.electrical.qualified),
        previous_direction=mode,
    )
    result = planning.plan(plan_ctx, planner.forecaster, budget=planner.budget)
    return planning.PlanReview(
        plan_ctx, result, planner.forecaster, gates, planner.approved, planner.withheld
    )


def _consult_planner(
    ctx: _Context,
    state: ControllerState,
    planner: planning.PlanningInputs | None,
    want_on: Mapping[str, bool],
    demand_ids: Collection[str],
    diag: dict,
) -> planning.PlanReview | None:
    """The planner's review of this tick, when one is configured and can plan."""
    if planner is None:
        return None
    blocked_reason = _planning_blocked(ctx.zones, ctx.mode, ctx.previous_mode)
    if blocked_reason is not None:
        diag["planning"] = {"skipped": blocked_reason}
        return None
    review = _review_plan(ctx, state, planner, want_on, demand_ids)
    diag["plan_id"] = review.result.plan_id
    diag["planning"] = review.diagnostics()
    return review
