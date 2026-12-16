"""Candidate families and legal phases (plan §7 steps 1-2, M2).

Legality is delegated to ``core.plant`` (the single guard authority). These
tests pin that the planner projects those guards honestly: an existing run
owes only its remaining commitment, a fresh stop waits out the restart lock,
the start budget defers a start, and the plant minimum is honoured as a
house-level run-out rather than a per-zone minimum.
"""

from __future__ import annotations

from dataclasses import replace

import pytest

from custom_components.adaptive_comfort.core import planning, plant
from custom_components.adaptive_comfort.core.model import ZoneAction
from custom_components.adaptive_comfort.core.planning import (
    Band,
    BandSchedule,
    Family,
    PlanningContext,
    Restriction,
    Stage,
    ZoneContext,
)
from custom_components.adaptive_comfort.core.response import ZoneMode
from custom_components.adaptive_comfort.core.types import MODE_COOL, MODE_HEAT, MODE_OFF

NOW = 1_000_000.0
LIMITS = plant.GuardLimits(min_on_s=900.0, min_off_s=1800.0)
OFF = ZoneAction.off()
BAND = Band(21.7, 22.9)


def run(depth):
    return ZoneAction.condition(depth)


def zone(
    zid="a",
    temp=22.3,
    *,
    band=BAND,
    current=OFF,
    baseline=None,
    demand=False,
    clock=None,
    chase=-0.5,
    holds=(),
    restrictions=(),
    n_rooms=1,
    occupied=None,
):
    return ZoneContext(
        zone_id=zid,
        n_rooms=n_rooms,
        temp_c=temp,
        bands=BandSchedule.constant(band),
        occupied=occupied,
        demand=demand,
        current=current,
        baseline=current if baseline is None else baseline,
        clock=clock or plant.ZoneClock(on=current.mode is ZoneMode.CONDITION, since=NOW - 7200.0),
        chase_floor_k=chase,
        hold_depths_k=tuple(holds),
        restrictions=frozenset(restrictions),
        stages=frozenset(Stage),
    )


def context(zones, *, direction=MODE_HEAT, plant_clock=None, fan_assist=True):
    return PlanningContext(
        now_ts=NOW,
        direction=direction,
        zones=tuple(zones),
        rails=Band(18.8, 26.2),
        limits=LIMITS,
        plant_clock=plant_clock or plant.PlantClock(),
        coil_dry_s=1800.0,
        fan_assist=fan_assist,
    )


def stop_time(steps):
    """Seconds at which the zone schedule turns off (None if it never does)."""
    for step in steps:
        if step.action.mode is ZoneMode.OFF and (step.at_s > 0.0 or step is steps[-1]):
            return step.at_s
    return None


def start_time(steps):
    for step in steps:
        if step.action.mode is ZoneMode.CONDITION:
            return step.at_s
    return None


def options_by_family(ctx, zid):
    options = planning.zone_options(ctx, ctx.zone(zid))
    grouped = {}
    for option in options:
        grouped.setdefault(option.family, []).append(option)
    return grouped


# --------------------------------------------------------------------------
# M2: remaining commitment, pre-start, fresh stop.
# --------------------------------------------------------------------------


def test_running_zone_owes_only_the_remaining_plant_commitment():
    # Compressing for 10 of 15 min: earliest legal stop is in 5 min, not 15.
    z = zone(current=run(-0.5), clock=plant.ZoneClock(on=True, since=NOW - 600.0))
    ctx = context([z], plant_clock=plant.PlantClock(compress_since=NOW - 600.0))
    stop = options_by_family(ctx, "a")[Family.EARLIEST_STOP][0]
    cand = planning.compose(ctx, {"a": stop})
    assert stop_time(cand.schedules["a"]) == pytest.approx(300.0)
    assert cand.first_actions["a"] == run(-0.5)


def test_sibling_keeps_the_plant_alive_so_a_zone_may_stop_after_chatter():
    a = zone("a", current=run(-0.5), clock=plant.ZoneClock(on=True, since=NOW - 60.0))
    b = zone("b", current=run(-0.5), clock=plant.ZoneClock(on=True, since=NOW - 600.0))
    ctx = context([a, b], plant_clock=plant.PlantClock(compress_since=NOW - 600.0))
    stop_a = options_by_family(ctx, "a")[Family.EARLIEST_STOP][0]
    keep_b = options_by_family(ctx, "b")[Family.CONTINUE][0]
    cand = planning.compose(ctx, {"a": stop_a, "b": keep_b})
    # Zone chatter (180 s since its last transition) binds, not plant min_on.
    assert stop_time(cand.schedules["a"]) == pytest.approx(120.0)


def test_last_runner_is_held_until_the_plant_minimum_releases():
    a = zone("a", current=run(-1.0), clock=plant.ZoneClock(on=True, since=NOW - 300.0))
    b = zone("b", current=run(-0.5), clock=plant.ZoneClock(on=True, since=NOW - 300.0))
    ctx = context([a, b], plant_clock=plant.PlantClock(compress_since=NOW - 300.0))
    stop_a = options_by_family(ctx, "a")[Family.EARLIEST_STOP][0]
    stop_b = options_by_family(ctx, "b")[Family.EARLIEST_STOP][0]
    cand = planning.compose(ctx, {"a": stop_a, "b": stop_b})
    # Both may leave after chatter individually, but the house cannot go
    # all-off before plant min_on: the run-out ends exactly at release.
    assert max(stop_time(cand.schedules["a"]), stop_time(cand.schedules["b"])) == pytest.approx(
        600.0
    )


def test_pre_start_run_covers_a_full_minimum_on():
    z = zone(temp=21.5, demand=True)
    ctx = context([z])
    start = next(o for o in options_by_family(ctx, "a")[Family.START] if o.extension_s == 0.0)
    cand = planning.compose(ctx, {"a": start})
    assert start_time(cand.schedules["a"]) == 0.0
    assert stop_time(cand.schedules["a"]) == pytest.approx(LIMITS.min_on_s)


def test_fresh_stop_waits_out_the_restart_lock():
    z = zone(temp=21.5, demand=True, clock=plant.ZoneClock(on=False, since=NOW - 300.0))
    ctx = context([z])
    start = options_by_family(ctx, "a")[Family.START][0]
    cand = planning.compose(ctx, {"a": start})
    assert cand.first_actions["a"] == OFF
    assert start_time(cand.schedules["a"]) == pytest.approx(1500.0)
    assert cand.blocked["a"].guard == plant.GUARD_MIN_OFF


def test_start_budget_defers_the_start():
    starts = (NOW - 3000.0, NOW - 2400.0, NOW - 2000.0)
    z = zone(temp=21.5, demand=True, clock=plant.ZoneClock(False, NOW - 1900.0, starts))
    ctx = context([z])
    start = options_by_family(ctx, "a")[Family.START][0]
    cand = planning.compose(ctx, {"a": start})
    assert start_time(cand.schedules["a"]) == pytest.approx(600.0)
    assert cand.blocked["a"].guard == plant.GUARD_START_BUDGET


def test_guard_projection_uses_only_the_plant_authority(monkeypatch):
    calls = []
    real = plant.check_start

    def spy(clock, limits, now):
        calls.append(now)
        return real(clock, limits, now)

    monkeypatch.setattr(plant, "check_start", spy)
    z = zone(temp=21.5, demand=True)
    ctx = context([z])
    planning.compose(ctx, {"a": options_by_family(ctx, "a")[Family.START][0]})
    assert calls


# --------------------------------------------------------------------------
# Families (step 1).
# --------------------------------------------------------------------------


def test_off_zone_has_inaction_start_deferral_and_low_delta():
    fams = options_by_family(context([zone(temp=22.3, demand=True, chase=-1.5)]), "a")
    assert {Family.INACTION, Family.START, Family.DEFERRED_START, Family.LOW_DELTA} <= set(fams)
    # In band: no stronger chase and no hold from off.
    assert Family.STRONG_CHASE not in fams
    assert Family.POSITIVE_HOLD not in fams
    deferrals = sorted({o.start_s for o in fams[Family.DEFERRED_START]})
    assert deferrals == sorted(planning.DEFER_OFFSETS_S)
    # Each deferral either runs its minimum or keeps the gentle output on.
    assert {o.extension_s for o in fams[Family.DEFERRED_START]} == {0.0, None}
    assert all(o.intent.depth_k == -0.5 for o in fams[Family.DEFERRED_START])


def test_out_of_band_zone_gets_stronger_chase_and_no_deferral():
    fams = options_by_family(context([zone(temp=21.0, demand=True, chase=-1.0)]), "a")
    assert Family.STRONG_CHASE in fams
    assert {o.intent.depth_k for o in fams[Family.STRONG_CHASE]} == {-1.5}
    assert Family.DEFERRED_START not in fams


def test_running_zone_has_continuation_holds_and_modulated_stops():
    z = zone(current=run(-1.0), chase=-1.0, holds=(1.0, 1.5))
    fams = options_by_family(context([z]), "a")
    assert {
        Family.CONTINUE,
        Family.EARLIEST_STOP,
        Family.ZERO_HOLD,
        Family.POSITIVE_HOLD,
        Family.LOW_DELTA,
    } <= set(fams)
    held = {(o.settle or o.intent).depth_k for o in fams[Family.POSITIVE_HOLD]}
    assert held == {1.0, 1.5}
    # Each hold is reachable now or after finishing the commitment at -1.0.
    assert {o.intent.depth_k for o in fams[Family.POSITIVE_HOLD]} == {-1.0, 1.0, 1.5}
    # Earliest stop may bridge the commitment at a gentler depth (run-out).
    bridge_depths = {o.intent.depth_k for o in fams[Family.EARLIEST_STOP]}
    assert {-1.0, 0.0} <= bridge_depths
    assert Family.INACTION not in fams


def test_helper_variations_only_for_non_demand_zones_and_fans_for_dry_coils():
    a = zone("a", temp=21.2, demand=True)
    b = zone("b", temp=22.4)
    fams_b = options_by_family(context([a, b]), "b")
    assert Family.HELPER in fams_b
    assert Family.FAN_ASSIST in fams_b
    fams_a = options_by_family(context([a, b]), "a")
    assert Family.HELPER not in fams_a


@pytest.mark.parametrize(
    ("target", "restriction", "absent"),
    [
        ("b", Restriction.NO_HELPER, {Family.HELPER, Family.FAN_ASSIST}),
        ("b", Restriction.COIL_WET, {Family.FAN_ASSIST}),
        ("a", Restriction.SATURATED, {Family.LOW_DELTA}),
    ],
)
def test_restrictions_remove_families(target, restriction, absent):
    zones = {
        "a": zone("a", temp=21.2, demand=True, chase=-1.5),
        "b": zone("b", temp=22.4),
    }
    unrestricted = options_by_family(context(zones.values()), target)
    assert absent <= set(unrestricted)
    zones[target] = replace(zones[target], restrictions=frozenset({restriction}))
    fams = options_by_family(context(zones.values()), target)
    assert not absent & set(fams)
    assert Family.INACTION in fams


def test_shed_zone_may_only_stop_and_unactuated_zone_stays_as_is():
    shed = zone("s", temp=21.0, demand=True, current=run(-1.0), restrictions=(Restriction.SHED,))
    owned = zone("u", temp=24.0, current=run(-1.0), restrictions=(Restriction.NOT_ACTUATED,))
    ctx = context([shed, owned])
    assert set(options_by_family(ctx, "s")) == {Family.EARLIEST_STOP}
    assert {o.intent for o in planning.zone_options(ctx, ctx.zone("s"))} == {run(-1.0)}
    (as_is,) = planning.zone_options(ctx, ctx.zone("u"))
    assert as_is.family is Family.AS_IS and as_is.intent == run(-1.0)


def test_direction_off_offers_no_conditioning():
    ctx = context([zone(temp=21.0, demand=True)], direction=MODE_OFF)
    assert set(options_by_family(ctx, "a")) == {Family.INACTION}


def test_enumeration_is_heat_cool_symmetric():
    band = Band(21.7, 22.9)
    heat = context([zone(temp=21.4, demand=True, chase=-1.0, band=band)])
    mirrored = 2 * band.center - 21.4
    cool = context([zone(temp=mirrored, demand=True, chase=-1.0, band=band)], direction=MODE_COOL)
    assert sorted(map(repr, planning.zone_options(heat, heat.zone("a")))) == sorted(
        map(repr, planning.zone_options(cool, cool.zone("a")))
    )


def test_initial_enumeration_is_baseline_plus_single_zone_deviations():
    a = zone("a", temp=21.2, demand=True, baseline=run(-0.5))
    b = zone("b", temp=22.4)
    ctx = context([a, b])
    cands = list(planning.enumerate_plans(ctx))
    assert [c.family for c in cands].count(Family.BASELINE) == 1
    assert cands[0].family is Family.BASELINE
    # Single-zone deviations plus one house-wide stop (varied_zone None).
    assert {c.varied_zone for c in cands[1:]} == {None, "a", "b"}
    assert sum(c.varied_zone is None for c in cands[1:]) == 1
    assert all(c.direction == MODE_HEAT for c in cands)
    assert len({c.candidate_id for c in cands}) == len(cands)
    assert len(cands) <= planning.MAX_CANDIDATES
    # Never two compressor directions in one plan.
    for c in cands:
        kinds = {s.action.mode for steps in c.schedules.values() for s in steps}
        assert kinds <= {ZoneMode.OFF, ZoneMode.CONDITION, ZoneMode.FAN}


def test_baseline_and_current_flags_follow_first_actions():
    a = zone("a", temp=21.2, demand=True, current=OFF, baseline=run(-0.5))
    ctx = context([a])
    cands = list(planning.enumerate_plans(ctx))
    for c in cands:
        assert c.is_baseline == (c.first_actions["a"] == run(-0.5))
        assert c.is_current == (c.first_actions["a"] == OFF)


def test_context_rejects_inconsistent_inputs():
    with pytest.raises(ValueError):
        context([zone("a"), zone("a")])
    with pytest.raises(ValueError):
        replace(zone(), n_rooms=0)
