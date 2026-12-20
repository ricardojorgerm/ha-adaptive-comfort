"""Receding-horizon search, staged authority and budget (plan §7, §10).

These tests drive ``planning.plan`` with a small kinematic test model whose
answers are easy to reason about. Physical plan cases against the independent
oracle live in ``test_planning_oracle.py``.
"""

from __future__ import annotations

import copy
import math
from dataclasses import replace

import pytest

from custom_components.adaptive_comfort.core import planning, plant
from custom_components.adaptive_comfort.core.model import ZoneAction
from custom_components.adaptive_comfort.core.planning import (
    Fallback,
    Family,
    PlanningBudget,
    Restriction,
    Stage,
)
from custom_components.adaptive_comfort.core.types import MODE_COOL, MODE_HEAT
from tests.planning_support import (
    ALL_STAGES,
    BAND,
    FAN,
    HORIZON_S,
    NOW,
    OFF,
    FakeClock,
    Kinematic,
    context,
    mirror,
    run,
    zone,
)


def first(result, zid="a") -> ZoneAction:
    return result.first_actions[zid]


# --------------------------------------------------------------------------
# One model, one grid, common scenarios.
# --------------------------------------------------------------------------


def test_every_validated_candidate_sees_the_same_grid_and_scenarios():
    model = Kinematic({"a": 21.4, "b": 22.3}, {"a": -0.3, "b": -0.1})
    ctx = context(
        [zone("a", 21.4, demand=True, baseline=run(-0.5)), zone("b", 22.3)],
    )
    result = planning.plan(ctx, model)
    grids = {grid for _, _, grid in model.calls}
    assert grids == {result.grid_s}
    window = planning.decision_window_s(ctx, list(result.candidates.values()))
    assert result.grid_s[0] == 0.0 and result.grid_s[-1] == window
    assert planning.GRID_MID_MIN_SPAN_S <= window <= HORIZON_S
    assert len(result.grid_s) <= planning.GRID_MAX_POINTS
    by_candidate: dict[str, list[str]] = {}
    for cid, scenario, _ in model.calls:
        by_candidate.setdefault(cid, []).append(scenario)
    for cid in result.evaluations:
        assert sorted(by_candidate[cid]) == sorted(model.scenarios)
    # Screening uses the nominal scenario first for every candidate.
    assert all(scenarios[0] == "nominal" for scenarios in by_candidate.values())
    assert result.stats.rollouts == len(model.calls)


def test_scenario_spread_enters_the_score():
    model = Kinematic({"a": 21.4}, {"a": -0.3})
    ctx = context([zone("a", 21.4, demand=True, baseline=run(-0.5))])
    result = planning.plan(ctx, model)
    score = result.evaluations[result.chosen.candidate_id].score
    room = score.rooms["a"]
    assert room.worst_kh >= room.discomfort_kh
    assert len(room.scenario_kh) == len(model.scenarios)
    assert len(set(room.scenario_kh)) > 1
    assert score.weighted_spread_kh == pytest.approx(max(room.scenario_kh) - min(room.scenario_kh))


def test_helper_cannot_trade_room_harm_between_scenarios():
    class HelperWeather(Kinematic):
        def rollout(self, candidate, grid_s, scenario):
            out = super().rollout(candidate, grid_s, scenario)
            helper_runs = candidate.first_actions["b"].running
            end_c = 19.0 if scenario == "weak" else 24.5 if helper_runs else 22.3
            path = planning.RoomPath(
                grid_s, tuple(22.3 + (end_c - 22.3) * t / grid_s[-1] for t in grid_s)
            )
            return replace(out, paths={**out.paths, "b": path})

    ctx = context([zone("a", 21.3, demand=True, baseline=run(-0.5)), zone("b", baseline=run(-0.5))])
    model = HelperWeather({"a": 21.3, "b": 22.3}, {"a": -0.5, "b": 0.0})
    result = planning.plan(ctx, model)
    evaluation = result.evaluations[result.baseline.candidate_id]

    # Both plans share their coldest scenario. In milder weather only the helper overheats.
    assert evaluation.invalid_reason == "helper_harms_own_room:b"
    assert not result.shadow.first_actions["b"].running


def test_forecast_must_cover_every_zone_on_the_grid():
    class Broken(Kinematic):
        def rollout(self, candidate, grid_s, scenario):
            out = super().rollout(candidate, grid_s, scenario)
            if candidate.first_actions["a"] == run(-1.0):
                return planning.Rollout(paths={}, energy_wh=out.energy_wh)
            if candidate.first_actions["a"] == run(-0.5):
                path = out.paths["a"]
                bad = planning.RoomPath(path.times_s[:-1], path.temps_c[:-1])
                return planning.Rollout(paths={"a": bad}, energy_wh=out.energy_wh)
            return out

    model = Broken({"a": 21.0}, {"a": -0.3})
    ctx = context([zone("a", 21.0, demand=True, chase=-1.0, baseline=run(-1.0))])
    result = planning.plan(ctx, model)
    invalid = {cid: ev.invalid_reason for cid, ev in result.evaluations.items() if not ev.feasible}
    assert invalid and all(reason.startswith("forecast:") for reason in invalid.values())
    assert first(result).depth_k not in (-1.0, -0.5)


def test_non_finite_forecasts_invalidate_only_that_candidate():
    class Diverging(Kinematic):
        def rollout(self, candidate, grid_s, scenario):
            out = super().rollout(candidate, grid_s, scenario)
            if scenario == "strong" and candidate.first_actions["a"] == run(-1.5):
                return planning.Rollout(paths=out.paths, energy_wh=math.nan)
            return out

    model = Diverging({"a": 20.8}, {"a": -0.3})
    ctx = context([zone("a", 20.8, demand=True, chase=-1.0, baseline=run(-1.0))])
    result = planning.plan(ctx, model)
    rejected = [ev for ev in result.evaluations.values() if not ev.feasible]
    assert rejected
    assert all(ev.invalid_reason == "forecast:energy" for ev in rejected)
    assert result.fallback is None


def test_all_invalid_falls_back_to_the_conservative_baseline():
    class Dead(Kinematic):
        def rollout(self, candidate, grid_s, scenario):
            raise ValueError("singular")

    model = Dead({"a": 21.0}, {"a": -0.3})
    ctx = context([zone("a", 21.0, demand=True, baseline=run(-0.5))])
    result = planning.plan(ctx, model)
    assert result.fallback is Fallback.NO_FEASIBLE
    assert result.chosen is result.baseline
    assert first(result) == run(-0.5)
    assert result.ranked is None


# --------------------------------------------------------------------------
# Search: house stop, coordinate pass, heat/cool symmetry, order independence.
# --------------------------------------------------------------------------


def test_house_wide_stop_is_always_a_candidate():
    a = zone("a", 22.6, current=run(-0.5), demand=False)
    b = zone("b", 22.7, current=run(-0.5), demand=False)
    ctx = context([a, b], plant_clock=plant.PlantClock(compress_since=NOW - 3600.0))
    cands = planning.enumerate_plans(ctx)
    stops = [c for c in cands if c.varied_zone is None and c.family is Family.EARLIEST_STOP]
    assert len(stops) == 1
    assert all(c.first_actions[z] == OFF for c in stops for z in ("a", "b"))


def test_second_pass_combines_zone_changes_the_first_pass_cannot_reach():
    # Both rooms are cold and the controller's baseline starts neither.
    model = Kinematic({"a": 20.9, "b": 20.9}, {"a": -0.4, "b": -0.4})
    a = zone("a", 20.9, demand=True)
    b = zone("b", 20.9, demand=True)
    result = planning.plan(context([a, b]), model)
    assert first(result, "a").running and first(result, "b").running
    single_pass = planning.enumerate_plans(context([a, b]))
    assert result.chosen.candidate_id not in {c.candidate_id for c in single_pass}


@pytest.mark.parametrize("temp", [21.3, 22.6])
def test_decisions_mirror_between_heat_and_cool(temp):
    heat_model = Kinematic({"a": temp}, {"a": -0.4})
    cool_model = Kinematic({"a": mirror(temp)}, {"a": 0.4})
    heat = planning.plan(context([zone("a", temp, demand=temp < BAND.lo)]), heat_model)
    cool = planning.plan(
        context([zone("a", mirror(temp), demand=temp < BAND.lo)], direction=MODE_COOL),
        cool_model,
    )
    assert first(heat) == first(cool)
    h = heat.evaluations[heat.chosen.candidate_id].score
    c = cool.evaluations[cool.chosen.candidate_id].score
    assert h.weighted_kh == pytest.approx(c.weighted_kh)
    assert h.energy_wh == pytest.approx(c.energy_wh)


def test_zone_order_does_not_change_the_decision():
    model = Kinematic({"a": 21.2, "b": 22.0, "c": 22.8}, {"a": -0.5, "b": -0.2, "c": 0.1})
    zones = [
        zone("a", 21.2, demand=True, current=run(-0.5)),
        zone("b", 22.0),
        zone("c", 22.8, current=run(-0.5)),
    ]
    clock = plant.PlantClock(compress_since=NOW - 300.0)
    forward = planning.plan(context(zones, plant_clock=clock), model)
    backward = planning.plan(context(zones[::-1], plant_clock=clock), model)
    assert forward.first_actions == backward.first_actions
    assert forward.plan_id == backward.plan_id


def test_planning_is_pure_and_repeatable():
    model = Kinematic({"a": 21.2, "b": 22.4}, {"a": -0.5, "b": 0.0})
    ctx = context([zone("a", 21.2, demand=True), zone("b", 22.4, current=run(0.5))])
    frozen = copy.deepcopy(ctx)
    start = dict(model.start)
    one = planning.plan(ctx, model)
    two = planning.plan(ctx, model)
    assert ctx == frozen
    assert model.start == start
    assert one.chosen == two.chosen
    assert one.plan_id == two.plan_id
    assert {k: v.score for k, v in one.evaluations.items()} == {
        k: v.score for k, v in two.evaluations.items()
    }


# --------------------------------------------------------------------------
# Staged authority (plan §11 stage 6).
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("current", "demand", "baseline", "chosen", "stage"),
    [
        (run(-0.5), True, run(-0.5), run(-0.5), None),
        (run(-0.5), True, run(-0.5), OFF, Stage.STOP_HOLD),
        (run(-0.5), True, run(-0.5), run(1.0), Stage.STOP_HOLD),
        (run(-0.5), False, OFF, run(0.0), Stage.STOP_HOLD),
        (OFF, True, run(-0.5), OFF, Stage.START_TIMING),
        (OFF, True, OFF, run(-0.5), Stage.START_TIMING),
        (OFF, True, run(-1.0), run(-0.5), Stage.START_TIMING),
        (OFF, False, OFF, run(-0.5), Stage.COORDINATION),
        (OFF, False, OFF, FAN, Stage.COORDINATION),
        (FAN, False, FAN, OFF, Stage.COORDINATION),
    ],
)
def test_required_stage_by_kind_of_deviation(current, demand, baseline, chosen, stage):
    z = zone(current=current, demand=demand, baseline=baseline)
    assert planning.required_stage(z, baseline, chosen) is stage


def overshooting_running_room():
    # Heating, near the upper edge and still rising: the policy keeps running.
    model = Kinematic({"a": 22.8}, {"a": 0.1})
    clock = plant.PlantClock(compress_since=NOW - 3600.0)
    return model, clock


def test_stop_needs_stop_hold_authority():
    model, clock = overshooting_running_room()
    gated = zone("a", 22.8, current=run(-0.5), demand=True, stages=())
    result = planning.plan(context([gated], plant_clock=clock), model)
    assert first(result) == run(-0.5)
    assert not first(result.shadow).running
    assert result.unauthorized[result.shadow.candidate_id] == {"a": Stage.STOP_HOLD}

    trusted = replace(gated, stages=frozenset({Stage.STOP_HOLD}))
    result = planning.plan(context([trusted], plant_clock=clock), model)
    assert first(result) == first(result.shadow)
    assert not first(result).running


def test_efficiency_needs_efficiency_stage_and_trusted_energy():
    # In band and flat: running or not is comfort-neutral, only Wh differ.
    model = Kinematic({"a": 22.3}, {"a": 0.0}, rate=lambda d: 0.0)
    clock = plant.PlantClock(compress_since=NOW - 3600.0)
    base = zone("a", 22.3, current=run(-0.5), stages={Stage.STOP_HOLD})
    no_stage = planning.plan(context([base], plant_clock=clock), model)
    assert first(no_stage) == run(-0.5)
    full = replace(base, stages=ALL_STAGES)
    untrusted = planning.plan(context([full], plant_clock=clock, energy_trusted=False), model)
    assert first(untrusted) == run(-0.5)
    trusted = planning.plan(context([full], plant_clock=clock), model)
    assert first(trusted) == OFF


def test_comfort_deviation_does_not_need_efficiency_authority():
    # Baseline keeps heating an overshooting room; stopping is comfort-driven.
    model, clock = overshooting_running_room()
    z = zone("a", 22.8, current=run(-0.5), demand=True, stages={Stage.STOP_HOLD})
    result = planning.plan(context([z], plant_clock=clock, energy_trusted=False), model)
    assert not first(result).running


# --------------------------------------------------------------------------
# Budget (plan §10): overruns drop speculation, never the conservative option.
# --------------------------------------------------------------------------


def ticking_model(clock: FakeClock, cost_s: float) -> Kinematic:
    def advance(_candidate, _scenario):
        clock.t += cost_s

    return Kinematic({"a": 21.3, "b": 22.2}, {"a": -0.4, "b": -0.1}, on_rollout=advance)


def two_room_context():
    return context([zone("a", 21.3, demand=True, baseline=run(-0.5)), zone("b", 22.2)])


def test_deadline_truncates_speculative_search_but_validates_baseline():
    clock = FakeClock()
    model = ticking_model(clock, cost_s=0.01)
    budget = PlanningBudget(deadline_s=0.1, max_rollouts=10_000, clock=clock)
    result = planning.plan(two_room_context(), model, budget=budget)
    assert result.stats.truncated
    assert result.stats.rollouts <= 11
    assert result.baseline.candidate_id in result.evaluations
    assert result.fallback is None
    unbounded = planning.plan(two_room_context(), Kinematic(model.start, model.drift_k_h))
    assert unbounded.stats.rollouts > result.stats.rollouts
    assert not unbounded.stats.truncated


def test_budget_during_baseline_helper_check_cannot_select_house_stop():
    ctx = context([zone("a", 21.3, demand=True, baseline=run(-0.5)), zone("b", baseline=run(-0.5))])
    model = Kinematic({"a": 21.3, "b": 22.3}, {"a": -0.4, "b": 0.0})
    # Enough for baseline and house stop, but not demand alone (helper released).
    budget = PlanningBudget(max_rollouts=2 * len(model.scenarios))
    result = planning.plan(ctx, model, budget=budget)
    assert result.stats.truncated
    assert result.chosen is result.baseline
    assert result.fallback is Fallback.BUDGET
    assert result.ranked is None
    assert result.baseline.candidate_id not in result.evaluations


def test_rollout_cap_is_respected():
    model = Kinematic({"a": 21.3, "b": 22.2}, {"a": -0.4, "b": -0.1})
    result = planning.plan(two_room_context(), model, budget=PlanningBudget(max_rollouts=20))
    assert len(model.calls) <= 20
    assert result.stats.truncated


def test_no_time_at_all_returns_the_unvalidated_baseline():
    clock = FakeClock()
    clock.t = 5.0
    model = ticking_model(clock, cost_s=0.0)
    budget = PlanningBudget(deadline_s=0.0, clock=clock)
    result = planning.plan(two_room_context(), model, budget=budget)
    assert result.fallback is Fallback.BUDGET
    assert result.chosen is result.baseline
    assert not model.calls


# --------------------------------------------------------------------------
# Families reaching the planner: equilibrium, wet coil, noise, starts.
# --------------------------------------------------------------------------


def test_equilibrium_depth_is_enumerated_and_verified():
    z = zone("a", 22.3, current=run(-0.5), equilibrium=0.5)
    ctx = context([z], plant_clock=plant.PlantClock(compress_since=NOW - 3600.0))
    fams = {o.family for o in planning.zone_options(ctx, z)}
    assert Family.EQUILIBRIUM in fams
    saturated = replace(z, restrictions=frozenset({Restriction.SATURATED}))
    assert Family.EQUILIBRIUM not in {o.family for o in planning.zone_options(ctx, saturated)}
    with pytest.raises(ValueError):
        replace(z, equilibrium_depth_k=0.3)
    with pytest.raises(ValueError):
        replace(z, equilibrium_depth_k=3.5)


@pytest.mark.parametrize("current", [OFF, run(-0.5)])
def test_quiet_night_equilibrium_requires_own_demand(current):
    sleeper = zone(current=current, equilibrium=0.5, restrictions=(Restriction.NO_HELPER,))
    ctx = context([sleeper], fan_assist=True)
    options = planning.zone_options(ctx, sleeper)
    assert Family.EQUILIBRIUM not in {o.family for o in options}
    assert options == (planning.released_option(sleeper),)

    demand = replace(sleeper, demand=True)
    assert Family.EQUILIBRIUM in {
        o.family for o in planning.zone_options(context([demand]), demand)
    }


def test_schedule_costs_count_starts_noise_and_wet_coil():
    a = zone("a", 22.3, baseline=FAN, coil_wet_until_s=600.0)
    b = zone("b", 23.4, demand=True, baseline=run(-0.5), occupied=False)
    ctx = context([a, b], direction=MODE_COOL)
    cand = planning.enumerate_plans(ctx)[0]
    assert cand.family is Family.BASELINE
    costs = planning.schedule_costs(ctx, cand, HORIZON_S)
    assert costs.starts == 1  # one compressor start; the fan is not a start
    assert costs.wet_coil_min == pytest.approx(10.0)
    # Occupied fan minutes only; the vacant room's run is silent to occupants.
    assert costs.noise_min == pytest.approx(planning.FAN_ASSIST_S / 60.0)
    assert costs.direction_changes == 0
    reversed_ctx = replace(ctx, previous_direction=MODE_HEAT)
    assert planning.schedule_costs(reversed_ctx, cand, HORIZON_S).direction_changes == 1


def test_wet_coil_starts_when_a_planned_cooling_run_ends():
    a = zone("a", 23.4, demand=True, current=run(-0.5), baseline=run(-0.5))
    ctx = context(
        [a], direction=MODE_COOL, plant_clock=plant.PlantClock(compress_since=NOW - 3600.0)
    )
    stop = next(o for o in planning.zone_options(ctx, a) if o.family is Family.EARLIEST_STOP)
    cand = planning.compose(ctx, {"a": stop})
    fan_after = replace(
        cand,
        schedules={
            "a": (
                planning.ZoneStep(0.0, run(-0.5)),
                planning.ZoneStep(300.0, FAN),
                planning.ZoneStep(3600.0, OFF),
            )
        },
    )
    assert planning.schedule_costs(ctx, fan_after, HORIZON_S).wet_coil_min == pytest.approx(30.0)
