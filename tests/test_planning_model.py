"""The planner on the real coupled model (``core.model``).

``ModelForecaster`` and ``to_action_plan`` are the only bridge between the
planner's legal schedules and the model's timed action plans; these tests pin
that bridge, the equilibrium-depth helpers, and an end-to-end plan on a
realistic house without mutating the model.
"""

from __future__ import annotations

import math
from dataclasses import replace

import pytest

from custom_components.adaptive_comfort.core import model as M
from custom_components.adaptive_comfort.core import planning, plant
from custom_components.adaptive_comfort.core.model import ZoneAction
from custom_components.adaptive_comfort.core.planning import (
    Band,
    BandSchedule,
    Fallback,
    PlanningContext,
    Stage,
    ZoneContext,
)
from custom_components.adaptive_comfort.core.response import DepthOption, Direction
from custom_components.adaptive_comfort.core.types import MODE_COOL, MODE_HEAT
from tests import model_support as ms

BAND = Band(21.7, 22.9)
LIMITS = plant.GuardLimits(min_on_s=900.0, min_off_s=1800.0)
OFF = ZoneAction.off()


def run(depth: float) -> ZoneAction:
    return ZoneAction.condition(depth)


def house(temps: dict[str, float], outdoor_c: float, steps: int = 5) -> M.HouseModel:
    topo = ms.topology([ms.zone("west", 14.0), ms.zone("east", 12.0), ms.zone("office", 9.0)])
    model, feed = ms.started(topo, temps, outdoor_c=outdoor_c)
    for _ in range(steps):
        assert feed.step(model, temps).accepted
    return model


def zone_context(snapshot: M.ModelSnapshot, zid: str, *, baseline=OFF, demand=False):
    temp = snapshot.air(snapshot.topology.sensed_index(zid))
    return ZoneContext(
        zone_id=zid,
        n_rooms=1,
        temp_c=temp,
        bands=BandSchedule.constant(BAND),
        occupied=True,
        demand=demand,
        current=OFF,
        baseline=baseline,
        clock=plant.ZoneClock(on=False, since=snapshot.ts - 7200.0),
        chase_floor_k=-1.0,
        hold_depths_k=(1.0,),
        restrictions=frozenset(),
        stages=frozenset(Stage),
    )


def context(snapshot: M.ModelSnapshot, zones, direction=MODE_HEAT) -> PlanningContext:
    return PlanningContext(
        now_ts=snapshot.ts,
        direction=direction,
        zones=tuple(zones),
        rails=Band(18.8, 26.2),
        limits=LIMITS,
        plant_clock=plant.PlantClock(),
        coil_dry_s=1800.0,
        horizon_s=4 * 3600.0,
        energy_trusted=True,
    )


def winter() -> tuple[M.HouseModel, PlanningContext, planning.ModelForecaster]:
    model = house({"west": 20.6, "east": 22.2, "office": 21.9}, outdoor_c=6.0)
    snapshot = model.snapshot()
    ctx = context(
        snapshot,
        [
            zone_context(snapshot, "west", baseline=run(-0.5), demand=True),
            zone_context(snapshot, "east"),
            zone_context(snapshot, "office"),
        ],
    )
    return model, ctx, planning.ModelForecaster(snapshot, M.persistence_inputs(snapshot))


# --------------------------------------------------------------------------
# Schedule → model action plan.
# --------------------------------------------------------------------------


def test_planning_scenarios_are_model_scenarios():
    assert set(planning.PLANNING_SCENARIOS) <= set(M.SCENARIO_NAMES)
    assert planning.PLANNING_SCENARIOS[0] == "nominal"


def test_action_plan_reproduces_every_legal_schedule():
    _, ctx, _ = winter()
    horizon = ctx.horizon_s
    for candidate in planning.enumerate_plans(ctx):
        action_plan = planning.to_action_plan(candidate)
        assert action_plan.label == candidate.family.value
        runs = any(s.action.running for steps in candidate.schedules.values() for s in steps)
        assert action_plan.steps[0].direction == (Direction.HEAT if runs else None)
        segments = action_plan.segments(candidate.schedules, horizon)
        assert [s.start_s for s in segments] == [0.0, *candidate.transitions_s]
        for segment in segments:
            for zid in candidate.schedules:
                expected = candidate.action_at(zid, segment.start_s)
                assert segment.actions[zid] == expected


def test_off_and_fan_plans_carry_no_compressor_direction():
    _, ctx, _ = winter()
    stop = next(c for c in planning.enumerate_plans(ctx) if c.family is planning.Family.INACTION)
    action_plan = planning.to_action_plan(stop)
    assert action_plan.steps[0].direction is None
    assert all(a.mode is M.ZoneMode.OFF for _, a in action_plan.steps[0].actions)


def test_reversal_hands_the_plant_over_once_every_head_is_off():
    model = house({"west": 23.4, "east": 22.2, "office": 21.9}, outdoor_c=14.0)
    snapshot = model.snapshot()
    started = snapshot.ts - 300.0
    west = replace(
        zone_context(snapshot, "west", baseline=run(-0.5)),
        current=run(-0.5),
        clock=plant.ZoneClock(on=True, since=started, starts=(started,)),
    )
    ctx = replace(
        context(snapshot, [west, zone_context(snapshot, "east"), zone_context(snapshot, "office")]),
        plant_clock=plant.PlantClock(compress_since=started),
    )
    reverse = planning.reversal_candidates(ctx, "west")[0]
    assert reverse.handoff is not None
    segments = planning.to_action_plan(reverse).segments(reverse.schedules, ctx.horizon_s)
    before = [s for s in segments if s.end_s <= reverse.handoff.at_s]
    after = [s for s in segments if s.start_s >= reverse.handoff.at_s]
    assert before and all(s.direction is Direction.HEAT for s in before)
    assert after and all(s.direction is Direction.COOL for s in after)
    assert not after[0].active_set  # every head is off at the handoff
    horizon_s = 3 * 3600.0
    grid = sorted({0.0, horizon_s, *(t for t in reverse.transitions_s if t < horizon_s)})
    trajectory = M.forecast(
        snapshot, M.persistence_inputs(snapshot), planning.to_action_plan(reverse), grid
    )
    assert trajectory.valid, trajectory.reasons


# --------------------------------------------------------------------------
# Forecaster.
# --------------------------------------------------------------------------


def test_plan_on_the_real_model_is_valid_deterministic_and_pure():
    model, ctx, forecaster = winter()
    before = model.to_dict()
    # Wall time is hardware-bound; determinism is checked without a deadline.
    unbounded = planning.PlanningBudget(deadline_s=math.inf)
    result = planning.plan(ctx, forecaster, budget=unbounded)
    again = planning.plan(ctx, forecaster, budget=unbounded)
    assert model.to_dict() == before
    assert result.fallback is None and not result.stats.truncated
    assert result.plan_id == again.plan_id
    assert result.scenarios == planning.PLANNING_SCENARIOS
    assert result.first_actions["west"].running  # the cold room is conditioned now
    # Every finalist was rolled through every scenario on one common grid.
    for evaluation in result.evaluations.values():
        assert evaluation.score is not None
        assert len(evaluation.score.rooms["west"].scenario_kh) == len(result.scenarios)
    assert result.diagnostics()["plan_id"] == result.plan_id


def test_rollout_paths_match_the_model_forecast():
    _, ctx, forecaster = winter()
    candidate = planning.enumerate_plans(ctx)[0]
    grid = (0.0, 60.0, 900.0, 3600.0)
    rollout = forecaster.rollout(candidate, grid, "weak_delivery")
    trajectory = M.forecast(
        forecaster.snapshot,
        forecaster.inputs,
        planning.to_action_plan(candidate),
        grid,
        uncertainty=False,
        scenario="weak_delivery",
    )
    assert set(rollout.paths) == {"west", "east", "office"}
    for zid, path in rollout.paths.items():
        assert path.times_s == grid
        assert path.temps_c == trajectory.zones[zid].temp_c
    assert rollout.energy_wh == trajectory.electrical_wh[-1] > 0.0


def test_invalid_model_trajectory_is_an_invalid_forecast(monkeypatch):
    _, ctx, forecaster = winter()
    real = M.forecast

    def broken(*args, **kwargs):
        trajectory = real(*args, **kwargs)
        return replace(trajectory, valid=False, reasons=("proxy:x", "invalid_values:west"))

    monkeypatch.setattr(M, "forecast", broken)
    with pytest.raises(planning.InvalidForecast) as raised:
        forecaster.rollout(planning.enumerate_plans(ctx)[0], (0.0, 600.0), "nominal")
    assert raised.value.reason == "forecast:invalid_values:west"
    result = planning.plan(ctx, forecaster)
    assert result.fallback is Fallback.NO_FEASIBLE
    assert result.chosen.candidate_id == result.baseline.candidate_id


def test_realistic_house_cost_is_bounded_by_rollouts_not_hardware():
    # Wall time is hardware-bound (the model rollout dominates); the planner's
    # own bound is the rollout count, which is machine-independent.
    _, ctx, forecaster = winter()
    result = planning.plan(ctx, forecaster, budget=planning.PlanningBudget(deadline_s=math.inf))
    assert not result.stats.truncated
    assert result.stats.rollouts <= planning.PlanningBudget().max_rollouts
    assert result.stats.screened <= planning.MAX_POOL
    assert len(result.grid_s) <= planning.GRID_MAX_POINTS


def test_deadline_ranks_only_the_validated_mandatory_plans():
    """Time advances one unit per rollout; the deadline falls right after the
    mandatory plans finish every scenario, so nothing else can be validated."""
    _, ctx, forecaster = winter()
    rolled = 0

    class Timed:
        scenarios = forecaster.scenarios

        def rollout(self, *args):
            nonlocal rolled
            rolled += 1
            return forecaster.rollout(*args)

    mandatory_rollouts = 2 * len(forecaster.scenarios)
    budget = planning.PlanningBudget(deadline_s=mandatory_rollouts, clock=lambda: float(rolled))
    result = planning.plan(ctx, Timed(), budget=budget)
    assert result.stats.truncated
    assert result.stats.rollouts == mandatory_rollouts
    mandatory = {result.baseline.candidate_id, planning.enumerate_plans(ctx)[1].candidate_id}
    assert set(result.evaluations) == mandatory
    assert result.chosen.candidate_id in mandatory


# --------------------------------------------------------------------------
# Equilibrium depth.
# --------------------------------------------------------------------------


def option(depth: float, expected: float, *, saturated: bool = False) -> DepthOption:
    return DepthOption(
        requested_k=depth,
        depth_k=depth,
        saturated=saturated,
        duty=1.0,
        duty_sigma=0.1,
        rate_k_h=abs(expected),
        rate_sigma_log=0.2,
        expected_k_h=expected,
        electrical_w=400.0,
        support=5.0,
    )


HEAT_OPTIONS = (option(-1.0, 3.0), option(0.0, 2.0), option(0.5, 1.5), option(1.0, 1.1))


def test_equilibrium_picks_the_balancing_depth():
    assert planning.equilibrium_depth_k(HEAT_OPTIONS, 1.45, MODE_HEAT) == 0.5
    mirrored = tuple(replace(o, expected_k_h=-o.expected_k_h) for o in HEAT_OPTIONS)
    assert planning.equilibrium_depth_k(mirrored, -1.45, MODE_COOL) == 0.5


def test_equilibrium_ties_prefer_the_gentler_depth_in_both_directions():
    tied = (option(0.0, 2.0), option(0.5, 1.6))
    assert planning.equilibrium_depth_k(tied, 1.8, MODE_HEAT) == 0.5
    mirrored = tuple(replace(o, expected_k_h=-o.expected_k_h) for o in tied)
    assert planning.equilibrium_depth_k(mirrored, -1.8, MODE_COOL) == 0.5


@pytest.mark.parametrize(
    ("options", "required", "direction"),
    [
        (HEAT_OPTIONS, -1.0, MODE_HEAT),  # the room would warm on its own
        (HEAT_OPTIONS, 1.5, MODE_COOL),  # load points the other way
        (HEAT_OPTIONS, 0.4, MODE_HEAT),  # gentlest option still too strong
        ((option(0.5, 1.5, saturated=True),), 1.5, MODE_HEAT),  # clipped
        ((option(3.5, 1.5),), 1.5, MODE_HEAT),  # reserved for observed excess
        ((), 1.5, MODE_HEAT),
    ],
)
def test_no_equilibrium_without_a_balancing_unsaturated_option(options, required, direction):
    assert planning.equilibrium_depth_k(options, required, direction) is None


def test_model_equilibrium_uses_required_delivery_and_attainable_options():
    model = house({"west": 21.0, "east": 21.0, "office": 21.0}, outdoor_c=13.5)
    snapshot = model.snapshot()
    inputs = M.persistence_inputs(snapshot)
    required = M.required_delivery_k_h(snapshot, inputs, "east")
    options = snapshot.attainable("east", Direction.HEAT, inputs.limits.get("east"))
    expected = planning.equilibrium_depth_k(options, required, MODE_HEAT)
    assert expected is not None
    assert planning.model_equilibrium_depth_k(snapshot, inputs, "east", MODE_HEAT) == expected
    assert planning.model_equilibrium_depth_k(snapshot, inputs, "east", MODE_COOL) is None
