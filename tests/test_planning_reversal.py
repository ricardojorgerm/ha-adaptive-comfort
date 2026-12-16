"""Reversal after overshoot (plan §7 step 8), on the kinematic test model.

A reversal must run the current direction out legally, wait for the trigger
room's own restart guards, and beat staying (passive recovery, stopping
helpers, reducing drive) in the trigger room under every common scenario
without costing a sibling. A real rail breach keeps an escape path.
"""

from __future__ import annotations

import copy

import pytest

from custom_components.adaptive_comfort.core import planning, plant
from custom_components.adaptive_comfort.core.planning import (
    PlanningBudget,
    Restriction,
    ReversalReason,
)
from custom_components.adaptive_comfort.core.response import ZoneMode
from custom_components.adaptive_comfort.core.types import MODE_COOL, MODE_HEAT
from tests.planning_support import (
    LIMITS,
    NOW,
    OFF,
    Kinematic,
    context,
    mirror,
    run,
    zone,
)

OPPOSITE = {MODE_HEAT: MODE_COOL, MODE_COOL: MODE_HEAT}


def oriented(direction: str, temp: float) -> float:
    return temp if direction == MODE_HEAT else mirror(temp)


def assess(model, ctx, budget=None):
    stay = planning.plan(ctx, model)
    return stay, planning.assess_reversal(ctx, model, stay, budget=budget)


def solar_overshoot(direction=MODE_HEAT, *, spill=0.0, sibling=22.2, warm=23.6, gain=0.4):
    """Room a drifts past the far edge on its own; nothing runs."""
    sign = 1.0 if direction == MODE_HEAT else -1.0
    model = Kinematic(
        {"a": oriented(direction, warm), "b": oriented(direction, sibling)},
        {"a": sign * gain, "b": -sign * 0.1},
        spill=spill,
    )
    ctx = context(
        [zone("a", model.start["a"]), zone("b", model.start["b"])],
        direction=direction,
        previous_direction=direction,
    )
    return model, ctx


# --------------------------------------------------------------------------
# Verdicts.
# --------------------------------------------------------------------------


@pytest.mark.parametrize("direction", [MODE_HEAT, MODE_COOL])
def test_sustained_gain_in_the_trigger_room_justifies_reversal(direction):
    model, ctx = solar_overshoot(direction)
    _, verdict = assess(model, ctx)
    assert verdict.reason is ReversalReason.JUSTIFIED and verdict.justified
    assert verdict.trigger_zone == "a"
    assert min(verdict.gain_kh) > planning.COMFORT_TOLERANCE_KH
    assert len(verdict.gain_kh) == len(model.scenarios)
    assert verdict.sibling_harm_kh <= planning.COMFORT_TOLERANCE_KH
    reverse = verdict.reverse
    assert reverse is not None and reverse.direction == OPPOSITE[direction]
    assert reverse.handoff is None  # nothing ran: the opposite start is legal now
    assert verdict.restart_s == 0.0
    assert reverse.first_actions["a"].running


def test_heat_and_cool_verdicts_mirror():
    verdicts = [assess(*solar_overshoot(d))[1] for d in (MODE_HEAT, MODE_COOL)]
    assert verdicts[0].reason is verdicts[1].reason
    assert verdicts[0].gain_kh == pytest.approx(verdicts[1].gain_kh)
    assert verdicts[0].restart_s == verdicts[1].restart_s


@pytest.mark.parametrize("direction", [MODE_HEAT, MODE_COOL])
def test_passive_recovery_before_the_legal_restart_keeps_the_direction(direction):
    # Room a overshoots while its own run is committed. The earliest reversal
    # is its plant run-out plus its own min_off; by then it has recovered.
    sign = 1.0 if direction == MODE_HEAT else -1.0
    started = NOW - 300.0
    model = Kinematic({"a": oriented(direction, 23.1)}, {"a": -sign * 1.0})
    ctx = context(
        [
            zone(
                "a",
                model.start["a"],
                current=run(-0.5),
                clock=plant.ZoneClock(on=True, since=started, starts=(started,)),
            )
        ],
        direction=direction,
        plant_clock=plant.PlantClock(compress_since=started),
    )
    stay, verdict = assess(model, ctx)
    assert verdict.trigger_zone == "a"
    assert verdict.reason is ReversalReason.WITHIN_UNCERTAINTY and not verdict.justified
    reverse = verdict.reverse
    assert reverse is not None and reverse.handoff is not None
    plant_release = LIMITS.min_on_s - 300.0
    assert reverse.handoff.at_s == plant_release
    assert verdict.restart_s == plant_release + LIMITS.min_off_s
    steps = reverse.schedules["a"]
    assert [(s.at_s, s.action.mode) for s in steps] == [
        (0.0, ZoneMode.CONDITION),
        (plant_release, ZoneMode.OFF),
        (verdict.restart_s, ZoneMode.CONDITION),
        *[(s.at_s, s.action.mode) for s in steps[3:]],
    ]
    assert reverse.direction_at(0.0) == direction
    assert reverse.direction_at(verdict.restart_s) == OPPOSITE[direction]
    # The verdict is diagnostic: the stay plan is untouched.
    assert stay.chosen.direction == direction


@pytest.mark.parametrize("direction", [MODE_HEAT, MODE_COOL])
def test_reversal_that_chills_a_sibling_is_rejected(direction):
    model, ctx = solar_overshoot(direction, spill=0.5, sibling=21.8)
    _, verdict = assess(model, ctx)
    assert min(verdict.gain_kh) > planning.COMFORT_TOLERANCE_KH
    assert verdict.reason is ReversalReason.SIBLING_HARM and not verdict.justified
    assert verdict.sibling_harm_kh > planning.COMFORT_TOLERANCE_KH


@pytest.mark.parametrize("direction", [MODE_HEAT, MODE_COOL])
def test_rail_breach_keeps_an_escape_path_despite_sibling_cost(direction):
    model, ctx = solar_overshoot(direction, spill=0.5, sibling=21.8, warm=26.0, gain=0.6)
    stay, verdict = assess(model, ctx)
    assert stay.score().severe_kh > planning.SEVERE_TOLERANCE_KH
    assert verdict.reason is ReversalReason.SEVERE_ESCAPE and verdict.justified
    assert verdict.sibling_harm_kh > planning.COMFORT_TOLERANCE_KH


def test_no_overshoot_no_reversal():
    model, ctx = solar_overshoot(warm=22.5, gain=0.0)
    _, verdict = assess(model, ctx)
    assert verdict.reason is ReversalReason.NO_OVERSHOOT
    assert verdict.rollouts == 0 and verdict.reverse is None


@pytest.mark.parametrize("restriction", [Restriction.SHED, Restriction.NOT_ACTUATED])
def test_trigger_we_may_not_start_is_ineligible(restriction):
    model, ctx = solar_overshoot()
    restricted = zone("a", model.start["a"], restrictions={restriction})
    ctx = context([restricted, ctx.zone("b")], direction=MODE_HEAT)
    _, verdict = assess(model, ctx)
    assert verdict.reason is ReversalReason.INELIGIBLE and verdict.trigger_zone == "a"


def test_user_owned_running_head_blocks_any_reversal():
    # A head we do not own keeps the plant in the current direction.
    model, ctx = solar_overshoot()
    owned_elsewhere = zone(
        "b", model.start["b"], current=run(-0.5), restrictions={Restriction.NOT_ACTUATED}
    )
    ctx = context([ctx.zone("a"), owned_elsewhere], direction=MODE_HEAT)
    assert planning.reversal_candidates(ctx, "a") == []
    _, verdict = assess(model, ctx)
    assert verdict.reason is ReversalReason.INELIGIBLE


def test_exhausted_budget_is_unverified_never_justified():
    model, ctx = solar_overshoot()
    stay = planning.plan(ctx, model)
    verdict = planning.assess_reversal(ctx, model, stay, budget=PlanningBudget(deadline_s=0.0))
    assert verdict.reason is ReversalReason.UNVERIFIED and not verdict.justified


def test_invalid_reversal_forecasts_are_unverified():
    model, ctx = solar_overshoot()
    stay = planning.plan(ctx, model)

    def refuse_reversals(candidate, _scenario):
        if candidate.family is planning.Family.REVERSAL:
            raise planning.InvalidForecast("forecast:invalid_values:a")

    model.on_rollout = refuse_reversals
    verdict = planning.assess_reversal(ctx, model, stay)
    assert verdict.reason is ReversalReason.UNVERIFIED


# --------------------------------------------------------------------------
# Candidates, costs and purity.
# --------------------------------------------------------------------------


def test_reversal_candidates_pay_one_direction_change_and_one_start():
    model, ctx = solar_overshoot()
    stay = planning.plan(ctx, model)
    verdict = planning.assess_reversal(ctx, model, stay)
    reverse = verdict.reverse
    assert reverse is not None and reverse.family is planning.Family.REVERSAL
    costs = planning.schedule_costs(ctx, reverse, 4 * 3600.0)
    assert costs.direction_changes == 1
    assert costs.starts == 1


def test_assessment_is_pure_and_repeatable():
    model, ctx = solar_overshoot(spill=0.2)
    stay = planning.plan(ctx, model)
    frozen = copy.deepcopy((ctx, stay))
    first = planning.assess_reversal(ctx, model, stay)
    second = planning.assess_reversal(ctx, model, stay)
    assert (ctx, stay) == frozen
    assert first.diagnostics() == second.diagnostics()
    assert first.diagnostics()["reason"] == first.reason.value


def test_assessment_needs_the_stay_plan_context():
    model, ctx = solar_overshoot()
    stay = planning.plan(ctx, model)
    with pytest.raises(ValueError):
        planning.assess_reversal(context([], direction="off"), model, stay)


def test_running_zones_cannot_be_relabelled_to_the_opposite_direction():
    with pytest.raises(ValueError):
        context([zone("a", current=run(-0.5))], direction=MODE_COOL, previous_direction=MODE_HEAT)
    # The same zones off are a legitimate opposite-direction context.
    context([zone("a", current=OFF)], direction=MODE_COOL, previous_direction=MODE_HEAT)


# --------------------------------------------------------------------------
# Sustain clock.
# --------------------------------------------------------------------------


def verdict(reason, trigger="a"):
    return planning.ReversalVerdict(reason, trigger)


def test_watch_requires_a_sustained_verdict_for_the_same_trigger():
    watch = planning.ReversalWatch().update(verdict(ReversalReason.JUSTIFIED), NOW)
    assert not watch.due(NOW + planning.REVERSAL_SUSTAIN_S - 1.0)
    watch = watch.update(verdict(ReversalReason.JUSTIFIED), NOW + 300.0)
    assert watch.since_ts == NOW
    assert watch.due(NOW + planning.REVERSAL_SUSTAIN_S)


def test_watch_clears_when_the_trigger_changes_or_the_verdict_lapses():
    watch = planning.ReversalWatch().update(verdict(ReversalReason.JUSTIFIED), NOW)
    moved = watch.update(verdict(ReversalReason.JUSTIFIED, "b"), NOW + 500.0)
    assert moved.trigger_zone == "b" and moved.since_ts == NOW + 500.0
    assert not moved.due(NOW + planning.REVERSAL_SUSTAIN_S)
    lapsed = watch.update(verdict(ReversalReason.WITHIN_UNCERTAINTY), NOW + 60.0)
    assert lapsed == planning.ReversalWatch() and not lapsed.due(NOW + 1e6)


def test_severe_escape_is_due_at_once():
    watch = planning.ReversalWatch().update(verdict(ReversalReason.SEVERE_ESCAPE), NOW)
    assert watch.due(NOW)


@pytest.mark.parametrize(
    "raw",
    [
        None,
        [],
        {"trigger": "a"},
        {"trigger": 3, "since_ts": NOW},
        {"trigger": "a", "since_ts": "x"},
    ],
)
def test_watch_restore_rejects_corrupt_state(raw):
    assert planning.ReversalWatch.from_dict(raw) == planning.ReversalWatch()


def test_watch_round_trips():
    watch = planning.ReversalWatch().update(verdict(ReversalReason.SEVERE_ESCAPE), NOW)
    assert planning.ReversalWatch.from_dict(watch.to_dict()) == watch


# --------------------------------------------------------------------------
# Common-grid comparison of plans made under different contexts.
# --------------------------------------------------------------------------


def test_candidates_from_different_contexts_share_one_grid_and_scenarios():
    model, ctx = solar_overshoot()
    stay = planning.plan(ctx, model)
    reverse = planning.reversal_candidates(ctx, "a")[0]
    model.calls.clear()
    compared = planning.evaluate_candidates(ctx, model, [stay.chosen, reverse, stay.chosen])
    assert {grid for _, _, grid in model.calls} == {compared.grid_s}
    assert set(compared.evaluations) == {stay.chosen.candidate_id, reverse.candidate_id}
    assert compared.rollouts == 2 * len(model.scenarios) == len(model.calls)
    assert compared.score(reverse) is not None and not compared.truncated
