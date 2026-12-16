"""Relaxed-timer simulations and user status (plan §9), on the kinematic model.

``evaluate_timers`` re-plans with exactly one user timer relaxed, keeps every
equipment guard, the initial state, the scenarios and the competing rooms,
and reports per-scenario avoidable discomfort. It never issues the relaxed
action. ``zone_status`` explains, per room, what runs and why a request waits.
"""

from __future__ import annotations

import copy
import json
from dataclasses import replace

import pytest

from custom_components.adaptive_comfort.core import advice, planning, plant
from custom_components.adaptive_comfort.core.advice import (
    Finding,
    PendingReason,
    RuntimeFacts,
    Suppression,
    TimerAdvisor,
    UserTimer,
)
from custom_components.adaptive_comfort.core.planning import (
    GateReason,
    GateResult,
    Restriction,
    Stage,
)
from custom_components.adaptive_comfort.core.response import ZoneMode
from custom_components.adaptive_comfort.core.types import MODE_COOL, MODE_HEAT
from tests.planning_support import (
    BAND,
    LIMITS,
    NOW,
    OFF,
    Kinematic,
    context,
    mirror,
    run,
    zone,
)

TRUSTED = {stage: GateResult.ok() for stage in Stage}


def oriented(direction, temp):
    return temp if direction == MODE_HEAT else mirror(temp)


def evidence(*zones, gates=TRUSTED):
    return {zid: gates for zid in zones}


STOPPED_S = 60.0


def lockout(direction=MODE_HEAT, *, stopped_s=STOPPED_S, **zone_kw):
    """Room a fell out of band just after a stop: min_off blocks the restart."""
    sign = 1.0 if direction == MODE_HEAT else -1.0
    model = Kinematic({"a": oriented(direction, 21.3)}, {"a": -sign * 1.0})
    stopped = NOW - stopped_s
    a = zone(
        "a",
        model.start["a"],
        demand=True,
        baseline=run(-0.5),
        clock=plant.ZoneClock(on=False, since=stopped, starts=(stopped - 1800.0,)),
        **zone_kw,
    )
    return model, context([a], direction=direction)


def committed(direction=MODE_HEAT, *, holds=()):
    """Room a is near its far edge one minute into a committed run."""
    sign = 1.0 if direction == MODE_HEAT else -1.0
    model = Kinematic({"a": oriented(direction, 22.75)}, {"a": -sign * 0.2})
    started = NOW - 240.0
    a = zone(
        "a",
        model.start["a"],
        current=run(-0.5),
        clock=plant.ZoneClock(on=True, since=started, starts=(started,)),
        holds=holds,
    )
    ctx = context([a], direction=direction, plant_clock=plant.PlantClock(compress_since=started))
    return model, ctx


def timers(model, ctx, **kw):
    result = planning.plan(ctx, model)
    kw.setdefault("evidence", evidence(*(z.zone_id for z in ctx.zones)))
    observations = advice.evaluate_timers(ctx, model, result, day=7, step_s=60.0, **kw)
    return result, observations


# --------------------------------------------------------------------------
# Relaxed-guard simulations.
# --------------------------------------------------------------------------


@pytest.mark.parametrize("direction", [MODE_HEAT, MODE_COOL])
def test_min_off_lock_with_returning_demand_is_scored_by_relaxing_only_min_off(direction):
    model, ctx = lockout(direction)
    _, observations = timers(model, ctx)
    (o,) = observations
    assert o.timer is UserTimer.MIN_OFF and o.zone_id == "a" and o.direction == direction
    assert o.configured_min == LIMITS.min_off_s / 60.0
    assert o.next_eligible_ts == NOW - STOPPED_S + LIMITS.min_off_s
    assert len(o.avoidable_kh) == len(model.scenarios)
    assert o.robust_benefit_kh > advice.MIN_BENEFIT_KH
    assert not o.legal_alternative_solves and not o.suppressed
    assert o.day == 7 and o.step_s == 60.0 and o.ts == NOW


def test_heat_and_cool_timer_benefits_mirror():
    (heat,) = timers(*lockout(MODE_HEAT))[1]
    (cool,) = timers(*lockout(MODE_COOL))[1]
    assert heat.avoidable_kh == pytest.approx(cool.avoidable_kh)
    assert heat.extra_starts == cool.extra_starts


@pytest.mark.parametrize("direction", [MODE_HEAT, MODE_COOL])
def test_committed_run_overshooting_its_far_edge_blames_min_on(direction):
    model, ctx = committed(direction)
    _, observations = timers(model, ctx)
    (o,) = observations
    assert o.timer is UserTimer.MIN_ON
    assert o.next_eligible_ts == NOW - 240.0 + LIMITS.min_on_s
    assert o.robust_benefit_kh > 0.0
    assert not o.legal_alternative_solves


def test_a_supported_low_output_hold_already_solves_the_commitment():
    model, ctx = committed(holds=(1.5,))
    result, observations = timers(model, ctx)
    (o,) = observations
    assert o.timer is UserTimer.MIN_ON
    assert o.legal_alternative_solves
    held = {s.action.depth_k for s in result.shadow.schedules["a"] if s.action.running}
    assert held == {1.5}  # the forced run-out is bridged at the supported hold


def test_relaxed_plans_change_only_the_relaxed_timer(monkeypatch):
    seen = []
    real = planning.plan

    def spy(ctx, forecaster, **kw):
        seen.append(ctx)
        return real(ctx, forecaster, **kw)

    model, ctx = lockout()
    result = real(ctx, model)
    monkeypatch.setattr(planning, "plan", spy)
    advice.evaluate_timers(ctx, model, result, day=7, step_s=60.0, evidence=evidence("a"))
    (relaxed,) = seen
    assert relaxed.limits == plant.GuardLimits(
        min_on_s=LIMITS.min_on_s,
        min_off_s=0.0,
        chatter_s=LIMITS.chatter_s,
        max_starts_per_h=LIMITS.max_starts_per_h,
    )
    assert relaxed.zones == ctx.zones and relaxed.plant_clock == ctx.plant_clock
    assert relaxed.now_ts == ctx.now_ts and relaxed.direction == ctx.direction


def test_evaluation_never_issues_or_keeps_the_relaxed_action():
    model, ctx = lockout()
    result = planning.plan(ctx, model)
    frozen = copy.deepcopy((ctx, result))
    observations = advice.evaluate_timers(
        ctx, model, result, day=7, step_s=60.0, evidence=evidence("a")
    )
    assert (ctx, result) == frozen
    assert all(isinstance(o, advice.TimerObservation) for o in observations)


def test_unbound_timers_cost_no_simulation():
    model = Kinematic({"a": 22.3}, {"a": 0.0})
    ctx = context([zone("a", 22.3)], direction=MODE_HEAT)
    result = planning.plan(ctx, model)
    calls = len(model.calls)
    assert (
        advice.evaluate_timers(ctx, model, result, day=7, step_s=60.0, evidence=evidence("a")) == []
    )
    assert len(model.calls) == calls


@pytest.mark.parametrize(
    ("restriction", "reason"),
    [
        (Restriction.SHED, Suppression.SHEDDING),
        (Restriction.NOT_ACTUATED, Suppression.USER_OWNERSHIP),
    ],
)
def test_shedding_and_user_ownership_suppress_without_simulating(restriction, reason):
    model, ctx = lockout(restrictions={restriction})
    result = planning.plan(ctx, model)
    calls = len(model.calls)
    (o,) = advice.evaluate_timers(ctx, model, result, day=7, step_s=60.0, evidence=evidence("a"))
    assert o.suppressed == frozenset({reason}) and o.avoidable_kh == ()
    assert len(model.calls) == calls


def test_unvalidated_forecast_skill_suppresses_timer_advice():
    model, ctx = lockout()
    withheld = {**TRUSTED, Stage.START_TIMING: GateResult.withheld(GateReason.FEW_DAYS)}
    _, observations = timers(model, ctx, evidence=evidence("a", gates=withheld))
    (o,) = observations
    assert o.suppressed == frozenset({Suppression.UNVALIDATED_FORECAST})


def test_runtime_suppressions_pass_through():
    model, ctx = lockout()
    runtime = {"a": frozenset({Suppression.SENSOR_FAILURE, Suppression.UNCONFIRMED_COMMAND})}
    _, observations = timers(model, ctx, runtime=runtime)
    (o,) = observations
    assert o.suppressed == runtime["a"]


def shifted(ctx, dt):
    """The same situation ``dt`` seconds later (clocks move with it)."""

    def moved(clock):
        return replace(clock, since=clock.since + dt, starts=tuple(t + dt for t in clock.starts))

    zones = tuple(replace(z, clock=moved(z.clock)) for z in ctx.zones)
    return replace(ctx, now_ts=ctx.now_ts + dt, zones=zones)


def test_repeated_lockouts_over_days_become_a_min_off_finding():
    advisor = TimerAdvisor()
    model, ctx = lockout()
    for day in range(3):
        for episode in range(2):
            for tick in range(3):
                later = shifted(ctx, day * 86_400.0 + episode * 7200.0 + tick * 60.0)
                result = planning.plan(later, model)
                for o in advice.evaluate_timers(
                    later, model, result, day=day, step_s=60.0, evidence=evidence("a")
                ):
                    advisor.observe(o)
    (finding,) = advisor.findings(NOW + 2 * 86_400.0 + 8000.0)
    assert finding.finding is Finding.MIN_OFF_COSTLY and finding.zone_id == "a"
    assert finding.episodes == 6 and finding.days == 3


# --------------------------------------------------------------------------
# Status and pending reasons.
# --------------------------------------------------------------------------


def status(model, ctx, runtime=None):
    result = planning.plan(ctx, model)
    return result, advice.zone_status(ctx, result, runtime or {})


def test_tick_advice_reports_timer_observations_and_status_for_same_plan():
    model, ctx = lockout()
    result = planning.plan(ctx, model)
    combined = advice.evaluate_tick_advice(
        ctx, model, result, day=7, step_s=60.0, evidence=evidence("a")
    )

    (timer,) = combined.timer_observations
    room = combined.zone_statuses["a"]
    assert room.plan_id == result.plan_id
    assert room.pending is PendingReason.PLANT_LOCK
    assert room.release_ts == timer.next_eligible_ts
    assert timer.robust_benefit_kh > advice.MIN_BENEFIT_KH


@pytest.mark.parametrize(
    ("facts", "pending", "reason"),
    [
        (RuntimeFacts(sensor_stale=True), PendingReason.STALE_SENSOR, Suppression.SENSOR_FAILURE),
        (
            RuntimeFacts(awaiting_ack=True),
            PendingReason.AWAITING_ACK,
            Suppression.UNCONFIRMED_COMMAND,
        ),
    ],
)
def test_tick_advice_shares_runtime_faults_between_status_and_timer_suppression(
    facts, pending, reason
):
    model, ctx = lockout()
    result = planning.plan(ctx, model)
    calls = len(model.calls)
    combined = advice.evaluate_tick_advice(
        ctx,
        model,
        result,
        day=7,
        step_s=60.0,
        evidence=evidence("a"),
        runtime={"a": facts},
        suppressions={"a": frozenset({Suppression.OVERRIDE})},
    )

    (timer,) = combined.timer_observations
    assert combined.zone_statuses["a"].pending is pending
    assert timer.suppressed == frozenset({reason, Suppression.OVERRIDE})
    assert len(model.calls) == calls


def test_running_zone_is_not_pending_and_reports_both_ranges():
    model = Kinematic({"a": 21.3}, {"a": -0.4})
    ctx = context([zone("a", 21.3, demand=True, baseline=run(-0.5))], direction=MODE_HEAT)
    result, statuses = status(model, ctx)
    s = statuses["a"]
    assert s.action.running and s.pending is None and s.release_ts is None
    assert s.band_lo_c == BAND.lo and s.band_hi_c == BAND.hi and s.temp_c == 21.3
    assert s.if_continued is not None and s.if_stopped is not None
    assert s.if_stopped[0] < s.if_continued[0]  # stopping leaves it colder
    assert s.likely_peak_c == result.score().rooms["a"].high_c
    assert s.plan_id == result.plan_id


def test_min_off_lock_is_a_plant_lock_with_its_release():
    model, ctx = lockout()
    _, statuses = status(model, ctx)
    s = statuses["a"]
    assert s.pending is PendingReason.PLANT_LOCK
    assert s.release_ts == NOW - STOPPED_S + LIMITS.min_off_s


def test_vetoed_start_is_room_protection_with_the_rejected_alternative():
    # Waiting is safe and a start would overshoot (plan §7 step 5).
    model = Kinematic({"a": 21.75}, {"a": -0.1}, rate=lambda d: 6.0)
    ctx = context([zone("a", 21.75, demand=True, baseline=run(-0.5))], direction=MODE_HEAT)
    result, statuses = status(model, ctx)
    s = statuses["a"]
    assert not s.action.running and result.deviates
    assert s.pending is PendingReason.ROOM_PROTECTION
    assert s.rejected is not None


def test_withheld_predictive_start_reports_no_trusted_prediction():
    model = Kinematic({"a": 21.75}, {"a": -0.6})
    a = zone("a", 21.75, baseline=OFF, stages=())
    ctx = context([a], direction=MODE_HEAT)
    result, statuses = status(model, ctx)
    assert result.shadow.first_actions["a"].running and not result.first_actions["a"].running
    assert statuses["a"].pending is PendingReason.NO_TRUSTED_PREDICTION


def test_room_without_demand_says_so():
    model = Kinematic({"a": 22.3}, {"a": 0.0})
    _, statuses = status(model, context([zone("a", 22.3)], direction=MODE_HEAT))
    assert statuses["a"].pending is PendingReason.NO_DEMAND


@pytest.mark.parametrize(
    ("restriction", "reason"),
    [
        (Restriction.SHED, PendingReason.SHED),
        (Restriction.NOT_ACTUATED, PendingReason.USER_OWNERSHIP),
    ],
)
def test_restrictions_explain_the_wait(restriction, reason):
    model, ctx = lockout(restrictions={restriction})
    _, statuses = status(model, ctx)
    assert statuses["a"].pending is reason


@pytest.mark.parametrize(
    ("facts", "reason", "release"),
    [
        (RuntimeFacts(sensor_stale=True), PendingReason.STALE_SENSOR, None),
        (RuntimeFacts(awaiting_ack=True), PendingReason.AWAITING_ACK, None),
        (RuntimeFacts(mode_hold_until_ts=NOW + 600.0), PendingReason.MODE_STABILITY, NOW + 600.0),
    ],
)
def test_runtime_facts_take_precedence_over_planner_reasons(facts, reason, release):
    model, ctx = lockout()
    _, statuses = status(model, ctx, {"a": facts})
    assert statuses["a"].pending is reason and statuses["a"].release_ts == release


def test_status_is_json_safe_and_carries_runtime_observations():
    model, ctx = lockout()
    facts = RuntimeFacts(
        sensor_source="sensor.a",
        sensor_age_s=42.0,
        observed_fan=False,
        observed_compression=False,
        response_window_s=600.0,
    )
    _, statuses = status(model, ctx, {"a": facts})
    row = statuses["a"].as_dict()
    assert json.loads(json.dumps(row)) == row
    assert row["sensor_source"] == "sensor.a" and row["sensor_age_s"] == 42.0
    assert row["pending"] == PendingReason.PLANT_LOCK.value
    assert row["action"] == {"mode": ZoneMode.OFF.value, "depth_k": None}
