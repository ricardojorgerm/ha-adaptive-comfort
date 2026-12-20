"""Forecast scoring and per-use trust (core/predictor.py), plus horizon integration."""

from __future__ import annotations

import json
import math
from dataclasses import replace

import pytest

from custom_components.adaptive_comfort.core import planning
from custom_components.adaptive_comfort.core.predictor import (
    ERROR_WINDOW,
    HORIZONS_MIN,
    MAX_DAYS,
    MIN_CALIBRATION,
    STALE_AFTER_S,
    Action,
    ErrorTally,
    EventKey,
    EventKind,
    Forecast,
    Observation,
    Outcome,
    Phase,
    PredictorScorer,
    Step,
    StratumKey,
    Withdrawn,
    ZonePlan,
    classify_phase,
)
from custom_components.adaptive_comfort.core.response import Direction, ZoneMode
from custom_components.adaptive_comfort.core.thermal import ThermalModel

TS0 = 1_700_006_400.0  # 00:00 UTC, so utc days line up with whole test days
DAY = 86_400.0
OFF = Action(ZoneMode.OFF)
HEAT = Action(ZoneMode.CONDITION, Direction.HEAT)
COOL = Action(ZoneMode.CONDITION, Direction.COOL)
QUIET = ZonePlan.stay_off(plant_quiet=True)
STOP_HEAT = ZonePlan((Step(0.0, HEAT), Step(0.0, OFF)))


def forecast(
    temp_at,
    *,
    ts: float = TS0,
    zone: str = "z",
    end_min: int = 60,
    plan: ZonePlan = QUIET,
    phase: Phase = Phase.QUIET,
    direction: Direction | None = Direction.HEAT,
    band: tuple[float, float] | None = None,
    step_min: int = 5,
) -> Forecast:
    """Forecast whose path samples ``temp_at(offset_s)`` every ``step_min``."""
    path = tuple((m * 60.0, temp_at(m * 60.0)) for m in range(step_min, end_min + 1, step_min))
    return Forecast(zone, ts, temp_at(0.0), path, plan, phase, direction, band)


def feed(
    scorer: PredictorScorer,
    temp_at,
    *,
    start: float = TS0,
    minutes: float = 60,
    step_s: float = 60.0,
    action=lambda offset: OFF,
    plant_on=lambda offset: False,
    zone: str = "z",
) -> list:
    """Observe ``zone`` every ``step_s`` after ``start``; returns new scores."""
    scores = []
    for i in range(1, int(minutes * 60 / step_s) + 1):
        offset = i * step_s
        obs = Observation(temp_at(offset), action(offset), plant_on(offset))
        scores += scorer.observe(start + offset, {zone: obs})
    return scores


def key(
    horizon: int,
    phase: Phase = Phase.QUIET,
    direction: Direction | None = Direction.HEAT,
    zone: str = "z",
) -> StratumKey:
    return StratumKey(zone, phase, direction, horizon)


def linear(start_c: float, k_per_h: float):
    return lambda offset_s: start_c + k_per_h * offset_s / 3600.0


# -- endpoint scoring ------------------------------------------------------------------


def test_scores_each_horizon_at_its_exact_due_time_with_persistence_reference():
    scorer = PredictorScorer()
    assert scorer.register(forecast(linear(22.0, -1.0), end_min=120))
    # Sparse but healthy feed: one reading every 90 s, endpoints interpolate.
    scores = feed(scorer, linear(22.0, -1.2), minutes=121.5, step_s=90.0)

    assert [s.key.horizon_min for s in scores] == list(HORIZONS_MIN)
    for score in scores:
        hours = score.key.horizon_min / 60.0
        assert score.due_ts == TS0 + score.key.horizon_min * 60.0
        assert score.error_k == pytest.approx(0.2 * hours)  # predicted - actual
        assert score.persistence_error_k == pytest.approx(1.2 * hours)
    stats = scorer.stats(key(60))
    assert stats.n == 1
    assert stats.bias_k == pytest.approx(0.2)
    assert stats.mae_k == pytest.approx(0.2)
    assert stats.reference_mae_k == pytest.approx(1.2)
    assert stats.skill == pytest.approx(1 - 0.2 / 1.2)
    assert scorer.open_count() == 0


def test_repeated_observation_of_the_same_sample_adds_no_evidence():
    scorer = PredictorScorer()
    scorer.register(forecast(linear(22.0, 0.0), end_min=5))
    obs = {"z": Observation(22.0, OFF, False)}
    for minute in range(1, 6):
        scorer.observe(TS0 + minute * 60, obs)
    assert scorer.observe(TS0 + 300, obs) == []
    assert scorer.stats(key(5)).n == 1


def test_four_hour_late_outcome_is_counted_late_not_scored():
    """Regression: the old scorer accepted a 15-min forecast four hours late."""
    scorer = PredictorScorer()
    scorer.register(forecast(linear(22.0, 0.0), end_min=15))
    assert scorer.observe(TS0 + 4 * 3600, {"z": Observation(19.0, OFF, False)}) == []
    assert scorer.stats(key(15)) is None
    assert scorer.outcomes(key(15))[Outcome.LATE] == 1
    assert scorer.outcomes(key(5))[Outcome.LATE] == 1


def test_feed_stall_marks_due_endpoints_late_and_future_ones_unverified():
    scorer = PredictorScorer()
    scorer.register(forecast(linear(22.0, 0.0), end_min=60))
    feed(scorer, linear(22.0, 0.0), minutes=10)  # 5 min scored
    # Zone absent from the next samples (sensor platform gone): feed stalls.
    for minute in range(11, 21):
        scorer.observe(TS0 + minute * 60, {"other": Observation(21.0, OFF, False)})
    assert scorer.outcomes(key(5))[Outcome.SCORED] == 1
    assert scorer.outcomes(key(15))[Outcome.LATE] == 1
    assert scorer.outcomes(key(30))[Outcome.UNVERIFIED] == 1
    assert scorer.outcomes(key(60))[Outcome.UNVERIFIED] == 1
    assert scorer.open_count("z") == 0


def test_missing_temperature_around_due_time_is_missing_while_later_endpoints_score():
    scorer = PredictorScorer()
    scorer.register(forecast(linear(22.0, 0.0), end_min=15))
    # Ticks keep arriving, but the room sensor is unavailable from 2 to 9 min.
    feed(
        scorer,
        lambda offset: None if 120 <= offset <= 540 else 22.0,
        minutes=16,
    )
    assert scorer.outcomes(key(5))[Outcome.MISSING] == 1
    assert scorer.outcomes(key(15))[Outcome.SCORED] == 1


def test_heads_starting_mid_horizon_interrupt_remaining_endpoints():
    scorer = PredictorScorer()
    scorer.register(forecast(linear(22.0, -0.5), end_min=60, band=(21.7, 22.9)))
    scores = feed(
        scorer,
        linear(22.0, -0.5),
        minutes=60,
        action=lambda offset: OFF if offset < 1200 else HEAT,
        plant_on=lambda offset: offset >= 1200,
    )
    assert [s.key.horizon_min for s in scores] == [5, 15]
    assert scorer.outcomes(key(30))[Outcome.INTERRUPTED] == 1
    assert scorer.outcomes(key(60))[Outcome.INTERRUPTED] == 1
    # Event metrics need the whole factual window.
    assert (
        scorer.event_stats(EventKey("z", Phase.QUIET, Direction.HEAT, EventKind.CROSSING)) is None
    )


def test_untaken_candidate_plan_is_counterfactual_and_taken_plan_scores():
    scorer = PredictorScorer()
    heating = linear(22.0, 1.0)
    stop = forecast(heating, plan=STOP_HEAT, phase=Phase.COAST)
    carry_on = forecast(heating, plan=ZonePlan.hold(HEAT), phase=Phase.RUN)
    assert scorer.register(stop)
    assert scorer.register(carry_on)
    feed(scorer, heating, minutes=61, action=lambda offset: HEAT, plant_on=lambda o: True)
    assert scorer.outcomes(key(5, Phase.COAST))[Outcome.COUNTERFACTUAL] == 1
    assert scorer.outcomes(key(60, Phase.COAST))[Outcome.COUNTERFACTUAL] == 1
    assert scorer.stats(key(60, Phase.RUN)).mae_k == pytest.approx(0.0)


def test_stop_plan_tolerates_acknowledgement_lag_at_the_switch():
    scorer = PredictorScorer()
    scorer.register(forecast(linear(22.0, 0.3), plan=STOP_HEAT, phase=Phase.COAST))
    feed(
        scorer,
        linear(22.0, 0.3),
        minutes=61,
        action=lambda offset: HEAT if offset <= 60 else OFF,
        plant_on=lambda offset: None,
    )
    assert scorer.stats(key(60, Phase.COAST)).n == 1


def test_unknown_realized_action_is_unverified():
    scorer = PredictorScorer()
    scorer.register(forecast(linear(22.0, 0.0)))
    feed(scorer, linear(22.0, 0.0), minutes=10, action=lambda offset: None)
    assert scorer.outcomes(key(5))[Outcome.UNVERIFIED] == 1
    assert scorer.outcomes(key(60))[Outcome.UNVERIFIED] == 1


def test_all_off_forecast_needs_the_plant_to_stay_quiet_but_sibling_only_does_not():
    scorer = PredictorScorer()
    scorer.register(forecast(linear(22.0, -0.4)))
    sibling = ZonePlan.stay_off(plant_quiet=False)
    scorer.register(forecast(linear(22.0, -0.4), plan=sibling, phase=Phase.SIBLING_ONLY))
    feed(scorer, linear(22.0, -0.4), minutes=61, plant_on=lambda offset: offset >= 600)
    assert scorer.outcomes(key(5))[Outcome.SCORED] == 1
    assert scorer.outcomes(key(15))[Outcome.INTERRUPTED] == 1
    assert scorer.stats(key(60, Phase.SIBLING_ONLY)).n == 1

    unknown_plant = PredictorScorer()
    unknown_plant.register(forecast(linear(22.0, -0.4)))
    feed(unknown_plant, linear(22.0, -0.4), minutes=6, plant_on=lambda offset: None)
    assert unknown_plant.outcomes(key(5))[Outcome.UNVERIFIED] == 1


@pytest.mark.parametrize(
    ("realized", "outcome"),
    [
        (Action(ZoneMode.CONDITION, Direction.HEAT, 1.0), Outcome.SCORED),
        (Action(ZoneMode.CONDITION, Direction.HEAT, -0.5), Outcome.COUNTERFACTUAL),
        (Action(ZoneMode.CONDITION, Direction.HEAT), Outcome.UNVERIFIED),
    ],
)
def test_depth_specific_plan_matches_only_the_commanded_depth(realized, outcome):
    scorer = PredictorScorer()
    hold = ZonePlan.hold(Action(ZoneMode.CONDITION, Direction.HEAT, 1.0))
    scorer.register(forecast(linear(22.0, 0.1), plan=hold, phase=Phase.PARKED, end_min=5))
    feed(scorer, linear(22.0, 0.1), minutes=6, action=lambda offset: realized)
    assert scorer.outcomes(key(5, Phase.PARKED))[outcome] == 1


def test_repeated_evaluation_within_one_sample_is_a_duplicate():
    scorer = PredictorScorer()
    assert scorer.register(forecast(linear(22.0, 0.0)))
    assert not scorer.register(forecast(linear(22.0, 0.0), ts=TS0 + 1))
    assert scorer.outcomes(key(5))[Outcome.DUPLICATE] == 1
    assert scorer.register(forecast(linear(22.0, 0.0), ts=TS0 + 60))
    assert scorer.open_count("z") == 2


@pytest.mark.parametrize("bad", [math.nan, math.inf, -7.02e22])
def test_nonfinite_or_nonphysical_forecast_is_invalid(bad):
    scorer = PredictorScorer()
    assert not scorer.register(forecast(lambda offset: bad if offset else 22.0))
    assert scorer.outcomes(key(60))[Outcome.INVALID] == 1
    assert scorer.open_count() == 0


@pytest.mark.parametrize(
    "build",
    [
        lambda: Forecast("z", TS0, 22.0, ((0.0, 22.0), (300.0, 22.0)), QUIET, Phase.QUIET),
        lambda: Forecast("z", TS0, 22.0, ((600.0, 22.0), (300.0, 22.0)), QUIET, Phase.QUIET),
        lambda: Forecast("z", TS0, 22.0, ((240.0, 22.0),), QUIET, Phase.QUIET),
        lambda: Forecast("z", TS0, 22.0, ((300.0, 22.0),), QUIET, Phase.QUIET, ZoneMode.OFF),
        lambda: Forecast("z", TS0, 22.0, ((300.0, 22.0),), QUIET, Phase.QUIET, band=(22.9, 21.7)),
        lambda: Forecast("z", TS0, 22.0, ((3600.0, 22.0),), QUIET, Phase.QUIET, horizons=()),
        lambda: Forecast("z", TS0, 22.0, ((3600.0, 22.0),), QUIET, Phase.QUIET, horizons=(45,)),
        lambda: Forecast("z", TS0, 22.0, ((3600.0, 22.0),), QUIET, Phase.QUIET, horizons=(120,)),
        lambda: ZonePlan((Step(60.0, OFF),)),
        lambda: ZonePlan((Step(0.0, OFF), Step(600.0, HEAT), Step(300.0, OFF))),
    ],
)
def test_malformed_forecasts_and_plans_are_programming_errors(build):
    with pytest.raises(ValueError):
        build()


def test_sparse_published_forecast_scores_only_its_committed_horizons():
    scorer = PredictorScorer()
    room = linear(22.0, -0.3)
    path = ((900.0, 21.0), (3600.0, room(3600.0)))  # e.g. a recorded 15/60-min pair
    published = Forecast(
        "z", TS0, 22.0, path, QUIET, Phase.QUIET, Direction.HEAT, horizons=(15, 60)
    )
    assert published.horizons_min == (15, 60)
    assert scorer.register(published)
    scores = feed(scorer, room, minutes=61)
    assert [s.key.horizon_min for s in scores] == [15, 60]
    assert scores[0].error_k == pytest.approx(21.0 - room(900.0))


def test_overlapping_windows_score_but_count_once_as_effective_events():
    scorer = PredictorScorer()
    room = linear(22.0, -0.3)
    for minute in range(181):  # a 60-min forecast every 5 min for two hours
        ts = TS0 + minute * 60
        scorer.observe(ts, {"z": Observation(room(minute * 60.0), OFF, False)})
        if minute < 120 and minute % 5 == 0:
            scorer.register(forecast(lambda o, m=minute: room(o + m * 60.0), ts=ts))
    stats = scorer.stats(key(60))
    assert stats.n == 24
    assert stats.events == 2  # issued at 0 and 60 min do not overlap
    assert stats.n - stats.events == 22


def test_minute_forecasts_calibrate_like_independent_hourly_forecasts():
    """A smooth error over a day should not be judged against the last two hours."""
    scorer, hourly = PredictorScorer(), PredictorScorer()
    scores = []
    actual = linear(18.0, 0.8)
    for day in range(5):
        for minute in range(11 * 60):
            ts = TS0 + day * DAY + minute * 60
            temp = actual(minute * 60)
            readings = {"z": Observation(temp, OFF, False)}
            scores.extend(scorer.observe(ts, readings))
            hourly.observe(ts, readings)
            if minute < 10 * 60:
                error = 0.15 * math.sin(math.tau * minute / 600)
                path = ((3600.0, temp + 0.8 + error),)
                prediction = Forecast(
                    "z", ts, temp, path, QUIET, Phase.QUIET, Direction.HEAT, horizons=(60,)
                )
                scorer.register(prediction)
                if minute % 60 == 0:
                    hourly.register(prediction)

    stats = scorer.stats(key(60))
    assert (stats.n, stats.events) == (3000, 50)
    assert stats.reference_mae_k > 8 * stats.mae_k
    assert planning.skill_gate(scorer.evidence(key(60), ts), half_band_k=0.7).passed, stats
    assert stats.error_interval_k == hourly.stats(key(60)).error_interval_k
    assert stats.coverage == hourly.stats(key(60)).coverage
    assert ErrorTally.of(scores).trials == stats.events - MIN_CALIBRATION
    assert all(s.covered is None for s in scores if not s.independent)


def test_west_one_hour_failure_is_scored_as_evidence_against_the_model():
    """15 Dec 06:00: West forecast 8.00 °C from 22.25 °C, actual 21.65 °C."""
    scorer = PredictorScorer()
    west = forecast(lambda offset: 22.25 + (8.0 - 22.25) * offset / 3600.0, zone="West")
    scorer.register(west)
    feed(scorer, linear(22.25, -0.6), minutes=61, zone="West")
    stats = scorer.stats(key(60, zone="West"))
    assert stats.bias_k == pytest.approx(-13.65)
    assert stats.reference_mae_k == pytest.approx(0.6)
    assert stats.skill < 0
    assert stats.peak_error_k == pytest.approx(13.65)
    assert stats.events == 1


# -- evidence and withdrawal -----------------------------------------------------------

NOISE = (-0.09, -0.07, -0.05, -0.03, -0.01, 0.01, 0.03, 0.05, 0.07, 0.09)


def run_days(
    scorer: PredictorScorer,
    days: int,
    *,
    bias_k: float = 0.0,
    drift_k_h: float = -1.0,
    first_day: int = 0,
    zone: str = "z",
) -> None:
    """Ten non-overlapping hourly forecasts a day: realized drift + bias + noise."""
    i = 0
    for day in range(first_day, first_day + days):
        for hour in range(8, 18):
            issued = TS0 + day * DAY + hour * 3600
            actual = linear(22.0, drift_k_h)
            error = bias_k + NOISE[i % len(NOISE)]
            i += 3  # stride through the noise so horizons and days mix
            scorer.register(
                forecast(lambda o, a=actual, e=error: a(o) + e * o / 3600, ts=issued, zone=zone)
            )
            feed(scorer, actual, start=issued, minutes=60, zone=zone)


def test_supported_stratum_yields_held_out_evidence():
    scorer = PredictorScorer()
    run_days(scorer, 5)
    now = TS0 + 5 * DAY
    stats = scorer.evidence(key(60), now)
    assert stats is not None
    assert (stats.n, stats.events, stats.days) == (50, 50, 5)
    assert abs(stats.bias_k) < 0.01
    assert stats.mae_k == pytest.approx(0.05, abs=0.01)
    assert stats.reference_mae_k == pytest.approx(1.0)
    assert stats.coverage == pytest.approx(0.8, abs=0.1)
    assert stats.nominal_coverage == 0.8
    assert stats.peak_error_k == pytest.approx(0.09)
    assert stats.reference_peak_error_k == pytest.approx(1.0)
    assert scorer.withdrawn(key(60), now) is None
    # Evidence is per stratum: nothing was learned for cooling or startup.
    assert scorer.evidence(key(60, direction=Direction.COOL), now) is None
    assert scorer.evidence(key(60, Phase.STARTUP), now) is None


def test_stale_evidence_is_withdrawn():
    scorer = PredictorScorer()
    run_days(scorer, 5)
    last = scorer.stats(key(60)).last_ts
    assert scorer.withdrawn(key(60), last + STALE_AFTER_S) is None
    assert scorer.withdrawn(key(60), last + STALE_AFTER_S + 1) is Withdrawn.STALE
    assert scorer.evidence(key(60), last + STALE_AFTER_S + 1) is None
    assert scorer.stats(key(60)) is not None  # diagnostics keep the numbers


def test_consecutive_errors_outside_the_calibrated_interval_withdraw_evidence():
    scorer = PredictorScorer()
    run_days(scorer, 5)
    run_days(scorer, 1, bias_k=1.5, first_day=5)
    now = TS0 + 6 * DAY
    assert scorer.withdrawn(key(60), now) is Withdrawn.DETERIORATING
    assert scorer.evidence(key(60), now) is None
    # One forecast back inside the interval ends the streak.
    run_days(scorer, 1, first_day=6)
    assert scorer.withdrawn(key(60), TS0 + 7 * DAY) is None


def test_calibrated_interval_comes_from_past_errors():
    scorer = PredictorScorer()
    run_days(scorer, 5, bias_k=0.05)
    stats = scorer.stats(key(60))
    low, high = stats.error_interval_k
    assert low == pytest.approx(0.05 - 0.07, abs=0.02)
    assert high == pytest.approx(0.05 + 0.07, abs=0.02)


# -- events ----------------------------------------------------------------------------


def heating_path(delay_min: float, k_per_min: float):
    return lambda offset_s: 22.0 + k_per_min * max(0.0, offset_s / 60.0 - delay_min)


@pytest.mark.parametrize("mirror", [False, True])
def test_response_peak_and_band_crossing_events_are_scored_symmetrically(mirror):
    def flip(fn):
        return (lambda offset: 44.0 - fn(offset)) if mirror else fn

    direction, run = (Direction.COOL, COOL) if mirror else (Direction.HEAT, HEAT)
    band = (44.0 - 22.9, 44.0 - 21.7) if mirror else (21.7, 22.9)
    scorer = PredictorScorer()
    scorer.register(
        forecast(
            flip(heating_path(5, 0.04)),
            plan=ZonePlan.hold(run),
            phase=Phase.STARTUP,
            direction=direction,
            band=band,
            step_min=1,
        )
    )
    feed(scorer, flip(heating_path(10, 0.03)), minutes=61, action=lambda o: run)

    def events(kind):
        return scorer.event_stats(EventKey("z", Phase.STARTUP, direction, kind))

    response = events(EventKind.RESPONSE)
    assert response.hits == 1
    assert response.timing_bias_s == pytest.approx((7.5 - 10 - 0.1 / 0.03) * 60)
    crossing = events(EventKind.CROSSING)
    assert crossing.timing_bias_s == pytest.approx((27.5 - 40.0) * 60)
    peak = events(EventKind.PEAK)
    assert peak.timing_bias_s == pytest.approx(0.0)
    assert peak.peak_bias_k == pytest.approx(2.2 - 1.5)
    assert scorer.stats(key(60, Phase.STARTUP, direction)).mae_k == pytest.approx(0.7)


def test_predicted_crossing_that_never_happens_is_a_false_alarm():
    scorer = PredictorScorer()
    scorer.register(forecast(linear(22.0, -1.0), band=(21.7, 22.9)))
    feed(scorer, linear(22.0, 0.0), minutes=61)
    crossing = scorer.event_stats(EventKey("z", Phase.QUIET, Direction.HEAT, EventKind.CROSSING))
    assert (crossing.hits, crossing.false_alarms, crossing.misses) == (0, 1, 0)


# -- phases ----------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("plan", "current", "since_s", "plant_on", "phase"),
    [
        (QUIET, OFF, 3600, False, Phase.QUIET),
        (QUIET, OFF, 3600, True, Phase.SIBLING_ONLY),
        (QUIET, OFF, 3600, None, Phase.SIBLING_ONLY),
        (QUIET, OFF, 600, False, Phase.COAST),
        (QUIET, OFF, None, False, Phase.COAST),
        (QUIET, None, 3600, False, Phase.COAST),
        (STOP_HEAT, HEAT, 3600, True, Phase.COAST),
        (ZonePlan.hold(Action(ZoneMode.FAN)), OFF, 3600, False, Phase.FAN),
        (ZonePlan.hold(HEAT), HEAT, 1800, True, Phase.RUN),
        (ZonePlan.hold(HEAT), HEAT, 300, True, Phase.STARTUP),
        (ZonePlan.hold(HEAT), OFF, 3600, False, Phase.STARTUP),
        (ZonePlan.hold(HEAT), None, None, None, Phase.STARTUP),
        (
            ZonePlan.hold(Action(ZoneMode.CONDITION, Direction.HEAT, 1.0)),
            HEAT,
            1800,
            True,
            Phase.PARKED,
        ),
    ],
)
def test_classify_phase(plan, current, since_s, plant_on, phase):
    assert classify_phase(plan, current, since_s, plant_on) is phase


# -- persistence -----------------------------------------------------------------------


def test_round_trip_keeps_evidence_and_expires_open_forecasts():
    scorer = PredictorScorer()
    run_days(scorer, 5)
    scorer.register(forecast(linear(22.0, 0.0), ts=TS0 + 5 * DAY))
    dumped = json.loads(json.dumps(scorer.to_dict(), allow_nan=False))

    restored = PredictorScorer.from_dict(dumped)
    now = TS0 + 5 * DAY
    assert restored.evidence(key(60), now) == scorer.evidence(key(60), now)
    assert restored.withdrawn(key(60), now) is None
    assert restored.open_count() == 0
    assert restored.outcomes(key(60))[Outcome.EXPIRED] == 1
    assert restored.outcomes(key(60))[Outcome.SCORED] == 50
    assert restored.strata() == scorer.strata()


def test_schema_two_relearns_only_calibration_exposed_to_overlap():
    scorer = PredictorScorer()
    run_days(scorer, 5)
    # A second forecast five minutes later overlaps the hour but not the 5 min window.
    ts = TS0 + 5 * DAY
    actual = linear(22.0, -1.0)
    scorer.register(forecast(actual, ts=ts))
    feed(scorer, actual, start=ts, minutes=5)
    scorer.register(forecast(linear(actual(300), -1.0), ts=ts + 300))
    feed(scorer, lambda t: actual(t + 300), start=ts + 300, minutes=60)
    old = scorer.to_dict()
    old["schema"] = 2
    hour = next(e for e in old["endpoints"] if e["key"][-1] == 60)
    hour["miss_streak"] = 3  # independent misses judged against the old interval
    restored = PredictorScorer.from_dict(old)
    assert restored.stats(key(60)) == replace(
        scorer.stats(key(60)), coverage=None, error_interval_k=None
    )
    assert restored.withdrawn(key(60), ts + 3900) is None
    assert restored.stats(key(5)) == scorer.stats(key(5))
    assert restored.outcomes(key(60)) == scorer.outcomes(key(60))
    for event in scorer.event_strata():
        assert restored.event_stats(event) == scorer.event_stats(event)
    run_days(restored, 5, first_day=6)
    assert restored.stats(key(60)).coverage is not None
    assert PredictorScorer.from_dict(restored.to_dict()).stats(key(60)) == restored.stats(key(60))


def test_serialization_is_bounded():
    scorer = PredictorScorer()
    run_days(scorer, MAX_DAYS + 12)
    dumped = scorer.to_dict()
    entry = next(e for e in dumped["endpoints"] if e["key"] == ["z", "quiet", "heat", 60])
    assert len(entry["days"]) == MAX_DAYS
    assert len(entry["errors"]) == ERROR_WINDOW
    assert scorer.stats(key(60)).days == MAX_DAYS


def test_corrupt_entries_are_skipped_and_future_schema_starts_fresh():
    scorer = PredictorScorer()
    run_days(scorer, 4)
    dumped = scorer.to_dict()
    dumped["endpoints"].append({"key": ["z", "nonsense", None, 60], "days": []})
    dumped["endpoints"].append({"key": ["z", "quiet", "heat", 120], "days": [[1, "x"]]})
    restored = PredictorScorer.from_dict(dumped)
    assert restored.stats(key(60)) == scorer.stats(key(60))
    assert restored.stats(key(120)) is None

    assert PredictorScorer.from_dict({**dumped, "schema": 99}).strata() == []
    assert PredictorScorer.from_dict(None).strata() == []


def test_legacy_samples_are_summarised_for_audit_not_mixed_into_new_strata():
    legacy = {
        "pending": [{"ts": TS0, "zone_id": "West", "horizon_min": 60, "predicted_t": 8.0}],
        "scored": {
            "West|60": [
                {"ts": TS0, "predicted_t": 15.0, "actual_t": 21.5, "error_k": -6.5},
                {"ts": TS0 + 60, "predicted_t": 15.0, "actual_t": 21.55, "error_k": -6.55},
            ]
        },
    }
    restored = PredictorScorer.from_dict(legacy)
    assert restored.strata() == []
    assert restored.legacy == {"West": {60: {"bias_k": -6.525, "mae_k": 6.525, "n": 2}}}
    assert PredictorScorer.from_dict(restored.to_dict()).legacy == restored.legacy


# -- passive equilibrium (the rate the house model integrates) ------------------------


def test_two_port_equilibrium_matches_constant_inputs():
    model = ThermalModel(30.0, prior=(0.25, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0))
    t_eq = (0.25 * 30.0 + 0.1 * 22.0) / 0.35
    assert model.free_float_rate(t_eq, 30.0, 10.0, t_house_other=22.0) == pytest.approx(0.0)
