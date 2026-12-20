"""Joint identification on short, noisy shutdowns with overlapping modes."""

import math
import random
from dataclasses import replace

import pytest

from custom_components.adaptive_comfort.core.passive_fit import DEFAULT_PRIOR, SKILL_TARGET
from custom_components.adaptive_comfort.core.shutdown_fit import ShutdownFit, estimate
from custom_components.adaptive_comfort.core.thermal_intervals import (
    ZoneActivity,
    ZoneIntervalBuilder,
)
from tests.thermal_fixtures import TS0, tick


def shutdown(i, sign=1, minutes=46, noise=0.004, slow=40, fast=5, loss=0.115, disturbance=0):
    """Known passive law with a varying coil and a lingering fabric mode."""
    rng = random.Random(i + 34)
    start = TS0 + i * 7200
    outside = -sign * (6 + 4 * math.sin(1.7 * i))
    house = 1.3 * math.sin(i * 2.7)
    a = sign * (0.09 + 0.18 * rng.random())
    b = sign * (0.15 + 0.35 * rng.random())
    temp = 22.0
    mode = ZoneActivity.HEAT if sign == 1 else ZoneActivity.COOL

    def report(m, running=False):
        ts = start + m * 60
        return tick(
            ts,
            round((temp + rng.gauss(0, noise)) / 0.00267) * 0.00267,
            temp_observed_ts=ts,
            t_out=temp + outside,
            t_house=temp + house,
            activity=mode if running else ZoneActivity.OFF,
            compression_active=running,
            plant_quiet=not running,
            solar_scale=0.3,
        )

    yield report(-1, True)
    for m in range(minutes):
        temp = (
            22
            + (outside * loss + house * 0.19 + 0.16) * m / 60
            + a * (1 - math.exp(-m / fast))
            - b * (1 - math.exp(-m / slow))
        )
        if m > minutes // 2:
            temp += disturbance * (m - minutes // 2) / 60
        yield report(m)
    yield report(minutes, True)


def collect(n=24, **kw):
    fit = ShutdownFit()
    builder = ZoneIntervalBuilder()
    for i in range(n):
        for item in shutdown(i, **kw):
            result = builder.add(item)
            if result.trajectory:
                fit.observe(result.trajectory)
    return fit


@pytest.mark.parametrize("sign", [1, -1])
def test_short_cycles_identify_shared_passive_and_decay_without_settled_rows(sign):
    history = collect(sign=sign)
    result = estimate(history.curves, DEFAULT_PRIOR)
    assert result.validated, result
    assert result.theta[0] == pytest.approx(0.115, abs=0.015)
    assert result.theta[1] == pytest.approx(0.19, abs=0.04)
    assert result.theta[2] == pytest.approx(0.16, abs=0.08)
    assert result.fast_s == 300 and result.slow_s == 2400
    assert result.wins >= 3 and result.skill > 0.8
    assert result.k_sd < estimate(history.curves[:12], DEFAULT_PRIOR).k_sd


def test_changed_holdout_cannot_train_itself_and_revokes_validation():
    curves = collect().curves
    good = estimate(curves, DEFAULT_PRIOR)
    # Opposite late drift on all four independent holdouts.
    altered = []
    for c in curves[-4:]:
        altered.append(
            replace(
                c,
                rows=tuple(
                    (*r[:-1], r[-1] + (2 * r[0] / 3600 if j > len(c.rows) // 2 else 0))
                    for j, r in enumerate(c.rows)
                ),
            )
        )
    bad = estimate(curves[:-4] + tuple(altered), DEFAULT_PRIOR)
    assert good.validated
    assert bad.theta == good.theta and (bad.fast_s, bad.slow_s) == (good.fast_s, good.slow_s)
    assert bad.status == "failed_holdout"


def test_wrong_envelope_cannot_win_on_residual_decay_alone():
    # Training suggests 2.5 times the actual outdoor coupling. The prior is
    # even further off, and raw persistence misses both decay modes.
    actual = collect(loss=0.04).curves
    wrong = collect(loss=0.10).curves
    bad = estimate(wrong[:-4] + actual[-4:], DEFAULT_PRIOR)
    assert bad.theta[0] == pytest.approx(0.10, abs=0.005)
    assert bad.status == "failed_holdout"
    assert bad.skill < 0 and bad.wins == 0

    recovered = estimate(actual, DEFAULT_PRIOR)
    assert recovered.validated, recovered
    assert recovered.theta[0] == pytest.approx(0.04, abs=0.005)


def test_coasting_without_passive_drift_does_not_validate_a_shared_fit():
    curves = collect(loss=0.04).curves

    # Keep both real decay modes, quantization and noise on every test stop.
    # Remove exactly the passive drift used by shutdown() to generate it.
    def coast(curve):
        rows = []
        for dt, *phi, change in curve.rows:
            drift = 0.04 * phi[0] + 0.19 * phi[1] + 0.16
            rows.append((dt, *phi, change - drift * dt / 3600))
        return replace(curve, rows=tuple(rows))

    result = estimate(curves[:-4] + tuple(map(coast, curves[-4:])), DEFAULT_PRIOR)
    assert result.status == "failed_holdout"
    assert result.skill < 0


def test_repeated_fabric_curves_cannot_identify_envelope():
    from tests.test_thermal_intervals import fabric_quiet_period

    history = ShutdownFit()
    for i in range(24):
        builder = ZoneIntervalBuilder()
        for item in fabric_quiet_period(i, slow_k=0.5, minutes=45):
            dt = i * 7200
            result = builder.add(
                replace(item, ts=item.ts + dt, temp_observed_ts=item.temp_observed_ts + dt)
            )
            if result.trajectory:
                history.observe(result.trajectory)
    assert len(history.curves) == 24
    assert estimate(history.curves, DEFAULT_PRIOR).status == "weak_contrast"
    first = history.curves[0]
    anomalous = replace(first, rows=tuple((r[0], r[1] + 8, *r[2:]) for r in first.rows))
    assert estimate((anomalous, *history.curves[1:]), DEFAULT_PRIOR).status == "weak_contrast"


def test_unresolved_slow_tail_is_not_approved_on_good_holdout_alone():
    result = estimate(collect(32, minutes=27).curves, DEFAULT_PRIOR)
    assert result.status == "unidentified"
    assert result.skill > 0


def test_interruptions_and_duplicate_stops_do_not_create_independent_evidence():
    builder = ZoneIntervalBuilder()
    history = ShutdownFit()
    for item in shutdown(0):
        result = builder.add(item)
    history.observe(result.trajectory)
    history.observe(result.trajectory)
    assert len(history.curves) == 1
    for item in shutdown(1):
        if item.ts == TS0 + 7200 + 1200:
            item = replace(item, temp_trusted=False)
        assert not builder.add(item).trajectory
    for item in shutdown(2):
        result = builder.add(item)
    history.observe(result.trajectory)
    assert len(history.curves) == 2


def test_one_window_opening_in_training_does_not_destroy_identification():
    curves = list(collect().curves)
    curves[5] = collect(6, disturbance=1.5).curves[-1]
    result = estimate(tuple(curves), DEFAULT_PRIOR)
    assert result.validated, result
    assert result.theta[0] == pytest.approx(0.115, abs=0.015)


def test_isolated_sensor_spike_is_skipped_but_sustained_jump_is_not_hidden():
    from custom_components.adaptive_comfort.core.shutdown_fit import Curve

    reports = list(shutdown(0))[2:-1]
    reference = Curve.capture(tuple(reports[:12] + reports[13:]))
    assert reference is not None
    reports[12] = replace(reports[12], t_in=reports[12].t_in + 2)
    assert Curve.capture(tuple(reports)) == reference
    for i in range(13, len(reports)):
        reports[i] = replace(reports[i], t_in=reports[i].t_in + 2)
    assert Curve.capture(tuple(reports)) is None


@pytest.mark.parametrize("weather_linked", [True, False])
def test_changing_weather_and_sibling_boundaries(weather_linked):
    """Slow heat proportional to outdoor contrast can look like insulation."""
    from tests.thermal_fixtures import Truth, plan_house, plan_outdoor

    rng = random.Random(64)
    truth = Truth(0.115, 0.19, 0.16, (0.1, 0.12, 0.02, -0.08))
    history = ShutdownFit()
    for i in range(32):
        temp = 22.0
        start = i * 2
        fast_amp = 0.1 + 0.15 * rng.random()
        slow_amp = (
            (22 - plan_outdoor(start)) * 0.056 if weather_linked else 0.15 + 0.35 * rng.random()
        )
        slow = 90 if weather_linked else 40
        reports = []
        for m in range(46):
            hour = start + m / 60
            out, house = plan_outdoor(hour), plan_house(hour)
            rain = -0.04 if i % 4 == 0 else 0
            reports.append(
                tick(
                    TS0 + hour * 3600,
                    round((temp + rng.gauss(0, 0.004)) / 0.00267) * 0.00267,
                    t_out=out,
                    t_house=house,
                    solar_scale=0.6,
                    rain_sink_k_per_h=rain,
                )
            )
            temp += (
                (truth.rate(temp, out, house, hour, 0.6) + rain) / 60
                + fast_amp * (math.exp(-m / 5) - math.exp(-(m + 1) / 5))
                - slow_amp * (math.exp(-m / slow) - math.exp(-(m + 1) / slow))
            )
        history.observe(tuple(reports[1:]))
    result = estimate(history.curves, DEFAULT_PRIOR)
    if weather_linked:
        assert result.status == "unidentified"
        # A gain in aggregate need not extend to most individual stops
        # once each stop gets its own decay-only reference.
        assert result.skill > SKILL_TARGET
        assert result.wins < 3
    else:
        assert result.validated, result
        assert result.theta[0] == pytest.approx(truth.k_out, abs=0.015)
        assert result.theta[1] == pytest.approx(truth.k_mix, abs=0.05)


def test_progress_is_distinct_from_validation_and_raw_assessment_takes_precedence():
    from custom_components.adaptive_comfort.core.learning import Attention, LearningMonitor
    from custom_components.adaptive_comfort.core.thermal import ThermalModel
    from tests.thermal_fixtures import passive_intervals

    model = ThermalModel(40)
    raw = model.fits[True]
    history = model.shutdowns[True] = collect()
    monitor = LearningMonitor(unconfirmed_stops=5)
    ts = history.curves[-1].end
    monitor.review(ts, raw, history)
    assert monitor.attention is None
    assert monitor.report(raw)["confidence_withheld"] == "pending"
    history.result = estimate(history.curves, DEFAULT_PRIOR)
    assert history.validated
    good = history.result
    history.result = replace(good, status="failed_holdout")
    monitor.review(ts, raw, history)
    assert monitor.attention is Attention.JOINT_UNCERTAIN
    assert monitor.report(raw)["progress_pct"] == 100
    assert monitor.report(raw)["confidence_withheld"] == "failed_holdout"
    assert model.confidence(True) == 0
    history.result = good
    monitor.review(ts, raw, history)
    assert monitor.attention is None
    assert monitor.report(raw)["confidence_withheld"] is None
    assert model.diagnostics(True)["active_theta"] == good.theta
    assert model.fit_stage(True) == "joint"
    tentative = False
    for interval in passive_intervals(hours=10):
        raw.observe(interval)
        if raw.samples and raw.validation_progress < 1:
            tentative = True
            assert model.fit_stage(True) == "joint"
    assert tentative and raw.delivery_basis_problem() is None
    assert not model.uses_shutdowns(True)
    assert model.passive_parameters(True) == raw.theta


def test_validated_joint_fit_stands_in_for_a_raw_fit_without_skill():
    from custom_components.adaptive_comfort.core.learning import LearningMonitor
    from custom_components.adaptive_comfort.core.thermal import ThermalModel

    model = ThermalModel(40)
    raw = model.fits[True]
    history = model.shutdowns[True] = collect()
    history.result = estimate(history.curves, DEFAULT_PRIOR)
    assert history.validated
    # Assessed on enough blocks, but no better than "no change".
    raw.reliability.blocks, raw.reliability.mse, raw.reliability.mse_zero = 5, 1.1, 1.0
    assert raw.reliability.assess()[1] is not None
    assert model.uses_shutdowns(True)
    assert model.passive_parameters(True) == history.result.theta
    monitor = LearningMonitor(unconfirmed_stops=5)
    monitor.review(history.curves[-1].end, raw, history)
    assert monitor.attention is None
    assert monitor.report(raw)["joint_active"]
    # A validated raw fit has the final say.
    raw.reliability.mse = 0.5
    assert raw.reliability.assess()[1] is None
    assert not model.uses_shutdowns(True)
