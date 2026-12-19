"""Owner-facing learning status: honest states, visible progress, attention only when it persists."""

from dataclasses import replace

import pytest

from custom_components.adaptive_comfort.core.learning import (
    FAULT_DWELL_S,
    NO_PROGRESS_S,
    Attention,
    LearningMonitor,
    LearningState,
    power_state,
)
from custom_components.adaptive_comfort.core.passive_fit import (
    BLOCK_SAMPLES,
    PassiveFit,
    PassiveUpdate,
)
from custom_components.adaptive_comfort.core.power import ElectricalEvidence, EvidenceIssue
from custom_components.adaptive_comfort.core.thermal_intervals import (
    IntervalKind,
    IntervalOutcome,
    ShutdownReview,
    ThermalTick,
    TickResult,
    ZoneActivity,
)
from tests.thermal_fixtures import passive_intervals

T0 = 1_700_000_000.0
QUIET = TickResult(elapsed_h=60 / 3600, passive_observable=True)


def tick(ts: float, **kw) -> ThermalTick:
    values = {
        "ts": ts,
        "local_hour": 12.0,
        "t_in": 21.0,
        "temp_source": "sensor",
        "temp_trusted": True,
        "t_out": 10.0,
        "ambient_trusted": True,
        "activity": ZoneActivity.OFF,
        "plant_quiet": True,
        "sole_active": True,
        "compression_active": False,
    }
    values.update(kw)
    return ThermalTick(**values)


def run(monitor, fit, minutes, *, start=T0, result=QUIET, evidence=None, **kw):
    for k in range(minutes):
        ts = start + 60.0 * k
        monitor.observe(tick(ts, **kw), result, evidence or ElectricalEvidence(ts), fit)
    return start + 60.0 * minutes


def test_quiet_house_reports_collecting_without_attention():
    monitor, fit = LearningMonitor(), PassiveFit()
    run(monitor, fit, 30)
    assert monitor.state is LearningState.COLLECTING
    assert monitor.attention is None


@pytest.mark.parametrize(
    ("kw", "state"),
    [
        ({"activity": ZoneActivity.HEAT, "plant_quiet": False}, LearningState.AC_RUNNING),
        ({"sole_active": False, "plant_quiet": False}, LearningState.OTHER_ROOM_RUNNING),
        ({"unverified_zones": ("east",)}, LearningState.HEAD_REPORT),
    ],
)
def test_waiting_states_name_why_the_house_is_not_quiet(kw, state):
    monitor, fit = LearningMonitor(), PassiveFit()
    run(monitor, fit, 5, **kw)
    assert monitor.state is state


def test_residual_heat_is_settling_not_collecting():
    monitor, fit = LearningMonitor(), PassiveFit()
    run(monitor, fit, 5, result=TickResult(60 / 3600, passive_observable=False))
    assert monitor.state is LearningState.SETTLING


def test_repeated_uncertain_stops_raise_attention_until_raw_data_arrives():
    monitor, fit = LearningMonitor(), PassiveFit()
    now = T0
    for reason in ("decayed", "dwell", "residual", "segment_change"):
        review = ShutdownReview(now - 1800, reason, refused={"residual_uncertain": 6})
        now = run(monitor, fit, 1, start=now, result=replace(QUIET, shutdown=review))
        assert monitor.attention is None
    assert monitor.unconfirmed_stops == 2
    review = ShutdownReview(now - 1800, "decayed", corrected=4, best_bound=0.3)
    now = run(monitor, fit, 1, start=now, result=replace(QUIET, shutdown=review))
    run(monitor, fit, 2, start=now, activity=ZoneActivity.HEAT, plant_quiet=False)
    assert monitor.attention is Attention.DECAY_UNCERTAIN
    assert monitor.report(fit)["last_shutdown"]["corrected_intervals"] == 4
    assert monitor.report(fit)["progress_pct"] == 0
    update = fit.observe(passive_intervals(hours=0.5)[0])
    monitor.observe(tick(now + 120), QUIET, ElectricalEvidence(now + 120), fit, [update])
    assert monitor.unconfirmed_stops == 0 and monitor.attention is None


@pytest.mark.parametrize(
    ("issues", "state"),
    [
        ((EvidenceIssue.NO_GRID, EvidenceIssue.ACCOUNTING_STEP), LearningState.GRID_METER),
        ((EvidenceIssue.KNOWN_LOAD_UNAVAILABLE,), LearningState.LOAD_METER),
        ((EvidenceIssue.ACCOUNTING_STEP,), LearningState.POWER_SETTLING),
        ((EvidenceIssue.BASELINE_UNLEARNED,), LearningState.BASELINE),
        ((EvidenceIssue.NEGATIVE_RESIDUAL,), LearningState.POWER_BALANCE),
    ],
)
def test_power_state_names_the_root_cause(issues, state):
    assert power_state(ElectricalEvidence(T0, issues=issues)) is state


def test_brief_meter_fault_never_asks_for_attention():
    monitor, fit = LearningMonitor(), PassiveFit()
    evidence = ElectricalEvidence(T0, issues=(EvidenceIssue.ACCOUNTING_STEP,))
    minutes = int(FAULT_DWELL_S / 60) - 1
    end = run(monitor, fit, minutes, compression_active=None, evidence=evidence)
    assert monitor.state is LearningState.POWER_SETTLING and monitor.attention is None
    run(monitor, fit, 1, start=end)  # clean again: the dwell clock clears
    assert monitor.fault is None and monitor.attention is None


def test_persistent_meter_fault_asks_for_attention_and_recovers():
    monitor, fit = LearningMonitor(), PassiveFit()
    evidence = ElectricalEvidence(T0, issues=(EvidenceIssue.KNOWN_LOAD_UNAVAILABLE,))
    end = run(monitor, fit, int(FAULT_DWELL_S / 60) + 1, compression_active=None, evidence=evidence)
    assert monitor.attention is Attention.INPUT
    assert monitor.report(fit)["fault"] is LearningState.LOAD_METER
    run(monitor, fit, 1, start=end)
    assert monitor.attention is None


def test_baseline_learning_is_expected_not_a_fault():
    monitor, fit = LearningMonitor(), PassiveFit()
    evidence = ElectricalEvidence(T0, issues=(EvidenceIssue.BASELINE_UNLEARNED,))
    run(monitor, fit, int(FAULT_DWELL_S / 60) * 2, compression_active=None, evidence=evidence)
    assert monitor.state is LearningState.BASELINE and monitor.attention is None


def test_stuck_room_sensor_is_flagged_after_repeated_reports():
    monitor, fit = LearningMonitor(), PassiveFit()
    stuck = IntervalOutcome(None, IntervalKind.UNSUPPORTED, reason="temp_report_repeated")
    result = TickResult(60 / 3600, passive_observable=True, closed=stuck)
    run(monitor, fit, 2, result=result)
    assert monitor.state is LearningState.ROOM_SENSOR and monitor.attention is None
    run(monitor, fit, 1, start=T0 + 120.0, result=result)
    assert monitor.attention is Attention.STUCK_ROOM_SENSOR


def test_a_day_without_quiet_periods_asks_for_attention_until_validated():
    monitor, fit = LearningMonitor(), PassiveFit()
    busy = {"sole_active": False, "plant_quiet": False}
    end = run(monitor, fit, int(NO_PROGRESS_S / 60) - 1, **busy)
    assert monitor.attention is None
    run(monitor, fit, 2, start=end, **busy)
    assert monitor.attention is Attention.NO_QUIET_PERIODS


def test_progress_rises_with_accepted_intervals_before_confidence_does():
    fit = PassiveFit()
    assert fit.validation_progress == 0.0
    intervals = passive_intervals(hours=BLOCK_SAMPLES / 12 * 0.5 + 0.25)[: BLOCK_SAMPLES // 2]
    for interval in intervals:
        assert fit.observe(interval).accepted
    assert 0.0 < fit.validation_progress < 1.0
    assert fit.confidence() == 0.0  # still withheld: the point of the progress view


def test_report_is_plain_data():
    import json

    monitor, fit = LearningMonitor(), PassiveFit()
    run(monitor, fit, 3)
    json.dumps(monitor.report(fit), allow_nan=False)


def test_a_gap_restarts_the_fault_dwell():
    monitor, fit = LearningMonitor(), PassiveFit()
    evidence = ElectricalEvidence(T0, issues=(EvidenceIssue.KNOWN_LOAD_UNAVAILABLE,))
    end = run(monitor, fit, 10, compression_active=None, evidence=evidence)
    later = end + 3600.0
    run(monitor, fit, 10, start=later, compression_active=None, evidence=evidence)
    assert monitor.attention is None
    assert monitor.fault_since == later


def test_rejected_quiet_interval_is_reported_as_rejected():
    monitor, fit = LearningMonitor(), PassiveFit()
    interval = replace(passive_intervals(hours=0.5)[0], t_end=float("nan"))
    update = fit.observe(interval)
    assert not update.accepted
    monitor.observe(tick(T0), QUIET, ElectricalEvidence(T0), fit, [update])
    assert monitor.state is LearningState.REJECTED
    assert monitor.report(fit)["last_rejection"] == update.reason


SETTLING = TickResult(60 / 3600, passive_observable=True, input_problem="temp_untrusted")


def test_restart_warm_up_is_not_a_sensor_problem():
    """After a restart the room sensor needs a few steady reports; that is not a fault."""
    monitor, fit = LearningMonitor(), PassiveFit()
    run(monitor, fit, 5, result=SETTLING, temp_trusted=False, temp_source="external")
    assert monitor.state is LearningState.ROOM_SENSOR_SETTLING and monitor.attention is None
    # A busy house is the more useful explanation meanwhile.
    run(
        monitor,
        fit,
        1,
        start=T0 + 300.0,
        result=SETTLING,
        temp_source="external",
        sole_active=False,
    )
    assert monitor.state is LearningState.OTHER_ROOM_RUNNING


def test_sensor_that_never_settles_asks_for_attention():
    monitor, fit = LearningMonitor(), PassiveFit()
    run(monitor, fit, int(FAULT_DWELL_S / 60) + 1, result=SETTLING, temp_source="external")
    assert monitor.attention is Attention.INPUT


def test_untrusted_head_fallback_is_a_sensor_problem():
    monitor, fit = LearningMonitor(), PassiveFit()
    run(monitor, fit, 1, result=SETTLING, temp_source="heads", sole_active=False)
    assert monitor.state is LearningState.ROOM_SENSOR


def test_expected_decay_refusals_do_not_ask_for_attention():
    """Withheld corrections and unsettled raw readings are not owner faults."""
    monitor, fit = LearningMonitor(), PassiveFit()
    expected = (
        PassiveUpdate(False, "settling_biased", 0.3, proposal_only=True),
        PassiveUpdate(False, "residual_uncertain"),
    )
    now = T0
    for update in expected * 4:
        monitor.observe(tick(now), QUIET, ElectricalEvidence(now), fit, [update])
        now += 60.0
    assert monitor.failed_intervals == 0
    assert monitor.attention is not Attention.INTERVALS_REJECTED
    assert monitor.report(fit)["last_result"] == "residual_uncertain"
    for _ in range(3):
        monitor.observe(
            tick(now), QUIET, ElectricalEvidence(now), fit, [PassiveUpdate(False, "nonfinite")]
        )
        now += 60.0
    assert monitor.attention is Attention.INTERVALS_REJECTED
