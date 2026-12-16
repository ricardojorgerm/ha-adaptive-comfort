"""Source qualification (plan S2): units, finiteness, report time, cadence."""

from __future__ import annotations

import math

import pytest

from custom_components.adaptive_comfort.core.source import (
    POLICY_OUTDOOR_PROBE,
    POLICY_ROOM,
    POLICY_WEATHER,
    AgePolicy,
    Quality,
    Quantity,
    SourceContinuity,
    SourceRegistry,
    SourceTracker,
    normalize,
    observe,
    parse_number,
)

T0 = 1_750_000_000.0


@pytest.mark.parametrize(
    ("raw", "unit", "quantity", "expected"),
    [
        ("21.5", "°C", Quantity.TEMPERATURE, 21.5),
        (70.7, "°F", Quantity.TEMPERATURE, 21.5),
        (294.65, "K", Quantity.TEMPERATURE, 21.5),
        ("1.2", "kW", Quantity.POWER, 1200.0),
        (3412.14, "BTU/h", Quantity.POWER, 1000.0),
        ("5.5", None, Quantity.ENERGY, 5500.0),  # undeclared energy defaults to kWh
        (3.6, "MJ", Quantity.ENERGY, 1000.0),
        (0.1, "in", Quantity.PRECIPITATION, 2.54),
        ("55", "%", Quantity.HUMIDITY, 55.0),
    ],
)
def test_normalizes_declared_units_to_canonical(raw, unit, quantity, expected):
    value, quality = normalize(raw, unit, quantity)
    assert quality is Quality.OK
    assert value == pytest.approx(expected, abs=1e-3)


@pytest.mark.parametrize(
    ("raw", "unit", "quality"),
    [
        ("unavailable", "°C", Quality.UNAVAILABLE),
        ("unknown", "°C", Quality.UNAVAILABLE),
        (None, "°C", Quality.UNAVAILABLE),
        ("", "°C", Quality.UNAVAILABLE),
        ("warm", "°C", Quality.NON_NUMERIC),
        (True, "°C", Quality.NON_NUMERIC),  # a bool is not a reading
        ("nan", "°C", Quality.NON_FINITE),
        (math.inf, "°C", Quality.NON_FINITE),
        (21.0, "furlong", Quality.BAD_UNIT),
        (-80.0, "°C", Quality.OUT_OF_RANGE),
        (250.0, "°C", Quality.OUT_OF_RANGE),
    ],
)
def test_rejects_unusable_readings(raw, unit, quality):
    assert normalize(raw, unit, Quantity.TEMPERATURE) == (None, quality)


def test_parse_number_is_unit_agnostic():
    assert parse_number("1500") == (1500.0, Quality.OK)
    assert parse_number("-inf") == (None, Quality.NON_FINITE)


def test_caller_bounds_override_quantity_range():
    assert normalize(45.0, "°C", Quantity.TEMPERATURE, bounds=(-30, 40)) == (
        None,
        Quality.OUT_OF_RANGE,
    )


def test_report_time_far_in_the_future_is_rejected():
    ahead = observe("s", Quantity.TEMPERATURE, 20.0, received_ts=T0, observed_ts=T0 + 3600)
    skewed = observe("s", Quantity.TEMPERATURE, 20.0, received_ts=T0, observed_ts=T0 + 30)
    assert ahead.quality is Quality.FUTURE and ahead.value is None
    assert skewed.ok and skewed.age_s == 0.0


def _report(tracker, value, observed_ts, received_ts):
    obs = observe(
        "sensor.x", Quantity.TEMPERATURE, value, received_ts=received_ts, observed_ts=observed_ts
    )
    return tracker.admit(obs)


def test_repeated_polls_of_one_report_add_no_evidence():
    tracker = SourceTracker(POLICY_ROOM)
    first = _report(tracker, 20.0, T0, T0)
    polls = [_report(tracker, 20.0, T0, T0 + k * 60) for k in range(1, 6)]
    assert first.new_report and first.sequence == 1
    assert not any(p.new_report for p in polls)
    assert {p.sequence for p in polls} == {1}
    # An unchanged value re-reported later is new evidence (the sensor is alive).
    again = _report(tracker, 20.0, T0 + 600, T0 + 600)
    assert again.new_report and again.sequence == 2


def test_without_report_time_only_a_changed_value_is_new():
    tracker = SourceTracker(POLICY_ROOM)

    def admit(value, ts):
        return tracker.admit(observe("s", Quantity.TEMPERATURE, value, received_ts=ts))

    assert admit(20.0, T0).new_report
    assert not admit(20.0, T0 + 60).new_report
    assert admit(20.1, T0 + 120).new_report


def test_staleness_follows_the_learned_report_cadence():
    tracker = SourceTracker(POLICY_OUTDOOR_PROBE)
    for k in range(10):  # reports every 60 s
        _report(tracker, 15.0, T0 + 60 * k, T0 + 60 * k)
    assert tracker.stale_after_s == POLICY_OUTDOOR_PROBE.min_stale_s
    last = T0 + 540
    assert _report(tracker, 15.0, last, last + 240).quality is Quality.OK
    stale = _report(tracker, 15.0, last, last + 400)
    assert stale.quality is Quality.STALE
    assert stale.value == 15.0  # still readable for display, never as evidence
    assert not stale.ok


def test_hourly_weather_is_not_stale_between_updates():
    tracker = SourceTracker(POLICY_WEATHER)
    for k in range(4):
        _report(tracker, 12.0, T0 + 3600 * k, T0 + 3600 * k)
    assert _report(tracker, 12.0, T0 + 3 * 3600, T0 + 3 * 3600 + 3000).ok
    assert tracker.stale_after_s <= POLICY_WEATHER.max_stale_s


def test_source_clock_reset_counts_as_a_new_report():
    tracker = SourceTracker(POLICY_ROOM)
    _report(tracker, 20.0, T0, T0)
    reset = _report(tracker, 20.5, T0 - 7200, T0 + 60)
    assert reset.new_report and reset.sequence == 2


def test_registry_restores_known_sources_only():
    registry = SourceRegistry()
    registry.admit(
        observe("sensor.a", Quantity.TEMPERATURE, 20, received_ts=T0, observed_ts=T0), POLICY_ROOM
    )
    registry.admit(
        observe("sensor.gone", Quantity.TEMPERATURE, 20, received_ts=T0, observed_ts=T0),
        POLICY_ROOM,
    )
    restored = SourceRegistry()
    restored.restore(registry.to_dict(), {"sensor.a": POLICY_ROOM})
    assert set(restored.trackers) == {"sensor.a"}
    # The report seen before the restart is not evidence again after it.
    again = restored.admit(
        observe("sensor.a", Quantity.TEMPERATURE, 20, received_ts=T0 + 30, observed_ts=T0),
        POLICY_ROOM,
    )
    assert not again.new_report


def test_policy_change_rebuilds_the_tracker():
    registry = SourceRegistry()
    tracker = registry.tracker("s", POLICY_ROOM)
    assert registry.tracker("s", AgePolicy(1.0, 2.0)) is not tracker


def test_continuity_marks_a_source_switch_and_resettles():
    continuity = SourceContinuity()
    assert continuity.observe("external", T0, True)
    assert not continuity.observe("external", T0 + 60, True)
    assert continuity.settled(T0 + 600, 600, 2)
    assert continuity.observe("heads", T0 + 660, True)
    assert continuity.epoch == 2
    assert not continuity.settled(T0 + 700, 600, 2)
