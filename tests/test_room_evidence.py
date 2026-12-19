"""Room evidence: distinct reports, spikes, crossings, trends (core, no HA)."""

from __future__ import annotations

import pytest

from custom_components.adaptive_comfort.core.room_evidence import (
    CONFIRM_MAX_S,
    LEVEL_WINDOW_S,
    SUSPECT_PERSIST_S,
    RoomEvidence,
)

T0 = 1_800_000_000.0
SIGMA = 0.1


def seeded(values, *, period=60.0, source="external") -> tuple[RoomEvidence, float]:
    ev = RoomEvidence()
    ts = T0
    for value in values:
        ev.observe(source, ts, value, SIGMA, ts)
        ts += period
    return ev, ts - period


def test_duplicate_report_adds_nothing():
    ev, last = seeded([22.0] * 5)
    assert ev.observe("external", last, 22.0, SIGMA, last + 60.0) == "duplicate"
    assert ev.observe("external", None, 22.0, SIGMA, last + 120.0, new_report=False) == (
        "duplicate"
    )
    assert len(ev.view().reports) == 5


def test_isolated_spike_is_rejected_and_history_kept():
    ev, last = seeded([22.0] * 5)
    assert ev.observe("external", last + 60.0, 23.0, SIGMA, last + 60.0) == "suspect"
    assert ev.view().level == 22.0
    assert ev.view().suspect == (last + 60.0, 23.0)
    assert ev.observe("external", last + 120.0, 22.05, SIGMA, last + 120.0) == "rejected"
    view = ev.view()
    assert view.suspect is None and view.rejected == 1
    assert [v for _t, v in view.reports][-2:] == [22.0, 22.05]


def test_agreeing_second_report_confirms_a_real_step():
    ev, last = seeded([22.0] * 5)
    ev.observe("external", last + 60.0, 23.0, SIGMA, last + 60.0)
    assert ev.observe("external", last + 120.0, 23.1, SIGMA, last + 120.0) == "step"
    assert ev.view().reports[-2:] == ((last + 60.0, 23.0), (last + 120.0, 23.1))


def test_standing_suspect_on_a_slow_sensor_is_accepted():
    ev, last = seeded([22.0] * 5)
    ev.observe("external", last + 60.0, 23.0, SIGMA, last + 60.0)
    early = last + 60.0 + SUSPECT_PERSIST_S - 60.0
    assert ev.observe("external", last + 60.0, 23.0, SIGMA, early) == "duplicate"
    late = last + 60.0 + SUSPECT_PERSIST_S
    assert ev.observe("external", last + 60.0, 23.0, SIGMA, late) == "persisted"
    assert ev.view().level == 23.0  # stood longer than the level window


def test_level_is_median_then_the_standing_report():
    ev, last = seeded([22.0, 22.0, 22.3])
    assert ev.view().level == 22.0  # median of the last three
    ev.observe("external", last, 22.3, SIGMA, last + LEVEL_WINDOW_S)
    assert ev.view().level == 22.3  # a report-on-change sensor went quiet


def test_source_switch_and_dropout_keep_each_history():
    ev, last = seeded([22.0] * 5)
    ev.missing()
    assert ev.view() is None
    ev.observe("head_proxy", last + 120.0, 20.0, 0.5, last + 120.0)
    assert ev.view().source == "head_proxy"
    assert ev.switched_ts == last + 120.0
    ev.observe("external", last + 180.0, 22.1, SIGMA, last + 180.0)
    view = ev.view()
    assert view.source == "external" and len(view.reports) == 6
    assert all(v >= 22.0 for _t, v in view.reports)  # proxy bias never mixed in


@pytest.mark.parametrize("above", [True, False])
def test_crossing_needs_corroboration_unless_large(above):
    sign = 1.0 if above else -1.0
    edge = 22.0
    ev, last = seeded([edge - sign * 0.2] * 5)
    now = last
    for i in range(1, 4):
        now = last + 60.0 * i
        ev.observe("external", now, edge + sign * 0.05 * i, SIGMA, now)
        verdict = ev.view().crossing(edge, above=above, now=now)
        assert verdict == "pending"  # 3 reports spanning only 120 s
    now += 60.0
    ev.observe("external", now, edge + sign * 0.2, SIGMA, now)
    assert ev.view().crossing(edge, above=above, now=now) == "confirmed"  # 4 spanning 180 s
    # A large excursion confirms on two agreeing reports.
    big, last = seeded([edge] * 5)
    for i in (1, 2):
        ts = last + 60.0 * i
        big.observe("external", ts, edge + sign * 0.9, SIGMA, ts)
    assert big.view().crossing(edge, above=above, now=last + 120.0) == "confirmed"


def test_jitter_back_across_restarts_the_run_and_lone_report_is_bounded():
    ev, last = seeded([21.9] * 5)
    for i, v in enumerate((22.05, 21.98, 22.04, 21.99, 22.03)):
        ts = last + 60.0 * (i + 1)
        ev.observe("external", ts, v, SIGMA, ts)
        assert ev.view().crossing(22.0, above=True, now=ts) != "confirmed"
    lone = last + 300.0
    assert ev.view().crossing(22.0, above=True, now=lone + CONFIRM_MAX_S) == "confirmed"


def test_trend_slope_and_honest_sigma():
    ev, last = seeded([22.0 + 0.01 * i for i in range(20)])  # 0.6 K/h
    trend = ev.view().trend(since=T0, now=last)
    assert trend is not None
    assert trend.slope_k_h == pytest.approx(0.6, abs=0.05)
    assert trend.sigma_k_h < 0.1
    short, last = seeded([22.0, 22.1])
    assert short.view().trend(since=T0, now=last) is None  # cannot support a slope
