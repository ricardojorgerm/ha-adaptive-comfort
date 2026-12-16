"""TimeSeries ring buffer."""

from custom_components.adaptive_comfort.core.series import TimeSeries


def test_value_at_returns_scalar_not_tuple():
    s = TimeSeries()
    s.append(100.0, 0.010)
    s.append(400.0, 0.012)
    earlier = s.value_at(400.0 - 300.0)
    assert isinstance(earlier, float)
    assert earlier == 0.010


def test_value_at_none_when_too_old():
    s = TimeSeries()
    s.append(100.0, 1.0)
    assert s.value_at(1000.0, max_age_s=60.0) is None


def test_interval_mean_holds_each_report_until_the_next():
    s = TimeSeries()
    s.append(0.0, 20.0)
    s.append(600.0, 22.0)  # change-only sensor: one report per change
    mean = s.interval_mean(300.0, 900.0, max_hold_s=3600.0)
    assert mean is not None
    assert mean.value == 21.0  # 300 s at 20, 300 s at 22
    assert mean.coverage == 1.0


def test_interval_mean_reports_uncovered_time():
    s = TimeSeries()
    s.append(0.0, 20.0)
    mean = s.interval_mean(0.0, 1200.0, max_hold_s=600.0)
    assert mean is not None
    assert mean.value == 20.0
    assert mean.coverage == 0.5  # a dead sensor is not held forever
    assert s.interval_mean(1300.0, 1400.0, max_hold_s=600.0) is None


def test_repeated_timestamps_add_no_points():
    s = TimeSeries()
    s.append(100.0, 1.0)
    s.append(100.0, 5.0)
    s.append(50.0, 9.0)
    assert len(s) == 1


def test_clear_forgets_history():
    s = TimeSeries()
    s.append(1.0, 1.0)
    s.clear()
    assert len(s) == 0 and s.latest is None
