"""Interval qualification: which ticks may teach the passive fit (plan S3 passive side)."""

import math

import pytest

from custom_components.adaptive_comfort.core.thermal_intervals import (
    DELIVERY_LAG_S,
    INTERVAL_S,
    PASSIVE_SETTLE_S,
    DeliveryPhase,
    IntervalKind,
    ZoneActivity,
    ZoneIntervalBuilder,
    zone_activity,
)
from custom_components.adaptive_comfort.core.types import HeadObservation
from tests.thermal_fixtures import TS0, tick, with_activity

OFF = ZoneActivity.OFF


def head(selected: str | None, action: str | None = None, *, available: bool = True):
    return HeadObservation(
        entity_id="climate.x",
        available=available,
        selected_mode=selected,
        reported_action=action,
        observed_ts=TS0,
        state_since=TS0,
    )


@pytest.mark.parametrize(
    ("heads", "expected"),
    [
        ((head("off", "off"), head("off", "off")), ZoneActivity.OFF),
        ((head("off", "off"), head("off", "off", available=False)), ZoneActivity.UNKNOWN),
        ((), ZoneActivity.UNKNOWN),
        ((head(None),), ZoneActivity.UNKNOWN),
        ((head("auto", "heating"),), ZoneActivity.UNKNOWN),  # direction ambiguous
        ((head("heat", "idle"),), ZoneActivity.HEAT_IDLE),
        ((head("heat", "heating"), head("heat", "idle")), ZoneActivity.HEAT),
        ((head("cool", "cooling"),), ZoneActivity.COOL),
        ((head("dry", "drying"),), ZoneActivity.COOL),
        ((head("cool", "idle"),), ZoneActivity.COOL_IDLE),
        ((head("heat", "heating"), head("cool", "idle")), ZoneActivity.CONFLICT),
        ((head("heat", "cooling"),), ZoneActivity.CONFLICT),
        ((head("off", "heating"), head("heat", "idle")), ZoneActivity.CONFLICT),
        ((head("heat", "defrosting"),), ZoneActivity.UNKNOWN),
        ((head("heat"),), ZoneActivity.HEAT_IDLE),
        ((head("fan_only", "fan"), head("off", "off")), ZoneActivity.FAN),
    ],
)
def test_zone_activity_never_mistakes_unknown_for_off(heads, expected):
    assert zone_activity(heads) is expected


def test_stale_or_future_head_report_does_not_prove_quiet():
    heads = (head("off"),)
    assert zone_activity(heads, at_ts=TS0 + 1.0, max_age_s=60.0) is OFF
    assert zone_activity(heads, at_ts=TS0 + 61.0, max_age_s=60.0) is ZoneActivity.UNKNOWN
    assert zone_activity(heads, at_ts=TS0 - 1.0, max_age_s=60.0) is ZoneActivity.UNKNOWN


def run(builder, ticks):
    return [builder.add(t) for t in ticks]


def closed(results):
    return [r.closed for r in results if r.closed is not None]


def quiet_run(minutes: int, start: float = TS0, temp=lambda m: 22.0, **overrides):
    return [tick(start + 60.0 * m, temp(m), **overrides) for m in range(minutes + 1)]


def test_quiet_plant_is_passive_only_after_the_settle():
    results = run(ZoneIntervalBuilder(), quiet_run(120))
    outcomes = closed(results)
    assert all(o.interval.end_ts - o.interval.start_ts == INTERVAL_S for o in outcomes)
    settling = [o for o in outcomes if o.kind is IntervalKind.UNSUPPORTED]
    passive = [o for o in outcomes if o.kind is IntervalKind.PASSIVE]
    assert {o.reason for o in settling} == {"settling"}
    assert min(o.interval.start_ts for o in passive) - TS0 >= PASSIVE_SETTLE_S
    assert max(o.interval.start_ts for o in settling) - TS0 < PASSIVE_SETTLE_S
    # The tick-level flag the runtime uses to forget the transient overlay.
    assert not results[10].passive_observable and results[-1].passive_observable


def test_selected_idle_zone_is_delivery_hold_never_passive():
    ticks = [with_activity(t, ZoneActivity.HEAT_IDLE) for t in quiet_run(120)]
    outcomes = closed(run(ZoneIntervalBuilder(), ticks))
    assert outcomes
    assert {o.kind for o in outcomes} == {IntervalKind.DELIVERY}
    assert {o.phase for o in outcomes} == {DeliveryPhase.HOLD}
    assert {o.direction for o in outcomes} == {"heat"}


def test_sibling_only_heating_blocks_passive_and_restarts_the_settle():
    builder = ZoneIntervalBuilder()
    sibling = [with_activity(t, OFF, plant_quiet=False, sole_active=False) for t in quiet_run(120)]
    outcomes = closed(run(builder, sibling))
    assert {(o.kind, o.reason) for o in outcomes} == {(IntervalKind.UNSUPPORTED, "plant_active")}
    stop = TS0 + 120 * 60.0
    after = closed(run(builder, quiet_run(120, start=stop + 60.0)))
    passive = [o for o in after if o.kind is IntervalKind.PASSIVE]
    assert passive and min(o.interval.start_ts for o in passive) - stop >= PASSIVE_SETTLE_S
    # The sibling's tail is not attributed to this zone.
    assert not any(o.kind is IntervalKind.TAIL for o in after)


def test_own_sole_run_then_tail_then_passive():
    builder = ZoneIntervalBuilder()
    run_ticks = [with_activity(t, ZoneActivity.COOL) for t in quiet_run(30)]
    off_start = TS0 + 31 * 60.0
    outcomes = closed(run(builder, [*run_ticks, *quiet_run(90, start=off_start)]))
    kinds = [o.kind for o in outcomes]
    first_tail = kinds.index(IntervalKind.TAIL)
    assert IntervalKind.DELIVERY in kinds[:first_tail]
    tails = [o for o in outcomes if o.kind is IntervalKind.TAIL]
    assert {(o.direction, o.phase) for o in tails} == {("cool", DeliveryPhase.TAIL)}
    passive = [o for o in outcomes if o.kind is IntervalKind.PASSIVE]
    assert passive and min(o.interval.start_ts for o in passive) - off_start >= PASSIVE_SETTLE_S
    assert max(o.interval.start_ts for o in tails) < min(o.interval.start_ts for o in passive)


def test_run_identity_spans_delivery_and_tail_and_changes_per_run():
    builder = ZoneIntervalBuilder()
    first = [with_activity(t, ZoneActivity.COOL) for t in quiet_run(30)]
    off = quiet_run(20, start=TS0 + 31 * 60.0)
    second = [with_activity(t, ZoneActivity.COOL) for t in quiet_run(30, start=TS0 + 52 * 60.0)]
    outcomes = closed(run(builder, [*first, *off, *second]))
    ids = [
        (o.kind, o.run_started_ts)
        for o in outcomes
        if o.kind in (IntervalKind.DELIVERY, IntervalKind.TAIL)
    ]
    # The tail belongs to the run that just ended; the next run is another episode.
    assert {rid for kind, rid in ids if kind is IntervalKind.TAIL} == {TS0}
    assert {rid for _, rid in ids} == {TS0, TS0 + 52 * 60.0}
    assert all(o.run_started_ts is None for o in outcomes if o.direction is None)


def test_tail_of_shared_run_is_not_this_zones_episode():
    builder = ZoneIntervalBuilder()
    shared = [
        with_activity(t, ZoneActivity.COOL, sole_active=False, plant_quiet=False)
        for t in quiet_run(30)
    ]
    outcomes = closed(run(builder, [*shared, *quiet_run(40, start=TS0 + 31 * 60.0)]))
    assert not any(o.kind is IntervalKind.TAIL for o in outcomes)
    assert any(o.reason == "settling" for o in outcomes)


def test_startup_lag_phase_then_steady():
    ticks = [with_activity(t, ZoneActivity.HEAT) for t in quiet_run(40)]
    outcomes = closed(run(ZoneIntervalBuilder(), ticks))
    phases = [(o.interval.start_ts - TS0, o.phase) for o in outcomes]
    assert all(p is DeliveryPhase.STARTUP for s, p in phases if s < DELIVERY_LAG_S)
    assert all(p is DeliveryPhase.STEADY for s, p in phases if s >= DELIVERY_LAG_S)


@pytest.mark.parametrize(
    ("override", "reason"),
    [
        ({"t_in": None}, "temp_missing"),
        ({"t_in": math.nan}, "temp_missing"),
        ({"temp_trusted": False}, "temp_untrusted"),
        ({"ambient_trusted": False}, "ambient_untrusted"),
        ({"t_out": None}, "ambient_untrusted"),
        ({"solar_scale": math.inf}, "inputs_nonfinite"),
        ({"temp_source": "heads"}, "segment_change"),
        ({"door_open": False}, "segment_change"),
        ({"house_key": "other,aux"}, "segment_change"),
        ({"outdoor_exhaust_on": True}, "segment_change"),
    ],
)
def test_discontinuity_drops_the_open_interval(override, reason):
    builder = ZoneIntervalBuilder()
    ticks = quiet_run(3)
    run(builder, ticks)
    values = {"t_in": 22.0, **override}
    result = builder.add(tick(TS0 + 240.0, **values))
    assert result.discarded == reason
    assert builder.counts[f"discarded:{reason}"] == 1
    after = closed(run(builder, quiet_run(10, start=TS0 + 300.0)))
    # No interval spans the discontinuity.
    assert all(o.interval.start_ts >= TS0 + 240.0 for o in after)


def test_gap_and_clock_step_reset_the_plant_settle():
    builder = ZoneIntervalBuilder()
    run(builder, quiet_run(60))
    assert builder.plant_quiet_since == TS0
    gap = builder.add(tick(TS0 + 3600.0 + 400.0, 22.0))
    assert gap.discarded == "gap" and builder.plant_quiet_since == TS0 + 4000.0
    back = builder.add(tick(TS0 + 1000.0, 22.0))
    assert back.discarded == "clock_backwards" and builder.plant_quiet_since is None
    # The new timeline is adopted: learning is not locked out.
    later = run(builder, quiet_run(5, start=TS0 + 1060.0))
    assert closed(later)


def test_polling_one_room_report_cannot_create_a_passive_increment():
    builder = ZoneIntervalBuilder(settle_s=0.0)
    outcomes = closed(run(builder, quiet_run(15, temp_observed_ts=TS0)))
    assert {(o.kind, o.reason) for o in outcomes} == {
        (IntervalKind.UNSUPPORTED, "temp_report_repeated")
    }


def test_repeated_tick_cannot_reset_an_open_quiet_interval():
    ticks = quiet_run(5)
    results = run(ZoneIntervalBuilder(settle_s=0.0), [ticks[0], ticks[0], *ticks[1:]])
    assert len(closed(results)) == 1
    assert closed(results)[0].interval.start_ts == TS0


def test_source_step_is_never_learned():
    """Plan 13.4 probe: a 0.5 K step at a source switch was accepted as a passive sample."""
    builder = ZoneIntervalBuilder(settle_s=0.0)
    ticks = [
        *quiet_run(10),
        *[tick(TS0 + 60.0 * m, 22.5, temp_source="heads") for m in range(11, 30)],
    ]
    outcomes = closed(run(builder, ticks))
    assert all(abs(o.interval.rate_k_per_h) < 1e-9 for o in outcomes)
    assert builder.counts["discarded:segment_change"] == 1


def test_interval_inputs_are_synchronized_time_weighted_means():
    builder = ZoneIntervalBuilder()
    times = [0.0, 30.0, 150.0, 270.0, 300.0]  # irregular sampling
    ticks = [
        tick(TS0 + t, 22.0 + t / 300.0, t_out=10.0 + t / 30.0, t_house=21.0, p_ac_w=600.0)
        for t in times
    ]
    outcome = closed(run(builder, ticks))[0]
    interval = outcome.interval
    assert interval.t_start == 22.0 and interval.t_end == 23.0
    assert interval.rate_k_per_h == pytest.approx(12.0)
    # Linear signals: the trapezoid mean is the midpoint, not the endpoint average.
    assert interval.t_out_mean == pytest.approx(15.0)
    assert interval.t_in_mean == pytest.approx(22.5)
    assert outcome.energy_wh == pytest.approx(50.0)


def test_energy_unknown_when_any_tick_lacks_power():
    ticks = [tick(TS0 + 60.0 * m, 22.0, p_ac_w=None if m == 2 else 500.0) for m in range(6)]
    outcome = closed(run(ZoneIntervalBuilder(), ticks))[0]
    assert outcome.energy_wh is None


def test_humidity_balance_uses_a_matched_mean_and_requires_coverage():
    wet = [
        tick(TS0 + 60.0 * m, 22.0, w_in=0.010 if 1 <= m <= 4 else 0.008, w_out=0.007)
        for m in range(6)
    ]
    measured = closed(run(ZoneIntervalBuilder(settle_s=0.0), wet))[0]
    assert measured.interval.w_start == measured.interval.w_end == 0.008
    assert measured.interval.w_in_mean == pytest.approx(0.0096)
    wet[2] = tick(TS0 + 120.0, 22.0, w_out=0.007)
    incomplete = closed(run(ZoneIntervalBuilder(settle_s=0.0), wet))[0]
    assert incomplete.kind is IntervalKind.PASSIVE
    assert incomplete.interval.w_start is None and incomplete.interval.w_in_mean is None


def test_local_hour_mid_uses_elapsed_time_across_midnight():
    start = TS0 + 23.98 * 3600.0
    ticks = [tick(start + 60.0 * m, 22.0, local_hour=(23.98 + m / 60.0) % 24.0) for m in range(6)]
    interval = closed(run(ZoneIntervalBuilder(), ticks))[0].interval
    # 23.98 h + 2.5 min wraps to 00:01.3, not the 12:00 an average of clock hours gives.
    assert interval.local_hour_mid == pytest.approx(0.98 + 2.5 / 60.0 - 1.0, abs=1e-9)
