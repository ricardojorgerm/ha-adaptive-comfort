"""Interval qualification: which ticks may teach the passive fit (plan S3 passive side)."""

import math
import random
from dataclasses import replace

import pytest

from custom_components.adaptive_comfort.core.tail_decay import MIN_DWELL_S, RESIDUAL_MAX_SD_K_H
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


@pytest.mark.parametrize(
    "interruption",
    [
        {"sole_active": False},  # sibling took over
        {"compression_active": None},  # electrical continuity lost
        {"plant_quiet": True, "compression_active": False},  # compression restarted
    ],
)
def test_ambiguous_stop_edge_is_not_a_sole_run_tail(interruption):
    ticks = winter_cycles(1)
    ticks[5] = replace(ticks[5], **interruption)
    first_off = closed(run(ZoneIntervalBuilder(), ticks))[0]
    assert first_off.kind is IntervalKind.UNSUPPORTED
    assert first_off.reason == "plant_active"
    assert first_off.run_started_ts is None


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


def test_held_phase_cannot_begin_quiet_time_or_bridge_a_sampling_gap():
    builder = ZoneIntervalBuilder()
    held = tick(TS0, 22, phase_held=True, compression_active=False)
    builder.add(held)
    assert builder.plant_quiet_since is None
    builder.add(tick(TS0 + 60, 22))
    builder.add(replace(held, ts=TS0 + 120))
    assert builder.plant_quiet_since == TS0 + 60
    builder.add(replace(held, ts=TS0 + 300))
    assert builder.plant_quiet_since is None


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


# -- measured residual decay -------------------------------------------------------------

FINE_STEP_K = 0.0027


CYCLE_MIN = 34  # 4 min run, then 30 min off of which 3 min are compression run-on


def winter_cycles(
    cycles: int,
    *,
    own: bool = True,
    resolution_k: float = FINE_STEP_K,
    compression: bool | None = True,
    seed: int = 3,
    **overrides,
):
    """Repeated short winter cycles: 4 min run, 3 min run-on, 27 quiet minutes.

    The room drifts at -0.5 K/h and gains 1.5 K/h while the run delivers;
    after the heads stop the coil keeps delivering 2 K/h decaying with a
    4 min time constant (a residual of B < 0 in the room reading). A 0.0027 K
    sensor with 0.001 K noise reads it. ``own`` False: a sibling runs and
    this zone stays off throughout.
    """
    rng = random.Random(seed)
    ticks, temp = [], 21.0
    for m in range(CYCLE_MIN * cycles):
        phase = m % CYCLE_MIN
        running, run_on = phase < 4, 4 <= phase < 7
        ts = TS0 + 60.0 * m
        residual = 0.0 if running else 2.0 * math.exp(-60.0 * (phase - 4) / 240.0)
        temp += (-0.5 + (1.5 if running else residual)) / 60.0
        value = round((temp + rng.gauss(0.0, 0.001)) / resolution_k) * resolution_k
        values = {
            "activity": ZoneActivity.HEAT if running and own else OFF,
            "plant_quiet": not (running or run_on),
            "sole_active": own or not running,
            "compression_active": compression if (running or run_on) else False,
            "temp_observed_ts": ts,
        }
        values.update(overrides)
        ticks.append(tick(ts, value, **values))
    return ticks


def passive_per_cycle(outcomes, cycles: int) -> list[int]:
    counts = [0] * cycles
    for o in outcomes:
        if o.kind is IntervalKind.PASSIVE:
            counts[int((o.interval.start_ts - TS0) // (60.0 * CYCLE_MIN))] += 1
    return counts


def cycles_learning(**case) -> tuple[int, list]:
    """Quiet periods that yielded a passive interval, over five noise draws of 6 cycles."""
    learned, outcomes = 0, []
    for seed in range(5):
        drawn = closed(run(ZoneIntervalBuilder(), winter_cycles(6, seed=seed, **case)))
        learned += sum(n >= 1 for n in passive_per_cycle(drawn, 6))
        outcomes += drawn
    return learned, outcomes


def test_short_own_cycles_learn_from_a_precise_sensor():
    # The fixed settle would yield nothing: 27 quiet minutes < PASSIVE_SETTLE_S.
    learned, outcomes = cycles_learning()
    assert learned >= 15  # of 30 quiet periods
    # Every passive interval starts at least the dwell after the plant fell silent.
    for o in outcomes:
        if o.kind is IntervalKind.PASSIVE:
            assert (o.interval.start_ts - TS0) % (60.0 * CYCLE_MIN) >= 420.0 + MIN_DWELL_S
    builder = ZoneIntervalBuilder()
    run(builder, winter_cycles(6, seed=3))
    assert builder.counts["tail_decay:decayed"] >= 4


def test_sibling_stop_lets_the_off_room_learn_too():
    learned, outcomes = cycles_learning(own=False)
    assert learned >= 20
    assert not any(o.kind is IntervalKind.TAIL for o in outcomes)


@pytest.mark.parametrize(
    "case",
    [
        {"own": False, "compression": None},  # unknown, unqualified plant
        {"resolution_k": 0.1},  # a coarse sensor cannot resolve 23 minutes
        {"temp_observed_ts": None},  # re-polled values are not reports
        {"temp_source": "heads"},  # head internals sit on the coil
    ],
)
def test_without_evidence_short_cycles_keep_the_fixed_settle(case):
    outcomes = closed(run(ZoneIntervalBuilder(), winter_cycles(6, **case)))
    assert not any(o.kind is IntervalKind.PASSIVE for o in outcomes)


def test_startup_restart_gap_and_clock_step_never_shorten_the_settle():
    quiet = [tick(t.ts, t.t_in, temp_observed_ts=t.ts) for t in winter_cycles(4)]
    # Fresh builder on a quiet plant: nothing proves when the last run ended.
    outcomes = closed(run(builder := ZoneIntervalBuilder(), quiet))
    passive = [o for o in outcomes if o.kind is IntervalKind.PASSIVE]
    assert passive and min(o.interval.start_ts for o in passive) - TS0 >= PASSIVE_SETTLE_S
    assert builder.tail is None and "tail_decay:decayed" not in builder.counts
    cycle = winter_cycles(1)
    gap = [*cycle[:12], *[replace(t, ts=t.ts + 400.0) for t in cycle[12:]]]
    builder = ZoneIntervalBuilder()
    run(builder, gap)
    assert builder.counts["tail_decay:reset"] == 1 and builder.tail is None
    builder = ZoneIntervalBuilder()
    run(builder, cycle[:12])
    builder.add(replace(cycle[12], ts=TS0))
    assert builder.counts["tail_decay:reset"] == 1 and builder.tail is None


@pytest.mark.parametrize(
    ("override", "outcome"),
    [
        ({"t_in": None}, "temp_missing"),
        ({"temp_trusted": False}, "temp_untrusted"),
        ({"temp_source": "heads"}, "segment_change"),
        ({"door_open": False}, "segment_change"),
    ],
)
def test_a_dropout_or_segment_change_ends_the_measured_record(override, outcome):
    cycle = winter_cycles(1)
    builder = ZoneIntervalBuilder()
    run(builder, cycle[:12])
    assert builder.tail is not None
    builder.add(replace(cycle[12], **override))
    assert builder.tail is None and builder.counts[f"tail_decay:{outcome}"] == 1
    later = closed(run(builder, cycle[13:]))
    assert not any(o.kind is IntervalKind.PASSIVE for o in later)


def test_the_record_keeps_listening_after_success_on_a_long_quiet_period():
    ticks = winter_cycles(1)
    last = ticks[-1]
    ticks += [  # the room keeps drifting at -0.5 K/h
        replace(
            last,
            ts=last.ts + 60.0 * k,
            temp_observed_ts=last.ts + 60.0 * k,
            t_in=round((last.t_in - 0.5 * k / 60.0) / FINE_STEP_K) * FINE_STEP_K,
        )
        for k in range(1, 120)  # inside MAX_RECORD_S
    ]
    builder = ZoneIntervalBuilder()
    run(builder, ticks[:30])
    settled = builder.tail
    assert settled is not None and settled.settled_ts is not None
    reports = settled.reports
    run(builder, ticks[30:])
    # Still listening for a slow tail, without one the settle stands.
    assert builder.tail is settled and settled.reports > reports
    assert settled.withdrawn == 0
    assert builder.diagnostics()["tail_decay"]["reason"] == "decayed"


def settling_samples(builder, ticks):
    return [s for r in run(builder, ticks) for s in r.settling]


def test_settling_intervals_learn_the_drift_under_the_residual():
    """Switching off is a step: the drift under the fitted residual is passive evidence."""
    builder = ZoneIntervalBuilder()
    samples = settling_samples(builder, winter_cycles(6))
    passive = builder.counts.get("passive", 0)
    assert len(samples) >= 3 * passive >= 12
    drift = [s.interval.rate_k_per_h - s.residual.rate_k_per_h for s in samples]
    assert abs(sum(drift) / len(drift) + 0.5) < 0.05  # truth: -0.5 K/h
    assert all(s.residual.variance <= RESIDUAL_MAX_SD_K_H**2 for s in samples)
    # Released oldest first, never overlapping the settled intervals that follow.
    ends = [s.interval.end_ts for s in samples]
    assert ends == sorted(ends)


def test_a_sibling_run_also_leaves_settling_evidence():
    assert len(settling_samples(ZoneIntervalBuilder(), winter_cycles(6, own=False))) >= 12


@pytest.mark.parametrize(
    "case",
    [
        {"own": False, "compression": None},  # unknown plant: no quiet start to time
        {"temp_observed_ts": None},  # re-polled values are not reports
        {"temp_source": "heads"},  # head internals sit on the coil
    ],
)
def test_without_a_residual_record_settling_is_never_learned(case):
    assert not settling_samples(ZoneIntervalBuilder(), winter_cycles(6, **case))


def fabric_quiet_period(seed: int, *, slow_k: float, minutes: int = 150):
    """A 10 min heat run, then coil (0.6 K, 5 min) and fabric (slow_k, 40 min) decays.

    The room's true passive drift underneath is -0.3 K/h.
    """
    rng = random.Random(seed)
    ticks = [
        with_activity(
            tick(TS0 + 60.0 * m, 21.0, temp_observed_ts=TS0 + 60.0 * m), ZoneActivity.HEAT
        )
        for m in range(10)
    ]
    ticks = [replace(t, plant_quiet=False, compression_active=True) for t in ticks]
    for m in range(1, minutes + 1):
        t, ts = 60.0 * m, TS0 + 600.0 + 60.0 * m
        true = 21.0 - 0.3 * t / 3600.0 - 0.6 * (1 - math.exp(-t / 300.0))
        true -= slow_k * (1 - math.exp(-t / 2400.0))
        value = round((true + rng.gauss(0.0, 0.002)) / FINE_STEP_K) * FINE_STEP_K
        ticks.append(tick(ts, value, temp_observed_ts=ts, compression_active=False))
    end = TS0 + 600.0 + 60.0 * (minutes + 1)
    ticks.append(replace(ticks[-1], ts=end, plant_quiet=False, compression_active=True))
    return ticks


@pytest.mark.parametrize("slow_k", [0.0, 0.5])
def test_a_fabric_tail_is_corrected_out_of_the_whole_quiet_period(slow_k):
    """Fabric that first looks like drift: every quiet interval waits for its correction."""
    drift = []
    for seed in range(4):
        builder = ZoneIntervalBuilder()
        for result in run(builder, fabric_quiet_period(seed, slow_k=slow_k)):
            assert (
                result.closed is None
                or result.closed.kind is not IntervalKind.PASSIVE
                or (result.closed.held)
            )
            drift += [s.interval.rate_k_per_h - s.residual.rate_k_per_h for s in result.settling]
    assert len(drift) >= 4 * 20
    assert abs(sum(drift) / len(drift) + 0.3) < 0.06


def test_repeated_short_fabric_tails_never_certify_their_own_drift():
    from custom_components.adaptive_comfort.core.thermal import ThermalModel

    model = ThermalModel(30)
    for i in range(48):
        builder = ZoneIntervalBuilder()
        for t in fabric_quiet_period(i, slow_k=0.5, minutes=45):
            dt = i * 7200
            result = builder.add(
                replace(
                    t,
                    ts=t.ts + dt,
                    temp_observed_ts=t.temp_observed_ts + dt,
                    local_hour=(t.local_hour + dt / 3600) % 24,
                )
            )
            for s in result.settling:
                assert model.observe_settling(s).proposal_only
            if result.closed:
                model.observe(result.closed)
    fit = model.fits[True]
    assert fit.response.stats.count >= 200
    assert fit.response.support.episodes == 48
    assert fit.response.stats.weight <= 48
    assert fit.samples == fit.pending.stats.count == fit.holdout.samples == 0
    assert fit.reliability.blocks == fit.confidence() == fit.validation_progress == 0
    assert fit.delivery_basis_problem() == "passive_unlearned"


@pytest.mark.parametrize("seed", [0, 1, 8])
@pytest.mark.parametrize("minutes", [60, 90])
def test_fast_verdict_cannot_validate_an_unresolved_fabric_mode(minutes, seed):
    samples = settling_samples(
        ZoneIntervalBuilder(), fabric_quiet_period(seed, slow_k=0.5, minutes=minutes)
    )
    assert samples and not any(s.settled for s in samples)


def test_withdrawn_verdict_is_rechecked_before_release():
    builder = ZoneIntervalBuilder()
    withdrawn = []
    late = []
    for tick_ in fabric_quiet_period(0, slow_k=0.5):
        result = builder.add(tick_)
        for sample in result.settling:
            tail = builder.tail
            if tail and tail.withdrawn and not tail.settled_at(sample.interval.start_ts):
                withdrawn.append(sample)
            if sample.settled:
                late.append(sample)
    assert withdrawn and not any(s.settled for s in withdrawn)
    assert late and all(s.residual.raw_safe for s in late)


def _measured_shutdowns(sign, *, cycles, minutes=42, quantum=FINE_STEP_K, noise=0.001):
    """Known 1R1C drift plus a three-minute coil transient, sampled every minute."""
    rng = random.Random(12)
    mode = ZoneActivity.HEAT if sign > 0 else ZoneActivity.COOL
    for i in range(cycles):
        ts = TS0 + i * 7200
        outdoor = 22 - sign * (3.25 + 2.25 * math.sin(1.7 * i))

        def report(m, value, running=False, *, ts=ts, outdoor=outdoor):
            stamp = ts + 60 * m
            return tick(
                stamp,
                value,
                temp_observed_ts=stamp,
                activity=mode if running else OFF,
                compression_active=running,
                plant_quiet=not running,
                t_out=outdoor,
                t_house=None,
            )

        yield report(-1, 22, True)
        for m in range(minutes):
            # Exact solution with k_out = 0.12/h and exponentially fading input.
            drift = math.exp(-0.12 * m / 60)
            true = outdoor + (22 - outdoor) * drift + sign * 0.12 * (drift - math.exp(-m / 3))
            reading = round((true + rng.gauss(0, noise)) / quantum) * quantum
            yield report(m, reading)
        yield report(minutes, reading, True)


@pytest.mark.parametrize("sign", [1, -1], ids=["heat", "cool"])
def test_short_shutdowns_validate_raw_drift_across_independent_cycles(sign):
    from custom_components.adaptive_comfort.core.tail_decay import RATE_TOL_K_H
    from custom_components.adaptive_comfort.core.thermal import ThermalModel

    builder = ZoneIntervalBuilder()
    builder.learned_settle_s = 90 * 60  # only relevant if evidence is missing
    model = ThermalModel(30)
    stops = set()
    for item in _measured_shutdowns(sign, cycles=48):
        result = builder.add(item)
        for sample in result.settling:
            update = model.observe_settling(sample)
            if sample.settled:
                assert update.accepted and not update.proposal_only
                assert sample.residual.age_s < PASSIVE_SETTLE_S
                assert sample.residual.raw_bound_k_per_h <= RATE_TOL_K_H
                stops.add(sample.interval.start_ts - sample.residual.age_s)
        if result.closed:
            assert model.observe(result.closed).passive is None
        if len(stops) <= 1:
            assert model.confidence(True) == 0
    fit = model.fits[True]
    assert len(stops) >= 12
    assert fit.reliability.blocks >= 3 and fit.confidence() > 0
    assert fit.delivery_basis_problem() is None
    assert fit.theta[0] == pytest.approx(0.12, abs=0.01)
    assert fit.response.stats.count > 0


def test_a_precise_short_stop_can_qualify_while_coarse_readings_cannot():
    precise = settling_samples(
        ZoneIntervalBuilder(),
        _measured_shutdowns(1, cycles=8, minutes=27, quantum=0.001, noise=0.0001),
    )
    assert any(s.settled for s in precise)
    builder = ZoneIntervalBuilder()
    coarse = settling_samples(builder, _measured_shutdowns(1, cycles=8, quantum=0.1, noise=0.01))
    assert not any(s.settled for s in coarse)
    assert not builder.counts.get("settled_released")


@pytest.mark.parametrize("minutes", [10, 45, 150])
def test_shutdown_review_combines_all_batches_and_counts_refusals(minutes):
    builder = ZoneIntervalBuilder()
    results = run(builder, fabric_quiet_period(0, slow_k=0.5, minutes=minutes))
    assert all(r.shutdown is None for r in results[:-1])
    review = results[-1].shutdown
    assert review is not None
    released = [s for r in results for s in r.settling]
    assert review.settled == sum(s.settled for s in released)
    assert review.corrected == sum(not s.settled for s in released)
    assert review.refused == {
        key.split(":")[1]: n
        for key, n in builder.counts.items()
        if key.startswith("settling_refused:")
    }
    if minutes == 10:
        assert not released and review.refused == {"dwell": 1}
    if minutes == 150:
        assert len([r for r in results if r.settling]) > 1


def test_no_record_keeps_the_fixed_floor_and_longer_learned_wait():
    for learned, expected in [(15, 45), (75, 75)]:
        builder = ZoneIntervalBuilder()
        builder.learned_settle_s = learned * 60
        outcomes = closed(run(builder, quiet_run(90)))
        first = next(o for o in outcomes if o.kind is IntervalKind.PASSIVE)
        assert first.interval.start_ts - TS0 == expected * 60
