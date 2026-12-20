"""One qualified, debounced electrical evidence record for plant, park and starts (P4)."""

from dataclasses import replace

import pytest

from custom_components.adaptive_comfort.core import park, plant, power, source
from custom_components.adaptive_comfort.core.power import (
    ElectricalTracker,
    EvidenceIssue,
    HeadActivity,
    PowerSample,
    StartCounter,
)
from custom_components.adaptive_comfort.core.types import (
    STATE_COOLING,
    STATE_FAN_ONLY,
    STATE_HEATING,
    STATE_STANDBY,
    HouseSnapshot,
    Settings,
)

T0 = 1_700_000_000.0
BASE = 300.0  # learned baseline slot (W)
FLOOR = park.fan_floor_w(1)  # 75 W: one drawing head


def meter(entity_id: str, watts: float | None, ts: float, *, unit: str = "W"):
    raw = "unavailable" if watts is None else str(watts)
    return source.observe(
        entity_id, source.Quantity.POWER, raw, received_ts=ts, unit=unit, observed_ts=ts
    )


def sample(
    ts: float,
    grid: float | None,
    *,
    battery: float | None = None,
    known: tuple[float | None, ...] = (),
    baseline: float | None = BASE,
    floor: float = FLOOR,
    conditioning: bool = True,
) -> PowerSample:
    return PowerSample(
        ts=ts,
        grid=meter("sensor.grid", grid, ts),
        battery=None if battery is None else meter("sensor.battery", battery, ts),
        known=tuple(meter(f"sensor.load_{i}", w, ts) for i, w in enumerate(known)),
        baseline_w=baseline,
        floor_w=floor,
        conditioning=conditioning,
    )


def feed(tracker: ElectricalTracker, start: float, grids: list[float | None], **kw):
    """One sample per minute from ``start``; returns every evidence record."""
    return [tracker.observe(sample(start + 60.0 * i, g, **kw)) for i, g in enumerate(grids)]


def settled_stop(tracker: ElectricalTracker) -> float:
    """Below the floor for START_DEBOUNCE_S, so the next run is an observed start."""
    feed(tracker, T0, [BASE] * 4)
    return T0 + 240.0


def test_floor_equality_is_compression_for_plant_starts_and_park():
    tracker, starts = ElectricalTracker(), StartCounter()
    t = settled_stop(tracker)
    rise, settled = feed(tracker, t, [BASE + FLOOR, BASE + FLOOR])
    assert rise.p_ac_w == FLOOR
    assert rise.compressing is False  # held 0 s: not yet a run
    assert settled.compressing is True
    assert settled.run_since == t  # backdated to the first sample at the edge
    assert settled.start_observed
    assert settled.settled_above is True
    # Plant, starts and park all read the same inclusive edge.
    assert power.above_compression_floor(FLOOR, FLOOR)
    snap = HouseSnapshot(T0, 12.0, Settings(), [], p_ac=FLOOR, compression_floor_w=FLOOR)
    assert plant.compression_evidence(snap) is True
    assert starts.record(rise, "conditioning") is False
    assert starts.record(settled, "conditioning") is True
    assert starts.record(settled, "conditioning") is False  # replayed evidence
    observation = park.park_observation(
        solo=True, settled_compressing=settled.settled_above, extraction_w=None
    )
    assert observation is not None and observation.compressing


def test_snapshot_flag_overrides_the_raw_threshold_in_plant():
    snap = HouseSnapshot(
        T0, 12.0, Settings(), [], p_ac=FLOOR, compression_floor_w=FLOOR, compression_active=False
    )
    assert plant.compression_evidence(snap) is False


def test_short_rise_is_no_run_and_inverter_dip_does_not_end_one():
    tracker = ElectricalTracker()
    t = settled_stop(tracker)
    tracker.observe(sample(t, BASE + 500))
    blip = tracker.observe(sample(t + 30, BASE))
    assert blip.compressing is False and blip.run_since is None
    running = feed(tracker, t + 60, [BASE + 500, BASE + 500])[-1]
    assert running.compressing is True
    dip = feed(tracker, t + 180, [BASE + 10, BASE + 10, BASE + 500])
    assert all(e.compressing for e in dip)
    assert dip[-1].run_since == running.run_since
    ended = feed(tracker, t + 360, [BASE] * 4)
    assert ended[-1].compressing is False
    assert ended[-1].run_since is None


def test_missing_grid_is_unqualified_and_hides_the_phase_after_the_debounce():
    tracker = ElectricalTracker()
    t = settled_stop(tracker)
    feed(tracker, t, [BASE + 800, BASE + 800])
    lost = feed(tracker, t + 120, [None, None, None])
    assert all(e.issues == (EvidenceIssue.NO_GRID,) for e in lost)
    assert all(e.p_ac_w is None and e.load_w is None for e in lost)
    assert lost[1].compressing is True  # held: 120 s since the last qualified sample
    assert lost[2].compressing is True  # 180 s: still within the debounce
    later = tracker.observe(sample(t + 360, None))
    assert later.compressing is None  # 300 s unobserved: the phase is unknown
    back = feed(tracker, t + 420, [BASE + 800, BASE + 800])
    assert back[0].compressing is None and back[0].run_since is None
    assert back[1].compressing is True
    assert not back[1].start_observed  # the hidden phase may have been one long run


@pytest.mark.parametrize("running", [False, True])
def test_brief_grid_loss_holds_only_a_confirmed_thermal_phase(running):
    tracker = ElectricalTracker()
    grid = BASE + 900 * running
    last = feed(tracker, T0, [grid] * 4, conditioning=running)[-1]
    for seconds in (60, 120, power.START_DEBOUNCE_S):
        ev = tracker.observe(sample(last.ts + seconds, None, conditioning=running))
        assert ev.phase_held and ev.thermal_compression is running
        assert ev.p_ac_w is ev.settled_above is None
        assert not StartCounter().record(ev, None)
    expired = tracker.observe(
        sample(last.ts + power.START_DEBOUNCE_S + 1, None, conditioning=running)
    )
    assert expired.thermal_compression is None and not expired.phase_held
    restored = feed(tracker, last.ts + 240, [grid] * 4, conditioning=running)
    assert restored[0].thermal_compression is None
    assert restored[-1].thermal_compression is running and not restored[-1].start_observed


@pytest.mark.parametrize("running", [False, True])
def test_grid_loss_cannot_complete_a_tentative_edge(running):
    tracker = ElectricalTracker()
    feed(tracker, T0, [BASE + 900 * running] * 4)
    changed = BASE + 900 * (not running)
    edge = T0 + 240
    tracker.observe(sample(edge, changed))
    assert tracker.observe(sample(edge + 60, None)).thermal_compression is None
    recovered = tracker.observe(sample(edge + 180, changed))
    assert recovered.compressing is running and recovered.settled_above is None
    delay = power.START_DEBOUNCE_S if running else power.COMPRESSION_SETTLE_S
    confirmed = tracker.observe(sample(recovered.ts + delay, changed))
    assert confirmed.compressing is not running
    assert confirmed.run_since == (None if running else recovered.ts)


def test_interval_compression_needs_settled_evidence_for_the_whole_fit():
    """A cycling fit is compressing; only uninterrupted settled idle is fan-only."""
    idle, run = BASE + 20, BASE + 400
    tracker = ElectricalTracker()
    feed(tracker, T0, [idle] * 10)
    start, end = T0 + 240, T0 + 540
    assert tracker.interval_compression(start, end) is False
    # History that begins inside the fit proves nothing either way.
    late = ElectricalTracker()
    feed(late, T0 + 300, [idle] * 5)
    assert late.interval_compression(start, end) is None
    assert late.interval_compression(end, start) is None
    # One settled compressing minute anywhere inside the fit marks it cycling.
    cycling = ElectricalTracker()
    feed(cycling, T0, [idle] * 5 + [run] * 3 + [idle] * 2)
    assert cycling.interval_compression(start, end) is True
    # A meter gap (held phase, no watts) cannot prove the fit stayed fan-only.
    gap = ElectricalTracker()
    feed(gap, T0, [idle] * 6 + [None] + [idle] * 3)
    assert gap.interval_compression(start, end) is None
    # Nor can an unsettled rising edge at the end of the fit.
    edge = ElectricalTracker()
    feed(edge, T0, [idle] * 9 + [run])
    assert edge.interval_compression(start, end) is None


def test_stale_grid_report_is_not_fresh_evidence_however_often_polled():
    registry = source.SourceRegistry()
    reported = T0
    for received in (T0, T0 + 60.0, T0 + 1000.0):
        grid = registry.admit(
            source.observe(
                "sensor.grid",
                source.Quantity.POWER,
                "1100",
                received_ts=received,
                unit="W",
                observed_ts=reported,
            ),
            source.POLICY_POWER,
        )
    assert grid.quality is source.Quality.STALE
    evidence = ElectricalTracker().observe(
        PowerSample(ts=T0 + 1000.0, grid=grid, baseline_w=BASE, conditioning=True)
    )
    assert evidence.issues == (EvidenceIssue.GRID_STALE,)
    assert evidence.p_ac_w is None
    assert evidence.residual_w == 800.0  # still visible for diagnostics


def test_kilowatt_meter_is_normalized_before_composition():
    grid = source.observe(
        "sensor.grid", source.Quantity.POWER, "1.3", received_ts=T0, unit="kW", observed_ts=T0
    )
    evidence = ElectricalTracker().observe(
        PowerSample(ts=T0, grid=grid, baseline_w=BASE, conditioning=True)
    )
    assert evidence.p_ac_w == 1000.0


def test_phantom_load_without_a_conditioning_head_is_not_compression():
    tracker, starts = ElectricalTracker(), StartCounter()
    phantom = feed(tracker, T0, [BASE + 900] * 5, conditioning=False)
    assert not any(e.compressing for e in phantom)
    assert phantom[-1].compressing is False  # a settled stop, not merely unknown
    assert all(starts.record(e, None) is False for e in phantom)
    # The phantom held the below side for 240 s, so a real run is an observed start.
    real = feed(tracker, T0 + 300, [BASE + 900] * 2)
    assert real[-1].compressing and real[-1].start_observed
    assert starts.record(real[-1], "conditioning")


def test_fan_only_and_parked_heads_raise_the_floor():
    activities = [
        HeadActivity("a", 1, STATE_COOLING),
        HeadActivity("b", 1, STATE_FAN_ONLY),
        HeadActivity("c", 2, STATE_STANDBY, off_for_s=900.0, parked=True),
        HeadActivity("d", 1, STATE_STANDBY, off_for_s=900.0),
    ]
    assert power.drawing_heads(activities) == 4
    assert not activities[1].conditioning and activities[1].drawing
    floor = park.fan_floor_w(power.drawing_heads(activities[:2]))
    assert floor == 130.0
    tracker = ElectricalTracker()
    fans = feed(tracker, T0, [BASE + 120] * 4, floor=floor)
    assert fans[-1].compressing is False  # two fans, no compression
    assert ElectricalTracker().observe(sample(T0, BASE + 120)).settled_above is not True


def test_simultaneous_charging_is_composed_out_and_its_step_is_quarantined():
    tracker, starts = ElectricalTracker(), StartCounter()
    t = settled_stop(tracker)
    on = feed(tracker, t, [BASE + 1000] * 2, battery=0.0)
    assert starts.record(on[-1], "conditioning")
    # Charging 1 kW starts: grid and battery report it in the same sample.
    step = tracker.observe(sample(t + 120, BASE + 2000, battery=-1000.0))
    assert step.residual_w == 1000.0  # charge subtracted, AC unchanged
    assert EvidenceIssue.ACCOUNTING_STEP in step.issues
    assert step.p_ac_w is None and step.load_w is None
    held = tracker.observe(sample(t + 150, BASE + 2000, battery=-1000.0))
    assert EvidenceIssue.ACCOUNTING_STEP in held.issues  # quarantine, not one sample
    clean = tracker.observe(sample(t + 180, BASE + 2000, battery=-1000.0))
    assert clean.p_ac_w == 1000.0 and clean.load_w == BASE + 1000.0
    assert all(e.compressing for e in (step, held, clean))
    assert step.phase_held and held.phase_held and not clean.phase_held
    assert step.thermal_compression is True and step.settled_above is None
    assert starts.record(clean, "conditioning") is False


@pytest.mark.parametrize("running", [False, True])
def test_step_preserves_only_an_established_phase_until_expiry(running):
    tracker = ElectricalTracker()
    grid = BASE + 900 * running
    feed(tracker, T0, [grid] * 4, known=(0,), conditioning=running)
    last = tracker.latest
    for offset, load in [(30, 1500), (80, 0), (130, 1500), (180, 0)]:
        ev = tracker.observe(sample(last.ts + offset, grid, known=(load,), conditioning=running))
        assert ev.phase_held and ev.thermal_compression is running
        assert ev.run_since == last.run_since
        assert ev.load_w is ev.p_ac_w is ev.settled_above is None
    expired = tracker.observe(sample(last.ts + 181, grid, known=(0,), conditioning=running))
    assert expired.thermal_compression is None and not expired.phase_held
    assert expired.issues == (EvidenceIssue.ACCOUNTING_STEP,)
    # Expiry doesn't make the contaminated reading usable. Re-establish
    # the phase from clean observations after the quarantine.
    recovered = feed(tracker, last.ts + 240, [grid] * 4, known=(0,), conditioning=running)
    assert recovered[0].qualified and recovered[0].thermal_compression is None
    assert recovered[-1].thermal_compression is running
    assert not recovered[-1].start_observed


@pytest.mark.parametrize("fault", ["grid", "plug", "baseline", "direction", "stop"])
def test_fault_or_head_change_cancels_continuity_for_the_rest_of_a_step(fault):
    tracker = ElectricalTracker()
    start = replace(sample(T0, 1300, known=(0,)), head_modes=(("heat", "heating"),))
    tracker.observe(start)
    tracker.observe(replace(start, ts=T0 + 60))
    step = replace(sample(T0 + 70, 1300, known=(700,)), head_modes=start.head_modes)
    assert tracker.observe(step).phase_held
    invalid = {
        "grid": replace(step, grid=meter("sensor.grid", None, T0 + 80)),
        "plug": replace(step, known=(meter("sensor.load_0", None, T0 + 80),)),
        "baseline": replace(step, baseline_w=None),
        "direction": replace(step, head_modes=(("cool", "cooling"),)),
        "stop": replace(step, conditioning=False),
    }[fault]
    for ev in (replace(invalid, ts=T0 + 80), replace(step, ts=T0 + 90)):
        assert tracker.observe(ev).thermal_compression is None
    assert tracker.observe(replace(step, ts=T0 + 130)).qualified


def test_skewed_step_seen_between_ticks_still_disqualifies_the_next_tick():
    tracker = ElectricalTracker()
    t = settled_stop(tracker)
    # Grid reports a 1 kW charge first: a phantom 1 kW residual on a react sample.
    early = tracker.observe(sample(t, BASE + 1000, battery=0.0))
    assert early.p_ac_w == 1000.0
    react = tracker.observe(sample(t + 20, BASE + 1000, battery=-1000.0))
    assert EvidenceIssue.ACCOUNTING_STEP in react.issues
    tick = tracker.observe(sample(t + 60, BASE + 1000, battery=-1000.0))
    assert EvidenceIssue.ACCOUNTING_STEP in tick.issues
    assert tick.compressing is False  # the phantom never held a qualified minute
    assert tracker.observe(sample(t + 90, BASE + 1000, battery=-1000.0)).p_ac_w == 0.0


@pytest.mark.parametrize("running", [False, True])
def test_quarantine_cannot_complete_a_tentative_compressor_transition(running):
    tracker = ElectricalTracker()
    feed(tracker, T0, [BASE + 900 * running] * 4, known=(0,))
    edge = T0 + 240
    watts = BASE + 900 * (not running)
    tracker.observe(sample(edge, watts, known=(0,)))
    for offset, load in [(30, 600), (80, 0), (120, 600)]:
        ev = tracker.observe(sample(edge + offset, watts + load, known=(load,)))
        assert ev.thermal_compression is None
        assert not StartCounter().record(ev, None)
    recovery = edge + 180
    clean = tracker.observe(sample(recovery, watts + 600, known=(600,)))
    assert clean.compressing is running and clean.settled_above is None
    delay = power.START_DEBOUNCE_S if running else power.COMPRESSION_SETTLE_S
    confirmed = tracker.observe(sample(recovery + delay, watts + 600, known=(600,)))
    assert confirmed.compressing is not running
    assert confirmed.run_since == (None if running else recovery)


def test_unreadable_battery_or_known_load_disqualifies_but_stale_ones_do_not():
    battery_lost = ElectricalTracker().observe(sample(T0, 1300.0, battery=None))
    assert battery_lost.qualified  # no battery configured
    unreadable = PowerSample(
        ts=T0,
        grid=meter("sensor.grid", 1300.0, T0),
        battery=meter("sensor.battery", None, T0),
        baseline_w=BASE,
    )
    assert ElectricalTracker().observe(unreadable).issues == (EvidenceIssue.BATTERY_UNAVAILABLE,)
    plug = ElectricalTracker().observe(sample(T0, 1300.0, known=(None,)))
    assert plug.issues == (EvidenceIssue.KNOWN_LOAD_UNAVAILABLE,)


def test_unlearned_negative_and_implausible_residuals_are_unqualified():
    assert ElectricalTracker().observe(sample(T0, 1300.0, baseline=None)).issues == (
        EvidenceIssue.BASELINE_UNLEARNED,
    )
    negative = ElectricalTracker().observe(sample(T0, BASE - 200))
    assert negative.issues == (EvidenceIssue.NEGATIVE_RESIDUAL,)
    assert negative.load_w == BASE - 200  # accounting is fine; only the baseline is off
    implausible = ElectricalTracker().observe(sample(T0, BASE + 7000))
    assert implausible.issues == (EvidenceIssue.IMPLAUSIBLE,)
    small_negative = ElectricalTracker().observe(sample(T0, BASE - 100))
    assert small_negative.p_ac_w == 0.0


def test_restart_within_the_debounce_continues_the_run_without_recounting():
    tracker, starts = ElectricalTracker(), StartCounter()
    t = settled_stop(tracker)
    running = feed(tracker, t, [BASE + 800] * 3)[-1]
    assert starts.record(running, "conditioning")
    tracker = ElectricalTracker.from_dict(tracker.to_dict())
    starts = StartCounter.from_dict(starts.to_dict())
    resumed = tracker.observe(sample(t + 240, BASE + 800))
    assert resumed.compressing and resumed.run_since == running.run_since
    assert starts.record(resumed, "conditioning") is False
    assert len(starts.events) == 1


def test_restart_after_a_long_gap_never_counts_the_hidden_start():
    tracker, starts = ElectricalTracker(), StartCounter()
    t = settled_stop(tracker)
    feed(tracker, t, [BASE + 800] * 2)
    tracker = ElectricalTracker.from_dict(tracker.to_dict())
    resumed = feed(tracker, t + 3600, [BASE + 800] * 3)
    assert resumed[0].compressing is None and resumed[0].run_since is None
    assert resumed[-1].compressing is True
    assert not resumed[-1].start_observed  # the stop before it was never seen
    assert all(starts.record(e, "conditioning") is False for e in resumed)


def test_replayed_and_backwards_samples_do_not_advance_the_debounce():
    tracker = ElectricalTracker()
    t = settled_stop(tracker)
    first = tracker.observe(sample(t, BASE + 800))
    assert tracker.observe(sample(t, BASE + 800)) is first
    tracker.observe(sample(t + 60, BASE + 800))
    backwards = tracker.observe(sample(t + 30, BASE + 800))
    assert backwards.compressing is None and backwards.run_since is None
    assert not backwards.start_observed


def test_start_rate_counts_observed_runs_with_their_control_state():
    tracker, starts = ElectricalTracker(), StartCounter()
    t = settled_stop(tracker)
    first = feed(tracker, t, [BASE + 400] * 2)[-1]
    assert starts.record(first, "conditioning")
    # A fan-type hold long enough to settle the stop, then a park restart.
    feed(tracker, t + 120, [BASE + 40] * 4)
    second = feed(tracker, t + 360, [BASE + 400] * 2)[-1]
    assert second.start_observed and starts.record(second, "park")
    assert starts.per_hour(t + 600, window_s=3600.0) == 2.0
    assert starts.by_state(t + 600) == {"conditioning": 1, "park": 1}


def test_tracker_restore_rejects_inconsistent_state():
    assert ElectricalTracker.from_dict({}).to_dict()["above"] is None
    bad = [
        {"above": "yes", "side_since": T0, "last_qualified_ts": T0},
        {"above": True, "side_since": T0 + 10, "last_qualified_ts": T0},
        {"above": True, "side_since": T0, "last_qualified_ts": float("nan")},
        {"above": True, "side_since": T0, "last_qualified_ts": T0, "run_since": T0 + 5},
    ]
    for data in bad:
        assert ElectricalTracker.from_dict(data).to_dict()["above"] is None


def test_start_counter_restore_skips_malformed_events_and_sorts():
    counter = StartCounter.from_dict(
        {"events": [[T0 + 60, "park"], ["x", "a"], [float("inf"), "b"], [T0, "conditioning"], 7]}
    )
    assert counter.events == [(T0, "conditioning"), (T0 + 60, "park")]
    assert counter.by_state(T0 + 120) == {"conditioning": 1, "park": 1}


def test_fresh_tracker_is_unknown_until_a_stop_settles():
    first = feed(ElectricalTracker(), T0, [BASE] * 4)
    assert [e.compressing for e in first] == [None, None, None, False]


def test_head_activity_reports_conditioning_only_for_compressor_actions():
    assert HeadActivity("a", 1, STATE_HEATING).conditioning
    assert not HeadActivity("a", 1, STATE_FAN_ONLY).conditioning
    assert not HeadActivity("a", 1, STATE_STANDBY).drawing
