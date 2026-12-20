from custom_components.adaptive_comfort.core import power
from custom_components.adaptive_comfort.core.types import Settings


def _load(p_grid, p_battery, positive_discharging, known=()):
    discharge = power.battery_discharge_w(p_battery, positive_discharging)
    return power.signed_load_w(p_grid, discharge, known)


def test_signed_load_with_battery_discharge():
    # Grid shows 200 W but battery supplies 800 W: real load is 1000 W.
    assert _load(200.0, 800.0, True) == 1000.0
    # Charging subtracts — it is not AC.
    assert _load(1200.0, -500.0, True) == 700.0
    # Inverted sign convention (positive = charging): discharge is -p_battery.
    assert _load(200.0, -800.0, False) == 1000.0
    assert _load(1050.0, 800.0, False) == 250.0


def test_battery_also_in_known_loads_double_subtracts():
    """Footgun: the battery entity must not also be a known-load entity."""
    once = _load(1050.0, 800.0, False)
    twice = _load(1050.0, 800.0, False, [800.0])
    assert once == 250.0
    assert twice == -550.0  # negative: an accounting error, never clamped into AC


def test_signed_load_subtracts_known_loads():
    assert _load(1500.0, None, True, [300.0, 200.0]) == 1000.0


def test_baseline_slots_and_fallback():
    model = power.BaselineModel(alpha=0.5)
    for ts in (0, 60, 120, 180):
        model.update(8.25, 300.0, report_ts=ts)
    assert model.value(8.4) == 300.0
    # Unknown slot falls back to the median of known slots.
    assert model.value(20.0) == 300.0


def test_baseline_requires_distinct_recent_reports_in_the_same_slot():
    model = power.BaselineModel()
    for ts in (0, 0, 0, 60):
        model.update(8, 900, report_ts=ts)
    assert model.value(8) is None
    model.update(8, 900, report_ts=600)
    model.update(8, 900, report_ts=660)
    model.update(8.5, 900, report_ts=720)
    assert model.value(8) is None
    for ts, watts in [(780, 70), (840, 70), (900, 0), (960, 70), (1020, 1300)]:
        model.update(8.5, watts, report_ts=ts)
    assert model.value(8.5) == 70


def test_isolated_slot_cannot_mask_compression_and_recovers_from_clean_reports():
    slots = [60.0] * 48
    slots[41:44] = [73, 914, 52]
    model = power.BaselineModel.from_dict({"schema": 2, "slots": slots})
    assert model.coverage()["quarantined_w"] == {"42": 914}
    assert model.coverage()["slots_filled"] == 47
    assert model.value(21, fallback=False) is None
    assert power.estimate_ac_power(899, model.value(21)) == 839
    model = power.BaselineModel.from_dict(model.to_dict())
    for ts, watts in [(0, 62), (60, 1000), (120, 61)]:
        model.update(21, watts, report_ts=ts)
    assert model.value(21, fallback=False) == 62
    assert model.coverage()["quarantined_w"] == {}
    assert model.coverage()["slots_filled"] == 48


def test_baseline_rejects_a_whole_slot_of_appliance_load_until_repeated_another_day():
    model = power.BaselineModel()
    model.slots[:] = [60.0] * 48
    for ts in range(0, 1800, 60):
        model.update(21, 900, report_ts=ts)
    assert model.value(21) == 60
    assert model.coverage()["pending_rise_w"] == {"42": 900}
    model = power.BaselineModel.from_dict(model.to_dict())
    for ts in (86400, 86460, 86520):
        model.update(21, 910, report_ts=ts)
    assert model.coverage()["pending_rise_w"] == {}
    assert power.BaselineModel.from_dict(model.to_dict()).value(21) == 910
    for ts in (86580, 86640, 86700):
        model.update(21, 69, report_ts=ts)
    assert model.value(21) == 69


def test_unmetered_oven_cannot_seed_empty_slots_even_across_a_half_hour_boundary():
    model = power.BaselineModel()
    model.slots[12] = 65  # No adjacent slots learned yet.
    for minute in range(20, 45):
        model.update(21 + minute / 60, 2065, report_ts=minute * 60)
    assert model.value(21, fallback=False) is None
    assert model.value(21.5, fallback=False) is None
    assert model.coverage()["pending_rise_w"] == {"42": 2065, "43": 2065}
    for minute in range(45, 48):
        model.update(21 + minute / 60, 65, report_ts=minute * 60)
    assert model.value(21.5, fallback=False) == 65
    assert model.coverage()["pending_rise_w"] == {"42": 2065}


def test_cold_start_waits_for_a_brief_load_to_clear_without_a_fixed_watt_limit():
    model = power.BaselineModel()
    for ts in (0, 60, 120):
        model.update(12, 2550, report_ts=ts)
    assert model.value(12) is None
    model.update(12, 550, report_ts=180)
    assert model.value(12) is None
    model.update(12, 550, report_ts=240)
    assert model.value(12, fallback=False) == 550
    assert model.coverage()["pending_rise_w"] == {}


def test_cold_start_waits_three_minutes_and_repairs_a_long_first_load():
    model = power.BaselineModel()
    for ts in (0, 60, 120, 179):
        model.update(12, 2065, report_ts=ts)
    assert model.value(12) is None
    model.update(12, 2065, report_ts=180)
    assert model.value(12, fallback=False) == 2065
    for ts in (600, 660, 720):
        model.update(12, 65, report_ts=ts)
    assert model.value(12, fallback=False) == 65


def test_new_slot_respects_a_variable_household_profile():
    model = power.BaselineModel()
    model.slots[:6] = [100, 150, 200, 400, 450, 500]
    for ts in (0, 60, 120):
        model.update(12, 690, report_ts=ts)
    assert model.value(12, fallback=False) == 690


def test_unmetered_oven_cannot_reinstate_a_quarantined_slot():
    slots = [65.0] * 48
    slots[42] = 914
    model = power.BaselineModel.from_dict({"schema": 2, "slots": slots})
    for ts in range(0, 1200, 60):
        model.update(21, 2065, report_ts=ts)
    assert model.value(21, fallback=False) is None
    assert model.coverage()["quarantined_w"] == {"42": 914}
    for ts in (1200, 1260, 1320):
        model.update(21, 65, report_ts=ts)
    assert model.value(21, fallback=False) == 65
    assert model.coverage()["quarantined_w"] == model.coverage()["pending_rise_w"] == {}


def test_baseline_isolates_corrupt_slots_and_respects_adjacent_high_loads_at_midnight():
    slots = [70.0] * 48
    slots[-1] = slots[0] = 900
    slots[5:9] = [float("nan"), -1, True, "bad"]
    model = power.BaselineModel.from_dict({"schema": 2, "slots": slots})
    assert model.value(23.8) == model.value(0.1) == 900
    assert model.slots[5:9] == [None] * 4
    slots[-1] = 60
    model = power.BaselineModel.from_dict({"schema": 2, "slots": slots})
    assert model.value(0, fallback=False) is None


def test_measure_step():
    pre = [200.0, 210.0, 205.0]
    post = [900.0, 910.0, 905.0]
    assert abs(power.measure_step(pre, post) - 700.0) < 1e-9
    assert power.measure_step([200.0], post) is None


def test_draw_estimator_rejects_outliers():
    est = power.DrawEstimator()
    for _ in range(10):
        assert est.add_event("z1", "cool", 700.0)
    assert not est.add_event("z1", "cool", 3500.0)
    assert abs(est.draw_w("z1", "cool") - 700.0) < 1e-9
    # Other-mode fallback.
    assert est.draw_w("z1", "heat") == 700.0


def test_estimate_and_allocate():
    assert power.estimate_ac_power(1500.0, 400.0) == 1100.0
    assert power.estimate_ac_power(300.0, 400.0) == 0.0
    alloc = power.allocate_power(1000.0, [("a", 700.0, 2.0), ("b", 700.0, 1.0)])
    assert abs(alloc["a"] - 666.67) < 1.0
    assert abs(sum(alloc.values()) - 1000.0) < 1e-6


def test_shed_thresholds_for_345_kva():
    limit = 3.45 * 1000.0  # the contracted 3.45 kVA -> 3450 W
    start = Settings().shed_start_pct
    assert not power.shed_needed(3000.0, limit, start, None)
    assert not power.shed_needed(3300.0, limit, start, 3.0)  # not sustained
    assert not power.shed_needed(3300.0, limit, start, 6.0)  # warning band needs 30 s
    assert power.shed_needed(3300.0, limit, start, 30.0)
    assert power.shed_needed(3400.0, limit, start, None, urgent=True)
    assert power.shed_needed(3320.0, limit, start, None)  # >= 96% critical
    assert power.restore_allowed(1500.0, limit, 0.75, 700.0)
    assert not power.restore_allowed(2900.0, limit, 0.75, 700.0)
    assert not power.restore_allowed(2500.0, limit, 0.75, 900.0)


def test_contracted_demand_uses_known_loads_when_meter_lags():
    demand = power.contracted_demand_w(
        p_grid=600.0,
        known_loads=[2300.0, 50.0],
        active_ac_w=500.0,
        p_grid_peak=2900.0,
    )
    assert demand == 2900.0
    assert demand >= 2850.0


def test_contracted_demand_discharge_follows_import():
    """Discharge must not inflate the lag term; restore stays on honest demand."""
    demand = power.contracted_demand_w(
        p_grid=200.0,
        known_loads=[100.0],
        active_ac_w=250.0,
        p_grid_peak=200.0,
        discharge_w=800.0,
    )
    assert demand == 200.0
    assert power.restore_allowed(demand, 3450.0, 0.75, 1000.0)


def test_contracted_demand_charge_counts_on_grid():
    demand = power.contracted_demand_w(
        p_grid=1050.0,
        known_loads=[],
        active_ac_w=250.0,
        discharge_w=-800.0,
    )
    assert demand == 1050.0


def test_baseline_schema_wipes_charge_inclusive_slots():
    dirty = power.BaselineModel()
    for ts in (0, 60, 120, 180):
        dirty.update(23.5, 900.0, report_ts=ts)
    wiped = power.BaselineModel.from_dict({"slots": list(dirty.slots)})
    assert wiped.value(23.5, fallback=False) is None
    kept = power.BaselineModel.from_dict(dirty.to_dict())
    assert kept.value(23.5, fallback=False) == dirty.value(23.5, fallback=False)


def test_energy_merge_max_duplicate_heads_not_watts():
    merge = power.EnergyMerge(power.ENERGY_MERGE_MAX)
    merge.update({"a": 0.0, "b": 0.0})
    delta = merge.update({"a": 250.0, "b": 250.0})
    assert delta == 250.0
    assert merge.house_wh == 250.0
    assert delta != 15_000.0


def test_energy_merge_sum_partitioned():
    merge = power.EnergyMerge(power.ENERGY_MERGE_SUM)
    merge.update({"a": 0.0, "b": 0.0})
    assert merge.update({"a": 100.0, "b": 150.0}) == 250.0


def test_energy_merge_max_counts_staggered_duplicate_steps_once_across_restart():
    merge = power.EnergyMerge()
    merge.update({"a": 1500.0, "b": 500.0})
    assert merge.update({"a": 1750.0, "b": None}) == 250.0
    merge = power.EnergyMerge.from_dict(merge.to_dict())
    assert merge.update({"a": 1750.0, "b": 750.0}) == 0.0
    assert merge.update({"a": 1750.0, "b": 1000.0}) == 250.0
    assert merge.update({"a": 2250.0, "b": 1000.0}) == 250.0
    assert merge.update({"a": 2250.0, "b": 1250.0}) == 0.0
    assert merge.house_wh == 750.0


def test_energy_merge_restores_a_store_without_lags_aligned():
    legacy = {"mode": "max", "last_wh": {"a": 1000.0, "b": 900.0}, "house_wh": 50.0}
    merge = power.EnergyMerge.from_dict(legacy)
    assert merge.lag_wh == {}
    assert merge.update({"a": 1100.0, "b": 1000.0}) == 100.0
    assert merge.house_wh == 150.0
    assert power.EnergyMerge.from_dict({"lag_wh": {"a": -1, "b": "x"}}).lag_wh == {}


def test_energy_merge_ignores_negative_and_confirms_reset_from_the_low_value():
    merge = power.EnergyMerge()
    merge.update({"a": 500.0})
    assert merge.update({"a": -1.0}) == 0.0
    assert merge.last_wh["a"] == 500.0
    # A drop is held as an unresolved reset, not adopted as the new origin.
    assert merge.update({"a": 0.0}) == 0.0
    assert merge.unresolved_reset
    # Continuing from the low value confirms the new origin.
    assert merge.update({"a": 250.0}) == 250.0
    assert not merge.unresolved_reset
    assert merge.house_wh == 250.0


def test_energy_merge_glitch_back_to_old_total_counts_from_old_total():
    merge = power.EnergyMerge()
    merge.update({"a": 500.0})
    assert merge.update({"a": 3.0}) == 0.0  # a one-sample glitch
    assert merge.update({"a": 520.0}) == 20.0  # not 517 from the glitch value
    assert not merge.unresolved_reset


def test_energy_merge_persists_pending_reset_and_rejects_non_finite():
    merge = power.EnergyMerge(power.ENERGY_MERGE_SUM)
    merge.update({"a": 500.0, "b": 100.0})
    merge.update({"a": 2.0, "b": float("nan")})
    restored = power.EnergyMerge.from_dict(merge.to_dict(), mode=power.ENERGY_MERGE_SUM)
    assert restored.unresolved_reset
    assert restored.update({"a": 10.0, "b": 150.0}) == 8.0 + 50.0
    junk = power.EnergyMerge.from_dict({"last_wh": {"a": "x", "b": float("inf")}, "house_wh": None})
    assert junk.last_wh == {}
    assert junk.house_wh == 0.0


def test_interval_energy_holds_each_sample_over_the_preceding_span():
    acc = power.IntervalEnergy()
    acc.restart(0.0)
    acc.add(60.0, 600.0)
    acc.add(180.0, 1200.0)
    assert acc.mean_w() == (600.0 * 60 + 1200.0 * 120) / 180
    acc.add(120.0, 5000.0)  # replayed / out of order: ignored
    assert acc.mean_w() == (600.0 * 60 + 1200.0 * 120) / 180


def test_interval_energy_is_void_after_an_unknown_sample_or_gap():
    unknown = power.IntervalEnergy()
    unknown.restart(0.0)
    unknown.add(60.0, None)
    unknown.add(120.0, 800.0)
    assert unknown.mean_w() is None
    gapped = power.IntervalEnergy()
    gapped.restart(0.0)
    gapped.add(power.MAX_SAMPLE_GAP_S + 1.0, 800.0)
    assert gapped.mean_w() is None
    fresh = power.IntervalEnergy()
    fresh.add(10.0, 800.0)  # first sample only anchors the interval
    assert fresh.mean_w() is None
    gapped.restart(500.0)
    gapped.add(560.0, 800.0)
    assert gapped.mean_w() == 800.0
