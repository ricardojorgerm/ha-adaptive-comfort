"""Runtime power path: meter acquisition, park learners and house COP wiring."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from homeassistant.core import State

from custom_components.adaptive_comfort.const import (
    CONF_BATTERY_POWER,
    CONF_GRID_POWER,
    CONF_KNOWN_LOADS,
)
from custom_components.adaptive_comfort.coordinator import (
    FIT_STEP_S,
    PARK_OBS_DELAY_S,
    AdaptiveComfortRuntime,
    ZoneRuntime,
)
from custom_components.adaptive_comfort.core import cop, park, power, source
from custom_components.adaptive_comfort.core.delivery import DeliveryObservation, ResponseStatus
from custom_components.adaptive_comfort.core.series import TimeSeries
from custom_components.adaptive_comfort.core.thermal_intervals import DeliveryPhase
from custom_components.adaptive_comfort.core.types import (
    MODE_COOL,
    MODE_HEAT,
    STATE_COOLING,
    STATE_FAN_ONLY,
    STATE_HEATING,
    STATE_STANDBY,
    ControllerState,
    RoomConfig,
    Settings,
    ZoneConfig,
)
from tests.test_checkpoint import runtime as house_runtime
from tests.test_electrical_evidence import BASE, sample

NOW = 1_700_000_000.0
HOUR = 14.0
GRID, BATTERY, OVEN = "sensor.grid", "sensor.battery", "sensor.oven"


def meter_state(entity_id: str, value: str, *, unit: str = "W", reported: float = NOW) -> State:
    return State(
        entity_id,
        value,
        {"unit_of_measurement": unit},
        last_reported=datetime.fromtimestamp(reported, UTC),
    )


def zone(zid: str, *, n_rooms: int = 1, state: str = STATE_STANDBY) -> ZoneRuntime:
    rooms = tuple(RoomConfig(12.0, 2.5) for _ in range(n_rooms))
    runtime = ZoneRuntime(ZoneConfig(zone_id=zid, name=zid, heads=(f"climate.{zid}",), rooms=rooms))
    runtime.head_state = state
    runtime.all_off_since = None if state != STATE_STANDBY else NOW - 3600.0
    return runtime


def runtime(
    states: dict[str, State], data: dict, zones: list[ZoneRuntime]
) -> AdaptiveComfortRuntime:
    """A runtime with only the power path's state; no Home Assistant instance."""
    rt = AdaptiveComfortRuntime.__new__(AdaptiveComfortRuntime)
    rt.hass = SimpleNamespace(states=SimpleNamespace(get=states.get))
    rt.entry = SimpleNamespace(data=data)
    rt.settings = Settings()
    rt.controller_state = ControllerState()
    rt.zones = {z.config.zone_id: z for z in zones}
    rt.baseline = power.BaselineModel()
    rt.baseline.slots[rt.baseline.slot_for(HOUR)] = 300.0
    rt.draws = power.DrawEstimator()
    rt.sources = source.SourceRegistry()
    rt.electrical = power.ElectricalTracker()
    rt._tick_electrical = None
    rt.starts = power.StartCounter()
    rt.cop = cop.CopLedgers()
    rt.cop_window = cop.CopAccumulator()
    rt._power_sample = None
    rt.p_grid_series = TimeSeries(horizon_s=7200.0)
    rt.p_load_series = TimeSeries(horizon_s=7200.0)
    rt.p_ac = rt.p_load = rt.p_grid = None
    rt.p_discharge = 0.0
    rt.ambient_trusted = True
    rt.t_out, rt.t_rm, rt.outdoor_source = 31.0, 22.0, "sensor"
    return rt


def test_missing_grid_clears_load_instead_of_keeping_the_last_value():
    states = {GRID: meter_state(GRID, "1300")}
    rt = runtime(states, {CONF_GRID_POWER: GRID}, [zone("a", state=STATE_COOLING)])
    rt._sample_power(NOW, HOUR)
    assert (rt.p_grid, rt.p_load, rt.p_ac) == (1300.0, 1300.0, 1000.0)
    states[GRID] = meter_state(GRID, "unavailable", reported=NOW + 60)
    rt._sample_power(NOW + 60, HOUR)
    assert rt.p_grid is None and rt.p_load is None and rt.p_ac is None
    assert rt.electrical.latest.issues == (power.EvidenceIssue.NO_GRID,)


async def test_draw_includes_confirmed_off_even_without_meter_but_skips_unknown(hass, freezer):
    rt = house_runtime(hass)
    rt.controller_state.mode = MODE_COOL
    rt.draw = power.DrawAverage(window_s=240)
    rt._async_control_locked = AsyncMock(return_value=None)
    rt.entry.data[CONF_GRID_POWER] = GRID
    rt.baseline.slots = [300.0] * 48
    start = datetime(2026, 1, 1, 21, 0, tzinfo=UTC)
    for i, (mode, action, grid) in enumerate(
        [
            ("cool", "cooling", "1300"),
            ("cool", "cooling", "1300"),
            ("cool", "cooling", "unavailable"),
            ("unavailable", None, "unavailable"),
            ("off", "off", "unavailable"),
        ]
    ):
        freezer.move_to(start + timedelta(minutes=i))
        hass.states.async_set("climate.head", mode, {"hvac_action": action})
        hass.states.async_set(GRID, grid, {"unit_of_measurement": "W"})
        await rt._async_tick()
    assert rt.draw.mean_w(MODE_COOL) == 500.0


def test_kilowatt_grid_meter_is_normalized():
    states = {GRID: meter_state(GRID, "1.3", unit="kW")}
    rt = runtime(states, {CONF_GRID_POWER: GRID}, [zone("a", state=STATE_COOLING)])
    rt._sample_power(NOW, HOUR)
    assert rt.p_grid == 1300.0
    assert rt.electrical.latest.p_ac_w == 1000.0


def test_battery_listed_as_a_known_load_is_not_subtracted_twice():
    states = {
        GRID: meter_state(GRID, "2300"),
        BATTERY: meter_state(BATTERY, "-1000"),
        OVEN: meter_state(OVEN, "0"),
    }
    data = {
        CONF_GRID_POWER: GRID,
        CONF_BATTERY_POWER: BATTERY,
        CONF_KNOWN_LOADS: [BATTERY, OVEN, OVEN, GRID],
    }
    rt = runtime(states, data, [zone("a", state=STATE_COOLING)])
    assert rt._known_load_entities() == [OVEN]
    rt._sample_power(NOW, HOUR)
    assert rt.p_load == 1300.0  # grid + (-1000 charging) - oven
    assert rt._known_load_readings() == [0.0]


def test_stale_grid_report_does_not_become_evidence_by_polling():
    states = {GRID: meter_state(GRID, "1300", reported=NOW - 1000.0)}
    rt = runtime(states, {CONF_GRID_POWER: GRID}, [zone("a", state=STATE_COOLING)])
    rt._sample_power(NOW, HOUR)
    assert rt.electrical.latest.issues == (power.EvidenceIssue.GRID_STALE,)
    assert rt.p_load == 1300.0  # best effort for shedding still sees it


def test_shedding_stays_conservative_while_the_grid_meter_is_lost():
    states = {GRID: meter_state(GRID, "unavailable")}
    rt = runtime(states, {CONF_GRID_POWER: GRID}, [zone("a", state=STATE_COOLING)])
    rt._sample_power(NOW, HOUR)
    assert rt._shed_ac_w() == power.DEFAULT_AC_DRAW_W  # not 0 from a lost meter
    rt.zones["a"].head_state = STATE_STANDBY
    assert rt._shed_ac_w() == 0.0


def test_compression_floor_counts_fan_only_and_parked_heads():
    fan = zone("fan", state=STATE_FAN_ONLY)
    held = zone("held", n_rooms=2)
    rt = runtime({}, {}, [zone("a", state=STATE_COOLING), fan, held])
    rt.controller_state.zone_parked_since["held"] = NOW - 600.0
    floor = rt._compression_floor_w(rt._head_activities(NOW))
    assert floor == park.fan_floor_w(4, per_head_w=rt.settings.fan_floor_per_head_w)


def _settle(rt: AdaptiveComfortRuntime, p_ac_w: float, *, conditioning: bool = True) -> None:
    """Hold ``p_ac_w`` for four minutes so the latest evidence at NOW is settled."""
    for i in range(5):
        ts = NOW - 240.0 + 60.0 * i
        grid = source.observe(
            GRID, source.Quantity.POWER, str(300.0 + p_ac_w), received_ts=ts, observed_ts=ts
        )
        rt.electrical.observe(
            power.PowerSample(ts=ts, grid=grid, baseline_w=300.0, conditioning=conditioning)
        )


def _parked(zid: str, *, sensible_w: float, fresh: bool) -> ZoneRuntime:
    parked = zone(zid, state=STATE_COOLING)
    parked.sensible_w = sensible_w
    parked.sensible_ts = NOW - 60.0 if fresh else NOW - FIT_STEP_S - 10.0
    parked.sensible_start_ts = parked.sensible_ts - FIT_STEP_S
    return parked


def _park_rt(*zones: ZoneRuntime, margin: float = 1.0) -> AdaptiveComfortRuntime:
    rt = runtime({}, {}, list(zones))
    rt.controller_state.mode = MODE_COOL
    # Held long enough that a fresh fit's whole interval (ending NOW - 60 s)
    # ran at this depth and the settle delay has passed.
    since = NOW - max(PARK_OBS_DELAY_S, FIT_STEP_S + 60.0) - 10.0
    rt.controller_state.zone_parked_since["p"] = since
    rt.controller_state.zone_park_margin["p"] = margin
    rt.controller_state.zone_head_depth_k["p"] = margin
    return rt


@pytest.mark.parametrize("cycle", [[400, 400, 400, 20, 20], [20, 20, 400, 400, 400], [20] * 5])
def test_solo_thermal_fit_uses_the_whole_cycle_and_duty_uses_each_settled_tick(cycle):
    parked = _parked("p", sensible_w=-150.0, fresh=False)
    rt = _park_rt(parked)
    _settle(rt, cycle[0])
    fits = park.CLASSIFY_MIN_SAMPLES
    expected_duty = None
    for i in range(fits * len(cycle)):
        ts = NOW + 60 * (i + 1)
        ev = rt.electrical.observe(sample(ts, BASE + cycle[i % len(cycle)]))
        if ev.settled_above is not None:
            active = float(ev.settled_above)
            if expected_duty is None:
                expected_duty = active
            else:
                expected_duty += parked.park.alpha * (active - expected_duty)
        if (i + 1) % len(cycle) == 0:
            parked.sensible_start_ts, parked.sensible_ts = ts - FIT_STEP_S, ts
        rt._update_park_learners(ts)
    expected = 150.0 if max(cycle) == 400 else 0.0
    assert parked.park.extraction_w == expected
    assert parked.park.samples == fits
    assert parked.park.residuals is bool(expected)
    assert parked.park.active_ratio == pytest.approx(expected_duty)
    assert parked.park.margin_bins["1.0"] == pytest.approx([expected, expected_duty, fits])


def test_solo_fan_type_park_with_stale_sensible_is_duty_only():
    parked = _parked("p", sensible_w=-500.0, fresh=False)
    rt = _park_rt(parked)
    _settle(rt, 10.0)  # below the fan floor
    rt._update_park_learners(NOW)
    assert parked.park.samples == 0
    assert parked.park.extraction_w is None
    assert parked.park.active_ratio == 0.0


def test_solo_compressing_park_with_stale_sensible_is_duty_only():
    """West +3 K: (0 W, duty high, samples++) must never be invented."""
    parked = _parked("p", sensible_w=-500.0, fresh=False)
    rt = _park_rt(parked, margin=3.0)
    _settle(rt, 300.0)
    rt._update_park_learners(NOW)
    assert parked.park.samples == 0
    assert parked.park.extraction_w is None
    assert "3.0" not in parked.park.margin_bins


def test_shared_park_skips_a_stale_fit_and_uses_a_fresh_one():
    parked = _parked("p", sensible_w=-500.0, fresh=False)
    rt = _park_rt(parked, zone("sib", state=STATE_COOLING))
    _settle(rt, 900.0)
    rt._update_park_learners(NOW)
    assert parked.park.samples == 0
    parked.sensible_ts = NOW - 60.0
    parked.sensible_start_ts = parked.sensible_ts - FIT_STEP_S
    rt._update_park_learners(NOW)
    assert parked.park.samples == 1 and parked.park.extraction_w == 500.0


def test_unsettled_evidence_teaches_a_solo_park_nothing():
    parked = _parked("p", sensible_w=-500.0, fresh=True)
    rt = _park_rt(parked)
    rt._update_park_learners(NOW)  # no evidence at all
    assert parked.park.samples == 0


def test_park_evidence_follows_the_house_direction():
    parked = _parked("p", sensible_w=400.0, fresh=True)
    parked.head_state = STATE_HEATING
    rt = _park_rt(parked)
    parked.park.preferred_margin_k = 2.5  # cool estimator's learned depth
    rt.controller_state.zone_park_preferred["p"] = 2.5
    rt.controller_state.mode = MODE_HEAT
    _settle(rt, 600.0)
    rt._update_park_learners(NOW)
    assert parked.parks.active_mode == MODE_HEAT
    heat_default = park.ParkEstimator().preferred_margin_k
    assert rt.controller_state.zone_park_preferred["p"] == heat_default
    assert parked.parks.by_mode[MODE_HEAT].extraction_w == 400.0
    assert parked.parks.by_mode[MODE_COOL].samples == 0
    # A head still running the other direction is not this ledger's evidence.
    parked.head_state = STATE_COOLING
    rt._update_park_learners(NOW + 60.0)
    assert parked.parks.by_mode[MODE_HEAT].samples == 1


def test_one_fit_is_attributed_once_and_never_across_a_depth_change():
    """Repro: a shared hold reused one 5-min fit for five ticks, two filed at
    +1 K and three at +1.5 K. Each interval is consumed once, and an interval
    that began before the last depth change belongs to no depth."""
    parked = _parked("p", sensible_w=-500.0, fresh=True)
    rt = _park_rt(parked, zone("sib", state=STATE_COOLING))
    _settle(rt, 900.0)
    for i in range(2):
        rt._update_park_learners(NOW + 60.0 * i)
    assert parked.park.samples == 1
    assert parked.park.margin_bins["1.0"][2] == 1
    assert parked.park_sample == "no_attributable_evidence"
    # Step to +1.5 K: the same (and any older) interval is not its evidence.
    st = rt.controller_state
    st.zone_park_margin["p"] = st.zone_head_depth_k["p"] = 1.5
    st.zone_depth_changed_ts["p"] = NOW + 60.0
    for i in range(2, 5):
        rt._update_park_learners(NOW + 60.0 * i)
    assert parked.park.samples == 1
    assert "1.5" not in parked.park.margin_bins
    # A fit whose whole interval ran at +1.5 K (after the settle) counts once.
    parked.sensible_ts = NOW + 60.0 + FIT_STEP_S
    # A late sample closed a six-minute interval straddling the change.
    parked.sensible_start_ts = NOW
    rt._update_park_learners(parked.sensible_ts)
    assert parked.park.samples == 1
    parked.sensible_start_ts = NOW + 60.0
    parked.sensible_ts += 60.0
    for i in range(3):
        rt._update_park_learners(parked.sensible_ts + 60.0 * i)
    assert parked.park.samples == 2
    assert parked.park.margin_bins["1.5"][2] == 1


def test_unconfirmed_hold_teaches_nothing():
    """A depth the heads have not acknowledged (pending / rejected) is no evidence."""
    parked = _parked("p", sensible_w=-500.0, fresh=True)
    rt = _park_rt(parked, zone("sib", state=STATE_COOLING))
    _settle(rt, 900.0)
    confirmed: dict[str, float | None] = {"ts": None}
    rt.actuator = SimpleNamespace(confirmed_since=lambda zid, depth: confirmed["ts"])
    rt._update_park_learners(NOW)
    assert parked.park.samples == 0
    assert parked.park_sample == "no_confirmed_hold"
    # Confirmed only 60 s ago: the interval predates the applied hold.
    confirmed["ts"] = NOW - 60.0
    rt._update_park_learners(NOW)
    assert parked.park.samples == 0
    assert parked.park_sample == "settling"
    confirmed["ts"] = NOW - FIT_STEP_S - 120.0
    rt._update_park_learners(NOW)
    assert parked.park.samples == 1 and parked.park_sample == "accepted"


def test_zero_or_chase_depth_is_not_park_evidence():
    """A head eased through zero (no positive mirror) files nothing: a satisfied
    idle head at neutral is not an equilibrium sample for any hold bin."""
    parked = _parked("p", sensible_w=-50.0, fresh=True)
    rt = _park_rt(parked)
    st = rt.controller_state
    st.zone_park_margin.pop("p")
    st.zone_head_depth_k["p"] = 0.0
    _settle(rt, 10.0)
    rt._update_park_learners(NOW)
    assert parked.park.samples == 0 and parked.park_sample == "none"


def test_manual_suspends_park_learning():
    parked = _parked("p", sensible_w=-500.0, fresh=True)
    rt = _park_rt(parked)
    rt.settings.preset = "manual"
    _settle(rt, 10.0)
    rt._update_park_learners(NOW)
    assert parked.park.samples == 0


def _delivery(end: float, sensible_w: float) -> DeliveryObservation:
    return DeliveryObservation(
        end - 300.0,
        end,
        MODE_HEAT,
        DeliveryPhase.STEADY,
        ResponseStatus.CONSISTENT,
        sensible_w=sensible_w,
        latent_w=0.0,
    )


def test_house_cop_files_each_delivery_once_and_scales_mirrored_heads():
    mirrored = zone("m", n_rooms=2, state=STATE_HEATING)
    rt = runtime({}, {}, [mirrored])
    rt.controller_state.mode = MODE_HEAT
    rt.controller_state.zone_head_depth_k["m"] = 0.5
    for i in range(16):
        ts = NOW + 60.0 * i
        if i in (10, 15):  # the zone keeps its latest observation between closes
            mirrored.delivery = _delivery(ts, 1200.0)
        rt._update_house_cop(ts, 1000.0)
    entry = rt.cop.tables["heads"]["heat|2"]
    assert entry.windows == 1
    assert entry.cop == pytest.approx(2.4)  # 2 heads x 1200 W over 1000 W
    assert rt.house_cop is None  # live value expires with real time; history remains
    attributes = rt.house_cop_attributes()
    assert attributes["by_mode_heads"] == {"heat|2": 2.4}
    assert attributes["historical_cop"] == 2.4
    # The same observation seen again on a later tick is not new evidence.
    mirrored.delivery = _delivery(NOW + 900.0, 1200.0)
    rt._update_house_cop(NOW + 960.0, 1000.0)
    assert rt.cop.tables["heads"]["heat|2"].windows == 1


def test_persisted_power_state_round_trips_and_legacy_cop_stays_audit_only():
    rt = runtime({}, {}, [zone("a")])
    rt.cop = cop.CopLedgers.from_persisted({"cop_schema": 4, "cop_table": {"cool|1": [9.0, 9999]}})
    _settle(rt, 600.0)
    stored = rt.cop.to_persisted() | {
        "electrical": rt.electrical.to_dict(),
        "starts": rt.starts.to_dict(),
    }
    restored = runtime({}, {}, [zone("a")])
    restored.cop = cop.CopLedgers.from_persisted(stored)
    restored.electrical = power.ElectricalTracker.from_dict(stored["electrical"])
    assert restored.cop.legacy["heads"] == {"cool|1": (9.0, 9999)}
    assert restored.cop.hints(MODE_COOL, "hot").by_head_count == {}
    grid = source.observe(
        GRID, source.Quantity.POWER, "900", received_ts=NOW + 60, observed_ts=NOW + 60
    )
    resumed = restored.electrical.observe(
        power.PowerSample(ts=NOW + 60, grid=grid, baseline_w=300.0, conditioning=True)
    )
    assert resumed.compressing is True


@pytest.mark.parametrize(
    "mode,action",
    [("heat", "idle"), ("fan_only", "fan"), ("unavailable", None), ("off", "heating")],
)
async def test_baseline_requires_confirmed_off_and_repairs_only_from_fresh_grid_data(
    hass, freezer, mode, action
):
    start = datetime(2026, 1, 1, 21, 0, tzinfo=UTC)
    freezer.move_to(start)
    rt = house_runtime(hass)
    rt.entry.data[CONF_GRID_POWER] = GRID
    rt.entry.data[CONF_KNOWN_LOADS] = [OVEN]
    slots = [60.0] * 48
    slots[42] = 914
    rt.baseline = power.BaselineModel.from_dict({"schema": 2, "slots": slots})

    def observe(minute, watts):
        freezer.move_to(start + timedelta(minutes=minute))
        now = datetime.now(UTC).timestamp()
        if watts is not None:
            hass.states.async_set(GRID, str(watts), {"unit_of_measurement": "W"})
        rt._sample_head_states(now)
        rt._sample_power(now, 21 + minute / 60)
        rt._learn_baseline(now, 21 + minute / 60)

    hass.states.async_set("climate.head", mode, {"hvac_action": action})
    hass.states.async_set(OVEN, "0", {"unit_of_measurement": "W"})
    for minute in range(13):
        observe(minute, 899)
    assert rt._all_off_since is None
    assert rt.zones["room"].all_off_since is None
    assert rt.p_ac == 839 and rt.electrical.latest.p_ac_w is None
    hass.states.async_set("climate.head", "off", {"hvac_action": "off"})
    for minute in range(13, 23):
        observe(minute, 200)
    hass.states.async_set(OVEN, "900", {"unit_of_measurement": "W"})
    observe(23, 1500)  # mismatched reports, still quarantined
    observe(24, 961)
    observe(25, None)  # repeated grid report
    observe(26, 962)
    assert rt.baseline.value(21, fallback=False) is None
    observe(27, 963)
    assert rt.baseline.value(21, fallback=False) == 62
    observe(28, 962)
    assert rt.electrical.latest.p_ac_w == 0
