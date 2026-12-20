"""Time-weighted observed comfort, distinct from predictive success and AC energy."""

from datetime import date, timedelta

import pytest
from homeassistant.util import dt as dt_util

from custom_components.adaptive_comfort import sensor
from custom_components.adaptive_comfort.core.daily import DailyComfort, Sample
from custom_components.adaptive_comfort.core.power import ElectricalEvidence
from tests.test_checkpoint import runtime
from tests.test_planning_runtime import heat_runtime, sample

TODAY = date(2026, 12, 16)
BAND = (21.0, 23.0)


def test_weighted_zone_minutes_and_interpolated_crossings():
    daily = DailyComfort()
    assert daily.total.score is None
    rooms = {"warm": (22.0, BAND), "cold": (20.0, BAND)}
    daily.observe(Sample(0, rooms, 1000), 0, TODAY, estimated_w=None)
    daily.observe(Sample(120, {**rooms, "warm": (24.0, BAND)}, 1250), 0, TODAY, estimated_w=None)
    # 1 warm minute + 2 cold minutes, across four observed zone-minutes.
    assert daily.total.score == 25
    attrs = daily.attributes()
    assert attrs["observed_minutes"] == 4 and attrs["outside_minutes"] == 3
    assert attrs["peak_above_k"] == attrs["peak_below_k"] == 1
    assert attrs["zones"]["warm"]["score"] == 50
    assert attrs["ac_energy_kwh"] == 0.25
    assert attrs["energy_observed_minutes"] == 2
    # A missing room cannot contribute. The previous band covers elapsed time.
    daily.observe(Sample(180, {"warm": (24, (21, 25))}, None), 0, TODAY, estimated_w=None)
    assert daily.total.score == 20
    assert daily.attributes()["energy_observed_minutes"] == 2


def test_gaps_midnight_and_restart():
    daily = DailyComfort()
    rooms = {"room": (22, BAND)}
    daily.observe(Sample(30, rooms), 0, TODAY, estimated_w=600)
    daily.observe(Sample(120, rooms), 0, TODAY, estimated_w=600)
    daily.observe(Sample(120, rooms), 0, TODAY, estimated_w=600)
    daily.observe(Sample(86370, rooms), 0, TODAY, estimated_w=600)
    assert daily.attributes()["observed_minutes"] == 1.5
    assert daily.attributes()["ac_energy_kwh"] == 0.015
    tomorrow = TODAY + timedelta(days=1)
    daily.observe(Sample(86430, rooms), 86400, tomorrow, estimated_w=600)
    assert daily.attributes()["observed_minutes"] == 0.5
    assert daily.attributes()["ac_energy_kwh"] == 0.005
    restored = DailyComfort.restore(daily.to_dict(), tomorrow)
    restored.observe(Sample(86490, rooms), 86400, tomorrow, estimated_w=600)
    assert restored.attributes() == daily.attributes()
    assert DailyComfort.restore(daily.to_dict(), TODAY).total.score is None


async def test_real_sensor_and_checkpoint(hass):
    rt, _ = heat_runtime(hass, 22.5)
    await sample(hass, rt)
    desc = next(d for d in sensor.HOUSE_SENSORS if d.key == "daily_comfort_score")
    assert desc.value_fn(rt) is None
    rt.zones["room"].temp_trusted = True
    now = dt_util.start_of_local_day().timestamp() + 3600
    rt.daily = DailyComfort()
    decision = await rt._async_decide(rt._build_snapshot(now, 1), rt.controller_state)
    for ts in (now, now + 60):
        rt.electrical.latest = ElectricalEvidence(ts, p_ac_w=600)
        rt._record_comfort(decision, ts, None)
    assert desc.value_fn(rt) == 100
    attrs = desc.attr_fn(rt)
    assert attrs["zones"]["room"]["name"] == "Room"
    assert attrs["ac_energy_kwh"] == 0.01 and attrs["energy_source"] == "estimate"
    restored = runtime(hass)
    data = rt._persist()
    restored._restore(data)
    assert desc.attr_fn(restored) == attrs
    data["daily"]["zones"]["room"]["outside_h"] = 9999
    clean = runtime(hass)
    clean._restore(data)
    assert desc.value_fn(clean) is None
    assert clean.settings.hvac_mode == "heat"
    await rt.async_unload()


async def test_energy_counter_requires_complete_samples(hass):
    rt = runtime(hass)
    rt.entry.data["consumption_entities"] = ["sensor.ac", "sensor.mirror"]
    for eid in rt.entry.data["consumption_entities"]:
        hass.states.async_set(eid, "1", {"unit_of_measurement": "kWh"})
    assert rt._sample_energy() == 0
    for eid in rt.entry.data["consumption_entities"]:
        hass.states.async_set(eid, "1.25", {"unit_of_measurement": "kWh"})
    assert rt._sample_energy() == pytest.approx(250)
    hass.states.async_set("sensor.ac", "unavailable")
    assert rt._sample_energy() is None
