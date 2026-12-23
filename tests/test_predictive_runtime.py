"""Integration contracts through real HA samples, solver, actuator and entity views."""

import asyncio
import json
import threading
import time

import pytest

from custom_components.adaptive_comfort import coordinator, sensor
from custom_components.adaptive_comfort.core import plant, power
from custom_components.adaptive_comfort.core.types import ControllerState, HouseSnapshot, Settings
from custom_components.adaptive_comfort.intent import UserIntent
from tests.test_actuation import Devices
from tests.test_checkpoint import runtime


def setup(hass):
    devices = Devices(hass, {"climate.head": ("off", 22.5, 22.5)})
    rt = runtime(hass)
    rt.settings.hvac_mode = "heat"
    rt.settings.weather_band_k = 0
    hass.states.async_set("sensor.indoor", "22.5", {"unit_of_measurement": "°C"})
    return rt, devices


async def test_real_sample_roundtrip_and_sensor_views(hass):
    rt, devices = setup(hass)
    await rt._async_tick()
    await hass.async_block_till_done()
    assert devices.calls == []
    assert rt.prediction.latest is not None, rt.prediction.status
    assert rt.prediction.house.last_sample_id == 1
    zone = rt.zones["room"]
    assert zone.temp == 22.5
    assert len(zone.free_float) == 9 and zone.pred_60m == zone.free_float[1]
    assert rt._adapted_sample == 1
    assert rt.last_diag.get("mode") == "heat"
    assert not rt._build_snapshot(time.time(), 12).adapt
    assert rt._build_snapshot(time.time(), 12).zones[0].heads == zone.heads
    for desc in sensor.HOUSE_SENSORS:
        json.dumps((desc.value_fn(rt), desc.attr_fn(rt)), allow_nan=False)
    for desc in sensor.ZONE_SENSORS:
        json.dumps((desc.value_fn(zone, rt), desc.attr_fn(zone, rt)), allow_nan=False)
    json.dumps(rt.diagnostics(), allow_nan=False)
    snapshot = json.loads(json.dumps(rt._persist(), allow_nan=False))
    restored = runtime(hass)
    restored._restore(snapshot)
    assert restored.prediction.house.state.filter.ts == rt.prediction.house.state.filter.ts
    await rt.async_apply_intent(UserIntent(target=22.4))
    assert rt.prediction.house.last_sample_id == 1
    assert rt.sample_id == 1
    await rt.async_unload()


@pytest.mark.parametrize("preset", ["manual", "off"])
async def test_ownership_preempts_slow_inference(hass, monkeypatch, preset):
    rt, devices = setup(hass)
    devices.set("climate.head", "heat", action="heating")
    started = asyncio.Event()
    release = threading.Event()

    def slow(*args):
        hass.loop.call_soon_threadsafe(started.set)
        release.wait(5)

    monkeypatch.setattr(coordinator, "infer", slow)
    task = hass.async_create_task(rt._async_tick())
    try:
        await asyncio.wait_for(started.wait(), 1)
        intent = UserIntent(preset="manual") if preset == "manual" else UserIntent(hvac_mode="off")
        await asyncio.wait_for(rt.async_apply_intent(intent), 1)
        await task
        assert rt.intents.applied == 1
    finally:
        release.set()
    await hass.async_block_till_done()
    assert devices.calls == (
        [] if preset == "manual" else [("set_hvac_mode", "climate.head", "off")]
    )
    await rt.async_unload()


def test_shared_compression_clock_never_debounces_twice():
    state = ControllerState()
    snap = HouseSnapshot(1000, 12, Settings(), [], p_ac=1200)
    snap.electrical = power.ElectricalEvidence(1000, compressing=True, run_since=940)
    assert plant.update_plant_clock(state, snap).compress_since == 940
    snap.electrical = power.ElectricalEvidence(1100)
    assert plant.update_plant_clock(state, snap).compress_since == 940
    snap.electrical = power.ElectricalEvidence(1400, compressing=False)
    assert plant.update_plant_clock(state, snap).compress_since == 0
    snap.electrical = power.ElectricalEvidence(1600)
    assert not plant.update_plant_clock(state, snap).compress_since
