"""Runtime event paths (plan A1, A3, section 4): one serialized control entry.

The decision itself is scripted (``Script``) so these tests pin the adapter:
intent revisions and coalescing, Off as a barrier, Manual takeover, meter
reactions that re-check after the lock clears, head reports that confirm
deliveries without a decision, and unload. Devices are real HA services.
"""

from __future__ import annotations

import asyncio
import dataclasses
import time
from types import SimpleNamespace

import pytest
from homeassistant.components.climate import HVACMode
from homeassistant.exceptions import HomeAssistantError, ServiceValidationError

from custom_components.adaptive_comfort import coordinator as runtime_module
from custom_components.adaptive_comfort.climate import AdaptiveComfortClimate
from custom_components.adaptive_comfort.const import CONF_GRID_POWER
from custom_components.adaptive_comfort.coordinator import AdaptiveComfortRuntime
from custom_components.adaptive_comfort.core import controller
from custom_components.adaptive_comfort.core.heads import DeliveryStatus
from custom_components.adaptive_comfort.core.types import (
    MODE_AUTO,
    MODE_COOL,
    MODE_HEAT,
    MODE_OFF,
    PRESET_MANUAL,
    PRESET_NONE,
    Command,
    Decision,
    HouseSnapshot,
)
from custom_components.adaptive_comfort.intent import UserIntent
from custom_components.adaptive_comfort.switch import ManualControlSwitch, ZoneEnabledSwitch
from tests.test_actuation import Devices
from tests.test_coordinator import HEAD, runtime


class Script:
    """Scripted decisions; records the settings each decision saw."""

    def __init__(self) -> None:
        self.seen: list[tuple[str, str, float]] = []
        self.commands = lambda settings: []

    def tick(self, snap: HouseSnapshot, state) -> Decision:
        s = snap.settings
        self.seen.append((s.hvac_mode, s.preset, s.target))
        return Decision(list(self.commands(s)), state, {"mode_source": "script"})


@pytest.fixture
def script(monkeypatch) -> Script:
    script = Script()
    monkeypatch.setattr(controller, "tick", script.tick)
    return script


def scripted(hass, heads=(HEAD,), zones=None):
    rt = runtime(hass, heads=heads) if zones is None else multi_zone(hass, zones)
    rt._build_snapshot = lambda now, hour: HouseSnapshot(
        now, hour, dataclasses.replace(rt.settings), []
    )
    rt._sample_head_states(time.time())
    return rt


def multi_zone(hass, zones: dict[str, tuple[str, ...]]):
    subentries = {
        zid: SimpleNamespace(
            title=zid,
            subentry_type="zone",
            data={"climate_entities": list(heads), "room_areas": [12] * len(heads)},
        )
        for zid, heads in zones.items()
    }
    entry = SimpleNamespace(entry_id="house", data={}, subentries=subentries)
    return AdaptiveComfortRuntime(hass, entry)


def start(settings):
    return [Command("z", MODE_COOL, 23.0, "demand", head_depth_k=-0.5)]


def stop_when_off(settings):
    if settings.hvac_mode == MODE_OFF:
        return [Command("z", MODE_OFF, None, "hub_off")]
    return [Command("z", MODE_COOL, 23.0, "demand", head_depth_k=-0.5)]


# --- A1: atomic intent, one revision, serialized evaluation -------------------------


async def test_combined_temperature_and_mode_is_one_atomic_revision(hass, script):
    Devices(hass, {HEAD: ("off", 20.0, 22.0)})
    rt = scripted(hass)
    hub = AdaptiveComfortClimate(rt)
    await hub.async_set_temperature(temperature=21.0, hvac_mode=HVACMode.HEAT)
    assert (rt.settings.hvac_mode, rt.settings.target) == (MODE_HEAT, 21.0)
    assert script.seen == [(MODE_HEAT, PRESET_NONE, 21.0)]
    assert rt.intents.received == rt.intents.applied == 1


async def test_invalid_combined_mode_is_rejected_without_a_revision(hass, script):
    rt = scripted(hass)
    hub = AdaptiveComfortClimate(rt)
    hub.hass = hass
    with pytest.raises(ServiceValidationError):
        await hub.async_set_temperature(temperature=21.0, hvac_mode="dry")
    assert rt.intents.received == 0 and rt.settings.target != 21.0


async def test_separate_and_same_value_edits_each_get_evaluated(hass, script):
    rt = scripted(hass)
    hub = AdaptiveComfortClimate(rt)
    await hub.async_set_hvac_mode(HVACMode.COOL)
    await hub.async_set_temperature(temperature=22.0)
    await hub.async_set_temperature(temperature=22.0)  # same value: still a retry
    assert rt.intents.applied == 3
    assert script.seen[-1] == (MODE_COOL, PRESET_NONE, 22.0)
    assert len(script.seen) == 3


async def test_explicit_mode_with_no_active_demand_sends_nothing(hass, script):
    devices = Devices(hass, {HEAD: ("off", 20.0, 22.0)})
    rt = scripted(hass)
    await AdaptiveComfortClimate(rt).async_set_hvac_mode(HVACMode.HEAT)
    assert rt.settings.hvac_mode == MODE_HEAT and devices.calls == []


async def test_rapid_ordinary_edits_coalesce_into_one_evaluation(hass, script):
    rt = scripted(hass)
    async with rt._control_lock:  # a tick is busy
        edits = [
            hass.async_create_task(rt.async_apply_intent(UserIntent(target=t)))
            for t in (21.0, 21.5, 22.0)
        ]
        await asyncio.sleep(0)
        assert script.seen == []
    revisions = await asyncio.gather(*edits)
    assert revisions == [1, 2, 3]
    assert script.seen == [(MODE_AUTO, PRESET_NONE, 22.0)]
    assert rt.intents.applied == 3


async def test_off_is_evaluated_and_dispatched_before_a_rapid_auto(hass, script):
    devices = Devices(hass, {HEAD: ("cool", 24.0, 22.0)})
    script.commands = stop_when_off
    rt = scripted(hass)
    async with rt._control_lock:
        off = hass.async_create_task(rt.async_apply_intent(UserIntent(hvac_mode=MODE_OFF)))
        auto = hass.async_create_task(rt.async_apply_intent(UserIntent(hvac_mode=MODE_AUTO)))
        await asyncio.sleep(0)
    await asyncio.gather(off, auto)
    await hass.async_block_till_done()
    assert [seen[0] for seen in script.seen] == [MODE_OFF, MODE_AUTO]
    assert devices.sent()[0] == ("set_hvac_mode", HEAD, "off")


async def test_stale_decision_cannot_overwrite_a_newer_takeover(hass, script):
    """A tick mid-dispatch when Manual arrives: the remaining sends are dropped."""
    heads = ("climate.a", "climate.b", "climate.c")
    devices = Devices(hass, {h: ("cool", 22.0, 22.0) for h in heads})
    script.commands = lambda s: [Command("z", MODE_COOL, 23.0, "demand", head_depth_k=-0.5)]
    rt = scripted(hass, heads=heads)
    takeover = []
    devices.on_call = lambda data: takeover.append(
        hass.async_create_task(
            rt.async_apply_intent(UserIntent(preset=PRESET_MANUAL)), eager_start=True
        )
    )
    await rt._async_react_control(lambda: True)
    devices.on_call = None
    await asyncio.gather(*takeover)
    assert len(devices.sent()) == 1
    assert rt.settings.preset == PRESET_MANUAL


# --- A3: Manual and hub Off ------------------------------------------------------------


async def test_manual_dispatches_nothing_but_hub_off_still_stops(hass, script):
    devices = Devices(hass, {HEAD: ("cool", 24.0, 22.0)})
    script.commands = stop_when_off
    rt = scripted(hass)
    await ManualControlSwitch(rt).async_turn_on()
    assert devices.calls == []
    await AdaptiveComfortClimate(rt).async_set_hvac_mode(HVACMode.OFF)
    await hass.async_block_till_done()
    assert devices.sent() == [("set_hvac_mode", HEAD, "off")]
    await ManualControlSwitch(rt).async_turn_off()
    assert rt.settings.preset == PRESET_NONE


async def test_takeover_drops_unsent_targets_at_receipt(hass, script):
    Devices(hass, {HEAD: ("unavailable", None, 22.0)})
    script.commands = start
    rt = scripted(hass)
    await rt._async_react_control(lambda: True)
    assert rt.actuator.links[HEAD].delivery.status is DeliveryStatus.WAITING
    async with rt._control_lock:
        task = hass.async_create_task(rt.async_apply_intent(UserIntent(preset=PRESET_MANUAL)))
        await asyncio.sleep(0)
        assert rt.actuator.links[HEAD].delivery is None  # before any evaluation
    await task


@pytest.mark.parametrize(
    ("preset", "hub", "sent"),
    [
        (PRESET_NONE, MODE_AUTO, True),
        (PRESET_MANUAL, MODE_AUTO, False),
        (PRESET_MANUAL, MODE_OFF, True),
    ],
)
async def test_zone_disable_edge_respects_manual_except_hub_off(hass, script, preset, hub, sent):
    devices = Devices(hass, {HEAD: ("cool", 24.0, 22.0)})
    rt = scripted(hass)
    rt.settings.preset, rt.settings.hvac_mode = preset, hub
    await ZoneEnabledSwitch(rt, rt.zones["z"]).async_turn_off()
    await hass.async_block_till_done()
    assert (devices.sent() == [("set_hvac_mode", HEAD, "off")]) == sent
    devices.calls.clear()
    await rt._async_react_control(lambda: True)  # an edge fires once
    assert devices.calls == []


# --- section 4: meter and head event paths ------------------------------------------


async def test_meter_reaction_waits_for_the_lock_then_rechecks(hass, script):
    rt = scripted(hass)
    needed = [True]
    async with rt._control_lock:
        task = hass.async_create_task(rt._async_react_control(lambda: needed[0]))
        await asyncio.sleep(0)
        needed[0] = False  # the tick already shed
    await task
    assert script.seen == []
    async with rt._control_lock:
        task = hass.async_create_task(rt._async_react_control(lambda: True))
        await asyncio.sleep(0)
    await task
    assert len(script.seen) == 1  # skipped while busy, run once clear


async def test_intent_and_meter_paths_never_advance_the_sample(hass, script):
    rt = scripted(hass)
    scored = []
    rt._score_predictions = scored.append
    await rt.async_apply_intent(UserIntent(target=21.0))
    await rt._async_react_control(lambda: True)
    assert scored == [] and rt.sample_id == 0


async def test_head_report_confirms_delivery_without_a_decision(hass, script, monkeypatch):
    monkeypatch.setattr(runtime_module, "HEAD_REACT_DEBOUNCE_S", 0.01)
    devices = Devices(hass, {HEAD: ("off", 25.0, 22.0)})
    devices.silent.add(HEAD)
    script.commands = start
    rt = scripted(hass)
    await rt.async_setup()
    try:
        await rt._async_react_control(lambda: True)
        assert rt.actuator.links[HEAD].delivery.status is DeliveryStatus.PENDING
        decisions = len(script.seen)
        devices.set(HEAD, "cool", sp=24.5, action="cooling")
        await hass.async_block_till_done()
        assert rt.actuator.links[HEAD].delivery.status is DeliveryStatus.CONFIRMED
        assert len(script.seen) == decisions
        assert rt.operations.diagnostics()["duration_ms"]["head_ack"]["n"] == 1
    finally:
        await rt.async_unload()


async def test_held_start_is_released_by_the_report_that_clears_it(hass, script, monkeypatch):
    monkeypatch.setattr(runtime_module, "HEAD_REACT_DEBOUNCE_S", 0.01)
    devices = Devices(hass, {"climate.e": ("heat", 20.0, 22.0), "climate.w": ("off", 25.0, 22.0)})
    devices.silent.add("climate.e")
    rt = scripted(hass, zones={"E": ("climate.e",), "W": ("climate.w",)})
    script.commands = lambda s: [
        Command("W", MODE_COOL, 23.0, "demand", head_depth_k=-0.5),
        Command("E", MODE_OFF, None, "direction_stop"),
    ]
    await rt.async_setup()
    try:
        await rt._async_react_control(lambda: True)
        assert devices.sent() == [("set_hvac_mode", "climate.e", "off")]
        assert rt.actuator.links["climate.w"].delivery.status is DeliveryStatus.WAITING
        decisions = len(script.seen)
        devices.set("climate.e", "off")
        await hass.async_block_till_done()
        assert devices.sent()[1] == ("set_hvac_mode", "climate.w", "cool")
        assert len(script.seen) == decisions  # released by the report, not a new decision
    finally:
        await rt.async_unload()


async def test_meter_burst_runs_now_and_once_after_cooldown(hass, script, monkeypatch):
    monkeypatch.setattr(runtime_module, "POWER_REACT_DEBOUNCE_S", 0.05)
    rt = scripted(hass)
    rt.entry.data = {CONF_GRID_POWER: "sensor.grid"}
    reacted = []
    rt._sample_power = lambda now, hour: reacted.append(now)
    await rt.async_setup()
    try:
        for watts in range(5):
            hass.states.async_set("sensor.grid", str(1000 + watts))
        await hass.async_block_till_done()
        assert len(reacted) == 1
        await asyncio.sleep(0.1)
        await hass.async_block_till_done()
        assert len(reacted) == 2  # the burst's trailing state is not dropped
    finally:
        await rt.async_unload()


# --- unload ---------------------------------------------------------------------------


async def test_unload_cancels_callbacks_and_blocks_further_dispatch(hass, script, monkeypatch):
    monkeypatch.setattr(runtime_module, "HEAD_REACT_DEBOUNCE_S", 0.01)
    devices = Devices(hass, {HEAD: ("off", 25.0, 22.0)})
    script.commands = start
    rt = scripted(hass)
    await rt.async_setup()
    observed = []
    rt._sample_head_states = observed.append
    await rt.async_unload()
    devices.set(HEAD, "heat")
    await hass.async_block_till_done()
    assert observed == []
    await rt._async_react_control(lambda: True)
    await rt._async_tick()
    assert script.seen == [] and devices.calls == []
    with pytest.raises(HomeAssistantError):
        await rt.async_apply_intent(UserIntent(target=20.0))


async def test_unload_waits_for_a_running_decision(hass, script):
    rt = scripted(hass)
    order = []
    async with rt._control_lock:
        unload = hass.async_create_task(rt.async_unload())
        await asyncio.sleep(0)
        order.append("decision")
    await unload
    order.append("unloaded")
    assert order == ["decision", "unloaded"]


async def test_a_superseded_decision_changes_no_live_state_and_keeps_the_disable_edge(
    hass, monkeypatch
):
    """An intent arriving mid-decision drops it whole: state, edge and sample stay put."""
    devices = Devices(hass, {HEAD: ("cool", 24.0, 22.0)})
    rt = scripted(hass)
    rt.settings.zone_enabled["z"] = False  # the disable edge is pending
    live = rt.controller_state

    def interrupted_tick(snap, state, planner=None):
        state.shed["z"] = snap.now_ts  # a decision that would shed
        rt.intents.received += 1  # a user edit lands while deciding
        return Decision([Command("z", MODE_OFF, None, "shed")], state, {})

    monkeypatch.setattr(controller, "tick", interrupted_tick)
    rt.sample_id += 1
    adapted = rt._adapted_sample
    assert await rt._async_control_locked(time.time(), 12.0, sample=True) is None
    assert rt.controller_state is live and "z" not in live.shed
    assert rt._adapted_sample == adapted
    assert rt._prev_zone_enabled.get("z", True) is True
    assert devices.calls == []

    rt.intents.applied = rt.intents.received  # the edit is applied; decide again
    monkeypatch.setattr(
        controller, "tick", lambda snap, state, planner=None: Decision([], state, {})
    )
    await rt._async_control_locked(time.time(), 12.0, sample=True)
    assert devices.sent() == [("set_hvac_mode", HEAD, "off")]  # the edge still fires once
    assert rt._prev_zone_enabled["z"] is False
    assert rt._adapted_sample == rt.sample_id
