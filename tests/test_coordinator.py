"""Coordinator glue: commands → per-head delivery, Manual, unexpressible hold.

Contract change (plan A9, approved): a positive-depth hold is frozen **per
physical head**. Mirrors at 20 and 24 °C entering a +1 K cool hold get 21
and 25 °C, and a depth step moves each head's own reference by Δdepth. The
previous contract shared one zone-wide frozen setpoint across mirrors.
"""

from __future__ import annotations

import time
from types import SimpleNamespace

from custom_components.adaptive_comfort.actuation import authority_for
from custom_components.adaptive_comfort.coordinator import AdaptiveComfortRuntime
from custom_components.adaptive_comfort.core.head_depth import HeadDepth
from custom_components.adaptive_comfort.core.heads import DeliveryStatus
from custom_components.adaptive_comfort.core.types import (
    MODE_COOL,
    MODE_HEAT,
    MODE_OFF,
    PRESET_ECO,
    PRESET_MANUAL,
    PRESET_NONE,
    STATE_COOLING,
    Command,
    HeadSetting,
)
from custom_components.adaptive_comfort.intent import UserIntent
from tests.test_actuation import Devices

HEAD = "climate.a"


def runtime(hass, heads=(HEAD,), zone="z") -> AdaptiveComfortRuntime:
    sub = SimpleNamespace(
        title="Zone",
        subentry_type="zone",
        data={
            "climate_entities": list(heads),
            "room_areas": [12] * len(heads),
            "temp_sensor": "sensor.t",
        },
    )
    entry = SimpleNamespace(entry_id="house", data={}, subentries={zone: sub})
    return AdaptiveComfortRuntime(hass, entry)


async def execute(hass, rt, *commands, revision=0):
    now = time.time()
    rt._sample_head_states(now)
    await rt._async_execute(list(commands), revision, now)
    await hass.async_block_till_done()
    rt._sample_head_states(time.time())


def held(rt, depth):
    """A kept-loaded session at ``depth`` (sessions are explicit, not a sign)."""
    now = time.time()
    HeadDepth(rt.controller_state, "z").sync(depth)
    rt.controller_state.zone("z").parked_since = now


def hold(depth, mode=MODE_COOL):
    return Command("z", mode, 23.0, "park", head_depth_k=depth)


async def test_positive_depth_translates_internal_plus_depth(hass):
    devices = Devices(hass, {HEAD: ("cool", 20.0, 22.0)})
    rt = runtime(hass)
    await execute(hass, rt, hold(1.5))
    assert devices.setpoints() == {HEAD: 21.5}
    assert rt.actuator.links[HEAD].frozen.device_sp_c == 21.5
    assert rt.zones["z"].last_control_reason == "park"


async def test_positive_depth_does_not_reanchor_falling_internal(hass):
    """West ladder: live internal falling must not rewrite a frozen hold SP."""
    devices = Devices(hass, {HEAD: ("cool", 20.0, 22.0)})
    rt = runtime(hass)
    await execute(hass, rt, hold(1.5))
    devices.set(HEAD, "cool", internal=18.0)
    devices.calls.clear()
    await execute(hass, rt, hold(1.5))
    assert devices.calls == []  # already at the frozen 21.5: nothing to write
    assert rt.actuator.links[HEAD].delivery.status is DeliveryStatus.CONFIRMED


async def test_heat_positive_depth_freezes_last_commanded_sp(hass):
    devices = Devices(hass, {HEAD: ("heat", 20.0, 22.0)})
    rt = runtime(hass)
    await execute(hass, rt, hold(1.5, MODE_HEAT))
    assert devices.setpoints() == {HEAD: 18.5}
    devices.set(HEAD, "heat", internal=22.0)
    devices.calls.clear()
    await execute(hass, rt, hold(1.5, MODE_HEAT))
    assert devices.calls == []


async def test_negative_depth_chases_live_internal(hass):
    devices = Devices(hass, {HEAD: ("cool", 20.0, 22.0)})
    rt = runtime(hass)
    chase = Command("z", MODE_COOL, 23.0, "demand", head_depth_k=-0.5)
    await execute(hass, rt, chase)
    assert devices.setpoints() == {HEAD: 19.5}
    devices.set(HEAD, "cool", internal=18.0)
    await execute(hass, rt, chase)
    assert devices.setpoints() == {HEAD: 17.5}


async def test_hold_without_internal_does_not_drift_fallback(hass):
    """Missing internal on a positive-depth command must not use room+drift."""
    devices = Devices(hass, {HEAD: ("cool", None, 22.0)})
    rt = runtime(hass)
    rt.zones["z"].drift[HEAD].offsets[STATE_COOLING] = -3.0
    held(rt, 1.5)
    await execute(hass, rt, hold(1.5))
    assert devices.calls == []
    assert rt.controller_state.zone("z").head_depth_k is None
    assert rt.controller_state.zone("z").parked_since is None


async def test_hold_on_unavailable_heads_is_released(hass):
    Devices(hass, {HEAD: ("unavailable", None, 22.0)})
    rt = runtime(hass)
    held(rt, 1.5)
    await execute(hass, rt, hold(1.5))
    assert rt.controller_state.zone("z").parked_since is None


async def test_hold_uses_sibling_with_internal(hass):
    other = "climate.b"
    devices = Devices(hass, {HEAD: ("cool", None, 22.0), other: ("cool", 20.0, 22.0)})
    rt = runtime(hass, heads=(HEAD, other))
    held(rt, 1.5)
    await execute(hass, rt, hold(1.5))
    assert devices.setpoints() == {other: 21.5}
    assert rt.controller_state.zone("z").parked_since is not None


async def test_mirrors_freeze_their_own_setpoints_and_step_by_delta(hass):
    """A9: heads at 20 and 24 °C enter +1 K cool at 21 and 25 °C."""
    other = "climate.b"
    devices = Devices(hass, {HEAD: ("cool", 20.0, 22.0), other: ("cool", 24.0, 22.0)})
    rt = runtime(hass, heads=(HEAD, other))
    await execute(hass, rt, hold(1.0))
    assert devices.setpoints() == {HEAD: 21.0, other: 25.0}

    devices.set(HEAD, "cool", internal=18.0)
    devices.set(other, "cool", internal=18.0)
    devices.calls.clear()
    await execute(hass, rt, hold(1.5))
    assert devices.setpoints() == {HEAD: 21.5, other: 25.5}


async def test_hold_survives_when_two_of_three_heads_express(hass):
    other, third = "climate.b", "climate.c"
    devices = Devices(
        hass, {HEAD: ("cool", None, 22.0), other: ("cool", 20.0, 22.0), third: ("cool", 20.0, 22.0)}
    )
    rt = runtime(hass, heads=(HEAD, other, third))
    held(rt, 1.5)
    await execute(hass, rt, hold(1.5))
    assert set(devices.setpoints()) == {other, third}
    assert rt.controller_state.zone("z").parked_since is not None


async def test_depthless_command_uses_each_heads_drift_offset(hass):
    other = "climate.b"
    devices = Devices(hass, {HEAD: ("cool", 20.0, 22.0), other: ("cool", 20.0, 22.0)})
    rt = runtime(hass, heads=(HEAD, other))
    rt.zones["z"].drift[HEAD].offsets[STATE_COOLING] = -3.0
    rt.zones["z"].drift[other].offsets[STATE_COOLING] = -2.0
    await execute(hass, rt, Command("z", MODE_COOL, 23.0, "demand"))
    assert devices.setpoints() == {HEAD: 20.0, other: 21.0}


async def test_off_clears_conditioning_estimate_and_records_reason(hass):
    devices = Devices(hass, {HEAD: ("cool", 20.0, 22.0)})
    rt = runtime(hass)
    rt.zones["z"].last_on_sensible_w = -900.0
    await execute(hass, rt, Command("z", MODE_OFF, None, "satisfied"))
    assert devices.sent() == [("set_hvac_mode", HEAD, "off")]
    assert rt.zones["z"].last_on_sensible_w is None
    assert rt.zones["z"].last_control_reason == "satisfied"


async def test_refused_command_leaves_zone_bookkeeping_alone(hass):
    devices = Devices(hass, {HEAD: ("cool", 20.0, 22.0)})
    rt = runtime(hass)
    rt._apply_intent(UserIntent(preset=PRESET_MANUAL), time.time())
    rt.actuator.authorize(authority_for(rt.settings.hvac_mode, rt.settings.preset))
    rt.zones["z"].last_on_sensible_w = -900.0
    await execute(hass, rt, Command("z", MODE_OFF, None, "satisfied"))
    assert devices.calls == []
    assert rt.zones["z"].last_on_sensible_w == -900.0


async def test_manual_enter_clears_leftover_depth_without_session(hass):
    """B1 leftover: positive depth with no parked_since still drops on Manual."""
    rt = runtime(hass)
    rt.controller_state.zone("z").setting = HeadSetting(1.5)
    rt.controller_state.zone("z").track_delta = 0.5
    rt._apply_intent(UserIntent(preset=PRESET_MANUAL), time.time())
    assert rt.settings.preset == PRESET_MANUAL
    assert rt.controller_state.zone("z").head_depth_k is None
    assert rt.controller_state.zone("z").track_delta is None


async def test_manual_enter_clears_active_hold_session_and_frozen_references(hass):
    Devices(hass, {HEAD: ("cool", 20.0, 22.0)})
    rt = runtime(hass)
    await execute(hass, rt, hold(1.5))
    held(rt, 1.5)
    rt._apply_intent(UserIntent(preset=PRESET_MANUAL), time.time())
    rt.actuator.authorize(authority_for(rt.settings.hvac_mode, rt.settings.preset))
    assert rt.controller_state.zone("z").parked_since is None
    assert rt.controller_state.zone("z").head_depth_k is None
    assert rt.actuator.links[HEAD].frozen is None


async def test_leaving_manual_resumes_the_replaced_preset(hass):
    rt = runtime(hass)
    rt.settings.preset = PRESET_ECO
    rt._apply_intent(UserIntent(preset=PRESET_MANUAL), time.time())
    rt._apply_intent(UserIntent(preset=PRESET_MANUAL), time.time())  # re-entry keeps eco
    rt._apply_intent(UserIntent(leave_manual=True), time.time())
    assert rt.settings.preset == PRESET_ECO
    rt._apply_intent(UserIntent(leave_manual=True), time.time())  # not in Manual: no-op
    assert rt.settings.preset == PRESET_ECO
    rt._apply_intent(UserIntent(preset=PRESET_MANUAL), time.time())
    rt._apply_intent(UserIntent(preset=PRESET_NONE), time.time())  # picker wins
    assert rt.settings.preset == PRESET_NONE


async def test_zone_control_attrs_prefers_signed_head_depth(hass):
    rt = runtime(hass)
    zone = rt.zones["z"]
    rt.controller_state.zone("z").setting = HeadSetting(0.0)
    rt.controller_state.zone("z").track_delta = 0.5
    attrs = rt.zone_control_attrs(zone)
    assert attrs["head_depth_k"] == 0.0
    assert attrs["track_delta_k"] == 0.5
