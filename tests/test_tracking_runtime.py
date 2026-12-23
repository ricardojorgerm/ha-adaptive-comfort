"""What the tracking controller needs from Home Assistant: options, coils and the strategy record."""

import time

import pytest
from homeassistant.helpers import entity_registry as er
from homeassistant.util import dt as dt_util
from pytest_homeassistant_custom_component.common import MockConfigEntry

from custom_components.adaptive_comfort import _RETIRED, async_setup_entry, coordinator
from custom_components.adaptive_comfort.const import DOMAIN
from custom_components.adaptive_comfort.core.daily import DailyComfort
from custom_components.adaptive_comfort.core.power import ElectricalEvidence
from custom_components.adaptive_comfort.core.strategy import CONTINUOUS, CYCLING
from custom_components.adaptive_comfort.intent import UserIntent
from custom_components.adaptive_comfort.number import HOUSE_NUMBERS, HouseNumber
from custom_components.adaptive_comfort.select import ZoneNightNoise
from custom_components.adaptive_comfort.telemetry import Channels, read_coils
from tests.test_checkpoint import runtime
from tests.test_planning_runtime import heat_runtime, sample


async def test_night_noise_and_the_empty_room_allowance_are_owner_settings(hass):
    rt = runtime(hass)
    noise = ZoneNightNoise(rt, rt.zones["room"])
    assert noise.current_option == "normal"
    for option in noise.options:
        await noise.async_select_option(option)
        assert noise.current_option == option
    allowance = next(HouseNumber(rt, d) for d in HOUSE_NUMBERS if d.key == "vacant_allowance")
    assert allowance.native_value == 1.0
    await allowance.async_set_native_value(0.0)
    assert rt.settings.vacant_allowance_k == 0.0
    saved = rt._persist()
    again = runtime(hass)
    again._restore(saved)
    assert again.settings.zone_night_noise == {"room": noise.options[-1]}
    assert again.settings.vacant_allowance_k == 0.0


async def test_entities_this_release_no_longer_has_are_removed(hass, monkeypatch):
    entry = MockConfigEntry(domain=DOMAIN)
    entry.add_to_hass(hass)
    registry = er.async_get(hass)

    def add(key):
        return registry.async_get_or_create(
            "sensor", DOMAIN, f"{entry.entry_id}_room{key}", config_entry=entry
        ).entity_id

    retired, kept = [add(key) for key in _RETIRED], add("_head_depth_k")

    async def nothing(*_):
        return None

    monkeypatch.setattr(coordinator.AdaptiveComfortRuntime, "async_setup", nothing)
    monkeypatch.setattr(hass.config_entries, "async_forward_entry_setups", nothing)
    await async_setup_entry(hass, entry)
    assert [registry.async_get(e) for e in retired] == [None] * len(retired)
    assert registry.async_get(kept) is not None


async def test_a_coil_counts_only_while_every_head_reports_it(hass):
    channels = Channels({"climate.a": "sensor.a", "climate.b": "sensor.b"}, {}, ())
    hass.states.async_set("sensor.a", "41", {"unit_of_measurement": "°C"})
    hass.states.async_set("sensor.b", "unavailable")
    rt = runtime(hass)
    read = read_coils(hass, rt.sources, channels, time.time())
    assert {head: obs.value for head, obs in read.items()} == {"climate.a": 41.0}
    assert rt._coil_c(rt.zones["room"]) is None
    rt.coils = {"climate.head": read["climate.a"]}
    assert rt._coil_c(rt.zones["room"]) == 41.0


@pytest.mark.parametrize("manual", [False, True])
async def test_strategy_evidence_belongs_to_the_controller_never_to_manual(hass, manual):
    rt, _devices = heat_runtime(hass, 22.5)
    await sample(hass, rt)
    if manual:
        await rt.async_apply_intent(UserIntent(preset="manual"))
    rt.zones["room"].temp_trusted, rt.ambient_trusted, rt.t_out = True, True, 12.0
    rt.daily = DailyComfort()
    now = dt_util.start_of_local_day().timestamp() + 3600
    snap = rt._build_snapshot(now, 1)
    decision = await rt._async_decide(snap, rt.controller_state)
    for ts in (now, now + 60):
        rt.electrical.latest = ElectricalEvidence(ts, p_ac_w=600)
        rt._record_comfort(decision, ts, None)
    assert rt.daily.energy_h > 0.0  # the day's totals are recorded either way
    assert bool(rt.strategy.tallies) is not manual
    # What was learned decides, over the owner's starting preference.
    assert snap.run_on is not None
    rt.settings.prefer_continuous = True
    rt.strategy.chosen = CYCLING
    assert rt._run_on(now) is False
    rt.strategy.chosen = CONTINUOUS
    assert rt._run_on(now) is True


async def test_the_band_in_use_is_shown_as_two_edges(hass):
    from custom_components.adaptive_comfort.sensor import ZONE_SENSORS

    rt = runtime(hass)
    zone = rt.zones["room"]
    rt.settings.target, rt.settings.band_k, rt.t_rm = 22.0, 0.7, 25.0
    low, high = (s for s in ZONE_SENSORS if s.key.startswith("comfort_band_"))
    assert low.value_fn(zone, rt) is high.value_fn(zone, rt) is None  # nothing decided yet
    rt.last_diag = {"bands": {"room": (20.9, 23.8)}, "base_bands": {"room": (21.3, 23.4)}}
    assert (low.value_fn(zone, rt), high.value_fn(zone, rt)) == (20.9, 23.8)
    assert high.attr_fn(zone, rt) == {
        "setpoint": 22.0,
        "outdoor_average": 25.0,
        "stretch_k": 0.7,
        "without_efficiency_widening": 23.4,
    }
