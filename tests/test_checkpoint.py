"""Restart and downgrade contracts for the HA store and runtime."""

from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

from custom_components.adaptive_comfort.coordinator import AdaptiveComfortRuntime
from custom_components.adaptive_comfort.storage import AdaptiveComfortStore
from tests.thermal_fixtures import trained_model


def runtime(hass, sensor="sensor.indoor"):
    zone = SimpleNamespace(
        title="Room",
        subentry_type="zone",
        data={"climate_entities": ["climate.head"], "room_areas": [12], "temp_sensor": sensor},
    )
    entry = SimpleNamespace(entry_id="house", data={}, subentries={"room": zone})
    return AdaptiveComfortRuntime(hass, entry)


async def test_delayed_save_freezes_nested_state_and_preserves_previous(hass):
    store = AdaptiveComfortStore(hass, "house")
    backend = store._store = Mock()
    backend.async_save = AsyncMock()
    state = {"settings": {"target": 20}, "controller": {"zone_since": {"room": 500}}}
    await store.async_save(state)
    state["settings"]["target"] = 21
    store.async_delay_save(state)
    snapshot = backend.async_delay_save.call_args.args[0]
    state["settings"]["target"] = 22
    assert snapshot()["settings"]["target"] == 21
    assert snapshot()["previous"]["settings"]["target"] == 20
    assert "previous" not in snapshot()["previous"]


async def test_downgrade_preserves_latest_ownership_and_valid_guard_clocks(hass):
    store = AdaptiveComfortStore(hass, "house")
    backend = store._store = AsyncMock()
    backend.async_load.return_value = {
        "checkpoint_schema": 999,
        "settings": {"preset": "manual", "hvac_mode": "off"},
        "zones": {"room": {"unreadable": True}},
        "previous": {"settings": {"target": 20}, "controller": {"zone_since": {"room": 500}}},
    }
    state = await store.async_load()
    assert state["controller"]["zone_since"] == {"room": 500}
    assert state["settings"] == {"target": 20, "preset": "manual", "hvac_mode": "off"}
    assert "zones" not in state


async def test_invalid_sections_do_not_destroy_good_settings_or_guards(hass):
    rt = runtime(hass)
    rt._restore(
        {
            "settings": {"preset": "manual", "target": "nan", "band_k": -100, "min_on_min": 15},
            "controller": {"zone_since": {"room": 500}, "zone_track_delta": {"room": "bogus"}},
            "zones": {
                "room": {
                    "thermal": [],
                    "drift": "bad",
                    "moisture_sources_kg_h": "inf",
                    "moisture_schema": 2,
                }
            },
            "baseline": [],
            "t_rm": float("inf"),
        }
    )
    assert rt.manual_control
    assert rt.settings.target == 22.5
    assert rt.settings.band_k == 0.7
    assert rt.settings.min_on_min == 15
    assert rt.t_rm is None
    assert rt.controller_state.zone_since == {"room": 500}
    assert rt.zones["room"].model.moisture.sources_kg_h == 0


async def test_mapping_change_invalidates_only_dependent_history(hass):
    rt = runtime(hass)
    zone = rt.zones["room"]
    zone.model = trained_model(days=0.25, volume_m3=zone.config.sensed_room.volume_m3)
    samples = zone.model.fit_samples(True)
    assert samples > 0
    rt.settings.zone_offsets["room"] = 0.5
    rt.controller_state.zone_since["room"] = 500
    state = rt._persist()
    same = runtime(hass)
    same._restore(state)
    assert same.zones["room"].model.fit_samples(True) == samples
    changed = runtime(hass, "sensor.replaced")
    changed._restore(state)
    assert changed.zones["room"].model.fit_samples(True) == 0
    assert changed.controller_state.zone_since["room"] == 500
    assert changed.settings.zone_offsets == {"room": 0.5}
