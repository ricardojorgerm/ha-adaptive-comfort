"""Restart and downgrade contracts for the HA store and runtime."""

from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from custom_components.adaptive_comfort.coordinator import AdaptiveComfortRuntime
from custom_components.adaptive_comfort.storage import AdaptiveComfortStore
from tests.thermal_fixtures import trained_model


def runtime(hass, sensor="sensor.indoor", **config):
    zone = SimpleNamespace(
        title="Room",
        subentry_type="zone",
        data={"climate_entities": ["climate.head"], "room_areas": [12], "temp_sensor": sensor},
    )
    entry = SimpleNamespace(entry_id="house", data=config, subentries={"room": zone})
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
    assert rt.controller_state.zone_values("since") == {"room": 500}
    assert rt.zones["room"].model.moisture.sources_kg_h == 0


async def test_mapping_change_invalidates_only_dependent_history(hass):
    rt = runtime(hass)
    zone = rt.zones["room"]
    zone.model = trained_model(days=0.25, volume_m3=zone.config.sensed_room.volume_m3)
    samples = zone.model.fit_samples(True)
    assert samples > 0
    rt.settings.zone_offsets["room"] = 0.5
    rt.controller_state.zone("room").since = 500
    state = rt._persist()
    same = runtime(hass)
    same._restore(state)
    assert same.zones["room"].model.fit_samples(True) == samples
    changed = runtime(hass, "sensor.replaced")
    changed._restore(state)
    assert changed.zones["room"].model.fit_samples(True) == 0
    assert changed.controller_state.zone("room").since == 500
    assert changed.settings.zone_offsets == {"room": 0.5}


@pytest.mark.parametrize(
    ("updates", "expected"),
    [
        ({}, (21, 5.75, 1)),
        ({"power_factor": 0.8}, (21, 5.75, 0.8)),
        ({"contracted_kva": 4.6}, (21, 4.6, 1)),
        ({"default_target": 23}, (23, 5.75, 1)),
        ({"grid_power_entity": "sensor.grid2"}, (21, 5.75, 1)),
    ],
)
async def test_reload_overrides_only_reconfigured_settings(hass, updates, expected):
    live = runtime(hass, default_target=22.5, contracted_kva=3.45, power_factor=1)
    live.settings.target = 21
    live.settings.contracted_kva = 5.75
    # HA replaces entry.data before requesting the old runtime's final save.
    live.entry.data = {**live.entry.data, **updates}
    new = AdaptiveComfortRuntime(hass, live.entry)
    new._restore(live._persist())
    s = new.settings
    assert (s.target, s.contracted_kva, s.power_factor) == expected
    assert s.limit_w == pytest.approx(expected[1] * 1000 * expected[2])
    s.target = 24
    again = AdaptiveComfortRuntime(hass, live.entry)
    again._restore(new._persist())
    assert again.settings.target == 24


async def test_legacy_settings_keep_live_tuning_and_use_configured_power_factor(hass):
    rt = runtime(hass, power_factor=0.85)
    rt._restore({"settings": {"target": 20, "contracted_kva": 4.6, "power_factor": 1}})
    assert (rt.settings.target, rt.settings.contracted_kva, rt.settings.power_factor) == (
        20,
        4.6,
        0.85,
    )


async def test_shutdown_curves_follow_room_and_ambient_inputs(hass):
    from tests.test_shutdown_fit import collect

    entry = runtime(hass).entry
    entry.subentries["other"] = SimpleNamespace(
        title="Other",
        subentry_type="zone",
        data={"climate_entities": ["climate.other"], "room_areas": [14]},
    )
    live = AdaptiveComfortRuntime(hass, entry)
    for zone in live.zones.values():
        zone.model.shutdowns[True] = collect(2)
    entry.subentries["other"].data["temp_sensor"] = "sensor.replaced"
    entry.data["grid_power_entity"] = "sensor.new_grid"
    saved = live._persist()
    same_room = AdaptiveComfortRuntime(hass, entry)
    same_room._restore(saved)
    assert same_room._persist()["shutdowns"] == {"room": saved["shutdowns"]["room"]}
    # Outdoor temperatures enter every curve, so a new outdoor probe invalidates all.
    entry.data["outdoor_temp_entity"] = "sensor.new_probe"
    changed = AdaptiveComfortRuntime(hass, entry)
    changed._restore(same_room._persist())
    assert "shutdowns" not in changed._persist()


@pytest.mark.parametrize("restore", [0.6, 0.9, None])
async def test_restore_shedding_preserves_start_and_reinstates_hysteresis(hass, restore):
    rt = runtime(hass)
    rt._restore({"settings": {"shed_start_pct": 0.6, "shed_restore_pct": restore}})
    assert rt.settings.shed_start_pct == 0.6
    assert rt.settings.shed_restore_pct == pytest.approx(0.59)


@pytest.mark.parametrize("baseline", [None, "x", float("nan"), 999])
async def test_corrupt_configured_baseline_keeps_the_live_target(hass, baseline):
    rt = runtime(hass, default_target=22.0)
    rt.settings.target = 20.5
    saved = rt._persist()
    saved["configured_settings"]["target"] = baseline
    again = AdaptiveComfortRuntime(hass, rt.entry)
    again._restore(saved)
    assert again.settings.target == 20.5
