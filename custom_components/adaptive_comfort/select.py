"""Whether validated predictions may influence control, and each room's night noise."""

from __future__ import annotations

from typing import ClassVar

from homeassistant.components.select import SelectEntity
from homeassistant.config_entries import ConfigEntry
from homeassistant.core import HomeAssistant
from homeassistant.helpers.entity import EntityCategory
from homeassistant.helpers.entity_platform import AddConfigEntryEntitiesCallback

from .const import DOMAIN
from .coordinator import AdaptiveComfortRuntime
from .core.types import NIGHT_NORMAL, NIGHT_OPTIONS, PredictiveMode
from .entity import AdaptiveComfortEntity, AdaptiveComfortZoneEntity
from .intent import UserIntent


async def async_setup_entry(
    hass: HomeAssistant, entry: ConfigEntry, async_add_entities: AddConfigEntryEntitiesCallback
) -> None:
    runtime: AdaptiveComfortRuntime = hass.data[DOMAIN][entry.entry_id]
    async_add_entities([PredictiveControl(runtime)])
    for zone in runtime.zones.values():
        async_add_entities([ZoneNightNoise(runtime, zone)], config_subentry_id=zone.config.zone_id)


class PredictiveControl(AdaptiveComfortEntity, SelectEntity):
    _attr_translation_key = "predictive_control"
    _attr_entity_category = EntityCategory.CONFIG
    _attr_options: ClassVar[list[str]] = [mode.value for mode in PredictiveMode]

    def __init__(self, runtime: AdaptiveComfortRuntime) -> None:
        super().__init__(runtime, "predictive_control")

    @property
    def current_option(self) -> str:
        return self.runtime.settings.predictive_control

    async def async_select_option(self, option: str) -> None:
        await self.runtime.async_set_predictive_control(option)


class ZoneNightNoise(AdaptiveComfortZoneEntity, SelectEntity):
    """How quiet this room's heads stay between 22:00 and 08:00."""

    _attr_translation_key = "night_noise"
    _attr_entity_category = EntityCategory.CONFIG
    _attr_options: ClassVar[list[str]] = list(NIGHT_OPTIONS)

    def __init__(self, runtime: AdaptiveComfortRuntime, zone) -> None:
        super().__init__(runtime, zone, "night_noise")

    @property
    def current_option(self) -> str:
        return self.runtime.settings.zone_night_noise.get(self.zone.config.zone_id, NIGHT_NORMAL)

    async def async_select_option(self, option: str) -> None:
        zid = self.zone.config.zone_id
        await self.runtime.async_apply_intent(
            UserIntent(edit=lambda s: s.zone_night_noise.__setitem__(zid, option))
        )
