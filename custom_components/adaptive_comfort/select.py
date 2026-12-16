"""Owner approval ceiling for evidence-gated predictive control."""

from __future__ import annotations

from typing import ClassVar

from homeassistant.components.select import SelectEntity
from homeassistant.config_entries import ConfigEntry
from homeassistant.core import HomeAssistant
from homeassistant.helpers.entity import EntityCategory
from homeassistant.helpers.entity_platform import AddConfigEntryEntitiesCallback

from .const import DOMAIN
from .coordinator import AdaptiveComfortRuntime
from .core.planning import Stage
from .entity import AdaptiveComfortEntity


async def async_setup_entry(
    hass: HomeAssistant, entry: ConfigEntry, async_add_entities: AddConfigEntryEntitiesCallback
) -> None:
    async_add_entities([PredictiveControl(hass.data[DOMAIN][entry.entry_id])])


class PredictiveControl(AdaptiveComfortEntity, SelectEntity):
    _attr_translation_key = "predictive_control"
    _attr_entity_category = EntityCategory.CONFIG
    _attr_options: ClassVar[list[str]] = ["shadow", *Stage]

    def __init__(self, runtime: AdaptiveComfortRuntime) -> None:
        super().__init__(runtime, "predictive_control")

    @property
    def current_option(self) -> str:
        return self.runtime.settings.predictive_control

    async def async_select_option(self, option: str) -> None:
        if option not in self._attr_options:
            raise ValueError(f"Unknown predictive control level: {option}")
        await self.runtime.async_set_predictive_control(option)
