"""House and zone binary sensors for Home Assistant automations."""

from __future__ import annotations

import time

from homeassistant.components.binary_sensor import (
    BinarySensorDeviceClass,
    BinarySensorEntity,
)
from homeassistant.config_entries import ConfigEntry
from homeassistant.core import HomeAssistant
from homeassistant.helpers.entity import EntityCategory
from homeassistant.helpers.entity_platform import AddConfigEntryEntitiesCallback

from .const import DOMAIN
from .coordinator import AdaptiveComfortRuntime
from .entity import AdaptiveComfortEntity, AdaptiveComfortZoneEntity


async def async_setup_entry(
    hass: HomeAssistant,
    entry: ConfigEntry,
    async_add_entities: AddConfigEntryEntitiesCallback,
) -> None:
    runtime: AdaptiveComfortRuntime = hass.data[DOMAIN][entry.entry_id]
    async_add_entities(
        [
            SheddingActiveSensor(runtime),
            EquipmentAlertSensor(runtime),
            LearningAttentionSensor(runtime),
            WindowSuggestionSensor(runtime),
            HouseOccupiedSensor(runtime),
        ]
    )
    for zone in runtime.zones.values():
        async_add_entities(
            [
                ZoneConditioningSensor(runtime, zone),
                ZoneOccupiedSensor(runtime, zone),
                ZoneShedSensor(runtime, zone),
                ZoneWindowSuggestionSensor(runtime, zone),
            ],
            config_subentry_id=zone.config.zone_id,
        )


class SheddingActiveSensor(AdaptiveComfortEntity, BinarySensorEntity):
    _attr_translation_key = "shedding_active"
    _attr_device_class = BinarySensorDeviceClass.PROBLEM

    def __init__(self, runtime: AdaptiveComfortRuntime) -> None:
        super().__init__(runtime, "shedding_active")

    @property
    def is_on(self) -> bool:
        return self.runtime.shedding_active

    @property
    def extra_state_attributes(self) -> dict:
        shed = self.runtime.controller_state.shed
        names = {
            zid: self.runtime.zones[zid].config.name for zid in shed if zid in self.runtime.zones
        }
        return {"shed_zones": list(names.values())}


class EquipmentAlertSensor(AdaptiveComfortEntity, BinarySensorEntity):
    """A current assessment finding, independent of notification delivery."""

    _attr_translation_key = "equipment_alert"
    _attr_device_class = BinarySensorDeviceClass.PROBLEM

    def __init__(self, runtime: AdaptiveComfortRuntime) -> None:
        super().__init__(runtime, "equipment_alert")

    @property
    def is_on(self) -> bool | None:
        return self.runtime.advisory.assessment.status(time.time()).alert_active


class LearningAttentionSensor(AdaptiveComfortEntity, BinarySensorEntity):
    """On while a persistent problem keeps any room's model from learning."""

    _attr_translation_key = "learning_attention"
    _attr_device_class = BinarySensorDeviceClass.PROBLEM

    def __init__(self, runtime: AdaptiveComfortRuntime) -> None:
        super().__init__(runtime, "learning_attention")

    @property
    def is_on(self) -> bool:
        return any(z.learning.attention for z in self.runtime.zones.values())

    @property
    def extra_state_attributes(self) -> dict:
        return {
            z.config.name: {
                "attention": z.learning.attention,
                "fault": z.learning.fault,
                "confidence_withheld": z.learning.report(z.model.fits[z.door_open])[
                    "confidence_withheld"
                ],
            }
            for z in self.runtime.zones.values()
            if z.learning.attention
        }


class HouseOccupiedSensor(AdaptiveComfortEntity, BinarySensorEntity):
    _attr_translation_key = "house_occupied"
    _attr_device_class = BinarySensorDeviceClass.OCCUPANCY
    _attr_entity_category = EntityCategory.DIAGNOSTIC

    def __init__(self, runtime: AdaptiveComfortRuntime) -> None:
        super().__init__(runtime, "house_occupied")

    @property
    def is_on(self) -> bool | None:
        return self.runtime.house_occupied

    @property
    def extra_state_attributes(self) -> dict:
        return {"source": self.runtime.presence_source}


class ZoneOccupiedSensor(AdaptiveComfortZoneEntity, BinarySensorEntity):
    _attr_translation_key = "zone_occupied"
    _attr_device_class = BinarySensorDeviceClass.OCCUPANCY
    _attr_entity_category = EntityCategory.DIAGNOSTIC

    def __init__(self, runtime: AdaptiveComfortRuntime, zone) -> None:
        super().__init__(runtime, zone, "occupied")

    @property
    def is_on(self) -> bool | None:
        return self.zone.occupied


class ZoneConditioningSensor(AdaptiveComfortZoneEntity, BinarySensorEntity):
    _attr_translation_key = "conditioning_active"
    _attr_device_class = BinarySensorDeviceClass.RUNNING

    def __init__(self, runtime: AdaptiveComfortRuntime, zone) -> None:
        super().__init__(runtime, zone, "conditioning_active")

    @property
    def is_on(self) -> bool:
        return self.zone.is_on

    @property
    def extra_state_attributes(self) -> dict:
        return {"head_state": self.zone.head_state}


class ZoneShedSensor(AdaptiveComfortZoneEntity, BinarySensorEntity):
    _attr_translation_key = "zone_shed"
    _attr_device_class = BinarySensorDeviceClass.PROBLEM
    _attr_entity_category = EntityCategory.DIAGNOSTIC

    def __init__(self, runtime: AdaptiveComfortRuntime, zone) -> None:
        super().__init__(runtime, zone, "shed")

    @property
    def is_on(self) -> bool:
        return self.zone.config.zone_id in self.runtime.controller_state.shed


class WindowSuggestionSensor(AdaptiveComfortEntity, BinarySensorEntity):
    """On when opening a window somewhere would beat mechanical conditioning."""

    _attr_translation_key = "window_suggestion"

    def __init__(self, runtime: AdaptiveComfortRuntime) -> None:
        super().__init__(runtime, "window_suggestion")

    @property
    def is_on(self) -> bool:
        return bool(self.runtime.window_suggestions)

    @property
    def extra_state_attributes(self) -> dict:
        names = [
            self.runtime.zones[zid].config.name
            for zid in self.runtime.window_suggestions
            if zid in self.runtime.zones
        ]
        return {"zones": names}


class ZoneWindowSuggestionSensor(AdaptiveComfortZoneEntity, BinarySensorEntity):
    _attr_translation_key = "zone_window_suggestion"

    def __init__(self, runtime: AdaptiveComfortRuntime, zone) -> None:
        super().__init__(runtime, zone, "window_suggestion")

    @property
    def is_on(self) -> bool:
        return self.zone.config.zone_id in self.runtime.window_suggestions
