"""Configuration numbers for house tunables and per-zone comfort offsets."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from homeassistant.components.number import NumberEntity, NumberEntityDescription, NumberMode
from homeassistant.config_entries import ConfigEntry
from homeassistant.const import UnitOfPower, UnitOfTemperature
from homeassistant.core import HomeAssistant
from homeassistant.helpers.entity import EntityCategory
from homeassistant.helpers.entity_platform import AddConfigEntryEntitiesCallback

from .checkpoint import shed_restore_limit
from .const import DOMAIN
from .coordinator import AdaptiveComfortRuntime
from .core.types import Settings
from .entity import AdaptiveComfortEntity, AdaptiveComfortZoneEntity
from .intent import UserIntent


@dataclass(frozen=True, kw_only=True)
class SettingNumberDescription(NumberEntityDescription):
    get_fn: Callable[[Settings], float] = None
    set_fn: Callable[[Settings, float], None] = None


def _set_shed_start(settings: Settings, value: float) -> None:
    settings.shed_start_pct = value / 100
    settings.shed_restore_pct = min(settings.shed_restore_pct, shed_restore_limit(settings))


def _set_shed_restore(settings: Settings, value: float) -> None:
    # A queued edit may have passed HA validation before start changed.
    settings.shed_restore_pct = min(value / 100, shed_restore_limit(settings))


HOUSE_NUMBERS: tuple[SettingNumberDescription, ...] = (
    SettingNumberDescription(
        key="band",
        translation_key="band",
        native_min_value=0.3,
        native_max_value=3.0,
        native_step=0.1,
        native_unit_of_measurement="K",
        mode=NumberMode.BOX,
        entity_category=EntityCategory.CONFIG,
        get_fn=lambda s: s.band_k,
        set_fn=lambda s, v: setattr(s, "band_k", v),
    ),
    SettingNumberDescription(
        key="min_on",
        translation_key="min_on",
        native_min_value=5,
        native_max_value=60,
        native_step=1,
        native_unit_of_measurement="min",
        mode=NumberMode.BOX,
        entity_category=EntityCategory.CONFIG,
        get_fn=lambda s: s.min_on_min,
        set_fn=lambda s, v: setattr(s, "min_on_min", v),
    ),
    SettingNumberDescription(
        key="min_off",
        translation_key="min_off",
        native_min_value=3,
        native_max_value=60,
        native_step=1,
        native_unit_of_measurement="min",
        mode=NumberMode.BOX,
        entity_category=EntityCategory.CONFIG,
        get_fn=lambda s: s.min_off_min,
        set_fn=lambda s, v: setattr(s, "min_off_min", v),
    ),
    SettingNumberDescription(
        key="contracted_kva",
        translation_key="contracted_kva",
        native_min_value=1.15,
        native_max_value=41.4,
        native_step=0.05,
        native_unit_of_measurement="kVA",
        mode=NumberMode.BOX,
        entity_category=EntityCategory.CONFIG,
        get_fn=lambda s: s.contracted_kva,
        set_fn=lambda s, v: setattr(s, "contracted_kva", v),
    ),
    SettingNumberDescription(
        key="shed_start",
        translation_key="shed_start",
        native_min_value=50,
        native_max_value=100,
        native_step=1,
        native_unit_of_measurement="%",
        mode=NumberMode.BOX,
        entity_category=EntityCategory.CONFIG,
        get_fn=lambda s: s.shed_start_pct * 100.0,
        set_fn=_set_shed_start,
    ),
    SettingNumberDescription(
        key="shed_restore",
        translation_key="shed_restore",
        native_min_value=30,
        native_max_value=95,
        native_step=1,
        native_unit_of_measurement="%",
        mode=NumberMode.BOX,
        entity_category=EntityCategory.CONFIG,
        get_fn=lambda s: s.shed_restore_pct * 100.0,
        set_fn=_set_shed_restore,
    ),
    SettingNumberDescription(
        key="weather_band",
        translation_key="weather_band",
        native_min_value=0,
        native_max_value=2,
        native_step=0.1,
        native_unit_of_measurement="K",
        mode=NumberMode.BOX,
        entity_category=EntityCategory.CONFIG,
        get_fn=lambda s: s.weather_band_k,
        set_fn=lambda s, v: setattr(s, "weather_band_k", v),
    ),
    SettingNumberDescription(
        key="vacant_allowance",
        translation_key="vacant_allowance",
        native_min_value=0,
        native_max_value=3,
        native_step=0.25,
        native_unit_of_measurement="K",
        mode=NumberMode.BOX,
        entity_category=EntityCategory.CONFIG,
        get_fn=lambda s: s.vacant_allowance_k,
        set_fn=lambda s, v: setattr(s, "vacant_allowance_k", v),
    ),
    SettingNumberDescription(
        key="fan_floor_per_head",
        translation_key="fan_floor_per_head",
        native_min_value=20,
        native_max_value=120,
        native_step=5,
        native_unit_of_measurement=UnitOfPower.WATT,
        mode=NumberMode.BOX,
        entity_category=EntityCategory.CONFIG,
        get_fn=lambda s: s.fan_floor_per_head_w,
        set_fn=lambda s, v: setattr(s, "fan_floor_per_head_w", v),
    ),
    SettingNumberDescription(
        key="min_heat_draw",
        translation_key="min_heat_draw",
        native_min_value=0,
        native_max_value=3000,
        native_step=10,
        native_unit_of_measurement=UnitOfPower.WATT,
        mode=NumberMode.BOX,
        entity_category=EntityCategory.CONFIG,
        get_fn=lambda s: s.min_heat_draw_w,
        set_fn=lambda s, v: setattr(s, "min_heat_draw_w", v),
    ),
    SettingNumberDescription(
        key="min_cool_draw",
        translation_key="min_cool_draw",
        native_min_value=0,
        native_max_value=3000,
        native_step=10,
        native_unit_of_measurement=UnitOfPower.WATT,
        mode=NumberMode.BOX,
        entity_category=EntityCategory.CONFIG,
        get_fn=lambda s: s.min_cool_draw_w,
        set_fn=lambda s, v: setattr(s, "min_cool_draw_w", v),
    ),
    SettingNumberDescription(
        key="min_cool_draw_mild",
        translation_key="min_cool_draw_mild",
        native_min_value=0,
        native_max_value=3000,
        native_step=10,
        native_unit_of_measurement=UnitOfPower.WATT,
        mode=NumberMode.BOX,
        entity_category=EntityCategory.CONFIG,
        get_fn=lambda s: s.min_cool_draw_mild_w,
        set_fn=lambda s, v: setattr(s, "min_cool_draw_mild_w", v),
    ),
    SettingNumberDescription(
        key="cool_mild_outdoor",
        translation_key="cool_mild_outdoor",
        native_min_value=0,
        native_max_value=40,
        native_step=0.5,
        native_unit_of_measurement=UnitOfTemperature.CELSIUS,
        mode=NumberMode.BOX,
        entity_category=EntityCategory.CONFIG,
        get_fn=lambda s: s.cool_mild_outdoor_c,
        set_fn=lambda s, v: setattr(s, "cool_mild_outdoor_c", v),
    ),
)


async def async_setup_entry(
    hass: HomeAssistant,
    entry: ConfigEntry,
    async_add_entities: AddConfigEntryEntitiesCallback,
) -> None:
    runtime: AdaptiveComfortRuntime = hass.data[DOMAIN][entry.entry_id]
    async_add_entities(HouseNumber(runtime, description) for description in HOUSE_NUMBERS)
    for zone in runtime.zones.values():
        async_add_entities(
            [ZoneOffsetNumber(runtime, zone)], config_subentry_id=zone.config.zone_id
        )


class HouseNumber(AdaptiveComfortEntity, NumberEntity):
    entity_description: SettingNumberDescription

    def __init__(
        self, runtime: AdaptiveComfortRuntime, description: SettingNumberDescription
    ) -> None:
        super().__init__(runtime, description.key)
        self.entity_description = description

    @property
    def native_max_value(self) -> float:
        if self.entity_description.key == "shed_restore":
            return round(shed_restore_limit(self.runtime.settings) * 100, 8)
        return super().native_max_value

    @property
    def native_value(self) -> float:
        return self.entity_description.get_fn(self.runtime.settings)

    async def async_set_native_value(self, value: float) -> None:
        set_fn = self.entity_description.set_fn
        await self.runtime.async_apply_intent(UserIntent(edit=lambda s: set_fn(s, value)))


class ZoneOffsetNumber(AdaptiveComfortZoneEntity, NumberEntity):
    _attr_translation_key = "comfort_offset"
    _attr_native_min_value = -3.0
    _attr_native_max_value = 3.0
    _attr_native_step = 0.5
    _attr_native_unit_of_measurement = "K"
    _attr_mode = NumberMode.BOX
    _attr_entity_category = EntityCategory.CONFIG

    def __init__(self, runtime: AdaptiveComfortRuntime, zone) -> None:
        super().__init__(runtime, zone, "comfort_offset")

    @property
    def native_value(self) -> float:
        return self.runtime.settings.zone_offsets.get(self.zone.config.zone_id, 0.0)

    async def async_set_native_value(self, value: float) -> None:
        zid = self.zone.config.zone_id

        def edit(settings: Settings) -> None:
            settings.zone_offsets[zid] = value

        await self.runtime.async_apply_intent(UserIntent(edit=edit))
