"""The house-wide climate entity."""

from __future__ import annotations

from typing import Any, ClassVar

from homeassistant.components.climate import (
    ATTR_HVAC_MODE,
    ClimateEntity,
    ClimateEntityFeature,
    HVACAction,
    HVACMode,
)
from homeassistant.config_entries import ConfigEntry
from homeassistant.const import ATTR_TEMPERATURE, UnitOfTemperature
from homeassistant.core import HomeAssistant
from homeassistant.helpers.entity_platform import AddConfigEntryEntitiesCallback

from .const import DOMAIN
from .coordinator import AdaptiveComfortRuntime
from .core.heads import HeadObservation, house_action, selection_conflict
from .core.types import (
    MODE_AUTO,
    MODE_COOL,
    MODE_HEAT,
    MODE_OFF,
    PRESET_AWAY,
    PRESET_BOOST,
    PRESET_ECO,
    PRESET_MANUAL,
    PRESET_NONE,
)
from .entity import AdaptiveComfortEntity
from .intent import UserIntent

HVAC_TO_CORE = {
    HVACMode.OFF: MODE_OFF,
    HVACMode.HEAT: MODE_HEAT,
    HVACMode.COOL: MODE_COOL,
    HVACMode.AUTO: MODE_AUTO,
}
CORE_TO_HVAC = {v: k for k, v in HVAC_TO_CORE.items()}
OBSERVED_TO_ACTION = {
    "heating": HVACAction.HEATING,
    "cooling": HVACAction.COOLING,
    "fan": HVACAction.FAN,
    "idle": HVACAction.IDLE,
    "off": HVACAction.OFF,
}


async def async_setup_entry(
    hass: HomeAssistant,
    entry: ConfigEntry,
    async_add_entities: AddConfigEntryEntitiesCallback,
) -> None:
    runtime: AdaptiveComfortRuntime = hass.data[DOMAIN][entry.entry_id]
    async_add_entities([AdaptiveComfortClimate(runtime)])


class AdaptiveComfortClimate(AdaptiveComfortEntity, ClimateEntity):
    _attr_name = None  # take the device name
    _attr_translation_key = "house_climate"
    _attr_temperature_unit = UnitOfTemperature.CELSIUS
    _attr_hvac_modes: ClassVar[list[HVACMode]] = [
        HVACMode.OFF,
        HVACMode.HEAT,
        HVACMode.COOL,
        HVACMode.AUTO,
    ]
    _attr_preset_modes: ClassVar[list[str]] = [
        PRESET_NONE,
        PRESET_ECO,
        PRESET_AWAY,
        PRESET_BOOST,
        PRESET_MANUAL,
    ]
    _attr_supported_features = (
        ClimateEntityFeature.TARGET_TEMPERATURE
        | ClimateEntityFeature.PRESET_MODE
        | ClimateEntityFeature.TURN_OFF
        | ClimateEntityFeature.TURN_ON
    )
    _attr_min_temp = 16.0
    _attr_max_temp = 28.0
    _attr_target_temperature_step = 0.5

    def __init__(self, runtime: AdaptiveComfortRuntime) -> None:
        super().__init__(runtime, "house_climate")

    @property
    def hvac_mode(self) -> HVACMode:
        return CORE_TO_HVAC.get(self.runtime.settings.hvac_mode, HVACMode.AUTO)

    @property
    def _heads(self) -> list[HeadObservation]:
        return [obs for zone in self.runtime.zones.values() for obs in zone.heads]

    @property
    def hvac_action(self) -> HVACAction | None:
        """What the heads report, not what was requested; None if contradictory."""
        return OBSERVED_TO_ACTION.get(house_action(self._heads))

    @property
    def target_temperature(self) -> float:
        return self.runtime.settings.target

    @property
    def current_temperature(self) -> float | None:
        temps = [z.temp for z in self.runtime.zones.values() if z.temp is not None]
        if not temps:
            return None
        return round(sum(temps) / len(temps), 2)

    @property
    def preset_mode(self) -> str:
        return self.runtime.settings.preset

    @property
    def extra_state_attributes(self) -> dict[str, Any]:
        runtime = self.runtime
        direction = runtime.direction
        return {
            "dominant_mode": runtime.controller_state.mode,
            "mode_source": runtime.mode_source,
            "shedding_active": runtime.shedding_active,
            "effective_preset": runtime.effective_preset,
            "manual_control": runtime.manual_control,
            "house_occupied": runtime.house_occupied,
            "observed_action": house_action(self._heads),
            "selection_conflict": selection_conflict(self._heads),
            "direction_phase": None if direction is None else str(direction.phase),
            "direction_blockers": [] if direction is None else list(direction.blockers),
            "direction_release_ts": None if direction is None else direction.release_ts,
            "intent_revision": runtime.intents.received,
            "applied_revision": runtime.intents.applied,
            "pending_heads": runtime.actuator.pending(),
        }

    async def async_set_temperature(self, **kwargs: Any) -> None:
        """Target and, when given, HVAC mode in one revision (A1)."""
        mode = kwargs.get(ATTR_HVAC_MODE)
        if mode is not None:
            self._valid_mode_or_raise("hvac", mode, self.hvac_modes)
        temp = kwargs.get(ATTR_TEMPERATURE)
        await self.runtime.async_apply_intent(
            UserIntent(
                hvac_mode=None if mode is None else HVAC_TO_CORE[HVACMode(mode)],
                target=None if temp is None else float(temp),
            )
        )

    async def async_set_hvac_mode(self, hvac_mode: HVACMode) -> None:
        await self.runtime.async_apply_intent(UserIntent(hvac_mode=HVAC_TO_CORE[hvac_mode]))

    async def async_set_preset_mode(self, preset_mode: str) -> None:
        await self.runtime.async_apply_intent(UserIntent(preset=preset_mode))

    async def async_turn_off(self) -> None:
        await self.async_set_hvac_mode(HVACMode.OFF)

    async def async_turn_on(self) -> None:
        await self.async_set_hvac_mode(HVACMode.AUTO)
