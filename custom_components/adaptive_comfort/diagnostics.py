"""Anonymous diagnostics for one installation, with joins scoped to a single dump."""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

from homeassistant.config_entries import ConfigEntry
from homeassistant.core import HomeAssistant

from . import const
from .coordinator import AdaptiveComfortRuntime

# Opt new config fields into exports deliberately, especially free-form fields.
_CONFIG_KEYS = {
    const.CONF_GRID_POWER,
    const.CONF_BATTERY_POWER,
    const.CONF_BATTERY_POSITIVE_DISCHARGING,
    const.CONF_KNOWN_LOADS,
    const.CONF_CONSUMPTION,
    const.CONF_ENERGY_MERGE,
    const.CONF_OUTDOOR_TEMP,
    const.CONF_WEATHER,
    const.CONF_MULTISPLIT,
    const.CONF_CONTRACTED_KVA,
    const.CONF_POWER_FACTOR,
    const.CONF_DEFAULT_TARGET,
    const.CONF_HEADS,
    const.CONF_AREAS,
    const.CONF_HEIGHT,
    const.CONF_TEMP_SENSOR,
    const.CONF_HUMIDITY_SENSOR,
    const.CONF_DOOR_SENSOR,
    const.CONF_INDOOR_FANS,
    const.CONF_OUTDOOR_EXHAUST_FANS,
    const.CONF_AREA,
    const.CONF_ROOM_TYPE,
}
_OMIT = {
    "latitude",
    "longitude",
    "location_name",
    "time_zone",
    "name",
    "title",
    "friendly_name",
    "device_id",
    "unique_id",
    "area_id",
    "installation",
    "installation_id",
    "serial_number",
    "occupancy_history",
    "presence_history",
    const.CONF_PRESENCE,
    const.CONF_PRESENCE_SENSOR,
}


def _config(data: Mapping) -> dict:
    return {key: value for key, value in data.items() if key in _CONFIG_KEYS}


class _AnonymousDump:
    def __init__(self, entry: ConfigEntry) -> None:
        self.aliases = {entry.entry_id: "hub"}
        for index, (sid, sub) in enumerate(entry.subentries.items(), 1):
            self.aliases[sid] = f"room_{index}"
            if sub.title:
                self.aliases.setdefault(sub.title, self.aliases[sid])
        # Trace keys can include several identifiers. Match each once, including
        # entities discovered at runtime that never appeared in the config.
        known = "|".join(re.escape(key) for key in sorted(self.aliases, key=len, reverse=True))
        self.pattern = re.compile(rf"(?<!\w)(?:[a-z][a-z0-9_]*\.[a-z0-9_]+|{known})(?!\w)")
        self.entities: dict[str, str] = {}

    def _alias(self, match: re.Match[str]) -> str:
        value = match.group()
        if value in self.aliases:
            return self.aliases[value]
        return self.entities.setdefault(value, f"entity_{len(self.entities) + 1}")

    def clean(self, value: Any) -> Any:
        if isinstance(value, Mapping):
            return {self.clean(k): self.clean(v) for k, v in value.items() if k not in _OMIT}
        if isinstance(value, (tuple, list, set, frozenset)):
            return [self.clean(item) for item in value]
        if isinstance(value, str):
            return self.pattern.sub(self._alias, value)
        return value


async def async_get_config_entry_diagnostics(
    hass: HomeAssistant, entry: ConfigEntry
) -> dict[str, Any]:
    runtime: AdaptiveComfortRuntime = hass.data[const.DOMAIN][entry.entry_id]
    return _AnonymousDump(entry).clean(
        {
            "entry_data": _config(entry.data),
            "subentries": {
                sid: {"type": sub.subentry_type, "data": _config(sub.data)}
                for sid, sub in entry.subentries.items()
            },
            "runtime": runtime.diagnostics(),
        }
    )
