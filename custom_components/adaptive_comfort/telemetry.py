"""Optional, passive corroboration from sensors on the configured HA devices."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Iterable
from dataclasses import dataclass

from homeassistant.core import HomeAssistant
from homeassistant.helpers import entity_registry as er

_COIL = "indoor_coil_temperature"
_SHARED = {"compressor_frequency", "compressor_current", "total_ac_power"}


@dataclass(frozen=True)
class Channels:
    coil_by_head: dict[str, str]
    compressor: dict[str, str]
    ambiguous: tuple[str, ...]


def discover_channels(
    heads: Iterable[str],
    lookup: Callable[[str], er.RegistryEntry | None],
    sensors: Callable[[str], Iterable[er.RegistryEntry]],
) -> Channels:
    """Resolve unambiguous semantic keys, never entity names or room labels."""
    devices = defaultdict(set)
    for head in heads:
        entry = lookup(head)
        if entry and entry.device_id:
            devices[entry.device_id].add(head)
    coils = {}
    shared = defaultdict(set)
    ambiguous = set()
    for device, members in devices.items():
        local = set()
        for item in sensors(device):
            if item.disabled or item.domain != "sensor":
                continue
            key = item.translation_key
            if key == _COIL:
                local.add(item.entity_id)
            elif key in _SHARED:
                shared[key].add(item.entity_id)
        if len(local) == len(members) == 1:
            coils[next(iter(members))] = next(iter(local))
        elif local:
            ambiguous.add(_COIL)
    # Repeated reports from mirrors may be aliases of one physical compressor.
    # Never choose by iteration order or count aliases as independent evidence.
    ambiguous.update(key for key, ids in shared.items() if len(ids) != 1)
    compressor = {key: next(iter(ids)) for key, ids in shared.items() if key not in ambiguous}
    return Channels(coils, compressor, tuple(sorted(ambiguous)))


def registered_channels(hass: HomeAssistant, heads: Iterable[str]) -> Channels:
    registry = er.async_get(hass)
    return discover_channels(
        heads, registry.async_get, lambda device: er.async_entries_for_device(registry, device)
    )
