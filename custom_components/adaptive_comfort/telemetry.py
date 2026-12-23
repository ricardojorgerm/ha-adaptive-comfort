"""Optional, passive corroboration from sensors on the configured HA devices."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Iterable
from dataclasses import dataclass

from homeassistant.const import ATTR_UNIT_OF_MEASUREMENT
from homeassistant.core import HomeAssistant
from homeassistant.helpers import entity_registry as er

from .core.assessment_types import CorroborationKind
from .core.source import (
    MAX_CLOCK_SKEW_S,
    POLICY_HEAD,
    Observation,
    Quality,
    Quantity,
    SourceTracker,
    parse_number,
)
from .readings import read_state, report_ts

_COIL = "indoor_coil_temperature"
_SHARED = {"compressor_frequency", "compressor_current", "total_ac_power"}

# Corroboration compares each 60 s sample with the debounced meter. A report
# older than this may describe the previous compressor state, so it is not
# evidence; silence leaves the channel unknown rather than holding a value.
COMPRESSOR_MAX_AGE_S = 90.0
# Declared units only: an undeclared or foreign unit is not guessed.
_UNITS: dict[CorroborationKind, dict[str, float]] = {
    CorroborationKind.COMPRESSOR_FREQUENCY: {"Hz": 1.0},
    CorroborationKind.COMPRESSOR_CURRENT: {"A": 1.0, "mA": 0.001},
}
_BOUNDS = {
    CorroborationKind.COMPRESSOR_FREQUENCY: 300.0,  # Hz, inverter drive
    CorroborationKind.COMPRESSOR_CURRENT: 80.0,  # A, residential outdoor unit
}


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


def compressor_sources(channels: Channels) -> dict[CorroborationKind, str]:
    """Designated outdoor-unit channels the assessment knows how to check."""
    return {
        kind: entity
        for key, entity in channels.compressor.items()
        if (kind := _kind(key)) in _UNITS
    }


def read_coils(
    hass: HomeAssistant, sources: SourceTracker, channels: Channels, now_ts: float
) -> dict[str, Observation]:
    """Fresh, valid coil temperature per head; anything else is left out."""
    read = {
        head: sources.admit(read_state(hass, entity, Quantity.TEMPERATURE, now_ts), POLICY_HEAD)
        for head, entity in channels.coil_by_head.items()
    }
    return {head: obs for head, obs in read.items() if obs.ok}


def _kind(key: str) -> CorroborationKind | None:
    try:
        return CorroborationKind(key)
    except ValueError:
        return None


def read_compressor(
    hass: HomeAssistant, kind: CorroborationKind, entity_id: str, now_ts: float
) -> float | None:
    """A fresh, unit-checked, in-range reading in canonical units, else ``None``."""
    state = hass.states.get(entity_id)
    if state is None:
        return None
    value, quality = parse_number(state.state)
    scale = _UNITS[kind].get(state.attributes.get(ATTR_UNIT_OF_MEASUREMENT))
    if value is None or quality is not Quality.OK or scale is None:
        return None
    value *= scale
    if not 0.0 <= value <= _BOUNDS[kind]:
        return None
    ts = report_ts(state)
    if ts is None or ts > now_ts + MAX_CLOCK_SKEW_S or now_ts - ts > COMPRESSOR_MAX_AGE_S:
        return None
    return value
