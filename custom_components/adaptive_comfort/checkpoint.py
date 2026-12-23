"""Validate the HA checkpoint envelope before subsystem-specific migrations."""

from __future__ import annotations

import hashlib
import json
import logging
import math
from collections.abc import Callable, Mapping
from dataclasses import fields
from typing import Any

from . import const
from .core.numeric import is_finite
from .core.planning import Stage
from .core.types import (
    MODE_AUTO,
    MODE_COOL,
    MODE_HEAT,
    MODE_OFF,
    NIGHT_NORMAL,
    NIGHT_OPTIONS,
    NIGHT_QUIETER,
    PRESET_AWAY,
    PRESET_BOOST,
    PRESET_ECO,
    PRESET_MANUAL,
    PRESET_NONE,
    ControllerState,
    PredictiveMode,
    Settings,
)

_LOGGER = logging.getLogger(__name__)
# Stored fractions are normalized, even when the number entity displays percent.
_RANGES = {
    "target": (16, 28),
    "band_k": (0.3, 3),
    "min_on_min": (5, 60),
    "min_off_min": (3, 60),
    "contracted_kva": (1.15, 41.4),
    "shed_start_pct": (0.5, 1),
    "shed_restore_pct": (0.3, 0.95),
    "weather_band_k": (0, 2),
    "fan_floor_per_head_w": (20, 120),
    "min_heat_draw_w": (0, 3000),
    "min_cool_draw_w": (0, 3000),
    "min_cool_draw_mild_w": (0, 3000),
    "cool_mild_outdoor_c": (0, 40),
    "vacant_allowance_k": (0, 3),
}
_PRESETS = (PRESET_NONE, PRESET_AWAY, PRESET_BOOST, PRESET_ECO, PRESET_MANUAL)


def mapping(value: Any) -> Mapping:
    return value if isinstance(value, Mapping) else {}


def bounded(value: Any, low: float, high: float) -> float | None:
    if isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (ValueError, TypeError, OverflowError):
        return None
    return number if low <= number <= high else None


def settings_dict(settings: Settings) -> dict:
    # Topology belongs to the config entry, never to a user-override snapshot.
    data = {f.name: getattr(settings, f.name) for f in fields(settings) if f.name != "multisplit"}
    # What an earlier release reads after a downgrade.
    noise = settings.zone_night_noise.items()
    data["zone_quiet_night"] = {zid: option != NIGHT_NORMAL for zid, option in noise}
    data["adaptive_blend"] = 0.3 if settings.weather_band_k > 0.0 else 0.0
    return data


def shed_restore_limit(settings: Settings) -> float:
    """Keep one percentage point of hysteresis below the owner's start threshold."""
    return min(_RANGES["shed_restore_pct"][1], round(settings.shed_start_pct - 0.01, 10))


def restore_settings(settings: Settings, data: Any, configured_settings: Any = None) -> None:
    values = mapping(data)
    configured = mapping(configured_settings)
    # Only the former highest limit already allowed every capability. Never
    # broaden partial approvals or infer consent from a missing/corrupt field.
    previous = values.get("predictive_control")
    settings.predictive_control = (
        PredictiveMode.AUTOMATIC
        if previous in (PredictiveMode.AUTOMATIC, Stage.EFFICIENCY_TIMING)
        else PredictiveMode.SHADOW
    )
    for name, old in settings_dict(settings).items():
        # Power factor only exists in the entry. Target and kVA also have
        # live controls. Preserve those edits on unchanged or legacy entries.
        if name == "power_factor" or name not in values:
            continue
        if name in ("target", "contracted_kva"):
            # A corrupt baseline is no evidence that the entry was edited.
            baseline = bounded(configured.get(name), *_RANGES[name])
            if baseline is not None and baseline != old:
                continue
        value = values[name]
        if name in _RANGES:
            number = bounded(value, *_RANGES[name])
            if number is not None:
                setattr(settings, name, number)
        elif isinstance(old, bool) and isinstance(value, bool):
            setattr(settings, name, value)
        elif name == "hvac_mode" and value in (MODE_AUTO, MODE_HEAT, MODE_COOL, MODE_OFF):
            settings.hvac_mode = value
        elif name == "preset" and value in _PRESETS:
            settings.preset = value
        elif name == "zone_offsets":
            settings.zone_offsets = {
                k: v
                for k, item in mapping(value).items()
                if (v := bounded(item, -3, 3)) is not None
            }
        elif name == "zone_enabled":
            settings.zone_enabled = {k: v for k, v in mapping(value).items() if isinstance(v, bool)}
        elif name == "zone_night_noise":
            settings.zone_night_noise = {
                k: v for k, v in mapping(value).items() if v in NIGHT_OPTIONS
            }
    if "zone_night_noise" not in values:  # releases before it had an on/off quiet night
        old = mapping(values.get("zone_quiet_night"))
        settings.zone_night_noise = {k: NIGHT_QUIETER for k, v in old.items() if v is True}
    if values.get("adaptive_blend") == 0 and "weather_band_k" not in values:
        settings.weather_band_k = 0.0  # earlier releases switched weather adaptation off here
    settings.shed_restore_pct = min(settings.shed_restore_pct, shed_restore_limit(settings))


def _tree_finite(value: Any) -> bool:
    """No float anywhere in a decoded JSON tree is NaN or inf."""
    if isinstance(value, Mapping):
        return all(_tree_finite(v) for v in value.values())
    if isinstance(value, (tuple, list)):
        return all(_tree_finite(v) for v in value)
    return not isinstance(value, float) or is_finite(value)


def section[T](data: Mapping, name: str, reader: Callable[[dict], T], default: T) -> T:
    """Isolate a malformed optional component without resetting its neighbours."""
    if name not in data:
        return default
    raw = data[name]
    if isinstance(raw, dict) and _tree_finite(raw):
        try:
            return reader(raw)
        except (TypeError, ValueError, IndexError, KeyError, AttributeError, OverflowError):
            pass
    _LOGGER.warning("Ignoring invalid adaptive comfort checkpoint section %s", name)
    return default


def controller_state(data: Any, now: float) -> ControllerState:
    """Salvage independent guards even if an adaptation field cannot be decoded."""
    raw = mapping(data)
    state = section({"controller": raw}, "controller", ControllerState.from_dict, None)
    if state is None:
        state = ControllerState()
        for zid, on in mapping(raw.get("zone_on")).items():
            if isinstance(on, bool):
                state.zone(zid).on = on
    # A clock jump may extend a lock by at most its configured duration.
    for room in state.zones.values():
        room.since = None
    for zid, value in mapping(raw.get("zone_since")).items():
        since = bounded(value, 0, math.inf)
        if since is not None and math.isfinite(since):
            state.zone(zid).since = min(now, since)
    state.plant_compress_since = bounded(raw.get("plant_compress_since"), 0, now) or 0
    return state


def _digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def fingerprints(entry, zones, rooms) -> dict[str, str]:
    """Hash normalized SI mapping and physical geometry, never display labels."""
    result = {}
    for key, zone in zones.items():
        cfg = zone.config
        physical_rooms = sorted((h, r.volume_m3) for h, r in zip(cfg.heads, cfg.rooms, strict=True))
        result[key] = _digest(
            (
                "room-C-m3-v1",
                physical_rooms,
                cfg.sensed_room.volume_m3,
                cfg.temp_sensor,
                cfg.humidity_sensor,
                cfg.door_sensor,
                sorted(cfg.indoor_fan_entities),
                sorted(cfg.outdoor_exhaust_fan_entities),
            )
        )
    result["ambient"] = _digest(
        (
            "ambient-C-v1",
            entry.data.get(const.CONF_OUTDOOR_TEMP),
            entry.data.get(const.CONF_WEATHER),
            sorted((r.temp_sensor or "", r.volume_m3, r.room_type) for r in rooms),
        )
    )
    result["meter"] = meter_fingerprint(entry.data)
    return result


def meter_fingerprint(data: Mapping) -> str:
    """Identity of the composed electrical chain (grid, battery, loads, counters)."""
    return _digest(
        (
            "meter-W-Wh-v1",
            data.get(const.CONF_GRID_POWER),
            data.get(const.CONF_BATTERY_POWER),
            data.get(const.CONF_BATTERY_POSITIVE_DISCHARGING, True),
            sorted(data.get(const.CONF_KNOWN_LOADS) or ()),
            sorted(data.get(const.CONF_CONSUMPTION) or ()),
            data.get(const.CONF_ENERGY_MERGE),
        )
    )


def compatible(data: dict, current: dict[str, str]) -> dict:
    """Keep legacy readers and drop only evidence tied to replaced sources."""
    old = mapping(data.get("fingerprints"))
    if not old or old == current:
        return data
    changed = {key for key in old.keys() | current.keys() if old.get(key) != current.get(key)}
    clean = dict(data)
    clean.pop("daily", None)
    clean.pop("strategy", None)
    clean.pop("exchange", None)
    for section_name in ("zones", "shutdowns"):
        if section_name in data:
            clean[section_name] = {
                key: value
                for key, value in mapping(data[section_name]).items()
                if key not in changed
            }
    if "ambient" in changed:
        # Every shutdown curve contains outdoor regressors, but no meter readings.
        for key in ("outdoor_diurnal", "t_rm", "ambient", "shutdowns"):
            clean.pop(key, None)
    if "meter" in changed:
        for key in ("baseline", "draws", "energy", "starts", "electrical"):
            clean.pop(key, None)
    for key in ("predictor_scorer", "model", "assessment", "advice", "qualified_cop"):
        clean.pop(key, None)
    return clean
