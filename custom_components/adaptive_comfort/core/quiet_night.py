"""Quiet night: keep an opted-in bedroom's heads off while other rooms cover."""

from __future__ import annotations

from . import comfort
from .band_edges import _extended_cover_band, _reached_far_edge, _same_mode_override
from .regime import (
    NIGHT_START_H,
    _is_night,
)
from .types import (
    MODE_COOL,
    MODE_HEAT,
    PRESET_AWAY,
    PRESET_BOOST,
    PRESET_ECO,
    HouseSnapshot,
    Settings,
    ZoneSnapshot,
)

# Pre-sleep window: bank a quiet-night zone to the conditioning hold edge
# of the existing band (cool lo / heat hi), then night prefers other zones.
QUIET_NIGHT_BANK_H = 2.0
# Sleeper-only extra half-band while deferred (center fixed). Cover and
# pre-sleep bank keep the tight band; 0.5 K is the missing-coil slack.
QUIET_NIGHT_WIDEN_K = 0.5


def _is_quiet_night_bank_hour(local_hour: float) -> bool:
    start = NIGHT_START_H - QUIET_NIGHT_BANK_H
    return start <= local_hour < NIGHT_START_H


def _quiet_night_opted(s: Settings, zid: str) -> bool:
    if s.preset in (PRESET_ECO, PRESET_AWAY, PRESET_BOOST):
        return False
    return bool(s.zone_quiet_night.get(zid))


def _quiet_night_active(s: Settings, zid: str, local_hour: float, mode: str) -> bool:
    """Night deferral for zones that should not blow on sleepers."""
    return mode in (MODE_HEAT, MODE_COOL) and _is_night(local_hour) and _quiet_night_opted(s, zid)


def _quiet_night_bank_active(s: Settings, zid: str, local_hour: float, mode: str) -> bool:
    """Pre-sleep: this zone may run to bank the conditioning hold edge."""
    return (
        mode in (MODE_HEAT, MODE_COOL)
        and _is_quiet_night_bank_hour(local_hour)
        and _quiet_night_opted(s, zid)
    )


def _quiet_night_condition_hold(s: Settings, zid: str, local_hour: float, mode: str) -> bool:
    """Demand setpoint uses the conditioning hold edge (same band)."""
    return _quiet_night_active(s, zid, local_hour, mode) or _quiet_night_bank_active(
        s, zid, local_hour, mode
    )


def _quiet_night_bank_needed(zone: ZoneSnapshot, lo: float, hi: float, mode: str) -> bool:
    if zone.temp is None or _reached_far_edge(zone, lo, hi, mode):
        return False
    target = comfort.hold_edge_setpoint(mode, lo, hi, conditioning=True)
    if mode == MODE_COOL:
        return zone.temp > target
    if mode == MODE_HEAT:
        return zone.temp < target
    return False


def _quiet_night_cover(
    zones: list[ZoneSnapshot],
    quiet_ids: set[str],
    bands: dict[str, tuple[float, float]],
    mode: str,
    s: Settings,
) -> ZoneSnapshot | None:
    """One non-quiet zone that can carry standing load instead of the sleep room."""
    cands = []
    for z in zones:
        if z.zone_id in quiet_ids or z.temp is None:
            continue
        lo, hi = bands[z.zone_id]
        ext_lo, ext_hi = _extended_cover_band(s, z, lo, hi, mode)
        # Spent cover still belongs in the pack after the sleeper joins.
        if _reached_far_edge(z, ext_lo, ext_hi, mode) and z.temp is not None:
            if mode == MODE_COOL and z.temp < ext_lo:
                continue
            if mode == MODE_HEAT and z.temp > ext_hi:
                continue
        cands.append(z)
    if not cands:
        return None
    return max(cands, key=lambda z: (z.is_on, z.temp or 0.0))


def _quiet_night_wants_cover(zone: ZoneSnapshot, center: float, mode: str) -> bool:
    """In-band room on the conditioning side of center — house load, not pull-down."""
    if zone.temp is None:
        return False
    if mode == MODE_COOL:
        return zone.temp > center
    if mode == MODE_HEAT:
        return zone.temp < center
    return False


def _apply_quiet_night(
    zones: list[ZoneSnapshot],
    demand: list[ZoneSnapshot],
    helpers: list[ZoneSnapshot],
    s: Settings,
    snap: HouseSnapshot,
    mode: str,
    bands: dict[str, tuple[float, float]],
    centers: dict[str, float],
    *,
    energy_save: bool,
) -> tuple[list[ZoneSnapshot], list[ZoneSnapshot], list[str], str | None]:
    """Prefer other zones at night. Sleeper band is slightly wider.

    Cover may run to the extended far edge (vacant-widen slack on the
    conditioning side even if occupied). Quiet rooms stay off that path
    until the cover is spent or OVERRIDE_DELTA_K. Eco/Away skip this.
    """
    if energy_save:
        return demand, helpers, [], None
    quiet_ids = {
        z.zone_id for z in zones if _quiet_night_active(s, z.zone_id, snap.local_hour, mode)
    }
    helpers = [z for z in helpers if z.zone_id not in quiet_ids]
    if not quiet_ids:
        return demand, helpers, [], None
    cover = _quiet_night_cover(zones, quiet_ids, bands, mode, s)
    demand_ids = {z.zone_id for z in demand}
    deferred: list[str] = []
    cover_id = cover.zone_id if cover is not None else None
    cover_spent = False
    if cover is not None:
        lo_c, hi_c = _extended_cover_band(s, cover, *bands[cover.zone_id], mode)
        cover_spent = _reached_far_edge(cover, lo_c, hi_c, mode)
    if cover is not None and not cover_spent:
        kept: list[ZoneSnapshot] = []
        for zone in demand:
            if zone.zone_id not in quiet_ids:
                kept.append(zone)
                continue
            lo_b, hi_b = bands[zone.zone_id]
            if _same_mode_override(zone, lo_b, hi_b, mode):
                kept.append(zone)
                continue
            deferred.append(zone.zone_id)
        demand = kept
        demand_ids = {z.zone_id for z in demand}
        taken = demand_ids | {z.zone_id for z in helpers}
        if cover.zone_id not in taken:
            helpers.append(cover)
        for zone in zones:
            if zone.zone_id not in quiet_ids:
                continue
            if zone.zone_id in demand_ids or zone.zone_id in deferred:
                continue
            if _quiet_night_wants_cover(zone, centers[zone.zone_id], mode):
                deferred.append(zone.zone_id)
    elif cover is not None and cover_spent:
        taken = demand_ids | {z.zone_id for z in helpers}
        if cover.zone_id not in taken and cover.zone_id not in quiet_ids:
            helpers.append(cover)
    return demand, helpers, deferred, cover_id


def _quiet_night_bands(
    zones: list[ZoneSnapshot],
    bands: dict[str, tuple[float, float]],
    s: Settings,
    snap: HouseSnapshot,
    mode: str,
) -> dict[str, tuple[float, float]]:
    """``bands`` with the sleeper's band widened while quiet-night is deferring.

    Extra half-band on both edges, center unchanged. Not applied during
    the pre-sleep bank (that still targets the tight conditioning edge).
    """
    widened = dict(bands)
    extra = QUIET_NIGHT_WIDEN_K
    for zone in zones:
        if _quiet_night_active(s, zone.zone_id, snap.local_hour, mode):
            lo, hi = bands[zone.zone_id]
            widened[zone.zone_id] = comfort.clamp_to_envelope(lo - extra, hi + extra, s)
    return widened
