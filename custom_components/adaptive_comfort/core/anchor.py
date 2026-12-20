"""Prefer-continuous: the one head kept loaded when the pack has drained."""

from __future__ import annotations

from collections.abc import Collection

from . import comfort
from .band_edges import _overcorrected
from .free_ride import _mixing_free_rider
from .quiet_night import _quiet_night_active
from .types import (
    MODE_COOL,
    MODE_HEAT,
    PRESET_MANUAL,
    ControllerState,
    HouseSnapshot,
    ZoneSnapshot,
)


def _all_zones_satisfied(zones: list[ZoneSnapshot], centers: dict[str, float], mode: str) -> bool:
    """True when every enabled zone with a reading is at/past its own centre."""
    for zone in zones:
        if zone.temp is None or not zone.enabled:
            continue
        center = centers.get(zone.zone_id)
        if center is None:
            continue
        if mode == MODE_COOL and zone.temp > center:
            return False
        if mode == MODE_HEAT and zone.temp < center:
            return False
    return True


def _house_overserve_margin_k(
    zones: list[ZoneSnapshot], bands: dict[str, tuple[float, float]], mode: str
) -> float | None:
    """Head-count-weighted predicted drift past the tightest band edge (K, >0
    means the house is trending past comfort, i.e. the anchor is over-serving).
    """
    weighted = [
        (z.pred_60m, z.n_rooms)
        for z in zones
        if z.enabled and z.pred_60m is not None and comfort.forecast_trusted(z)
    ]
    total_w = sum(w for _v, w in weighted)
    if not weighted or total_w <= 0 or not bands:
        return None
    avg_pred = sum(v * w for v, w in weighted) / total_w
    if mode == MODE_COOL:
        return min(lo for lo, _hi in bands.values()) - avg_pred
    if mode == MODE_HEAT:
        return avg_pred - max(hi for _lo, hi in bands.values())
    return None


def _anchor_should_release(
    state: ControllerState,
    zones: list[ZoneSnapshot],
    centers: dict[str, float],
    bands: dict[str, tuple[float, float]],
    mode: str,
    want_on: dict[str, bool],
    now: float,
) -> tuple[bool, float | None]:
    anchor = next((z for z in zones if z.zone_id == state.anchor_zone), None)
    if anchor is None:
        return True, None
    lo, hi = bands.get(state.anchor_zone, (None, None))
    if lo is not None and hi is not None and _overcorrected(anchor, lo, hi, mode):
        return True, None
    margin = _house_overserve_margin_k(zones, bands, mode)
    # Handoff: another zone is (or will be) conditioning and house mixing
    # already covers this zone's standing load — residual park on the
    # anchor would add compressor load for free. Prefer_continuous only
    # needs *someone* loaded; shift the working head to the demand zone.
    sibs = sorted(
        {
            z.zone_id
            for z in zones
            if z.zone_id != state.anchor_zone and (want_on.get(z.zone_id) or z.is_on)
        }
    )
    if (
        sibs
        and lo is not None
        and hi is not None
        and _mixing_free_rider(anchor, mode, state, sibs, lo, hi, now)
    ):
        return True, margin
    if not _all_zones_satisfied(zones, centers, mode):
        return False, margin
    return (margin is not None and margin > 0.0), margin


def _select_anchor(
    zones: list[ZoneSnapshot],
    mode: str,
    shed: dict,
    quiet_ids: set[str] | None = None,
) -> str | None:
    """Elect the anchor from already-loaded heads: best load coverage with
    least excess, tie-broken by head count (mirrored zones commit every head)
    then mixing centrality. Never recruits an idle zone just to be the anchor.
    Quiet-night sleep rooms lose to any other already-on candidate.
    """
    candidates = [
        z
        for z in zones
        if z.is_on
        and z.enabled
        and z.zone_id not in shed
        and (z.head_mode == mode or z.head_mode is None)
    ]
    if quiet_ids:
        preferred = [z for z in candidates if z.zone_id not in quiet_ids]
        if preferred:
            candidates = preferred
    if not candidates:
        return None
    total_load = sum(z.standing_load_w or 0.0 for z in zones if z.enabled)

    def score(z: ZoneSnapshot) -> tuple:
        coverage = (z.park_extraction_w or 0.0) * z.n_rooms
        covers = coverage >= total_load
        return (
            0 if covers else 1,
            (coverage - total_load) if covers else -coverage,
            -z.n_rooms,
            -(z.mixing_coupling_w_per_k or 0.0),
        )

    return min(candidates, key=score).zone_id


def _update_anchor(
    state: ControllerState,
    snap: HouseSnapshot,
    zones: list[ZoneSnapshot],
    mode: str,
    centers: dict[str, float],
    bands: dict[str, tuple[float, float]],
    want_on: dict[str, bool],
) -> float | None:
    """prefer_continuous: keep already-on heads loaded (demand or park).

    Elects one already-on head as the N=1 leftover when the pack has
    drained. N≥2 stay-loaded is ``pack_ids`` (every in-band coil), not
    this single leftover. Does *not* force demand setpoints — parking is
    allowed. Releases when overserving, overcorrected, or when a
    *demand* sibling's conditioning already covers the leftover via
    mixing (handoff). Pack members are not peeled because mix could
    carry them.

    Returns the current over-serve margin (K) for diagnostics, or None.
    """
    s = snap.settings
    eligible = (
        s.prefer_continuous
        and s.park_learning
        and s.multisplit
        and s.preset != PRESET_MANUAL
        and mode in (MODE_HEAT, MODE_COOL)
    )
    if not eligible:
        state.anchor_zone = None
        state.anchor_since = 0.0
        return None
    zone_ids = {z.zone_id for z in zones}
    if state.anchor_zone is not None and state.anchor_zone not in zone_ids:
        state.anchor_zone = None
        state.anchor_since = 0.0
    if state.anchor_zone is not None:
        should_release, margin = _anchor_should_release(
            state, zones, centers, bands, mode, want_on, snap.now_ts
        )
        if should_release:
            state.anchor_zone = None
            state.anchor_since = 0.0
            return None
        return margin
    candidate = _select_anchor(
        zones,
        mode,
        state.shed,
        {z.zone_id for z in zones if _quiet_night_active(s, z.zone_id, snap.local_hour, mode)},
    )
    if candidate is not None:
        state.anchor_zone = candidate
        state.anchor_since = snap.now_ts
    return None


def _anchor_active(
    state: ControllerState,
    s,
    mode: str,
    zid: str,
    pack_ids: Collection[str] | None = None,
) -> bool:
    """True while prefer_continuous should keep this head loaded.

    The elected leftover (`anchor_zone`) covers N=1. Pack members
    (`pack_ids`) stay loaded together so continuous does not collapse
    to a single cold coil.
    """
    if (
        not s.prefer_continuous
        or not s.park_learning
        or not s.multisplit
        or s.preset == PRESET_MANUAL
        or mode not in (MODE_HEAT, MODE_COOL)
        or zid in state.shed
    ):
        return False
    if state.anchor_zone == zid:
        return True
    return bool(pack_ids) and zid in pack_ids
