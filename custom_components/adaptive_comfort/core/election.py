"""Phase 1: comfort bands, confirmed crossings and the house direction."""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping

from . import comfort, plant
from .band_edges import _unintentional_overshoot
from .cop_timing import (
    _apply_cop_widen_bands,
    _clear_cop_widen,
    _outside_base_band_on_widen_side,
    _update_cop_widen,
)
from .head_depth import (
    release_hold,
)
from .plant import GuardLimits
from .quiet_night import _quiet_night_bands
from .tick_context import _Bands, _Context, _enabled_zones
from .types import (
    MODE_AUTO,
    MODE_COOL,
    MODE_HEAT,
    MODE_OFF,
    PRESET_MANUAL,
    ControllerState,
    HouseSnapshot,
    Settings,
    ZoneSnapshot,
)


def resolve_mode_inputs(snap: HouseSnapshot, mode: str) -> HouseSnapshot:
    """The snapshot carrying ``mode``'s direction-specific inputs (plan M6).

    Applied once after election, so COP ledgers and standing loads read by
    everything downstream belong to the elected direction;
    a direction without evidence gets none (priors), never the other season.
    """
    inputs = snap.inputs_for(mode)
    zones = [
        dataclasses.replace(
            z,
            standing_load_w=inputs.standing_load_w.get(z.zone_id),
            response_delay_s=inputs.response_delay_s.get(z.zone_id)
            if snap.mode_inputs
            else z.response_delay_s,
        )
        for z in snap.zones
    ]
    return dataclasses.replace(
        snap,
        zones=zones,
        cop_by_head_count=dict(inputs.cop_by_head_count),
        cop_by_head_count_banded=dict(inputs.cop_by_head_count_banded),
        cop_by_depth=dict(inputs.cop_by_depth),
        cop_by_band=dict(inputs.cop_by_band),
        cop_by_band_mode=mode,
    )


def _release_direction(
    state: ControllerState, zid: str, now: float, zone: ZoneSnapshot | None = None
) -> None:
    """Drop one zone's direction-bound intentions: hold, chase and frozen base."""
    release_hold(state, zid, now, zone)
    state.zone(zid).track_delta = None
    state.zone(zid).last_setpoint = None


def _clear_superseded(state: ControllerState, zones: list[ZoneSnapshot], now: float) -> None:
    """The elected direction reversed: earlier holds and helpers no longer apply."""
    for zone in zones:
        _release_direction(state, zone.zone_id, now, zone)
    state.tevap_active.clear()
    state.anchor_zone = None
    state.anchor_since = 0.0


def _force_mode(state: ControllerState, mode: str, now: float) -> None:
    """Explicit direction: bypass Auto election, its dwell and any reversal."""
    if state.mode != mode:
        state.mode = mode
        state.mode_since = now
    state.mode_source = "forced"
    comfort.clear_override(state)


def _auto_elects(s: Settings) -> bool:
    """Auto election runs: no explicit direction and the plant is not Manual."""
    return s.hvac_mode not in (MODE_OFF, MODE_HEAT, MODE_COOL) and s.preset != PRESET_MANUAL


def _stretched(
    bands: _Bands,
    snap: HouseSnapshot,
    zones: list[ZoneSnapshot],
    preset: str,
    mode: str,
    widen_k: float,
    timing: str,
) -> _Bands:
    """``bands`` with the COP efficiency widen for ``mode`` stretched from base."""
    active = dict(bands.base)
    _apply_cop_widen_bands(zones, active, bands.centers, snap, preset, mode, widen_k)
    return _Bands(bands.centers, bands.base, active, widen_k, timing)


def _pre_election_bands(
    snap: HouseSnapshot, state: ControllerState, zones: list[ZoneSnapshot], preset: str
) -> _Bands:
    """Comfort bands with the COP widen of the forced, latched or last direction.

    Mode arbitration must see the widened edges — otherwise a cool-advance
    bank below the tight lo looks like a cold deficit and auto flips to
    heat in summer.
    """
    s = snap.settings
    centers = {
        z.zone_id: comfort.band_center(s, snap.t_rm, s.zone_offsets.get(z.zone_id, 0.0))
        for z in zones
    }
    base = {
        z.zone_id: comfort.zone_band(s, centers[z.zone_id], z.occupied, snap.house_occupied)
        for z in zones
    }
    bands = _Bands(centers, base, dict(base))
    widen_mode = next(
        (m for m in (s.hvac_mode, state.cop_widen_mode, state.mode) if m in (MODE_HEAT, MODE_COOL)),
        None,
    )
    if widen_mode is None:
        _clear_cop_widen(state)
        return bands
    widen_k, timing = _update_cop_widen(state, snap, widen_mode, centers, zones)
    return _stretched(
        bands, snap, zones, preset, state.cop_widen_mode or widen_mode, widen_k, timing
    )


def _elect_mode(
    snap: HouseSnapshot, state: ControllerState, bands: dict[str, tuple[float, float]]
) -> comfort.ModeDecision:
    """This tick's compressor direction: hub Off, Manual hold, explicit or Auto."""
    s = snap.settings
    now = snap.now_ts
    if s.hvac_mode == MODE_OFF:
        _force_mode(state, MODE_OFF, now)
        _clear_cop_widen(state)
        return comfort.ModeDecision(MODE_OFF, "forced")
    if s.preset == PRESET_MANUAL:
        # User owns the plant. Do not re-arbitrate: a manual pulldown below
        # the band would otherwise elect heat and latch MODE_DWELL_S.
        mode = state.mode if state.mode in (MODE_HEAT, MODE_COOL, MODE_OFF) else MODE_OFF
        comfort.clear_override(state)
        return comfort.ModeDecision(mode, "manual")
    if s.hvac_mode in (MODE_HEAT, MODE_COOL):
        _force_mode(state, s.hvac_mode, now)
        return comfort.ModeDecision(s.hvac_mode, "forced")
    return comfort.dominant_mode(snap, state, bands)


def _restretch_due(
    snap: HouseSnapshot,
    state: ControllerState,
    zones: list[ZoneSnapshot],
    centers: dict[str, float],
    mode: str,
) -> bool:
    """Auto settled on the other direction than the latched widen.

    Restretch for the live direction, unless zones are still recovering on
    the latched side.
    """
    return (
        snap.settings.hvac_mode == MODE_AUTO
        and mode in (MODE_HEAT, MODE_COOL)
        and state.cop_widen_mode not in (None, mode)
        and not (
            state.cop_widen_k > 0.0
            and _outside_base_band_on_widen_side(
                zones, centers, snap, state.cop_widen_mode, state.cop_timing
            )
        )
    )


def _confirm_crossings(
    zones: list[ZoneSnapshot],
    bands: Mapping[str, tuple[float, float]],
    now: float,
    diag: dict,
) -> list[ZoneSnapshot]:
    """Hold an unconfirmed band-edge crossing at the edge for every comfort decision.

    Starts, stops, holds, helpers and depth all read the same control
    reading, so a marginal breach (or a false in-band dip) acts only once
    several fresh reports confirm it; a credible large excursion acts at
    once. Zones without evidence history are taken as reported.
    """
    held: dict[str, str] = {}
    quality: dict[str, dict] = {}
    out: list[ZoneSnapshot] = []
    for zone in zones:
        ev = zone.evidence
        band = bands.get(zone.zone_id)
        if ev is None or zone.temp is None or band is None:
            out.append(zone)
            continue
        lo, hi = band
        temp = zone.temp
        verdict = "none"
        if temp > hi:
            verdict = ev.crossing(hi, above=True, now=now)
            if verdict != "confirmed":
                temp = hi
                held[zone.zone_id] = "above"
        elif temp < lo:
            verdict = ev.crossing(lo, above=False, now=now)
            if verdict != "confirmed":
                temp = lo
                held[zone.zone_id] = "below"
        quality[zone.zone_id] = {
            "source": ev.source,
            "level": round(zone.temp, 2),
            "raw": ev.latest_raw,
            "sigma_k": round(ev.sigma_k, 2),
            "crossing": verdict,
            "suspect": ev.suspect is not None,
        }
        # A forecast seeded by a suspect spike or a still-pending crossing
        # must not turn it straight back into predictive demand.
        if temp != zone.temp or ev.suspect is not None:
            zone = dataclasses.replace(zone, temp=temp, free_float_trusted=False)
        out.append(zone)
    if quality:
        diag["room_evidence"] = quality
    diag["breach_pending"] = held
    return out


def _settle_context(snap: HouseSnapshot, state: ControllerState, diag: dict) -> _Context:
    """Bands, elected direction and plant clock: what every later phase reads."""
    s = snap.settings
    now = snap.now_ts
    zones = _enabled_zones(snap)
    preset = comfort.effective_preset(s, snap.house_occupied)
    bands = _pre_election_bands(snap, state, zones, preset)
    previous_mode = state.mode
    # Auto may latch a direction long before a zone starts. It must see the
    # same confirmed readings as selection, even before a direction restretch.
    election_snap = snap
    if s.hvac_mode == MODE_AUTO:
        election_snap = dataclasses.replace(
            snap, zones=_confirm_crossings(snap.zones, bands.active, now, {})
        )
    election = _elect_mode(election_snap, state, bands.active)
    mode = election.mode
    if {previous_mode, mode} == {MODE_HEAT, MODE_COOL}:
        _clear_superseded(state, zones, now)
    if mode in (MODE_HEAT, MODE_COOL):
        snap = resolve_mode_inputs(snap, mode)
        zones = _enabled_zones(snap)
    if s.hvac_mode == MODE_OFF:
        # The hub cleared its widen: tight bands.
        bands = _Bands(bands.centers, bands.base, dict(bands.base))
    elif _restretch_due(snap, state, zones, bands.centers, mode):
        widen_k, timing = _update_cop_widen(state, snap, mode, bands.centers, zones)
        bands = _stretched(bands, snap, zones, preset, mode, widen_k, timing)
    bands = dataclasses.replace(
        bands, active=_quiet_night_bands(zones, bands.active, s, snap, mode)
    )
    zones = _confirm_crossings(zones, bands.active, now, diag)
    limits = GuardLimits.from_settings(s)
    # Plant compression clock (min_on keys off this, not zone_since).
    plant_guard = plant.plant_min_on(plant.update_plant_clock(state, snap), limits, now)
    ctx = _Context(
        snap=snap,
        zones=zones,
        preset=preset,
        previous_mode=previous_mode,
        election=election,
        bands=bands,
        limits=limits,
        plant_min_on=not plant_guard.allowed,
        overshoot={
            z.zone_id: _unintentional_overshoot(
                z, mode, *bands.base[z.zone_id], timing=bands.timing, widen_k=bands.widen_k
            )
            for z in zones
        },
    )
    diag["bands"] = dict(bands.active)
    diag["base_bands"] = dict(bands.base)
    diag["effective_preset"] = preset
    diag["cop_band_widen_k"] = bands.widen_k
    diag["cop_timing"] = bands.timing
    diag["mode_source"] = election.source
    if _auto_elects(s):
        diag["warm_excess_kh"] = round(election.warm_excess_kh, 2)
        diag["cold_deficit_kh"] = round(election.cold_deficit_kh, 2)
    diag["mode"] = mode
    diag["standing_load_w"] = {
        z.zone_id: z.standing_load_w for z in zones if z.standing_load_w is not None
    }
    diag["plant_min_on"] = ctx.plant_min_on
    diag["plant_min_on_release_ts"] = plant_guard.release_ts
    diag["plant_compress_since"] = state.plant_compress_since
    return ctx
