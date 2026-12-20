"""Moving air without the compressor: fan assist and window suggestions."""

from __future__ import annotations

from . import comfort
from .band_edges import _opposite_deviation, _recent
from .quiet_night import _quiet_night_active
from .tick_context import COIL_DRY_S, _Context
from .types import (
    MODE_COOL,
    MODE_HEAT,
    STATE_HEATING,
    ControllerState,
    HouseSnapshot,
    ZoneSnapshot,
)

FAN_ASSIST_MIN_DEV_K = 0.3
# A coil that heated this recently still carries useful warmth for a cold
# room (heating multi-splits keep idle coils warm briefly).
WARM_COIL_S = 10.0 * 60.0
# A running fan must move the room toward comfort by this much per window,
# or it is cancelled and backs off.
FAN_EFFECT_WINDOW_S = 20.0 * 60.0
FAN_EFFECT_MIN_K = 0.1
FAN_BACKOFF_S = 3600.0
# Window suggestion: outdoors clearly colder than the room, someone present.
WINDOW_DELTA_K = 2.0
WINDOW_GRACE_S = 15.0 * 60.0


def _window_would_help(
    zone: ZoneSnapshot,
    t_out: float | None,
    mode: str,
    house_occupied: bool | None,
    *,
    t_out_synthetic: bool = False,
) -> bool:
    """Outdoor air would move the room toward comfort and someone can act on it.

    Cooling demand: outdoors clearly colder (free cooling / flush).
    Heating demand: outdoors clearly warmer (free warming / ventilate).

    Without any presence information (zone and house both unknown) we do not
    assume a person is available to open a window. Synthetic outdoor (climatology
    after a sensor dropout) must not drive suggestions or grace holds.
    """
    if t_out is None or zone.temp is None or t_out_synthetic:
        return False
    if mode == MODE_COOL and zone.temp - t_out < WINDOW_DELTA_K:
        return False
    if mode == MODE_HEAT and t_out - zone.temp < WINDOW_DELTA_K:
        return False
    if mode not in (MODE_COOL, MODE_HEAT):
        return False
    if zone.occupied is True:
        return True
    return zone.occupied is None and house_occupied is True


def _fan_source_w(
    zone: ZoneSnapshot,
    lo: float,
    hi: float,
    mode: str,
    state: ControllerState,
    now: float,
) -> float | None:
    """Predicted useful flow (W toward comfort) of fan-only recirculation.

    Two useful sources: house air whose temperature reaches the band on the
    helpful side (trusted mixing model), or a genuinely warm coil after
    heating for a room that is too cold. ``0.0`` marks the coil source
    (unquantified); ``None`` means no useful source.
    """
    needs_warmth = mode == MODE_COOL  # against cool, the room is too cold
    gain = zone.mixing_gain_w
    coupling = zone.mixing_coupling_w_per_k
    if (
        zone.temp is not None
        and gain is not None
        and coupling
        and coupling > 0.0
        and comfort.forecast_trusted(zone)
    ):
        delta_k = gain / coupling  # house air minus room
        source = zone.temp + delta_k
        helpful = (
            delta_k >= FAN_ASSIST_MIN_DEV_K if needs_warmth else -delta_k >= FAN_ASSIST_MIN_DEV_K
        )
        reaches = source >= lo if needs_warmth else source <= hi
        if helpful and reaches:
            return abs(gain)
    if needs_warmth and _recent(state.zone(zone.zone_id).last_heat, now, WARM_COIL_S):
        return 0.0
    return None


def _fan_session_ok(state: ControllerState, zid: str, deviation_k: float, now: float) -> bool:
    """Keep a fan only while its effect appears; cancel and back off otherwise."""
    if not state.zone(zid).fan:
        state.zone(zid).fan_ref = (now, deviation_k)
        return True
    room = state.zone(zid)
    if room.fan_ref is None:
        room.fan_ref = (now, deviation_k)
    since, ref = room.fan_ref
    if now - since < FAN_EFFECT_WINDOW_S:
        return True
    if ref - deviation_k >= FAN_EFFECT_MIN_K:
        state.zone(zid).fan_ref = (now, deviation_k)
        return True
    state.zone(zid).fan_ref = None
    state.zone(zid).fan_backoff = now
    return False


def _select_fan_assist(
    snap: HouseSnapshot,
    state: ControllerState,
    zones: list[ZoneSnapshot],
    bands: dict[str, tuple[float, float]],
    mode: str,
    want_on: dict[str, bool],
) -> dict[str, float]:
    """Zones to recirculate with fan-only, mapped to their predicted effect (W).

    A multi-split head cannot run against the shared mode; fan-only may still
    help an out-of-band room when (A7) the coil is dry (re-evaporating
    condensate undoes latent work), a useful source exists, no heating
    sibling keeps the idle coil warm under an overheated room, and the
    effect actually appears within ``FAN_EFFECT_WINDOW_S``.
    """
    s = snap.settings
    now = snap.now_ts
    if not (s.multisplit and s.fan_assist and mode in (MODE_HEAT, MODE_COOL)):
        return {}
    sibling_heating = mode == MODE_HEAT and any(
        want_on.get(z.zone_id) or z.head_state == STATE_HEATING for z in zones
    )
    picked: dict[str, float] = {}
    for zone in zones:
        zid = zone.zone_id
        if (
            want_on.get(zid)
            or comfort.effective_zone_occupied(s, zone.occupied) is False
            or zid in state.shed
            or _quiet_night_active(s, zid, snap.local_hour, mode)
            or sibling_heating
            or _recent(state.zone(zid).last_cool, now, COIL_DRY_S)
            or _recent(state.zone(zid).fan_backoff, now, FAN_BACKOFF_S)
        ):
            continue
        lo, hi = bands[zid]
        deviation = _opposite_deviation(zone, lo, hi, mode)
        if deviation < FAN_ASSIST_MIN_DEV_K:
            continue
        effect = _fan_source_w(zone, lo, hi, mode, state, now)
        if effect is None or not _fan_session_ok(state, zid, deviation, now):
            continue
        picked[zid] = round(effect, 1)
    return picked


def _suggest_windows(
    ctx: _Context, state: ControllerState, demand: list[ZoneSnapshot], regime: str
) -> tuple[list[str], list[str]]:
    """Ventilation opportunities, and the zones whose start waits on the grace.

    When outdoor air would help a room in demand (or, under ``ventilate``,
    any warm room) and someone can act, flag it (always advisory). Only
    the window_suggest option delays mechanical conditioning for a grace
    period so the user can open a window first.
    """
    if not ctx.conditioning:
        for room in state.zones.values():
            room.window_since = room.window_out_since = None
        return [], []
    s = ctx.settings
    now = ctx.now
    pool = (
        [z for z in ctx.zones if z.temp is not None and z.temp > ctx.bands.centers[z.zone_id]]
        if regime == "ventilate" and ctx.mode == MODE_COOL
        else demand
    )
    suggestions: list[str] = []
    waiting: list[str] = []
    for zone in pool:
        zid = zone.zone_id
        if not _window_would_help(
            zone,
            ctx.snap.t_out,
            ctx.mode,
            ctx.snap.house_occupied,
            t_out_synthetic=ctx.snap.t_out_synthetic,
        ):
            continue
        room = state.zone(zid)
        room.window_out_since = None
        if room.window_since is None:
            room.window_since = now
        suggestions.append(zid)
        if s.window_suggest and now - room.window_since < WINDOW_GRACE_S:
            waiting.append(zid)
    # Keep the grace clock across brief disqualification (oscillation
    # around WINDOW_DELTA_K). Only clear after WINDOW_GRACE_S continuously
    # out of the pool so the next cool-down episode can re-arm once.
    for zid, room in state.zones.items():
        if room.window_since is None or zid in suggestions:
            continue
        if room.window_out_since is None:
            room.window_out_since = now
        if now - room.window_out_since >= WINDOW_GRACE_S:
            room.window_since = room.window_out_since = None
    return suggestions, waiting
