"""Comfort targets, presets, presence and dominant-mode arbitration."""

from __future__ import annotations

import math
from dataclasses import dataclass

from .types import (
    MODE_COOL,
    MODE_HEAT,
    MODE_OFF,
    PRESET_AWAY,
    PRESET_BOOST,
    PRESET_ECO,
    PRESET_MANUAL,
    PRESET_NONE,
    ControllerState,
    HouseSnapshot,
    Settings,
    ZoneSnapshot,
)

RUNNING_MEAN_TAU_H = 7.0 * 24.0
# House envelope rails at default target 22.5: +/- (band_k + Away +3 K) -> 18.9-26.1.
# The band is balanced at this outdoor running mean (Lisbon's yearly average) and has
# slid fully to its cold or hot side this far from it (its coldest and hottest months).
WEATHER_CENTER_C = 17.4
WEATHER_SPAN_K = 6.0
ECO_EXTRA_K = 1.5  # replaces the ordinary weather stretch
BOOST_EXTRA_K = 0.7  # further conditioned, never less
AWAY_EXTRA_K = 3.0

# Lisbon climatological normals used as the outdoor fallback when neither an
# outdoor sensor nor a weather entity is available (fresh installs stay sane).
LISBON_MONTHLY_MEAN_C = (11.6, 12.7, 14.9, 15.9, 18.0, 21.2, 23.1, 23.5, 22.1, 18.8, 15.0, 12.4)
LISBON_DIURNAL_AMPLITUDE_K = (3.5, 3.5, 4.0, 4.0, 4.5, 5.0, 5.5, 5.5, 5.0, 4.0, 3.5, 3.5)


def climatology_mean(month: int) -> float:
    """Monthly mean outdoor temperature for the default (Lisbon) climate."""
    return LISBON_MONTHLY_MEAN_C[(month - 1) % 12]


def climatology_temp(month: int, local_hour: float) -> float:
    """Climatological outdoor temperature estimate (mean + diurnal swing)."""
    amplitude = LISBON_DIURNAL_AMPLITUDE_K[(month - 1) % 12]
    return climatology_mean(month) + amplitude * math.cos(
        2.0 * math.pi * (local_hour - 15.0) / 24.0
    )


# Cold-start fallback thresholds on the running-mean outdoor temperature.
FALLBACK_HEAT_BELOW_C = 14.0
FALLBACK_COOL_ABOVE_C = 21.0
FALLBACK_HYSTERESIS_K = 1.0

# Enter/exit thresholds for the MODE_HORIZON_H integral (K*h). Sized so a
# sustained ~0.4 K / ~0.15 K mean excursion enters / holds (8 * 0.375 / 0.125).
MODE_DEADBAND_KH = 3.0
MODE_EXIT_KH = 1.0
MODE_HORIZON_H = 8  # near-term hours for mode arbitration (not full 24 h)
MODE_DWELL_S = 6.0 * 3600.0
OVERRIDE_DELTA_K = 2.0
OVERRIDE_SUSTAIN_S = 30.0 * 60.0
# A trusted free-float that returns the trigger room inside its band within
# this horizon is recovery, not an emergency.
OVERRIDE_RECOVERY_H = 1.0
# Excursions our own plant made (cool run → cold side, heat run → warm side)
# stay ineligible this long after the run ends.
MANUFACTURED_SKIP_S = 3600.0
UNOCCUPIED_WIDEN_K = 1.5
UNOCCUPIED_WEIGHT = 0.3
# Away/vacant demand trims to the near band edge, not the comfort center.
BAND_HOLD_MARGIN_K = 0.3


def effective_zone_occupied(settings: Settings, occupied: bool | None) -> bool | None:
    """Occupancy for vacant control paths.

    When ``zone_presence_adaptation`` is off, returns ``None`` (unknown) so
    vacant widen, band-hold, helper/fan skips, and integral down-weights do
    not fire — while zone presence sensors still update for diagnostics.
    """
    if not settings.zone_presence_adaptation:
        return None
    return occupied


def update_running_mean(t_rm: float | None, t_out: float, dt_h: float) -> float:
    """Exponential running mean of outdoor temperature (7-day time constant)."""
    if t_rm is None:
        return t_out
    return t_rm + (dt_h / RUNNING_MEAN_TAU_H) * (t_out - t_rm)


def house_envelope(settings: Settings) -> tuple[float, float]:
    """Absolute indoor rails: ``target ± (band_k + Away extra)``.

    Default 22.5 +/- 3.6 -> 18.9-26.1 C. Seasonal center may move inside;
    Eco/Away widens cannot command outside.
    """
    half = settings.band_k + AWAY_EXTRA_K
    return settings.target - half, settings.target + half


def clamp_to_envelope(lo: float, hi: float, settings: Settings) -> tuple[float, float]:
    elo, ehi = house_envelope(settings)
    lo_c = min(max(lo, elo), ehi)
    hi_c = min(max(hi, elo), ehi)
    if lo_c > hi_c:
        lo_c, hi_c = elo, ehi
    return lo_c, hi_c


def weather_stretch(settings: Settings, t_rm: float | None, preset: str) -> tuple[float, float]:
    """How much further the band reaches (below, above) the setpoint's own edges.

    People dress for the weather, so the edge it excuses moves: the lower one
    when the outdoor running mean is cold, the upper one when it is hot, sliding
    across in between. The calendar plays no part.
    Eco reaches further that way. Boost reaches the other way: it lets a room be
    conditioned further, never less. Away is wide on both sides already.
    """
    if preset == PRESET_AWAY:
        return 0.0, 0.0
    hot = 0.5
    if t_rm is not None:
        hot = min(max(0.5 + (t_rm - WEATHER_CENTER_C) / (2.0 * WEATHER_SPAN_K), 0.0), 1.0)
    if preset == PRESET_BOOST:
        return hot * BOOST_EXTRA_K, (1.0 - hot) * BOOST_EXTRA_K
    reach = settings.weather_band_k
    if preset == PRESET_ECO:
        reach = max(reach, ECO_EXTRA_K)
    return (1.0 - hot) * reach, hot * reach


def band_center(
    settings: Settings, t_rm: float | None, zone_offset: float = 0.0, preset: str | None = None
) -> float:
    """Middle of the comfort band; ``preset`` defaults to the owner's choice."""
    below, above = weather_stretch(settings, t_rm, preset or settings.preset)
    center = settings.target + zone_offset + (above - below) / 2.0
    elo, ehi = house_envelope(settings)
    return min(max(center, elo), ehi)


def effective_preset(settings: Settings, house_occupied: bool | None) -> str:
    """User preset with presence Away, unless Boost (or Manual) wins."""
    preset = settings.preset
    if preset in (PRESET_BOOST, PRESET_MANUAL):
        return preset
    if settings.presence_adaptation and house_occupied is False:
        return PRESET_AWAY
    return preset if preset else PRESET_NONE


def zone_band(
    settings: Settings,
    center: float,
    zone_occupied: bool | None,
    house_occupied: bool | None,
    t_rm: float | None = None,
    extra_half_k: float = 0.0,
    extra_lo_k: float | None = None,
    extra_hi_k: float | None = None,
) -> tuple[float, float]:
    """Comfort band (lower, upper) for a zone this tick.

    COP-efficiency slack (center fixed) via ``extra_lo_k`` / ``extra_hi_k``.
    If those are omitted, ``extra_half_k`` widens both sides symmetrically.
    Boost callers typically stretch only the conditioning side (cool: lo;
    heat: hi) so the far reactive edge stays tight.
    """
    half = settings.band_k
    preset = effective_preset(settings, house_occupied)
    if preset == PRESET_AWAY:
        half += AWAY_EXTRA_K
    else:
        half += sum(weather_stretch(settings, t_rm, preset)) / 2.0
    # Manual uses the underlying band for diagnostics; it does not command.
    # Boost overrides vacant widen (same as it overrides presence-Away).
    # Away already prices in empty-house slack — do not stack vacant +1.5 K.
    if effective_zone_occupied(settings, zone_occupied) is False and preset not in (
        PRESET_BOOST,
        PRESET_AWAY,
    ):
        half += UNOCCUPIED_WIDEN_K
    if extra_lo_k is None and extra_hi_k is None:
        extra_lo_k = extra_half_k
        extra_hi_k = extra_half_k
    else:
        extra_lo_k = 0.0 if extra_lo_k is None else extra_lo_k
        extra_hi_k = 0.0 if extra_hi_k is None else extra_hi_k
    lo = center - half - max(0.0, extra_lo_k)
    hi = center + half + max(0.0, extra_hi_k)
    return clamp_to_envelope(lo, hi, settings)


def hold_edge_setpoint(mode: str, lo: float, hi: float, *, conditioning: bool) -> float:
    """``BAND_HOLD_MARGIN_K`` inset from a band edge.

    ``conditioning=True``: cool toward ``lo``, heat toward ``hi`` (bank a
    quiet-night room before sleep). ``False``: the Away/vacant drift edge.
    """
    if mode == MODE_COOL:
        return (lo + BAND_HOLD_MARGIN_K) if conditioning else (hi - BAND_HOLD_MARGIN_K)
    if mode == MODE_HEAT:
        return (hi - BAND_HOLD_MARGIN_K) if conditioning else (lo + BAND_HOLD_MARGIN_K)
    return (lo + hi) / 2.0


def demand_setpoint(
    mode: str,
    center: float,
    lo: float,
    hi: float,
    zone_occupied: bool | None,
    preset: str,
    settings: Settings | None = None,
    *,
    condition_hold: bool = False,
) -> float:
    """Room-frame demand target: center-seek, or band-hold when Away/vacant.

    ``condition_hold`` banks the conditioning edge (cool ``lo``, heat ``hi``).
    Boost always center-seeks (overrides Away, vacant, and condition-hold).
    """
    if preset == PRESET_BOOST:
        return center
    if condition_hold:
        return hold_edge_setpoint(mode, lo, hi, conditioning=True)
    occ = (
        effective_zone_occupied(settings, zone_occupied) if settings is not None else zone_occupied
    )
    band_hold = preset == PRESET_AWAY or occ is False
    if not band_hold:
        return center
    return hold_edge_setpoint(mode, lo, hi, conditioning=False)


# Indoor evidence of one unconditioned room relative to one conditioned room
# (weight 1): it is not held in band, so it counts for less; a wet room swings
# with showers and exhaust, so it counts for half that again.
AUX_INDOOR_WEIGHT = 0.5
AUX_WET_INDOOR_WEIGHT = 0.25


def aux_indoor_weight(wet: bool, sigma_k: float) -> float:
    """Weight of an unconditioned room's reading in ``indoor_deviation``."""
    base = AUX_WET_INDOOR_WEIGHT if wet else AUX_INDOOR_WEIGHT
    return base / (1.0 + sigma_k**2)


def indoor_deviation(
    zones: list[ZoneSnapshot],
    bands: dict[str, tuple[float, float]],
    aux_indoor: tuple[tuple[float, float], ...] = (),
) -> float | None:
    """Weighted mean deviation of indoor temperatures from band centers [K].

    Zone sensors weigh 1.0 (x rooms); auxiliary sensors in unconditioned
    rooms carry their own (smaller) weight and use the mean band center,
    giving a fresh install extra indoor evidence (e.g. a bathroom sensor).
    """
    return _indoor_deviation(_mode_rooms(zones, bands, None, 0.0), bands, aux_indoor)


def _indoor_deviation(
    rooms: list[_ModeRoom],
    bands: dict[str, tuple[float, float]],
    aux_indoor: tuple[tuple[float, float], ...],
) -> float | None:
    total = 0.0
    weight_sum = 0.0
    for room in rooms:
        zone = room.zone
        if zone.temp is None:
            continue
        lo, hi = room.band
        deviation = zone.temp - (lo + hi) / 2.0
        if (deviation < 0 and not room.cold) or (deviation > 0 and not room.warm):
            continue
        w = float(zone.n_rooms)
        total += w * deviation
        weight_sum += w
    if bands and aux_indoor:
        centers = [(lo + hi) / 2.0 for lo, hi in bands.values()]
        mean_center = sum(centers) / len(centers)
        for temp, w in aux_indoor:
            total += w * (temp - mean_center)
            weight_sum += w
    if weight_sum == 0.0:
        # A known overshoot alone is neutral. Only genuinely missing indoor
        # readings should hand the election to outdoor temperature alone.
        return 0.0 if any(room.zone.temp is not None for room in rooms) else None
    return total / weight_sum


def fallback_mode(
    t_rm: float | None,
    current: str,
    indoor_dev: float | None = None,
    band_k: float = 0.6,
) -> str:
    """Cold-start rule: live indoor evidence bounded by seasonal sanity.

    With no fitted model yet, act like a sensible band thermostat: condition
    toward the target when indoor readings leave the comfort band, but do not
    fight the season (no cooling in a cold spell, no heating in a heat wave)
    unless the indoor error is large. Falls back to pure outdoor hysteresis
    when no indoor readings exist; t_rm may itself be a climatology estimate.
    """
    season_heat = t_rm is not None and t_rm < FALLBACK_HEAT_BELOW_C
    season_cool = t_rm is not None and t_rm > FALLBACK_COOL_ABOVE_C

    if indoor_dev is not None:
        # Classic thermostat hysteresis in the indoor domain: entering a mode
        # needs the band edge crossed; leaving it needs the house pushed a
        # full band past center in the opposite direction. A latched mode
        # with no demand is harmless (zone band logic keeps heads off), so
        # the wide hysteresis only stabilises direction, not runtime.
        enter = band_k
        exit_ = band_k
        if current == MODE_COOL and indoor_dev > -exit_:
            return MODE_COOL
        if current == MODE_HEAT and indoor_dev < exit_:
            return MODE_HEAT
        if indoor_dev > enter and (not season_heat or indoor_dev > 2.0):
            return MODE_COOL
        if indoor_dev < -enter and (not season_cool or indoor_dev < -2.0):
            return MODE_HEAT
        return MODE_OFF

    if t_rm is None:
        return MODE_OFF
    if current == MODE_HEAT:
        return MODE_HEAT if t_rm < FALLBACK_HEAT_BELOW_C + FALLBACK_HYSTERESIS_K else MODE_OFF
    if current == MODE_COOL:
        return MODE_COOL if t_rm > FALLBACK_COOL_ABOVE_C - FALLBACK_HYSTERESIS_K else MODE_OFF
    if season_heat:
        return MODE_HEAT
    if season_cool:
        return MODE_COOL
    return MODE_OFF


@dataclass
class ModeDecision:
    mode: str
    source: str  # "forced" | "model" | "fallback" | "override" | "dwell"
    warm_excess_kh: float = 0.0
    cold_deficit_kh: float = 0.0


# Sources whose election the MODE_DWELL_S residence protects. Explicit
# directions and overrides never latch a later Auto election.
_DWELL_SOURCES = ("model", "fallback")


def forecast_trusted(zone: ZoneSnapshot) -> bool:
    """This zone's free-float forecast exists and has earned factual skill.

    The single gate between the predictive and the conservative
    observed-demand policy: untrusted zones never initiate speculative
    starts, helpers, opposite-mode changes or fan assist. Trust itself is
    the scorer's skill gate (``planning.passive_gate``), set by the adapter.
    """
    return zone.free_float_trusted and bool(zone.free_float)


# -- one interval integrator (plan M4) ---------------------------------------


@dataclass(frozen=True)
class Excursion:
    """Band excursion of a piecewise-linear path over ``[0, horizon]``."""

    warm_kh: float = 0.0  # integral of max(0, T - hi) dt
    cold_kh: float = 0.0  # integral of max(0, lo - T) dt
    warm_h: float = 0.0  # time spent above hi
    cold_h: float = 0.0  # time spent below lo
    peak_warm_k: float = 0.0
    peak_cold_k: float = 0.0
    first_breach_h: float | None = None  # earliest time outside [lo, hi]


def sample_path(path: tuple[float, ...] | list[float], t_h: float, step_h: float = 1.0) -> float:
    """Linear interpolation of a uniformly sampled path (index 0 = now)."""
    pos = max(0.0, t_h / step_h)
    i = min(int(pos), len(path) - 1)
    if i >= len(path) - 1:
        return float(path[-1])
    frac = pos - i
    return float(path[i]) + frac * (float(path[i + 1]) - float(path[i]))


def positive_area(a: float, b: float, length: float) -> float:
    """Exact ∫ max(0, f) over an interval where f is linear from a to b."""
    if a >= 0.0 and b >= 0.0:
        return 0.5 * (a + b) * length
    return 0.5 * max(a, b, 0.0) * positive_time(a, b, length)


def positive_time(a: float, b: float, length: float) -> float:
    """Exact time with f > 0 over an interval where f is linear from a to b."""
    if a >= 0.0 and b >= 0.0:
        return length if a > 0.0 or b > 0.0 else 0.0
    if a <= 0.0 and b <= 0.0:
        return 0.0
    return max(a, b) / (abs(a) + abs(b)) * length


def _first_positive(a: float, b: float, length: float) -> float | None:
    """Offset within the interval where linear a→b first exceeds zero."""
    if a > 0.0:
        return 0.0
    if b <= 0.0:
        return None
    return length * (-a) / (b - a)


def horizon_times(
    n_samples: int, horizon_h: float, step_h: float = 1.0, breaks: tuple[float, ...] = ()
) -> list[float]:
    """Breakpoints covering ``[0, min(horizon, path end)]`` on a sample grid.

    The last breakpoint is the exact (possibly fractional) horizon; extra
    ``breaks`` inside it (e.g. the end of a run) are kept so a kink in an
    overlaid path stays exact.
    """
    if n_samples <= 0 or horizon_h <= 0.0:
        return []
    end = min(float(horizon_h), (n_samples - 1) * step_h)
    grid = {i * step_h for i in range(n_samples) if i * step_h < end}
    grid |= {b for b in breaks if 0.0 < b < end}
    return [*sorted(grid), end] if end > 0.0 else [0.0]


def path_excursion(times: list[float], temps: list[float], lo: float, hi: float) -> Excursion:
    """Exact excursion of the piecewise-linear path through ``(times, temps)``."""
    if not times:
        return Excursion()
    warm = cold = warm_h = cold_h = 0.0
    first: float | None = 0.0 if (temps[0] > hi or temps[0] < lo) else None
    for i in range(len(times) - 1):
        length = times[i + 1] - times[i]
        wa, wb = temps[i] - hi, temps[i + 1] - hi
        ca, cb = lo - temps[i], lo - temps[i + 1]
        warm += positive_area(wa, wb, length)
        cold += positive_area(ca, cb, length)
        warm_h += positive_time(wa, wb, length)
        cold_h += positive_time(ca, cb, length)
        if first is None:
            offsets = [
                o
                for o in (_first_positive(wa, wb, length), _first_positive(ca, cb, length))
                if o is not None
            ]
            if offsets:
                first = times[i] + min(offsets)
    return Excursion(
        warm_kh=warm,
        cold_kh=cold,
        warm_h=warm_h,
        cold_h=cold_h,
        peak_warm_k=max(0.0, max(temps) - hi),
        peak_cold_k=max(0.0, lo - min(temps)),
        first_breach_h=first,
    )


def band_excursion(
    path: tuple[float, ...] | list[float],
    lo: float,
    hi: float,
    horizon_h: float,
    step_h: float = 1.0,
) -> Excursion:
    """Exact K·h outside ``[lo, hi]`` over ``[0, horizon_h]``.

    ``path[i]`` is the temperature at ``i * step_h`` and is linear between
    samples; the final interval ends at the exact (possibly fractional)
    horizon. A path shorter than the horizon contributes only what it
    covers — callers extend it explicitly (e.g. persistence) when they mean to.
    """
    times = horizon_times(len(path), horizon_h, step_h)
    return path_excursion(times, [sample_path(path, t, step_h) for t in times], lo, hi)


def _mode_trajectory(zone: ZoneSnapshot, horizon_h: float = MODE_HORIZON_H) -> tuple[float, ...]:
    """No-AC temperatures on the hourly grid covering ``[0, horizon_h]``.

    Trusted free-float is the counterfactual (including while the head is on:
    it is the model's all-off forecast). Untrusted zones contribute a flat hold
    at the current temperature so an always-conditioned room is not dropped.
    """
    if forecast_trusted(zone):
        return tuple(zone.free_float)
    if zone.temp is None:
        return ()
    return (zone.temp,) * (math.ceil(horizon_h) + 1)


# -- manufactured excursions (plan A6) ----------------------------------------


def excursion_manufactured(
    zone: ZoneSnapshot,
    *,
    cold: bool,
    state: ControllerState | None = None,
    now_ts: float = 0.0,
) -> bool:
    """True when our own plant made this side's excursion, not the weather.

    Symmetric and per zone: the cold side is ours while the head cools, while
    a cool positive hold remains, or within ``MANUFACTURED_SKIP_S`` of the
    last cooling; the warm side likewise for heating. The single eligibility
    rule shared by mode integrals, present-excess and the emergency override.
    House ``state.mode`` alone never blanks every zone (that latched cool
    through a cold snap).
    """
    direction = MODE_COOL if cold else MODE_HEAT
    if zone.head_mode == direction:
        return True
    if state is None:
        return False
    if state.mode == direction and state.zone(zone.zone_id).park_margin is not None:
        return True
    room = state.zone(zone.zone_id)
    last = room.last_cool if cold else room.last_heat
    return last is not None and last > 0.0 and now_ts - last < MANUFACTURED_SKIP_S


@dataclass(frozen=True, slots=True)
class _ModeRoom:
    """One room's eligible sides, shared by every election path."""

    zone: ZoneSnapshot
    band: tuple[float, float]
    warm: bool
    cold: bool

    def outside(self, direction: str) -> float:
        temp = self.zone.temp
        if temp is None:
            return -math.inf
        lo, hi = self.band
        if direction == MODE_COOL and self.warm:
            return temp - hi
        if direction == MODE_HEAT and self.cold:
            return lo - temp
        return -math.inf


def _mode_rooms(
    zones: list[ZoneSnapshot],
    bands: dict[str, tuple[float, float]],
    state: ControllerState | None,
    now: float,
) -> list[_ModeRoom]:
    return [
        _ModeRoom(
            zone,
            bands[zone.zone_id],
            warm=not excursion_manufactured(zone, cold=False, state=state, now_ts=now),
            cold=not excursion_manufactured(zone, cold=True, state=state, now_ts=now),
        )
        for zone in zones
        if zone.zone_id in bands
    ]


def demand_integrals(
    zones: list[ZoneSnapshot],
    bands: dict[str, tuple[float, float]],
    horizon_h: float = MODE_HORIZON_H,
    settings: Settings | None = None,
    state: ControllerState | None = None,
    now_ts: float = 0.0,
) -> tuple[float, float]:
    """Occupancy-weighted (warm excess, cold deficit) in K·h over ``[0, horizon_h]``.

    Integrates each zone's no-AC counterfactual vs its comfort band with the
    shared interval integrator. Conditioning zones are included: free-float
    is already "if this zone gets no AC". Manufactured sides are skipped.
    """
    return _integrals(_mode_rooms(zones, bands, state, now_ts), horizon_h, settings)


def _integrals(
    rooms: list[_ModeRoom], horizon_h: float, settings: Settings | None
) -> tuple[float, float]:
    warm = 0.0
    cold = 0.0
    for room in rooms:
        zone = room.zone
        trajectory = _mode_trajectory(zone, horizon_h)
        if not trajectory:
            continue
        lo, hi = room.band
        occ = (
            effective_zone_occupied(settings, zone.occupied)
            if settings is not None
            else zone.occupied
        )
        weight = UNOCCUPIED_WEIGHT if occ is False else 1.0
        weight *= zone.n_rooms  # a mirrored zone is N rooms' worth of demand
        excursion = band_excursion(trajectory, lo, hi, horizon_h)
        if room.warm:
            warm += weight * excursion.warm_kh
        if room.cold:
            cold += weight * excursion.cold_kh
    return warm, cold


def _predicted_recovery(zone: ZoneSnapshot, band: tuple[float, float], direction: str) -> bool:
    """A trusted free-float returns the room inside the band on its own soon."""
    if not forecast_trusted(zone):
        return False
    lo, hi = band
    horizon = min(OVERRIDE_RECOVERY_H, float(len(zone.free_float) - 1))
    times = [float(h) for h in range(1, math.floor(horizon) + 1)] + [horizon]
    for t_h in times:
        temp = sample_path(zone.free_float, t_h)
        if (temp <= hi) if direction == MODE_COOL else (temp >= lo):
            return True
    return False


def clear_override(state: ControllerState) -> None:
    """Drop any pending or active reversal and its elapsed time."""
    state.override_mode = None
    state.override_zone = None
    state.override_since = 0.0


def _emergency_override(
    rooms: list[_ModeRoom],
    state: ControllerState,
    settings: Settings,
    now_ts: float,
) -> str | None:
    """Temporary reversal for one room far outside against the house mode (A5).

    The timer is scoped to one trigger zone and direction and never carries
    elapsed time to another room. A candidate must be effectively occupied,
    ``OVERRIDE_DELTA_K`` beyond its edge, not manufactured, and not predicted
    to recover. Activation is vetoed while a sibling still needs the current
    direction, unless the trigger is beyond the house envelope (severe
    escape). An active override (``mode_source == "override"``) lasts until
    the trigger room is back inside its band; it never latches a dwell.
    """
    trigger = next((r for r in rooms if r.zone.zone_id == state.override_zone), None)
    if state.mode_source == "override" and state.override_mode == state.mode:
        if trigger is not None and trigger.outside(state.mode) > 0.0:
            return state.mode
        clear_override(state)
        return None

    # An idle Auto house may still be inside a direction's dwell: keep the
    # same sustained emergency escape a normal reversal would wait for.
    current = state.mode if state.mode != MODE_OFF else _dwell_direction(state, now_ts)
    direction = {MODE_COOL: MODE_HEAT, MODE_HEAT: MODE_COOL}.get(current)
    occupied = [r for r in rooms if effective_zone_occupied(settings, r.zone.occupied) is not False]
    candidates = [
        r
        for r in occupied
        if direction is not None
        and r.outside(direction) > OVERRIDE_DELTA_K
        and not _predicted_recovery(r.zone, r.band, direction)
    ]
    if not candidates:
        clear_override(state)
        return None
    if trigger not in candidates or state.override_mode != direction:
        trigger = max(candidates, key=lambda r: r.outside(direction))
        state.override_zone = trigger.zone.zone_id
        state.override_mode = direction
        state.override_since = now_ts
    if now_ts - state.override_since < OVERRIDE_SUSTAIN_S:
        return None
    elo, ehi = house_envelope(settings)
    temp = trigger.zone.temp
    severe = temp > ehi if direction == MODE_COOL else temp < elo
    if not severe and any(r.outside(current) > 0.0 for r in occupied if r is not trigger):
        return None  # vetoed; the trigger keeps its elapsed time
    return direction


def _auto_run(state: ControllerState) -> tuple[str | None, float]:
    """Direction of the current automatic run and when Auto entered it.

    Survives intermediate idle (``mode`` off) decisions. Explicit directions,
    hub Off and overrides end the run. A checkpoint that predates the record
    falls back to the live automatic mode and its ``mode_since``.
    """
    if state.mode_source not in _DWELL_SOURCES:
        return None, 0.0
    if state.mode in (MODE_COOL, MODE_HEAT) and state.mode != state.last_auto_mode:
        return state.mode, state.mode_since
    return state.last_auto_mode, state.last_auto_since


def _dwell_direction(state: ControllerState, now: float) -> str | None:
    """The automatic direction still inside ``MODE_DWELL_S``, idle or not."""
    mode, since = _auto_run(state)
    return mode if mode is not None and now - since < MODE_DWELL_S else None


def _elect(
    state: ControllerState, mode: str, now: float, source: str, warm: float = 0.0, cold: float = 0.0
) -> ModeDecision:
    """Commit an Auto election; only automatic reversals wait for the dwell.

    The dwell runs from when Auto entered a direction and holds through idle
    decisions, so cool → off → heat cannot shortcut it. Overrides bypass it
    and end the automatic run.
    """
    if source in _DWELL_SOURCES:
        run_mode, run_since = _auto_run(state)
        protected = run_mode if run_mode is not None and now - run_since < MODE_DWELL_S else None
        state.last_auto_mode, state.last_auto_since = run_mode, run_since
        if protected is not None and mode not in (MODE_OFF, protected):
            return ModeDecision(state.mode, "dwell", warm, cold)
        if mode != MODE_OFF:
            # Resuming the same direction inside its dwell, or simply
            # continuing it, keeps the entry time; anything else is a new run.
            resumed = mode == run_mode and (protected is not None or state.mode == mode)
            state.last_auto_mode = mode
            state.last_auto_since = run_since if resumed else now
    else:
        state.last_auto_mode, state.last_auto_since = None, 0.0
    if mode != state.mode:
        state.mode = mode
        state.mode_since = now
    state.mode_source = source
    return ModeDecision(mode, source, warm, cold)


def dominant_mode(
    snap: HouseSnapshot,
    state: ControllerState,
    bands: dict[str, tuple[float, float]],
) -> ModeDecision:
    """Model-driven mode arbitration (used when the house climate is auto).

    Predict which way the house free-floats over the horizon and pick the
    mode that opposes the drift; hysteresis lives in the demand domain
    (K·h deadband + minimum dwell) rather than on outdoor temperature. The
    dwell only protects automatic elections (``mode_source`` model/fallback):
    an explicit direction or an expired override never latches Auto.
    """
    now = snap.now_ts
    zones = [z for z in snap.zones if z.enabled]

    rooms = _mode_rooms(zones, bands, state, now)
    override = _emergency_override(rooms, state, snap.settings, now)
    if override is not None:
        return _elect(state, override, now, "override")

    # Model integrals need at least one trusted free-float. Flat temperature
    # persistence alone must not drive cool/heat — in winter a sunlit room
    # 0.4 K over the band would otherwise cross MODE_DEADBAND_KH and the
    # seasonal guard cannot demote (max_hot_k > 0 by construction).
    if not any(forecast_trusted(r.zone) for r in rooms):
        dev = _indoor_deviation(rooms, bands, snap.aux_indoor)
        half_width = (
            snap.settings.band_k
            + sum(
                weather_stretch(
                    snap.settings, snap.t_rm, effective_preset(snap.settings, snap.house_occupied)
                )
            )
            / 2.0
        )
        mode = fallback_mode(snap.t_rm, state.mode, dev, half_width)
        return _elect(state, mode, now, "fallback")

    warm, cold = _integrals(rooms, MODE_HORIZON_H, snap.settings)
    season_heat = snap.t_rm is not None and snap.t_rm < FALLBACK_HEAT_BELOW_C
    season_cool = snap.t_rm is not None and snap.t_rm > FALLBACK_COOL_ABOVE_C
    # Per-zone present excursion (not house-mean): a single hot room must not
    # be silenced by cooler siblings in the seasonal guard.

    seasonally_demoted = False
    if warm - cold > MODE_DEADBAND_KH:
        desired = MODE_COOL
        # Winter: ignore forecast-only cool when no zone is above the band now.
        if season_heat and not any(r.outside(MODE_COOL) > 0 for r in rooms):
            desired = MODE_OFF
            seasonally_demoted = True
    elif cold - warm > MODE_DEADBAND_KH:
        desired = MODE_HEAT
        # Summer: ignore forecast-only heat when no zone is below the band now.
        if season_cool and not any(r.outside(MODE_HEAT) > 0 for r in rooms):
            desired = MODE_OFF
            seasonally_demoted = True
    else:
        desired = MODE_OFF

    # Asymmetric exit: hold cool/heat until excess falls below MODE_EXIT_KH.
    # Do not re-promote a mode the seasonal guard just demoted (otherwise a
    # latched cool with forecast-only warm excess stays cool all winter).
    if desired == MODE_OFF and not seasonally_demoted:
        if state.mode == MODE_COOL and warm - cold > MODE_EXIT_KH:
            desired = MODE_COOL
        elif state.mode == MODE_HEAT and cold - warm > MODE_EXIT_KH:
            desired = MODE_HEAT

    return _elect(state, desired, now, "model", warm, cold)
