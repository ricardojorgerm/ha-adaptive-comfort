"""Decision engine: one pure tick from HouseSnapshot to zone commands.

The runtime (coordinator) builds a HouseSnapshot every 60 s and executes
the returned room-frame commands; ``head_frame.translate`` alone turns them
into per-head device setpoints (signed depth, drift offset as fallback).
"""

from __future__ import annotations

import dataclasses
from collections.abc import Collection, Iterable, Mapping
from dataclasses import dataclass, field

from . import comfort, cop_timing, direction, planning, plant, power, regime
from .cop_timing import (
    _apply_cop_widen_bands,
    _clear_cop_widen,
    _outside_base_band_on_widen_side,
    _update_cop_widen,
)
from .head_depth import (
    DEPTH_MAX_K,
    DEPTH_STEP_K,
    PARK_MARGIN_K,
    PARK_MARGIN_MAX_K,
    PARK_MARGIN_STEP_K,
    TRACK_DELTA_DEFAULT_K,
    TRACK_DELTA_MAX_K,
    TRACK_DELTA_MIN_K,
    TRACK_DELTA_STEP_K,
    HeadDepth,
    clamp_depth,
    quantize_depth,
    release_hold,
)
from .model import ZoneAction
from .park import (
    CLASSIFY_MIN_SAMPLES,
    LOAD_COVER_FRACTION,
    MARGIN_SETTLE_ALPHA,
    pick_depth_k,
    usable_residual_bin,
)
from .plant import GuardLimits, GuardResult, record_transition, transition_allowed
from .regime import (
    NIGHT_START_H,
    _apply_regime_dwell,
    _is_night,
    _select_regime,
)
from .types import (
    MODE_AUTO,
    MODE_COOL,
    MODE_FAN,
    MODE_HEAT,
    MODE_OFF,
    PRESET_AWAY,
    PRESET_BOOST,
    PRESET_ECO,
    PRESET_MANUAL,
    PRESET_NONE,
    STATE_FAN_ONLY,
    STATE_HEATING,
    Command,
    ControllerState,
    Decision,
    DirectionStatus,
    HouseSnapshot,
    Settings,
    ZoneSnapshot,
    conditioning_mode,
)

# Re-export extracted names so tests keep importing via controller.
COP_ADVANTAGE_ENTER = cop_timing.COP_ADVANTAGE_ENTER
COP_ADVANTAGE_EXIT = cop_timing.COP_ADVANTAGE_EXIT
COP_TIMING_LOOKAHEAD_H = cop_timing.COP_TIMING_LOOKAHEAD_H
COP_WIDEN_MAX_K = cop_timing.COP_WIDEN_MAX_K
DEFAULT_BAND_COP_COOL = cop_timing.DEFAULT_BAND_COP_COOL
_arbitrage_ratios = cop_timing._arbitrage_ratios
_band_cop = cop_timing._band_cop
_forecast_cop_arbitrage = cop_timing._forecast_cop_arbitrage
MAX_MODE_CHANGES_PER_H = plant.MAX_MODE_CHANGES_PER_H
ZONE_CHATTER_S = plant.ZONE_CHATTER_S
NIGHT_END_H = regime.NIGHT_END_H
NIGHT_SKIP_CONT_K = regime.NIGHT_SKIP_CONT_K
NIGHT_VENT_MARGIN_K = regime.NIGHT_VENT_MARGIN_K
REGIME_CONT_LOAD_FRACTION = regime.REGIME_CONT_LOAD_FRACTION
REGIME_DWELL_S = regime.REGIME_DWELL_S
REGIME_FLOOR_PER_HEAD_THERMAL_W = regime.REGIME_FLOOR_PER_HEAD_THERMAL_W
REGIME_VENT_MARGIN_K = regime.REGIME_VENT_MARGIN_K

PREDICT_MARGIN_K = 0.1
SHED_ACTION_SPACING_S = 30.0
SHED_URGENT_SPACING_S = 3.0
COMMAND_SPACING_S = 180.0
SETPOINT_EPSILON_K = 0.25
# Earliest re-send of a chase whose heads flag ``reanchor_due`` (the adapter
# owns the device-frame epsilon). Positive park depth never re-anchors: a
# re-issued SP = internal + margin on a falling supply-air reading is a
# descending ladder (West 22.9→21.0).
HEAD_REANCHOR_MIN_S = 60.0
# Zones normally exit demand at the band floor, so a freshly parked room sits
# AT lo by construction. The overcorrection release must therefore sit a
# buffer BELOW the floor - otherwise every park dies on its first tick (as
# observed in the field: samples stayed 0 and probes burned their budget).
PARK_OVERCOOL_BUFFER_K = 0.4
# A probe that never produced an observation should be cheap to retry.
PARK_PROBE_RETRY_S = 1800.0
# Pre-sleep window: bank a quiet-night zone to the conditioning hold edge
# of the existing band (cool lo / heat hi), then night prefers other zones.
QUIET_NIGHT_BANK_H = 2.0
# Sleeper-only extra half-band while deferred (center fixed). Cover and
# pre-sleep bank keep the tight band; 0.5 K is the missing-coil slack.
QUIET_NIGHT_WIDEN_K = 0.5
COP_ADVANCE_HORIZON_H = 4.0  # predictive entry may look this far when advancing
COP_DEFER_HORIZON_H = 1.0  # defer: only near breaches fire predictively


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


# Enter each park one step below the learned preferred depth (still >=
# PARK_MARGIN_K so the setpoint stays on the park side of the internal
# reading). Re-proves the hold without overshooting from a stale high-water.
PARK_ENTRY_UNDERSHOOT_K = PARK_MARGIN_STEP_K
# Room movement in the conditioning direction that counts as "the head is
# not keeping temperature by itself" while parked (per margin decision).
PARK_ADAPT_EPS_K = 0.1
PARK_MIN_DWELL_S = 600.0
PARK_PROBE_S = 900.0
PARK_PROBE_SPACING_S = 6.0 * 3600.0
# Residual output must plausibly carry the zone's standing load to justify
# exploitation-parking instead of a plain off.
PARK_LOAD_COVER_FRACTION = LOAD_COVER_FRACTION
COP_TABLE_ADVANTAGE = 1.05
# Tevap-loading extra coils: need a clear banded COP gain vs N, not the
# weaker consolidate/spread 1.05. Missing keys → do not recruit.
COP_TEVAP_ADVANTAGE = 1.15
TEVAP_STARTS_MAX = 1.5
# Zero-hold then one park step. Never chase — the coil is the point.
TEVAP_HOLD_MAX_K = DEPTH_STEP_K


def _cop_n_pair(
    snap: HouseSnapshot, n_demand: int, n_spread: int
) -> tuple[float | None, float | None]:
    """Demand vs demand+helpers COP from the live outdoor band only.

    Unbanded head-count COP is diagnostic (N confounded with weather) and
    must not decide spread vs consolidate.
    """
    banded = snap.cop_by_head_count_banded
    if not banded:
        return None, None
    return banded.get(n_demand), banded.get(n_spread)


def _cop_tevap_gate(snap: HouseSnapshot, n_from: int, n_to: int) -> bool:
    """True when live-band COP at n_to beats n_from by COP_TEVAP_ADVANTAGE."""
    if n_to <= n_from:
        return False
    cop_from, cop_to = _cop_n_pair(snap, n_from, n_to)
    return (
        cop_from is not None
        and cop_to is not None
        and cop_from > 0.0
        and cop_to >= cop_from * COP_TEVAP_ADVANTAGE
    )


def _zone_head_count(zones: list[ZoneSnapshot], ids: set[str]) -> int:
    return sum(z.n_rooms for z in zones if z.zone_id in ids)


def _residual_hold_ids(zones: list[ZoneSnapshot], state: ControllerState) -> set[str]:
    """Parked coils that still look like compression (not fan-type / idle)."""
    ids: set[str] = set()
    for zone in zones:
        if zone.zone_id in state.shed:
            continue
        if zone.zone_id not in state.zone_parked_since:
            continue
        if zone.park_current_is_fan_type is True or zone.park_residuals is False:
            continue
        ids.add(zone.zone_id)
    return ids


def _tevap_sibling_loaded(
    live_demand: list[ZoneSnapshot],
    pack_ids: Collection[str],
    helpers: list[ZoneSnapshot],
    zones: list[ZoneSnapshot],
    state: ControllerState,
) -> bool:
    """True when a sibling is in demand, helper, or residual (compressing) hold."""
    return bool(live_demand or pack_ids or helpers or _residual_hold_ids(zones, state))


def _pick_tevap_helpers(
    ctx: _Context,
    state: ControllerState,
    taken: Collection[str],
    n_now: int,
    *,
    quiet_ids: Collection[str],
    energy_save: bool,
    energy_wait: bool,
) -> list[ZoneSnapshot]:
    """Off (or already Tevap-on) coils whose job is evaporator area, not the room.

    Eligible at the far edge and despite free-ride, in-band including
    at-floor but never past the overcool buffer. Quiet-night zones stay
    out. Missing banded COP keys, Eco/Away, and the starts/overshoot
    rollback all refuse.
    """
    snap = ctx.snap
    mode = ctx.mode
    if (
        not ctx.settings.coordination
        or energy_save
        or energy_wait
        or ctx.settings.hvac_mode not in (MODE_AUTO, mode)
        or not ctx.conditioning
        or state.tevap_blocked
    ):
        return []
    if snap.starts_per_hour is not None and snap.starts_per_hour > TEVAP_STARTS_MAX:
        return []
    candidates = [
        z
        for z in ctx.zones
        if z.zone_id not in taken
        and z.zone_id not in quiet_ids
        and z.zone_id not in state.shed
        and _park_ok_now(z, *ctx.bands.active[z.zone_id], mode)
        and not ctx.overshoot[z.zone_id]
    ]
    if not candidates:
        return []
    candidates.sort(key=lambda z: (not (z.is_on or state.zone_on.get(z.zone_id, False)), z.zone_id))
    extra = sum(z.n_rooms for z in candidates)
    if _cop_tevap_gate(snap, n_now, n_now + extra):
        return candidates
    picked: list[ZoneSnapshot] = []
    n = n_now
    for zone in candidates:
        nxt = n + zone.n_rooms
        if _cop_tevap_gate(snap, n, nxt):
            picked.append(zone)
            n = nxt
    return picked


def _energy_save_preset(preset: str) -> bool:
    return preset in (PRESET_ECO, PRESET_AWAY)


def _same_mode_override(zone: ZoneSnapshot, lo: float, hi: float, mode: str) -> bool:
    """True when the room is past OVERRIDE_DELTA_K on the demand side."""
    if zone.temp is None:
        return False
    if mode == MODE_COOL:
        return zone.temp > hi + comfort.OVERRIDE_DELTA_K
    if mode == MODE_HEAT:
        return zone.temp < lo - comfort.OVERRIDE_DELTA_K
    return False


def _extended_cover_band(
    s: Settings,
    zone: ZoneSnapshot,
    lo: float,
    hi: float,
    mode: str,
) -> tuple[float, float]:
    """Cover far-edge: vacant-widen slack on the conditioning side if occupied."""
    ext_lo, ext_hi = lo, hi
    if comfort.effective_zone_occupied(s, zone.occupied) is not False:
        if mode == MODE_COOL:
            ext_lo -= comfort.UNOCCUPIED_WIDEN_K
        elif mode == MODE_HEAT:
            ext_hi += comfort.UNOCCUPIED_WIDEN_K
    return comfort.clamp_to_envelope(ext_lo, ext_hi, s)


def _depth_chase_cap_k(snap: HouseSnapshot, n_heads: int, in_band: bool) -> float:
    """In-band pack: shallow chase unless cop_by_depth says a deeper bin wins."""
    if n_heads < 2 or not in_band:
        return TRACK_DELTA_MAX_K
    table = snap.cop_by_depth
    if not table:
        return TRACK_DELTA_MIN_K
    shallow = table.get(-TRACK_DELTA_MIN_K)
    best = TRACK_DELTA_MIN_K
    best_cop = shallow
    for depth, cop in table.items():
        if depth >= 0.0:
            continue
        chase = abs(depth)
        if best_cop is None or cop > best_cop * COP_TABLE_ADVANTAGE:
            best_cop = cop
            best = min(max(chase, TRACK_DELTA_MIN_K), TRACK_DELTA_MAX_K)
    return best


def _compressing_hold_k(zone: ZoneSnapshot) -> float:
    """Slow-walk ceiling: deepest still-compressing depth, not residual-edge.

    Unmapped heads may walk toward DEPTH_MAX; a live fan-type read steps back.
    """
    if zone.park_residual_max_margin_k is not None:
        cap = max(0.0, float(zone.park_residual_max_margin_k))
    else:
        cap = DEPTH_MAX_K
    fan = zone.park_fan_type_min_margin_k
    if fan is not None and fan > 0.0:
        cap = min(cap, float(fan) - DEPTH_STEP_K)
    return max(0.0, quantize_depth(cap))


# Helper park walk: 0 → 0.5 → 1.0 → 1.5 … per re-anchor. Stop deepening
# when the room is stable; deepen when the far edge is arriving fast, but
# only while the next step still looks like compression. Prefer lingering
# in-band over peeling off.
HELPER_STABLE_K = 0.1
HELPER_EDGE_FAST_S = 45.0 * 60.0


def _far_edge_slack_k(zone: ZoneSnapshot, lo: float, hi: float, mode: str) -> float | None:
    if zone.temp is None:
        return None
    if mode == MODE_COOL:
        return zone.temp - lo
    if mode == MODE_HEAT:
        return hi - zone.temp
    return None


def _helper_toward_far_edge_k(zone: ZoneSnapshot, ref: float | None, mode: str) -> float:
    if zone.temp is None or ref is None:
        return 0.0
    if mode == MODE_COOL:
        return ref - zone.temp
    if mode == MODE_HEAT:
        return zone.temp - ref
    return 0.0


def _helper_too_fast_to_edge(
    zone: ZoneSnapshot,
    lo: float,
    hi: float,
    mode: str,
    toward_k: float,
    dt_s: float,
) -> bool:
    slack = _far_edge_slack_k(zone, lo, hi, mode)
    if slack is None:
        return False
    if zone.pred_60m is not None and comfort.forecast_trusted(zone):
        if mode == MODE_COOL and zone.pred_60m <= lo + 0.2:
            return True
        if mode == MODE_HEAT and zone.pred_60m >= hi - 0.2:
            return True
    if toward_k <= HELPER_STABLE_K or dt_s <= 1.0:
        return False
    rate = toward_k / dt_s
    if rate <= 1e-9:
        return False
    return (slack / rate) < HELPER_EDGE_FAST_S


def _helper_still_compressing(zone: ZoneSnapshot, depth_k: float) -> bool:
    if depth_k <= 0.0:
        return True
    if zone.park_current_is_fan_type is True:
        return False
    return not _extraction_none_at_depth(zone, depth_k)


def _helper_walk_depth(
    state: ControllerState,
    zone: ZoneSnapshot,
    lo: float,
    hi: float,
    mode: str,
    now: float,
    *,
    max_depth_k: float | None = None,
    adapt: bool = True,
) -> float:
    """0, then +0.5 K per re-anchor while useful; hold when stable.

    First command is zero-hold (SP = live reading). The next re-anchor
    enters park at +0.5 K. Further steps only if the room is still moving
    toward the far edge (or arriving too fast) and the next bin should
    still compress. Stable in-band helpers stay put so the pack can linger.
    Tevap-loading helpers pass ``max_depth_k=TEVAP_HOLD_MAX_K`` so they
    never chase and never walk past one park step. ``adapt=False`` (a
    same-sample callback) holds the current step.
    """
    zid = zone.zone_id
    cap = _compressing_hold_k(zone)
    if max_depth_k is not None:
        cap = min(cap, max(0.0, float(max_depth_k)))
    current = state.zone_head_depth_k.get(zid)
    last = state.zone_last_cmd.get(zid, 0.0)
    ref = state.zone_park_ref.get(zid)
    if current is not None and max_depth_k is not None:
        current = min(max(current, 0.0), cap)
    if current is None:
        if zone.temp is not None:
            state.zone_park_ref[zid] = zone.temp
        return 0.0
    if not adapt or last <= 0.0 or now - last < COMMAND_SPACING_S:
        return current
    toward = _helper_toward_far_edge_k(zone, ref, mode)
    dt_s = now - last
    too_fast = _helper_too_fast_to_edge(zone, lo, hi, mode, toward, dt_s)
    stable = toward <= HELPER_STABLE_K
    stepped = current
    nxt = min(current + DEPTH_STEP_K, cap)
    if not _helper_still_compressing(zone, current) and current > 0.0:
        stepped = max(current - DEPTH_STEP_K, 0.0)
    elif current < DEPTH_STEP_K - 1e-9 and _helper_still_compressing(zone, DEPTH_STEP_K):
        stepped = min(DEPTH_STEP_K, cap)
    elif stable and not too_fast:
        stepped = current
    elif _helper_still_compressing(zone, nxt):
        stepped = nxt
    else:
        stepped = current
    if zone.temp is not None:
        state.zone_park_ref[zid] = zone.temp
    return stepped


def _pack_residual_ids(
    zones: list[ZoneSnapshot],
    bands: dict[str, tuple[float, float]],
    mode: str,
    state: ControllerState,
    *,
    energy_wait: bool,
    consolidated: bool,
    demand: list[ZoneSnapshot],
    helpers: list[ZoneSnapshot],
    coordination: bool,
    energy_save: bool,
) -> set[str]:
    """In-band already-on coils that should residual-park together.

    Demand and helpers stay on tracking (want_on). Satisfied extras that
    have left those sets park so N and Tevap stay high: N≥2 after the
    burst, or a single in-band leftover while Eco/Away still has demand.
    Solo leftovers with nobody in demand still drop unless
    prefer_continuous elects them as the N=1 anchor. Fan-type members
    drop when another residual coil is already in the pack. Off when
    coordination is down, energy-wait (start gate), or learned consolidate.
    """
    if not coordination or energy_wait or consolidated or mode not in (MODE_HEAT, MODE_COOL):
        return set()
    taken = {z.zone_id for z in demand} | {z.zone_id for z in helpers}
    members: list[ZoneSnapshot] = []
    for zone in zones:
        if zone.zone_id in taken or not zone.enabled or zone.temp is None:
            continue
        currently = zone.is_on or state.zone_on.get(zone.zone_id, False)
        if not currently:
            continue
        lo, hi = bands[zone.zone_id]
        if _reached_far_edge(zone, lo, hi, mode):
            continue
        if not _park_ok_now(zone, lo, hi, mode):
            continue
        members.append(zone)
    residual = {z.zone_id for z in members if z.park_residuals is True}
    if residual:
        members = [z for z in members if z.park_current_is_fan_type is not True]
    ids = {z.zone_id for z in members}
    if len(ids) >= 2:
        return ids
    if ids and demand and energy_save:
        return ids
    return set()


# Fan assist: a multi-split head cannot run opposite to the shared mode, but
# fan-only mixing can nudge an out-of-band room using house air. Running the
# fan over a wet coil re-evaporates condensate accumulated while cooling
# (latent-heat inefficiency: the moisture must be removed again later), so
# fan assist waits for the coil to dry after the last cooling run.
COIL_DRY_S = 30.0 * 60.0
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
# Sibling-sustain: EWMA in-band ratio while a rider zone free-rides a
# conditioning sibling. Opportunistic observation only - see
# _update_sibling_sustain / _sibling_sustain_ok.
SIBLING_SUSTAIN_ALPHA = 0.2
SIBLING_SUSTAIN_MIN_SAMPLES = 6
SIBLING_SUSTAIN_MIN_RATIO = 0.6
# Mixing free-ride for out-of-band rooms: free-float (heads off, house
# mixing included) must enter the band within this many hours — hold-load
# cover alone is not enough (that only stops drift, it does not pull down).
FREE_RIDE_PULL_HORIZON_H = 3
# Transport grace: cold/warm air from a sibling takes minutes to reach a
# far room. While the youngest conditioning sibling is still this young,
# permit free-ride on hold-cover alone so we do not recruit a head for a
# lag that mixing is about to clear.
FREE_RIDE_TRANSPORT_GRACE_S = 900.0


def quantize_setpoint(
    value: float,
    minimum: float = 16.0,
    maximum: float = 30.0,
    step: float = 0.5,
) -> float:
    """Round to the device's temperature step, clamped to device limits."""
    step = 0.5 if step is None or step <= 0.0 else float(step)
    rounded = round(value / step) * step
    # Avoid binary float dust (e.g. 22.0000000002) before HA serialises.
    decimals = max(0, min(4, len(f"{step:.4f}".rstrip("0").split(".")[-1])))
    rounded = round(rounded, decimals)
    return min(max(rounded, minimum), maximum)


def _comfort_error(zone: ZoneSnapshot, center: float, mode: str) -> float:
    """How much the zone needs conditioning in the mode direction (K, >=0)."""
    if zone.temp is None:
        return 0.0
    if mode == MODE_COOL:
        return max(0.0, zone.temp - center)
    if mode == MODE_HEAT:
        return max(0.0, center - zone.temp)
    return 0.0


def _prediction_horizon_h(min_on_min: float, cop_timing: str = "none") -> float:
    """How far inaction is scored (h). COP advance/defer stretch this only."""
    min_on_h = max(min_on_min / 60.0, 1.0 / 60.0)
    horizon = max(1.0, 2.0 * min_on_h)
    if cop_timing == "advance":
        horizon = max(horizon, COP_ADVANCE_HORIZON_H)
    elif cop_timing == "defer":
        horizon = min(horizon, max(min_on_h, COP_DEFER_HORIZON_H))
    return horizon


def _predicted_excursion(
    zone: ZoneSnapshot, lo: float, hi: float, horizon_h: float
) -> comfort.Excursion:
    """Trusted free-float excursion over ``[0, horizon_h]`` (one integrator, M1/M4)."""
    if not comfort.forecast_trusted(zone):
        return comfort.Excursion()
    return comfort.band_excursion(zone.free_float, lo, hi, horizon_h)


def _prediction_justifies_run(
    zone: ZoneSnapshot,
    lo: float,
    hi: float,
    mode: str,
    min_on_min: float,
    cop_timing: str = "none",
) -> bool:
    """True when the trusted free-float breaches by ``PREDICT_MARGIN_K`` within the horizon.

    Breach and peak are judged over the same bounded horizon (M1): a remote
    peak cannot justify a start beside a tiny near-term nick. COP timing
    stretches (advance) or shortens (defer) that horizon.
    """
    excursion = _predicted_excursion(zone, lo, hi, _prediction_horizon_h(min_on_min, cop_timing))
    peak = excursion.peak_warm_k if mode == MODE_COOL else excursion.peak_cold_k
    return peak >= PREDICT_MARGIN_K


def _wants_conditioning(
    zone: ZoneSnapshot,
    lo: float,
    hi: float,
    mode: str,
    min_on_min: float = 20.0,
    cop_timing: str = "none",
) -> bool:
    """Observed demand outside the band; trusted prediction inside it.

    Far-edge (cool temp≤lo / heat temp≥hi) is already overshoot — do not keep
    digging. A present breach is demand: whether a minimum run is worth it
    is the planner's start-timing decision, not a constant-rate overlay.
    In-band, a trusted forecast may start early (COP advance).
    """
    if zone.temp is None:
        return False
    if mode == MODE_COOL:
        if zone.temp <= lo:
            return False
        present_oob = zone.temp > hi
    elif mode == MODE_HEAT:
        if zone.temp >= hi:
            return False
        present_oob = zone.temp < lo
    else:
        return False
    return present_oob or _prediction_justifies_run(zone, lo, hi, mode, min_on_min, cop_timing)


def _predicted_oob_s(
    zone: ZoneSnapshot, lo: float, hi: float, mode: str, horizon_h: float
) -> float:
    """Seconds the trusted free-float spends past ``mode``'s edge within the horizon."""
    excursion = _predicted_excursion(zone, lo, hi, horizon_h)
    return 3600.0 * (excursion.warm_h if mode == MODE_COOL else excursion.cold_h)


def _reached_far_edge(zone: ZoneSnapshot, lo: float, hi: float, mode: str) -> bool:
    """True when further conditioning would push the zone out the other side."""
    if zone.temp is None:
        return True
    if mode == MODE_COOL:
        return zone.temp <= lo
    if mode == MODE_HEAT:
        return zone.temp >= hi
    return True


def _park_ok_now(zone: ZoneSnapshot, lo: float, hi: float, pmode: str | None) -> bool:
    """Park is keep-temperature only: never while the room still needs pull-down."""
    if zone.temp is None or pmode not in (MODE_HEAT, MODE_COOL):
        return False
    return zone.temp <= hi if pmode == MODE_COOL else zone.temp >= lo


def _park_exploit_ok(zone: ZoneSnapshot, mode: str) -> bool:
    """Known residual head whose parked output plausibly carries the standing load.

    park_extraction_w is sensed-room / per-head; standing_load_w is zone-total
    (x n_rooms). Compare in the per-room frame so mirrored zones are not
    falsely judged unable to cover their load.
    """
    if zone.park_residuals is not True:
        return False
    if zone.park_extraction_w is None:
        return False
    if zone.standing_load_w is None:
        # No load estimate: residual hold while satisfied is still calmer than
        # off/on cycling, accept.
        return True
    per_room_load = zone.standing_load_w / max(1, zone.n_rooms)
    return zone.park_extraction_w >= PARK_LOAD_COVER_FRACTION * per_room_load


def _command_with_depth(
    zid: str,
    mode: str,
    setpoint: float | None,
    reason: str,
    depth_k: float,
) -> Command:
    """Build a Command from signed head depth (cool: SP = internal + depth)."""
    d = float(depth_k)
    if d > 0.0:
        return Command(zid, mode, setpoint, reason, head_depth_k=d)
    if d < 0.0:
        return Command(
            zid,
            mode,
            setpoint,
            reason,
            track_delta=-d,
            head_depth_k=d,
        )
    return Command(zid, mode, setpoint, reason, head_depth_k=0.0)


def _reanchor_due(zone: ZoneSnapshot) -> bool:
    """Some available head's device setpoint left its commanded depth.

    The adapter's translator sets ``reanchor_due`` per physical head, so
    opposite errors on mirrored heads never cancel.
    """
    return any(h.available and h.reanchor_due for h in zone.heads)


def _depth_saturated(zone: ZoneSnapshot) -> bool:
    """A head cannot realize its commanded depth (device limits)."""
    return any(h.available and h.saturated for h in zone.heads)


def _depth_command_due(
    state: ControllerState,
    zid: str,
    now: float,
    zone: ZoneSnapshot,
    depth_k: float | None,
    mode: str,
    *,
    force: bool = False,
) -> bool:
    """Emit a depth command on spacing (chase only), forced change, or chase drift.

    Positive park depth is a frozen hold: the adapter keeps each head's
    device setpoint, so re-sending would gain nothing. Depth steps still
    emit via ``force`` (margin escalate, coil-wet walk). Chase drift comes
    from the per-head ``reanchor_due`` flags.
    """
    if force:
        return True
    if depth_k is not None and depth_k > 0.0:
        return False
    last = state.zone_last_cmd.get(zid, 0.0)
    elapsed = now - last
    if elapsed >= COMMAND_SPACING_S:
        return True
    return (
        depth_k is not None
        and depth_k < 0.0
        and mode in (MODE_HEAT, MODE_COOL)
        and elapsed >= HEAD_REANCHOR_MIN_S
        and _reanchor_due(zone)
    )


def _mapped_without_residual(zone: ZoneSnapshot) -> bool:
    """Hysteresis map has samples but no residual bin (idle / unknown only)."""
    if zone.park_residual_max_margin_k is not None:
        return False
    has_samples = False
    for entry in (zone.park_margin_bins or {}).values():
        if len(entry) < 3 or int(entry[2]) < CLASSIFY_MIN_SAMPLES:
            continue
        has_samples = True
        if usable_residual_bin(float(entry[0]), float(entry[1]), float(entry[2])):
            return False
    return has_samples


def _hysteresis_ceiling_k(zone: ZoneSnapshot) -> float:
    """Over-conditioning extreme: deepest still COP/residual-useful depth.

    When the residual map has a proven max (or edge), that caps escalation —
    deeper is COP-useless fan-type hold. While unclassified / unmapped,
    allow full ``DEPTH_MAX_K`` so a session can still learn by probing up.
    Preferred is an *entry* hint, not this ceiling.
    """
    if zone.park_residual_max_margin_k is not None:
        return min(quantize_depth(zone.park_residual_max_margin_k), DEPTH_MAX_K)
    if _mapped_without_residual(zone):
        return PARK_MARGIN_K
    if zone.park_residual_edge_k is not None:
        return min(quantize_depth(zone.park_residual_edge_k), DEPTH_MAX_K)
    return DEPTH_MAX_K


def _unintentional_overshoot(
    zone: ZoneSnapshot,
    mode: str,
    base_lo: float,
    base_hi: float,
    *,
    timing: str,
    widen_k: float,
) -> bool:
    """True when the room is past the unwidened far edge for no banked reason.

    COP-advance sitting between the tight and widened edge is intentional.
    Below the tight floor (cool) / above the tight ceiling (heat) by the
    overcool buffer is not.
    """
    if zone.temp is None or mode not in (MODE_HEAT, MODE_COOL):
        return False
    if mode == MODE_COOL:
        if zone.temp > base_lo - PARK_OVERCOOL_BUFFER_K:
            return False
        banked = timing == "advance" and widen_k > 0.0 and zone.temp >= base_lo - widen_k
        return not banked
    if zone.temp < base_hi + PARK_OVERCOOL_BUFFER_K:
        return False
    banked = timing == "advance" and widen_k > 0.0 and zone.temp <= base_hi + widen_k
    return not banked


def _overshoot_ceiling_k(zone: ZoneSnapshot, depth_k: float, *, walk: bool) -> float:
    """Lift the learned ceiling only while unintentional overshoot can still deepen."""
    mapped = _hysteresis_ceiling_k(zone)
    if not walk:
        return mapped
    # Live fan-type is the electrical stop. A mapped idle bin at this depth
    # is why we walk — West's 0.5 K shelf was "idle" while the head still
    # compressed as SP followed a falling internal.
    if zone.park_current_is_fan_type is True:
        return max(mapped, quantize_depth(depth_k))
    return DEPTH_MAX_K


def _extraction_none_at_depth(zone: ZoneSnapshot, depth_k: float) -> bool:
    """True when this positive depth is not moving useful heat / not compressing."""
    if depth_k <= 0.0:
        return False
    if zone.park_current_is_fan_type is True:
        return True
    if zone.park_residuals is False:
        return True
    from .park import CLASSIFY_MIN_SAMPLES, IDLE_MAX_W, RESIDUAL_HOLD_DUTY_MIN, margin_bin

    b = margin_bin(depth_k)
    if b is None:
        return False
    entry = (zone.park_margin_bins or {}).get(b)
    if entry is None or entry[2] < CLASSIFY_MIN_SAMPLES:
        return False
    return entry[1] < RESIDUAL_HOLD_DUTY_MIN or float(entry[0]) <= IDLE_MAX_W


def _shallower_depth_useful(
    zone: ZoneSnapshot,
    depth_k: float,
    *,
    want_conditioning: bool,
    mixing_covered: bool,
) -> bool:
    """Can a lower depth restore compression / useful in-band work?"""
    if mixing_covered and not want_conditioning:
        return False
    from .park import CLASSIFY_MIN_SAMPLES, IDLE_MAX_W, RESIDUAL_HOLD_DUTY_MIN

    for key, (ext, duty, n) in (zone.park_margin_bins or {}).items():
        try:
            m = float(key)
        except (TypeError, ValueError):
            continue
        if (
            m < depth_k - 1e-9
            and n >= CLASSIFY_MIN_SAMPLES
            and duty >= RESIDUAL_HOLD_DUTY_MIN
            and float(ext) > IDLE_MAX_W
        ):
            return True
    # Chase / zero always available when the zone still wants conditioning.
    return want_conditioning


def _adapt_head_depth_k(
    state: ControllerState,
    zid: str,
    zone: ZoneSnapshot,
    mode: str,
    depth_k: float,
    *,
    want_conditioning: bool,
    mixing_covered: bool = False,
    pull_down: bool = False,
    overshoot_walk: bool = False,
    adapt: bool = True,
) -> tuple[float, bool, bool]:
    """Signed depth adapt. Returns ``(depth, changed, should_off)``.

    Under-conditioning lowers depth through 0 into chase, floored at the
    live tracking chase on the 0.5 grid (``-_chase_floor_k``). Over-
    conditioning raises depth only up to the deepest still COP/residual-
    useful hold (``_hysteresis_ceiling_k``). When extraction is ~none at
    this depth, step down only if a shallower depth can restore useful
    work; otherwise ``should_off`` (future overcooling / no need).
    ``adapt=False`` (a same-sample callback) only clamps.
    """
    floor = HeadDepth(state, zid).chase_floor
    ceiling = _overshoot_ceiling_k(zone, depth_k, walk=overshoot_walk)
    depth = clamp_depth(depth_k, floor, ceiling)
    if not adapt or zone.temp is None or mode not in (MODE_HEAT, MODE_COOL):
        return depth, False, False
    if pull_down:
        # Fast path toward the chase floor when the near edge is breached.
        target = clamp_depth(min(depth, floor), floor, ceiling)
        if abs(target - depth) > 1e-9:
            state.zone_park_ref[zid] = zone.temp
            return target, True, False
        return depth, False, False

    ref = state.zone_park_ref.get(zid)
    if ref is None:
        state.zone_park_ref[zid] = zone.temp
        return depth, False, False
    moved = ref - zone.temp if mode == MODE_COOL else zone.temp - ref
    changed = False
    should_off = False
    if moved >= PARK_ADAPT_EPS_K:
        # Over-holding: raise depth toward the COP-useful ceiling, then hold
        # there (keep-temp). Far-edge overcorrection is the caller's job —
        # do not soft-release merely because we are already at useful max.
        if depth < ceiling - 1e-9:
            depth = clamp_depth(depth + DEPTH_STEP_K, floor, ceiling)
            changed = True
            if depth > 0.0:
                _raise_park_preferred(state, zid, depth)
        state.zone_park_ref[zid] = zone.temp
    elif moved <= -PARK_ADAPT_EPS_K:
        # Under-holding / load side: step toward chase floor only.
        none = _extraction_none_at_depth(zone, depth)
        if none and not _shallower_depth_useful(
            zone, depth, want_conditioning=want_conditioning, mixing_covered=mixing_covered
        ):
            # Unintentional overshoot: stay at this depth (retrain), do not
            # fall through into chase. Normal path may idle.
            if not overshoot_walk:
                should_off = True
            state.zone_park_ref[zid] = zone.temp
        else:
            new_depth = clamp_depth(depth - DEPTH_STEP_K, floor, ceiling)
            if abs(new_depth - depth) > 1e-9:
                depth = new_depth
                changed = True
            elif not want_conditioning and none and depth <= floor + 1e-9:
                # Already at chase floor with no useful shallower depth.
                should_off = True
            state.zone_park_ref[zid] = zone.temp
    return depth, changed, should_off


def _park_preferred(zone: ZoneSnapshot, state: ControllerState) -> float:
    """Learned park depth for this zone, falling back to the base margin.

    Once the hysteresis map has found a residual-hold depth (deepest margin
    still meaningfully compressing, just before the dead-band edge), prefer
    that: it is real compressor output at the cheapest depth that gives it,
    ranked above a fan-type hold (fan running, no output) or a stale default.
    """
    zid = zone.zone_id
    if zid in state.zone_park_preferred:
        pref = state.zone_park_preferred[zid]
    elif zone.park_residual_edge_k is not None:
        pref = min(max(zone.park_residual_edge_k, PARK_MARGIN_K), PARK_MARGIN_MAX_K)
    elif zone.park_preferred_margin_k is not None:
        pref = zone.park_preferred_margin_k
    else:
        pref = PARK_MARGIN_K
    cap = zone.park_residual_max_margin_k
    if cap is not None:
        pref = min(pref, max(float(cap), PARK_MARGIN_K))
    elif _mapped_without_residual(zone):
        pref = min(pref, PARK_MARGIN_K)
    return pref


def _park_entry_margin(zone: ZoneSnapshot, state: ControllerState) -> float:
    """Park entry depth: learned residual-hold edge when mapped, else preferred - undershoot.

    Deliberately does not fall back to fan_type_min_margin_k here: a fan-type
    depth exploits nothing (fan running, no compression), so entry prefers
    either a proven residual-hold depth or the undershoot-from-preferred
    probe, never the fan-type shelf.
    """
    if zone.park_residual_edge_k is not None:
        # Land at the deepest depth still proven to compress; undershooting
        # further would give up real output for no reason.
        return min(max(zone.park_residual_edge_k, PARK_MARGIN_K), PARK_MARGIN_MAX_K)
    preferred = _park_preferred(zone, state)
    return max(preferred - PARK_ENTRY_UNDERSHOOT_K, PARK_MARGIN_K)


def _raise_park_preferred(state: ControllerState, zid: str, margin: float) -> None:
    """High-water: remember at least this depth for the next park entry."""
    prev = state.zone_park_preferred.get(zid, PARK_MARGIN_K)
    state.zone_park_preferred[zid] = max(prev, min(max(margin, PARK_MARGIN_K), PARK_MARGIN_MAX_K))


def _settle_park_preferred(state: ControllerState, zid: str, margin: float) -> None:
    """Blend preferred toward a margin that held without overcorrection."""
    prev = state.zone_park_preferred.get(zid, PARK_MARGIN_K)
    m = min(max(margin, PARK_MARGIN_K), PARK_MARGIN_MAX_K)
    state.zone_park_preferred[zid] = min(
        max(prev + MARGIN_SETTLE_ALPHA * (m - prev), PARK_MARGIN_K), PARK_MARGIN_MAX_K
    )


def _opposite_deviation(zone: ZoneSnapshot, lo: float, hi: float, mode: str) -> float:
    """How far the zone is out of band *against* the dominant mode (K, >=0)."""
    if zone.temp is None:
        return 0.0
    if mode == MODE_COOL:
        return max(0.0, lo - zone.temp)
    if mode == MODE_HEAT:
        return max(0.0, zone.temp - hi)
    return 0.0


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


def _sibling_sustain_ok(state: ControllerState, rider_id: str, sibling_ids: list[str]) -> bool:
    """No history yet -> permissive. Learned-poor pairs veto the physical estimate.

    Never blocks purely for lack of data (asymmetric learning is fine, and a
    fresh install must not be denied the model's own physical estimate); a
    pair with enough samples showing the room does NOT actually stay in-band
    overrides an over-optimistic instantaneous mixing calculation.
    """
    data = state.sibling_sustain.get(rider_id)
    if not data:
        return True
    for sid in sibling_ids:
        entry = data.get(sid)
        if entry is None:
            continue
        ratio, samples = entry
        if samples >= SIBLING_SUSTAIN_MIN_SAMPLES and ratio < SIBLING_SUSTAIN_MIN_RATIO:
            return False
    return True


def _update_sibling_sustain(
    state: ControllerState,
    zones: list[ZoneSnapshot],
    mode: str,
    bands: dict[str, tuple[float, float]],
    want_on: dict[str, bool],
) -> None:
    """Observe (never force) whether a free-riding zone stays in-band.

    Ordered and asymmetric by construction: only zones that are already off
    and not wanted on are observed against zones that are actively
    conditioning right now. No reverse-direction probing is ever triggered.
    """
    if mode not in (MODE_HEAT, MODE_COOL):
        return
    conditioning = [z.zone_id for z in zones if z.is_on]
    if not conditioning:
        return
    for zone in zones:
        zid = zone.zone_id
        if zone.is_on or want_on.get(zid) or zone.temp is None:
            continue
        lo, hi = bands.get(zid, (None, None))
        if lo is None or hi is None:
            continue
        in_band = lo <= zone.temp <= hi
        for sib in conditioning:
            if sib == zid:
                continue
            entry = state.sibling_sustain.setdefault(zid, {})
            ratio, samples = entry.get(sib, (1.0 if in_band else 0.0, 0))
            ratio += SIBLING_SUSTAIN_ALPHA * ((1.0 if in_band else 0.0) - ratio)
            entry[sib] = (ratio, samples + 1)


def _mixing_assist_covers_hold(zone: ZoneSnapshot, mode: str) -> bool:
    """True when instantaneous mixing flux covers hold (standing) load."""
    if zone.mixing_gain_w is None or zone.standing_load_w is None:
        return False
    if mode == MODE_COOL:
        assist_w = max(0.0, -zone.mixing_gain_w)
    elif mode == MODE_HEAT:
        assist_w = max(0.0, zone.mixing_gain_w)
    else:
        return False
    per_room_load = zone.standing_load_w / max(1, zone.n_rooms)
    return assist_w >= PARK_LOAD_COVER_FRACTION * per_room_load


def _mixing_will_condition(zone: ZoneSnapshot, lo: float, hi: float, mode: str) -> bool:
    """True when a trusted free-float enters the band on the conditioning side.

    Untrusted forecasts never shape a decision; the hold-load cover test
    stands alone then.
    """
    if not comfort.forecast_trusted(zone):
        return False
    # Skip hour 0 (current reading — already known OOB); score 1..horizon.
    for t in zone.free_float[1 : FREE_RIDE_PULL_HORIZON_H + 1]:
        if mode == MODE_COOL and t <= hi:
            return True
        if mode == MODE_HEAT and t >= lo:
            return True
    return False


def _mixing_transport_grace(
    state: ControllerState, conditioning_sibling_ids: list[str], now: float
) -> bool:
    """True while a conditioning sibling is still within transport grace.

    Far rooms lag the instantaneous mixing estimate: air has not arrived
    yet, so the rider looks hotter/colder than it will once the plume
    reaches it. Hold-cover during that window is enough to wait.
    """
    for sid in conditioning_sibling_ids:
        if not state.zone_on.get(sid, False):
            continue
        since = state.zone_since.get(sid, 0.0)
        if since > 0.0 and now - since < FREE_RIDE_TRANSPORT_GRACE_S:
            return True
    return False


def _mixing_free_rider(
    zone: ZoneSnapshot,
    mode: str,
    state: ControllerState,
    conditioning_sibling_ids: list[str],
    lo: float,
    hi: float,
    now: float,
) -> bool:
    """True when a conditioning sibling already covers this zone via mixing.

    In-band (conditioning-side): hold-load cover is enough — the room does
    not need pull-down. Out-of-band: mixing must *condition* (free-float
    enters the band within FREE_RIDE_PULL_HORIZON_H) or we are still inside
    FREE_RIDE_TRANSPORT_GRACE_S of a sibling start (air-travel leniency).
    Sibling-sustain history can veto an over-optimistic physical estimate.
    """
    if not conditioning_sibling_ids:
        return False
    if not _mixing_assist_covers_hold(zone, mode):
        return False
    if not _sibling_sustain_ok(state, zone.zone_id, conditioning_sibling_ids):
        return False
    # Conditioning-side in-band: cool temp≤hi / heat temp≥lo — hold is enough.
    if _park_ok_now(zone, lo, hi, mode):
        return True
    if _mixing_will_condition(zone, lo, hi, mode):
        return True
    return _mixing_transport_grace(state, conditioning_sibling_ids, now)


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


def _recent(clock: dict[str, float], zid: str, now: float, window_s: float) -> bool:
    last = clock.get(zid)
    return last is not None and now - last < window_s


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
    if needs_warmth and _recent(state.zone_last_heat, zone.zone_id, now, WARM_COIL_S):
        return 0.0
    return None


def _fan_session_ok(state: ControllerState, zid: str, deviation_k: float, now: float) -> bool:
    """Keep a fan only while its effect appears; cancel and back off otherwise."""
    if not state.zone_fan.get(zid):
        state.zone_fan_ref[zid] = (now, deviation_k)
        return True
    since, ref = state.zone_fan_ref.setdefault(zid, (now, deviation_k))
    if now - since < FAN_EFFECT_WINDOW_S:
        return True
    if ref - deviation_k >= FAN_EFFECT_MIN_K:
        state.zone_fan_ref[zid] = (now, deviation_k)
        return True
    state.zone_fan_ref.pop(zid, None)
    state.zone_fan_backoff[zid] = now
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
            or _recent(state.zone_last_cool, zid, now, COIL_DRY_S)
            or _recent(state.zone_fan_backoff, zid, now, FAN_BACKOFF_S)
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


def resolve_mode_inputs(snap: HouseSnapshot, mode: str) -> HouseSnapshot:
    """The snapshot carrying ``mode``'s direction-specific inputs (plan M6).

    Applied once after election, so COP ledgers and standing loads read by
    everything downstream belong to the elected direction;
    a direction without evidence gets none (priors), never the other season.
    """
    inputs = snap.inputs_for(mode)
    zones = [
        dataclasses.replace(z, standing_load_w=inputs.standing_load_w.get(z.zone_id))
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
    state.zone_track_delta.pop(zid, None)
    state.zone_last_setpoint.pop(zid, None)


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


def enter_manual(state: ControllerState, now: float, zones: Iterable[ZoneSnapshot] = ()) -> None:
    """Manual: the user owns the plant; drop every adaptive intention (§7).

    Releases holds (charging probe / abort clocks), tracking depth, fan
    assist, shedding and any pending reversal. Idempotent: the adapter calls
    it on the Manual edge and the tick keeps the state clean while Manual
    persists. Observations and estimators are unaffected.
    """
    by_id = {z.zone_id: z for z in zones}
    for zid in set(state.zone_parked_since) | set(state.zone_head_depth_k):
        release_hold(state, zid, now, by_id.get(zid))
    state.zone_track_delta.clear()
    state.zone_fan.clear()
    state.zone_fan_ref.clear()
    state.shed.clear()
    state.last_shed_action = 0.0
    state.tevap_active.clear()
    comfort.clear_override(state)


def disable_zone(
    state: ControllerState, zid: str, now: float, zone: ZoneSnapshot | None = None
) -> None:
    """A zone leaves adaptive control: drop its holds and adaptive bookkeeping.

    Actuation on the disable edge is the adapter's (never under Manual
    except hub Off); this only keeps state from latching a stale intention.
    """
    _release_direction(state, zid, now, zone)
    for book in (
        state.zone_fan,
        state.zone_fan_ref,
        state.shed,
        state.window_suggest_since,
        state.window_suggest_out_since,
    ):
        book.pop(zid, None)
    state.tevap_active.discard(zid)
    if state.anchor_zone == zid:
        state.anchor_zone = None
        state.anchor_since = 0.0
    if state.override_zone == zid:
        comfort.clear_override(state)


def _finish(
    commands: list[Command],
    state: ControllerState,
    diag: dict,
    window_suggestions: list[str],
    status: DirectionStatus,
    blocked: dict[str, GuardResult],
    review: planning.PlanReview | None = None,
) -> Decision:
    """Record what was dispatched and explain what was held."""
    for command in commands:
        state.zone_last_cmd_mode[command.zone_id] = command.hvac_mode
    diag["direction"] = dataclasses.asdict(status)
    diag["blocked"] = {zid: guard.as_dict() for zid, guard in blocked.items()}
    return Decision(
        commands,
        state,
        diag,
        window_suggestions,
        direction=status,
        blocked=blocked,
        planning_review=review,
    )


# -- receding-horizon planning seam (plan §7, §11 stage 6) ---------------------


def _planning_blocked(zones: list[ZoneSnapshot], mode: str, prev_mode: str) -> str | None:
    """Why no single-direction continuation can be planned this tick, if none can."""
    if mode not in (MODE_HEAT, MODE_COOL):
        return "idle"
    if prev_mode not in (mode, MODE_OFF):
        return "reversal"
    if any(z.head_mode not in (None, mode) for z in zones):
        return "direction_handoff"
    return None


def _plan_zone(
    snap: HouseSnapshot,
    state: ControllerState,
    zone: ZoneSnapshot,
    band: tuple[float, float],
    mode: str,
    *,
    wanted: bool,
    demand: bool,
    stages: frozenset[planning.Stage],
    equilibrium_k: float | None,
) -> planning.ZoneContext:
    """One zone as the planner sees it: observed action, this tick's baseline, limits."""
    s = snap.settings
    zid = zone.zone_id
    head = HeadDepth(state, zid)
    running = state.zone_on.get(zid, zone.is_on)
    run_now = ZoneAction.condition(head.chase_floor if head.current is None else head.current)
    start = ZoneAction.condition(head.chase_floor)
    last_cool = state.zone_last_cool.get(zid, 0.0)
    wet_s = max(0.0, last_cool + COIL_DRY_S - snap.now_ts) if last_cool > 0.0 else 0.0
    restrictions = (
        (planning.Restriction.SHED, zid in state.shed),
        (planning.Restriction.NO_HELPER, _quiet_night_active(s, zid, snap.local_hour, mode)),
        (planning.Restriction.COIL_WET, wet_s > 0.0),
        (planning.Restriction.SATURATED, _depth_saturated(zone)),
    )
    return planning.ZoneContext(
        zone_id=zid,
        n_rooms=zone.n_rooms,
        temp_c=zone.temp,
        bands=planning.BandSchedule.constant(planning.Band(*band)),
        occupied=comfort.effective_zone_occupied(s, zone.occupied),
        demand=demand,
        current=run_now if running else ZoneAction.off(),
        baseline=(run_now if running else start) if wanted else ZoneAction.off(),
        clock=plant.zone_clock(state, zid, on=running),
        chase_floor_k=head.chase_floor,
        restrictions=frozenset(r for r, hit in restrictions if hit),
        stages=stages,
        equilibrium_depth_k=equilibrium_k,
        coil_wet_until_s=wet_s,
    )


def _review_plan(
    ctx: _Context,
    state: ControllerState,
    planner: planning.PlanningInputs,
    want_on: Mapping[str, bool],
    demand_ids: Collection[str],
) -> planning.PlanReview:
    """Plan this tick's continuation from the conservative baseline (pure).

    Each zone is scored against its base band (efficiency widening is not
    comfort) and authorized only for the approved stages its own scored
    evidence supports; without authority the chosen first action is the
    baseline's, so shadow changes nothing.
    """
    snap = ctx.snap
    mode = ctx.mode
    gates: dict[str, dict[planning.Stage, planning.GateResult]] = {}
    contexts = []
    for zone in ctx.zones:
        zid = zone.zone_id
        band = ctx.bands.base[zid]
        gates[zid], stages = planner.stages(
            zid, mode, half_band_k=(band[1] - band[0]) / 2.0, now_ts=ctx.now
        )
        contexts.append(
            _plan_zone(
                snap,
                state,
                zone,
                band,
                mode,
                wanted=want_on.get(zid, False),
                demand=zid in demand_ids,
                stages=stages,
                equilibrium_k=planner.equilibrium(zid, mode),
            )
        )
    plan_ctx = planning.PlanningContext(
        now_ts=ctx.now,
        direction=mode,
        zones=tuple(contexts),
        rails=planning.Band(*comfort.house_envelope(ctx.settings)),
        limits=ctx.limits,
        plant_clock=plant.plant_clock(state),
        coil_dry_s=COIL_DRY_S,
        energy_trusted=bool(snap.electrical and snap.electrical.qualified),
        previous_direction=mode,
    )
    result = planning.plan(plan_ctx, planner.forecaster, budget=planner.budget)
    return planning.PlanReview(
        plan_ctx, result, planner.forecaster, gates, planner.approved, planner.withheld
    )


def _consult_planner(
    ctx: _Context,
    state: ControllerState,
    planner: planning.PlanningInputs | None,
    want_on: Mapping[str, bool],
    demand_ids: Collection[str],
    diag: dict,
) -> planning.PlanReview | None:
    """The planner's review of this tick, when one is configured and can plan."""
    if planner is None:
        return None
    blocked_reason = _planning_blocked(ctx.zones, ctx.mode, ctx.previous_mode)
    if blocked_reason is not None:
        diag["planning"] = {"skipped": blocked_reason}
        return None
    review = _review_plan(ctx, state, planner, want_on, demand_ids)
    diag["plan_id"] = review.result.plan_id
    diag["planning"] = review.diagnostics()
    return review


# -- one tick, phase by phase ---------------------------------------------------
#
# ``tick`` settles a context (bands, direction, plant clock), selects who
# conditions in which role, applies the planner, presence, window, fan and
# shedding policies to the wanted set, reconciles the elected direction and
# then emits one command decision per zone. Each phase reads the context and
# owns its own ``ControllerState`` writes.


@dataclass(frozen=True)
class _Bands:
    """This tick's comfort bands.

    ``base`` is the tight comfort band (planner scoring, overshoot);
    ``active`` adds the COP efficiency widen and quiet-night sleeper slack
    and drives every control decision.
    """

    centers: dict[str, float]
    base: dict[str, tuple[float, float]]
    active: dict[str, tuple[float, float]]
    widen_k: float = 0.0
    timing: str = "none"


@dataclass(frozen=True)
class _Context:
    """Everything a tick decides from, settled once before selection.

    ``snap`` carries the elected direction's inputs. ``overshoot`` marks
    zones past the unwidened far edge for no banked reason: their hold
    depth walks up instead of chasing.
    """

    snap: HouseSnapshot
    zones: list[ZoneSnapshot]
    preset: str
    previous_mode: str
    election: comfort.ModeDecision
    bands: _Bands
    limits: GuardLimits
    plant_min_on: bool
    overshoot: dict[str, bool]

    @property
    def settings(self) -> Settings:
        return self.snap.settings

    @property
    def now(self) -> float:
        return self.snap.now_ts

    @property
    def mode(self) -> str:
        return self.election.mode

    @property
    def conditioning(self) -> bool:
        return self.election.mode in (MODE_HEAT, MODE_COOL)


@dataclass(frozen=True)
class _Selection:
    """Who conditions this tick and in which role (lists keep zone order)."""

    demand: list[ZoneSnapshot]
    helpers: list[ZoneSnapshot]
    free_riders: frozenset[str]
    pack_ids: frozenset[str]
    tevap_ids: frozenset[str]
    quiet_deferred: list[str]
    quiet_cover: str | None
    spread_prior: bool

    @property
    def demand_ids(self) -> frozenset[str]:
        return frozenset(z.zone_id for z in self.demand)

    @property
    def helper_ids(self) -> frozenset[str]:
        return frozenset(z.zone_id for z in self.helpers)

    def without(self, ids: Collection[str]) -> _Selection:
        """This selection with ``ids`` withdrawn from every role that runs a head."""
        return dataclasses.replace(
            self,
            demand=[z for z in self.demand if z.zone_id not in ids],
            helpers=[z for z in self.helpers if z.zone_id not in ids],
            pack_ids=self.pack_ids - frozenset(ids),
            tevap_ids=self.tevap_ids - frozenset(ids),
        )


@dataclass(frozen=True)
class _Plan:
    """The settled wants the per-zone emission turns into commands."""

    ctx: _Context
    selection: _Selection
    want_on: Mapping[str, bool]
    regime: str
    fan_zones: frozenset[str]
    reconciliation: direction.Reconciliation | None


@dataclass
class _Dispatch:
    """This tick's outgoing commands, held transitions and per-zone notes."""

    state: ControllerState
    now: float
    diag: dict
    commands: list[Command] = field(default_factory=list)
    blocked: dict[str, GuardResult] = field(default_factory=dict)

    def send(self, command: Command) -> None:
        self.commands.append(command)
        self.state.zone_last_cmd[command.zone_id] = self.now

    def send_depth_if_due(
        self, zone: ZoneSnapshot, mode: str, reason: str, depth_k: float, *, force: bool = False
    ) -> bool:
        """Send a depth command when ``_depth_command_due``; True when sent."""
        if not _depth_command_due(
            self.state, zone.zone_id, self.now, zone, depth_k, mode, force=force
        ):
            return False
        self.send(_command_with_depth(zone.zone_id, mode, None, reason, depth_k))
        return True

    def note(self, key: str, zid: str) -> None:
        self.diag.setdefault(key, []).append(zid)


def _heads(zones: Iterable[ZoneSnapshot]) -> int:
    return sum(z.n_rooms for z in zones)


def _enabled_zones(snap: HouseSnapshot) -> list[ZoneSnapshot]:
    """Zones under adaptive control this tick."""
    s = snap.settings
    return [z for z in snap.zones if z.enabled and s.zone_enabled.get(z.zone_id, True)]


# -- phase 1: bands and direction ------------------------------------------------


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


def _settle_context(snap: HouseSnapshot, state: ControllerState, diag: dict) -> _Context:
    """Bands, elected direction and plant clock: what every later phase reads."""
    s = snap.settings
    now = snap.now_ts
    zones = _enabled_zones(snap)
    preset = comfort.effective_preset(s, snap.house_occupied)
    bands = _pre_election_bands(snap, state, zones, preset)
    previous_mode = state.mode
    election = _elect_mode(snap, state, bands.active)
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


# -- phase 2: demand, helpers, pack and Tevap -------------------------------------


def _free_rides(ctx: _Context, state: ControllerState, zone: ZoneSnapshot) -> bool:
    """A conditioning sibling already covers ``zone`` via house mixing.

    Hold when in-band, pull-down when free-float shows the band is reachable
    (with transport grace for air lag). A pre-sleep bank still runs.
    """
    zid = zone.zone_id
    siblings = [z.zone_id for z in ctx.zones if z.is_on and z.zone_id != zid]
    return not _quiet_night_bank_active(
        ctx.settings, zid, ctx.snap.local_hour, ctx.mode
    ) and _mixing_free_rider(zone, ctx.mode, state, siblings, *ctx.bands.active[zid], ctx.now)


def _demand_zones(
    ctx: _Context, state: ControllerState, energy_save: bool, diag: dict
) -> tuple[list[ZoneSnapshot], frozenset[str]]:
    """Zones whose band asks for conditioning, and the free riders dropped from them."""
    s = ctx.settings
    wanting = [
        z
        for z in ctx.zones
        if _wants_conditioning(
            z, *ctx.bands.active[z.zone_id], ctx.mode, s.min_on_min, ctx.bands.timing
        )
    ]
    riders = frozenset(z.zone_id for z in wanting if _free_rides(ctx, state, z))
    wanting_ids = {z.zone_id for z in wanting}
    banked = [
        z
        for z in ctx.zones
        if not energy_save
        and z.zone_id not in wanting_ids
        and _quiet_night_bank_active(s, z.zone_id, ctx.snap.local_hour, ctx.mode)
        and _quiet_night_bank_needed(z, *ctx.bands.active[z.zone_id], ctx.mode)
    ]
    diag["free_riders"] = sorted(riders)
    diag["quiet_night_bank"] = sorted(z.zone_id for z in banked)
    return [z for z in wanting if z.zone_id not in riders] + banked, riders


def _may_help(
    ctx: _Context,
    state: ControllerState,
    zone: ZoneSnapshot,
    demand_ids: Collection[str],
    free_riders: Collection[str],
) -> bool:
    """An in-band zone that can share the demand burst as a coordination helper."""
    zid = zone.zone_id
    return (
        zid not in demand_ids
        and zid not in free_riders
        and zid not in state.shed
        and not _quiet_night_active(ctx.settings, zid, ctx.snap.local_hour, ctx.mode)
        and zone.temp is not None
        and comfort.forecast_trusted(zone)
        and not _reached_far_edge(zone, *ctx.bands.active[zid], ctx.mode)
    )


def _recruit_helpers(
    ctx: _Context,
    state: ControllerState,
    demand: list[ZoneSnapshot],
    free_riders: frozenset[str],
    energy_save: bool,
) -> list[ZoneSnapshot]:
    """Coordination helpers for live demand, plus the heads mixing riders lean on."""
    s = ctx.settings
    if not s.coordination or energy_save:
        return []
    demand_ids = {z.zone_id for z in demand}
    helpers: list[ZoneSnapshot] = []
    # Already-shed rooms stay in demand until after this tick's shed/restore,
    # but a latched-shed sole-demand zone cannot recruit in-band helpers.
    if any(z.zone_id not in state.shed for z in demand) and s.hvac_mode in (MODE_AUTO, ctx.mode):
        helpers = sorted(
            (z for z in ctx.zones if _may_help(ctx, state, z, demand_ids, free_riders)),
            key=lambda z: (not z.is_on, z.zone_id),
        )
    if free_riders:
        # Keep mixing leads on: free-ride drops the rider, not the covering head.
        taken = demand_ids | {z.zone_id for z in helpers}
        helpers += [
            z
            for z in ctx.zones
            if z.zone_id not in taken
            and z.zone_id not in free_riders
            and z.zone_id not in state.shed
            and z.is_on
            and z.temp is not None
            and not _reached_far_edge(z, *ctx.bands.active[z.zone_id], ctx.mode)
        ]
    return helpers


def _cop_consolidates(snap: HouseSnapshot, n_small: int, n_large: int) -> bool | None:
    """Live-band COP: does the smaller head set beat the larger? None while unlearned."""
    cop_small, cop_large = _cop_n_pair(snap, n_small, n_large)
    if cop_small is None or cop_large is None:
        return None
    return cop_small > cop_large * COP_TABLE_ADVANTAGE


def _consolidate_by_cop(
    ctx: _Context,
    state: ControllerState,
    demand: list[ZoneSnapshot],
    helpers: list[ZoneSnapshot],
    diag: dict,
) -> tuple[list[ZoneSnapshot], str]:
    """Drop helpers when the learned live-band COP says fewer heads win."""
    n_demand = _heads(z for z in demand if z.zone_id not in state.shed)
    verdict = _cop_consolidates(ctx.snap, n_demand, n_demand + _heads(helpers))
    if verdict is None:
        source = "prior"
    elif verdict and helpers:
        helpers = []
        diag["consolidated_by_cop_table"] = True
        source = "banded_consolidate"
    else:
        source = "banded_spread"
    diag["cop_n_source"] = source
    return helpers, source


def _energy_wait(ctx: _Context, state: ControllerState, demand: list[ZoneSnapshot]) -> bool:
    """Eco/Away: wait *to start* until every zone needs conditioning.

    An override, a learned COP win for the smaller demand set, or a head
    already running starts now. Once any head runs, remaining demand stays
    — satisfied rooms pack-stay instead of killing the hot room.
    """
    if not ctx.conditioning or not demand:
        return False
    s = ctx.settings
    zones = ctx.zones
    if all(
        _wants_conditioning(
            z, *ctx.bands.active[z.zone_id], ctx.mode, s.min_on_min, ctx.bands.timing
        )
        for z in zones
    ):
        return False
    if any(_same_mode_override(z, *ctx.bands.active[z.zone_id], ctx.mode) for z in zones):
        return False
    if _cop_consolidates(ctx.snap, _heads(demand), _heads(zones)):
        return False
    return not any(z.is_on or state.zone_on.get(z.zone_id, False) for z in zones)


def _refresh_tevap_block(ctx: _Context, state: ControllerState) -> None:
    """Tevap rollback latch: set while a Tevap coil overshoots, clear once none do."""
    if state.tevap_blocked and not any(ctx.overshoot.values()):
        state.tevap_blocked = False
    if not state.tevap_blocked and any(ctx.overshoot.get(zid, False) for zid in state.tevap_active):
        state.tevap_blocked = True


def _recruit_tevap(
    ctx: _Context,
    state: ControllerState,
    demand: list[ZoneSnapshot],
    helpers: list[ZoneSnapshot],
    pack_ids: frozenset[str],
    quiet_deferred: list[str],
    *,
    energy_save: bool,
    energy_wait: bool,
    diag: dict,
) -> list[ZoneSnapshot]:
    """Extra coils for evaporator area while a sibling is in demand or residual hold.

    Quiet-night already stripped sleepers; far-edge and free-ride do not
    disqualify.
    """
    live_demand = [z for z in demand if z.zone_id not in state.shed]
    if not _tevap_sibling_loaded(live_demand, pack_ids, helpers, ctx.zones, state):
        return []
    loaded = (
        {z.zone_id for z in live_demand}
        | {z.zone_id for z in helpers}
        | pack_ids
        | _residual_hold_ids(ctx.zones, state)
    )
    quiet_ids = {
        z.zone_id
        for z in ctx.zones
        if _quiet_night_active(ctx.settings, z.zone_id, ctx.snap.local_hour, ctx.mode)
    }
    tevap = _pick_tevap_helpers(
        ctx,
        state,
        loaded | {z.zone_id for z in demand} | set(state.shed),
        _zone_head_count(ctx.zones, loaded),
        quiet_ids=quiet_ids | set(quiet_deferred),
        energy_save=energy_save,
        energy_wait=energy_wait,
    )
    if tevap:
        diag["tevap_gate"] = True
    elif not state.tevap_blocked and not energy_save and not energy_wait:
        diag["tevap_gate"] = False
    return tevap


def _record_selection(diag: dict, sel: _Selection, state: ControllerState) -> None:
    diag["demand"] = sorted(sel.demand_ids)
    diag["helpers"] = sorted(sel.helper_ids)
    diag["quiet_night_deferred"] = sorted(sel.quiet_deferred)
    diag["n_heads"] = _heads(sel.demand) + _heads(sel.helpers)
    diag["spread_prior"] = sel.spread_prior
    diag["tevap_helpers"] = sorted(sel.tevap_ids)
    diag["tevap_blocked"] = state.tevap_blocked
    if sel.quiet_cover:
        diag["quiet_cover_extended"] = sel.quiet_cover
    if sel.pack_ids:
        diag["pack_stay"] = sorted(sel.pack_ids)
    else:
        diag.pop("pack_stay", None)


def _select_zones(ctx: _Context, state: ControllerState, diag: dict) -> _Selection:
    """Demand, helpers, quiet-night deferral, energy wait, pack-stay and Tevap."""
    s = ctx.settings
    energy_save = _energy_save_preset(ctx.preset)
    demand, free_riders = _demand_zones(ctx, state, energy_save, diag)
    helpers = _recruit_helpers(ctx, state, demand, free_riders, energy_save)
    helpers, cop_n_source = _consolidate_by_cop(ctx, state, demand, helpers, diag)
    demand, helpers, quiet_deferred, quiet_cover = _apply_quiet_night(
        ctx.zones,
        demand,
        helpers,
        s,
        ctx.snap,
        ctx.mode,
        ctx.bands.active,
        ctx.bands.centers,
        energy_save=energy_save,
    )
    energy_wait = energy_save and _energy_wait(ctx, state, demand)
    if energy_wait:
        demand, helpers = [], []
    diag["energy_wait"] = energy_wait
    pack_ids = frozenset(
        _pack_residual_ids(
            ctx.zones,
            ctx.bands.active,
            ctx.mode,
            state,
            energy_wait=energy_wait,
            consolidated=cop_n_source == "banded_consolidate",
            demand=[z for z in demand if z.zone_id not in state.shed],
            helpers=helpers,
            coordination=s.coordination,
            energy_save=energy_save,
        )
    )
    _refresh_tevap_block(ctx, state)
    tevap = _recruit_tevap(
        ctx,
        state,
        demand,
        helpers,
        pack_ids,
        quiet_deferred,
        energy_save=energy_save,
        energy_wait=energy_wait,
        diag=diag,
    )
    helpers = helpers + tevap
    state.tevap_active = {z.zone_id for z in tevap}
    sel = _Selection(
        demand=demand,
        helpers=helpers,
        free_riders=free_riders,
        pack_ids=pack_ids,
        tevap_ids=frozenset(z.zone_id for z in tevap),
        quiet_deferred=quiet_deferred,
        quiet_cover=quiet_cover,
        spread_prior=cop_n_source == "prior" and bool(helpers),
    )
    _record_selection(diag, sel, state)
    return sel


# -- phase 3: wants -----------------------------------------------------------------


def _plant_handoff(
    ctx: _Context, state: ControllerState, want_on: Mapping[str, bool]
) -> str | None:
    """While the compressor owes min_on and nobody wants it, recruit one zone.

    Only a zone whose predicted out-of-band time covers half of min_on
    qualifies (no spurious starts); running, non-sleeping zones first.
    """
    s = ctx.settings
    if not ctx.plant_min_on or not ctx.conditioning or any(want_on.values()):
        return None
    half_min_s = 0.5 * s.min_on_min * 60.0
    horizon_h = _prediction_horizon_h(s.min_on_min)
    ordered = sorted(
        ctx.zones,
        key=lambda z: (
            not z.is_on,
            _quiet_night_active(s, z.zone_id, ctx.snap.local_hour, ctx.mode),
        ),
    )
    return next(
        (
            z.zone_id
            for z in ordered
            if z.zone_id not in state.shed
            and _predicted_oob_s(z, *ctx.bands.active[z.zone_id], ctx.mode, horizon_h) >= half_min_s
        ),
        None,
    )


def _want_labels(ctx: _Context, sel: _Selection, state: ControllerState) -> dict[str, str]:
    """Controller desire per zone (diagnostics: want vs action)."""
    labels: dict[str, str] = {}
    for zone in ctx.zones:
        zid = zone.zone_id
        if zid in sel.demand_ids:
            labels[zid] = "demand"
        elif zid in sel.helper_ids:
            labels[zid] = "helper"
        elif state.anchor_zone == zid:
            labels[zid] = "anchor"
        elif zid in sel.free_riders:
            labels[zid] = "free_ride"
        else:
            labels[zid] = "off"
    return labels


def _stamp_coil_clocks(state: ControllerState, zones: list[ZoneSnapshot], now: float) -> None:
    """Wet/cold coil after cooling, warm coil after heating (Manual included)."""
    for zone in zones:
        coil_mode = conditioning_mode(zone.head_state)
        if coil_mode == MODE_COOL:
            state.zone_last_cool[zone.zone_id] = now
        elif coil_mode == MODE_HEAT:
            state.zone_last_heat[zone.zone_id] = now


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
        state.window_suggest_since.clear()
        state.window_suggest_out_since.clear()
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
        state.window_suggest_out_since.pop(zid, None)
        since = state.window_suggest_since.setdefault(zid, now)
        suggestions.append(zid)
        if s.window_suggest and now - since < WINDOW_GRACE_S:
            waiting.append(zid)
    # Keep the grace clock across brief disqualification (oscillation
    # around WINDOW_DELTA_K). Only clear after WINDOW_GRACE_S continuously
    # out of the pool so the next cool-down episode can re-arm once.
    for zid in list(state.window_suggest_since):
        if zid in suggestions:
            continue
        out_since = state.window_suggest_out_since.setdefault(zid, now)
        if now - out_since >= WINDOW_GRACE_S:
            state.window_suggest_since.pop(zid, None)
            state.window_suggest_out_since.pop(zid, None)
    return suggestions, waiting


def _restore_one(ctx: _Context, state: ControllerState, p_demand: float | None) -> None:
    """Restore the neediest shed zone when headroom allows."""
    s = ctx.settings
    restorable = sorted(
        (z for z in ctx.zones if z.zone_id in state.shed),
        key=lambda z: -_comfort_error(z, ctx.bands.centers[z.zone_id], ctx.mode),
    )
    for zone in restorable:
        if power.restore_allowed(p_demand, s.limit_w, s.shed_restore_pct, zone.draw_w):
            del state.shed[zone.zone_id]
            state.last_shed_action = ctx.now
            return


def _update_shedding(ctx: _Context, state: ControllerState) -> bool:
    """Shed or restore one step of contracted-power load (overrides everything).

    Returns whether shedding was active this tick.
    """
    s = ctx.settings
    snap = ctx.snap
    now = ctx.now
    if not s.shedding_enabled:
        state.shed.clear()
        return False
    active = bool(state.shed)
    p_demand = snap.p_demand if snap.p_demand is not None else snap.p_grid
    if not power.shed_needed(
        p_demand, s.limit_w, s.shed_start_pct, snap.p_grid_over_since, urgent=snap.shed_urgent
    ):
        _restore_one(ctx, state, p_demand)
        return active
    spacing = SHED_URGENT_SPACING_S if snap.shed_urgent else SHED_ACTION_SPACING_S
    if now - state.last_shed_action < spacing:
        return active
    candidates = sorted(
        (z for z in ctx.zones if state.zone_on.get(z.zone_id) and z.zone_id not in state.shed),
        key=lambda z: (
            z.occupied is not False,
            _comfort_error(z, ctx.bands.centers[z.zone_id], ctx.mode),
        ),
    )
    victims = candidates if snap.shed_urgent else candidates[:1]
    for victim in victims:
        state.shed[victim.zone_id] = now
        state.last_shed_action = now
    return active or bool(victims)


def _withdraw(sel: _Selection, ids: Collection[str], want_on: dict[str, bool]) -> _Selection:
    for zid in ids:
        want_on[zid] = False
    return sel.without(ids)


def _withdraw_shed_and_overshoot(
    ctx: _Context,
    state: ControllerState,
    sel: _Selection,
    want_on: dict[str, bool],
    diag: dict,
) -> _Selection:
    """Shed zones leave every role; an overshooting Tevap coil rolls all Tevap back."""
    sel = _withdraw(sel, set(state.shed), want_on)
    state.tevap_active = set(sel.tevap_ids)
    walking = [zid for zid, over in ctx.overshoot.items() if over]
    if walking:
        diag["depth_overshoot_walk"] = walking
    if any(ctx.overshoot[zid] for zid in sel.tevap_ids):
        state.tevap_blocked = True
        sel = _withdraw(sel, sel.tevap_ids, want_on)
        state.tevap_active = set()
    _record_selection(diag, sel, state)
    return sel


# -- phase 4: direction and per-zone emission ---------------------------------------


def _reconcile_direction(
    ctx: _Context, state: ControllerState, want_on: Mapping[str, bool], out: _Dispatch
) -> tuple[direction.Reconciliation | None, DirectionStatus]:
    """Resolve heads selecting against the elected direction before any start (A2).

    Every other start is gated until the opposing heads are observed clear.
    """
    s = ctx.settings
    if not ctx.conditioning:
        status = direction.idle_status(
            s.hvac_mode, ctx.mode, ctx.election.source, ctx.snap.zones, ctx.now
        )
        return None, status
    rec = direction.reconcile(
        ctx.mode,
        ctx.snap.zones,
        {z.zone_id for z in ctx.zones},
        want_on,
        state,
        ctx.limits,
        ctx.now,
        requested=s.hvac_mode,
        source=ctx.election.source,
    )
    for zone in ctx.zones:
        if zone.zone_id in rec.status.conflicts:
            _release_direction(state, zone.zone_id, ctx.now, zone)
    out.blocked.update({zid: g for zid, g in rec.hold.items() if g is not None})
    return rec, rec.status


def _settled_by_direction(
    plan: _Plan, state: ControllerState, zone: ZoneSnapshot, desired_on: bool, out: _Dispatch
) -> bool:
    """Apply the reconciliation to one zone; True when that is its action this tick."""
    rec = plan.reconciliation
    if rec is None:
        return False
    zid = zone.zone_id
    now = out.now
    if zid in rec.stop:
        out.send(Command(zid, MODE_OFF, None, "direction_stop"))
        if state.zone_on.get(zid, zone.is_on):
            record_transition(state, zid, now, False)
        state.zone_fan[zid] = False
        return True
    if zid in rec.hold:
        return True  # legal stop or dispatched change still pending
    if zid in rec.switch:
        # One fresh compatible selection: a start in the new direction.
        record_transition(state, zid, now, True)
        return False
    if desired_on and not direction.selected_in(rec.heads_by_zone[zid], plan.ctx.mode):
        gate = rec.start_gate(zid)
        if not gate.clear:
            out.blocked[zid] = GuardResult(False, direction.GUARD_DIRECTION, gate.release_ts)
            return True
    return False


def _held_depth(state: ControllerState, zid: str) -> float:
    """Signed depth to adapt from: live depth, else the hold mirror, else preferred."""
    preferred = state.zone_park_preferred.get(zid, PARK_MARGIN_K)
    return state.zone_head_depth_k.get(zid, state.zone_park_margin.get(zid, preferred))


def _sync_depth(
    state: ControllerState, zone: ZoneSnapshot, depth_k: float, now: float, *, walk: bool
) -> float:
    """Commit ``depth_k`` between the live chase floor and the overshoot-aware ceiling."""
    head = HeadDepth(state, zone.zone_id)
    ceiling = _overshoot_ceiling_k(zone, depth_k, walk=walk)
    return head.sync(depth_k, now, lo=head.chase_floor, hi=ceiling, zone=zone)


def _adapt_and_sync(
    state: ControllerState,
    zone: ZoneSnapshot,
    mode: str,
    depth_k: float,
    now: float,
    *,
    want_conditioning: bool,
    walk: bool,
    adapt: bool,
    pull_down: bool = False,
    mixing_covered: bool = False,
) -> tuple[float, bool, bool]:
    """``_adapt_head_depth_k`` committed through ``_sync_depth``."""
    depth, changed, should_off = _adapt_head_depth_k(
        state,
        zone.zone_id,
        zone,
        mode,
        depth_k,
        want_conditioning=want_conditioning,
        mixing_covered=mixing_covered,
        pull_down=pull_down,
        overshoot_walk=walk,
        adapt=adapt,
    )
    return _sync_depth(state, zone, depth, now, walk=walk), changed, should_off


def _hold_residual(
    out: _Dispatch, zone: ZoneSnapshot, mode: str, depth_k: float, *, force: bool
) -> None:
    """Keep a zone that wants conditioning on a residual hold."""
    out.send_depth_if_due(zone, mode, "depth_residual", depth_k, force=force)
    out.state.zone_fan[zone.zone_id] = False


def _overcorrected(zone: ZoneSnapshot, lo: float, hi: float, mode: str | None) -> bool:
    """Pushed through the far comfort edge by the overcool buffer."""
    if zone.temp is None or mode is None:
        return False
    if mode == MODE_COOL:
        return zone.temp <= lo - PARK_OVERCOOL_BUFFER_K
    return zone.temp >= hi + PARK_OVERCOOL_BUFFER_K


def _under_breached(zone: ZoneSnapshot, lo: float, hi: float, mode: str | None) -> bool:
    """Past the conditioning-side edge by the same buffer (load beat the hold)."""
    if zone.temp is None or mode is None:
        return False
    if mode == MODE_COOL:
        return zone.temp >= hi + PARK_OVERCOOL_BUFFER_K
    return zone.temp <= lo - PARK_OVERCOOL_BUFFER_K


def _out_of_band(zone: ZoneSnapshot, lo: float, hi: float, mode: str | None) -> bool:
    """Outside the band on the side ``mode`` conditions away from."""
    if zone.temp is None or mode is None:
        return False
    return zone.temp > hi if mode == MODE_COOL else zone.temp < lo


def _spacing_elapsed(state: ControllerState, zid: str, now: float) -> bool:
    return now - state.zone_last_cmd.get(zid, 0.0) >= COMMAND_SPACING_S


def _sibling_wanted(plan: _Plan, zid: str) -> bool:
    return any(plan.want_on.get(z.zone_id) and z.zone_id != zid for z in plan.ctx.zones)


def _covering_siblings(plan: _Plan, zid: str) -> list[str]:
    """Other zones conditioning (or about to) whose mixing may cover ``zid``."""
    return [
        z.zone_id
        for z in plan.ctx.zones
        if z.zone_id != zid and (plan.want_on.get(z.zone_id) or z.is_on)
    ]


def _keep_demand_hold(
    plan: _Plan, state: ControllerState, zone: ZoneSnapshot, out: _Dispatch
) -> bool:
    """A held zone that wants conditioning again: adapt depth along the continuum.

    True while the hold stays (positive depth, or overshoot walking it);
    False ends the hold here and ordinary conditioning takes over.
    """
    ctx = plan.ctx
    zid = zone.zone_id
    lo, hi = ctx.bands.active[zid]
    walk = ctx.overshoot[zid]
    depth, changed, should_off = _adapt_and_sync(
        state,
        zone,
        ctx.mode,
        _held_depth(state, zid),
        ctx.now,
        want_conditioning=True,
        pull_down=not _park_ok_now(zone, lo, hi, ctx.mode),
        walk=walk,
        adapt=ctx.snap.adapt,
    )
    if should_off or (_overcorrected(zone, lo, hi, ctx.mode) and not walk):
        release_hold(state, zid, ctx.now, zone)
        out.note("park_overcorrected", zid)
        return False
    if depth <= 0.0 and not walk:
        # Crossed into 0 / chase: demand emits continuum depth.
        out.note("depth_continuum", zid)
        return False
    _hold_residual(out, zone, ctx.mode, depth, force=changed)
    return True


def _hold_redundant(
    plan: _Plan,
    state: ControllerState,
    zone: ZoneSnapshot,
    pmode: str | None,
    depth: float,
    *,
    preferred: float,
    mixing_covered: bool,
    probe_done: bool,
) -> bool:
    """The hold no longer earns its compressor time (soft release).

    Mixing free-ride, a finished probe, a known idler with no useful
    shallower depth, or failed exploit / sibling support — but a residual
    head whose depth can still step toward the chase floor keeps stepping.
    """
    sel = plan.selection
    zid = zone.zone_id
    if zid in sel.pack_ids:
        return mixing_covered and any(
            sid in sel.demand_ids for sid in _covering_siblings(plan, zid)
        )
    if mixing_covered:
        return True
    if _anchor_active(state, plan.ctx.settings, plan.ctx.mode, zid, sel.pack_ids):
        return False
    if probe_done or pmode is None:
        return True
    if zone.park_residuals is False and not _shallower_depth_useful(
        zone,
        depth if depth > 0 else preferred,
        want_conditioning=False,
        mixing_covered=mixing_covered,
    ):
        return True
    return (
        plan.regime != "continuous"
        and (not _park_exploit_ok(zone, pmode) or not _sibling_wanted(plan, zid))
        and not (zone.park_residuals is True and depth > HeadDepth(state, zid).chase_floor + 1e-9)
    )


def _step_hold_depth(
    plan: _Plan,
    state: ControllerState,
    zone: ZoneSnapshot,
    pmode: str | None,
    *,
    mixing_covered: bool,
) -> tuple[float, bool, bool]:
    """Walk a pack member's hold, or adapt a lone hold. ``(depth, changed, exhausted)``."""
    ctx = plan.ctx
    zid = zone.zone_id
    depth = _held_depth(state, zid)
    if pmode not in (MODE_HEAT, MODE_COOL):
        return depth, False, False
    if zid in plan.selection.pack_ids:
        lo, hi = ctx.bands.active[zid]
        walked = _helper_walk_depth(state, zone, lo, hi, pmode, ctx.now, adapt=ctx.snap.adapt)
        synced = HeadDepth(state, zid).sync(
            walked, ctx.now, lo=0.0, hi=_compressing_hold_k(zone), zone=zone
        )
        return synced, abs(walked - depth) > 1e-9, False
    return _adapt_and_sync(
        state,
        zone,
        pmode,
        depth,
        ctx.now,
        want_conditioning=False,
        mixing_covered=mixing_covered,
        walk=ctx.overshoot[zid],
        adapt=ctx.snap.adapt,
    )


def _dry_coil_step(
    state: ControllerState,
    zone: ZoneSnapshot,
    pmode: str | None,
    depth: float,
    ceiling: float,
    out: _Dispatch,
) -> bool:
    """A fan-type hold over a wet coil re-evaporates condensate: step depth down.

    Toward chase / off rather than a hard release; off only once depth is
    spent. True while the hold stays.
    """
    zid = zone.zone_id
    if depth > 0.0:
        head = HeadDepth(state, zid)
        depth = head.sync(depth - DEPTH_STEP_K, out.now, lo=head.chase_floor, hi=ceiling, zone=zone)
        out.note("park_coil_wet_step", zid)
        if pmode is not None:
            out.send(_command_with_depth(zid, pmode, None, "park", depth))
        if depth > 0.0:
            return True
    release_hold(state, zid, out.now, zone)
    out.note("park_coil_wet_released", zid)
    return False


def _manage_hold(plan: _Plan, state: ControllerState, zone: ZoneSnapshot, out: _Dispatch) -> bool:
    """A live hold on a zone not wanted on: keep, step down or release it.

    True when the hold is this zone's action this tick; False hands the
    zone (hold ended) to ordinary off handling.
    """
    ctx = plan.ctx
    sel = plan.selection
    zid = zone.zone_id
    now = ctx.now
    since = state.zone_parked_since[zid]
    # Dominant mode when conditioning, else the head's own physical mode:
    # run-out holds must survive the house going idle.
    pmode = ctx.mode if ctx.conditioning else zone.head_mode
    lo, hi = ctx.bands.active[zid]
    off_allowed = (
        zid in state.shed or transition_allowed(state, zid, now, False, ctx.settings).allowed
    )
    # Sibling conditioning + mixing already covers this zone's hold load →
    # residual hold is pure extra compressor work.
    mixing_covered = pmode in (MODE_HEAT, MODE_COOL) and _mixing_free_rider(
        zone, pmode, state, _covering_siblings(plan, zid), lo, hi, now
    )
    walk = ctx.overshoot[zid]
    preferred = state.zone_park_preferred.get(zid, PARK_MARGIN_K)
    depth, changed, exhausted = _step_hold_depth(
        plan, state, zone, pmode, mixing_covered=mixing_covered
    )
    ceiling = (
        _overshoot_ceiling_k(zone, depth, walk=walk)
        if pmode in (MODE_HEAT, MODE_COOL)
        else PARK_MARGIN_MAX_K
    )
    if _overcorrected(zone, lo, hi, pmode) or exhausted:
        if off_allowed:
            # Head cannot hold temperature at any useful depth: idle it.
            release_hold(state, zid, now, zone)
            out.note("park_overcorrected", zid)
            return False
        # Min-runtime forbids off: hold at the ceiling. Unintentional
        # overshoot already stepped +0.5 this tick — keep that depth.
        head = HeadDepth(state, zid)
        held = (
            depth
            if walk and not exhausted
            else head.sync(ceiling, now, lo=head.chase_floor, hi=ceiling, zone=zone)
        )
        out.note("park_overcorrected_held", zid)
        if pmode is not None:
            out.send_depth_if_due(
                zone, pmode, "park", held, force=changed or abs(held - depth) > 1e-9
            )
        return True
    if (
        off_allowed
        and zone.park_current_is_fan_type is True
        and _recent(state.zone_last_cool, zid, now, COIL_DRY_S)
    ):
        return _dry_coil_step(state, zone, pmode, depth, ceiling, out)
    dwell_ok = now - since >= PARK_MIN_DWELL_S
    if _out_of_band(zone, lo, hi, pmode) and (dwell_ok or _under_breached(zone, lo, hi, pmode)):
        # Load beat the held output (an under-conditioned breach releases
        # without dwell): fall through to normal demand.
        release_hold(state, zid, now, zone)
        return False
    if zid in state.shed or (
        dwell_ok
        and off_allowed
        and not ctx.plant_min_on
        and _hold_redundant(
            plan,
            state,
            zone,
            pmode,
            depth,
            preferred=preferred,
            mixing_covered=mixing_covered,
            probe_done=zone.park_residuals is None and now - since >= PARK_PROBE_S,
        )
    ):
        if ctx.snap.adapt and zid not in state.shed and depth > 0.0:
            _settle_park_preferred(state, zid, depth)
        release_hold(state, zid, now, zone)
        return False
    # Stay held: a positive (frozen) hold refreshes only on a depth move.
    if depth > 0.0:
        if pmode is not None:
            out.send_depth_if_due(zone, pmode, "park", depth, force=changed)
        return True
    # Stepped into chase while want-off: idle if allowed; pack-stay
    # zero-hold stays loaded.
    if off_allowed and not ctx.plant_min_on and zid not in sel.pack_ids:
        release_hold(state, zid, now, zone)
        return False
    if pmode is not None and out.send_depth_if_due(zone, pmode, "park", depth, force=changed):
        return True
    return zid in state.zone_parked_since


def _entry_depth(plan: _Plan, state: ControllerState, zone: ZoneSnapshot, mode: str) -> float:
    """Hold entry: pack members continue the helper walk, others the learned edge."""
    if zone.zone_id in plan.selection.pack_ids:
        lo, hi = plan.ctx.bands.active[zone.zone_id]
        return _helper_walk_depth(
            state, zone, lo, hi, mode, plan.ctx.now, adapt=plan.ctx.snap.adapt
        )
    return _park_entry_margin(zone, state)


def _start_hold(
    state: ControllerState, out: _Dispatch, zone: ZoneSnapshot, mode: str, depth_k: float
) -> None:
    zid = zone.zone_id
    HeadDepth(state, zid).sync(depth_k, out.now, zone=zone)
    state.zone_parked_since[zid] = out.now
    if zone.temp is not None:
        state.zone_park_ref[zid] = zone.temp
    out.send(_command_with_depth(zid, mode, None, "park", depth_k))
    out.note("parked", zid)


def _probe_due(state: ControllerState, zone: ZoneSnapshot, now: float) -> bool:
    zid = zone.zone_id
    return (
        zone.park_residuals is None
        and now - state.zone_last_park_probe.get(zid, 0.0) >= PARK_PROBE_SPACING_S
        and now - state.zone_last_park_abort.get(zid, 0.0) >= PARK_PROBE_RETRY_S
    )


def _enter_park(plan: _Plan, state: ControllerState, zone: ZoneSnapshot, out: _Dispatch) -> bool:
    """A satisfied running zone holds instead of stopping while the plant stays alive.

    Multi-split: the compressor runs for siblings (or the regime / plant
    min_on / anchor / pack keeps it), and either a probe is due, the head
    is a known residual head that can carry its standing load, or the
    plant needs it. Observations under plant min_on or the anchor are free
    and do not charge the probe budget.
    """
    ctx = plan.ctx
    s = ctx.settings
    sel = plan.selection
    zid = zone.zone_id
    now = ctx.now
    if not (
        s.park_learning
        and s.multisplit
        and zid not in state.shed
        and ctx.conditioning
        and _park_ok_now(zone, *ctx.bands.active[zid], ctx.mode)
    ):
        return False
    plant_hold = ctx.plant_min_on or _anchor_active(state, s, ctx.mode, zid, sel.pack_ids)
    if not (
        plan.regime == "continuous"
        or plant_hold
        or _sibling_wanted(plan, zid)
        or zid in sel.pack_ids
    ):
        return False
    if not transition_allowed(state, zid, now, False, s).allowed:
        return False
    probe_due = _probe_due(state, zone, now)
    if not (
        plant_hold
        or probe_due
        or zid in sel.pack_ids
        or (zone.park_residuals is True and _park_exploit_ok(zone, ctx.mode))
    ):
        return False
    preferred = _park_preferred(zone, state)
    entry = _entry_depth(plan, state, zone, ctx.mode)
    state.zone_park_preferred[zid] = preferred
    _start_hold(state, out, zone, ctx.mode, entry)
    if probe_due and not plant_hold:
        state.zone_park_probe_entry[zid] = zone.park_samples
    return True


def _run_out_park(plan: _Plan, state: ControllerState, zone: ZoneSnapshot, out: _Dispatch) -> bool:
    """Wants off but min-runtime keeps it running: hold, since the compressor runs anyway.

    Keep-temp only: never while still out of band (unfinished pull-down).
    """
    zid = zone.zone_id
    mode = zone.head_mode
    if (
        not plan.ctx.settings.park_learning
        or zid in state.shed
        or zid in state.zone_parked_since
        or mode not in (MODE_HEAT, MODE_COOL)
        or not _park_ok_now(zone, *plan.ctx.bands.active[zid], mode)
    ):
        return False
    _start_hold(state, out, zone, mode, _entry_depth(plan, state, zone, mode))
    return True


def _walk_overshoot(
    plan: _Plan, state: ControllerState, zone: ZoneSnapshot, out: _Dispatch
) -> bool:
    """Min-on / leftover demand past the unwidened far edge: deepen, don't chase."""
    ctx = plan.ctx
    zid = zone.zone_id
    if not ctx.overshoot[zid] or zid in plan.selection.helper_ids:
        return False
    depth, changed, should_off = _adapt_and_sync(
        state,
        zone,
        ctx.mode,
        _held_depth(state, zid),
        ctx.now,
        want_conditioning=True,
        walk=True,
        adapt=ctx.snap.adapt,
    )
    if should_off:
        return False
    _hold_residual(out, zone, ctx.mode, depth, force=changed)
    return True


def _ease_run_out(
    ctx: _Context, state: ControllerState, zone: ZoneSnapshot, out: _Dispatch
) -> None:
    """The house went idle mid min-on: ease the head to minimum chase.

    In its own physical direction, so it modulates gently instead of
    cooling hard into a room nobody asked to condition further.
    """
    if not (ctx.settings.tracking and zone.is_on and zone.head_mode in (MODE_HEAT, MODE_COOL)):
        return
    state.zone_track_delta[zone.zone_id] = TRACK_DELTA_MIN_K
    out.send_depth_if_due(zone, zone.head_mode, "runout", -TRACK_DELTA_MIN_K)


@dataclass(frozen=True)
class _Target:
    """Room-frame setpoint of one conditioning zone and the band it reads."""

    setpoint: float
    reason: str
    lo: float
    hi: float
    condition_hold: bool = False
    # Helper walk: (previous, walked) depth.
    helper_walk: tuple[float, float] | None = None

    def depth_band(self, mode: str) -> tuple[float, float]:
        """The band depth selection reads: a conditioning hold chases to its edge."""
        if not self.condition_hold:
            return self.lo, self.hi
        if mode == MODE_COOL:
            return self.lo, min(self.hi, self.setpoint)
        return max(self.lo, self.setpoint), self.hi

    @property
    def depth_stepped(self) -> bool:
        return (
            self.helper_walk is not None and abs(self.helper_walk[1] - self.helper_walk[0]) > 1e-9
        )


def _room_target(plan: _Plan, state: ControllerState, zone: ZoneSnapshot) -> _Target:
    """Demand edge / center, quiet-night cover edge, or helper hold at the live reading."""
    ctx = plan.ctx
    s = ctx.settings
    mode = ctx.mode
    sel = plan.selection
    zid = zone.zone_id
    center = ctx.bands.centers[zid]
    lo, hi = ctx.bands.active[zid]
    if zid in sel.demand_ids:
        hold = _quiet_night_condition_hold(s, zid, ctx.snap.local_hour, mode)
        if not hold and ctx.preset == PRESET_NONE and s.coordination:
            # Coordinated None: hold the reactive edge (cool: warm return
            # air / higher Tevap; heat: cold return air).
            setpoint = comfort.hold_edge_setpoint(mode, lo, hi, conditioning=False)
        else:
            setpoint = comfort.demand_setpoint(
                mode, center, lo, hi, zone.occupied, ctx.preset, s, condition_hold=hold
            )
        return _Target(quantize_setpoint(setpoint), "demand", lo, hi, condition_hold=hold)
    if sel.quiet_cover == zid:
        ext_lo, ext_hi = _extended_cover_band(s, zone, lo, hi, mode)
        setpoint = comfort.hold_edge_setpoint(mode, ext_lo, ext_hi, conditioning=True)
        return _Target(quantize_setpoint(setpoint), "helper", ext_lo, ext_hi, condition_hold=True)
    # Hold at live room temp (depth 0), then SP follows 0.5 K park steps:
    # 21 → 21.5 → 22 … while still compressing.
    previous = state.zone_head_depth_k.get(zid, 0.0)
    walked = _helper_walk_depth(
        state,
        zone,
        lo,
        hi,
        mode,
        ctx.now,
        max_depth_k=TEVAP_HOLD_MAX_K if zid in sel.tevap_ids else None,
        adapt=ctx.snap.adapt,
    )
    last_sp = state.zone_last_setpoint.get(zid)
    if last_sp is None:
        live = quantize_setpoint(zone.temp) if zone.temp is not None else center
        setpoint = min(max(live, lo), hi)
    elif mode == MODE_COOL:
        setpoint = min(max(float(last_sp) - previous + walked, lo), hi)
    else:
        setpoint = min(max(float(last_sp) + previous - walked, lo), hi)
    return _Target(quantize_setpoint(setpoint), "helper", lo, hi, helper_walk=(previous, walked))


def _adapt_track_delta(
    plan: _Plan, state: ControllerState, zone: ZoneSnapshot, setpoint: float, lo: float, hi: float
) -> float:
    """Room-frame chase: deepen while not converging, relax once past target."""
    ctx = plan.ctx
    zid = zone.zone_id
    delta = state.zone_track_delta.get(zid, TRACK_DELTA_DEFAULT_K)
    if zone.temp is not None:
        out_of_band = _out_of_band(zone, lo, hi, ctx.mode)
        if ctx.snap.adapt and out_of_band and not _depth_saturated(zone):
            delta += TRACK_DELTA_STEP_K
        elif ctx.snap.adapt and (
            zone.temp <= setpoint if ctx.mode == MODE_COOL else zone.temp >= setpoint
        ):
            delta -= TRACK_DELTA_STEP_K
        n_on = _heads(z for z in ctx.zones if plan.want_on.get(z.zone_id))
        delta = min(delta, _depth_chase_cap_k(ctx.snap, n_on, not out_of_band))
    delta = min(max(delta, TRACK_DELTA_MIN_K), TRACK_DELTA_MAX_K)
    state.zone_track_delta[zid] = delta
    return delta


def _chase_depth(
    plan: _Plan, state: ControllerState, zone: ZoneSnapshot, target: _Target, delta: float
) -> tuple[float, str]:
    """Signed head depth for a conditioning zone and its command reason.

    Continuum head depth is floored at the live chase (0.5 grid).
    """
    ctx = plan.ctx
    zid = zone.zone_id
    now = ctx.now
    walk = ctx.overshoot[zid]
    if target.helper_walk is not None:
        walked = target.helper_walk[1]
        cap = _compressing_hold_k(zone)
        if zid in plan.selection.tevap_ids:
            cap = min(cap, TEVAP_HOLD_MAX_K)
        ceiling = min(_overshoot_ceiling_k(zone, walked, walk=walk), cap)
        depth = HeadDepth(state, zid).sync(walked, now, lo=0.0, hi=max(ceiling, 0.0), zone=zone)
        return depth, target.reason
    leftover = state.zone_head_depth_k.get(zid)
    if leftover is not None and leftover <= 0.0 and zid not in state.zone_parked_since:
        # Already stepped into 0/chase via the continuum: clamp to the live
        # chase floor. Leftover positive depth without a session must not
        # skip pick_depth_k (in-band resurrection is the same B1 class).
        depth = _sync_depth(state, zone, leftover, now, walk=walk)
        if target.reason == "demand":
            return depth, "depth_chase" if depth < 0.0 else "depth_hold"
        return depth, target.reason
    lo, hi = target.depth_band(ctx.mode)
    picked, tag = pick_depth_k(
        mode=ctx.mode,
        temp=zone.temp,
        lo=lo,
        hi=hi,
        standing_load_w=zone.standing_load_w,
        n_rooms=zone.n_rooms,
        park_residuals=zone.park_residuals,
        margin_bins=zone.park_margin_bins,
        track_delta=delta,
        park_learning=ctx.settings.park_learning,
    )
    depth = _sync_depth(state, zone, picked, now, walk=walk)
    return depth, tag if target.reason == "demand" else target.reason


def _setpoint_moved(state: ControllerState, zid: str, setpoint: float) -> bool:
    last_sp = state.zone_last_setpoint.get(zid)
    return last_sp is None or abs(setpoint - last_sp) >= SETPOINT_EPSILON_K


def _condition_zone(
    plan: _Plan, state: ControllerState, zone: ZoneSnapshot, transitioned: bool, out: _Dispatch
) -> None:
    """Conditioning command: room setpoint, tracking depth, re-anchor on due."""
    ctx = plan.ctx
    zid = zone.zone_id
    now = ctx.now
    target = _room_target(plan, state, zone)
    reason = target.reason
    depth_k: float | None = None
    if ctx.settings.tracking:
        delta = _adapt_track_delta(plan, state, zone, target.setpoint, *target.depth_band(ctx.mode))
        depth_k, reason = _chase_depth(plan, state, zone, target, delta)
    # Re-anchor on spacing (chase only), room-setpoint change, helper depth
    # step, or head-internal drift vs the live device SP.
    if (
        transitioned
        or not zone.is_on
        or (_setpoint_moved(state, zid, target.setpoint) and _spacing_elapsed(state, zid, now))
        or (
            depth_k is not None
            and zone.is_on
            and _depth_command_due(
                state, zid, now, zone, depth_k, ctx.mode, force=target.depth_stepped
            )
        )
    ):
        out.send(
            Command(zid, ctx.mode, target.setpoint, reason)
            if depth_k is None
            else _command_with_depth(zid, ctx.mode, target.setpoint, reason, depth_k)
        )
        state.zone_last_setpoint[zid] = target.setpoint
    state.zone_fan[zid] = False


def _idle_zone(
    plan: _Plan, state: ControllerState, zone: ZoneSnapshot, transitioned: bool, out: _Dispatch
) -> None:
    """Off-side command: fan assist, end a fan session, or (re)assert off."""
    zid = zone.zone_id
    now = out.now
    if zid in plan.fan_zones:
        if not state.zone_fan.get(zid) or (
            zone.head_state != STATE_FAN_ONLY and _spacing_elapsed(state, zid, now)
        ):
            out.send(Command(zid, MODE_FAN, None, "fan_assist"))
        state.zone_fan[zid] = True
    elif state.zone_fan.get(zid):
        # Fan assist no longer needed: stop the fan.
        state.zone_fan[zid] = False
        out.send(Command(zid, MODE_OFF, None, "fan_off"))
    elif transitioned or (zone.is_on and _spacing_elapsed(state, zid, now)):
        # Just decided to stop, or the device reports on while it should be
        # off (e.g. manual/remote change) - reassert off, rate-limited.
        out.send(Command(zid, MODE_OFF, None, "shed" if zid in state.shed else "off"))
        state.zone_last_setpoint.pop(zid, None)
        state.zone_track_delta.pop(zid, None)
        release_hold(state, zid, now, zone)


def _emit_zone(plan: _Plan, state: ControllerState, zone: ZoneSnapshot, out: _Dispatch) -> None:
    """One zone's action this tick: direction, hold, guards, then on / off."""
    ctx = plan.ctx
    zid = zone.zone_id
    desired_on = plan.want_on.get(zid, False) and ctx.conditioning
    if _settled_by_direction(plan, state, zone, desired_on, out):
        return
    transitioned = plan.reconciliation is not None and zid in plan.reconciliation.switch
    currently_on = state.zone_on.get(zid, zone.is_on)
    if zid not in state.zone_park_preferred:
        state.zone_park_preferred[zid] = _park_preferred(zone, state)
    if zid in state.zone_parked_since and zid not in plan.selection.helper_ids:
        keep_hold = _keep_demand_hold if desired_on else _manage_hold
        if keep_hold(plan, state, zone, out):
            return
    elif not desired_on and currently_on and _enter_park(plan, state, zone, out):
        return
    if desired_on != currently_on:
        # Only shedding bypasses the guards here (hub Off returned earlier);
        # the dominant mode dropping to idle still respects them.
        guard = (
            GuardResult.ok()
            if not desired_on and zid in state.shed
            else transition_allowed(state, zid, ctx.now, desired_on, ctx.settings)
        )
        if guard.allowed:
            record_transition(state, zid, ctx.now, desired_on)
            transitioned = True
        else:
            out.blocked[zid] = guard
            if not desired_on and _run_out_park(plan, state, zone, out):
                return
            desired_on = currently_on  # the guard holds the change this tick
    if desired_on and currently_on and not transitioned and _walk_overshoot(plan, state, zone, out):
        return
    if not desired_on:
        _idle_zone(plan, state, zone, transitioned, out)
    elif ctx.conditioning:
        _condition_zone(plan, state, zone, transitioned, out)
    else:
        _ease_run_out(ctx, state, zone, out)


def tick(
    snap: HouseSnapshot,
    state: ControllerState,
    planner: planning.PlanningInputs | None = None,
) -> Decision:
    """One decision from one snapshot: the single controller entry point.

    With ``planner`` the tick also plans its receding-horizon continuation
    and commits the chosen run/stop first actions its evidence authorizes.
    """
    diag: dict = {}
    state.clamp_future(snap.now_ts)
    ctx = _settle_context(snap, state, diag)
    s = ctx.settings
    now = ctx.now
    sel = _select_zones(ctx, state, diag)
    want_on = {
        z.zone_id: z.zone_id in sel.demand_ids or z.zone_id in sel.helper_ids for z in ctx.zones
    }
    handoff = _plant_handoff(ctx, state, want_on)
    if handoff is not None:
        want_on[handoff] = True
        diag["plant_handoff"] = [handoff]
    # Planning seam: the authorized first action replaces the observed-demand
    # desire where it runs or stops differently. Guards, the direction
    # interlock, shedding, Manual and hub Off still apply downstream.
    review = _consult_planner(ctx, state, planner, want_on, sel.demand_ids, diag)
    if review is not None:
        want_on.update(review.run_changes)
    if ctx.snap.adapt:
        _update_sibling_sustain(state, ctx.zones, ctx.mode, ctx.bands.active, want_on)
    # Anchor election after want_on is known so handoff can see demand
    # siblings. It never forces want_on (that would block hold entry).
    overserve_margin = _update_anchor(
        state, ctx.snap, ctx.zones, ctx.mode, ctx.bands.centers, ctx.bands.active, want_on
    )
    diag["anchor_zone"] = state.anchor_zone
    diag["anchor_overserve_margin_k"] = overserve_margin
    diag["want"] = _want_labels(ctx, sel, state)
    _stamp_coil_clocks(state, ctx.zones, now)

    # Manual: full hands-off — no comfort commands, no shedding, no fan
    # assist, no hold sessions. Want/mode stay computed for diagnostics.
    if s.preset == PRESET_MANUAL:
        diag["manual"] = True
        enter_manual(state, now, ctx.zones)
    if s.hvac_mode == MODE_OFF:
        # Explicit hub Off supersedes everything, Manual included (A3).
        status = direction.idle_status(MODE_OFF, MODE_OFF, "forced", ctx.snap.zones, now)
        return _finish(direction.hub_off(ctx.snap.zones, state, now), state, diag, [], status, {})
    if s.preset == PRESET_MANUAL:
        status = direction.idle_status(s.hvac_mode, ctx.mode, "manual", ctx.snap.zones, now)
        return _finish([], state, diag, [], status, {})

    # 'ventilate' is advice: it widens the window-suggestion pool to every
    # warm zone; it never delays conditioning by itself.
    regime = _apply_regime_dwell(
        state, _select_regime(ctx.snap, ctx.mode, ctx.bands.centers), now, ctx.mode
    )
    diag["regime"] = regime
    suggestions, waiting = _suggest_windows(ctx, state, sel.demand, regime)
    for zid in waiting:
        want_on[zid] = False  # give the user a chance first
    diag["window_suggestions"] = suggestions
    # Fan assist: a zone out of band against the shared mode can only get
    # fan-only, and only with a useful source and a measurable effect.
    fan_effect = _select_fan_assist(ctx.snap, state, ctx.zones, ctx.bands.active, ctx.mode, want_on)
    diag["fan_assist"] = sorted(fan_effect)
    diag["fan_assist_effect_w"] = fan_effect
    shedding_active = _update_shedding(ctx, state)
    diag["shed"] = sorted(state.shed)
    sel = _withdraw_shed_and_overshoot(ctx, state, sel, want_on, diag)

    out = _Dispatch(state, now, diag)
    rec, status = _reconcile_direction(ctx, state, want_on, out)
    plan = _Plan(ctx, sel, want_on, regime, frozenset(fan_effect), rec)
    for zone in ctx.zones:
        _emit_zone(plan, state, zone, out)
    diag["shedding_active"] = shedding_active
    return _finish(out.commands, state, diag, suggestions, status, out.blocked, review)
