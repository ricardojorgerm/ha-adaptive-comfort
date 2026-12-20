"""Phase 2: which rooms run as demand, helpers, pack or coil-loading extras."""

from __future__ import annotations

from collections.abc import Collection

from . import comfort
from .band_edges import _park_ok_now, _reached_far_edge, _same_mode_override
from .demand import _wants_conditioning
from .free_ride import _mixing_free_rider
from .head_depth import (
    DEPTH_STEP_K,
)
from .hold_limits import COP_TABLE_ADVANTAGE
from .quiet_night import (
    _apply_quiet_night,
    _quiet_night_active,
    _quiet_night_bank_active,
    _quiet_night_bank_needed,
)
from .tick_context import _Context, _heads, _Selection
from .types import (
    MODE_AUTO,
    MODE_COOL,
    MODE_HEAT,
    PRESET_AWAY,
    PRESET_ECO,
    ControllerState,
    HouseSnapshot,
    ZoneSnapshot,
)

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
        if state.zone(zone.zone_id).parked_since is None:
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
    candidates.sort(key=lambda z: (not (z.is_on or state.zone(z.zone_id).on), z.zone_id))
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
        currently = zone.is_on or state.zone(zone.zone_id).on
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
    return not any(z.is_on or state.zone(z.zone_id).on for z in zones)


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
