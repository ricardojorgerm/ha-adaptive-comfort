"""Fan sharing: bring a switched-off room into its band without starting its head.

The step between "off" and "start". A head that only blows moves heat (or
cold) that is already there, from either of two sources:

* **its own coil**: another head conditions, and refrigerant passing through
  the switched-off coil makes it hot in heating. In cooling a coil counts only
  while it is measured to be clearly colder than the room.
* **the house**: air from the other rooms is on the helpful side of this one.

It starts early enough to work, runs long enough to matter, and is kept only
where the room answers.
"""

from __future__ import annotations

from collections.abc import Mapping

from . import comfort, night
from .house import FALLING_K_H, HousePlan
from .need import Need, recent, sign
from .tick_context import COIL_DRY_S, Context
from .tracker import room_rate
from .types import MODE_COOL, MODE_HEAT, ControllerState, ZoneSnapshot, ZoneState

FAN_MIN_RUN_S = 20.0 * 60.0  # the owner's choice: shorter nudges do nothing
FAN_EFFECT_S = 45.0 * 60.0  # time the room needs to show the fan at work
FAN_EFFECT_MIN_K = 0.1
FAN_BACKOFF_S = 6 * 3600.0
FAN_ASSIST_MIN_DEV_K = 0.3
HOUSE_HELP_K = 0.3  # house air this far on the helpful side is worth moving
TOO_FAST_K_H = 1.0  # a room falling this fast needs its head, not a fan
WARM_COIL_S = 10.0 * 60.0  # a coil that just heated still holds useful warmth
COIL_HELP_K = 5.0
RATE_WINDOW_S = 1200.0


def _house_air_k(zone: ZoneSnapshot, mode: str) -> float | None:
    """How far the rest of the house is on the more-conditioned side of this room."""
    if not zone.door_open or not zone.mixing_coupling_w_per_k or zone.mixing_gain_w is None:
        return None
    return sign(mode) * zone.mixing_gain_w / zone.mixing_coupling_w_per_k


def _neighbours_can_give(ctx: Context, zone: ZoneSnapshot, plan: HousePlan, side: float) -> bool:
    """No other occupied room is, or would be pulled, out of its own band.

    ``side``: +1 for a room that needs conditioning, -1 for one that had too much.
    """
    s = ctx.settings
    return not any(
        (need := plan.needs[z.zone_id]) is not None
        and (need.short_k if side > 0.0 else need.excess_k) > -FAN_ASSIST_MIN_DEV_K
        and comfort.effective_zone_occupied(s, z.occupied) is not False
        for z in ctx.zones
        if z.zone_id != zone.zone_id
    )


def _coil_helps(ctx: Context, zone: ZoneSnapshot, need: Need, plan: HousePlan) -> bool:
    """Refrigerant from a running head makes this switched-off coil useful now."""
    sources = [z for z in ctx.zones if z.zone_id in plan.runs and z.head_mode == need.mode]
    if not sources or plan.plant.compressing is False:
        return False
    if any(h.reported_action == "defrosting" for z in ctx.zones for h in z.heads):
        return False
    # Every source about to stop would strand the nudge.
    if zone.zone_id not in _fanned(ctx) and all(
        (n := plan.needs[z.zone_id]) is None or n.excess_k > -0.1 for z in sources
    ):
        return False
    if zone.coil_c is None:
        return need.mode == MODE_HEAT
    return sign(need.mode) * (zone.coil_c - zone.temp) >= COIL_HELP_K


def _fanned(ctx: Context) -> frozenset[str]:
    return frozenset(z.zone_id for z in ctx.zones if z.head_state == "fan_only")


def _source(
    ctx: Context, room: ZoneState, zone: ZoneSnapshot, need: Need, plan: HousePlan
) -> str | None:
    """Where a room that needs more conditioning can get it from without its head."""
    if _coil_helps(ctx, zone, need, plan):
        return "coil"
    air = _house_air_k(zone, need.mode)
    wet = recent(room.last_cool, ctx.now, COIL_DRY_S)
    if (
        air is not None
        and air >= HOUSE_HELP_K
        and not wet
        and _neighbours_can_give(ctx, zone, plan, 1.0)
    ):
        return "house"
    return None


def _against_source(
    ctx: Context, room: ZoneState, zone: ZoneSnapshot, need: Need, plan: HousePlan
) -> str | None:
    """Help for a room past its over-conditioned edge: the shared mode cannot serve it."""
    if recent(room.last_cool, ctx.now, COIL_DRY_S):
        return None
    heating = plan.plant.on or any(z.head_mode == MODE_HEAT for z in ctx.zones)
    if need.mode == MODE_HEAT and heating:
        return None  # the idle coil is warm: a fan would heat the room further
    if need.mode == MODE_COOL and recent(room.last_heat, ctx.now, WARM_COIL_S):
        return "coil"
    air = _house_air_k(zone, need.mode)
    helps = air is not None and -air >= HOUSE_HELP_K
    return "house" if helps and _neighbours_can_give(ctx, zone, plan, -1.0) else None


def _wants_fan(room: ZoneState, zone: ZoneSnapshot, need: Need, now: float) -> bool:
    """Heading out of the band within the time a fan needs, or not back at its aim yet."""
    if room.fan_since is not None:
        return need.level < need.aim or now - room.fan_since < FAN_MIN_RUN_S
    rate = room_rate(zone, need.mode, now - RATE_WINDOW_S, now)
    if rate is None:
        return need.short_k > 0.0
    lands = need.level + rate * FAN_EFFECT_S / 3600.0
    return rate < -FALLING_K_H / 3 and rate > -TOO_FAST_K_H and lands < need.under


def _effective(room: ZoneState, zone: ZoneSnapshot, need: Need, side: float, now: float) -> bool:
    """Judge a run only once it lasted the room's response time.

    ``fan_ref`` holds the reading and its speed when the run began: the fan must
    have bent that course toward comfort by a measurable amount.
    """
    elapsed = now - room.fan_since
    if elapsed < FAN_EFFECT_S or room.fan_ref is None:
        return True
    level, rate = room.fan_ref
    hours = elapsed / 3600.0
    if side * (need.level - (level + rate * hours)) >= FAN_EFFECT_MIN_K:
        room.fan_since = room.fan_since if side > 0.0 else now
        room.fan_ref = room.fan_ref if side > 0.0 else (need.level, rate)
        return True
    room.fan_backoff = now
    return False


def share_fans(ctx: Context, state: ControllerState, plan: HousePlan) -> Mapping[str, str]:
    """Switched-off rooms to run fan-only, and the source each draws on."""
    s, now = ctx.settings, ctx.now
    if not (s.multisplit and s.fan_assist and ctx.conditioning):
        return {}
    picked: dict[str, str] = {}
    for zone in ctx.zones:
        zid = zone.zone_id
        room, need = state.zone(zid), plan.needs[zid]
        if (
            need is None
            or zid in plan.runs
            or zid in plan.plant.on
            or zid in state.shed
            or comfort.effective_zone_occupied(s, zone.occupied) is False
            or night.quiet_hours(s, zid, ctx.snap.local_hour)
            or recent(room.fan_backoff, now, FAN_BACKOFF_S)
        ):
            continue
        if need.excess_k >= FAN_ASSIST_MIN_DEV_K:
            side, source = -1.0, _against_source(ctx, room, zone, need, plan)
        elif need.excess_k < 0.0 and _wants_fan(room, zone, need, now):
            side, source = 1.0, _source(ctx, room, zone, need, plan)
        else:
            continue
        if source is None:
            continue
        if room.fan_since is None:
            room.fan_since = now
            rate = room_rate(zone, need.mode, now - RATE_WINDOW_S, now) or 0.0
            room.fan_ref = (need.level, rate)
        if _effective(room, zone, need, side, now):
            picked[zid] = source
    return picked
