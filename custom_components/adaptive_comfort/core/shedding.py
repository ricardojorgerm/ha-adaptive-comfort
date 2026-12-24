"""Contracted-power shedding: pause heads over the limit, resume with real headroom."""

from __future__ import annotations

from . import power
from .house import room_need
from .tick_context import Context
from .types import ControllerState, ZoneSnapshot

SHED_ACTION_SPACING_S = 30.0
SHED_URGENT_SPACING_S = 3.0
GUARD_POWER = "power_limit"


def _shortfall_k(ctx: Context, zone: ZoneSnapshot) -> float:
    """How much conditioning the room still wants before its aim."""
    need = room_need(ctx, zone)
    return 0.0 if need is None else max(0.0, need.aim - need.level)


def _start_draw_w(ctx: Context, zone: ZoneSnapshot) -> float | None:
    """What starting this head adds: with the compressor stopped, its learned start draw."""
    snap = ctx.snap
    restarting = snap.electrical is not None and snap.electrical.compressing is False
    if restarting and snap.start_draw_w is not None:
        return max(zone.draw_w or 0.0, snap.start_draw_w)
    return zone.draw_w


def start_headroom(ctx: Context, zone: ZoneSnapshot, committed_w: float) -> tuple[bool, float]:
    """Would this start stay under the shedding threshold, and what does it add?

    ``committed_w`` is what other starts of this tick add before the meter shows
    it. Without a reading nothing is known against the start.
    """
    s = ctx.settings
    draw = _start_draw_w(ctx, zone)
    draw = power.UNKNOWN_DRAW_W if draw is None else draw
    demand = _demand_w(ctx)
    if not s.shedding_enabled or demand is None:
        return True, draw
    return demand + committed_w + draw <= s.shed_start_pct * s.limit_w, draw


def _demand_w(ctx: Context) -> float | None:
    return ctx.snap.p_demand if ctx.snap.p_demand is not None else ctx.snap.p_grid


def _restore_one(ctx: Context, state: ControllerState, p_demand: float | None) -> None:
    """Take the neediest room off the shed list once there is headroom for it.

    Its start is checked again like any other, whenever it comes.
    """
    s = ctx.settings
    waiting = [z for z in ctx.zones if z.zone_id in state.shed]
    for zone in sorted(waiting, key=lambda z: -_shortfall_k(ctx, z)):
        draw = _start_draw_w(ctx, zone)
        if power.restore_allowed(p_demand, s.limit_w, s.shed_restore_pct, draw):
            del state.shed[zone.zone_id]
            state.last_shed_action = ctx.now
            return


def update_shedding(ctx: Context, state: ControllerState) -> bool:
    """Shed or restore one step of contracted-power load (overrides everything).

    Returns whether shedding was active this tick.
    """
    s, snap, now = ctx.settings, ctx.snap, ctx.now
    if not s.shedding_enabled:
        state.shed.clear()
        return False
    active = bool(state.shed)
    p_demand = _demand_w(ctx)
    if not power.shed_needed(
        p_demand, s.limit_w, s.shed_start_pct, snap.p_grid_over_since, urgent=snap.shed_urgent
    ):
        _restore_one(ctx, state, p_demand)
        return active
    spacing = SHED_URGENT_SPACING_S if snap.shed_urgent else SHED_ACTION_SPACING_S
    if now - state.last_shed_action < spacing:
        return active
    candidates = sorted(
        (z for z in ctx.zones if state.zone(z.zone_id).on and z.zone_id not in state.shed),
        key=lambda z: (z.occupied is not False, _shortfall_k(ctx, z)),
    )
    victims = candidates if snap.shed_urgent else candidates[:1]
    for victim in victims:
        state.shed[victim.zone_id] = now
        state.last_shed_action = now
    return active or bool(victims)
