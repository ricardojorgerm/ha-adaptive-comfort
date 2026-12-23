"""Contracted-power shedding: pause heads over the limit, resume with real headroom."""

from __future__ import annotations

from . import power
from .house import room_need
from .tick_context import Context
from .types import ControllerState, ZoneSnapshot

SHED_ACTION_SPACING_S = 30.0
SHED_URGENT_SPACING_S = 3.0


def _shortfall_k(ctx: Context, zone: ZoneSnapshot) -> float:
    """How much conditioning the room still wants before its aim."""
    need = room_need(ctx, zone)
    return 0.0 if need is None else max(0.0, need.aim - need.level)


def _restore_one(ctx: Context, state: ControllerState, p_demand: float | None) -> None:
    """Restore the neediest shed zone when headroom allows.

    With the compressor stopped the first head back restarts it, so the
    headroom must hold the learned start draw, not the gentle running draw.
    """
    s, snap = ctx.settings, ctx.snap
    restarting = snap.electrical is not None and snap.electrical.compressing is False
    waiting = [z for z in ctx.zones if z.zone_id in state.shed]
    for zone in sorted(waiting, key=lambda z: -_shortfall_k(ctx, z)):
        draw = zone.draw_w
        if restarting and snap.start_draw_w is not None:
            draw = max(draw or 0.0, snap.start_draw_w)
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
        (z for z in ctx.zones if state.zone(z.zone_id).on and z.zone_id not in state.shed),
        key=lambda z: (z.occupied is not False, _shortfall_k(ctx, z)),
    )
    victims = candidates if snap.shed_urgent else candidates[:1]
    for victim in victims:
        state.shed[victim.zone_id] = now
        state.zone(victim.zone_id).paused_ts = now
        state.last_shed_action = now
    return active or bool(victims)
