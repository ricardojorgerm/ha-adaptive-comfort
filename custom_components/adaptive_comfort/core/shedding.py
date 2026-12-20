"""Contracted-power shedding, and withdrawing what it removes from a selection."""

from __future__ import annotations

from collections.abc import Collection

from . import power
from .band_edges import _comfort_error
from .selection import _record_selection
from .tick_context import _Context, _Selection
from .types import (
    ControllerState,
)

SHED_ACTION_SPACING_S = 30.0
SHED_URGENT_SPACING_S = 3.0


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
        (z for z in ctx.zones if state.zone(z.zone_id).on and z.zone_id not in state.shed),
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
