"""Window suggestions: outdoor air that would do the compressor's work for free."""

from __future__ import annotations

from collections.abc import Collection

from .tick_context import Context
from .types import MODE_COOL, MODE_HEAT, ControllerState, ZoneSnapshot

# Outdoors clearly on the helpful side of the room, someone present.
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


def suggest_windows(
    ctx: Context, state: ControllerState, wanting: Collection[str], regime: str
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
        else [z for z in ctx.zones if z.zone_id in wanting]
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
