"""Decision engine: one pure tick from HouseSnapshot to zone commands.

The runtime (coordinator) builds a HouseSnapshot every 60 s and executes
the returned room-frame commands; ``head_frame.translate`` alone turns them
into per-head device setpoints (signed depth, drift offset as fallback).
"""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping

from . import comfort, direction, house, planning
from .election import settle_context
from .fan_sharing import share_fans
from .head_depth import release_hold
from .need import running
from .plan_seam import consult_planner
from .plant import GuardResult, record_transition, transition_allowed
from .regime import apply_regime_dwell, select_regime
from .shedding import GUARD_POWER, start_headroom, update_shedding
from .tick_context import Context, Dispatch, spacing_elapsed
from .tracker import Run, track
from .types import (
    MODE_COOL,
    MODE_FAN,
    MODE_HEAT,
    MODE_OFF,
    PRESET_MANUAL,
    STATE_FAN_ONLY,
    Command,
    ControllerState,
    Decision,
    DirectionStatus,
    HouseSnapshot,
    ZoneSnapshot,
    conditioning_mode,
)
from .windows import suggest_windows


def enter_manual(state: ControllerState) -> None:
    """Manual: the user owns the plant; drop every adaptive intention.

    Idempotent: the adapter calls it on the Manual edge and the tick keeps the
    state clean while Manual persists. Observations and estimators are
    unaffected.
    """
    for zid, room in state.zones.items():
        release_hold(state, zid)
        room.fan_since = room.fan_ref = None
        room.paused_ts = room.covered_since = None
    state.shed.clear()
    state.last_shed_action = 0.0
    comfort.clear_override(state)


def disable_zone(state: ControllerState, zid: str) -> None:
    """A zone leaves adaptive control: drop its adaptive bookkeeping.

    Actuation on the disable edge is the adapter's (never under Manual
    except hub Off); this only keeps state from latching a stale intention.
    """
    release_hold(state, zid)
    room = state.zone(zid)
    room.fan_since = room.fan_ref = None
    room.paused_ts = room.covered_since = None
    room.window_since = room.window_out_since = None
    state.shed.pop(zid, None)
    if state.override_zone == zid:
        comfort.clear_override(state)


def _stamp_coil_clocks(state: ControllerState, zones: list[ZoneSnapshot], now: float) -> None:
    """Wet/cold coil after cooling, warm coil after heating (Manual included)."""
    for zone in zones:
        coil_mode = conditioning_mode(zone.head_state)
        if coil_mode == MODE_COOL:
            state.zone(zone.zone_id).last_cool = now
        elif coil_mode == MODE_HEAT:
            state.zone(zone.zone_id).last_heat = now


def _reconcile_direction(
    ctx: Context, state: ControllerState, want_on: Mapping[str, bool], out: Dispatch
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
            release_hold(state, zone.zone_id)
    out.blocked.update({zid: g for zid, g in rec.hold.items() if g is not None})
    return rec, rec.status


def _settled_by_direction(
    ctx: Context,
    rec: direction.Reconciliation | None,
    state: ControllerState,
    zone: ZoneSnapshot,
    wanted: bool,
    out: Dispatch,
) -> bool:
    """Apply the reconciliation to one zone; True when that is its action this tick."""
    if rec is None:
        return False
    zid = zone.zone_id
    if zid in rec.stop:
        out.send(Command(zid, MODE_OFF, None, "direction_stop"))
        if running(state.zone(zid).on, zone):
            record_transition(state, zid, out.now, False)
        state.zone(zid).fan_since = None
        return True
    if zid in rec.hold:
        return True  # legal stop or dispatched change still pending
    if zid in rec.switch:
        # One fresh compatible selection: a start in the new direction.
        record_transition(state, zid, out.now, True)
        return False
    if wanted and not direction.selected_in(rec.heads_by_zone[zid], ctx.mode):
        gate = rec.start_gate(zid)
        if not gate.clear:
            out.blocked[zid] = GuardResult(False, direction.GUARD_DIRECTION, gate.release_ts)
            return True
    return False


def _idle_zone(
    state: ControllerState,
    zone: ZoneSnapshot,
    fan: bool,
    stopped: bool,
    reason: str,
    out: Dispatch,
) -> None:
    """Off-side command: fan only, end a fan session, or (re)assert off."""
    zid, room = zone.zone_id, state.zone(zone.zone_id)
    due = spacing_elapsed(state, zid, out.now)
    if fan:
        if room.last_cmd_mode != MODE_FAN or (zone.head_state != STATE_FAN_ONLY and due):
            out.send(Command(zid, MODE_FAN, None, "fan_assist"))
        return
    if room.fan_since is not None:
        room.fan_since = room.fan_ref = None
        out.send(Command(zid, MODE_OFF, None, "fan_off"))
    elif stopped or (zone.is_on and due):
        # Just decided to stop, or the device reports on while it should be
        # off (e.g. manual/remote change) - reassert off, rate-limited.
        out.send(Command(zid, MODE_OFF, None, reason))
    release_hold(state, zid)


def _emit_zone(
    ctx: Context,
    plan: house.HousePlan,
    rec: direction.Reconciliation | None,
    fans: Mapping[str, str],
    state: ControllerState,
    zone: ZoneSnapshot,
    out: Dispatch,
) -> None:
    """One zone's action this tick: direction, guards, then on / off."""
    zid = zone.zone_id
    run = plan.runs.get(zid)
    if _settled_by_direction(ctx, rec, state, zone, run is not None, out):
        return
    changed = rec is not None and zid in rec.switch
    on = running(state.zone(zid).on, zone)
    if (run is not None) != on:
        # Only shedding bypasses the guards here (hub Off returned earlier).
        shed = run is None and zid in state.shed
        guard = (
            GuardResult.ok()
            if shed
            else transition_allowed(state, zid, ctx.now, run is not None, ctx.settings)
        )
        if run is not None and guard.allowed:
            fits, draw = start_headroom(ctx, zone, out.starting_w)
            if fits:
                out.starting_w += draw
            else:
                guard = GuardResult(False, GUARD_POWER)
        if guard.allowed:
            record_transition(state, zid, ctx.now, run is not None, paused=shed)
            changed = True
        else:
            out.blocked[zid] = guard
            if run is None:  # the stop has to wait: keep tracking until it may
                run = Run("min_on", house.aim_c(ctx, zone, ctx.mode), ease=True)
            else:
                run = None
    if run is None:
        _idle_zone(state, zone, zid in fans, changed, plan.why.get(zid, "off"), out)
        return
    mode = ctx.mode if ctx.conditioning else zone.head_mode
    if mode is not None:
        track(ctx, zone, plan.needs[zid], run, mode, plan.plant, out, starting=changed)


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
    ctx = settle_context(snap, state, diag)
    s, now = ctx.settings, ctx.now
    _stamp_coil_clocks(state, ctx.zones, now)
    if s.hvac_mode == MODE_OFF or s.preset == PRESET_MANUAL:
        return _hands_off(ctx, state, diag)

    # 'ventilate' is advice: it widens the window-suggestion pool to every
    # warm zone; it never delays conditioning by itself.
    regime = apply_regime_dwell(
        state, select_regime(ctx.snap, ctx.mode, ctx.bands.centers), now, ctx.mode
    )
    diag["regime"] = regime
    wanting = house.asks(ctx, state)
    suggestions, waiting = suggest_windows(ctx, state, wanting, regime)
    diag["window_suggestions"] = suggestions
    diag["shedding_active"] = update_shedding(ctx, state)
    diag["shed"] = sorted(state.shed)
    plan = house.decide(ctx, state, wanting, waiting, sustained=regime == "continuous", diag=diag)
    # Planning seam: the authorized first action replaces the observed-demand
    # desire where it runs or stops differently. Guards and the direction
    # interlock still apply downstream.
    review = consult_planner(ctx, state, planner, plan, wanting, diag)
    if review is not None:
        house.review_changes(ctx, state, plan, review.run_changes)
    fans = share_fans(ctx, state, plan)
    diag["fan_assist"] = dict(fans)
    diag["demand"] = sorted(wanting)
    diag["want"] = {zid: "demand" if zid in plan.runs else "off" for zid in plan.why}
    diag["why"] = dict(plan.why)

    out = Dispatch(state, now, diag)
    rec, status = _reconcile_direction(ctx, state, {zid: True for zid in plan.runs}, out)
    for zone in ctx.zones:
        _emit_zone(ctx, plan, rec, fans, state, zone, out)
    diag["direction"] = dataclasses.asdict(status)
    diag["blocked"] = {zid: guard.as_dict() for zid, guard in out.blocked.items()}
    return Decision(
        out.commands,
        state,
        diag,
        suggestions,
        direction=status,
        blocked=out.blocked,
        planning_review=review,
    )


def _hands_off(ctx: Context, state: ControllerState, diag: dict) -> Decision:
    """Hub Off stops every head, Manual included; Manual alone commands nothing.

    What the rooms would ask for stays visible.
    """
    off = ctx.settings.hvac_mode == MODE_OFF
    wanting = house.asks(ctx, state)
    diag["demand"] = sorted(wanting)
    diag["want"] = {z.zone_id: "demand" if z.zone_id in wanting else "off" for z in ctx.zones}
    if ctx.settings.preset == PRESET_MANUAL:
        diag["manual"] = True
        enter_manual(state)
    commands = direction.hub_off(ctx.snap.zones, state, ctx.now) if off else []
    for command in commands:
        state.zone(command.zone_id).last_cmd_mode = command.hvac_mode
    status = direction.idle_status(
        ctx.settings.hvac_mode,
        MODE_OFF if off else ctx.mode,
        "forced" if off else "manual",
        ctx.snap.zones,
        ctx.now,
    )
    diag["direction"] = dataclasses.asdict(status)
    diag["blocked"] = {}
    return Decision(commands, state, diag, [], direction=status)
