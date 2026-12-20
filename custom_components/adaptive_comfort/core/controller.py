"""Decision engine: one pure tick from HouseSnapshot to zone commands.

The runtime (coordinator) builds a HouseSnapshot every 60 s and executes
the returned room-frame commands; ``head_frame.translate`` alone turns them
into per-head device setpoints (signed depth, drift offset as fallback).
"""

from __future__ import annotations

import dataclasses
from collections.abc import Iterable, Mapping

from . import comfort, direction, planning
from .anchor import _update_anchor
from .band_edges import _known
from .conditioning import _condition_zone
from .demand import _predicted_oob_s, _prediction_horizon_h
from .election import _release_direction, _settle_context
from .fan_assist import _select_fan_assist, _suggest_windows
from .free_ride import _update_sibling_sustain
from .head_depth import (
    HeadDepth,
    release_hold,
)
from .hold_limits import _park_preferred
from .holds import _ease_run_out, _enter_park, _manage_hold, _run_out_park, _walk_overshoot
from .modulation import _adopt_clock, _end_seek_session
from .plan_seam import _consult_planner
from .plant import GuardResult, record_transition, transition_allowed
from .quiet_night import _quiet_night_active
from .regime import (
    _apply_regime_dwell,
    _select_regime,
)
from .selection import _select_zones
from .shedding import _update_shedding, _withdraw_shed_and_overshoot
from .tick_context import _Context, _Dispatch, _Plan, _Selection, _spacing_elapsed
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


def enter_manual(state: ControllerState, now: float, zones: Iterable[ZoneSnapshot] = ()) -> None:
    """Manual: the user owns the plant; drop every adaptive intention (§7).

    Releases holds (charging probe / abort clocks), tracking depth, fan
    assist, shedding and any pending reversal. Idempotent: the adapter calls
    it on the Manual edge and the tick keeps the state clean while Manual
    persists. Observations and estimators are unaffected.
    """
    by_id = {z.zone_id: z for z in zones}
    for zid, room in state.zones.items():
        if room.parked_since is not None or room.setting is not None:
            release_hold(state, zid, now, by_id.get(zid))
        room.track_delta = None
        room.fan = None
        room.fan_ref = None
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
    room = state.zone(zid)
    room.fan = room.fan_ref = None
    room.window_since = room.window_out_since = None
    state.shed.pop(zid, None)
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
    # A probe lives only while its positive hold does.
    for room in state.zones.values():
        if room.seek_seen_ts is not None and not room.holding:
            _end_seek_session(room)
    for i, command in enumerate(commands):
        setting = state.zone(command.zone_id).setting
        if setting is not None and setting.trim_k and (command.head_depth_k or 0.0) > 0.0:
            commands[i] = dataclasses.replace(
                command, hold_offset_k=command.head_depth_k + setting.trim_k
            )
    for command in commands:
        state.zone(command.zone_id).last_cmd_mode = command.hvac_mode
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
            state.zone(zone.zone_id).last_cool = now
        elif coil_mode == MODE_HEAT:
            state.zone(zone.zone_id).last_heat = now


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
        if _known(state.zone(zid).on, zone.is_on):
            record_transition(state, zid, now, False)
        state.zone(zid).fan = False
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


def _idle_zone(
    plan: _Plan, state: ControllerState, zone: ZoneSnapshot, transitioned: bool, out: _Dispatch
) -> None:
    """Off-side command: fan assist, end a fan session, or (re)assert off."""
    zid = zone.zone_id
    now = out.now
    if zid in plan.fan_zones:
        if not state.zone(zid).fan or (
            zone.head_state != STATE_FAN_ONLY and _spacing_elapsed(state, zid, now)
        ):
            out.send(Command(zid, MODE_FAN, None, "fan_assist"))
        state.zone(zid).fan = True
    elif state.zone(zid).fan:
        # Fan assist no longer needed: stop the fan.
        state.zone(zid).fan = False
        out.send(Command(zid, MODE_OFF, None, "fan_off"))
    elif transitioned or (zone.is_on and _spacing_elapsed(state, zid, now)):
        # Just decided to stop, or the device reports on while it should be
        # off (e.g. manual/remote change) - reassert off, rate-limited.
        out.send(Command(zid, MODE_OFF, None, "shed" if zid in state.shed else "off"))
        state.zone(zid).last_setpoint = None
        state.zone(zid).track_delta = None
        release_hold(state, zid, now, zone)


def _emit_zone(plan: _Plan, state: ControllerState, zone: ZoneSnapshot, out: _Dispatch) -> None:
    """One zone's action this tick: direction, hold, guards, then on / off."""
    ctx = plan.ctx
    zid = zone.zone_id
    desired_on = plan.want_on.get(zid, False) and ctx.conditioning
    if _settled_by_direction(plan, state, zone, desired_on, out):
        return
    transitioned = plan.reconciliation is not None and zid in plan.reconciliation.switch
    currently_on = _known(state.zone(zid).on, zone.is_on)
    if state.zone(zid).park_preferred is None:
        state.zone(zid).park_preferred = _park_preferred(zone, state)
    _adopt_clock(state, zone, ctx.now)
    if state.zone(zid).parked_since is not None:
        if desired_on:
            # Wanted again: the kept-loaded session ends, the depth does not.
            # Demand modulates on from the live depth (no jump to chase).
            HeadDepth(state, zid).end_session(zone, ctx.now)
            _end_seek_session(state.zone(zid))
            out.note("hold_to_demand", zid)
        elif _manage_hold(plan, state, zone, out):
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
    if s.preset == PRESET_MANUAL or s.hvac_mode == MODE_OFF:
        # Taken out of adaptive hands: no probe outlives it.
        for room in state.zones.values():
            _end_seek_session(room)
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
