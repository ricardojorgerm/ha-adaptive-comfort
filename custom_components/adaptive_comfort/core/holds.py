"""Kept-loaded holds: enter, modulate, keep and release a head nobody wants on."""

from __future__ import annotations

from .anchor import _anchor_active
from .band_edges import _known, _out_of_band, _overcorrected, _park_ok_now, _recent, _under_breached
from .free_ride import _mixing_free_rider
from .head_depth import (
    DEPTH_STEP_K,
    PARK_MARGIN_K,
    PARK_MARGIN_MAX_K,
    TRACK_DELTA_MIN_K,
    HeadDepth,
    clamp_depth,
    release_hold,
)
from .hold_limits import (
    _compressing_hold_k,
    _overshoot_ceiling_k,
    _park_entry_margin,
    _park_exploit_ok,
    _park_preferred,
    _raise_park_preferred,
    _settle_park_preferred,
    _shallower_depth_useful,
)
from .modulation import (
    DRIFT_TOL_K_H,
    _apply_step,
    _helper_walk_depth,
    _hold_step,
    _less,
    _response,
    _seek_lower,
    _solo_idle,
    _Step,
    _warming_ceiling_k,
)
from .plant import transition_allowed
from .tick_context import (
    COIL_DRY_S,
    _command_with_depth,
    _Context,
    _covering_siblings,
    _Dispatch,
    _Plan,
    _sibling_wanted,
)
from .types import (
    MODE_COOL,
    MODE_HEAT,
    ControllerState,
    ZoneSnapshot,
)

# A probe that never produced an observation should be cheap to retry.
PARK_PROBE_RETRY_S = 1800.0
PARK_MIN_DWELL_S = 600.0
PARK_PROBE_S = 900.0
PARK_PROBE_SPACING_S = 6.0 * 3600.0


def _held_depth(state: ControllerState, zid: str) -> float:
    """Signed depth to adapt from: live depth, else the hold mirror, else preferred."""
    room = state.zone(zid)
    return _known(room.head_depth_k, _known(room.park_preferred, PARK_MARGIN_K))


def _hold_residual(
    out: _Dispatch, zone: ZoneSnapshot, mode: str, depth_k: float, *, force: bool
) -> None:
    """Keep a zone that wants conditioning on a residual hold."""
    out.send_depth_if_due(zone, mode, "depth_residual", depth_k, force=force)
    out.state.zone(zone.zone_id).fan = False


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


def _dry_coil_step(
    state: ControllerState,
    zone: ZoneSnapshot,
    pmode: str | None,
    depth: float,
    out: _Dispatch,
    *,
    must_run: bool,
) -> bool:
    """A fan-type hold over a wet coil re-evaporates condensate: step depth down.

    Coil protection, so not paced by the response wait. Toward zero / off
    rather than a hard release; off only once positive depth is spent. True
    while the hold stays.
    """
    zid = zone.zone_id
    if depth > 0.0:
        step = _Step(clamp_depth(depth - DEPTH_STEP_K), "more", "coil_wet")
        _apply_step(state, zone, step, out.now, out.diag, role="hold")
        depth = HeadDepth(state, zid).current or 0.0
        out.note("park_coil_wet_step", zid)
        if depth > 0.0 or must_run:
            if pmode is not None:
                out.send(_command_with_depth(zid, pmode, None, "park", depth))
            return True
    release_hold(state, zid, out.now, zone)
    out.note("park_coil_wet_released", zid)
    return False


def _manage_hold(plan: _Plan, state: ControllerState, zone: ZoneSnapshot, out: _Dispatch) -> bool:
    """A kept-loaded head nobody wants on: modulate, keep or release it.

    Signed depth moves one step per response wait on credible room
    evidence. A head that must stay loaded (prefer-continuous anchor, pack,
    plant / zone min-on) may ease through zero into a gentle chase; a
    discretionary hold (probe, sibling exploit) is released instead once
    even zero-hold cannot carry the load. True when the hold is this zone's
    action this tick; False hands the zone (hold ended) to off handling.
    """
    ctx = plan.ctx
    sel = plan.selection
    zid = zone.zone_id
    now = ctx.now
    since = state.zone(zid).parked_since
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
    preferred = _known(state.zone(zid).park_preferred, PARK_MARGIN_K)
    keep = pmode in (MODE_HEAT, MODE_COOL) and _anchor_active(
        state, ctx.settings, pmode, zid, sel.pack_ids
    )
    must_run = keep or not off_allowed or ctx.plant_min_on
    depth = _held_depth(state, zid)
    step = _Step(depth, "steady", "idle_house")
    ceiling = PARK_MARGIN_MAX_K
    changed = False
    if (
        ctx.snap.adapt
        and off_allowed
        and zid not in state.shed
        and pmode == MODE_COOL
        and depth > 0.0
        and zone.park_current_is_fan_type is True
        and _recent(state.zone(zid).last_cool, now, COIL_DRY_S)
        and not _overcorrected(zone, lo, hi, pmode)
    ):
        return _dry_coil_step(state, zone, pmode, depth, out, must_run=must_run)
    if pmode in (MODE_HEAT, MODE_COOL):
        ceiling = (
            _compressing_hold_k(zone)
            if zid in sel.pack_ids
            else _overshoot_ceiling_k(zone, depth, walk=walk)
        )
        floor = -TRACK_DELTA_MIN_K if must_run else 0.0
        resp = _response(state, zone, pmode, now) if ctx.snap.adapt else None
        step = (
            _Step(depth, "steady", "same_sample")
            if resp is None
            else _hold_step(
                zone,
                pmode,
                depth,
                lo,
                hi,
                floor=floor,
                ceiling=ceiling,
                resp=resp,
                solo_idle=_solo_idle(plan, state, zid),
            )
        )
        if (
            resp is not None
            and resp.paced
            and step.depth < floor - 1e-9
            and step.action not in ("more", "at_floor")
        ):
            # A hold inherited a chase deeper than any hold allows: ease it
            # toward the floor one paced step at a time, never in one jump
            # and never while the room still asks for more output.
            step = _Step(min(floor, step.depth + DEPTH_STEP_K), "less", "ease_inherited_chase")
        if resp is not None and not walk:
            step = _seek_lower(
                plan,
                state,
                zone,
                pmode,
                step,
                lo,
                hi,
                floor=floor,
                ceiling=ceiling,
                resp=resp,
                solo_idle=_solo_idle(plan, state, zid),
            )
        changed = _apply_step(state, zone, step, now, out.diag, role="hold", resp=resp)
        depth = HeadDepth(state, zid).current
        if changed and step.reason == "output_excessive" and not walk:
            _raise_park_preferred(state, zone, depth)
    if _overcorrected(zone, lo, hi, pmode):
        if off_allowed:
            # Head cannot hold temperature at any useful depth: idle it.
            release_hold(state, zid, now, zone)
            out.note("park_overcorrected", zid)
            return False
        # Min-runtime forbids off: hold at the ceiling (an overshoot walk
        # keeps the depth it stepped to).
        if not walk and depth < ceiling - 1e-9:
            changed = (
                _apply_step(
                    state, zone, _Step(ceiling, "less", "overcorrected"), now, out.diag, role="hold"
                )
                or changed
            )
            depth = HeadDepth(state, zid).current
        out.note("park_overcorrected_held", zid)
        if pmode is not None:
            out.send_depth_if_due(zone, pmode, "park", depth, force=changed)
        return True
    dwell_ok = now - since >= PARK_MIN_DWELL_S
    if _out_of_band(zone, lo, hi, pmode) and (dwell_ok or _under_breached(zone, lo, hi, pmode)):
        # Load beat the held output and nobody selected this zone to
        # condition (free ride, energy wait, deferral): release.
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
            _settle_park_preferred(state, zone, depth)
        release_hold(state, zid, now, zone)
        return False
    if step.action == "at_floor" and not must_run:
        # Even a zero hold no longer carries the load of a discretionary
        # hold: idle it (the band edge brings it back as ordinary demand).
        release_hold(state, zid, now, zone)
        out.note("hold_exhausted", zid)
        return False
    if pmode is not None:
        out.send_depth_if_due(zone, pmode, "park", depth, force=changed)
    return True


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
    """A session change alone never resets an already modulating head."""
    zid = zone.zone_id
    state.zone(zid).parked_since = out.now
    current = state.zone(zid).head_depth_k
    if current is not None and (
        (zone.is_on and zone.head_mode == mode)
        or any(h.available and h.selected_mode == mode for h in zone.heads)
    ):
        # Keep the last response clock too. A room which has just reached
        # equilibrium can be stable on either side of zero.
        out.diag.setdefault("modulation", {})[zid] = {
            "role": "hold",
            "depth_k": current,
            "action": "steady",
            "reason": "demand_satisfied",
        }
        out.send_depth_if_due(zone, mode, "park", current)
        out.note("parked", zid)
        return
    _apply_step(
        state,
        zone,
        _Step(clamp_depth(depth_k), "start", "hold_entry"),
        out.now,
        out.diag,
        role="hold",
    )
    state.zone(zid).depth_changed_ts = out.now
    if zone.temp is not None:
        state.zone(zid).park_ref = zone.temp
    out.send(_command_with_depth(zid, mode, None, "park", HeadDepth(state, zid).current))
    out.note("parked", zid)


def _probe_due(state: ControllerState, zone: ZoneSnapshot, now: float) -> bool:
    zid = zone.zone_id
    return (
        zone.park_residuals is None
        and now - (state.zone(zid).last_park_probe or 0.0) >= PARK_PROBE_SPACING_S
        and now - (state.zone(zid).last_park_abort or 0.0) >= PARK_PROBE_RETRY_S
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
    state.zone(zid).park_preferred = preferred
    _start_hold(state, out, zone, ctx.mode, entry)
    if probe_due and not plant_hold:
        state.zone(zid).park_probe_entry = zone.park_samples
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
        or state.zone(zid).parked_since is not None
        or mode not in (MODE_HEAT, MODE_COOL)
        or not _park_ok_now(zone, *plan.ctx.bands.active[zid], mode)
    ):
        return False
    _start_hold(state, out, zone, mode, _entry_depth(plan, state, zone, mode))
    return True


def _walk_overshoot(
    plan: _Plan, state: ControllerState, zone: ZoneSnapshot, out: _Dispatch
) -> bool:
    """Min-on / leftover demand past the unwidened far edge: reduce output, don't chase.

    One step per response wait toward the overshoot-aware ceiling unless
    the room is already credibly coming back.
    """
    ctx = plan.ctx
    zid = zone.zone_id
    if not ctx.overshoot[zid] or zid in plan.selection.helper_ids:
        return False
    depth = _held_depth(state, zid)
    ceiling = _overshoot_ceiling_k(zone, depth, walk=True)
    resp = _response(state, zone, ctx.mode, ctx.now) if ctx.snap.adapt else None
    if resp is None or state.zone(zid).head_depth_k is None:
        step = _Step(depth, "steady", "same_sample" if resp is None else "walk_entry")
    elif not resp.paced:
        step = _Step(depth, "wait", "response_wait")
    elif resp.rate_k_h is not None and resp.rate_k_h - resp.sigma_k_h > DRIFT_TOL_K_H:
        step = _Step(depth, "steady", "returning")
    else:
        ceiling = _warming_ceiling_k(
            zone,
            ctx.mode,
            depth,
            ceiling,
            ctx.bands.base[zid][1],
            resp,
            solo_idle=_solo_idle(plan, state, zid),
        )
        step = _less(depth, ceiling, "overshoot")
    changed = _apply_step(state, zone, step, ctx.now, out.diag, role="overshoot", resp=resp)
    _hold_residual(out, zone, ctx.mode, HeadDepth(state, zid).current, force=changed)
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
    changed = _apply_step(
        state,
        zone,
        _Step(-TRACK_DELTA_MIN_K, "steady", "house_idle_runout"),
        out.now,
        out.diag,
        role="runout",
    )
    out.send_depth_if_due(zone, zone.head_mode, "runout", -TRACK_DELTA_MIN_K, force=changed)
