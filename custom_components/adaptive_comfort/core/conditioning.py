"""Wanted rooms: room-frame target, depth bounds and the command that runs them."""

from __future__ import annotations

from dataclasses import dataclass

from . import comfort
from .band_edges import _extended_cover_band, _large_breach, _out_of_band
from .head_depth import (
    DEPTH_MAX_K,
    PARK_MARGIN_MAX_K,
    TRACK_DELTA_DEFAULT_K,
    TRACK_DELTA_MAX_K,
    TRACK_DELTA_MIN_K,
    HeadDepth,
    clamp_depth,
    quantize_depth,
    quantize_setpoint,
)
from .hold_limits import (
    _compressing_hold_k,
    _depth_chase_cap_k,
    _depth_saturated,
    _extraction_none_at_depth,
    _hysteresis_ceiling_k,
    _overshoot_ceiling_k,
)
from .modulation import (
    _adopt_clock,
    _apply_step,
    _demand_step,
    _helper_walk_depth,
    _response,
    _solo_idle,
    _Step,
    _warming_ceiling_k,
)
from .park import (
    pick_depth_k,
)
from .quiet_night import _quiet_night_condition_hold
from .selection import TEVAP_HOLD_MAX_K
from .tick_context import (
    _command_with_depth,
    _depth_command_due,
    _Dispatch,
    _heads,
    _Plan,
    _spacing_elapsed,
)
from .types import (
    MODE_COOL,
    MODE_HEAT,
    PRESET_NONE,
    Command,
    ControllerState,
    ZoneSnapshot,
)

SETPOINT_EPSILON_K = 0.25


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
    # Unquantized room-frame goal demand modulation steers toward.
    goal: float | None = None

    def depth_band(self, mode: str) -> tuple[float, float]:
        """The band depth selection reads: a conditioning hold chases to its edge."""
        if not self.condition_hold:
            return self.lo, self.hi
        if mode == MODE_COOL:
            return self.lo, min(self.hi, self.setpoint)
        return max(self.lo, self.setpoint), self.hi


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
        return _Target(
            quantize_setpoint(setpoint), "demand", lo, hi, condition_hold=hold, goal=setpoint
        )
    if sel.quiet_cover == zid:
        ext_lo, ext_hi = _extended_cover_band(s, zone, lo, hi, mode)
        setpoint = comfort.hold_edge_setpoint(mode, ext_lo, ext_hi, conditioning=True)
        return _Target(
            quantize_setpoint(setpoint),
            "helper",
            ext_lo,
            ext_hi,
            condition_hold=True,
            goal=setpoint,
        )
    # Hold at live room temp (depth 0), then SP follows 0.5 K hold steps:
    # 21 → 21.5 → 22 … while still compressing.
    previous = state.zone(zid).head_depth_k or 0.0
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
    last_sp = state.zone(zid).last_setpoint
    if last_sp is None:
        live = quantize_setpoint(zone.temp) if zone.temp is not None else center
        setpoint = min(max(live, lo), hi)
    elif mode == MODE_COOL:
        setpoint = min(max(float(last_sp) - previous + walked, lo), hi)
    else:
        setpoint = min(max(float(last_sp) + previous - walked, lo), hi)
    return _Target(quantize_setpoint(setpoint), "helper", lo, hi, helper_walk=(previous, walked))


def _setpoint_moved(state: ControllerState, zid: str, setpoint: float) -> bool:
    last_sp = state.zone(zid).last_setpoint
    return last_sp is None or abs(setpoint - last_sp) >= SETPOINT_EPSILON_K


def _demand_bounds(
    plan: _Plan, state: ControllerState, zone: ZoneSnapshot, target: _Target
) -> tuple[float, float]:
    """Deepest chase (in-band pack cap, saturation) and the highest demand depth."""
    ctx = plan.ctx
    lo, hi = target.depth_band(ctx.mode)
    out_of_band = _out_of_band(zone, lo, hi, ctx.mode)
    n_on = _heads(z for z in ctx.zones if plan.want_on.get(z.zone_id))
    chase = min(TRACK_DELTA_MAX_K, _depth_chase_cap_k(ctx.snap, n_on, not out_of_band))
    floor = -quantize_depth(max(chase, TRACK_DELTA_MIN_K))
    current = state.zone(zone.zone_id).head_depth_k
    if _depth_saturated(zone) and current is not None and current <= 0.0:
        floor = max(floor, current)  # the device cannot express a deeper chase
    residual = (
        ctx.settings.park_learning
        and zone.park_residuals is True
        and not out_of_band
        and zone.temp is not None
    )
    return floor, (_hysteresis_ceiling_k(zone) if residual else 0.0)


def _depth_reason(depth: float) -> str:
    if depth < 0.0:
        return "depth_track"
    return "depth_hold" if depth == 0.0 else "depth_residual"


def _prompt_demand_step(
    zone: ZoneSnapshot,
    target: _Target,
    mode: str,
    current: float,
    floor: float,
    ceiling: float,
) -> _Step | None:
    """Steps that need no response wait: the evidence is already in hand.

    A positive depth the learned map shows moves no heat cannot carry
    demand, so it drops to the demand ceiling at once. A credible large
    excursion (confirmed past the edge by ``large_k``) goes straight to the
    gentle chase a fresh start would get — never deeper; further steps are
    paced as usual. Marginal breaches keep easing one step per wait.
    """
    if current > ceiling + 1e-9 and _extraction_none_at_depth(zone, current):
        return _Step(clamp_depth(ceiling), "more", "no_output_at_depth")
    gentle = max(floor, -TRACK_DELTA_DEFAULT_K)
    lo, hi = target.depth_band(mode)
    if current > gentle + 1e-9 and _large_breach(zone, lo, hi, mode):
        return _Step(clamp_depth(gentle), "more", "large_excursion")
    return None


def _conditioning_depth(
    plan: _Plan,
    state: ControllerState,
    zone: ZoneSnapshot,
    target: _Target,
    out: _Dispatch,
    *,
    starting: bool,
) -> tuple[float, str, bool]:
    """Signed depth of a wanted zone, its reason, and whether it changed (must send).

    A start opens gently (``pick_depth_k`` at the default chase, or a covering
    residual hold in-band); a running zone continues from its live depth so
    a held head that is wanted again eases instead of jumping.
    """
    ctx = plan.ctx
    zid = zone.zone_id
    now = ctx.now
    mode = ctx.mode
    if target.helper_walk is not None:
        walked = target.helper_walk[1]
        cap = _compressing_hold_k(zone)
        if zid in plan.selection.tevap_ids:
            cap = min(cap, TEVAP_HOLD_MAX_K)
        ceiling = min(_overshoot_ceiling_k(zone, walked, walk=ctx.overshoot[zid]), cap)
        # A heating helper may have taken (or be holding) the extra paced step.
        if mode == MODE_HEAT and walked == DEPTH_MAX_K and ceiling == PARK_MARGIN_MAX_K:
            ceiling = walked
        depth = clamp_depth(walked, 0.0, max(ceiling, 0.0))
        before = target.helper_walk[0]
        action = (
            "less" if depth > before + 1e-9 else ("more" if depth < before - 1e-9 else "steady")
        )
        changed = _apply_step(
            state, zone, _Step(depth, action, "helper_walk"), now, out.diag, role="helper"
        )
        return HeadDepth(state, zid).current, target.reason, changed
    current = state.zone(zid).head_depth_k
    floor, ceiling = _demand_bounds(plan, state, zone, target)
    if current is None and not starting and zone.is_on:
        # Already running without a recorded depth (restart, older state):
        # adopt its live chase as issued and re-observe before stepping.
        head = HeadDepth(state, zid)
        head.sync(head.chase_floor)
        _adopt_clock(state, zone, now)
        current = head.current
        out.diag.setdefault("modulation", {})[zid] = {
            "role": "demand",
            "depth_k": current,
            "action": "adopt",
            "reason": "running_without_depth",
        }
        changed = False
    elif starting or current is None:
        lo, hi = target.depth_band(mode)
        picked, _tag = pick_depth_k(
            mode=mode,
            temp=zone.temp,
            lo=lo,
            hi=hi,
            standing_load_w=zone.standing_load_w,
            n_rooms=zone.n_rooms,
            park_residuals=zone.park_residuals,
            margin_bins=zone.park_margin_bins,
            track_delta=TRACK_DELTA_DEFAULT_K,
            park_learning=ctx.settings.park_learning,
        )
        step = _Step(
            clamp_depth(picked), "start", "gentle_start" if picked < 0 else "residual_start"
        )
        changed = _apply_step(state, zone, step, now, out.diag, role="demand")
        state.zone(zid).depth_changed_ts = now
        if zone.temp is not None:
            state.zone(zid).park_ref = zone.temp
        changed = True
    else:
        resp = _response(state, zone, mode, now) if ctx.snap.adapt else None
        goal = target.goal if target.goal is not None else target.setpoint
        prompt = _prompt_demand_step(zone, target, mode, current, floor, ceiling)
        if resp is None:
            step = _Step(current, "steady", "same_sample")
        elif prompt is not None:
            step = prompt
        else:
            ceiling = _warming_ceiling_k(
                zone,
                mode,
                current,
                ceiling,
                target.hi,
                resp,
                solo_idle=_solo_idle(plan, state, zid),
            )
            step = _demand_step(zone, mode, current, goal, floor=floor, ceiling=ceiling, resp=resp)
        changed = _apply_step(state, zone, step, now, out.diag, role="demand", resp=resp)
    depth = HeadDepth(state, zid).current
    if target.reason != "demand":
        return depth, target.reason, changed
    return depth, _depth_reason(depth), changed


def _condition_zone(
    plan: _Plan, state: ControllerState, zone: ZoneSnapshot, transitioned: bool, out: _Dispatch
) -> None:
    """Conditioning command: room setpoint, modulated depth, re-anchor on due.

    Every depth change is issued in the same tick it is decided, so state
    never reports a step the heads were not asked for.
    """
    ctx = plan.ctx
    zid = zone.zone_id
    now = ctx.now
    target = _room_target(plan, state, zone)
    reason = target.reason
    depth_k: float | None = None
    changed = False
    if ctx.settings.tracking:
        depth_k, reason, changed = _conditioning_depth(
            plan, state, zone, target, out, starting=transitioned
        )
    # Re-anchor on spacing (chase only), room-setpoint change, a depth
    # step, or head-internal drift vs the live device SP.
    if (
        transitioned
        or not zone.is_on
        or changed
        or (_setpoint_moved(state, zid, target.setpoint) and _spacing_elapsed(state, zid, now))
        or (
            depth_k is not None
            and zone.is_on
            and _depth_command_due(state, zid, now, zone, depth_k, ctx.mode)
        )
    ):
        out.send(
            Command(zid, ctx.mode, target.setpoint, reason)
            if depth_k is None
            else _command_with_depth(zid, ctx.mode, target.setpoint, reason, depth_k)
        )
        state.zone(zid).last_setpoint = target.setpoint
    state.zone(zid).fan = False
