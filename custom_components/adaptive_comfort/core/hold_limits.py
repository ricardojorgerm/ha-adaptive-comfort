"""Which depths are useful for a room: learned evidence turned into ceilings,
entry estimates and exploit decisions.
"""

from __future__ import annotations

from .band_edges import _known
from .head_depth import (
    DEPTH_STEP_K,
    HOLD_MIN_K,
    PARK_MARGIN_K,
    PARK_MARGIN_MAX_K,
    PARK_MARGIN_STEP_K,
    TRACK_DELTA_MAX_K,
    TRACK_DELTA_MIN_K,
    quantize_depth,
)
from .park import (
    CLASSIFY_MIN_SAMPLES,
    LOAD_COVER_FRACTION,
    MARGIN_SETTLE_ALPHA,
    usable_residual_bin,
)
from .types import (
    ControllerState,
    HouseSnapshot,
    ZoneSnapshot,
)

# Enter each park one step below the learned preferred depth (still >=
# PARK_MARGIN_K so the setpoint stays on the park side of the internal
# reading). Re-proves the hold without overshooting from a stale high-water.
PARK_ENTRY_UNDERSHOOT_K = PARK_MARGIN_STEP_K
# Residual output must plausibly carry the zone's standing load to justify
# exploitation-parking instead of a plain off.
PARK_LOAD_COVER_FRACTION = LOAD_COVER_FRACTION
COP_TABLE_ADVANTAGE = 1.05


def _depth_chase_cap_k(snap: HouseSnapshot, n_heads: int, in_band: bool) -> float:
    """In-band pack: shallow chase unless cop_by_depth says a deeper bin wins."""
    if n_heads < 2 or not in_band:
        return TRACK_DELTA_MAX_K
    table = snap.cop_by_depth
    if not table:
        return TRACK_DELTA_MIN_K
    shallow = table.get(-TRACK_DELTA_MIN_K)
    best = TRACK_DELTA_MIN_K
    best_cop = shallow
    for depth, cop in table.items():
        if depth >= 0.0:
            continue
        chase = abs(depth)
        if best_cop is None or cop > best_cop * COP_TABLE_ADVANTAGE:
            best_cop = cop
            best = min(max(chase, TRACK_DELTA_MIN_K), TRACK_DELTA_MAX_K)
    return best


def _compressing_hold_k(zone: ZoneSnapshot) -> float:
    """Slow-walk ceiling: deepest still-compressing depth, not residual-edge.

    Unmapped heads may walk toward the ordinary hold limit; a live fan-type read steps back.
    """
    if zone.park_residual_max_margin_k is not None:
        cap = min(PARK_MARGIN_MAX_K, max(0.0, float(zone.park_residual_max_margin_k)))
    else:
        cap = PARK_MARGIN_MAX_K
    fan = zone.park_fan_type_min_margin_k
    if fan is not None and fan > 0.0:
        cap = min(cap, float(fan) - DEPTH_STEP_K)
    return max(0.0, quantize_depth(cap))


def _park_exploit_ok(zone: ZoneSnapshot, mode: str) -> bool:
    """Known residual head whose parked output plausibly carries the standing load.

    park_extraction_w is sensed-room / per-head; standing_load_w is zone-total
    (x n_rooms). Compare in the per-room frame so mirrored zones are not
    falsely judged unable to cover their load.
    """
    if zone.park_residuals is not True:
        return False
    if zone.park_extraction_w is None:
        return False
    if zone.standing_load_w is None:
        # No load estimate: residual hold while satisfied is still calmer than
        # off/on cycling, accept.
        return True
    per_room_load = zone.standing_load_w / max(1, zone.n_rooms)
    return zone.park_extraction_w >= PARK_LOAD_COVER_FRACTION * per_room_load


def _depth_saturated(zone: ZoneSnapshot) -> bool:
    """A head cannot realize its commanded depth (device limits)."""
    return any(h.available and h.saturated for h in zone.heads)


def _mapped_without_residual(zone: ZoneSnapshot) -> bool:
    """Hysteresis map has samples but no residual bin (idle / unknown only)."""
    if zone.park_residual_max_margin_k is not None:
        return False
    has_samples = False
    for entry in (zone.park_margin_bins or {}).values():
        if len(entry) < 3 or int(entry[2]) < CLASSIFY_MIN_SAMPLES:
            continue
        has_samples = True
        if usable_residual_bin(float(entry[0]), float(entry[1]), float(entry[2])):
            return False
    return has_samples


def _hysteresis_ceiling_k(zone: ZoneSnapshot) -> float:
    """Over-conditioning extreme: deepest still COP/residual-useful depth.

    When the residual map has a proven max (or edge), that caps escalation —
    deeper is COP-useless fan-type hold. While unclassified / unmapped,
    allow full ``PARK_MARGIN_MAX_K`` so a session can still learn by probing up.
    Preferred is an *entry* hint, not this ceiling.
    """
    if zone.park_residual_max_margin_k is not None:
        return min(quantize_depth(zone.park_residual_max_margin_k), PARK_MARGIN_MAX_K)
    if _mapped_without_residual(zone):
        return PARK_MARGIN_K
    if zone.park_residual_edge_k is not None:
        return min(quantize_depth(zone.park_residual_edge_k), PARK_MARGIN_MAX_K)
    return PARK_MARGIN_MAX_K


def _overshoot_ceiling_k(zone: ZoneSnapshot, depth_k: float, *, walk: bool) -> float:
    """Lift the learned ceiling only while unintentional overshoot can still deepen."""
    mapped = _hysteresis_ceiling_k(zone)
    if not walk:
        return mapped
    # Live fan-type is the electrical stop. A mapped idle bin at this depth
    # is why we walk — West's 0.5 K shelf was "idle" while the head still
    # compressed as SP followed a falling internal.
    if zone.park_current_is_fan_type is True:
        return max(mapped, quantize_depth(depth_k))
    return PARK_MARGIN_MAX_K


def _extraction_none_at_depth(zone: ZoneSnapshot, depth_k: float) -> bool:
    """True when this positive depth is not moving useful heat / not compressing."""
    if depth_k <= 0.0:
        return False
    if zone.park_current_is_fan_type is True:
        return True
    from .park import depth_is_idle

    # Judge this depth by its own evidence, then by a shallower one (less
    # depth means more output). The estimator's overall class mixes every
    # depth, so it decides only when no depth has evidence of its own.
    verdict = depth_is_idle(zone.park_margin_bins or {}, depth_k)
    return zone.park_residuals is False if verdict is None else verdict


def _shallower_depth_useful(
    zone: ZoneSnapshot,
    depth_k: float,
    *,
    want_conditioning: bool,
    mixing_covered: bool,
) -> bool:
    """Can a lower depth restore compression / useful in-band work?"""
    if mixing_covered and not want_conditioning:
        return False
    from .park import CLASSIFY_MIN_SAMPLES, IDLE_MAX_W, RESIDUAL_HOLD_DUTY_MIN

    for key, (ext, duty, n) in (zone.park_margin_bins or {}).items():
        try:
            m = float(key)
        except (TypeError, ValueError):
            continue
        if (
            m < depth_k - 1e-9
            and n >= CLASSIFY_MIN_SAMPLES
            and duty >= RESIDUAL_HOLD_DUTY_MIN
            and float(ext) > IDLE_MAX_W
        ):
            return True
    # Chase / zero always available when the zone still wants conditioning.
    return want_conditioning


def _park_preferred(zone: ZoneSnapshot, state: ControllerState) -> float:
    """Learned hold depth for this zone (an initial estimate), else the base margin.

    Once the hysteresis map has found a residual-hold depth (deepest margin
    still meaningfully compressing, just before the dead-band edge), prefer
    that: it is real compressor output at the cheapest depth that gives it,
    ranked above a fan-type hold (fan running, no output) or a stale default.
    A supported +0.5 K hold is kept; modulation corrects it from there.
    """
    zid = zone.zone_id
    if state.zone(zid).park_preferred is not None:
        pref = state.zone(zid).park_preferred
    elif zone.park_residual_edge_k is not None:
        pref = min(max(zone.park_residual_edge_k, HOLD_MIN_K), PARK_MARGIN_MAX_K)
    elif zone.park_preferred_margin_k is not None:
        pref = zone.park_preferred_margin_k
    else:
        pref = PARK_MARGIN_K
    cap = zone.park_residual_max_margin_k
    if cap is not None:
        pref = min(pref, max(float(cap), HOLD_MIN_K))
    elif _mapped_without_residual(zone):
        pref = min(pref, PARK_MARGIN_K)
    return min(pref, PARK_MARGIN_MAX_K)


def _park_entry_margin(zone: ZoneSnapshot, state: ControllerState) -> float:
    """Hold entry estimate: learned residual-hold edge when mapped, else preferred - undershoot.

    Deliberately does not fall back to fan_type_min_margin_k here: a fan-type
    depth exploits nothing (fan running, no compression), so entry prefers
    either a proven residual-hold depth or the undershoot-from-preferred
    probe, never the fan-type shelf. Entry is only the first estimate:
    modulation eases or deepens it on the room's response.
    """
    if zone.park_residual_edge_k is not None:
        # Land at the deepest depth still proven to compress; undershooting
        # further would give up real output for no reason.
        return quantize_depth(min(max(zone.park_residual_edge_k, HOLD_MIN_K), PARK_MARGIN_MAX_K))
    preferred = _park_preferred(zone, state)
    if preferred < PARK_MARGIN_K - 1e-9:
        return quantize_depth(max(preferred, HOLD_MIN_K))
    return quantize_depth(max(preferred - PARK_ENTRY_UNDERSHOOT_K, PARK_MARGIN_K))


def _raise_park_preferred(state: ControllerState, zone: ZoneSnapshot, depth: float) -> None:
    """A compressing hold that proved too shallow: the next entry starts deeper."""
    if depth <= 0.0 or _extraction_none_at_depth(zone, depth):
        return
    zid = zone.zone_id
    prev = _known(state.zone(zid).park_preferred, PARK_MARGIN_K)
    state.zone(zid).park_preferred = max(prev, min(depth, PARK_MARGIN_MAX_K))


def _settle_park_preferred(state: ControllerState, zone: ZoneSnapshot, margin: float) -> None:
    """Blend preferred toward a margin that held, if that hold was doing work.

    A satisfied idle (fan-type / no-extraction) head holding a room that
    mixing kept in band is no equilibrium evidence and teaches nothing.
    """
    if zone.park_current_is_fan_type is True or _extraction_none_at_depth(zone, margin):
        return
    zid = zone.zone_id
    prev = _known(state.zone(zid).park_preferred, PARK_MARGIN_K)
    m = min(max(margin, HOLD_MIN_K), PARK_MARGIN_MAX_K)
    state.zone(zid).park_preferred = min(
        max(prev + MARGIN_SETTLE_ALPHA * (m - prev), HOLD_MIN_K), PARK_MARGIN_MAX_K
    )
