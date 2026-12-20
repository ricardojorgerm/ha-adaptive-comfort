"""Shared-compressor direction reconciliation and hub Off (plan A2, A3).

Runs before any setpoint spacing: a head selecting the direction opposite
to the elected one is resolved on the tick it is observed, never deferred
behind an unchanged hold or a recent command. The stop-before-start
ordering itself is :func:`heads.direction_interlock`; this module decides,
per zone, what the controller does about each incompatible head:

* **switch** - the zone wants the elected direction, may legally start,
  and no other head still opposes it: one fresh compatible selection.
* **stop** - otherwise send it off when the stop is legal.
* **hold** - wait for a legal stop (explained with its release) or for a
  dispatched change to be observed.

A zone's mirrored heads always move together. Any other start in the elected
direction waits on :meth:`Reconciliation.start_gate` until every opposing
head is observed clear.
"""

from __future__ import annotations

from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, field

from .head_depth import release_hold
from .heads import (
    ACK_TIMEOUT_S,
    MAX_ATTEMPTS,
    HeadObservation,
    Interlock,
    direction_interlock,
    house_action,
)
from .plant import (
    GuardLimits,
    GuardResult,
    check_start,
    check_stop,
    record_transition,
    zone_clock,
)
from .types import (
    MODE_FAN,
    MODE_OFF,
    STATE_COOLING,
    STATE_FAN_ONLY,
    STATE_HEATING,
    Command,
    ControllerState,
    DirectionStatus,
    ZoneSnapshot,
)

GUARD_DIRECTION = "direction_handoff"
# A dispatched selection is "in flight" while the adapter may still be
# delivering it (bounded retries); afterwards core re-asserts.
CONFIRM_WINDOW_S = ACK_TIMEOUT_S * MAX_ATTEMPTS

_LEGACY_ACTION = {STATE_COOLING: "cooling", STATE_HEATING: "heating", STATE_FAN_ONLY: "fan"}


def observations(zone: ZoneSnapshot, now: float) -> tuple[HeadObservation, ...]:
    """The zone's physical heads; a legacy snapshot is one logical head."""
    if zone.heads:
        return zone.heads
    selected = zone.head_mode or (MODE_FAN if zone.head_state == STATE_FAN_ONLY else MODE_OFF)
    return (
        HeadObservation(
            entity_id=zone.zone_id,
            available=True,
            selected_mode=selected,
            reported_action=_LEGACY_ACTION.get(zone.head_state, "idle"),
            observed_ts=now,
            state_since=0.0,
        ),
    )


def opposes(head: HeadObservation, direction: str) -> bool:
    """Available and selecting a compressor direction other than ``direction``."""
    directions = head.directions
    return head.available and directions is not None and bool(directions - {direction})


def selected_in(heads: Iterable[HeadObservation], direction: str) -> bool:
    """Every available head already selects exactly ``direction``."""
    live = [h for h in heads if h.available]
    return bool(live) and all(h.directions == frozenset({direction}) for h in live)


def in_flight(
    state: ControllerState,
    zid: str,
    heads: Iterable[HeadObservation],
    now: float,
    toward: Collection[str],
) -> bool:
    """A change to one of ``toward`` was dispatched and is not yet observed.

    Only a change toward the wanted outcome is worth waiting for: a recent
    command in another direction never suppresses a stop.
    """
    mode = state.zone_last_cmd_mode.get(zid)
    if mode not in toward or now - state.zone_last_cmd.get(zid, 0.0) >= CONFIRM_WINDOW_S:
        return False
    return any(h.available and h.selected_mode != mode for h in heads)


def unresolved_lost(
    state: ControllerState, zid: str, heads: Iterable[HeadObservation], direction: str
) -> set[str]:
    """Lost heads a command of ours may have turned against ``direction``.

    Whatever we last sent the zone may have landed before the loss, so a
    remembered compatible selection is no evidence once we asked for
    something incompatible. The command's age never clears it.
    """
    mode = state.zone_last_cmd_mode.get(zid)
    if mode is None or mode in (MODE_OFF, MODE_FAN, direction):
        return set()
    return {h.entity_id for h in heads if not h.available}


def stop_guard(state: ControllerState, zid: str, limits: GuardLimits, now: float) -> GuardResult:
    """Legality of stopping this zone; re-asserting off is not a transition."""
    if not state.zone_on.get(zid, False):
        return GuardResult.ok()
    return check_stop(zone_clock(state, zid), limits, now)


@dataclass(frozen=True)
class Reconciliation:
    """What to do with incompatible zones, and the gate for every other start."""

    direction: str
    status: DirectionStatus
    switch: frozenset[str] = frozenset()
    stop: frozenset[str] = frozenset()
    hold: Mapping[str, GuardResult | None] = field(default_factory=dict)
    heads_by_zone: Mapping[str, tuple[HeadObservation, ...]] = field(default_factory=dict)
    stoppable: Mapping[str, GuardResult] = field(default_factory=dict)
    in_flight: frozenset[str] = frozenset()  # head entity ids awaiting observation
    now: float | None = None  # judges lost heads' carried selections

    def start_gate(self, zid: str) -> Interlock:
        """May ``zid`` start in the elected direction now?"""
        others = [h for z, hs in self.heads_by_zone.items() if z != zid for h in hs]
        return direction_interlock(
            self.direction, self.direction, others, self.stoppable, self.in_flight, now=self.now
        )


def idle_status(
    requested: str, elected: str, source: str, zones: Sequence[ZoneSnapshot], now: float
) -> DirectionStatus:
    """Status when no compressor direction is elected (nothing to reconcile)."""
    heads = [h for z in zones for h in observations(z, now)]
    return DirectionStatus(requested, elected, source, house_action(heads))


def reconcile(
    direction: str,
    zones: Sequence[ZoneSnapshot],
    controllable: Collection[str],
    wants: Mapping[str, bool],
    state: ControllerState,
    limits: GuardLimits,
    now: float,
    *,
    requested: str,
    source: str,
) -> Reconciliation:
    """Resolve every head against ``direction`` (heat or cool) for this tick.

    ``zones`` is every configured zone (a disabled zone's opposing head is a
    conflict we may not stop); ``controllable`` the ones the controller
    commands; ``wants`` the policy's on-desire in ``direction``.
    """
    heads_by_zone = {z.zone_id: observations(z, now) for z in zones}
    all_heads = [h for hs in heads_by_zone.values() for h in hs]
    conflicts = tuple(
        sorted(zid for zid, hs in heads_by_zone.items() if any(opposes(h, direction) for h in hs))
    )
    ours = [zid for zid in heads_by_zone if zid in controllable]
    compatible = (MODE_OFF, MODE_FAN, direction)
    pending = {zid for zid in ours if in_flight(state, zid, heads_by_zone[zid], now, compatible)}
    stop_guards = {zid: stop_guard(state, zid, limits, now) for zid in ours}
    stoppable = {h.entity_id: stop_guards[zid] for zid in ours for h in heads_by_zone[zid]}

    def heads_of(ids: Iterable[str]) -> set[str]:
        return {h.entity_id for zid in ids for h in heads_by_zone[zid]}

    # Waited for, never carried: dispatched changes and lost heads we may
    # have turned against the direction.
    awaited = heads_of(pending).union(
        *(unresolved_lost(state, zid, heads_by_zone[zid], direction) for zid in heads_by_zone)
    )
    house = direction_interlock(direction, direction, all_heads, stoppable, awaited, now=now)
    incompatible = [zid for zid in conflicts if zid in controllable and zid not in pending]
    switch = {
        zid
        for zid in incompatible
        if wants.get(zid) and check_start(zone_clock(state, zid), limits, now).allowed
    }
    if switch:
        # One fresh compatible selection is enough only when nothing else
        # still opposes; otherwise every incompatible zone stops first.
        rest = [h for zid, hs in heads_by_zone.items() if zid not in switch for h in hs]
        if not direction_interlock(direction, direction, rest, stoppable, awaited, now=now).clear:
            switch = set()
    stop = {zid for zid in incompatible if zid not in switch and stop_guards[zid].allowed}
    hold: dict[str, GuardResult | None] = {
        zid: stop_guards[zid] for zid in incompatible if zid not in switch | stop
    }
    hold.update({zid: None for zid in pending if zid in conflicts})
    status = DirectionStatus(
        requested=requested,
        elected=direction,
        source=source,
        observed_action=house_action(all_heads),
        conflicts=conflicts,
        phase=house.phase,
        blockers=house.blockers,
        release_ts=house.release_ts,
    )
    return Reconciliation(
        direction=direction,
        status=status,
        switch=frozenset(switch),
        stop=frozenset(stop),
        hold=hold,
        heads_by_zone=heads_by_zone,
        stoppable=stoppable,
        in_flight=frozenset(awaited | heads_of(switch | stop)),
        now=now,
    )


def _needs_off(
    zone: ZoneSnapshot, state: ControllerState, heads: Sequence[HeadObservation]
) -> bool:
    """Something of this zone may still run: a head selection or our bookkeeping."""
    if zone.heads:
        return any(h.available and h.selected_mode != MODE_OFF for h in heads)
    zid = zone.zone_id
    return (
        zone.is_on
        or zone.head_state in _LEGACY_ACTION  # conditioning or fan reported
        or heads[0].selected_mode != MODE_OFF  # legacy head_mode
        or state.zone_on.get(zid, False)
        or state.zone_fan.get(zid, False)
        or zid in state.zone_parked_since
    )


def hub_off(zones: Sequence[ZoneSnapshot], state: ControllerState, now: float) -> list[Command]:
    """Explicit hub Off: stop every configured child (A3).

    Reaches fan-only, selected-but-idle and disabled zones, regardless of
    Manual, holds, fans or spacing. An unavailable head is reconciled once
    it reports again; a dispatched stop is not duplicated while in flight.
    Heads already off only get their bookkeeping cleaned (no write).
    """
    commands: list[Command] = []
    for zone in zones:
        zid = zone.zone_id
        heads = observations(zone, now)
        send = _needs_off(zone, state, heads) and not in_flight(state, zid, heads, now, (MODE_OFF,))
        if zone.heads and not any(h.available for h in heads):
            send = False
        if state.zone_on.get(zid, False):
            record_transition(state, zid, now, False)
        release_hold(state, zid, now, zone)
        state.zone_fan.pop(zid, None)
        state.zone_fan_ref.pop(zid, None)
        state.zone_track_delta.pop(zid, None)
        state.zone_last_setpoint.pop(zid, None)
        if send:
            commands.append(Command(zid, MODE_OFF, None, "hub_off"))
            state.zone_last_cmd[zid] = now
    return commands
