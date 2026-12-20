"""Per-head observations, delivery confirmation and the direction interlock.

One record per physical climate head, even under a mirrored zone. The HA
adapter builds observations and owns device-frame translation; this module
only decides, from plain data, whether a requested head target has been
observed and whether a compressor direction may start.

Direction handoff (plan section 7) maps onto these records as::

    requested           Delivery(status=WAITING)
    waiting_for_legal_stop / stopping_opposite / confirming_clear
                        Interlock.phase while the start is held
    starting            Delivery(status=PENDING) once issued
    confirmed           Delivery(status=CONFIRMED) on a later matching report

A delivery is never re-sent on its own clock: whoever requested a target
decides whether to ask again (the controller's reconcile and re-anchor
cadence), and an identical request is only re-sent once the previous send
timed out, was rejected or was later contradicted.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
from enum import StrEnum

from .types import (
    COMPRESSOR_DIRECTIONS,
    MODE_OFF,
    STATE_COOLING,
    STATE_FAN_ONLY,
    STATE_HEATING,
    GuardResult,
    Handoff,
    HeadObservation,
)

# A send not reflected by a head report within this long is timed out.
ACK_TIMEOUT_S = 90.0
# A lost head's last confirmed off / fan / same-direction selection stays
# credible this long (as stale head readings elsewhere). It never extends to an
# unknown or opposing selection, and expiry only ever blocks again.
LOST_CARRY_S = 1800.0
# Sends per request: the adapter never re-sends on its own clock, so a
# requester re-asserting after ACK_TIMEOUT_S * MAX_ATTEMPTS gets one new send.
MAX_ATTEMPTS = 1


def house_action(observations: Iterable[HeadObservation]) -> str | None:
    """Observed hub action from every head; None when unknown or contradictory."""
    live = [o for o in observations if o.available]
    if not live:
        return None
    states = {o.operating_state for o in live}
    if STATE_HEATING in states and STATE_COOLING in states:
        return None
    if STATE_HEATING in states:
        return "heating"
    if STATE_COOLING in states:
        return "cooling"
    if STATE_FAN_ONLY in states:
        return "fan"
    if any(o.selected_mode not in (None, MODE_OFF) for o in live):
        return "idle"
    return "off"


def selection_conflict(observations: Iterable[HeadObservation]) -> bool:
    """True when available heads select opposite compressor directions."""
    selected: set[str] = set()
    for obs in observations:
        if obs.available and obs.directions:
            selected |= obs.directions
    return selected >= COMPRESSOR_DIRECTIONS


# -- delivery ------------------------------------------------------------------


class DeliveryStatus(StrEnum):
    WAITING = "waiting"  # requested, not sent (held by the interlock or availability)
    PENDING = "pending"  # sent; no report at or after the send matches yet
    CONFIRMED = "confirmed"  # reported in the requested state
    MISMATCH = "mismatch"  # confirmed earlier, now reported otherwise
    TIMED_OUT = "timed_out"  # no matching report within ACK_TIMEOUT_S
    REJECTED = "rejected"  # the service call itself failed


RESENDABLE = frozenset({DeliveryStatus.MISMATCH, DeliveryStatus.TIMED_OUT, DeliveryStatus.REJECTED})


@dataclass(frozen=True, slots=True)
class HeadTarget:
    """Device-frame request for one head.

    ``depth_k`` is the signed depth the setpoint realizes (None for off, fan
    and drift-fallback setpoints); ``saturated`` marks a request the device
    limits clamped, so the depth is not fully realized.
    """

    mode: str
    device_sp_c: float | None = None
    depth_k: float | None = None
    saturated: bool = False
    # Sub-step remainder for the next frozen hold. A restart takes the
    # persisted physical setpoint as the new reference.
    rounding_k: float = 0.0
    # Total offset a hold's setpoint already realizes; None: just the depth.
    offset_k: float | None = None

    @property
    def direction(self) -> str | None:
        return self.mode if self.mode in COMPRESSOR_DIRECTIONS else None

    @property
    def hold_offset_k(self) -> float:
        """What the next hold command is compared against."""
        return float(self.depth_k if self.offset_k is None else self.offset_k)

    @property
    def frozen(self) -> bool:
        """A positive-depth hold: its device setpoint is the frozen reference."""
        return self.depth_k is not None and self.depth_k > 0.0

    def met_by(self, obs: HeadObservation, tolerance_k: float) -> bool:
        if not obs.available or obs.selected_mode != self.mode:
            return False
        if self.device_sp_c is None:
            return True
        return (
            obs.device_sp_c is not None and abs(obs.device_sp_c - self.device_sp_c) <= tolerance_k
        )


@dataclass(frozen=True, slots=True)
class Delivery:
    """The latest target for one head and what observation says about it.

    Dispatch never counts as success: only a head report stamped at or
    after the send that matches the target confirms it. ``revision`` is the
    user-intent revision the target was decided under.
    """

    target: HeadTarget
    reason: str
    revision: int
    requested_ts: float
    status: DeliveryStatus = DeliveryStatus.WAITING
    detail: str = ""
    attempts: int = 0
    issued_ts: float | None = None
    confirmed_ts: float | None = None

    @property
    def in_flight(self) -> bool:
        return self.status is DeliveryStatus.PENDING

    @property
    def failed_attempts(self) -> int:
        """Sends since the last confirmation that ended in failure."""
        if self.status in (DeliveryStatus.TIMED_OUT, DeliveryStatus.REJECTED):
            return self.attempts
        return 0

    @property
    def ack_deadline_ts(self) -> float | None:
        if self.status is DeliveryStatus.PENDING and self.issued_ts is not None:
            return self.issued_ts + ACK_TIMEOUT_S
        return None

    @property
    def latency_s(self) -> float | None:
        """Send-to-report time; None when no send was needed or none matched."""
        if self.issued_ts is None or self.confirmed_ts is None:
            return None
        return self.confirmed_ts - self.issued_ts

    def held(self, detail: str) -> Delivery:
        return replace(self, status=DeliveryStatus.WAITING, detail=detail)

    def sent(self, now: float) -> Delivery:
        return replace(
            self,
            status=DeliveryStatus.PENDING,
            detail="",
            attempts=self.attempts + 1,
            issued_ts=now,
            confirmed_ts=None,
        )

    def rejected(self, detail: str) -> Delivery:
        return replace(self, status=DeliveryStatus.REJECTED, detail=detail)

    def observed(self, obs: HeadObservation, now: float, tolerance_k: float) -> Delivery:
        """Advance on a head report and the clock.

        Before any send a current report may confirm without a write. Once
        sent, a report stamped before the send (a late or reordered state)
        can neither confirm nor contradict the request.
        """
        since = self.confirmed_ts if self.confirmed_ts is not None else self.issued_ts
        current = since is None or obs.observed_ts >= since
        if current and self.target.met_by(obs, tolerance_k):
            if self.status is DeliveryStatus.CONFIRMED:
                return self
            return replace(
                self, status=DeliveryStatus.CONFIRMED, detail="", confirmed_ts=obs.observed_ts
            )
        if current and obs.available and self.status is DeliveryStatus.CONFIRMED:
            return replace(
                self,
                status=DeliveryStatus.MISMATCH,
                detail=f"reported {obs.selected_mode} {obs.device_sp_c}",
            )
        deadline = self.ack_deadline_ts
        if deadline is not None and now >= deadline:
            return replace(
                self,
                status=DeliveryStatus.TIMED_OUT,
                detail=f"no matching report {ACK_TIMEOUT_S:.0f} s after send {self.attempts}",
            )
        return self

    def rerequested(self, reason: str, revision: int, now: float) -> Delivery:
        """The same target asked for again.

        Waiting, in-flight and confirmed deliveries are deduplicated (no
        second write). A timed-out, rejected or contradicted one starts a
        new send cycle. The attempt count paces retries: it carries over
        until a send is confirmed.
        """
        if self.status in RESENDABLE:
            return Delivery(self.target, reason, revision, now, attempts=self.failed_attempts)
        return replace(self, reason=reason, revision=max(revision, self.revision))


# -- direction interlock -----------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Interlock:
    phase: Handoff
    stop: tuple[str, ...] = ()  # heads to send off now
    blockers: tuple[str, ...] = ()  # heads still holding the start back
    guard: str | None = None  # binding plant guard while waiting
    release_ts: float | None = None  # earliest legal stop of every blocker

    @property
    def clear(self) -> bool:
        return self.phase is Handoff.CLEAR

    def describe(self) -> str:
        if self.clear:
            return Handoff.CLEAR.value
        parts = [self.phase.value, ",".join(self.blockers)]
        if self.guard:
            parts.append(self.guard)
        return " ".join(p for p in parts if p)


def lost_compatible(obs: HeadObservation, direction: str, now: float | None) -> bool:
    """A lost head whose last confirmed selection cannot oppose ``direction``.

    Credible only for ``LOST_CARRY_S`` after the loss: an unavailable head's
    ``state_since`` is when it was lost (or, conservatively, its earlier last
    change). An unknown or opposing selection is never carried, nor is a head
    we may have turned against ``direction`` without a later report; with no
    ``now`` nothing is carried.
    """
    directions = obs.directions
    if obs.unresolved_directions - {direction}:
        return False
    if obs.available or now is None or directions is None or directions - {direction}:
        return False
    return 0.0 <= now - obs.state_since < LOST_CARRY_S


def _waiting_reason(obs: HeadObservation, direction: str, awaited: bool) -> str:
    """Why a head we cannot stop holds a start back (diagnostic blocker tag)."""
    directions = obs.directions
    if not obs.available:
        if awaited or obs.unresolved_directions - {direction}:
            return "unresolved"  # a command may have reached it before it was lost
        if directions is None:
            return "unknown"
        return "unavailable" if directions - {direction} else "unavailable_stale"
    return "awaiting" if awaited else "unknown"


def direction_interlock(
    direction: str,
    elected: str | None,
    others: Iterable[HeadObservation],
    stoppable: Mapping[str, GuardResult],
    awaiting: Iterable[str] = (),
    *,
    now: float | None = None,
) -> Interlock:
    """May a head start in ``direction`` on the shared compressor now?

    ``elected`` is the house direction; a start against it is a conflict for
    the controller to resolve, never a reason to stop the elected side.
    ``others`` are every other configured head. A head selecting the
    opposite (or an undetermined) direction must be stopped and reported
    clear first. An unavailable head waits whatever it last selected, except
    a recently confirmed compatible selection (``lost_compatible`` at
    ``now``) with no unresolved command. ``stoppable`` holds the stop guard
    of each head the caller may stop (absent: not ours to stop) and
    ``awaiting`` the heads with a dispatched or unresolved change, which are
    waited for rather than stopped again. Stops are only requested once
    every blocker may legally stop, so the handoff never strands part of the
    opposite run. Heads waited for are tagged ``entity:reason`` in blockers.
    """
    if elected in COMPRESSOR_DIRECTIONS and direction != elected:
        return Interlock(Handoff.CONFLICT, blockers=(f"elected:{elected}",))
    in_flight = set(awaiting)
    conflicts: list[str] = []
    guarded: list[tuple[str, GuardResult]] = []
    ready: list[str] = []
    confirming: list[str] = []
    for obs in others:
        directions = obs.directions
        eid = obs.entity_id
        if obs.available and directions is not None and not (directions - {direction}):
            continue  # off, fan, or already the same direction
        if eid not in in_flight and lost_compatible(obs, direction, now):
            continue  # lost moments ago while compatible; nothing sent since
        if directions is None or not obs.available or eid in in_flight:
            confirming.append(f"{eid}:{_waiting_reason(obs, direction, eid in in_flight)}")
        elif eid not in stoppable:
            conflicts.append(eid)
        elif not stoppable[eid].allowed:
            guarded.append((eid, stoppable[eid]))
        else:
            ready.append(eid)
    if conflicts:
        return Interlock(Handoff.CONFLICT, blockers=tuple(conflicts))
    if guarded:
        binding = max(guarded, key=lambda item: item[1].release_ts or float("inf"))[1]
        releases = [g.release_ts for _eid, g in guarded]
        return Interlock(
            Handoff.WAITING_FOR_LEGAL_STOP,
            blockers=tuple(eid for eid, _g in guarded),
            guard=binding.guard,
            release_ts=None if None in releases else max(releases),
        )
    if ready:
        return Interlock(
            Handoff.STOPPING_OPPOSITE, stop=tuple(ready), blockers=tuple(ready + confirming)
        )
    if confirming:
        return Interlock(Handoff.CONFIRMING_CLEAR, blockers=tuple(confirming))
    return Interlock(Handoff.CLEAR)
