"""Per-head delivery: observe heads, translate, dispatch, and confirm.

Controller commands become per-head targets through :mod:`head_frame` and are
sent with non-blocking service calls. A send is never success: only a later
head report that matches confirms it (:class:`core.heads.Delivery`). Nothing
here chooses comfort actions or retries on its own clock; re-sends happen
only when the controller asks for a target again after a timeout, rejection
or contradiction. The hub's :class:`Authority` says whose targets may be
delivered, and a start in one compressor direction is held while any other
head reports, or has been sent, an incompatible direction.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from enum import StrEnum
from typing import Any

from homeassistant.const import ATTR_TEMPERATURE, STATE_UNAVAILABLE, STATE_UNKNOWN
from homeassistant.core import HomeAssistant, State

from . import checkpoint
from .core.heads import (
    ACK_TIMEOUT_S,
    RESENDABLE,
    Delivery,
    DeliveryStatus,
    HeadObservation,
    HeadTarget,
    Interlock,
    direction_interlock,
)
from .core.source import Quantity, normalize
from .core.types import MODE_COOL, MODE_HEAT, MODE_OFF, PRESET_MANUAL, Command
from .head_frame import DeviceLimits, annotate, translate
from .operations import Operations

_LOGGER = logging.getLogger(__name__)

ACTUATION_SCHEMA = 1
HELD_UNAVAILABLE = "unavailable"


class Authority(StrEnum):
    """Which targets the hub may deliver right now."""

    ADAPTIVE = "adaptive"  # every controller target
    STOP_ONLY = "stop_only"  # hub Off: stops only, Manual or not
    NONE = "none"  # Manual: the user owns the heads

    def admits(self, mode: str) -> bool:
        return self is Authority.ADAPTIVE or (self is Authority.STOP_ONLY and mode == MODE_OFF)


def authority_for(hvac_mode: str, preset: str) -> Authority:
    if hvac_mode == MODE_OFF:
        return Authority.STOP_ONLY
    if preset == PRESET_MANUAL:
        return Authority.NONE
    return Authority.ADAPTIVE


@dataclass(slots=True)
class HeadLink:
    """One physical head: latest observation, limits, delivery, frozen hold."""

    entity_id: str
    zone_id: str
    observation: HeadObservation
    limits: DeviceLimits = field(default_factory=DeviceLimits)
    delivery: Delivery | None = None
    available_since: float | None = None
    # Last issued (or already-matching) positive-depth target: the per-head
    # frozen reference a depth step moves by Δdepth (plan A9).
    frozen: HeadTarget | None = None
    # Directions sent and not yet settled by a head report, and the last such
    # send. Kept apart from ``delivery``: dropping a request cannot recall it.
    unresolved: frozenset[str] = frozenset()
    unresolved_ts: float = 0.0

    def settle(self) -> None:
        """Clear the unresolved directions once a later report proves the selection.

        Proof is a confirmed later send, the head reporting the direction we
        sent last, or any report stamped a full acknowledgement window later.
        """
        obs, delivery = self.observation, self.delivery
        if not self.unresolved or not obs.available or obs.observed_ts < self.unresolved_ts:
            return
        confirmed = (
            delivery is not None
            and delivery.status is DeliveryStatus.CONFIRMED
            and delivery.issued_ts is not None
            and delivery.issued_ts >= self.unresolved_ts
        )
        if (
            confirmed
            or obs.directions == self.unresolved
            or obs.observed_ts - self.unresolved_ts >= ACK_TIMEOUT_S
        ):
            self.unresolved = frozenset()


def _temperature(value: Any) -> float | None:
    return normalize(value, None, Quantity.TEMPERATURE)[0]


def _limits(state: State, previous: DeviceLimits) -> DeviceLimits:
    attrs = state.attributes
    low = _temperature(attrs.get("min_temp"))
    high = _temperature(attrs.get("max_temp"))
    step = _temperature(attrs.get("target_temp_step"))
    return DeviceLimits(
        min_c=previous.min_c if low is None else low,
        max_c=previous.max_c if high is None else high,
        step_c=step if step is not None and step > 0.0 else previous.step_c,
        modes=frozenset(str(m) for m in attrs.get("hvac_modes") or ()),
    )


def read_head(state: State | None, previous: HeadObservation, now: float) -> HeadObservation:
    """Raw observation from HA state; frame fields are filled by ``annotate``.

    An unavailable head keeps its last known selection (never "idle").
    ``state_since`` is when HA last saw the selection or action change; for
    an unavailable head it is when the head was lost (kept while it stays
    lost), so a carried compatible selection expires from the loss.
    """
    if state is None or state.state in (STATE_UNAVAILABLE, STATE_UNKNOWN):
        lost_since = previous.state_since
        if previous.available and previous.observed_ts > 0.0:
            lost_since = now if state is None else state.last_changed_timestamp
        return replace(
            previous,
            available=False,
            state_since=lost_since,
            reported_action=None,
            observed_ts=now if state is None else state.last_reported_timestamp,
            internal_c=None,
            device_sp_c=None,
        )
    attrs = state.attributes
    selected = state.state
    action = attrs.get("hvac_action")
    action = None if action is None else str(action)
    if previous.observed_ts <= 0.0:
        since = state.last_changed_timestamp
    elif previous.available and (previous.selected_mode, previous.reported_action) == (
        selected,
        action,
    ):
        since = previous.state_since
    else:
        since = state.last_updated_timestamp
    fan = attrs.get("fan_mode")
    return HeadObservation(
        entity_id=previous.entity_id,
        available=True,
        selected_mode=selected,
        reported_action=action,
        observed_ts=state.last_reported_timestamp,
        state_since=since,
        internal_c=_temperature(attrs.get("current_temperature")),
        device_sp_c=_temperature(attrs.get(ATTR_TEMPERATURE)),
        fan_setting=None if fan is None else str(fan),
    )


class Actuator:
    """Owns every head's observation, delivery and frozen reference."""

    def __init__(
        self, hass: HomeAssistant, heads: Mapping[str, str], operations: Operations
    ) -> None:
        self.hass = hass
        self.operations = operations
        self.links: dict[str, HeadLink] = {
            eid: HeadLink(eid, zid, HeadObservation(eid, False, None, None, 0.0, 0.0))
            for eid, zid in heads.items()
        }
        self.authority = Authority.ADAPTIVE
        self.revision = 0

    # -- observation ------------------------------------------------------------

    def observe(self, entity_id: str, state: State | None, now: float) -> HeadObservation:
        link = self.links[entity_id]
        if state is not None and state.state not in (STATE_UNAVAILABLE, STATE_UNKNOWN):
            link.limits = _limits(state, link.limits)
        delivery = link.delivery
        target = delivery.target if delivery is not None else None
        obs = annotate(read_head(state, link.observation, now), target, link.limits)
        if obs.available and not link.observation.available:
            link.available_since = obs.observed_ts
        link.observation = obs
        if delivery is not None:
            after = delivery.observed(obs, now, link.limits.tolerance_k)
            if after.status is not delivery.status:
                if after.status is DeliveryStatus.CONFIRMED and after.latency_s is not None:
                    self.operations.duration("head_ack", after.latency_s)
                if after.status is not DeliveryStatus.CONFIRMED:
                    _LOGGER.debug("%s delivery %s: %s", entity_id, after.status, after.detail)
            link.delivery = after
        link.settle()
        failed = link.delivery is not None and link.delivery.status in RESENDABLE
        link.observation = replace(
            obs,
            delivery_failed=failed,
            delivery_attempts=link.delivery.failed_attempts if failed else 0,
            unresolved_directions=link.unresolved,
        )
        return link.observation

    # -- authority and requests ---------------------------------------------------

    def authorize(self, authority: Authority, revision: int | None = None) -> None:
        """Apply hub authority (and the applied intent revision).

        Unsent targets it no longer admits are dropped. Entering Manual drops
        every delivery and frozen reference: the user owns the heads and a
        later hold must not step from a reference set before the takeover.
        """
        if revision is not None:
            self.revision = max(self.revision, revision)
        if authority is Authority.NONE and self.authority is not Authority.NONE:
            for link in self.links.values():
                link.delivery = None
                link.frozen = None
        else:
            for link in self.links.values():
                delivery = link.delivery
                if (
                    delivery is not None
                    and delivery.status is DeliveryStatus.WAITING
                    and not authority.admits(delivery.target.mode)
                ):
                    link.delivery = None
        self.authority = authority

    def supersede_unsent(self) -> None:
        """A new decision replaces every target the previous one left unsent."""
        for link in self.links.values():
            if link.delivery is not None and link.delivery.status is DeliveryStatus.WAITING:
                link.delivery = None

    def submit(
        self, command: Command, revision: int, now: float, fallback_sp_c: Mapping[str, float]
    ) -> tuple[str, ...] | None:
        """Request one zone command on each of its heads.

        Returns the available heads given a target (an unavailable head keeps
        its target until it returns or a later decision supersedes it), or
        None when the command is refused: no authority, or decided under an
        older intent revision. ``fallback_sp_c`` is each head's
        drift-translated room setpoint.
        """
        if revision < self.revision or not self.authority.admits(command.hvac_mode):
            return None
        expressed: list[str] = []
        for link in self.links.values():
            if link.zone_id != command.zone_id:
                continue
            target = translate(
                command, link.observation, link.frozen, link.limits, fallback_sp_c[link.entity_id]
            )
            if target is not None:
                self._put(link, target, command.reason, revision, now)
                if link.observation.available:
                    expressed.append(link.entity_id)
        return tuple(expressed)

    def _put(
        self, link: HeadLink, target: HeadTarget, reason: str, revision: int, now: float
    ) -> None:
        current = link.delivery
        if current is not None and current.target == target:
            delivery = current.rerequested(reason, revision, now)
        else:
            # A rejected hold re-anchors, so its retry may be a new target: the
            # failures still count toward the retry spacing.
            attempts = 0 if current is None else current.failed_attempts
            delivery = Delivery(target, reason, revision, now, attempts=attempts)
            if current is None or not current.in_flight:
                # Nothing in flight can still change the head: a current
                # report already in the requested state needs no write.
                delivery = delivery.observed(link.observation, now, link.limits.tolerance_k)
                if delivery.status is DeliveryStatus.CONFIRMED:
                    link.frozen = target if target.frozen else None
        link.delivery = delivery
        link.observation = annotate(link.observation, target, link.limits)

    # -- dispatch -----------------------------------------------------------------

    @property
    def has_unsent(self) -> bool:
        return any(
            link.delivery is not None and link.delivery.status is DeliveryStatus.WAITING
            for link in self.links.values()
        )

    async def async_flush(self, now: float) -> int:
        """Send every admissible unsent target; returns the number sent.

        Stops and fan changes go before compressor-direction starts, and a
        start waits while another head reports or was sent an incompatible
        direction. Links are re-read after every await so a takeover that
        lands mid-flush stops the remaining sends.
        """
        order = sorted(
            self.links.values(),
            key=lambda link: (
                link.delivery is not None and link.delivery.target.direction is not None
            ),
        )
        sent = 0
        for link in order:
            delivery = link.delivery
            if delivery is None or delivery.status is not DeliveryStatus.WAITING:
                continue
            if delivery.revision < self.revision or not self.authority.admits(delivery.target.mode):
                link.delivery = None
                continue
            if (reason := self._held(link, delivery.target, now)) is not None:
                link.delivery = delivery.held(reason)
                continue
            link.delivery = delivery.sent(now)
            link.frozen = delivery.target if delivery.target.frozen else None
            if (direction := delivery.target.direction) is not None:
                link.unresolved |= {direction}
                link.unresolved_ts = now
                link.observation = replace(link.observation, unresolved_directions=link.unresolved)
            sent += 1
            await self._async_send(link, delivery.target)
        return sent

    def _held(self, link: HeadLink, target: HeadTarget, now: float) -> str | None:
        if not link.observation.available:
            return HELD_UNAVAILABLE
        direction = target.direction
        if direction is None or link.observation.directions == frozenset({direction}):
            return None  # a stop, fan, or setpoint change within the running direction
        lock = self._start_interlock(link, direction, now)
        return None if lock.clear else lock.describe()

    def _start_interlock(self, link: HeadLink, direction: str, now: float) -> Interlock:
        """May ``link`` start ``direction`` given every other head's state?

        A head with a dispatched change not yet reported is waited for; a
        head sent a start while selecting no direction already counts as
        that selection, so two opposite starts never leave together.
        """
        others: list[HeadObservation] = []
        awaiting: list[str] = []
        for other in self.links.values():
            if other is link:
                continue
            obs, delivery = other.observation, other.delivery
            opposing = other.unresolved - {direction}
            if obs.available and opposing and 0.0 <= now - other.unresolved_ts < ACK_TIMEOUT_S:
                # Its send may still land, even if the request was dropped since.
                obs = replace(obs, selected_mode=min(opposing))
            elif delivery is not None and delivery.in_flight:
                if delivery.target.direction is not None and not obs.directions:
                    obs = replace(obs, selected_mode=delivery.target.mode)
                else:
                    awaiting.append(other.entity_id)
            elif (
                not obs.available
                and delivery is not None
                and delivery.status is not DeliveryStatus.CONFIRMED
            ):
                # A lost head with an unconfirmed command may have acted on it.
                awaiting.append(other.entity_id)
            others.append(obs)
        return direction_interlock(direction, None, others, {}, awaiting, now=now)

    async def _async_send(self, link: HeadLink, target: HeadTarget) -> None:
        calls: list[tuple[str, dict[str, Any]]] = []
        if target.device_sp_c is None or link.observation.selected_mode != target.mode:
            calls.append(("set_hvac_mode", {"hvac_mode": target.mode}))
        if target.device_sp_c is not None:
            calls.append(("set_temperature", {ATTR_TEMPERATURE: target.device_sp_c}))
        try:
            for service, data in calls:
                await self.hass.services.async_call(
                    "climate", service, {"entity_id": link.entity_id, **data}, blocking=False
                )
        except Exception as err:  # every refused call is a rejection
            _LOGGER.warning("Command to %s rejected: %s", link.entity_id, err)
            if link.delivery is not None and link.delivery.target == target:
                link.delivery = link.delivery.rejected(f"{type(err).__name__}: {err}")
            if link.frozen == target:
                link.frozen = None

    # -- status and persistence -----------------------------------------------------

    def confirmed_since(self, zone_id: str, depth_k: float) -> float | None:
        """When every head of ``zone_id`` was confirmed at ``depth_k``.

        None while any head is unavailable, has no delivery, another target, or a
        delivery that is waiting, pending, timed out, rejected or contradicted.
        """
        latest: float | None = None
        for link in self.links.values():
            if link.zone_id != zone_id:
                continue
            delivery = link.delivery
            if (
                not link.observation.available
                or delivery is None
                or delivery.target.saturated
                or abs(delivery.target.rounding_k) >= 0.25  # ambiguous 0.5 K bin
                or delivery.status is not DeliveryStatus.CONFIRMED
                or delivery.target.depth_k is None
                or abs(float(delivery.target.depth_k) - float(depth_k)) > 1e-6
            ):
                return None
            ts = (
                delivery.confirmed_ts
                if delivery.confirmed_ts is not None
                else delivery.requested_ts
            )
            if link.available_since is not None:
                ts = max(ts, link.available_since)
            latest = ts if latest is None else max(latest, ts)
        return latest

    def zone_delivery(self, zone_id: str) -> str:
        """Coarse delivery state of a zone's heads: confirmed / pending / <problem> / none."""
        states = [
            link.delivery.status.value
            for link in self.links.values()
            if link.zone_id == zone_id and link.delivery is not None
        ]
        if not states:
            return "none"
        problems = [v for v in states if v != DeliveryStatus.CONFIRMED.value]
        return problems[0] if problems else DeliveryStatus.CONFIRMED.value

    def pending(self) -> dict[str, str]:
        """Why each unconfirmed head is not (yet) in its requested state."""
        out: dict[str, str] = {}
        for eid, link in self.links.items():
            delivery = link.delivery
            if delivery is None or delivery.status is DeliveryStatus.CONFIRMED:
                continue
            out[eid] = f"{delivery.status.value} {delivery.detail}".strip()
        return out

    def status(self) -> dict[str, Any]:
        heads: dict[str, Any] = {}
        for eid, link in self.links.items():
            obs, delivery = link.observation, link.delivery
            row: dict[str, Any] = {
                "zone": link.zone_id,
                "available": obs.available,
                "selected_mode": obs.selected_mode,
                "reported_action": obs.reported_action,
                "observed_ts": obs.observed_ts,
                "state_since": obs.state_since,
                "achieved_depth_k": obs.achieved_depth_k,
                "saturated": obs.saturated,
                "reanchor_due": obs.reanchor_due,
                "frozen_sp_c": None if link.frozen is None else link.frozen.device_sp_c,
            }
            if delivery is not None:
                row |= {
                    "target_mode": delivery.target.mode,
                    "target_sp_c": delivery.target.device_sp_c,
                    "target_depth_k": delivery.target.depth_k,
                    "hold_rounding_k": round(delivery.target.rounding_k, 3),
                    "status": delivery.status.value,
                    "detail": delivery.detail,
                    "reason": delivery.reason,
                    "revision": delivery.revision,
                    "attempts": delivery.attempts,
                    "requested_ts": delivery.requested_ts,
                    "issued_ts": delivery.issued_ts,
                    "confirmed_ts": delivery.confirmed_ts,
                    "ack_deadline_ts": delivery.ack_deadline_ts,
                    "latency_s": delivery.latency_s,
                }
            heads[eid] = row
        return {"authority": self.authority.value, "revision": self.revision, "heads": heads}

    def to_dict(self) -> dict[str, Any]:
        """Per-head frozen hold references; deliveries are never replayed."""
        data: dict[str, Any] = {
            "schema": ACTUATION_SCHEMA,
            "frozen": {
                eid: [link.frozen.mode, link.frozen.depth_k, link.frozen.device_sp_c]
                for eid, link in self.links.items()
                if link.frozen is not None
            },
        }
        # Optional sub-step carry per frozen head (older readers ignore it).
        rounding = {
            eid: link.frozen.rounding_k
            for eid, link in self.links.items()
            if link.frozen is not None and link.frozen.rounding_k
        }
        if rounding:
            data["rounding"] = rounding
        return data

    def restore(self, data: dict[str, Any]) -> Actuator:
        """Checkpoint reader: restore frozen references for configured heads."""
        if data.get("schema") != ACTUATION_SCHEMA:
            return self
        refs: dict[str, HeadTarget] = {}
        for eid, (mode, depth, sp) in checkpoint.mapping(data.get("frozen")).items():
            depth_k = checkpoint.bounded(depth, 0.0, 10.0)
            sp_c = checkpoint.bounded(sp, 0.0, 50.0)
            if eid in self.links and mode in (MODE_HEAT, MODE_COOL) and depth_k and sp_c:
                rounding = checkpoint.mapping(data.get("rounding")).get(eid)
                carry = checkpoint.bounded(rounding, -10.0, 10.0) if rounding is not None else None
                refs[eid] = HeadTarget(mode, sp_c, depth_k, rounding_k=carry or 0.0)
        for eid, target in refs.items():
            self.links[eid].frozen = target
        return self
