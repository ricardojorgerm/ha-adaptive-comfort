"""Per-head delivery against real HA services (plan A4, A9, S5, section 7).

Fake climate devices sit behind real ``climate.*`` service registrations so
the actuator's non-blocking calls, synchronous rejections and HA state
timestamps behave as in production. Devices can acknowledge at once, stay
silent, report late or out of order, or become unavailable.
"""

from __future__ import annotations

import contextlib
import time
from typing import Any

import pytest
import voluptuous as vol
from homeassistant.core import HomeAssistant, ServiceCall

from custom_components.adaptive_comfort.actuation import (
    HELD_UNAVAILABLE,
    Actuator,
    Authority,
    read_head,
)
from custom_components.adaptive_comfort.core.heads import (
    ACK_TIMEOUT_S,
    DeliveryStatus,
    HeadObservation,
    HeadTarget,
)
from custom_components.adaptive_comfort.core.types import (
    MODE_COOL,
    MODE_HEAT,
    MODE_OFF,
    Command,
)
from custom_components.adaptive_comfort.operations import Operations

MODES = ["off", "cool", "heat", "fan_only"]


class Devices:
    """Climate heads whose services record calls and (optionally) report."""

    def __init__(self, hass: HomeAssistant, heads: dict[str, tuple[str, float | None, float]]):
        self.hass = hass
        self.calls: list[tuple[str, str, Any]] = []
        self.silent: set[str] = set()  # accept calls but never report
        self.reject: set[str] = set()  # service validation fails synchronously
        self.on_call = None  # hook run inside the service call (interleavings)
        for eid, (mode, internal, sp) in heads.items():
            self.set(eid, mode, internal=internal, sp=sp)
        for service in ("set_hvac_mode", "set_temperature"):
            hass.services.async_register("climate", service, self._handle, schema=self._schema)

    def set(self, eid, mode, *, internal=None, sp=None, action=None):
        old = self.hass.states.get(eid)
        attrs = dict(old.attributes) if old is not None else {}
        attrs.setdefault("hvac_modes", MODES)
        attrs.setdefault("min_temp", 16.0)
        attrs.setdefault("max_temp", 30.0)
        attrs.setdefault("target_temp_step", 0.5)
        if internal is not None:
            attrs["current_temperature"] = internal
        if sp is not None:
            attrs["temperature"] = sp
        attrs["hvac_action"] = action
        self.hass.states.async_set(eid, mode, attrs)

    def _schema(self, data: dict) -> dict:
        if data["entity_id"] in self.reject:
            raise vol.Invalid("device refused")
        if self.on_call is not None:
            self.on_call(data)
        return data

    async def _handle(self, call: ServiceCall) -> None:
        eid = call.data["entity_id"]
        value = call.data.get("hvac_mode", call.data.get("temperature"))
        self.calls.append((call.service, eid, value))
        if eid in self.silent:
            return
        state = self.hass.states.get(eid)
        if call.service == "set_hvac_mode":
            self.set(eid, value)
        else:
            self.set(eid, state.state, sp=value)

    def sent(self, service=None):
        return [(s, e, v) for s, e, v in self.calls if service in (None, s)]

    def setpoints(self):
        return {e: v for s, e, v in self.calls if s == "set_temperature"}


def actuator(hass, zones: dict[str, str]) -> Actuator:
    return Actuator(hass, zones, Operations())


def observe(hass, act: Actuator, now: float | None = None) -> None:
    now = time.time() if now is None else now
    for eid in act.links:
        act.observe(eid, hass.states.get(eid), now)


async def deliver(hass, act: Actuator, *commands: Command, revision=0, sp=23.0) -> int:
    now = time.time()
    for command in commands:
        heads = [eid for eid, link in act.links.items() if link.zone_id == command.zone_id]
        act.submit(command, revision, now, dict.fromkeys(heads, sp))
    sent = await act.async_flush(now)
    await hass.async_block_till_done()
    observe(hass, act)
    return sent


def hold(zone, mode, depth):
    return Command(zone, mode, 23.0, "park", head_depth_k=depth)


def chase(zone, mode, depth=-0.5):
    return Command(zone, mode, 23.0, "demand", head_depth_k=depth)


def off(zone, reason="off"):
    return Command(zone, MODE_OFF, None, reason)


# --- A9: per-head frozen holds -------------------------------------------------------


@pytest.mark.parametrize("order", [("climate.a", "climate.b"), ("climate.b", "climate.a")])
async def test_mirrors_enter_hold_at_their_own_internals_and_step_by_delta(hass, order):
    devices = Devices(hass, {"climate.a": ("cool", 20.0, 22.0), "climate.b": ("cool", 24.0, 22.0)})
    act = actuator(hass, dict.fromkeys(order, "z"))
    observe(hass, act)
    await deliver(hass, act, hold("z", MODE_COOL, 1.0))
    assert devices.setpoints() == {"climate.a": 21.0, "climate.b": 25.0}
    assert all(link.delivery.status is DeliveryStatus.CONFIRMED for link in act.links.values())

    # Supply air pulls the internals down; the holds stay frozen.
    devices.set("climate.a", "cool", internal=18.0)
    devices.set("climate.b", "cool", internal=22.0)
    devices.calls.clear()
    observe(hass, act)
    await deliver(hass, act, hold("z", MODE_COOL, 1.0))
    assert devices.calls == []
    await deliver(hass, act, hold("z", MODE_COOL, 1.5))
    assert devices.setpoints() == {"climate.a": 21.5, "climate.b": 25.5}


async def test_partial_failure_keeps_only_the_delivered_reference(hass):
    devices = Devices(hass, {"climate.a": ("cool", 20.0, 22.0), "climate.b": ("cool", 24.0, 22.0)})
    devices.reject.add("climate.b")
    act = actuator(hass, {"climate.a": "z", "climate.b": "z"})
    observe(hass, act)
    await deliver(hass, act, hold("z", MODE_COOL, 1.0))
    assert act.links["climate.b"].delivery.status is DeliveryStatus.REJECTED
    assert act.links["climate.b"].frozen is None
    assert act.links["climate.a"].frozen.device_sp_c == 21.0

    devices.reject.clear()
    devices.set("climate.a", "cool", internal=19.0)
    devices.set("climate.b", "cool", internal=23.0)
    devices.calls.clear()
    observe(hass, act)
    await deliver(hass, act, hold("z", MODE_COOL, 1.5))
    # a steps its frozen 21 by +0.5; b never held, so it enters at 23 + 1.5.
    assert devices.setpoints() == {"climate.a": 21.5, "climate.b": 24.5}


async def test_frozen_references_survive_restart_but_not_the_opposite_mode(hass):
    devices = Devices(hass, {"climate.a": ("cool", 20.0, 22.0), "climate.b": ("cool", 24.0, 22.0)})
    act = actuator(hass, {"climate.a": "z", "climate.b": "z"})
    observe(hass, act)
    await deliver(hass, act, hold("z", MODE_COOL, 1.0))

    restored = actuator(hass, {"climate.a": "z", "climate.b": "z"}).restore(act.to_dict())
    assert restored.links["climate.a"].delivery is None  # nothing replayed
    devices.set("climate.a", "cool", internal=17.0)
    devices.calls.clear()
    observe(hass, restored)
    await deliver(hass, restored, hold("z", MODE_COOL, 0.5))
    assert devices.setpoints() == {"climate.a": 20.5, "climate.b": 24.5}

    devices.set("climate.a", "heat", internal=20.0)
    devices.set("climate.b", "heat", internal=24.0)
    devices.calls.clear()
    observe(hass, restored)
    await deliver(hass, restored, hold("z", MODE_HEAT, 1.0))
    assert devices.setpoints() == {"climate.a": 19.0, "climate.b": 23.0}


@pytest.mark.parametrize(
    "raw",
    [
        {"schema": 1, "frozen": {"climate.a": ["cool", "x", 21.0]}},
        {"schema": 1, "frozen": {"climate.a": ["cool", 1.0]}},
        {"schema": 1, "frozen": {"climate.a": ["dry", 1.0, 21.0]}},
        {"schema": 1, "frozen": {"climate.gone": ["cool", 1.0, 21.0]}},
        {"schema": 99, "frozen": {"climate.a": ["cool", 1.0, 21.0]}},
    ],
)
async def test_invalid_or_foreign_references_are_not_restored(hass, raw):
    act = actuator(hass, {"climate.a": "z"})
    # A raise is fine: checkpoint.section isolates the malformed section.
    with contextlib.suppress(TypeError, ValueError):
        act.restore(raw)
    assert act.links["climate.a"].frozen is None


# --- A4: dispatch is not success -----------------------------------------------------


async def test_matching_head_needs_no_write(hass):
    devices = Devices(hass, {"climate.a": ("off", 20.0, 22.0)})
    act = actuator(hass, {"climate.a": "z"})
    observe(hass, act)
    assert await deliver(hass, act, off("z")) == 0
    assert devices.calls == []
    assert act.links["climate.a"].delivery.status is DeliveryStatus.CONFIRMED


async def test_delayed_report_confirms_and_records_latency(hass):
    devices = Devices(hass, {"climate.a": ("off", 20.0, 22.0)})
    devices.silent.add("climate.a")
    act = actuator(hass, {"climate.a": "z"})
    observe(hass, act)
    await deliver(hass, act, chase("z", MODE_COOL))
    assert act.links["climate.a"].delivery.status is DeliveryStatus.PENDING
    devices.set("climate.a", "cool", sp=19.5, action="cooling")
    observe(hass, act)
    delivery = act.links["climate.a"].delivery
    assert delivery.status is DeliveryStatus.CONFIRMED
    assert delivery.latency_s is not None and delivery.latency_s >= 0.0
    assert act.operations.diagnostics()["duration_ms"]["head_ack"]["n"] == 1


async def test_missing_report_times_out_and_resends_only_when_asked_again(hass):
    devices = Devices(hass, {"climate.a": ("heat", 20.0, 22.0)})
    devices.silent.add("climate.a")
    act = actuator(hass, {"climate.a": "z"})
    observe(hass, act)
    await deliver(hass, act, off("z"))
    await deliver(hass, act, off("z"))  # in flight: no duplicate write
    assert devices.sent() == [("set_hvac_mode", "climate.a", "off")]

    observe(hass, act, time.time() + ACK_TIMEOUT_S + 1)
    assert act.links["climate.a"].delivery.status is DeliveryStatus.TIMED_OUT
    assert "climate.a" in act.pending()
    await act.async_flush(time.time())  # no request, no retry of its own
    assert len(devices.sent()) == 1
    await deliver(hass, act, off("z"))
    assert len(devices.sent()) == 2
    assert act.links["climate.a"].delivery.attempts == 2


async def test_out_of_order_report_does_not_confirm(hass):
    devices = Devices(hass, {"climate.a": ("heat", 20.0, 22.0)})
    devices.silent.add("climate.a")
    act = actuator(hass, {"climate.a": "z"})
    observe(hass, act)
    await deliver(hass, act, off("z"))
    devices.set("climate.a", "heat", action="heating")  # stale state lands after the send
    observe(hass, act)
    assert act.links["climate.a"].delivery.status is DeliveryStatus.PENDING
    devices.set("climate.a", "off")
    observe(hass, act)
    assert act.links["climate.a"].delivery.status is DeliveryStatus.CONFIRMED


async def test_contradicted_confirmation_is_reported_as_mismatch(hass):
    devices = Devices(hass, {"climate.a": ("cool", 20.0, 22.0)})
    act = actuator(hass, {"climate.a": "z"})
    observe(hass, act)
    await deliver(hass, act, off("z"))
    devices.set("climate.a", "cool")  # someone used the remote
    observe(hass, act)
    assert act.links["climate.a"].delivery.status is DeliveryStatus.MISMATCH


async def test_synchronous_service_rejection_is_reported(hass):
    devices = Devices(hass, {"climate.a": ("cool", 20.0, 22.0)})
    devices.reject.add("climate.a")
    act = actuator(hass, {"climate.a": "z"})
    observe(hass, act)
    await deliver(hass, act, off("z"))
    delivery = act.links["climate.a"].delivery
    assert delivery.status is DeliveryStatus.REJECTED
    assert "device refused" in delivery.detail


# --- section 7: stop before start, interlock at dispatch -----------------------------


async def test_stop_is_sent_first_and_the_opposite_start_waits_for_its_report(hass):
    devices = Devices(hass, {"climate.e": ("heat", 20.0, 22.0), "climate.w": ("off", 25.0, 22.0)})
    devices.silent.add("climate.e")
    act = actuator(hass, {"climate.e": "E", "climate.w": "W"})
    observe(hass, act)
    # Same decision, start listed first: ordering is the actuator's job.
    await deliver(hass, act, chase("W", MODE_COOL), off("E", "direction_stop"))
    assert devices.sent() == [("set_hvac_mode", "climate.e", "off")]
    held = act.links["climate.w"].delivery
    assert held.status is DeliveryStatus.WAITING and "climate.e" in held.detail

    devices.set("climate.e", "off")
    observe(hass, act)
    await act.async_flush(time.time())
    await hass.async_block_till_done()
    assert devices.sent()[1:] == [
        ("set_hvac_mode", "climate.w", "cool"),
        ("set_temperature", "climate.w", 24.5),
    ]


async def test_opposite_start_in_flight_blocks_a_start_before_any_report(hass):
    devices = Devices(hass, {"climate.a": ("off", 20.0, 22.0), "climate.b": ("off", 25.0, 22.0)})
    devices.silent.update({"climate.a", "climate.b"})
    act = actuator(hass, {"climate.a": "A", "climate.b": "B"})
    observe(hass, act)
    await deliver(hass, act, chase("A", MODE_HEAT), chase("B", MODE_COOL))
    started = {e for s, e, v in devices.sent("set_hvac_mode")}
    assert len(started) == 1
    waiting = next(link for link in act.links.values() if link.entity_id not in started)
    assert waiting.delivery.status is DeliveryStatus.WAITING


async def test_reversal_in_flight_holds_other_starts_until_reported(hass):
    devices = Devices(hass, {"climate.a": ("heat", 20.0, 22.0), "climate.b": ("off", 25.0, 22.0)})
    devices.silent.add("climate.a")
    act = actuator(hass, {"climate.a": "A", "climate.b": "B"})
    observe(hass, act)
    await deliver(hass, act, chase("A", MODE_COOL), chase("B", MODE_COOL))
    assert {e for _s, e, _v in devices.sent()} == {"climate.a"}
    assert "climate.a" in act.links["climate.b"].delivery.detail
    devices.set("climate.a", "cool", sp=19.5, action="cooling")
    observe(hass, act)
    await act.async_flush(time.time())
    await hass.async_block_till_done()
    assert ("set_hvac_mode", "climate.b", "cool") in devices.sent()


async def test_setpoint_update_within_the_running_direction_is_not_gated(hass):
    devices = Devices(hass, {"climate.a": ("cool", 22.0, 22.0), "climate.b": ("heat", 20.0, 22.0)})
    act = actuator(hass, {"climate.a": "A", "climate.b": "B"})
    observe(hass, act)
    await deliver(hass, act, chase("A", MODE_COOL))
    assert devices.sent() == [("set_temperature", "climate.a", 21.5)]


async def test_unavailable_mirror_holds_its_target_and_blocks_starts(hass):
    devices = Devices(hass, {"climate.a": ("heat", 20.0, 22.0), "climate.b": ("off", 25.0, 22.0)})
    act = actuator(hass, {"climate.a": "A", "climate.b": "B"})
    observe(hass, act)
    devices.set("climate.a", "unavailable")
    observe(hass, act)
    assert act.links["climate.a"].observation.selected_mode == "heat"  # last known kept
    await deliver(hass, act, off("A"), chase("B", MODE_COOL))
    assert devices.calls == []
    assert act.links["climate.a"].delivery.detail == HELD_UNAVAILABLE
    assert "climate.a" in act.links["climate.b"].delivery.detail

    devices.set("climate.a", "heat", action="heating")  # back, still heating
    observe(hass, act)
    await act.async_flush(time.time())
    await hass.async_block_till_done()
    assert devices.sent() == [("set_hvac_mode", "climate.a", "off")]


async def test_unsent_targets_expire_with_the_next_decision(hass):
    """Never replay a stale start: a held target lives for one decision."""
    Devices(hass, {"climate.a": ("unavailable", None, 22.0)})
    act = actuator(hass, {"climate.a": "A"})
    observe(hass, act)
    await deliver(hass, act, chase("A", MODE_COOL))
    act.supersede_unsent()
    assert act.links["climate.a"].delivery is None


# --- authority: Manual and hub Off ---------------------------------------------------


async def test_manual_sends_nothing_and_forgets_targets_and_references(hass):
    devices = Devices(hass, {"climate.a": ("cool", 20.0, 22.0)})
    act = actuator(hass, {"climate.a": "z"})
    observe(hass, act)
    await deliver(hass, act, hold("z", MODE_COOL, 1.0))
    act.authorize(Authority.NONE)
    assert act.links["climate.a"].delivery is None and act.links["climate.a"].frozen is None
    devices.calls.clear()
    assert act.submit(off("z"), 0, time.time(), {"climate.a": 23.0}) is None
    assert await act.async_flush(time.time()) == 0
    assert devices.calls == []


async def test_hub_off_admits_only_stops_and_drops_queued_starts(hass):
    devices = Devices(hass, {"climate.a": ("off", 20.0, 22.0), "climate.b": ("heat", 20.0, 22.0)})
    devices.set("climate.a", "unavailable")
    act = actuator(hass, {"climate.a": "A", "climate.b": "B"})
    observe(hass, act)
    act.submit(chase("A", MODE_COOL), 0, time.time(), {"climate.a": 23.0})
    assert act.links["climate.a"].delivery.status is DeliveryStatus.WAITING
    act.authorize(Authority.STOP_ONLY)
    assert act.links["climate.a"].delivery is None
    assert act.submit(chase("B", MODE_HEAT), 0, time.time(), {"climate.b": 23.0}) is None
    await deliver(hass, act, off("B", "hub_off"))
    assert devices.sent() == [("set_hvac_mode", "climate.b", "off")]


async def test_takeover_landing_mid_flush_stops_the_remaining_sends(hass):
    devices = Devices(
        hass,
        {
            "climate.a": ("cool", 22.0, 22.0),
            "climate.b": ("cool", 22.0, 22.0),
            "climate.c": ("cool", 22.0, 22.0),
        },
    )
    act = actuator(hass, {"climate.a": "A", "climate.b": "B", "climate.c": "C"})
    observe(hass, act)
    devices.on_call = lambda data: act.authorize(Authority.NONE)
    await deliver(hass, act, chase("A", MODE_COOL), chase("B", MODE_COOL), chase("C", MODE_COOL))
    assert len(devices.sent()) == 1


async def test_older_revision_is_refused_and_its_unsent_targets_dropped(hass):
    devices = Devices(hass, {"climate.a": ("unavailable", None, 22.0)})
    act = actuator(hass, {"climate.a": "A"})
    observe(hass, act)
    act.submit(off("A"), 3, time.time(), {"climate.a": 23.0})
    act.authorize(Authority.ADAPTIVE, revision=4)
    assert act.submit(off("A"), 3, time.time(), {"climate.a": 23.0}) is None
    devices.set("climate.a", "cool")
    observe(hass, act)
    assert await act.async_flush(time.time()) == 0
    assert act.links["climate.a"].delivery is None


# --- observation ---------------------------------------------------------------------


async def test_read_head_tracks_state_since_and_keeps_selection_when_lost(hass):
    devices = Devices(hass, {"climate.a": ("cool", 22.0, 22.0)})
    blank = HeadObservation("climate.a", False, None, None, 0.0, 0.0)
    first = read_head(hass.states.get("climate.a"), blank, time.time())
    assert first.available and first.selected_mode == "cool"
    devices.set("climate.a", "cool", internal=21.5)  # attribute-only change
    same = read_head(hass.states.get("climate.a"), first, time.time())
    assert same.state_since == first.state_since
    assert same.observed_ts >= first.observed_ts
    devices.set("climate.a", "unavailable")
    lost = read_head(hass.states.get("climate.a"), same, time.time())
    assert not lost.available and lost.selected_mode == "cool" and lost.internal_c is None
    devices.set("climate.a", "heat", action="heating")
    back = read_head(hass.states.get("climate.a"), lost, time.time())
    assert back.state_since == hass.states.get("climate.a").last_updated_timestamp


# --- park evidence attribution: confirmed applied depth only -------------------------


async def test_confirmed_since_needs_every_head_confirmed_at_that_depth(hass):
    devices = Devices(hass, {"climate.a": ("cool", 20.0, 22.0), "climate.b": ("cool", 24.0, 22.0)})
    devices.silent.add("climate.b")
    act = actuator(hass, {"climate.a": "z", "climate.b": "z"})
    observe(hass, act)
    await deliver(hass, act, hold("z", MODE_COOL, 1.0))
    assert act.links["climate.a"].delivery.status is DeliveryStatus.CONFIRMED
    assert act.links["climate.b"].delivery.status is DeliveryStatus.PENDING
    assert act.confirmed_since("z", 1.0) is None  # the mirror has not acknowledged
    assert act.zone_delivery("z") == DeliveryStatus.PENDING.value
    devices.set("climate.b", "cool", sp=25.0)
    observe(hass, act)
    since = act.confirmed_since("z", 1.0)
    assert since is not None
    assert act.zone_delivery("z") == DeliveryStatus.CONFIRMED.value
    assert act.confirmed_since("z", 1.5) is None  # another depth is not this one
    devices.set("climate.b", "unavailable")
    observe(hass, act)
    assert act.confirmed_since("z", 1.0) is None
    devices.set("climate.b", "cool", sp=25.0)
    observe(hass, act)
    assert act.confirmed_since("z", 1.0) == act.links["climate.b"].observation.observed_ts


async def test_coarse_neutral_is_not_a_confirmed_half_degree_hold(hass):
    Devices(hass, {"climate.a": ("cool", 22.0, 22.0)})
    hass.states.async_set(
        "climate.a",
        "cool",
        {"current_temperature": 22.0, "temperature": 22.0, "target_temp_step": 1.0},
    )
    act = actuator(hass, {"climate.a": "z"})
    observe(hass, act)
    await deliver(hass, act, hold("z", MODE_COOL, 0.5))
    assert act.confirmed_since("z", 0.5) is None


async def test_frozen_rounding_carry_survives_restart_and_old_stores_default_to_none(hass):
    act = actuator(hass, {"climate.a": "z"})
    act.links["climate.a"].frozen = HeadTarget(MODE_COOL, 22.0, 1.0, rounding_k=0.5)
    saved = act.to_dict()
    assert saved["rounding"] == {"climate.a": 0.5}
    again = actuator(hass, {"climate.a": "z"}).restore(saved)
    assert again.links["climate.a"].frozen.rounding_k == 0.5
    saved.pop("rounding")
    assert (
        actuator(hass, {"climate.a": "z"}).restore(saved).links["climate.a"].frozen.rounding_k
        == 0.0
    )


# --- unresolved directions: a dropped request may still have reached the head ---------


def _takeover_manual(act):
    act.authorize(Authority.NONE)


def _takeover_hub_off(act):
    act.authorize(Authority.STOP_ONLY)
    act.submit(off("B", "hub_off"), 0, time.time(), {"climate.b": 23.0})


@pytest.mark.parametrize("takeover", [_takeover_manual, _takeover_hub_off])
async def test_takeover_does_not_forget_an_unconfirmed_direction(hass, takeover):
    """B was sent cool, never answered, and was lost; a heat start must still wait."""
    devices = Devices(hass, {"climate.a": ("off", 20.0, 22.0), "climate.b": ("off", 24.0, 22.0)})
    devices.silent.add("climate.b")
    act = actuator(hass, {"climate.a": "A", "climate.b": "B"})
    observe(hass, act)
    await deliver(hass, act, chase("B", MODE_COOL))
    assert act.links["climate.b"].observation.unresolved_directions == {"cool"}
    devices.set("climate.b", "unavailable")
    observe(hass, act)
    takeover(act)
    act.authorize(Authority.ADAPTIVE)
    devices.calls.clear()
    await deliver(hass, act, chase("A", MODE_HEAT))
    assert devices.calls == []
    assert act.links["climate.a"].delivery.status is DeliveryStatus.WAITING
    # The head comes back, off, well after the send: the start is clear again.
    devices.set("climate.b", "off")
    later = time.time() + ACK_TIMEOUT_S + 1.0
    link = act.links["climate.b"]
    link.unresolved_ts -= ACK_TIMEOUT_S + 1.0
    link.delivery = None
    observe(hass, act, later)
    assert not link.observation.unresolved_directions
    assert await act.async_flush(later) == 1
    await hass.async_block_till_done()
    assert hass.states.get("climate.a").state == "heat"


@pytest.mark.parametrize("takeover", [_takeover_manual, _takeover_hub_off])
async def test_dropped_send_to_an_available_head_is_awaited_for_one_window(hass, takeover):
    devices = Devices(hass, {"climate.a": ("off", 20.0, 22.0), "climate.b": ("off", 24.0, 22.0)})
    devices.silent.add("climate.b")
    act = actuator(hass, {"climate.a": "A", "climate.b": "B"})
    observe(hass, act)
    await deliver(hass, act, chase("B", MODE_COOL))
    takeover(act)
    act.authorize(Authority.ADAPTIVE)
    devices.calls.clear()
    await deliver(hass, act, chase("A", MODE_HEAT))
    assert all(eid == "climate.b" for _, eid, _ in devices.calls)  # at most B's own stop
    assert await act.async_flush(time.time() + ACK_TIMEOUT_S + 1.0) == 1


async def test_confirmed_send_leaves_nothing_unresolved(hass):
    Devices(hass, {"climate.a": ("off", 20.0, 22.0)})
    act = actuator(hass, {"climate.a": "A"})
    observe(hass, act)
    await deliver(hass, act, chase("A", MODE_COOL))
    obs = act.links["climate.a"].observation
    assert not obs.unresolved_directions and not obs.delivery_failed


async def test_failed_attempts_count_across_changed_targets(hass):
    devices = Devices(hass, {"climate.a": ("cool", 20.0, 22.0)})
    devices.reject.add("climate.a")
    act = actuator(hass, {"climate.a": "z"})
    observe(hass, act)
    for attempt, depth in enumerate((1.0, 1.5, 2.5), start=1):
        await deliver(hass, act, hold("z", MODE_COOL, depth))
        assert act.links["climate.a"].observation.delivery_attempts == attempt
    devices.reject.clear()
    await deliver(hass, act, hold("z", MODE_COOL, 2.0))
    assert act.links["climate.a"].observation.delivery_attempts == 0
