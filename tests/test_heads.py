"""Per-head observation, delivery and interlock contracts (plan A2, A4, section 7)."""

import pytest

from custom_components.adaptive_comfort.core.heads import (
    ACK_TIMEOUT_S,
    Delivery,
    DeliveryStatus,
    HeadTarget,
    direction_interlock,
    house_action,
    selection_conflict,
)
from custom_components.adaptive_comfort.core.types import (
    MODE_COOL,
    MODE_HEAT,
    MODE_OFF,
    STATE_COOLING,
    STATE_FAN_ONLY,
    STATE_HEATING,
    STATE_STANDBY,
    GuardResult,
    Handoff,
    HeadObservation,
    operating_state,
)

T0 = 1_000.0


def head(eid, selected, action=None, ts=T0, available=True, sp=None):
    return HeadObservation(eid, available, selected, action, ts, ts - 600, device_sp_c=sp)


# --- observation ----------------------------------------------------------------


@pytest.mark.parametrize(
    ("selected", "action", "expected"),
    [
        ("off", "cooling", STATE_STANDBY),  # selection wins over a stale action
        (None, None, STATE_STANDBY),
        ("cool", "idle", STATE_STANDBY),
        ("cool", None, STATE_COOLING),
        ("dry", "drying", STATE_COOLING),
        ("heat", "defrosting", STATE_HEATING),
        ("heat", "preheating", STATE_HEATING),
        ("fan_only", "fan", STATE_FAN_ONLY),
        ("auto", None, STATE_STANDBY),  # no action and no single direction
    ],
)
def test_operating_state(selected, action, expected):
    assert operating_state(selected, action) == expected


def test_unavailable_head_keeps_selection_but_is_not_operating():
    lost = head("a", "heat", available=False)
    assert lost.directions == frozenset({MODE_HEAT})
    assert lost.operating_state == STATE_STANDBY


def test_house_action_reports_observed_not_requested():
    assert house_action([head("a", "cool", "cooling"), head("b", "off")]) == "cooling"
    assert house_action([head("a", "cool", "idle"), head("b", "off")]) == "idle"
    assert house_action([head("a", "off"), head("b", "off")]) == "off"
    assert house_action([head("a", "fan_only", "fan")]) == "fan"
    # Contradiction and no live head are unknown, never a guess.
    assert house_action([head("a", "cool", "cooling"), head("b", "heat", "heating")]) is None
    assert house_action([head("a", "cool", available=False)]) is None


def test_selection_conflict_includes_idle_selected_heads():
    """8 Dec: West selected Cool but idle while East heats."""
    heads = [head("w", "cool", "idle"), head("e", "heat", "heating")]
    assert selection_conflict(heads)
    assert not selection_conflict([head("w", "cool", "idle"), head("e", "off")])
    assert not selection_conflict([head("w", "cool"), head("e", "heat", available=False)])


# --- delivery ----------------------------------------------------------------------


def test_matching_current_report_confirms_without_a_send():
    request = Delivery(HeadTarget(MODE_OFF), "stop", 1, T0)
    done = request.observed(head("a", "off", ts=T0 - 30), T0, 0.25)
    assert done.status is DeliveryStatus.CONFIRMED
    assert done.issued_ts is None and done.latency_s is None


def test_dispatch_is_not_success():
    sent = Delivery(HeadTarget(MODE_COOL, 22.0), "demand", 1, T0).sent(T0)
    assert sent.status is DeliveryStatus.PENDING
    assert sent.ack_deadline_ts == T0 + ACK_TIMEOUT_S
    # A report after the send that still shows the old state is not an ack.
    still_off = sent.observed(head("a", "off", ts=T0 + 5), T0 + 5, 0.25)
    assert still_off.status is DeliveryStatus.PENDING


@pytest.mark.parametrize("delay", [0.0, 3.0, ACK_TIMEOUT_S - 1])
def test_delayed_report_confirms_with_measured_latency(delay):
    sent = Delivery(HeadTarget(MODE_COOL, 22.0), "demand", 1, T0).sent(T0)
    done = sent.observed(head("a", "cool", ts=T0 + delay, sp=22.0), T0 + delay, 0.25)
    assert done.status is DeliveryStatus.CONFIRMED
    assert done.latency_s == delay


def test_setpoint_must_match_within_device_tolerance():
    sent = Delivery(HeadTarget(MODE_COOL, 22.0), "demand", 1, T0).sent(T0)
    assert sent.observed(head("a", "cool", ts=T0 + 1, sp=22.5), T0 + 1, 0.25).in_flight
    assert not sent.observed(head("a", "cool", ts=T0 + 1, sp=22.2), T0 + 1, 0.25).in_flight


def test_missing_report_times_out_then_late_report_still_confirms():
    sent = Delivery(HeadTarget(MODE_OFF), "stop", 1, T0).sent(T0)
    old = head("a", "heat", ts=T0 - 1)
    assert sent.observed(old, T0 + ACK_TIMEOUT_S - 1, 0.25).status is DeliveryStatus.PENDING
    late = sent.observed(old, T0 + ACK_TIMEOUT_S, 0.25)
    assert late.status is DeliveryStatus.TIMED_OUT
    after = late.observed(head("a", "off", ts=T0 + 200), T0 + 200, 0.25)
    assert after.status is DeliveryStatus.CONFIRMED
    assert after.latency_s == 200


def test_out_of_order_old_report_neither_confirms_nor_contradicts():
    confirmed = (
        Delivery(HeadTarget(MODE_OFF), "stop", 1, T0)
        .sent(T0)
        .observed(head("a", "off", ts=T0 + 2), T0 + 2, 0.25)
    )
    # A report stamped before the confirmation arrives late: ignored.
    stale = confirmed.observed(head("a", "heat", ts=T0 + 1), T0 + 3, 0.25)
    assert stale.status is DeliveryStatus.CONFIRMED
    moved = confirmed.observed(head("a", "heat", ts=T0 + 9), T0 + 9, 0.25)
    assert moved.status is DeliveryStatus.MISMATCH


def test_unavailable_report_never_confirms_or_contradicts():
    sent = Delivery(HeadTarget(MODE_OFF), "stop", 1, T0).sent(T0)
    gone = head("a", "off", ts=T0 + 5, available=False)
    assert sent.observed(gone, T0 + 5, 0.25).status is DeliveryStatus.PENDING


@pytest.mark.parametrize(
    ("status_of", "resend"),
    [
        (lambda d: d, False),  # waiting: same request, no second write
        (lambda d: d.sent(T0), False),  # in flight
        (lambda d: d.sent(T0).observed(head("a", "off", ts=T0 + 1), T0 + 1, 0.25), False),
        (lambda d: d.sent(T0).observed(head("a", "heat"), T0 + ACK_TIMEOUT_S, 0.25), True),
        (lambda d: d.sent(T0).rejected("boom"), True),
        (
            lambda d: (
                d.sent(T0)
                .observed(head("a", "off", ts=T0 + 1), T0 + 1, 0.25)
                .observed(head("a", "heat", ts=T0 + 5), T0 + 5, 0.25)
            ),
            True,
        ),
    ],
)
def test_rerequest_resends_only_after_failure(status_of, resend):
    delivery = status_of(Delivery(HeadTarget(MODE_OFF), "stop", 1, T0))
    again = delivery.rerequested("stop", 2, T0 + 300)
    # A new send cycle restarts from WAITING at the new request time.
    assert (again.requested_ts == T0 + 300) == resend
    if resend:
        assert again.status is DeliveryStatus.WAITING and again.issued_ts is None
    else:
        assert again.status is delivery.status and again.issued_ts == delivery.issued_ts
    # Failures keep counting (they pace retries) until a send is confirmed.
    contradicted = delivery.status is DeliveryStatus.MISMATCH
    assert again.attempts == (0 if contradicted else delivery.attempts)
    assert again.revision == 2


# --- direction interlock -----------------------------------------------------------


def test_compatible_heads_are_clear():
    others = [head("b", "cool", "cooling"), head("c", "off"), head("d", "fan_only", "fan")]
    assert direction_interlock(MODE_COOL, MODE_COOL, others, {}).clear


def test_start_against_elected_direction_is_a_conflict():
    lock = direction_interlock(MODE_HEAT, MODE_COOL, [], {})
    assert lock.phase is Handoff.CONFLICT and not lock.stop


def test_opposite_head_not_ours_to_stop_is_a_conflict():
    lock = direction_interlock(MODE_COOL, None, [head("e", "heat", "heating")], {})
    assert lock.phase is Handoff.CONFLICT
    assert lock.blockers == ("e",)


def test_legal_opposite_heads_are_all_stopped_together():
    others = [head("e", "heat", "heating"), head("f", "heat", "idle"), head("g", "auto")]
    ok = {eid: GuardResult.ok() for eid in ("e", "f", "g")}
    lock = direction_interlock(MODE_COOL, MODE_COOL, others, ok)
    assert lock.phase is Handoff.STOPPING_OPPOSITE
    assert lock.stop == ("e", "f", "g")


def test_waits_for_legal_stop_of_every_blocker_before_stopping_any():
    others = [head("e", "heat", "heating"), head("f", "heat", "heating")]
    guards = {
        "e": GuardResult.ok(),
        "f": GuardResult(False, "chatter", T0 + 120),
    }
    lock = direction_interlock(MODE_COOL, MODE_COOL, others, guards)
    assert lock.phase is Handoff.WAITING_FOR_LEGAL_STOP
    assert lock.stop == ()
    assert lock.guard == "chatter" and lock.release_ts == T0 + 120


def test_binding_release_is_the_latest_and_unknown_release_stays_unknown():
    others = [head("e", "heat"), head("f", "heat")]
    guards = {"e": GuardResult(False, "chatter", T0 + 60), "f": GuardResult(False, "plant_min_on")}
    lock = direction_interlock(MODE_COOL, None, others, guards)
    assert lock.guard == "plant_min_on" and lock.release_ts is None


def test_dispatched_change_is_awaited_not_repeated():
    others = [head("e", "heat", "heating")]
    lock = direction_interlock(MODE_COOL, None, others, {"e": GuardResult.ok()}, {"e"})
    assert lock.phase is Handoff.CONFIRMING_CLEAR and lock.stop == ()


@pytest.mark.parametrize("retained", ["off", "fan_only", "heat", "cool", None])
def test_unknown_or_unavailable_head_waits_with_an_explanation(retained):
    lock = direction_interlock(MODE_COOL, None, [head("x", retained, available=False)], {})
    assert lock.phase is Handoff.CONFIRMING_CLEAR
    assert "x" in lock.describe()
