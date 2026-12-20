"""A lost head may not authorize a direction it could oppose (finding #2).

Only a recently confirmed off / fan / same-direction selection with nothing
unresolved is carried, for ``LOST_CARRY_S``. Unknown or opposing selections
never clear on a timeout, and every head held back is named with its reason.
"""

import pytest

from custom_components.adaptive_comfort.core import controller
from custom_components.adaptive_comfort.core.heads import (
    LOST_CARRY_S,
    direction_interlock,
    lost_compatible,
)
from custom_components.adaptive_comfort.core.types import (
    MODE_COOL,
    MODE_HEAT,
    Handoff,
    HeadObservation,
    Settings,
)
from tests.test_actuation import Devices, actuator, deliver, observe
from tests.test_controller import NOW, make_snapshot, make_zone, warmed_state

OPPOSITE = {MODE_COOL: MODE_HEAT, MODE_HEAT: MODE_COOL}
DEMAND = {MODE_COOL: 25.0, MODE_HEAT: 20.0}


def lost(eid, selected, lost_s=60.0, available=False):
    """A head lost ``lost_s`` ago (``state_since`` marks the loss)."""
    return HeadObservation(eid, available, selected, None, NOW, NOW - lost_s)


# --- interlock --------------------------------------------------------------------


@pytest.mark.parametrize("direction", [MODE_COOL, MODE_HEAT])
@pytest.mark.parametrize("selected", ["off", "fan_only", "same"])
def test_recently_lost_compatible_head_is_carried(direction, selected):
    selected = direction if selected == "same" else selected
    lock = direction_interlock(direction, direction, [lost("x", selected)], {}, now=NOW)
    assert lock.clear


@pytest.mark.parametrize("direction", [MODE_COOL, MODE_HEAT])
@pytest.mark.parametrize("selected", ["opposite", "auto", "heat_cool", None, "bogus"])
@pytest.mark.parametrize("lost_s", [0.0, 60.0, LOST_CARRY_S, 30 * 86400.0])
def test_unknown_or_opposing_lost_head_never_clears(direction, selected, lost_s):
    selected = OPPOSITE[direction] if selected == "opposite" else selected
    lock = direction_interlock(direction, direction, [lost("x", selected, lost_s)], {}, now=NOW)
    assert lock.phase is Handoff.CONFIRMING_CLEAR
    reason = "unknown" if selected in (None, "bogus") else "unavailable"
    assert lock.blockers == (f"x:{reason}",)


def test_carry_expires_back_to_blocking():
    head = lost("x", "off", LOST_CARRY_S - 1)
    assert direction_interlock(MODE_COOL, MODE_COOL, [head], {}, now=NOW).clear
    expired = lost("x", "off", LOST_CARRY_S)
    lock = direction_interlock(MODE_COOL, MODE_COOL, [expired], {}, now=NOW)
    assert lock.phase is Handoff.CONFIRMING_CLEAR
    assert lock.blockers == ("x:unavailable_stale",)
    assert "x:unavailable_stale" in lock.describe()


def test_unresolved_command_or_no_clock_is_never_carried():
    head = lost("x", "off")
    lock = direction_interlock(MODE_COOL, MODE_COOL, [head], {}, {"x"}, now=NOW)
    assert lock.blockers == ("x:unresolved",)
    assert not direction_interlock(MODE_COOL, MODE_COOL, [head], {}).clear  # no ``now``


def test_clock_before_the_loss_is_not_credible():
    assert not lost_compatible(lost("x", "off", -5.0), MODE_COOL, NOW)
    assert not lost_compatible(lost("x", "off", available=True), MODE_COOL, NOW)


def test_carried_head_does_not_hide_a_live_conflict():
    others = [lost("x", "off"), HeadObservation("y", True, "heat", "heating", NOW, NOW)]
    lock = direction_interlock(MODE_COOL, MODE_COOL, others, {}, now=NOW)
    assert lock.phase is Handoff.CONFLICT and lock.blockers == ("y",)


# --- controller: plan and status ----------------------------------------------------


def _house(direction, sibling):
    """Disabled zone A with one lost head, enabled zone B calling for ``direction``."""
    a = make_zone("A", 22.5, enabled=False, heads=(sibling,))
    b = make_zone("B", DEMAND[direction], heads=(HeadObservation("b", True, "off", "off", NOW, 0),))
    return [a, b]


def _tick(direction, sibling, state=None, now=NOW):
    zones = _house(direction, sibling)
    settings = Settings(hvac_mode=direction, zone_enabled={"A": False})
    state = state or warmed_state(zones, now)
    return controller.tick(make_snapshot(zones, settings, now=now), state), state


@pytest.mark.parametrize("direction", [MODE_COOL, MODE_HEAT])
def test_brief_loss_of_compatible_sibling_lets_others_start(direction):
    decision, _ = _tick(direction, lost("a", "off"))
    assert [(c.zone_id, c.hvac_mode) for c in decision.commands] == [("B", direction)]
    assert decision.direction.blockers == ()


@pytest.mark.parametrize("direction", [MODE_COOL, MODE_HEAT])
def test_lost_opposing_sibling_blocks_with_reason(direction):
    decision, _ = _tick(direction, lost("a", OPPOSITE[direction], 30 * 86400.0))
    assert decision.commands == []
    assert decision.direction.blockers == ("a:unavailable",)
    assert decision.direction.phase == Handoff.CONFIRMING_CLEAR


@pytest.mark.parametrize("direction", [MODE_COOL, MODE_HEAT])
def test_our_incompatible_command_makes_a_lost_head_unresolved(direction):
    zones = _house(direction, lost("a", "off"))
    state = warmed_state(zones)
    state.zone_last_cmd_mode["A"] = OPPOSITE[direction]
    state.zone_last_cmd["A"] = NOW - 86400.0  # age never resolves it
    decision, _ = _tick(direction, lost("a", "off"), state)
    assert decision.commands == []
    assert decision.direction.blockers == ("a:unresolved",)


def test_recovery_from_stale_loss_and_from_reversal_while_lost():
    # Lost too long: wait, named. It returns off: the start proceeds.
    decision, state = _tick(MODE_COOL, lost("a", "off", LOST_CARRY_S + 60))
    assert decision.commands == [] and decision.direction.blockers == ("a:unavailable_stale",)
    back = HeadObservation("a", True, "off", "off", NOW + 60, NOW + 60)
    decision, _ = _tick(MODE_COOL, back, state, NOW + 60)
    assert [(c.zone_id, c.hvac_mode) for c in decision.commands] == [("B", MODE_COOL)]
    # Lost while off, but someone selected heat meanwhile: the live report
    # wins and the start waits on a conflict we may not stop (disabled zone).
    decision, state = _tick(MODE_COOL, lost("a", "off"))
    assert decision.commands[0].hvac_mode == MODE_COOL
    reversed_ = HeadObservation("a", True, "heat", "heating", NOW + 120, NOW + 120)
    decision, _ = _tick(MODE_COOL, reversed_, warmed_state(_house(MODE_COOL, reversed_)), NOW + 120)
    assert decision.commands == []
    status = decision.direction
    assert (status.phase, status.conflicts, status.blockers) == (Handoff.CONFLICT, ("A",), ("a",))


# --- actuator: the same gate on send -----------------------------------------------


@pytest.mark.parametrize("mode", [MODE_COOL, MODE_HEAT])
async def test_actuator_observation_of_lost_opposing_head_blocks_start(hass, mode):
    devices = Devices(
        hass, {"climate.a": (OPPOSITE[mode], 22.5, 23.0), "climate.b": ("off", 22.0, 23.0)}
    )
    act = actuator(hass, {"climate.a": "A", "climate.b": "B"})
    observe(hass, act)
    devices.set("climate.a", "unavailable")
    observe(hass, act)
    zones = [
        make_zone("A", 22.5, enabled=False, heads=(act.links["climate.a"].observation,)),
        make_zone("B", DEMAND[mode], heads=(act.links["climate.b"].observation,)),
    ]
    now = act.links["climate.a"].observation.observed_ts
    settings = Settings(hvac_mode=mode, zone_enabled={"A": False})
    decision = controller.tick(make_snapshot(zones, settings, now=now), warmed_state(zones, now))
    assert decision.commands == []
    assert decision.direction.blockers == ("climate.a:unavailable",)
    assert devices.sent("set_hvac_mode") == []


@pytest.mark.parametrize("mode", [MODE_COOL, MODE_HEAT])
async def test_actuator_sends_start_beside_briefly_lost_compatible_head(hass, mode):
    devices = Devices(hass, {"climate.a": ("off", 22.5, 23.0), "climate.b": ("off", 22.0, 23.0)})
    act = actuator(hass, {"climate.a": "A", "climate.b": "B"})
    observe(hass, act)
    devices.set("climate.a", "unavailable")
    observe(hass, act)
    zones = [
        make_zone("A", 22.5, enabled=False, heads=(act.links["climate.a"].observation,)),
        make_zone("B", DEMAND[mode], heads=(act.links["climate.b"].observation,)),
    ]
    now = act.links["climate.a"].observation.observed_ts
    settings = Settings(hvac_mode=mode, zone_enabled={"A": False})
    decision = controller.tick(make_snapshot(zones, settings, now=now), warmed_state(zones, now))
    assert [(c.zone_id, c.hvac_mode) for c in decision.commands] == [("B", mode)]
    await deliver(hass, act, *decision.commands)
    assert devices.sent("set_hvac_mode") == [("set_hvac_mode", "climate.b", mode)]
