"""Direction delivery contracts (plan A2, A3, S5): reconcile heads before spacing.

The shared compressor cannot serve opposite directions. A head selected in
the opposite direction is resolved on the tick it is observed, independently
of setpoint spacing or an unchanged hold: a zone wanting the elected
direction gets one fresh compatible selection, any other is stopped, and
every other start waits until the opposing heads are observed clear. Hub Off
must reach every configured child, including fan-only, idle and disabled
zones, even under Manual.
"""

from itertools import pairwise

import pytest

from custom_components.adaptive_comfort.core import controller, direction, plant, tick_context
from custom_components.adaptive_comfort.core.head_depth import HeadDepth
from custom_components.adaptive_comfort.core.types import (
    MODE_COOL,
    MODE_FAN,
    MODE_HEAT,
    MODE_OFF,
    PRESET_MANUAL,
    STATE_COOLING,
    STATE_FAN_ONLY,
    STATE_HEATING,
    STATE_STANDBY,
    HeadObservation,
    Settings,
)
from tests.test_controller import NOW, make_snapshot, make_zone, warmed_state


def Head(entity_id, selected_mode, reported_action=None, *, available=True, **kw):
    return HeadObservation(
        entity_id=entity_id,
        available=available,
        selected_mode=selected_mode,
        reported_action=reported_action,
        observed_ts=NOW,
        state_since=NOW - 3600.0,
        **kw,
    )


def _by_zone(decision):
    out: dict[str, list] = {}
    for c in decision.commands:
        out.setdefault(c.zone_id, []).append(c)
    return out


# --- A2: direction reconciliation is not gated by setpoint spacing -----------


@pytest.mark.parametrize("age", [10.0, 60.0, 180.0])
@pytest.mark.parametrize(
    ("requested", "observed", "temp"),
    [(MODE_HEAT, MODE_COOL, 20.0), (MODE_COOL, MODE_HEAT, 26.0)],
)
def test_opposite_head_is_reselected_regardless_of_command_age(age, requested, observed, temp):
    """A lone room wanting the new direction gets one fresh selection now."""
    state_name = STATE_COOLING if observed == MODE_COOL else STATE_HEATING
    zone = make_zone("z", temp, is_on=True, head_mode=observed, head_state=state_name)
    settings = Settings(hvac_mode=requested, target=22.0)
    state = warmed_state([zone])
    state.mode = observed
    state.zone("z").last_cmd = NOW - age
    state.zone("z").last_setpoint = 23.0
    decision = controller.tick(make_snapshot([zone], settings), state)
    assert [c.hvac_mode for c in _by_zone(decision)["z"]] == [requested]
    assert decision.direction.conflicts == ("z",)
    assert decision.direction.phase == "stopping_opposite"


@pytest.mark.parametrize(
    ("requested", "observed", "temp"),
    [(MODE_HEAT, MODE_COOL, 22.6), (MODE_COOL, MODE_HEAT, 21.6)],
)
def test_opposite_head_without_demand_is_stopped_before_spacing(requested, observed, temp):
    state_name = STATE_COOLING if observed == MODE_COOL else STATE_HEATING
    zone = make_zone("z", temp, is_on=True, head_mode=observed, head_state=state_name)
    settings = Settings(hvac_mode=requested, target=22.0)
    state = warmed_state([zone])
    state.mode = observed
    state.zone("z").last_cmd = NOW - 10.0
    decision = controller.tick(make_snapshot([zone], settings), state)
    cmds = _by_zone(decision)["z"]
    assert [(c.hvac_mode, c.reason) for c in cmds] == [(MODE_OFF, "direction_stop")]


def test_unchanged_positive_helper_hold_cannot_suppress_direction_stop():
    """Plan 3.1: East heating at a stable +1 K hold while West requests cool."""
    west = make_zone("W", 25.78, True)
    west.n_rooms = 2
    east = make_zone(
        "E",
        23.2,
        True,
        is_on=True,
        head_state=STATE_HEATING,
        head_mode=MODE_HEAT,
        park_residuals=True,
        park_extraction_w=120,
        standing_load_w=100,
        park_residual_max_margin_k=1,
    )
    settings = Settings(hvac_mode=MODE_COOL, target=22.5, band_k=0.6, auto_regime=False)
    state = warmed_state([west, east])
    state.mode = MODE_HEAT
    state.zone("E").last_cmd, state.zone("E").last_setpoint = NOW - 600, 23
    HeadDepth(state, "E").sync(1)
    state.zone("E").park_ref = 23.2
    decision = controller.tick(make_snapshot([west, east], settings, t_rm=13.87, t_out=11), state)
    by_zone = _by_zone(decision)
    # East is a cool helper now: one fresh selection, not a carried heat hold.
    assert [c.hvac_mode for c in by_zone["E"]] == [MODE_COOL]
    assert state.zone("E").parked_since is None
    assert (state.zone("E").head_depth_k or 0.0) <= 0.0
    assert state.zone("E").park_margin is None
    # West must not start cooling until East is observed cooling (or off).
    assert "W" not in by_zone
    assert decision.diag["blocked"]["W"]["guard"] == direction.GUARD_DIRECTION


def test_handoff_sequence_stop_wait_unknown_then_start():
    """Heat, heat, unknown, off → stop, (no duplicate), wait, eligible."""
    settings = Settings(hvac_mode=MODE_COOL, target=22.0)
    west = make_zone("W", 25.5, heads=(Head("climate.w", "off"),))
    state = warmed_state([west])
    state.mode = MODE_HEAT
    seen = []
    observations = ["heat", "heat", None, "off"]
    for i, selected in enumerate(observations):
        available = selected is not None
        # East sits at the cool far edge: not a helper, so it is stopped.
        east = make_zone(
            "E",
            21.2,
            heads=(Head("climate.e", selected or "heat", available=available),),
        )
        if state.zone("E").on is None:
            state.zone("E").on = True
        decision = controller.tick(make_snapshot([west, east], settings, now=NOW + 60 * i), state)
        seen.append(
            (
                [c.hvac_mode for c in _by_zone(decision).get("E", [])],
                [c.hvac_mode for c in _by_zone(decision).get("W", [])],
                decision.direction.phase,
            )
        )
    assert seen[0] == ([MODE_OFF], [], "stopping_opposite")
    # Same observation one minute later: pending stop, no duplicate dispatch.
    assert seen[1] == ([], [], "confirming_clear")
    # Unknown selection waits with an explanation; never a reversal.
    assert seen[2] == ([], [], "confirming_clear")
    assert seen[3][1] == [MODE_COOL]
    assert seen[3][2] == "clear"


def test_selected_but_idle_opposite_head_is_a_conflict():
    """8 Dec: West selected Cool but idle while East heats. Hub elected heat."""
    settings = Settings(hvac_mode=MODE_HEAT, target=22.0)
    west = make_zone(
        "W",
        22.3,
        head_state=STATE_STANDBY,
        heads=(
            Head("climate.bed", "cool", "idle"),
            Head("climate.office", "cool", "idle"),
        ),
    )
    east = make_zone(
        "E",
        20.5,
        is_on=True,
        head_mode=MODE_HEAT,
        head_state=STATE_HEATING,
        heads=(Head("climate.living", "heat", "heating"),),
    )
    state = warmed_state([west, east])
    state.mode = MODE_HEAT
    decision = controller.tick(make_snapshot([west, east], settings), state)
    # West is an in-band heat helper: its idle cool selection is replaced.
    assert [c.hvac_mode for c in _by_zone(decision)["W"]] == [MODE_HEAT]
    assert decision.direction.conflicts == ("W",)
    assert decision.direction.observed_action == "heating"
    assert decision.direction.requested == MODE_HEAT
    assert decision.direction.elected == MODE_HEAT


def test_already_compatible_heads_need_no_reconcile_write():
    settings = Settings(hvac_mode=MODE_COOL, target=22.0)
    zone = make_zone(
        "z",
        22.4,
        is_on=True,
        head_mode=MODE_COOL,
        head_state=STATE_COOLING,
        heads=(Head("climate.z", "cool", "cooling"),),
    )
    state = warmed_state([zone])
    state.mode = MODE_COOL
    state.zone("z").last_cmd = NOW - 10.0
    state.zone("z").last_setpoint = 22.5
    decision = controller.tick(make_snapshot([zone], settings), state)
    assert decision.direction.conflicts == ()
    assert decision.direction.phase == "clear"
    assert not any(c.reason == "direction_stop" for c in decision.commands)


def test_direction_stop_waits_for_legal_stop_with_release_time():
    zone = make_zone("z", 20.0, is_on=True, head_mode=MODE_COOL, head_state=STATE_COOLING)
    settings = Settings(hvac_mode=MODE_HEAT, target=22.0)
    state = warmed_state([zone])
    state.mode = MODE_COOL
    state.zone("z").since = NOW - 60.0  # inside the anti-chatter dwell
    decision = controller.tick(make_snapshot([zone], settings), state)
    assert decision.commands == []
    assert decision.direction.phase == "waiting_for_legal_stop"
    assert decision.direction.release_ts == NOW - 60.0 + plant.ZONE_CHATTER_S


# --- A3: hub Off reaches every configured child ------------------------------


@pytest.mark.parametrize("preset", ["none", PRESET_MANUAL])
def test_hub_off_stops_untracked_fan_only_head(preset):
    zone = make_zone("z", 20.0, head_state=STATE_FAN_ONLY)
    settings = Settings(hvac_mode=MODE_OFF, preset=preset)
    decision = controller.tick(make_snapshot([zone], settings), warmed_state([zone]))
    assert [c.hvac_mode for c in decision.commands] == [MODE_OFF]


@pytest.mark.parametrize("preset", ["none", PRESET_MANUAL])
def test_hub_off_stops_selected_but_idle_head(preset):
    zone = make_zone("z", 22.0, heads=(Head("climate.z", "heat", "idle"),))
    settings = Settings(hvac_mode=MODE_OFF, preset=preset)
    decision = controller.tick(make_snapshot([zone], settings), warmed_state([zone]))
    assert [c.hvac_mode for c in decision.commands] == [MODE_OFF]


def test_hub_off_reaches_disabled_zone_but_not_already_off_heads():
    running = make_zone("a", 22.0, enabled=False, heads=(Head("climate.a", "cool", "cooling"),))
    quiet = make_zone("b", 22.0, heads=(Head("climate.b", "off", "off"),))
    settings = Settings(hvac_mode=MODE_OFF, zone_enabled={"a": False})
    decision = controller.tick(
        make_snapshot([running, quiet], settings), warmed_state([running, quiet])
    )
    assert [(c.zone_id, c.hvac_mode) for c in decision.commands] == [("a", MODE_OFF)]


def test_hub_off_reconciles_unavailable_head_on_return():
    settings = Settings(hvac_mode=MODE_OFF)
    state = warmed_state([])
    gone = make_zone("z", 22.0, heads=(Head("climate.z", "heat", available=False),))
    decision = controller.tick(make_snapshot([gone], settings), state)
    assert decision.commands == []
    back = make_zone("z", 22.0, heads=(Head("climate.z", "heat", "heating"),))
    decision = controller.tick(make_snapshot([back], settings, now=NOW + 60), state)
    assert [c.hvac_mode for c in decision.commands] == [MODE_OFF]


def test_hub_off_reassertion_waits_for_delivery_window():
    """No duplicate stop while the adapter may still deliver (it bounds retries)."""
    settings = Settings(hvac_mode=MODE_OFF)
    zone = make_zone("z", 22.0, heads=(Head("climate.z", "cool", "cooling"),))
    state = warmed_state([zone])
    sent = []
    for minute in range(30):
        decision = controller.tick(make_snapshot([zone], settings, now=NOW + 60 * minute), state)
        if decision.commands:
            sent.append(minute)
    assert sent[0] == 0
    assert all(b - a >= direction.CONFIRM_WINDOW_S / 60 for a, b in pairwise(sent))


def test_manual_without_hub_off_never_reconciles_direction():
    zone = make_zone("z", 20.0, is_on=True, head_mode=MODE_COOL, head_state=STATE_COOLING)
    settings = Settings(hvac_mode=MODE_HEAT, preset=PRESET_MANUAL)
    state = warmed_state([zone])
    state.mode = MODE_HEAT
    decision = controller.tick(make_snapshot([zone], settings), state)
    assert decision.commands == []


# --- S5: per-head re-anchor flags; no averaged device frame in core ----------


def _chasing_zone(heads):
    return make_zone(
        "hot",
        24.0,
        is_on=True,
        head_mode=MODE_COOL,
        head_state=STATE_COOLING,
        heads=heads,
    )


def test_opposite_head_errors_do_not_cancel():
    """+2 and -2 K device errors average to zero but each head is due."""
    heads = (
        Head("climate.a", "cool", "cooling", achieved_depth_k=1.5, reanchor_due=True),
        Head("climate.b", "cool", "cooling", achieved_depth_k=-2.5, reanchor_due=True),
    )
    zone = _chasing_zone(heads)
    state = warmed_state([zone])
    state.mode = MODE_COOL
    HeadDepth(state, "hot").sync(-0.5)
    state.zone("hot").last_cmd = NOW - tick_context.HEAD_REANCHOR_MIN_S
    state.zone("hot").last_setpoint = 23.0
    assert tick_context._depth_command_due(state, "hot", NOW, zone, -0.5, MODE_COOL)


def test_reanchor_waits_for_spacing_when_no_head_is_due():
    heads = (Head("climate.a", "cool", "cooling", achieved_depth_k=-0.5),)
    zone = _chasing_zone(heads)
    state = warmed_state([zone])
    state.zone("hot").last_cmd = NOW - tick_context.HEAD_REANCHOR_MIN_S
    assert not tick_context._depth_command_due(state, "hot", NOW, zone, -0.5, MODE_COOL)


def test_positive_hold_stays_frozen_even_when_heads_flag_drift():
    heads = (Head("climate.a", "cool", "cooling", reanchor_due=True),)
    zone = _chasing_zone(heads)
    state = warmed_state([zone])
    state.zone("hot").last_cmd = NOW - 3600
    assert not tick_context._depth_command_due(state, "hot", NOW, zone, 1.5, MODE_COOL)


def test_core_exposes_no_device_frame_translation():
    assert not hasattr(controller, "hold_device_setpoint")
    assert not hasattr(controller, "_ideal_device_setpoint")


def test_fan_assist_command_is_not_a_conditioning_direction():
    """Fan-only heads never count as direction conflicts."""
    zone = make_zone("z", 22.4, heads=(Head("climate.z", MODE_FAN, "fan"),))
    settings = Settings(hvac_mode=MODE_COOL, target=22.0)
    state = warmed_state([zone])
    state.mode = MODE_COOL
    decision = controller.tick(make_snapshot([zone], settings), state)
    assert decision.direction.conflicts == ()


# --- §7 priorities: hub Off supersedes, a stop survives a rapid Auto edit -----


def test_hub_off_supersedes_a_just_dispatched_start():
    zone = make_zone("z", 20.0, heads=(Head("climate.z", "off"),))
    state = warmed_state([zone])
    state.mode = MODE_HEAT
    decision = controller.tick(make_snapshot([zone], Settings(hvac_mode=MODE_HEAT)), state)
    assert [c.hvac_mode for c in decision.commands] == [MODE_HEAT]
    started = make_zone("z", 20.0, heads=(Head("climate.z", "heat", "heating"),))
    decision = controller.tick(
        make_snapshot([started], Settings(hvac_mode=MODE_OFF), now=NOW + 30), state
    )
    assert [(c.hvac_mode, c.reason) for c in decision.commands] == [(MODE_OFF, "hub_off")]


def test_dispatched_stop_survives_rapid_auto_edit():
    heating = make_zone("z", 24.5, heads=(Head("climate.z", "heat", "heating"),))
    state = warmed_state([heating])
    state.zone("z").on = True
    decision = controller.tick(make_snapshot([heating], Settings(hvac_mode=MODE_OFF)), state)
    assert [c.hvac_mode for c in decision.commands] == [MODE_OFF]
    # One minute later Auto elects cool while the head still reports heat.
    decision = controller.tick(
        make_snapshot([heating], Settings(hvac_mode=MODE_COOL), now=NOW + 60), state
    )
    assert decision.commands == []
    assert decision.direction.phase == "confirming_clear"
    cleared = make_zone("z", 24.5, heads=(Head("climate.z", "off"),))
    decision = controller.tick(
        make_snapshot([cleared], Settings(hvac_mode=MODE_COOL), now=NOW + 120), state
    )
    assert decision.direction.phase == "clear"


@pytest.mark.parametrize(("before", "after"), [(MODE_COOL, MODE_HEAT), (MODE_HEAT, MODE_COOL)])
def test_explicit_reversal_clears_superseded_holds(before, after):
    """Even with every head already off, a hold belongs to its own direction."""
    zone = make_zone("z", 22.0, heads=(Head("climate.z", "off"),))
    state = warmed_state([zone])
    state.mode = before
    HeadDepth(state, "z").sync(1.0)
    state.zone("z").last_setpoint = 23.0
    controller.tick(make_snapshot([zone], Settings(hvac_mode=after, target=22.0)), state)
    assert state.zone("z").parked_since is None
    assert state.zone("z").park_margin is None
    assert state.zone("z").last_setpoint is None
