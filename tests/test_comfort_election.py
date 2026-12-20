"""Automatic election shares excursion filtering and direction residence."""

import pytest

from custom_components.adaptive_comfort.core import comfort, controller
from custom_components.adaptive_comfort.core.types import (
    MODE_AUTO,
    MODE_COOL,
    MODE_HEAT,
    MODE_OFF,
    PRESET_MANUAL,
    ControllerState,
    Settings,
)
from tests.test_controller import NOW, make_snapshot, make_zone, warmed_state


def elect(state, zones, elapsed=0.0, **kwargs):
    snap = make_snapshot(zones, now=NOW + elapsed, **kwargs)
    return comfort.dominant_mode(snap, state, {z.zone_id: (21.8, 23.2) for z in zones})


@pytest.mark.parametrize(("mode", "temp"), [(MODE_COOL, 21.7), (MODE_HEAT, 23.3)])
@pytest.mark.parametrize("age", [900.0, comfort.MODE_DWELL_S + 1])
def test_fallback_ignores_own_overshoot_even_after_dwell(mode, temp, age):
    zone = make_zone("z", temp, is_on=True, head_mode=mode, free_float_trusted=False)
    state = ControllerState(mode=mode, mode_since=NOW - age, mode_source="fallback")
    decision = elect(state, [zone])
    assert (decision.mode, decision.source) == (mode, "fallback")


def test_fallback_skips_recent_cooling_per_zone_until_it_expires():
    state = ControllerState(mode=MODE_COOL, mode_since=NOW - 86400)
    state.zone("z").last_cool = NOW
    overshoot = make_zone("z", 19.0, free_float_trusted=False)
    assert elect(state, [overshoot]).mode == MODE_COOL
    assert state.override_zone is None
    other = make_zone("other", 21.5, free_float_trusted=False)
    assert elect(state, [overshoot, other]).mode == MODE_HEAT
    state = ControllerState(mode=MODE_COOL)
    state.zone("z").last_cool = NOW
    assert elect(state, [overshoot], comfort.MANUFACTURED_SKIP_S).mode == MODE_HEAT


@pytest.mark.parametrize("trusted", [True, False])
def test_automatic_reversal_waits_through_idle_and_restart(trusted):
    state = ControllerState()
    assert elect(state, [make_zone("z", 24.0)]).mode == MODE_COOL
    assert elect(state, [make_zone("z", 22.5)], 60).mode == MODE_OFF
    state = ControllerState.from_dict(state.to_dict())
    cold = make_zone("z", 21.0, free_float_trusted=trusted)
    held = elect(state, [cold], comfort.MODE_DWELL_S - 1)
    assert (held.mode, held.source) == (MODE_OFF, "dwell")
    assert elect(state, [cold], comfort.MODE_DWELL_S).mode == MODE_HEAT


def test_fallback_respects_model_dwell_without_manufactured_excursion():
    state = ControllerState(mode=MODE_COOL, mode_since=NOW - 900.0)
    cold = make_zone("z", 21.7, free_float_trusted=False)
    held = elect(state, [cold])
    assert (held.mode, held.source) == (MODE_COOL, "dwell")


def test_real_emergency_can_escape_dwell_even_while_idle():
    state = ControllerState(mode=MODE_COOL, mode_since=NOW - 900.0)
    assert elect(state, [make_zone("z", 22.5)]).mode == MODE_OFF
    cold = make_zone("z", 19.0, True, free_float_trusted=False)
    assert elect(state, [cold], 60).mode == MODE_OFF
    decision = elect(state, [cold], 60 + comfort.OVERRIDE_SUSTAIN_S)
    assert (decision.mode, decision.source) == (MODE_HEAT, "override")
    assert elect(state, [make_zone("z", 24.0)], 120 + comfort.OVERRIDE_SUSTAIN_S).mode == MODE_COOL


def test_manual_preserves_auto_election_and_forced_modes_always_bypass_dwell():
    zone = make_zone("z", 24.0)
    state = warmed_state([zone])
    elect(state, [zone])
    manual = Settings(hvac_mode=MODE_AUTO, preset=PRESET_MANUAL)
    cold = make_zone("z", 19.0)
    decision = controller.tick(make_snapshot([cold], manual, now=NOW + 60), state)
    assert decision.commands == [] and decision.diag["mode_source"] == "manual"
    assert (state.mode, state.mode_since) == (MODE_COOL, NOW)
    for i, forced in enumerate((MODE_COOL, MODE_HEAT), start=2):
        snap = make_snapshot([cold], Settings(hvac_mode=forced), now=NOW + 60 * i)
        decision = controller.tick(snap, state)
        assert (decision.direction.elected, decision.direction.source) == (forced, "forced")
    assert elect(state, [zone], 240).mode == MODE_COOL


def test_checkpoint_without_run_record_keeps_dwell_through_idle():
    """A store written before the run record still protects its live direction."""
    legacy = ControllerState(mode=MODE_COOL, mode_since=NOW - 900.0).to_dict()
    legacy.pop("last_auto_mode")
    legacy.pop("last_auto_since")
    state = ControllerState.from_dict(legacy)
    assert elect(state, [make_zone("z", 22.5)]).mode == MODE_OFF
    assert (state.last_auto_mode, state.last_auto_since) == (MODE_COOL, NOW - 900.0)
    cold = make_zone("z", 21.0)
    assert elect(state, [cold], 60).source == "dwell"
    assert elect(state, [cold], comfort.MODE_DWELL_S - 900.0).mode == MODE_HEAT


@pytest.mark.parametrize("explicit", [MODE_OFF, MODE_HEAT])
def test_explicit_mode_ends_the_automatic_run(explicit):
    """Hub Off or an explicit direction leaves no Auto dwell or override behind."""
    state = ControllerState()
    assert elect(state, [make_zone("z", 24.0)]).mode == MODE_COOL
    controller.tick(make_snapshot([], Settings(hvac_mode=explicit), now=NOW + 60), state)
    assert state.mode_source == "forced"
    # Back in Auto a cold room is a fresh election, not a reversal in dwell,
    # and a stale record never arms an emergency timer.
    cold = make_zone("z", 21.0)
    decision = elect(state, [cold], 120)
    assert (decision.mode, decision.source) == (MODE_HEAT, "model")
    assert state.override_zone is None
    assert (state.last_auto_mode, state.last_auto_since) == (MODE_HEAT, NOW + 120)


def test_resuming_within_dwell_keeps_entry_time():
    state = ControllerState()
    hot = make_zone("z", 24.0)
    elect(state, [hot])
    elect(state, [make_zone("z", 22.5)], 600)
    elect(state, [hot], 1200)
    assert (state.mode, state.mode_since) == (MODE_COOL, NOW + 1200)
    assert state.last_auto_since == NOW
    # Expired, idle, re-entered: a new run starts its own dwell.
    elect(state, [make_zone("z", 22.5)], comfort.MODE_DWELL_S + 60)
    elect(state, [hot], comfort.MODE_DWELL_S + 120)
    assert state.last_auto_since == NOW + comfort.MODE_DWELL_S + 120


@pytest.mark.parametrize(
    ("mode", "since"),
    [("dry", 5.0), (MODE_COOL, float("nan")), (MODE_HEAT, -1.0), (MODE_COOL, "x")],
)
def test_corrupt_run_record_restores_empty(mode, since):
    raw = ControllerState().to_dict() | {"last_auto_mode": mode, "last_auto_since": since}
    state = ControllerState.from_dict(raw)
    assert (state.last_auto_mode, state.last_auto_since) == (None, 0.0)


def test_run_record_round_trips():
    state = ControllerState(last_auto_mode=MODE_HEAT, last_auto_since=NOW)
    restored = ControllerState.from_dict(state.to_dict())
    assert (restored.last_auto_mode, restored.last_auto_since) == (MODE_HEAT, NOW)
