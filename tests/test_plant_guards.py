"""Plant guard authority (plan A8, P4 boundary, §9 release projections)."""

import pytest

from custom_components.adaptive_comfort.core import controller, plant, power
from custom_components.adaptive_comfort.core.plant import (
    GuardLimits,
    PlantClock,
    ZoneClock,
    after_transition,
    check_start,
    check_stop,
    observe_compression,
    plant_min_on,
)
from custom_components.adaptive_comfort.core.types import (
    MODE_COOL,
    MODE_OFF,
    STATE_COOLING,
    ControllerState,
    Settings,
)
from tests.test_controller import NOW, make_snapshot, make_zone, warmed_state

LIMITS = GuardLimits(min_on_s=900.0, min_off_s=1800.0)


def test_ordinary_stop_is_legal_after_three_transitions():
    """Plan 13.1 probe: three transitions in an hour, last 600 s ago."""
    state = ControllerState()
    state.zone("z").mode_changes = [NOW - 1200, NOW - 900, NOW - 600]
    state.zone("z").since = NOW - 600
    state.zone("z").on = True
    assert plant.transition_allowed(state, "z", NOW, False, Settings()).allowed


def test_stop_during_start_rate_limit_and_restart_projection():
    clock = ZoneClock(on=True, since=NOW - 600, starts=(NOW - 3000, NOW - 2000, NOW - 600))
    assert check_stop(clock, LIMITS, NOW).allowed
    stopped = after_transition(clock, NOW, False)
    start = check_start(stopped, LIMITS, NOW + 1800)
    # min_off is satisfied at NOW + 1800, the budget frees at NOW - 3000 + 3600.
    assert start.allowed
    start = check_start(stopped, LIMITS, NOW + 300)
    assert (start.guard, start.release_ts) == (plant.GUARD_MIN_OFF, NOW + 1800)
    busy = ZoneClock(on=False, since=NOW - 4000, starts=(NOW - 1000, NOW - 900, NOW - 800))
    blocked = check_start(busy, LIMITS, NOW)
    assert (blocked.guard, blocked.release_ts) == (plant.GUARD_START_BUDGET, NOW - 1000 + 3600)


@pytest.mark.parametrize(("offset", "allowed"), [(-1.0, False), (0.0, True), (1.0, True)])
def test_min_off_boundary(offset, allowed):
    clock = ZoneClock(on=False, since=NOW - LIMITS.min_off_s - offset)
    assert check_start(clock, LIMITS, NOW).allowed is allowed


@pytest.mark.parametrize(("offset", "allowed"), [(-1.0, False), (0.0, True), (1.0, True)])
def test_chatter_boundary(offset, allowed):
    clock = ZoneClock(on=True, since=NOW - plant.ZONE_CHATTER_S - offset)
    assert check_stop(clock, LIMITS, NOW).allowed is allowed


@pytest.mark.parametrize(("offset", "active"), [(-1.0, True), (0.0, False), (1.0, False)])
def test_plant_min_on_boundary(offset, active):
    clock = PlantClock(compress_since=NOW - LIMITS.min_on_s - offset)
    result = plant_min_on(clock, LIMITS, NOW)
    assert (not result.allowed) is active
    if active:
        assert result.scope == "plant"
        assert result.release_ts == clock.compress_since + LIMITS.min_on_s


def test_starts_are_recorded_stops_are_not():
    state = ControllerState()
    plant.record_transition(state, "z", NOW, True)
    plant.record_transition(state, "z", NOW + 900, False)
    assert state.zone("z").mode_changes == [NOW]
    assert state.zone("z").since == NOW + 900
    assert state.zone("z").on is False


def test_backward_clock_jump_waits_one_guard_from_detection():
    """A future-stamped clock never traps a zone beyond one guard length."""
    zone = make_zone("z", 26.0)
    state = warmed_state([zone])
    state.zone("z").since = NOW + 7200.0  # saved before the clock moved back
    settings = Settings(hvac_mode=MODE_COOL)
    decision = controller.tick(make_snapshot([zone], settings), state)
    assert state.zone("z").since == NOW
    assert decision.diag["blocked"]["z"] == {
        "guard": plant.GUARD_MIN_OFF,
        "release_ts": NOW + settings.min_off_min * 60.0,
        "scope": "zone",
    }
    later = NOW + settings.min_off_min * 60.0
    decision = controller.tick(make_snapshot([zone], settings, now=later), state)
    assert any(c.hvac_mode == MODE_COOL for c in decision.commands)


def test_blocked_start_is_explained_with_release():
    zone = make_zone("z", 26.0)
    state = warmed_state([zone])
    state.zone("z").since = NOW - 60.0
    settings = Settings(hvac_mode=MODE_COOL, min_off_min=30.0)
    decision = controller.tick(make_snapshot([zone], settings), state)
    assert decision.commands == []
    assert decision.diag["blocked"]["z"]["guard"] == plant.GUARD_MIN_OFF
    assert decision.diag["blocked"]["z"]["release_ts"] == NOW - 60.0 + 1800.0


def test_forced_off_bypasses_chatter():
    zone = make_zone("z", 25.0, is_on=True, head_state=STATE_COOLING, head_mode=MODE_COOL)
    state = warmed_state([zone])
    state.zone("z").since = NOW - 10.0
    decision = controller.tick(make_snapshot([zone], Settings(hvac_mode=MODE_OFF)), state)
    assert [c.hvac_mode for c in decision.commands] == [MODE_OFF]


# --- compression evidence ---------------------------------------------------


def test_authoritative_compression_flag_wins_over_raw_power():
    snap = make_snapshot([], compression_active=True, p_ac=0.0)
    assert plant.compression_evidence(snap) is True
    snap = make_snapshot([], compression_active=False, p_ac=900.0)
    assert plant.compression_evidence(snap) is False


def test_raw_fallback_uses_shared_threshold_at_equality():
    snap = make_snapshot([], p_ac=75.0, compression_floor_w=75.0)
    assert plant.compression_evidence(snap) is power.above_compression_floor(75.0, 75.0)


def test_missing_evidence_holds_run_clock():
    clock = PlantClock(compress_since=NOW - 300.0)
    assert observe_compression(clock, NOW, None) == clock
    assert observe_compression(PlantClock(), NOW, None) == PlantClock()


def test_debounced_end_of_compression():
    clock = observe_compression(PlantClock(NOW - 300.0), NOW, False)
    assert clock == PlantClock(NOW - 300.0, NOW)
    clock = observe_compression(clock, NOW + power.START_DEBOUNCE_S - 1, False)
    assert clock.compress_since == NOW - 300.0
    clock = observe_compression(clock, NOW + power.START_DEBOUNCE_S, False)
    assert clock == PlantClock()
