"""Auto arbitration contracts (plan A5, A6, M4): bounded reversal and exact integrals."""

import pytest

from custom_components.adaptive_comfort.core import comfort, controller, demand
from custom_components.adaptive_comfort.core.types import (
    MODE_AUTO,
    MODE_COOL,
    MODE_HEAT,
    MODE_OFF,
    PRESET_MANUAL,
    STATE_FAN_ONLY,
    STATE_HEATING,
    ControllerState,
    HeadSetting,
    Settings,
)
from tests.test_controller import NOW, make_snapshot, make_zone, warmed_state

SUSTAIN = comfort.OVERRIDE_SUSTAIN_S
# The override exists to escape a model election still inside its dwell.
LATCHED = NOW - 3600.0


def _bands(zones, lo=21.8, hi=23.2):
    return {z.zone_id: (lo, hi) for z in zones}


def _settled(mode, since=NOW - 24 * 3600.0):
    state = ControllerState()
    state.mode = mode
    state.mode_since = since
    state.mode_source = "model"
    return state


def _arbitrate(zones, state, now, **kw):
    snap = make_snapshot(zones, Settings(hvac_mode=MODE_AUTO), now=now, **kw)
    return comfort.dominant_mode(snap, state, _bands(zones))


# --- A5: the override timer is scoped to one zone and one direction ---------


def test_override_elapsed_time_never_transfers_between_zones():
    state = _settled(MODE_COOL, since=LATCHED)
    a_cold = make_zone("a", 19.0, True, free_float=[19.0] * 24)
    b_cold = make_zone("b", 19.0, True, free_float=[19.0] * 24)
    a_ok = make_zone("a", 22.5, True, free_float=[22.5] * 24)
    b_ok = make_zone("b", 22.5, True, free_float=[22.5] * 24)
    # Zone a triggers for 20 min, then zone b takes over for 20 min.
    for t in range(0, 1200, 60):
        decision = _arbitrate([a_cold, b_ok], state, NOW + t)
    for t in range(1200, 2400 + 60, 60):
        decision = _arbitrate([a_ok, b_cold], state, NOW + t)
    assert (decision.mode, decision.source) == (MODE_COOL, "dwell")
    assert (state.override_zone, state.override_since) == ("b", NOW + 1200)
    # b's own sustained excursion does reverse once it has lasted long enough.
    decision = _arbitrate([a_ok, b_cold], state, NOW + 1200 + SUSTAIN)
    assert (decision.mode, decision.source) == (MODE_HEAT, "override")


def test_override_respects_effective_occupancy():
    """Presence adaptation off: a vacant sensor reading is unknown, not vacant."""
    zone = make_zone("z", 19.0, False, free_float=[19.0] * 24)
    for adapt, expected in ((True, MODE_COOL), (False, MODE_HEAT)):
        state = _settled(MODE_COOL, since=LATCHED)
        snap_settings = Settings(hvac_mode=MODE_AUTO, zone_presence_adaptation=adapt)
        for t in (0.0, SUSTAIN):
            snap = make_snapshot([zone], snap_settings, now=NOW + t)
            decision = comfort.dominant_mode(snap, state, _bands([zone]))
        assert decision.mode == expected


def test_override_skipped_when_trigger_room_is_predicted_to_recover():
    """15 Dec: West hot in fan-only with a falling forecast must not elect cool."""
    state = _settled(MODE_HEAT)
    west = make_zone("W", 25.4, True, head_state=STATE_FAN_ONLY, free_float=[25.4] + [21.0] * 23)
    east = make_zone("E", 22.5, True, free_float=[22.5] * 24)
    for t in (0.0, SUSTAIN, 2 * SUSTAIN):
        decision = _arbitrate([west, east], state, NOW + t)
    assert decision.mode == MODE_HEAT
    assert decision.source != "override"


def test_override_vetoed_while_colder_sibling_needs_current_direction():
    state = _settled(MODE_HEAT, since=LATCHED)
    west = make_zone("W", 25.4, True, free_float=[25.4] * 24)
    east = make_zone(
        "E",
        21.0,
        True,
        is_on=True,
        head_mode=MODE_HEAT,
        head_state=STATE_HEATING,
        free_float=[21.0] * 24,
    )
    for t in (0.0, SUSTAIN):
        decision = _arbitrate([west, east], state, NOW + t)
    assert decision.mode == MODE_HEAT
    assert decision.source != "override"
    # The trigger keeps its elapsed time: once East is served, West reverses.
    east_ok = make_zone("E", 22.5, True, free_float=[22.5] * 24)
    decision = _arbitrate([west, east_ok], state, NOW + SUSTAIN + 60)
    assert (decision.mode, decision.source) == (MODE_COOL, "override")


def test_severe_excursion_keeps_escape_path_despite_needy_sibling():
    state = _settled(MODE_HEAT, since=LATCHED)
    s = Settings(hvac_mode=MODE_AUTO)
    _elo, ehi = comfort.house_envelope(s)
    west = make_zone("W", ehi + 0.5, True, free_float=[ehi + 0.5] * 24)
    east = make_zone("E", 21.0, True, free_float=[21.0] * 24)
    for t in (0.0, SUSTAIN):
        decision = _arbitrate([west, east], state, NOW + t)
    assert decision.mode == MODE_COOL
    assert decision.source == "override"


def test_actual_emergency_overrides_and_releases_without_dwell_latch():
    """A real sustained cold room reverses; recovery returns to the model at once."""
    state = _settled(MODE_COOL, since=LATCHED)
    cold = make_zone("z", 19.0, True, free_float=[19.0] * 24)
    for t in (0.0, SUSTAIN):
        decision = _arbitrate([cold], state, NOW + t)
    assert (decision.mode, decision.source) == (MODE_HEAT, "override")
    # Triggering room recovers in band; the model sees warm drift again.
    warm = make_zone("z", 22.9, True, free_float=[22.9] + [24.5] * 23)
    decision = _arbitrate([warm], state, NOW + SUSTAIN + 600)
    assert state.override_mode is None
    assert (decision.mode, decision.source) == (MODE_COOL, "model")


def test_real_cold_snap_in_summer_latch_reverses_to_heat():
    state = _settled(MODE_COOL, since=LATCHED)
    zones = [make_zone(z, 19.4, True, free_float=[19.4, 19.0] + [18.5] * 22) for z in "ab"]
    for t in (0.0, SUSTAIN):
        decision = _arbitrate(zones, state, NOW + t)
    assert decision.mode == MODE_HEAT


def test_override_ignores_manufactured_undershoot():
    """A room our own cooling made cold is not an emergency heat request."""
    state = _settled(MODE_COOL, since=LATCHED)
    state.zone("z").last_cool = NOW - 300.0
    cold = make_zone("z", 19.0, True, free_float=[19.0] * 24)
    for t in (0.0, SUSTAIN):
        decision = _arbitrate([cold], state, NOW + t)
    assert decision.mode != MODE_HEAT
    assert state.override_zone is None


@pytest.mark.parametrize("requested", [MODE_HEAT, MODE_COOL, MODE_OFF])
def test_leaving_auto_clears_stale_reversal_and_dwell(requested):
    zone = make_zone("z", 22.5, True)
    state = warmed_state([zone])
    state.mode = MODE_COOL
    state.mode_source = "override"
    state.override_mode = MODE_COOL
    state.override_zone = "z"
    state.override_since = NOW - 60.0
    controller.tick(make_snapshot([zone], Settings(hvac_mode=requested)), state)
    assert state.override_mode is None
    assert state.override_zone is None
    assert state.override_since == 0.0


def test_explicit_direction_then_auto_bypasses_stale_dwell():
    hot = make_zone("z", 25.0, True, free_float=[25.0] * 24)
    state = warmed_state([hot])
    controller.tick(make_snapshot([hot], Settings(hvac_mode=MODE_HEAT)), state)
    assert state.mode == MODE_HEAT
    decision = controller.tick(
        make_snapshot([hot], Settings(hvac_mode=MODE_AUTO), now=NOW + 60), state
    )
    assert decision.diag["mode"] == MODE_COOL


def test_model_dwell_still_holds_model_reversals():
    state = _settled(MODE_COOL, since=NOW - 3600.0)
    cold = make_zone("z", 21.5, True, free_float=[21.5] + [20.0] * 23)
    decision = _arbitrate([cold], state, NOW)
    assert (decision.mode, decision.source) == (MODE_COOL, "dwell")


def test_manual_suspends_override_bookkeeping():
    zone = make_zone("z", 19.0, True)
    state = warmed_state([zone])
    state.mode = MODE_COOL
    state.override_zone = "z"
    state.override_since = NOW - 600.0
    controller.tick(
        make_snapshot([zone], Settings(hvac_mode=MODE_AUTO, preset=PRESET_MANUAL)), state
    )
    assert state.override_since == 0.0
    assert state.mode == MODE_COOL


# --- A6: manufactured excursions are bounded and symmetric -----------------


def test_recent_heating_is_not_warm_demand():
    zone = make_zone("z", 24.0, free_float=[24.0] * 24)
    state = ControllerState()
    state.zone("z").last_heat = NOW - 600.0
    warm, _cold = comfort.demand_integrals([zone], _bands([zone]), state=state, now_ts=NOW)
    assert warm == 0.0
    state.zone("z").last_heat = NOW - comfort.MANUFACTURED_SKIP_S - 1
    warm, _cold = comfort.demand_integrals([zone], _bands([zone]), state=state, now_ts=NOW)
    assert warm > 0.0


def test_heating_clock_recorded_from_head_action():
    zone = make_zone("z", 21.0, is_on=True, head_mode=MODE_HEAT, head_state=STATE_HEATING)
    state = warmed_state([zone])
    controller.tick(make_snapshot([zone], Settings(hvac_mode=MODE_HEAT)), state)
    assert state.zone("z").last_heat == NOW


def test_heat_hold_leftover_is_manufactured_warmth():
    zone = make_zone("z", 24.0, head_mode=None)
    state = ControllerState()
    state.mode = MODE_HEAT
    state.zone("z").setting = HeadSetting(1.0)
    assert comfort.excursion_manufactured(zone, cold=False, state=state, now_ts=NOW)
    assert not comfort.excursion_manufactured(zone, cold=True, state=state, now_ts=NOW)


# --- M4: one interval integrator with exact endpoints -----------------------


def test_linear_ramp_integral_is_exact():
    ramp = [22.0 + 0.5 * h for h in range(24)]
    zone = make_zone("z", ramp[0], free_float=ramp)
    warm, cold = comfort.demand_integrals([zone], {"z": (21.0, 23.0)}, horizon_h=8)
    # integral over [2, 8] of (0.5 h - 1) dh = 9 K·h over [now, now + 8 h].
    assert warm == pytest.approx(9.0)
    assert cold == 0.0


def test_constant_equilibrium_integral_is_horizon_times_offset():
    zone = make_zone("z", 24.0, free_float=[24.0] * 24)
    warm, _cold = comfort.demand_integrals([zone], {"z": (21.0, 23.0)}, horizon_h=8)
    assert warm == pytest.approx(8.0)


def test_band_excursion_crossing_inside_interval():
    path = [22.0, 24.0]
    excursion = comfort.band_excursion(path, 21.0, 23.0, horizon_h=1.0)
    # Above 23 only for the last half hour: triangle 0.5 h * 1 K / 2.
    assert excursion.warm_kh == pytest.approx(0.25)
    assert excursion.peak_warm_k == pytest.approx(1.0)
    assert excursion.first_breach_h == pytest.approx(0.5)


def test_band_excursion_fractional_horizon_endpoint():
    excursion = comfort.band_excursion([24.0, 24.0, 24.0], 21.0, 23.0, horizon_h=1.5)
    assert excursion.warm_kh == pytest.approx(1.5)


def test_band_excursion_time_outside_is_exact():
    excursion = comfort.band_excursion([22.0, 24.0, 24.0], 21.0, 23.0, horizon_h=1.5)
    assert excursion.warm_h == pytest.approx(1.0)  # 23 crossed at 0.5 h
    assert excursion.cold_h == 0.0


# --- M1: breach and peak on the same bounded horizon --------------------------


@pytest.mark.parametrize("mode", [MODE_COOL, MODE_HEAT])
def test_remote_peak_with_tiny_near_term_breach_does_not_start(mode):
    """A 0.02 K nick within the run horizon, 2 K only hours later (heat/cool mirrored)."""
    lo, hi = 21.0, 23.0
    sign = 1.0 if mode == MODE_COOL else -1.0
    edge = hi if mode == MODE_COOL else lo
    path = [edge - sign * 0.3, edge + sign * 0.02] + [edge + sign * 2.0] * 10
    zone = make_zone("z", path[0], free_float=path)
    assert not demand._prediction_justifies_run(zone, lo, hi, mode, 20.0)
    # The same peak inside the horizon does justify the run.
    near = make_zone("z", path[0], free_float=[path[0], edge + sign * 2.0, *path[2:]])
    assert demand._prediction_justifies_run(near, lo, hi, mode, 20.0)


@pytest.mark.parametrize("mode", [MODE_COOL, MODE_HEAT])
def test_handoff_duration_integrates_inside_the_run_horizon(mode):
    lo, hi = 21.0, 23.0
    sign = 1.0 if mode == MODE_COOL else -1.0
    edge = hi if mode == MODE_COOL else lo
    # Crosses the edge at 0.5 h and stays out; only hours far beyond count no more.
    zone = make_zone(
        "z", edge - sign * 0.5, free_float=[edge - sign * 0.5] + [edge + sign * 0.5] * 11
    )
    assert demand._predicted_oob_s(zone, lo, hi, mode, 1.0) == pytest.approx(1800.0)
    untrusted = make_zone("z", zone.temp, free_float=zone.free_float, free_float_trusted=False)
    assert demand._predicted_oob_s(untrusted, lo, hi, mode, 1.0) == 0.0
