from dataclasses import replace

import pytest

from custom_components.adaptive_comfort.core import (
    controller,
    head_depth,
    need,
    night,
)
from custom_components.adaptive_comfort.core.types import (
    MODE_AUTO,
    MODE_COOL,
    MODE_HEAT,
    MODE_OFF,
    ControllerState,
    HeadSetting,
    HouseSnapshot,
    Settings,
    ZoneSnapshot,
)

NOW = 1_000_000.0


def make_zone(zone_id, temp, occupied=None, free_float=None, free_float_trusted=True, **kw):
    if free_float is None:
        free_float = [temp] * 24
    return ZoneSnapshot(
        zone_id=zone_id,
        name=zone_id,
        n_rooms=1,
        temp=temp,
        occupied=occupied,
        free_float=tuple(free_float),
        free_float_trusted=free_float_trusted,
        **kw,
    )


def make_snapshot(zones, settings=None, now=NOW, local_hour=12.0, **kw):
    return HouseSnapshot(
        now_ts=now,
        local_hour=local_hour,
        settings=settings or Settings(hvac_mode=MODE_AUTO),
        zones=zones,
        **kw,
    )


def warmed_state(zones, now=NOW):
    """State whose min-off timers have long expired."""
    state = ControllerState()
    for zone in zones:
        state.zone(zone.zone_id).since = now - 7200.0
        state.zone(zone.zone_id).on = zone.is_on
    state.mode_since = now - 24 * 3600.0
    return state


def test_hot_zone_gets_cooled():
    zone = make_zone("bed", 25.0)
    snap = make_snapshot([zone])
    state = warmed_state([zone])
    decision = controller.tick(snap, state)
    commands = {c.zone_id: c for c in decision.commands}
    assert commands["bed"].hvac_mode == MODE_COOL
    assert commands["bed"].setpoint == 22.5  # the middle of its band
    assert decision.diag["want"]["bed"] == "demand"


def test_away_demand_holds_near_band_edge():
    from custom_components.adaptive_comfort.core import comfort
    from custom_components.adaptive_comfort.core.types import PRESET_AWAY

    settings = Settings(hvac_mode=MODE_COOL, target=22.5, preset=PRESET_AWAY, weather_band_k=0.0)
    # Far above away band so still in demand.
    zone = make_zone("bed", 30.0)
    snap = make_snapshot([zone], settings, house_occupied=False)
    state = warmed_state([zone])
    decision = controller.tick(snap, state)
    cmd = {c.zone_id: c for c in decision.commands}["bed"]
    center = comfort.band_center(settings, None)
    _lo, hi = comfort.zone_band(settings, center, True, False)
    assert abs(cmd.setpoint - (hi - comfort.BAND_HOLD_MARGIN_K)) < 0.26  # quantized


def test_manual_emits_no_commands_but_keeps_want():
    from custom_components.adaptive_comfort.core.types import PRESET_MANUAL

    settings = Settings(hvac_mode=MODE_AUTO, preset=PRESET_MANUAL)
    zone = make_zone("bed", 26.0, is_on=True)
    snap = make_snapshot([zone], settings)
    state = warmed_state([zone])
    state.mode = MODE_COOL
    state.zone("bed").setting = HeadSetting(1.0)
    decision = controller.tick(snap, state)
    assert decision.commands == []
    assert decision.diag["want"]["bed"] == "demand"
    assert state.zone("bed").setting is None


def test_manual_with_hvac_off_still_force_stops():
    from custom_components.adaptive_comfort.core.types import PRESET_MANUAL

    settings = Settings(hvac_mode=MODE_OFF, preset=PRESET_MANUAL)
    zone = make_zone("bed", 26.0, is_on=True)
    snap = make_snapshot([zone], settings)
    state = warmed_state([zone])
    decision = controller.tick(snap, state)
    assert any(c.hvac_mode == MODE_OFF for c in decision.commands)


def test_manual_does_not_shed():
    """Manual is full hands-off — including contracted-power shedding."""
    from custom_components.adaptive_comfort.core.types import PRESET_MANUAL

    settings = Settings(hvac_mode=MODE_AUTO, preset=PRESET_MANUAL, shedding_enabled=True)
    zone = make_zone("bed", 26.0, is_on=True, draw_w=1200.0)
    snap = make_snapshot([zone], settings, p_demand=3400.0, shed_urgent=True)
    state = warmed_state([zone])
    state.zone("bed").on = True
    decision = controller.tick(snap, state)
    assert decision.commands == []
    assert state.shed == {}


def test_disabling_shedding_reports_inactive_on_the_same_tick():
    settings = Settings(hvac_mode=MODE_AUTO, shedding_enabled=False)
    zone = make_zone("bed", 26.0, is_on=True, draw_w=1200.0)
    state = warmed_state([zone])
    state.zone("bed").on = True
    state.shed["bed"] = NOW - 10.0
    decision = controller.tick(make_snapshot([zone], settings, p_demand=2000.0), state)
    assert state.shed == {}
    assert decision.diag["shedding_active"] is False


def test_manual_clears_latched_shed_and_fan_keeps_coil_clock():
    from custom_components.adaptive_comfort.core.types import PRESET_MANUAL, STATE_COOLING

    settings = Settings(hvac_mode=MODE_AUTO, preset=PRESET_MANUAL, shedding_enabled=True)
    zone = make_zone("bed", 26.0, is_on=True, head_state=STATE_COOLING)
    snap = make_snapshot([zone], settings, p_demand=2000.0)
    state = warmed_state([zone])
    state.shed["bed"] = NOW - 10.0
    state.zone("bed").fan_since = NOW - 60.0
    state.last_shed_action = NOW - 5.0
    decision = controller.tick(snap, state)
    assert decision.commands == []
    assert state.shed == {}
    assert state.zone("bed").fan_since is None
    assert state.zone("bed").last_cool == NOW


def test_manual_does_not_flip_mode_on_cooling_overshoot():
    """Manual pulldown below the band must not latch heat into MODE_DWELL_S."""
    from custom_components.adaptive_comfort.core.types import PRESET_MANUAL, STATE_COOLING

    settings = Settings(hvac_mode=MODE_AUTO, preset=PRESET_MANUAL)
    zone = make_zone(
        "bed",
        19.5,
        occupied=True,
        is_on=True,
        head_mode=MODE_COOL,
        head_state=STATE_COOLING,
    )
    snap = make_snapshot([zone], settings, t_rm=23.5)
    state = warmed_state([zone])
    state.mode = MODE_COOL
    decision = controller.tick(snap, state)
    assert decision.commands == []
    assert state.mode == MODE_COOL
    assert decision.diag.get("mode_source") == "manual"


def test_only_rooms_that_need_it_run():
    """The fewest heads that keep the rooms comfortable, whoever is home."""
    hot = make_zone("hot", 25.0)
    ok = make_zone("ok", 22.6)
    empty = make_zone("empty", 22.6, occupied=False)
    state = warmed_state([hot, ok, empty])
    decision = controller.tick(make_snapshot([hot, ok, empty]), state)
    assert {c.zone_id for c in decision.commands} == {"hot"}


def test_quiet_night_ignored_during_day():
    settings = Settings(hvac_mode=MODE_COOL, zone_night_noise={"bed": "quieter"})
    bed = make_zone("bed", 22.8, occupied=True)
    east = make_zone("east", 22.6, occupied=False)
    snap = make_snapshot([bed, east], settings, local_hour=14.0)
    state = warmed_state([bed, east])
    decision = controller.tick(snap, state)
    by_zone = {c.zone_id: c for c in decision.commands}
    assert "east" not in by_zone
    assert "bed" not in by_zone


def test_quiet_night_banks_conditioning_hold_edge_before_night():
    settings = Settings(hvac_mode=MODE_COOL, zone_night_noise={"bed": "quieter"})
    bed = make_zone("bed", 22.8, occupied=True)
    east = make_zone("east", 22.6, occupied=False)
    snap = make_snapshot([bed, east], settings, local_hour=20.5)
    state = warmed_state([bed, east])
    # Only a request at the reading carries a room setpoint; a gentler one failed here.
    state.zone("bed").start_depths = {MODE_COOL: (0.0, snap.now_ts)}
    decision = controller.tick(snap, state)
    by_zone = {c.zone_id: c for c in decision.commands}
    assert by_zone["bed"].hvac_mode == MODE_COOL
    assert by_zone["bed"].setpoint is not None
    assert by_zone["bed"].setpoint < 22.5
    assert decision.diag["why"]["bed"] == "bank"


@pytest.mark.parametrize(
    ("option", "runs"), [("normal", True), ("quieter", True), ("silent", False)]
)
def test_night_noise_when_the_room_leaves_even_its_quiet_band(option, runs):
    """Quieter still protects the room; Silent never runs its heads, whatever it needs."""
    settings = Settings(hvac_mode=MODE_COOL, zone_night_noise={"bed": option})
    zones = [make_zone("bed", 26.0, occupied=True), make_zone("east", 22.6, occupied=True)]
    state = warmed_state(zones)
    decision = controller.tick(make_snapshot(zones, settings, local_hour=23.0), state)
    assert ("bed" in {c.zone_id for c in decision.commands}) is runs
    assert decision.diag["why"]["bed"] == ("need" if runs else "silent")
    day = controller.tick(make_snapshot(zones, settings, local_hour=12.0), warmed_state(zones))
    assert "bed" in {c.zone_id for c in day.commands}


def test_a_silent_room_does_not_choose_the_house_mode():
    zones = [make_zone("bed", 27.0, occupied=True), make_zone("east", 19.5, occupied=True)]
    for option, mode in (("normal", MODE_COOL), ("silent", MODE_HEAT)):
        settings = Settings(hvac_mode=MODE_AUTO, zone_night_noise={"bed": option})
        state = warmed_state(zones)
        controller.tick(make_snapshot(zones, settings, local_hour=23.0, t_rm=15.0), state)
        assert state.mode == mode


def test_quiet_night_solo_zone_still_runs():
    settings = Settings(hvac_mode=MODE_AUTO, zone_night_noise={"bed": "quieter"})
    bed = make_zone("bed", 25.0, occupied=True)
    snap = make_snapshot([bed], settings, local_hour=23.0)
    state = warmed_state([bed])
    decision = controller.tick(snap, state)
    by_zone = {c.zone_id: c for c in decision.commands}
    assert by_zone["bed"].hvac_mode == MODE_COOL


def test_quiet_night_widens_sleeper_band_only():
    settings = Settings(
        hvac_mode=MODE_COOL, zone_night_noise={"bed": "quieter"}, weather_band_k=0.0
    )
    bed = make_zone("bed", 22.8, occupied=True)
    east = make_zone("east", 22.6, occupied=True)
    snap = make_snapshot([bed, east], settings, local_hour=23.0)
    state = warmed_state([bed, east])
    decision = controller.tick(snap, state)
    blo, bhi = decision.diag["bands"]["bed"]
    elo, ehi = decision.diag["bands"]["east"]
    extra = night.QUIETER_WIDEN_K
    assert abs(bhi - (ehi + extra)) < 1e-9
    assert abs(blo - (elo - extra)) < 1e-9


def test_quiet_night_band_unchanged_by_day_and_bank():
    settings = Settings(
        hvac_mode=MODE_COOL, zone_night_noise={"bed": "quieter"}, weather_band_k=0.0
    )
    bed = make_zone("bed", 22.8, occupied=True)
    east = make_zone("east", 22.6, occupied=True)
    for hour in (14.0, 20.5):
        snap = make_snapshot([bed, east], settings, local_hour=hour)
        state = warmed_state([bed, east])
        decision = controller.tick(snap, state)
        blo, bhi = decision.diag["bands"]["bed"]
        elo, ehi = decision.diag["bands"]["east"]
        assert abs(blo - elo) < 1e-9
        assert abs(bhi - ehi) < 1e-9


def test_quiet_night_nick_inside_widened_band_is_not_oob():
    """23.4 is past tight hi 23.2 but inside quiet hi 23.7 — not OOB demand."""
    settings = Settings(
        hvac_mode=MODE_COOL, zone_night_noise={"bed": "quieter"}, weather_band_k=0.0
    )
    bed = make_zone("bed", 23.4, occupied=True, free_float=[23.4] * 24)
    east = make_zone("east", 22.6, occupied=True)
    snap = make_snapshot([bed, east], settings, local_hour=23.0)
    state = warmed_state([bed, east])
    decision = controller.tick(snap, state)
    _lo, hi = decision.diag["bands"]["bed"]
    assert hi >= 23.4
    assert "bed" not in decision.diag.get("demand", [])


def test_min_off_blocks_restart():
    zone = make_zone("bed", 25.0)
    snap = make_snapshot([zone])
    state = ControllerState()
    state.zone("bed").on = False
    state.zone("bed").since = NOW - 120.0  # turned off 2 min ago, min_off=10
    decision = controller.tick(snap, state)
    assert not any(c.zone_id == "bed" and c.hvac_mode == MODE_COOL for c in decision.commands)


def test_plant_min_on_outlasts_a_satisfied_room():
    # Satisfied zone would turn off, but plant compression still owes min_on → park.
    zone = make_zone(
        "bed",
        22.5,
        is_on=True,
        head_state="cooling",
        free_float=[22.5] * 24,
        standing_load_w=80.0,
    )
    settings = Settings(
        weather_band_k=0.0,
        hvac_mode=MODE_COOL,
        min_on_min=20.0,
        park_learning=True,
        multisplit=True,
    )
    snap = make_snapshot([zone], settings, p_ac=400.0, compression_floor_w=75.0)
    state = ControllerState()
    state.zone("bed").on = True
    state.zone("bed").since = NOW - 300.0  # zone chatter cleared; plant min_on has not
    state.plant_compress_since = NOW - 300.0
    decision = controller.tick(snap, state)
    assert not any(c.hvac_mode == MODE_OFF for c in decision.commands)
    # After plant min_on elapses, hard off is allowed.
    state = decision.state
    state.zone("bed").last_cmd = 0.0
    state.plant_compress_since = NOW - 1300.0
    cold = replace(zone, temp=21.9)  # a cycling run ends near its far edge
    snap2 = make_snapshot([cold], settings, p_ac=40.0, compression_floor_w=75.0)
    decision = controller.tick(snap2, state)
    assert any(c.hvac_mode == MODE_OFF for c in decision.commands)


def test_prediction_cost_test_ignores_far_small_breach():
    # Room well inside band; free-float barely grazes hi at hour 6 — not worth a run.
    zone = make_zone(
        "bed",
        22.5,
        free_float=[22.5, 22.6, 22.7, 22.8, 22.9, 23.0, 23.35] + [23.0] * 17,
    )
    settings = Settings(hvac_mode=MODE_COOL, min_on_min=20.0)
    # band hi ≈ 23.2 with defaults; peak breach at h=6 is ~0.15 < PREDICT_MARGIN after hi
    snap = make_snapshot([zone], settings)
    state = warmed_state([zone])
    decision = controller.tick(snap, state)
    assert decision.diag["want"]["bed"] == "off"


def test_ordinary_start_waits_when_breach_is_still_24_minutes_away():
    zone = make_zone(
        "bed",
        23.0,
        free_float=[23.0, 23.5, 24.0] + [24.2] * 21,
    )
    settings = Settings(hvac_mode=MODE_COOL, min_on_min=20.0)
    snap = make_snapshot([zone], settings)
    state = warmed_state([zone])
    decision = controller.tick(snap, state)
    assert decision.diag["want"]["bed"] == "off"


def test_plant_handoff_requires_half_min_on_predicted_need():
    zone = make_zone("bed", 22.5, free_float=[22.5] * 24)
    settings = Settings(hvac_mode=MODE_COOL, min_on_min=20.0)
    snap = make_snapshot([zone], settings, p_ac=400.0, compression_floor_w=75.0)
    state = warmed_state([zone])
    state.plant_compress_since = NOW - 60.0
    decision = controller.tick(snap, state)
    assert "plant_handoff" not in decision.diag
    assert decision.diag["want"]["bed"] == "off"


def test_forced_off_ignores_min_on():
    zone = make_zone("bed", 25.0, is_on=True)
    settings = Settings(hvac_mode=MODE_OFF)
    snap = make_snapshot([zone], settings)
    state = ControllerState()
    state.zone("bed").on = True
    state.zone("bed").since = NOW - 60.0
    decision = controller.tick(snap, state)
    assert any(c.zone_id == "bed" and c.hvac_mode == MODE_OFF for c in decision.commands)


def test_shedding_prefers_unoccupied_and_overrides_min_on():
    living = make_zone("living", 26.0, occupied=True, is_on=True)
    guest = make_zone("guest", 24.0, occupied=False, is_on=True)
    settings = Settings(hvac_mode=MODE_COOL)
    snap = make_snapshot(
        [living, guest],
        settings,
        p_demand=3400.0,
        p_grid=3400.0,
        p_grid_over_since=30.0,
    )
    state = warmed_state([living, guest])
    state.zone("living").on = state.zone("guest").on = True
    state.zone("living").since = state.zone("guest").since = NOW - 60.0  # both just started
    decision = controller.tick(snap, state)
    off = [c.zone_id for c in decision.commands if c.hvac_mode == MODE_OFF]
    assert off == ["guest"]
    assert "guest" in state.shed


def test_urgent_shedding_drops_all_active_zones():
    living = make_zone("living", 26.0, occupied=True, is_on=True)
    guest = make_zone("guest", 24.0, occupied=False, is_on=True)
    settings = Settings(hvac_mode=MODE_COOL)
    snap = make_snapshot(
        [living, guest],
        settings,
        p_demand=3350.0,
        p_grid=600.0,
        shed_urgent=True,
    )
    state = warmed_state([living, guest])
    state.zone("living").on = state.zone("guest").on = True
    decision = controller.tick(snap, state)
    off = {c.zone_id for c in decision.commands if c.hvac_mode == MODE_OFF}
    assert off == {"living", "guest"}
    assert set(state.shed) == {"living", "guest"}


def test_shed_restores_with_headroom():
    zone = make_zone("bed", 25.0, draw_w=700.0)
    snap = make_snapshot([zone], Settings(hvac_mode=MODE_COOL), p_demand=1200.0, p_grid=1200.0)
    state = warmed_state([zone])
    state.shed["bed"] = NOW - 600.0
    decision = controller.tick(snap, state)
    assert "bed" not in state.shed
    by_zone = {c.zone_id: c for c in decision.commands}
    assert by_zone["bed"].hvac_mode == MODE_COOL


def test_no_restore_without_headroom():
    zone = make_zone("bed", 25.0, draw_w=700.0)
    snap = make_snapshot([zone], Settings(hvac_mode=MODE_COOL), p_demand=3000.0, p_grid=3000.0)
    state = warmed_state([zone])
    state.shed["bed"] = NOW - 600.0
    controller.tick(snap, state)
    assert "bed" in state.shed


def test_disabled_zone_ignored():
    settings = Settings(hvac_mode=MODE_AUTO, zone_enabled={"bed": False})
    zone = make_zone("bed", 26.0)
    snap = make_snapshot([zone], settings)
    state = warmed_state([zone])
    decision = controller.tick(snap, state)
    assert decision.commands == []


def test_quantize_setpoint():
    assert head_depth.quantize_setpoint(22.4) == 22.5
    assert head_depth.quantize_setpoint(22.24) == 22.0
    assert head_depth.quantize_setpoint(35.0) == 30.0
    assert head_depth.quantize_setpoint(10.0) == 16.0


def test_heating_demand_in_winter():
    from custom_components.adaptive_comfort.core import comfort

    zone = make_zone("bed", 19.0, free_float=[19.0 - 0.05 * h for h in range(24)])
    settings = Settings(hvac_mode=MODE_AUTO)
    snap = make_snapshot([zone], settings, t_rm=11.0)
    state = warmed_state([zone])
    decision = controller.tick(snap, state)
    by_zone = {c.zone_id: c for c in decision.commands}
    assert by_zone["bed"].hvac_mode == MODE_HEAT
    center = comfort.band_center(settings, 11.0)
    assert by_zone["bed"].setpoint == head_depth.quantize_setpoint(center)


def test_mixing_free_ride_in_band_hold():
    # Rider on the cool side of the band but prediction-demanding: hold-cover
    # is enough to free-ride (no pull-down needed yet).
    lead = make_zone("east", 22.5, is_on=True, standing_load_w=100.0)
    rider = make_zone(
        "west",
        23.15,
        is_on=False,
        standing_load_w=40.0,
        mixing_gain_w=-80.0,
        free_float=[23.15, 23.6, 24.0] + [24.2] * 21,
    )
    settings = Settings(band_k=0.7, weather_band_k=0.0, hvac_mode=MODE_COOL)
    snap = make_snapshot([lead, rider], settings)
    state = warmed_state([lead, rider])
    state.zone("east").since = NOW - 3600.0
    state.zone("east").on = True
    decision = controller.tick(snap, state)
    assert decision.diag["why"]["west"] == "covered"


def test_mixing_free_ride_oob_needs_pull_down():
    # OOB with flat free-float: hold-cover alone must NOT skip — room stays hot.
    lead = make_zone("east", 23.5, is_on=True, standing_load_w=100.0)
    rider = make_zone(
        "west",
        24.0,
        is_on=False,
        standing_load_w=40.0,
        mixing_gain_w=-80.0,
        free_float=[24.0] * 24,
    )
    settings = Settings(hvac_mode=MODE_COOL)
    snap = make_snapshot([lead, rider], settings)
    state = warmed_state([lead, rider])
    # Sibling on for hours — transport grace expired.
    state.zone("east").since = NOW - 3600.0
    state.zone("east").on = True
    decision = controller.tick(snap, state)
    assert decision.diag["want"]["west"] == "demand"


def test_mixing_free_ride_oob_when_float_enters_band():
    # OOB now, but free-float enters band within the fixed deadline → skip.
    lead = make_zone("east", 22.5, is_on=True, standing_load_w=100.0)
    rider = make_zone(
        "west",
        24.0,
        is_on=False,
        standing_load_w=40.0,
        mixing_gain_w=-80.0,
        free_float=[24.0, 22.4] + [22.2] * 22,
    )
    settings = Settings(hvac_mode=MODE_COOL)
    snap = make_snapshot([lead, rider], settings)
    state = warmed_state([lead, rider])
    state.zone("east").since = NOW - 3600.0
    state.zone("east").on = True
    decision = controller.tick(snap, state)
    assert decision.diag["why"]["west"] == "covered"


def test_mixing_free_ride_transport_grace():
    # OOB, flat free-float, but sibling just started → wait for air to arrive.
    lead = make_zone("east", 23.5, is_on=True, standing_load_w=100.0)
    rider = make_zone(
        "west",
        24.0,
        is_on=False,
        standing_load_w=40.0,
        mixing_gain_w=-80.0,
        free_float=[24.0] * 24,
    )
    settings = Settings(hvac_mode=MODE_COOL)
    snap = make_snapshot([lead, rider], settings)
    state = warmed_state([lead, rider])
    state.zone("east").on = True
    state.zone("east").since = NOW - 60.0  # inside FREE_RIDE_TRANSPORT_GRACE_S
    decision = controller.tick(snap, state)
    assert decision.diag["why"]["west"] == "covered"


def test_prefer_continuous_keeps_the_last_satisfied_head_running():
    zone = make_zone("east", 22.5, is_on=True, head_state="cooling", standing_load_w=80.0)
    settings = Settings(hvac_mode=MODE_COOL, prefer_continuous=True)
    state = warmed_state([zone])
    decision = controller.tick(make_snapshot([zone], settings), state)
    assert decision.diag["want"]["east"] == "demand"
    assert decision.diag["why"]["east"] == "run_on"
    assert not any(c.hvac_mode == MODE_OFF for c in decision.commands)


def test_a_satisfied_head_hands_over_once_another_room_runs():
    west = make_zone("west", 21.8, is_on=True, head_state="cooling")
    east = make_zone("east", 25.0, is_on=True, head_state="cooling")
    settings = Settings(weather_band_k=0.0, hvac_mode=MODE_COOL, prefer_continuous=True)
    state = warmed_state([west, east])
    decision = controller.tick(make_snapshot([west, east], settings), state)
    assert decision.diag["why"] == {"west": "handed_over", "east": "need"}
    assert [c.zone_id for c in decision.commands if c.hvac_mode == MODE_OFF] == ["west"]
    # Not before the other head is confirmed running.
    east = make_zone("east", 25.0)
    state = warmed_state([west, east])
    decision = controller.tick(make_snapshot([west, east], settings), state)
    assert "west" not in {c.zone_id for c in decision.commands if c.hvac_mode == MODE_OFF}


def test_plant_compress_debounce_survives_brief_dip():
    from custom_components.adaptive_comfort.core import power

    zone = make_zone("bed", 22.5, is_on=True, head_state="cooling", free_float=[22.5] * 24)
    settings = Settings(hvac_mode=MODE_COOL, min_on_min=20.0, park_learning=True, multisplit=True)
    state = warmed_state([zone])
    state.zone("bed").on = True
    state.plant_compress_since = NOW - 300.0
    # One tick below the floor must not clear the run clock.
    snap = make_snapshot([zone], settings, p_ac=40.0, compression_floor_w=75.0)
    decision = controller.tick(snap, state)
    assert decision.state.plant_compress_since == NOW - 300.0
    assert decision.state.plant_below_since == NOW
    # Still below after debounce → clear.
    snap2 = make_snapshot(
        [zone],
        settings,
        now=NOW + power.START_DEBOUNCE_S + 1,
        p_ac=40.0,
        compression_floor_w=75.0,
    )
    decision = controller.tick(snap2, decision.state)
    assert decision.state.plant_compress_since == 0.0


def test_two_in_band_heads_keep_running_until_one_has_enough():
    hot = make_zone(
        "hot",
        22.6,
        is_on=True,
        head_state="cooling",
        free_float=[22.6] * 24,
    )
    ok = make_zone(
        "ok",
        22.0,
        is_on=True,
        head_state="cooling",
        free_float=[22.0] * 24,
    )
    settings = Settings(hvac_mode=MODE_COOL, park_learning=True, multisplit=True)
    snap = make_snapshot([hot, ok], settings)
    state = warmed_state([hot, ok])
    state.zone("hot").on = True
    state.zone("ok").on = True
    decision = controller.tick(snap, state)
    assert not any(c.hvac_mode == MODE_OFF for c in decision.commands)


def test_eco_waits_until_every_zone_needs_burst():
    from custom_components.adaptive_comfort.core.types import PRESET_ECO

    settings = Settings(
        hvac_mode=MODE_COOL,
        preset=PRESET_ECO,
        zone_night_noise={"west": "quieter"},
    )
    west = make_zone("west", 25.0, occupied=True)
    east = make_zone("east", 22.6, occupied=True)
    snap = make_snapshot([west, east], settings, local_hour=23.0)
    state = warmed_state([west, east])
    decision = controller.tick(snap, state)
    assert decision.diag.get("energy_wait") is True
    assert not any(c.hvac_mode == MODE_COOL for c in decision.commands)


def test_eco_runs_full_pack_including_quiet_night():
    from custom_components.adaptive_comfort.core.types import PRESET_ECO

    settings = Settings(
        hvac_mode=MODE_COOL,
        preset=PRESET_ECO,
        zone_night_noise={"west": "quieter"},
    )
    west = make_zone("west", 25.0, occupied=True)
    east = make_zone("east", 25.0, occupied=True)
    snap = make_snapshot([west, east], settings, local_hour=23.0)
    state = warmed_state([west, east])
    decision = controller.tick(snap, state)
    by_zone = {c.zone_id: c for c in decision.commands}
    assert not decision.diag.get("energy_wait")
    assert by_zone["west"].hvac_mode == MODE_COOL
    assert by_zone["east"].hvac_mode == MODE_COOL
    assert decision.diag["want"]["west"] == "demand"
    assert decision.diag["want"]["east"] == "demand"


def test_eco_override_starts_immediately():
    from custom_components.adaptive_comfort.core.types import PRESET_ECO

    settings = Settings(hvac_mode=MODE_COOL, preset=PRESET_ECO)
    # Eco hi ≈ 24.7; OVERRIDE_DELTA_K = 2 → start at > 26.7.
    west = make_zone("west", 27.0, occupied=True)
    east = make_zone("east", 22.6, occupied=True)
    snap = make_snapshot([west, east], settings)
    state = warmed_state([west, east])
    decision = controller.tick(snap, state)
    by_zone = {c.zone_id: c for c in decision.commands}
    assert not decision.diag.get("energy_wait")
    assert by_zone["west"].hvac_mode == MODE_COOL
    assert "east" not in by_zone or by_zone["east"].hvac_mode == MODE_OFF


def test_eco_mid_burst_does_not_kill_remaining_demand():
    from custom_components.adaptive_comfort.core.types import PRESET_ECO

    settings = Settings(
        hvac_mode=MODE_COOL,
        preset=PRESET_ECO,
        park_learning=True,
        multisplit=True,
    )
    west = make_zone("west", 25.0, occupied=True, is_on=True, head_state="cooling")
    east = make_zone("east", 22.6, occupied=True, is_on=True, head_state="cooling")
    snap = make_snapshot([west, east], settings)
    state = warmed_state([west, east])
    state.zone("west").on = True
    state.zone("east").on = True
    decision = controller.tick(snap, state)
    assert not decision.diag.get("energy_wait")
    assert decision.diag["want"]["west"] == "demand"
    assert not any(c.zone_id == "west" and c.hvac_mode == MODE_OFF for c in decision.commands)
    assert not any(c.zone_id == "east" and c.hvac_mode == MODE_OFF for c in decision.commands)


def test_away_waits_until_every_zone_needs_burst():
    from custom_components.adaptive_comfort.core.types import PRESET_AWAY

    settings = Settings(hvac_mode=MODE_COOL, preset=PRESET_AWAY)
    west = make_zone("west", 27.0, occupied=True)
    east = make_zone("east", 22.6, occupied=True)
    snap = make_snapshot([west, east], settings, house_occupied=False)
    state = warmed_state([west, east])
    decision = controller.tick(snap, state)
    assert decision.diag.get("energy_wait") is True
    assert not any(c.hvac_mode == MODE_COOL for c in decision.commands)


def wants(zone, band, min_on_min, cop_timing="none"):
    room = need.Need.of(zone, band, sum(band) / 2, MODE_COOL)
    return need.wants_run(zone, room, band, min_on_min, 480.0 / 3600.0, cop_timing)


def test_present_breach_is_demand_whatever_the_forecast():
    """A run's worth is the planner's call; the conservative policy starts."""
    recovering = make_zone("east", 24.49, free_float=[24.49, 24.10, 23.90] + [23.80] * 21)
    assert wants(recovering, (23.01, 24.21), 30.0) == "need"
    assert wants(make_zone("bed", 25.0), (21.8, 23.2), 20.0) == "need"


def test_in_band_advance_fires_on_a_trusted_forecast():
    zone_in = make_zone("z1", 23.2, free_float=(23.2, 23.5, 24.5, 25.0) + (25.0,) * 20)
    assert wants(zone_in, (22.5, 23.9), 20.0, "advance") == "forecast"
    untrusted = make_zone("z1", 23.2, free_float=zone_in.free_float, free_float_trusted=False)
    assert wants(untrusted, (22.5, 23.9), 20.0, "advance") is None


def test_eco_quiet_night_does_not_condition_hold():
    """Eco/Away/Boost skip quiet-night; Eco must not bank the cold edge."""
    from custom_components.adaptive_comfort.core.types import (
        PRESET_AWAY,
        PRESET_ECO,
        PRESET_NONE,
    )

    eco = Settings(
        hvac_mode=MODE_COOL,
        preset=PRESET_ECO,
        zone_night_noise={"bed": "quieter"},
        weather_band_k=0.0,
    )
    away = Settings(
        hvac_mode=MODE_COOL,
        preset=PRESET_AWAY,
        zone_night_noise={"bed": "quieter"},
        weather_band_k=0.0,
    )
    none = Settings(
        hvac_mode=MODE_COOL,
        preset=PRESET_NONE,
        zone_night_noise={"bed": "quieter"},
        weather_band_k=0.0,
    )
    bed = make_zone("bed", 22.8, occupied=True)
    east = make_zone("east", 22.6, occupied=False)
    eco_d = controller.tick(
        make_snapshot([bed, east], eco, local_hour=20.5), warmed_state([bed, east])
    )
    away_d = controller.tick(
        make_snapshot([bed, east], away, local_hour=20.5), warmed_state([bed, east])
    )
    none_d = controller.tick(
        make_snapshot([bed, east], none, local_hour=20.5), warmed_state([bed, east])
    )
    assert none_d.diag["why"]["bed"] == "bank"
    assert eco_d.diag["why"]["bed"] == away_d.diag["why"]["bed"] == "off"


def test_shed_sole_demand_does_not_recruit_helpers():
    """A latched-shed demand zone must not keep recruiting in-band helpers."""
    hot = make_zone("hot", 25.0, occupied=True, draw_w=700.0)
    ok = make_zone("ok", 22.6, occupied=True)
    settings = Settings(hvac_mode=MODE_COOL, coordination=True)
    snap = make_snapshot([hot, ok], settings, p_demand=3000.0, p_grid=3000.0)
    state = warmed_state([hot, ok])
    state.shed["hot"] = NOW - 600.0
    decision = controller.tick(snap, state)
    assert "hot" in state.shed
    by_zone = {c.zone_id: c for c in decision.commands}
    assert "ok" not in by_zone or by_zone["ok"].hvac_mode == MODE_OFF


def test_want_tokens_match_sensor_enum():
    allowed = {"off", "demand"}
    hot = make_zone("hot", 25.0)
    ok = make_zone("ok", 22.6)
    snap = make_snapshot([hot, ok])
    state = warmed_state([hot, ok])
    decision = controller.tick(snap, state)
    assert set(decision.diag["want"].values()) <= allowed
