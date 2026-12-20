"""Regime policy."""

import pytest

from custom_components.adaptive_comfort.core import controller
from custom_components.adaptive_comfort.core import regime as regime_module
from custom_components.adaptive_comfort.core.types import (
    MODE_COOL,
    ControllerState,
    HouseSnapshot,
    Settings,
    ZoneSnapshot,
)

NOW = 1_000_000.0


def make_zone(zone_id, temp, n_rooms=1, **kw):
    return ZoneSnapshot(
        zone_id=zone_id,
        name=zone_id,
        n_rooms=n_rooms,
        temp=temp,
        free_float=tuple([temp] * 24),
        free_float_trusted=True,
        **kw,
    )


def snap(zones, t_out, settings=None, now=NOW):
    return HouseSnapshot(
        now_ts=now,
        local_hour=12.0,
        settings=settings or Settings(hvac_mode=MODE_COOL, target=23.0),
        zones=zones,
        t_out=t_out,
    )


def warmed(zones, now=NOW):
    st = ControllerState()
    for z in zones:
        st.zone(z.zone_id).since = now - 7200.0
        st.zone(z.zone_id).on = z.is_on
    st.mode_since = now - 24 * 3600.0
    return st


def test_regime_ventilate_on_cold_outdoors():
    zones = [make_zone("z1", 26.0, standing_load_w=600.0)]
    st = warmed(zones)
    d = controller.tick(snap(zones, t_out=18.0), st)
    assert d.diag["regime"] == "ventilate"


def test_regime_continuous_scales_with_head_count():
    # One-head zone: threshold ≈ 0.6 * 265 ≈ 159 W.
    one = [make_zone("east", 26.0, standing_load_w=170.0, n_rooms=1)]
    st = warmed(one)
    d = controller.tick(snap(one, t_out=30.0), st)
    assert d.diag["regime"] == "continuous"
    # Two-head zone: threshold ≈ 318 W; 300 W night-West sits just below.
    west_low = [make_zone("west", 26.0, standing_load_w=300.0, n_rooms=2)]
    st = warmed(west_low)
    d = controller.tick(snap(west_low, t_out=30.0), st)
    assert d.diag["regime"] == "cycling"
    west_high = [make_zone("west", 26.0, standing_load_w=330.0, n_rooms=2)]
    st = warmed(west_high)
    d = controller.tick(snap(west_high, t_out=30.0), st)
    assert d.diag["regime"] == "continuous"


def test_regime_cycling_on_small_load():
    zones = [make_zone("z1", 26.0, standing_load_w=100.0)]
    st = warmed(zones)
    d = controller.tick(snap(zones, t_out=30.0), st)
    assert d.diag["regime"] == "cycling"


def test_regime_dwell_hysteresis():
    zones = [make_zone("z1", 26.0, standing_load_w=600.0)]
    st = warmed(zones)
    controller.tick(snap(zones, t_out=30.0), st)
    assert st.regime == "continuous"
    # Conditions flip, but within the dwell the regime holds.
    small = [make_zone("z1", 26.0, standing_load_w=100.0)]
    controller.tick(snap(small, t_out=30.0, now=NOW + 120.0), st)
    assert st.regime == "continuous"
    controller.tick(snap(small, t_out=30.0, now=NOW + regime_module.REGIME_DWELL_S + 60.0), st)
    assert st.regime == "cycling"


def test_regime_off_switch_restores_cycling():
    settings = Settings(hvac_mode=MODE_COOL, target=23.0, auto_regime=False)
    zones = [make_zone("z1", 26.0, standing_load_w=600.0)]
    st = warmed(zones)
    d = controller.tick(snap(zones, t_out=18.0, settings=settings), st)
    assert d.diag["regime"] == "cycling"


def test_continuous_regime_parks_without_sibling():
    zones = [make_zone("sat", 23.0, is_on=True, standing_load_w=600.0)]
    st = warmed(zones)
    st.mode = "cool"
    d = controller.tick(snap(zones, t_out=30.0), st)
    assert st.regime == "continuous"
    cmd = next((c for c in d.commands if c.zone_id == "sat"), None)
    assert cmd is not None and cmd.head_depth_k is not None and cmd.head_depth_k > 0
    assert st.zone("sat").parked_since is not None


def test_continuous_regime_in_heat():
    from custom_components.adaptive_comfort.core.types import MODE_HEAT

    # Satisfied warm zone wants off; continuous still parks without a sibling.
    zones = [make_zone("sat", 22.0, is_on=True, standing_load_w=600.0)]
    st = warmed(zones)
    st.mode = MODE_HEAT
    settings = Settings(hvac_mode=MODE_HEAT, target=22.0)
    d = controller.tick(snap(zones, t_out=5.0, settings=settings), st)
    assert d.diag["regime"] == "continuous"
    cmd = next((c for c in d.commands if c.zone_id == "sat"), None)
    assert cmd is not None and cmd.head_depth_k is not None and cmd.head_depth_k > 0


def test_night_ventilate_forces_ventilate_at_target():
    # Daytime: outdoor == coolest target is not enough (needs REGIME_VENT_MARGIN_K).
    zones = [make_zone("z1", 26.0, standing_load_w=600.0)]
    settings = Settings(hvac_mode=MODE_COOL, target=23.0, night_ventilate=True)
    day = HouseSnapshot(
        now_ts=NOW,
        local_hour=14.0,
        settings=settings,
        zones=zones,
        t_out=23.0,
    )
    st = warmed(zones)
    d = controller.tick(day, st)
    assert d.diag["regime"] == "continuous"
    # Overnight with the switch on: outdoor at the coolest target → ventilate.
    night = HouseSnapshot(
        now_ts=NOW + regime_module.REGIME_DWELL_S + 60.0,
        local_hour=2.0,
        settings=settings,
        zones=zones,
        t_out=23.0,
    )
    d = controller.tick(night, st)
    assert d.diag["regime"] == "ventilate"


def test_night_ventilate_skips_continuous_near_cool():
    # Outdoor a bit warmer than target: not ventilate, but at night skip continuous.
    zones = [make_zone("z1", 26.0, standing_load_w=600.0)]
    settings = Settings(hvac_mode=MODE_COOL, target=23.0, night_ventilate=True)
    night = HouseSnapshot(
        now_ts=NOW,
        local_hour=23.0,
        settings=settings,
        zones=zones,
        t_out=24.5,  # within NIGHT_SKIP_CONT_K of coolest (23)
    )
    st = warmed(zones)
    d = controller.tick(night, st)
    assert d.diag["regime"] == "cycling"


def test_residual_hold_margin_aware_park_entry():
    """Entry targets the learned residual-hold edge, not the fan-type shelf."""
    zones = [
        make_zone(
            "sat",
            23.0,
            is_on=True,
            standing_load_w=100.0,
            park_residuals=True,
            park_extraction_w=200.0,
            park_fan_type_min_margin_k=3.0,
            park_residual_edge_k=2.5,
        ),
        make_zone("hot", 26.0, is_on=True, standing_load_w=200.0),
    ]
    st = warmed(zones)
    settings = Settings(hvac_mode=MODE_COOL, target=23.0, auto_regime=False, coordination=False)
    d = controller.tick(snap(zones, t_out=30.0, settings=settings), st)
    cmd = next((c for c in d.commands if c.zone_id == "sat" and (c.head_depth_k or 0) > 0), None)
    assert cmd is not None
    assert cmd.head_depth_k == 2.5


def test_measured_draw_decides_continuous_once_configured():
    """A small capacity-prior load no longer forces cycling when the meter says otherwise."""
    from dataclasses import replace

    settings = Settings(hvac_mode=MODE_COOL, target=23.0, min_cool_draw_w=320.0)
    zones = [make_zone("z1", 26.0, standing_load_w=40.0)]
    for draw, regime in ((350.0, "continuous"), (300.0, "cycling"), (None, "cycling")):
        d = controller.tick(
            replace(snap(zones, 30.0, settings), ac_draw_mean_w=draw), warmed(zones)
        )
        assert d.diag["regime"] == regime


def test_mild_outdoor_raises_the_cooling_floor():
    from custom_components.adaptive_comfort.core.regime import min_draw_w
    from custom_components.adaptive_comfort.core.types import MODE_HEAT

    s = Settings(min_heat_draw_w=250.0, min_cool_draw_w=320.0, min_cool_draw_mild_w=480.0)
    assert min_draw_w(s, MODE_HEAT, 10.0) == 250.0
    assert min_draw_w(s, MODE_COOL, 30.0) == 320.0
    assert min_draw_w(s, MODE_COOL, 22.0) == 480.0
    assert min_draw_w(s, MODE_COOL, None) == 480.0  # unknown outdoor: assume the higher floor
    assert min_draw_w(Settings(), MODE_HEAT, 10.0) is None  # unset keeps the legacy rule


def test_draw_average_counts_off_time_and_skips_gaps():
    from custom_components.adaptive_comfort.core.power import DRAW_WINDOW_S, DrawAverage
    from custom_components.adaptive_comfort.core.types import MODE_HEAT

    avg = DrawAverage()
    ts = 0.0
    avg.observe(ts, MODE_HEAT, None)
    for k in range(int(DRAW_WINDOW_S / 60)):
        ts += 60.0
        # 25% duty at 1000 W, with an unqualified sample every 10 minutes.
        watts = None if k % 10 == 9 else (1000.0 if k % 4 == 0 else 0.0)
        avg.observe(ts, MODE_HEAT, watts)
    kept = [k for k in range(int(DRAW_WINDOW_S / 60)) if k % 10 != 9]
    expected = 1000.0 * sum(1 for k in kept if k % 4 == 0) / len(kept)
    assert avg.mean_w(MODE_HEAT) == pytest.approx(expected, rel=0.02)
    assert avg.mean_w(MODE_COOL) is None
    avg.observe(ts + 60.0, MODE_COOL, 500.0)  # a new direction restarts the window
    assert avg.mean_w(MODE_COOL) is None
