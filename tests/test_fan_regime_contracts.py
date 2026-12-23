"""Fans, window advice and regime are separate actuators/advice (plan A7)."""

from custom_components.adaptive_comfort.core import controller, fan_sharing, regime
from custom_components.adaptive_comfort.core.types import (
    MODE_AUTO,
    MODE_COOL,
    MODE_FAN,
    MODE_HEAT,
    MODE_OFF,
    STATE_FAN_ONLY,
    STATE_HEATING,
    Settings,
)
from tests.test_controller import NOW, make_snapshot, make_zone, warmed_state


def _mixing(temp, house_other, coupling=40.0):
    return {
        "mixing_coupling_w_per_k": coupling,
        "mixing_gain_w": coupling * (house_other - temp),
    }


def _fans(decision):
    return sorted(c.zone_id for c in decision.commands if c.hvac_mode == MODE_FAN)


def test_disabled_window_option_creates_no_grace_in_ventilate_regime():
    zone = make_zone("bed", 25.5, occupied=True)
    decision = controller.tick(
        make_snapshot([zone], Settings(hvac_mode=MODE_AUTO), t_out=18.0), warmed_state([zone])
    )
    assert decision.diag["regime"] == "ventilate"
    assert decision.window_suggestions == ["bed"]  # advice stays
    assert any(c.hvac_mode == MODE_COOL for c in decision.commands)


def test_ventilate_label_does_not_survive_direction_change():
    zone = make_zone("bed", 25.5, occupied=True, standing_load_w=50.0)
    state = warmed_state([zone])
    s_cool = Settings(hvac_mode=MODE_COOL, target=23.0)
    controller.tick(make_snapshot([zone], s_cool, t_out=18.0), state)
    assert state.regime == "ventilate"
    cold = make_zone("bed", 19.0, occupied=True, standing_load_w=50.0)
    s_heat = Settings(hvac_mode=MODE_HEAT, target=23.0)
    decision = controller.tick(make_snapshot([cold], s_heat, now=NOW + 60, t_out=18.0), state)
    assert decision.diag["regime"] == "cycling"


def test_regime_dwell_still_applies_within_one_direction():
    state = warmed_state([])
    state.regime, state.regime_since, state.regime_mode = "cycling", NOW - 60.0, MODE_COOL
    assert regime.apply_regime_dwell(state, "continuous", NOW, MODE_COOL) == "cycling"
    assert regime.apply_regime_dwell(state, "continuous", NOW, MODE_HEAT) == "continuous"


def test_no_recirculation_fans_for_two_cold_rooms():
    """Diagnostics snapshot: both rooms cold in Cool-by-dwell, both fans ran."""
    west = make_zone("W", 20.95, True, head_state=STATE_FAN_ONLY, **_mixing(20.95, 20.6))
    east = make_zone("E", 20.60, True, head_state=STATE_FAN_ONLY, **_mixing(20.6, 20.95))
    settings = Settings(hvac_mode=MODE_COOL, target=22.0, band_k=0.6)
    state = warmed_state([west, east])
    state.mode = MODE_COOL
    state.zone("W").fan_since = state.zone("E").fan_since = NOW - 3600.0
    decision = controller.tick(make_snapshot([west, east], settings, t_out=16.5), state)
    assert decision.diag["fan_assist"] == {}
    assert sorted((c.zone_id, c.hvac_mode) for c in decision.commands) == [
        ("E", MODE_OFF),
        ("W", MODE_OFF),
    ]


def test_fan_assist_needs_predicted_benefit():
    hot = make_zone("hot", 25.5)
    unknown = make_zone("cold", 21.0, occupied=True)
    decision = controller.tick(make_snapshot([hot, unknown]), warmed_state([hot, unknown]))
    assert _fans(decision) == []
    coupled = make_zone("cold", 21.0, occupied=True, **_mixing(21.0, 25.5))
    decision = controller.tick(make_snapshot([hot, coupled]), warmed_state([hot, coupled]))
    assert _fans(decision) == ["cold"]
    assert decision.diag["fan_assist"]["cold"] == "house"


def test_no_fan_for_hot_room_while_sibling_heats():
    """Idle heads on a heating multi-split carry a warm coil (45 °C field coils)."""
    hot = make_zone("W", 24.5, True, **_mixing(24.5, 21.0))
    heating = make_zone("E", 20.5, True, is_on=True, head_mode=MODE_HEAT, head_state=STATE_HEATING)
    settings = Settings(hvac_mode=MODE_HEAT, target=22.0)
    state = warmed_state([hot, heating])
    state.mode = MODE_HEAT
    decision = controller.tick(make_snapshot([hot, heating], settings), state)
    assert "W" not in decision.diag["fan_assist"]
    idle = make_zone("E", 21.5, True)
    decision = controller.tick(make_snapshot([hot, idle], settings), warmed_state([hot, idle]))
    assert list(decision.diag["fan_assist"]) == ["W"]


def test_warm_coil_is_a_useful_source_for_a_cold_room():
    cold = make_zone("z", 20.5, True)
    hot = make_zone("hot", 25.0)
    state = warmed_state([cold, hot])
    state.zone("z").last_heat = NOW - 300.0
    decision = controller.tick(make_snapshot([cold, hot]), state)
    assert "z" in decision.diag["fan_assist"]


def test_fan_cancelled_when_predicted_effect_fails():
    hot = make_zone("hot", 25.5)
    cold = make_zone("cold", 21.0, occupied=True, **_mixing(21.0, 25.5))
    state = warmed_state([hot, cold])
    decision = controller.tick(make_snapshot([hot, cold]), state)
    assert _fans(decision) == ["cold"]
    still = make_zone("cold", 21.0, occupied=True, head_state=STATE_FAN_ONLY, **_mixing(21.0, 25.5))
    later = NOW + fan_sharing.FAN_EFFECT_S
    decision = controller.tick(make_snapshot([hot, still], now=later), state)
    assert "cold" not in decision.diag["fan_assist"]
    assert ("cold", MODE_OFF) in [(c.zone_id, c.hvac_mode) for c in decision.commands]
    # Backed off: no immediate retry.
    decision = controller.tick(make_snapshot([hot, still], now=later + 60), state)
    assert "cold" not in decision.diag["fan_assist"]


def test_fan_kept_while_effect_appears():
    hot = make_zone("hot", 25.5)
    cold = make_zone("cold", 21.0, occupied=True, **_mixing(21.0, 25.5))
    settings = Settings(hvac_mode=MODE_AUTO, weather_band_k=0.0)
    state = warmed_state([hot, cold])
    controller.tick(make_snapshot([hot, cold], settings), state)
    better = make_zone(
        "cold", 21.3, occupied=True, head_state=STATE_FAN_ONLY, **_mixing(21.3, 25.5)
    )
    later = NOW + fan_sharing.FAN_EFFECT_S
    decision = controller.tick(make_snapshot([hot, better], settings, now=later), state)
    assert "cold" in decision.diag["fan_assist"]
