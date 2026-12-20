"""Mode-resolved inputs (M6), canonical depth (M7), adapt gating and lifecycle."""

import pytest

from custom_components.adaptive_comfort.core import controller, cop_timing, election, head_depth
from custom_components.adaptive_comfort.core.head_depth import HeadDepth
from custom_components.adaptive_comfort.core.types import (
    MODE_AUTO,
    MODE_COOL,
    MODE_HEAT,
    STATE_COOLING,
    ControllerState,
    HeadSetting,
    ModeInputs,
    Settings,
)
from tests.test_controller import NOW, make_snapshot, make_zone, warmed_state

# --- M6: inputs resolved for the elected direction ---------------------------


def _inputs():
    return {
        MODE_COOL: ModeInputs(
            cop_by_head_count_banded={1: 3.0, 2: 2.0},
            cop_by_band={"mild": 4.0},
            standing_load_w={"z": 300.0},
        ),
        MODE_HEAT: ModeInputs(
            cop_by_head_count_banded={1: 2.0, 2: 3.0},
            cop_by_band={"mild": 3.5},
            standing_load_w={"z": 50.0},
        ),
    }


@pytest.mark.parametrize("mode", [MODE_HEAT, MODE_COOL])
def test_forced_reversal_resolves_inputs_for_new_direction(mode):
    zone = make_zone("z", 22.5, standing_load_w=999.0)
    snap = make_snapshot([zone], Settings(hvac_mode=mode), mode_inputs=_inputs())
    resolved = election.resolve_mode_inputs(snap, mode)
    assert resolved.cop_by_head_count_banded == _inputs()[mode].cop_by_head_count_banded
    assert resolved.cop_by_band_mode == mode
    assert resolved.zones[0].standing_load_w == _inputs()[mode].standing_load_w["z"]


def test_thin_ledger_for_direction_uses_no_other_season():
    zone = make_zone("z", 22.5, standing_load_w=999.0)
    inputs = {MODE_COOL: _inputs()[MODE_COOL]}
    snap = make_snapshot([zone], mode_inputs=inputs)
    resolved = election.resolve_mode_inputs(snap, MODE_HEAT)
    assert resolved.cop_by_head_count_banded == {}
    assert resolved.cop_by_band == {}
    assert resolved.zones[0].standing_load_w is None


def test_legacy_flat_inputs_tagged_for_other_mode_are_not_reused():
    snap = make_snapshot(
        [make_zone("z", 22.5)],
        cop_by_head_count_banded={1: 3.0},
        cop_by_depth={-0.5: 2.0},
        cop_by_band={"mild": 4.0},
        cop_by_band_mode=MODE_COOL,
    )
    heat = election.resolve_mode_inputs(snap, MODE_HEAT)
    assert heat.cop_by_head_count_banded == {}
    assert heat.cop_by_depth == {}
    assert heat.cop_by_band == {}
    cool = election.resolve_mode_inputs(snap, MODE_COOL)
    assert cool.cop_by_head_count_banded == {1: 3.0}


def test_widen_reads_band_cop_for_its_own_direction():
    snap = make_snapshot([], mode_inputs=_inputs())
    assert cop_timing._band_cop(snap, "mild", MODE_HEAT) == 3.5
    assert cop_timing._band_cop(snap, "mild", MODE_COOL) == 4.0
    bare = make_snapshot([], mode_inputs={MODE_COOL: ModeInputs()})
    assert cop_timing._band_cop(bare, "mild", MODE_HEAT) is None


def test_automatic_reversal_uses_elected_mode_inputs():
    hot = make_zone("z", 25.0, free_float=[25.0] * 24)
    state = warmed_state([hot])
    state.mode = MODE_HEAT
    state.mode_source = "forced"
    snap = make_snapshot([hot], Settings(hvac_mode=MODE_AUTO), mode_inputs=_inputs())
    decision = controller.tick(snap, state)
    assert decision.diag["mode"] == MODE_COOL
    assert decision.diag["standing_load_w"] == {"z": 300.0}


# --- M7: canonical signed depth ----------------------------------------------


def test_sync_to_chase_drops_orphan_margin_without_session():
    state = ControllerState()
    state.zone("z").setting = HeadSetting(1.0)
    HeadDepth(state, "z").sync(-0.5)
    assert state.zone_values("head_depth_k") == {"z": -0.5}
    assert state.zone_values("park_margin") == {}
    assert state.zone("z").track_delta == 0.5


@pytest.mark.parametrize(
    ("raw", "expected_depth", "expected_margin"),
    [
        ({"zone_park_margin": {"z": 1.0}, "zone_head_depth_k": {"z": -0.5}}, -0.5, None),
        ({"zone_park_margin": {"z": 1.5}, "zone_parked_since": {"z": 10.0}}, 1.5, 1.5),
        ({"zone_park_margin": {"z": 1.5}, "zone_head_depth_k": {"z": 1.0}}, 1.0, 1.0),
        ({"zone_head_depth_k": {"z": 0.7}}, 0.5, 0.5),
    ],
)
def test_restore_canonicalizes_depth_views(raw, expected_depth, expected_margin):
    raw = {**raw, "zone_track_delta": {"z": 1.5}, "zone_last_park_probe": {"z": 5.0}}
    state = ControllerState.from_dict(raw)
    assert state.zone("z").head_depth_k == expected_depth
    assert state.zone("z").park_margin == expected_margin
    # Distinct chase floor and probe clocks survive canonicalization.
    assert state.zone_values("last_park_probe") == {"z": 5.0}
    if expected_depth < 0:
        assert state.zone("z").track_delta == 0.5
    else:
        assert state.zone("z").track_delta == 1.5


def test_margin_mirrors_positive_depth_after_every_tick():
    hot = make_zone(
        "z",
        22.6,
        is_on=True,
        head_mode=MODE_COOL,
        head_state=STATE_COOLING,
        park_residuals=True,
        park_extraction_w=200.0,
    )
    state = warmed_state([hot])
    state.mode = MODE_COOL
    state.zone("z").setting = HeadSetting(2.0)  # orphan from an older save
    for minute in range(10):
        temp = 22.6 - 0.05 * minute
        zone = make_zone(
            "z",
            temp,
            is_on=True,
            head_mode=MODE_COOL,
            head_state=STATE_COOLING,
            park_residuals=True,
            park_extraction_w=200.0,
        )
        controller.tick(
            make_snapshot([zone], Settings(hvac_mode=MODE_COOL), now=NOW + 60 * minute), state
        )
        positive = {k for k, v in state.zone_values("head_depth_k").items() if v > 0}
        assert set(state.zone_values("park_margin")) == positive
        assert all(state.zone(k).park_margin == state.zone(k).head_depth_k for k in positive)


# --- adapt: same-sample callbacks do not learn twice ---------------------------


def test_same_sample_callback_does_not_step_tracking_or_learning():
    hot = make_zone("z", 26.0, is_on=True, head_mode=MODE_COOL, head_state=STATE_COOLING)
    rider = make_zone("r", 22.5)
    state = warmed_state([hot, rider])
    state.mode = MODE_COOL
    settings = Settings(hvac_mode=MODE_COOL)
    controller.tick(make_snapshot([hot, rider], settings), state)
    after_first = (
        dict(state.zone_values("track_delta")),
        {k: dict(v) for k, v in state.sibling_sustain.items()},
        dict(state.zone_values("head_depth_k")),
        dict(state.zone_values("park_preferred")),
    )
    controller.tick(make_snapshot([hot, rider], settings, adapt=False), state)
    after_second = (
        dict(state.zone_values("track_delta")),
        {k: dict(v) for k, v in state.sibling_sustain.items()},
        dict(state.zone_values("head_depth_k")),
        dict(state.zone_values("park_preferred")),
    )
    assert after_second == after_first


def test_adapt_false_still_commits_guarded_actions():
    """Shed engage on a power callback must still act."""
    zone = make_zone("z", 26.0, is_on=True, head_mode=MODE_COOL, draw_w=1500.0)
    state = warmed_state([zone])
    state.mode = MODE_COOL
    snap = make_snapshot(
        [zone], Settings(hvac_mode=MODE_COOL), adapt=False, p_demand=3400.0, shed_urgent=True
    )
    decision = controller.tick(snap, state)
    assert "z" in state.shed
    assert any(c.reason == "shed" for c in decision.commands)


# --- lifecycle operations exposed to the adapter ------------------------------


def test_enter_manual_releases_holds_and_adaptive_bookkeeping():
    state = ControllerState()
    HeadDepth(state, "a").sync(1.0)
    HeadDepth(state, "b").sync(-1.0)
    state.zone("c").fan = True
    state.shed["a"] = NOW
    state.override_zone, state.override_mode, state.override_since = "a", MODE_HEAT, NOW
    controller.enter_manual(state, NOW)
    assert state.zone_values("head_depth_k") == {}
    assert state.zone_values("parked_since") == {}
    assert state.zone_values("park_margin") == {}
    assert state.zone_values("track_delta") == {}
    assert state.zone_values("fan") == {}
    assert state.shed == {}
    assert state.override_zone is None


def test_release_hold_is_the_public_cleanup():
    state = ControllerState()
    HeadDepth(state, "z").sync(1.0)
    state.zone("z").park_probe_entry = 3
    head_depth.release_hold(state, "z", NOW)
    assert state.zone("z").parked_since is None
    assert state.zone("z").head_depth_k is None
    assert state.zone("z").last_park_abort == NOW


def test_disable_zone_clears_zone_bookkeeping_only():
    state = ControllerState()
    HeadDepth(state, "a").sync(1.0)
    HeadDepth(state, "b").sync(1.0)
    state.zone("a").fan = True
    state.override_zone, state.override_mode, state.override_since = "b", MODE_HEAT, NOW
    controller.disable_zone(state, "a", NOW)
    assert state.zone("a").head_depth_k is None and state.zone("a").fan is None
    assert state.zone("b").head_depth_k == 1.0
    assert state.override_zone == "b"
    controller.disable_zone(state, "b", NOW)
    assert (state.override_zone, state.override_mode) == (None, None)


# --- persistence of the new controller fields ----------------------------------


def test_new_controller_fields_round_trip_and_intent_is_not_persisted():
    state = ControllerState()
    state.mode_source = "override"
    state.override_zone, state.override_mode, state.override_since = "z", MODE_HEAT, NOW
    state.zone("z").last_heat = NOW - 60
    state.zone("z").fan_ref = (NOW - 120, 0.8)
    state.zone("z").fan_backoff = NOW - 30
    state.regime_mode = MODE_COOL
    state.zone("z").last_cmd_mode = MODE_HEAT
    restored = ControllerState.from_dict(state.to_dict())
    assert restored.mode_source == "override"
    assert (restored.override_zone, restored.override_mode) == ("z", MODE_HEAT)
    assert restored.override_since == NOW
    assert restored.zone_values("last_heat") == {"z": NOW - 60}
    assert restored.zone_values("fan_ref") == {"z": (NOW - 120, 0.8)}
    assert restored.zone_values("fan_backoff") == {"z": NOW - 30}
    assert restored.regime_mode == MODE_COOL
    # No stale direction assumption survives a restart (plan A2).
    assert restored.zone_values("last_cmd_mode") == {}


# --- saturated heads --------------------------------------


@pytest.mark.parametrize(
    ("mode", "temp", "state_name"), [(MODE_COOL, 26.0, STATE_COOLING), (MODE_HEAT, 19.0, "heating")]
)
def test_saturated_head_does_not_deepen_chase(mode, temp, state_name):
    from custom_components.adaptive_comfort.core.types import HeadObservation

    head = HeadObservation(
        entity_id="climate.z",
        available=True,
        selected_mode=mode,
        reported_action=state_name,
        observed_ts=NOW,
        state_since=NOW - 3600.0,
        saturated=True,
    )
    zone = make_zone("z", temp, is_on=True, head_mode=mode, heads=(head,))
    state = warmed_state([zone])
    state.mode = mode
    state.zone("z").track_delta = 1.0
    controller.tick(make_snapshot([zone], Settings(hvac_mode=mode)), state)
    assert state.zone("z").track_delta == 1.0
