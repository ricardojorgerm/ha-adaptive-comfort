"""Park behavior: estimator classification and controller park decisions."""

from dataclasses import replace

from custom_components.adaptive_comfort.core import (
    band_edges,
    controller,
    head_depth,
    hold_limits,
    holds,
    modulation,
    tick_context,
)
from custom_components.adaptive_comfort.core.park import (
    CLASSIFY_MIN_SAMPLES,
    ParkEstimator,
    pick_depth_k,
    shallowest_covering_margin_k,
)
from custom_components.adaptive_comfort.core.types import (
    MODE_COOL,
    MODE_HEAT,
    ControllerState,
    HeadObservation,
    HeadSetting,
    HouseSnapshot,
    Settings,
    ZoneSnapshot,
)

NOW = 1_000_000.0


def drifting_head(entity_id, mode="cool"):
    """A head whose device setpoint left its commanded depth (adapter flag)."""
    return HeadObservation(
        entity_id=entity_id,
        available=True,
        selected_mode=mode,
        reported_action="cooling" if mode == "cool" else "heating",
        observed_ts=NOW,
        state_since=NOW - 3600.0,
        reanchor_due=True,
    )


def make_zone(zone_id, temp, is_on=False, n_rooms=1, **kw):
    return ZoneSnapshot(
        zone_id=zone_id,
        name=zone_id,
        n_rooms=n_rooms,
        temp=temp,
        is_on=is_on,
        free_float=tuple([temp] * 24),
        free_float_trusted=True,
        **kw,
    )


def make_snapshot(zones, settings=None, now=NOW, **kw):
    return HouseSnapshot(
        now_ts=now,
        local_hour=12.0,
        settings=settings or Settings(hvac_mode=MODE_COOL, target=23.0, coordination=False),
        zones=zones,
        t_out=30.0,
        **kw,
    )


def warmed_state(zones, now=NOW):
    state = ControllerState()
    for zone in zones:
        state.zone(zone.zone_id).since = now - 7200.0
        state.zone(zone.zone_id).on = zone.is_on
    state.mode_since = now - 24 * 3600.0
    return state


def tick(zones, state, now=NOW, settings=None):
    return controller.tick(make_snapshot(zones, settings=settings, now=now), state)


def find_cmd(decision, zid):
    return next((c for c in decision.commands if c.zone_id == zid), None)


def holding(cmd):
    """True when a command asks for frozen positive-depth hold (was Command.park)."""
    return cmd is not None and cmd.head_depth_k is not None and cmd.head_depth_k > 0.0


# --- estimator -----------------------------------------------------------------


def test_estimator_classifies_residual_head():
    est = ParkEstimator()
    for _ in range(CLASSIFY_MIN_SAMPLES):
        est.update(150.0, True)
    assert est.residuals is True
    assert est.classification == "residual"


def test_estimator_classifies_idler():
    est = ParkEstimator()
    for _ in range(CLASSIFY_MIN_SAMPLES):
        est.update(0.0, False)
    assert est.residuals is False


def test_estimator_unknown_until_enough_samples():
    est = ParkEstimator()
    est.update(150.0, True)
    assert est.residuals is None


def test_estimator_round_trips():
    est = ParkEstimator()
    for _ in range(CLASSIFY_MIN_SAMPLES):
        est.update(90.0, True)
    est.preferred_margin_k = 2.0
    restored = ParkEstimator.from_dict(est.to_dict())
    assert restored.residuals is est.residuals
    assert restored.samples == est.samples
    assert restored.preferred_margin_k == 2.0


def test_park_preferred_state_round_trips():
    state = ControllerState()
    state.zone("z1").park_preferred = 2.0
    state.zone("z1").park_probe_entry = 3
    state.zone("z1").last_park_abort = 123.0
    restored = ControllerState.from_dict(state.to_dict())
    assert restored.zone_values("park_preferred") == {"z1": 2.0}
    assert restored.zone_values("park_probe_entry") == {"z1": 3}
    assert restored.zone_values("last_park_abort") == {"z1": 123.0}


def test_from_dict_reads_legacy_hold_session_keys():
    """Restored dumps still populate every hold/park clock (aliases stay)."""
    restored = ControllerState.from_dict(
        {
            "zone_head_depth_k": {"z1": 1.5},
            "zone_park_margin": {"z1": 1.5},
            "zone_track_delta": {"z1": 0.5},
            "zone_parked_since": {"z1": 100.0},
            "zone_park_ref": {"z1": 23.0},
            "zone_park_preferred": {"z1": 2.0},
            "zone_last_park_probe": {"z1": 50.0},
            "zone_last_park_abort": {"z1": 10.0},
            "zone_park_probe_entry": {"z1": 3},
        }
    )
    assert restored.zone_values("head_depth_k") == {"z1": 1.5}
    assert restored.zone_values("park_margin") == {"z1": 1.5}
    assert restored.zone_values("track_delta") == {"z1": 0.5}
    assert restored.zone_values("parked_since") == {"z1": 100.0}
    assert restored.zone_values("park_ref") == {"z1": 23.0}
    assert restored.zone_values("park_preferred") == {"z1": 2.0}
    assert restored.zone_values("last_park_probe") == {"z1": 50.0}
    assert restored.zone_values("last_park_abort") == {"z1": 10.0}
    assert restored.zone_values("park_probe_entry") == {"z1": 3}


def _residual_bins(**ext_by_margin):
    """Build well-sampled residual-duty margin_bins for pick_depth tests."""
    bins = {}
    for m, ext in ext_by_margin.items():
        bins[f"{float(m):.1f}"] = [float(ext), 1.0, CLASSIFY_MIN_SAMPLES]
    return bins


def test_shallowest_covering_margin():
    bins = _residual_bins(**{"1.5": 50.0, "2.0": 120.0, "3.0": 280.0})
    assert shallowest_covering_margin_k(bins, 100.0) == 2.0
    assert shallowest_covering_margin_k(bins, 300.0) is None


def test_pick_depth_pull_down_uses_chase():
    bins = _residual_bins(**{"2.0": 200.0})
    depth, tag = pick_depth_k(
        mode=MODE_COOL,
        temp=26.0,
        lo=22.0,
        hi=24.0,
        standing_load_w=100.0,
        n_rooms=1,
        park_residuals=True,
        margin_bins=bins,
        track_delta=0.7,
    )
    assert depth == -0.7 and tag == "depth_track"


def test_pick_depth_residual_when_bins_cover():
    bins = _residual_bins(**{"1.5": 97.0, "3.0": 289.0})
    depth, tag = pick_depth_k(
        mode=MODE_COOL,
        temp=23.2,
        lo=22.5,
        hi=23.9,
        standing_load_w=100.0,  # cover needs 60 W/head
        n_rooms=1,
        park_residuals=True,
        margin_bins=bins,
        track_delta=0.7,
    )
    # Shallowest covering bin — not residual_edge (soft-deprecate).
    assert depth == 1.5 and tag == "depth_residual"


def test_pick_depth_shallowest_when_edge_does_not_cover():
    bins = _residual_bins(**{"1.5": 100.0, "3.0": 40.0})
    depth, tag = pick_depth_k(
        mode=MODE_COOL,
        temp=23.2,
        lo=22.5,
        hi=23.9,
        standing_load_w=100.0,  # need 60 W
        n_rooms=1,
        park_residuals=True,
        margin_bins=bins,
        track_delta=1.0,
    )
    assert depth == 1.5 and tag == "depth_residual"


def test_extra_heat_bin_is_not_a_start_or_a_preferred_margin():
    bins = _residual_bins(**{"3.5": 150.0})
    assert pick_depth_k(
        mode=MODE_HEAT,
        temp=21.0,
        lo=20.0,
        hi=22.0,
        standing_load_w=80.0,
        n_rooms=1,
        park_residuals=True,
        margin_bins=bins,
        track_delta=0.5,
    ) == (-0.5, "depth_track")
    zone = make_zone("z", 21.0, park_residual_edge_k=3.5, park_residual_max_margin_k=3.5)
    assert hold_limits._park_entry_margin(zone, ControllerState()) == 3.0
    assert hold_limits._park_preferred(zone, ControllerState()) == 3.0


def test_pick_depth_heat_symmetry():
    bins = _residual_bins(**{"2.0": 150.0})
    depth, tag = pick_depth_k(
        mode=MODE_HEAT,
        temp=21.0,
        lo=20.0,
        hi=22.0,
        standing_load_w=80.0,
        n_rooms=1,
        park_residuals=True,
        margin_bins=bins,
        track_delta=0.5,
    )
    assert depth == 2.0 and tag == "depth_residual"
    # Above hi → chase only.
    depth2, tag2 = pick_depth_k(
        mode=MODE_HEAT,
        temp=22.5,
        lo=20.0,
        hi=22.0,
        standing_load_w=80.0,
        n_rooms=1,
        park_residuals=True,
        margin_bins=bins,
        track_delta=0.5,
    )
    assert depth2 == -0.5 and tag2 == "depth_track"


def test_demand_uses_residual_depth_without_want_off():
    """In-band demand start with covering bins → positive head depth.

    The sign is not a session: a wanted zone at positive depth is demand,
    not a kept-loaded hold (``zone_parked_since`` stays empty).
    """
    bins = _residual_bins(**{"2.0": 200.0})
    zone = replace(
        make_zone(
            "z1",
            23.5,
            is_on=False,
            park_residuals=True,
            park_extraction_w=200.0,
            park_residual_edge_k=2.0,
            park_margin_bins=bins,
            standing_load_w=100.0,
        ),
        free_float=tuple([24.5] * 24),  # prediction keeps cool demand
    )
    settings = Settings(
        hvac_mode=MODE_COOL,
        target=23.0,
        adaptive_blend=0.0,
        band_k=1.0,
        tracking=True,
        park_learning=True,
        multisplit=True,
    )
    state = warmed_state([zone])
    d = tick([zone], state, settings=settings)
    assert "z1" in (d.diag.get("demand") or [])
    cmd = find_cmd(d, "z1")
    assert cmd is not None
    assert holding(cmd)
    assert cmd.head_depth_k == 2.0
    assert cmd.reason == "depth_residual"
    assert state.zone("z1").parked_since is None


def test_undercond_steps_down_toward_park_margin_floor():
    """Under-conditioning lowers positive margin; residual_edge must not floor it."""
    bins = _residual_bins(**{"1.0": 80.0, "2.0": 200.0, "3.0": 280.0})
    zone = replace(
        make_zone(
            "z1",
            23.3,
            is_on=True,
            park_residuals=True,
            park_extraction_w=200.0,
            park_residual_edge_k=3.0,
            park_margin_bins=bins,
            standing_load_w=100.0,
        ),
        free_float=tuple([24.5] * 24),
    )
    settings = Settings(
        hvac_mode=MODE_COOL,
        target=23.0,
        adaptive_blend=0.0,
        band_k=1.0,
        tracking=True,
        park_learning=True,
        multisplit=True,
    )
    state = warmed_state([zone])
    state.zone("z1").on = True
    tick([zone], state, settings=settings)
    state.zone("z1").setting = HeadSetting(2.5)
    state.zone("z1").park_ref = 23.7
    state.zone("z1").parked_since = NOW
    state.zone("z1").depth_changed_ts = NOW
    state.zone("z1").last_cmd = NOW
    # Load-side move past the demand goal (the reactive hold edge, 23.7).
    warmer = replace(zone, temp=23.7 + 0.2)
    # Within the response wait the head is given time: no step on 0.2 K.
    tick([warmer], state, now=NOW + 60.0, settings=settings)
    assert state.zone("z1").head_depth_k == 2.5
    later = NOW + modulation.RESPONSE_WAIT_DEFAULT_S
    tick([warmer], state, now=later, settings=settings)
    assert state.zone("z1").head_depth_k == 2.0  # stepped down past residual_edge floor
    assert state.zone("z1").park_margin == 2.0


def test_undercond_steps_through_zero_into_chase_floor():
    """Under-conditioning walks +1.0 -> +0.5 -> 0 -> -track (chase floor), no force_chase cliff."""
    bins = _residual_bins(**{"1.0": 80.0, "2.0": 200.0})
    zone = replace(
        make_zone(
            "z1",
            23.3,
            is_on=True,
            park_residuals=True,
            park_extraction_w=200.0,
            park_residual_edge_k=2.0,
            park_margin_bins=bins,
            standing_load_w=100.0,
        ),
        free_float=tuple([24.5] * 24),
    )
    settings = Settings(
        hvac_mode=MODE_COOL,
        target=23.0,
        adaptive_blend=0.0,
        band_k=1.0,
        tracking=True,
        park_learning=True,
        multisplit=True,
    )
    state = warmed_state([zone])
    state.zone("z1").on = True
    tick([zone], state, settings=settings)
    state.zone("z1").setting = HeadSetting(head_depth.PARK_MARGIN_K)
    state.zone("z1").park_ref = 23.3
    state.zone("z1").parked_since = NOW
    state.zone("z1").last_cmd = NOW
    state.zone("z1").track_delta = head_depth.TRACK_DELTA_DEFAULT_K
    state.zone("z1").depth_changed_ts = NOW
    state.zone("z1").park_ref = 23.7
    t = 23.7  # at the demand goal (reactive hold edge); the load keeps winning
    depth = head_depth.PARK_MARGIN_K
    for i in range(4):
        t += 0.2
        later = NOW + (i + 1) * modulation.RESPONSE_WAIT_DEFAULT_S
        warmer = replace(zone, temp=t)
        before = depth
        d = tick([warmer], state, now=later, settings=settings)
        depth = state.zone("z1").head_depth_k
        assert depth == before - 0.5  # one paced step per response wait
        cmd = find_cmd(d, "z1")
        assert cmd is not None and cmd.head_depth_k == depth  # issued when decided
        if depth > 0.0:
            # Wanted again: demand modulates on from the live depth; the
            # sign is not a session.
            assert state.zone("z1").parked_since is None
        else:
            # Reached 0 or chase floor (-0.5 default track).
            assert depth <= 0.0
            assert depth >= -head_depth.TRACK_DELTA_DEFAULT_K - 1e-9
            break
    else:
        raise AssertionError("expected continuum to leave positive hysteresis")


def test_overcond_ceiling_is_residual_max_not_depth_max():
    """Over-conditioning raises only up to residual_max (COP-useful), not +3."""
    bins = _residual_bins(**{"1.0": 80.0, "2.0": 200.0})
    zone = replace(
        make_zone(
            "z1",
            23.3,
            is_on=True,
            park_residuals=True,
            park_extraction_w=200.0,
            park_residual_edge_k=2.0,
            park_residual_max_margin_k=2.0,
            park_margin_bins=bins,
            standing_load_w=100.0,
        ),
        free_float=tuple([24.5] * 24),
    )
    settings = Settings(
        hvac_mode=MODE_COOL,
        target=23.0,
        adaptive_blend=0.0,
        band_k=1.0,
        tracking=True,
        park_learning=True,
        multisplit=True,
    )
    state = warmed_state([zone])
    state.zone("z1").on = True
    tick([zone], state, settings=settings)
    state.zone("z1").setting = HeadSetting(1.5)
    state.zone("z1").park_ref = 23.5
    state.zone("z1").parked_since = NOW
    state.zone("z1").depth_changed_ts = NOW
    state.zone("z1").last_cmd = NOW
    # Room falling (over-hold for cool).
    cooler = replace(zone, temp=23.5 - 0.2)
    later = NOW + modulation.RESPONSE_WAIT_DEFAULT_S
    tick([cooler], state, now=later, settings=settings)
    assert state.zone("z1").head_depth_k == 2.0
    # Another over-hold must not climb past residual_max to DEPTH_MAX.
    cooler2 = replace(zone, temp=23.3 - 0.2)
    tick(
        [cooler2],
        state,
        now=later + modulation.RESPONSE_WAIT_DEFAULT_S,
        settings=settings,
    )
    assert state.zone("z1").head_depth_k == 2.0
    assert state.zone("z1").head_depth_k < head_depth.PARK_MARGIN_MAX_K


def test_demand_pull_down_stays_on_track_delta():
    bins = _residual_bins(**{"2.0": 200.0})
    zone = make_zone(
        "z1",
        26.0,
        is_on=True,
        park_residuals=True,
        park_extraction_w=200.0,
        park_residual_edge_k=2.0,
        park_margin_bins=bins,
        standing_load_w=100.0,
    )
    settings = Settings(
        hvac_mode=MODE_COOL,
        target=23.0,
        adaptive_blend=0.0,
        band_k=1.0,
        tracking=True,
        park_learning=True,
    )
    state = warmed_state([zone])
    state.zone("z1").on = True
    d = tick([zone], state, settings=settings)
    cmd = find_cmd(d, "z1")
    assert cmd is not None
    assert not holding(cmd)
    assert cmd.head_depth_k is not None and cmd.head_depth_k < 0
    assert cmd.track_delta is not None


def test_park_exit_clears_session_margin():
    satisfied, hot, state = _two_zone_setup(park_residuals=False)
    # Known idler: enters briefly? Actually idler doesn't park — force a park
    # then release via probe window with unknown→use unclassified probe path.
    satisfied, hot, state = _two_zone_setup()
    tick([satisfied, hot], state)
    assert state.zone("sat").park_margin is not None
    later = NOW + holds.PARK_PROBE_S + 60.0
    state.zone("sat").last_cmd = later - 3600.0
    tick([satisfied, hot], state, now=later)
    assert state.zone("sat").park_margin is None
    assert state.zone("sat").parked_since is None
    assert state.zone("sat").park_ref is None


# --- controller: probe entry ---------------------------------------------------


def _two_zone_setup(satisfied_temp=23.0, park_residuals=None, **satisfied_kw):
    """Satisfied zone (was on, leaves demand) + hot sibling keeping compressor."""
    satisfied = make_zone(
        "sat", satisfied_temp, is_on=True, park_residuals=park_residuals, **satisfied_kw
    )
    hot = make_zone("hot", 27.0, is_on=True)
    state = warmed_state([satisfied, hot])
    return satisfied, hot, state


def test_unclassified_satisfied_zone_gets_probe_parked():
    satisfied, hot, state = _two_zone_setup()
    decision = tick([satisfied, hot], state)
    cmd = find_cmd(decision, "sat")
    assert holding(cmd)
    assert state.zone("sat").parked_since is not None
    # Probe budget is charged at release (only if observed), not at entry.
    assert state.zone("sat").last_park_probe is None
    assert state.zone("sat").park_probe_entry == 0


def test_probe_rate_limited():
    satisfied, hot, state = _two_zone_setup()
    state.zone("sat").last_park_probe = NOW - 60.0  # probed a minute ago
    decision = tick([satisfied, hot], state)
    cmd = find_cmd(decision, "sat")
    assert not holding(cmd)  # plain off path, no new probe


def test_known_idler_turns_off_not_parked():
    satisfied, hot, state = _two_zone_setup(park_residuals=False)
    decision = tick([satisfied, hot], state)
    cmd = find_cmd(decision, "sat")
    assert not holding(cmd)
    assert state.zone("sat").parked_since is None


def test_known_residual_exploit_parks_when_load_covered():
    satisfied, hot, state = _two_zone_setup(
        park_residuals=True, park_extraction_w=150.0, standing_load_w=180.0
    )
    decision = tick([satisfied, hot], state)
    cmd = find_cmd(decision, "sat")
    assert holding(cmd)


def test_known_residual_not_parked_when_load_too_big():
    satisfied, hot, state = _two_zone_setup(
        park_residuals=True, park_extraction_w=50.0, standing_load_w=400.0
    )
    decision = tick([satisfied, hot], state)
    cmd = find_cmd(decision, "sat")
    assert not holding(cmd)


def test_no_park_without_running_sibling():
    # Compressor would stop anyway: parking has no basis, plain off.
    satisfied = make_zone("sat", 23.0, is_on=True)
    state = warmed_state([satisfied])
    tick([satisfied], state)
    assert state.zone("sat").parked_since is None


def test_shed_zone_never_parks():
    satisfied, hot, state = _two_zone_setup()
    state.shed["sat"] = NOW
    tick([satisfied, hot], state)
    assert state.zone("sat").parked_since is None


def test_park_learning_disabled_falls_back_to_off():
    settings = Settings(hvac_mode=MODE_COOL, target=23.0, park_learning=False)
    satisfied, hot, state = _two_zone_setup()
    tick([satisfied, hot], state, settings=settings)
    assert state.zone("sat").parked_since is None


# --- controller: parked-state lifecycle ---------------------------------------


def test_parked_zone_released_after_probe_window():
    satisfied, hot, state = _two_zone_setup()
    tick([satisfied, hot], state)  # enters probe park at NOW
    later = NOW + holds.PARK_PROBE_S + 60.0
    state.zone("sat").last_cmd = later - 3600.0
    tick([satisfied, hot], state, now=later)
    assert state.zone("sat").parked_since is None  # probe over, released to off


def test_parked_zone_reenters_demand_when_out_of_band():
    satisfied, hot, state = _two_zone_setup(
        park_residuals=True, park_extraction_w=200.0, standing_load_w=100.0
    )
    tick([satisfied, hot], state)  # exploitation park
    assert state.zone("sat").parked_since is not None
    later = NOW + holds.PARK_MIN_DWELL_S + 60.0
    warm = make_zone("sat", 26.0, is_on=True, park_residuals=True, park_extraction_w=200.0)
    state.zone("sat").last_cmd = later - 3600.0
    decision = tick([warm, hot], state, now=later)
    assert state.zone("sat").parked_since is None
    cmd = find_cmd(decision, "sat")
    assert cmd is not None and not holding(cmd) and cmd.track_delta is not None
    # A credible large excursion goes straight to the gentle chase, no deeper.
    assert cmd.head_depth_k == -head_depth.TRACK_DELTA_DEFAULT_K
    assert decision.diag["modulation"]["sat"]["reason"] == "large_excursion"


def test_parked_zone_does_not_refresh_from_live_internal_on_spacing():
    """Park hold is frozen; spacing must not re-ride a falling internal sensor.

    Old contract expected ``setpoint re-rides internal`` every 180 s — that
    is the West 22.9→21.0 descending ladder. Depth steps still emit via
    force (see test_margin_escalates_while_room_keeps_cooling).
    """
    satisfied, hot, state = _two_zone_setup(
        park_residuals=True, park_extraction_w=200.0, standing_load_w=100.0
    )
    tick([satisfied, hot], state)
    later = NOW + tick_context.COMMAND_SPACING_S + 10.0
    drifted = make_zone(
        "sat",
        23.0,
        is_on=True,
        park_residuals=True,
        park_extraction_w=200.0,
        standing_load_w=100.0,
        heads=(drifting_head("climate.sat"),),
    )
    decision = tick([drifted, hot], state, now=later)
    assert find_cmd(decision, "sat") is None


def test_park_hold_survives_three_spacing_ticks_with_falling_internal():
    satisfied, hot, state = _two_zone_setup(
        park_residuals=True, park_extraction_w=200.0, standing_load_w=100.0
    )
    tick([satisfied, hot], state)
    for i in range(1, 4):
        later = NOW + i * (tick_context.COMMAND_SPACING_S + 10.0)
        drifted = make_zone(
            "sat",
            23.0,
            is_on=True,
            park_residuals=True,
            park_extraction_w=200.0,
            standing_load_w=100.0,
            heads=(drifting_head("climate.sat"),),
        )
        decision = tick([drifted, hot], state, now=later)
        assert find_cmd(decision, "sat") is None


# --- overcorrection, margin escalation, heating symmetry -----------------------


def test_parked_zone_released_when_pushed_through_far_edge():
    """Non-idling head out-cools the load: release only below lo - buffer
    (at the floor itself must survive — that is the field bug)."""
    satisfied, hot, state = _two_zone_setup(
        park_residuals=True, park_extraction_w=400.0, standing_load_w=100.0
    )
    tick([satisfied, hot], state)
    assert state.zone("sat").parked_since is not None
    soon = NOW + 120.0  # well inside PARK_MIN_DWELL_S
    # Band lo = target - band_k = 22.3; at the floor the session must live.
    at_floor = make_zone("sat", 22.3, is_on=True, park_residuals=True, park_extraction_w=400.0)
    state.zone("sat").last_cmd = soon - 3600.0
    tick([at_floor, hot], state, now=soon)
    assert state.zone("sat").parked_since is not None
    # Past the buffer: release immediately (sibling still alive, off allowed).
    frozen = make_zone(
        "sat",
        22.3 - band_edges.PARK_OVERCOOL_BUFFER_K - 0.05,
        is_on=True,
        park_residuals=True,
    )
    later = soon + 60.0
    state.zone("sat").last_cmd = later - 3600.0
    decision = tick([frozen, hot], state, now=later)
    assert state.zone("sat").parked_since is None
    cmd = find_cmd(decision, "sat")
    assert not holding(cmd)


def test_margin_escalates_while_room_keeps_cooling():
    satisfied, hot, state = _two_zone_setup(
        park_residuals=True, park_extraction_w=200.0, standing_load_w=100.0
    )
    tick([satisfied, hot], state)
    assert state.zone("sat").park_margin == head_depth.PARK_MARGIN_K
    # Room fell 0.2 K but is still inside the band: deepen, stay parked.
    cooler = make_zone(
        "sat",
        23.0 - 0.2,
        is_on=True,
        park_residuals=True,
        park_extraction_w=200.0,
        standing_load_w=100.0,
    )
    # Not on 0.2 K within the response wait (it used to step every minute).
    tick([cooler, hot], state, now=NOW + tick_context.COMMAND_SPACING_S + 10.0)
    assert state.zone("sat").park_margin == head_depth.PARK_MARGIN_K
    later = NOW + modulation.RESPONSE_WAIT_DEFAULT_S
    decision = tick([cooler, hot], state, now=later)
    assert state.zone("sat").park_margin == head_depth.PARK_MARGIN_K + head_depth.PARK_MARGIN_STEP_K
    assert state.zone("sat").park_preferred == state.zone("sat").park_margin
    cmd = find_cmd(decision, "sat")
    assert holding(cmd)
    assert cmd.head_depth_k == state.zone("sat").park_margin


def test_next_park_starts_slightly_below_preferred():
    """Entry undershoots preferred by one step (still >= PARK_MARGIN_K)."""
    satisfied, hot, state = _two_zone_setup(
        park_residuals=True,
        park_extraction_w=200.0,
        standing_load_w=100.0,
        park_preferred_margin_k=2.0,
    )
    decision = tick([satisfied, hot], state)
    cmd = find_cmd(decision, "sat")
    assert holding(cmd)
    expected = 2.0 - hold_limits.PARK_ENTRY_UNDERSHOOT_K
    assert cmd.head_depth_k == expected
    assert state.zone("sat").park_margin == expected
    assert state.zone("sat").park_preferred == 2.0  # memory unchanged at entry


def test_entry_undershoot_floors_at_park_minimum():
    satisfied, hot, state = _two_zone_setup(
        park_residuals=True,
        park_extraction_w=200.0,
        standing_load_w=100.0,
        park_preferred_margin_k=head_depth.PARK_MARGIN_K,  # already at floor
    )
    decision = tick([satisfied, hot], state)
    cmd = find_cmd(decision, "sat")
    assert cmd is not None and cmd.head_depth_k == head_depth.PARK_MARGIN_K


def test_margin_change_refreshes_immediately():
    """A decided step is issued the same tick, never held for COMMAND_SPACING_S."""
    satisfied, hot, state = _two_zone_setup(
        park_residuals=True, park_extraction_w=200.0, standing_load_w=100.0
    )
    tick([satisfied, hot], state)
    later = NOW + modulation.RESPONSE_WAIT_DEFAULT_S
    state.zone("sat").last_cmd = later - 60.0  # spacing not yet elapsed
    cooler = make_zone(
        "sat",
        23.0 - 0.2,
        is_on=True,
        park_residuals=True,
        park_extraction_w=200.0,
        standing_load_w=100.0,
    )
    decision = tick([cooler, hot], state, now=later)
    cmd = find_cmd(decision, "sat")
    assert holding(cmd)
    assert cmd.head_depth_k == head_depth.PARK_MARGIN_K + head_depth.PARK_MARGIN_STEP_K


def test_park_head_anchor_does_not_chase_positive_depth():
    """Positive park depth must not re-anchor to a falling internal sensor.

    Old contract followed internal 27->24 within a tick; that descending
    ladder is what took West 22.9->21.0 in 8 min (a fan cannot do -14 K/h).
    Chase (negative depth) still re-anchors - see test_chase_head_anchor.
    """
    satisfied, hot, state = _two_zone_setup(
        park_residuals=True, park_extraction_w=200.0, standing_load_w=100.0
    )
    tick([satisfied, hot], state)
    drifted = make_zone(
        "sat",
        23.0,
        is_on=True,
        park_residuals=True,
        park_extraction_w=200.0,
        standing_load_w=100.0,
        heads=(drifting_head("climate.sat"),),
    )
    later = NOW + tick_context.HEAD_REANCHOR_MIN_S + 1.0
    state.zone("sat").last_cmd = NOW  # well inside COMMAND_SPACING_S
    decision = tick([drifted, hot], state, now=later)
    assert find_cmd(decision, "sat") is None


def test_chase_head_anchor_drift_refreshes_before_spacing():
    zone = make_zone("hot", 25.0, is_on=True, heads=(drifting_head("climate.hot"),))
    state = ControllerState()
    state.zone("hot").last_cmd = NOW
    later = NOW + tick_context.HEAD_REANCHOR_MIN_S + 1.0
    assert tick_context._depth_command_due(state, "hot", later, zone, -0.5, MODE_COOL)
    assert not tick_context._depth_command_due(state, "hot", later, zone, 3.0, MODE_COOL)


def test_margin_exhaustion_holds_at_ceiling():
    """At DEPTH_MAX / COP ceiling, over-hold stays keep-temp (no soft-idle)."""
    satisfied, hot, state = _two_zone_setup(
        park_residuals=True, park_extraction_w=200.0, standing_load_w=100.0
    )
    tick([satisfied, hot], state)
    state.zone("sat").setting = HeadSetting(head_depth.PARK_MARGIN_MAX_K)
    state.zone("sat").park_ref = 23.0
    cooler = make_zone(
        "sat",
        23.0 - 0.2,
        is_on=True,
        park_residuals=True,
        park_extraction_w=200.0,
        standing_load_w=100.0,
    )
    tick([cooler, hot], state, now=NOW + 60.0)
    assert state.zone("sat").parked_since is not None
    assert state.zone("sat").head_depth_k == head_depth.PARK_MARGIN_MAX_K


def test_margin_relaxes_when_room_drifts_back():
    satisfied, hot, state = _two_zone_setup(
        park_residuals=True, park_extraction_w=200.0, standing_load_w=100.0
    )
    tick([satisfied, hot], state)
    state.zone("sat").setting = HeadSetting(2.0)
    state.zone("sat").park_ref = 23.0
    warmer = make_zone(
        "sat",
        23.0 + 0.2,
        is_on=True,
        park_residuals=True,
        park_extraction_w=200.0,
        standing_load_w=100.0,
    )
    tick([warmer, hot], state, now=NOW + modulation.RESPONSE_WAIT_DEFAULT_S)
    assert state.zone("sat").park_margin == 1.5
    assert state.zone("sat").head_depth_k == 1.5


def test_heating_park_entry_and_far_edge_release():
    """Heat: satisfied zone parks while a cold sibling runs; pushing past
    band hi releases immediately (symmetric to cool far-edge)."""
    from custom_components.adaptive_comfort.core.types import MODE_HEAT

    settings = Settings(hvac_mode=MODE_HEAT, target=23.0, coordination=False)
    # Above center → not a heat helper; in-band → not demand → park candidate.
    satisfied = make_zone(
        "sat",
        23.6,
        is_on=True,
        park_residuals=True,
        park_extraction_w=200.0,
        standing_load_w=100.0,
    )
    cold = make_zone("cold", 19.0, is_on=True)  # sibling keeps compressor on
    state = warmed_state([satisfied, cold])
    decision = tick([satisfied, cold], state, settings=settings)
    cmd = find_cmd(decision, "sat")
    assert holding(cmd)
    assert state.zone("sat").parked_since is not None

    # Overheat past band hi (center 23 ± 0.7 → hi 23.7): release immediately.
    soon = NOW + 120.0
    hot_room = make_zone("sat", 27.0, is_on=True, park_residuals=True, park_extraction_w=200.0)
    state.zone("sat").last_cmd = soon - 3600.0
    decision = tick([hot_room, cold], state, settings=settings, now=soon)
    assert state.zone("sat").parked_since is None
    cmd = find_cmd(decision, "sat")
    assert not holding(cmd)


def test_heating_margin_escalates_while_room_keeps_warming():
    from custom_components.adaptive_comfort.core.types import MODE_HEAT

    settings = Settings(hvac_mode=MODE_HEAT, target=23.0, coordination=False)
    # Stay inside band (hi = 23.7) while still rising enough to escalate.
    satisfied = make_zone(
        "sat",
        23.3,
        is_on=True,
        park_residuals=True,
        park_extraction_w=200.0,
        standing_load_w=100.0,
    )
    cold = make_zone("cold", 19.0, is_on=True)
    state = warmed_state([satisfied, cold])
    tick([satisfied, cold], state, settings=settings)
    entry = state.zone("sat").park_margin
    warmer = make_zone(
        "sat",
        23.3 + 0.2,
        is_on=True,
        park_residuals=True,
        park_extraction_w=200.0,
        standing_load_w=100.0,
    )
    tick([warmer, cold], state, settings=settings, now=NOW + 60.0)
    assert state.zone("sat").park_margin == entry  # paced: not within the wait
    later = NOW + modulation.RESPONSE_WAIT_DEFAULT_S
    decision = tick([warmer, cold], state, settings=settings, now=later)
    assert state.zone("sat").park_margin == entry + head_depth.PARK_MARGIN_STEP_K
    cmd = find_cmd(decision, "sat")
    assert holding(cmd)
    assert cmd.head_depth_k == state.zone("sat").park_margin


# --- field-bug regressions: floor entry, probe budget, run-out ------------------


def test_park_entered_at_band_floor_survives():
    """Zones exit demand AT the floor, so entry temp == lo must not trip the
    overcorrection release (the field failure: every probe died in one tick)."""
    satisfied, hot, state = _two_zone_setup(satisfied_temp=23.0)
    tick([satisfied, hot], state)
    assert state.zone("sat").parked_since is not None
    # Next tick, same temperature (at/near the floor, inside the buffer):
    later = NOW + 65.0
    tick([satisfied, hot], state, now=later)
    assert state.zone("sat").parked_since is not None, "buffer must keep floor-parked zones alive"


def test_stillborn_probe_charges_retry_not_budget():
    satisfied, hot, state = _two_zone_setup()
    tick([satisfied, hot], state)  # probe park, park_samples == 0
    assert state.zone("sat").park_probe_entry is not None
    # Probe window elapses with zero observations gathered:
    later = NOW + holds.PARK_PROBE_S + 60.0
    state.zone("sat").last_cmd = later - 3600.0
    tick([satisfied, hot], state, now=later)
    assert state.zone("sat").parked_since is None
    assert state.zone("sat").last_park_probe is None, "no observations -> budget unchanged"
    assert state.zone("sat").last_park_abort == later
    # Immediately satisfied again: retry clock blocks a new probe...
    tick([satisfied, hot], state, now=later + 120.0)
    assert state.zone("sat").parked_since is None
    # ...but after the short retry interval a new probe is allowed (the zone
    # has run again in the meantime, so it is on and past min_on).
    retry_at = later + holds.PARK_PROBE_RETRY_S + 60.0
    state.zone("sat").on = True
    state.zone("sat").since = retry_at - 3600.0
    state.zone("sat").last_cmd = retry_at - 3600.0
    tick([satisfied, hot], state, now=retry_at)
    assert state.zone("sat").parked_since is not None


def test_observed_probe_charges_budget():
    satisfied, hot, state = _two_zone_setup()
    tick([satisfied, hot], state)  # probe park at samples == 0
    later = NOW + holds.PARK_PROBE_S + 60.0
    observed = make_zone("sat", 23.0, is_on=True, park_samples=4)
    state.zone("sat").last_cmd = later - 3600.0
    tick([observed, hot], state, now=later)
    assert state.zone("sat").parked_since is None
    assert state.zone("sat").last_park_probe == later
    assert state.zone("sat").last_park_abort is None


def test_park_ok_now_keep_temp_only():
    hot = make_zone("hot", 27.0)
    ok = make_zone("ok", 23.0)
    assert band_edges._park_ok_now(hot, 21.8, 23.2, MODE_COOL) is False
    assert band_edges._park_ok_now(ok, 21.8, 23.2, MODE_COOL) is True


def test_runout_zone_parks_for_free_observation():
    """Plant min_on still running: satisfied zone residual-parks (no sibling
    needed). Zone chatter is short; the compressor run clock is what holds."""
    zone = make_zone("z1", 23.0, is_on=True, head_mode=MODE_COOL)
    state = ControllerState()
    state.zone("z1").on = True
    state.zone("z1").since = NOW - 300.0  # zone chatter cleared
    state.plant_compress_since = NOW - 300.0
    state.mode_since = NOW - 24 * 3600.0
    snap = make_snapshot([zone], now=NOW, p_ac=400.0, compression_floor_w=75.0)
    decision = controller.tick(snap, state)
    cmd = find_cmd(decision, "z1")
    assert holding(cmd)
    assert state.zone("z1").parked_since is not None
    assert state.zone("z1").park_probe_entry is None  # free: no budget involved


def test_runout_does_not_park_while_still_hot():
    """Unfinished pull-down: mode idle + min_on must not fan-type park a hot room."""
    zone = make_zone("z1", 27.0, is_on=True, head_mode=MODE_COOL)
    zone.free_float = tuple([22.5] * 24)  # mode drops idle; room still hot
    state = ControllerState(mode=MODE_COOL, mode_since=0.0)
    state.zone("z1").on = True
    state.zone("z1").since = NOW - 300.0
    decision = tick([zone], state)
    assert state.zone("z1").parked_since is None
    cmd = find_cmd(decision, "z1")
    assert not holding(cmd)


def test_runout_park_survives_probe_window_while_min_on_blocks():
    zone = make_zone("z1", 23.0, is_on=True, head_mode=MODE_COOL)
    state = ControllerState()
    state.zone("z1").on = True
    state.zone("z1").since = NOW - 60.0
    state.plant_compress_since = NOW - 60.0
    state.mode_since = NOW - 24 * 3600.0
    snap = make_snapshot([zone], now=NOW, p_ac=400.0, compression_floor_w=75.0)
    controller.tick(snap, state)
    # Probe window elapses but plant min_on still owes runtime:
    later = NOW + holds.PARK_PROBE_S + 30.0
    state.zone("z1").last_cmd = later - 3600.0
    snap2 = make_snapshot(
        [make_zone("z1", 23.0, is_on=True, head_mode=MODE_COOL)],
        now=later,
        p_ac=400.0,
        compression_floor_w=75.0,
    )
    controller.tick(snap2, state)
    assert state.zone("z1").parked_since is not None, "plant min_on active -> stay parked"


def test_runout_park_releases_when_off_allowed_and_no_sibling():
    zone = make_zone("z1", 23.0, is_on=True, head_mode=MODE_COOL)
    state = ControllerState()
    state.zone("z1").on = True
    state.zone("z1").since = NOW - 300.0
    state.mode_since = NOW - 24 * 3600.0
    tick([zone], state)
    # Past min_on and past dwell, no sibling wants on: release to off.
    later = NOW + 1500.0  # 25 min after zone_since: min_on satisfied
    state.zone("z1").last_cmd = later - 3600.0
    tick([make_zone("z1", 23.0, is_on=True, head_mode=MODE_COOL)], state, now=later)
    assert state.zone("z1").parked_since is None


def test_runout_falls_back_to_min_delta_when_park_learning_off():
    from custom_components.adaptive_comfort.core.types import MODE_AUTO

    settings = Settings(hvac_mode=MODE_AUTO, target=23.0, park_learning=False)
    zone = make_zone("z1", 23.0, is_on=True, head_mode=MODE_COOL)
    state = ControllerState()
    state.zone("z1").on = True
    # Inside zone chatter: off blocked; park_learning off → tracked runout.
    state.zone("z1").since = NOW - 60.0
    state.mode_since = NOW - 24 * 3600.0
    snap = HouseSnapshot(now_ts=NOW, local_hour=12.0, settings=settings, zones=[zone], t_out=23.0)
    decision = controller.tick(snap, state)
    cmd = find_cmd(decision, "z1")
    if decision.state.mode not in ("cool", "heat"):
        assert cmd is not None and cmd.reason == "runout"
        assert cmd.track_delta == head_depth.TRACK_DELTA_MIN_K
    else:
        assert not holding(cmd)


# --- power-gated observation and hysteresis learning ---------------------------


def test_solo_park_distinguishes_interval_compression_from_current_duty():
    from custom_components.adaptive_comfort.core.park import ParkObservation, park_observation

    # A single below-floor tick proves nothing about the fit.
    assert park_observation(
        solo=True, settled_compressing=False, extraction_w=250.0
    ) == ParkObservation(None, False)
    assert park_observation(
        solo=True, settled_compressing=False, extraction_w=250.0, interval_compressing=False
    ) == ParkObservation(0.0, False)
    # A cycling interval stands even on a below-floor tick or during an edge.
    for settled in (True, False, None):
        assert park_observation(
            solo=True, settled_compressing=settled, extraction_w=250.0, interval_compressing=True
        ) == ParkObservation(250.0, settled)
    # A delayed fit from a fan-only interval cannot borrow a later start.
    assert park_observation(
        solo=True, settled_compressing=True, extraction_w=250.0, interval_compressing=False
    ) == ParkObservation(0.0, True)
    # Compressing without a fresh fit is duty-only, never a fake 0 W active sample.
    assert park_observation(
        solo=True, settled_compressing=True, extraction_w=None
    ) == ParkObservation(None, True)
    # Unsettled or unqualified evidence teaches nothing (no thermal fallback).
    assert park_observation(solo=True, settled_compressing=None, extraction_w=250.0) is None


def test_shared_park_is_judged_by_fresh_extraction_only():
    from custom_components.adaptive_comfort.core.park import (
        IDLE_MAX_W,
        ParkObservation,
        park_observation,
    )

    assert park_observation(
        solo=False, settled_compressing=True, extraction_w=10.0
    ) == ParkObservation(10.0, False)
    assert park_observation(
        solo=False, settled_compressing=False, extraction_w=200.0
    ) == ParkObservation(200.0, True)
    assert park_observation(
        solo=False, settled_compressing=True, extraction_w=IDLE_MAX_W
    ) == ParkObservation(IDLE_MAX_W, False)
    assert park_observation(solo=False, settled_compressing=True, extraction_w=None) is None


def test_extraction_is_measured_in_the_park_direction():
    from custom_components.adaptive_comfort.core.park import extraction_w

    assert extraction_w(-300.0, MODE_COOL) == 300.0
    assert extraction_w(300.0, MODE_COOL) == 0.0  # warming while cooling: none
    assert extraction_w(300.0, MODE_HEAT) == 300.0
    assert extraction_w(-300.0, MODE_HEAT) == 0.0


def test_observe_files_duty_only_and_full_samples():
    from custom_components.adaptive_comfort.core.park import ParkObservation

    est = ParkEstimator()
    est.observe(ParkObservation(None, True), 1.0)
    assert est.samples == 0 and est.extraction_w is None  # duty only
    est.observe(ParkObservation(200.0, True), 1.0)
    assert est.samples == 1 and est.extraction_w == 200.0


def test_mode_parks_keep_heat_and_cool_evidence_apart():
    from custom_components.adaptive_comfort.core.park import ModeParks, ParkObservation

    parks = ModeParks()
    assert parks.active_mode == MODE_COOL
    parks.active.observe(ParkObservation(300.0, True), 1.0)
    assert parks.select(MODE_HEAT) is True
    assert parks.select(MODE_HEAT) is False
    assert parks.select("fan_only") is False and parks.active_mode == MODE_HEAT
    assert parks.active.samples == 0  # heat starts from its own evidence
    restored = ModeParks.from_dict(parks.to_dict())
    assert restored.active_mode == MODE_HEAT
    assert restored.by_mode[MODE_COOL].extraction_w == 300.0
    assert restored.by_mode[MODE_HEAT].samples == 0


def test_mode_parks_keep_pre_split_evidence_for_audit_only():
    from custom_components.adaptive_comfort.core.park import ModeParks

    mixed = ParkEstimator()
    mixed.update(400.0, True, margin_k=1.0)
    parks = ModeParks.from_dict(mixed.to_dict())
    assert parks.legacy == mixed.to_dict()
    assert all(est.samples == 0 for est in parks.by_mode.values())
    again = ModeParks.from_dict(parks.to_dict())
    assert again.legacy == mixed.to_dict()


def test_multi_room_park_exploit_uses_per_room_load():
    """Zone-total standing load must not block exploit when per-head covers it."""
    from custom_components.adaptive_comfort.core.hold_limits import _park_exploit_ok

    # Two rooms: zone load 200 W, sensed-room extraction 120 W covers 100 W/room.
    zone = make_zone(
        "duo",
        23.0,
        n_rooms=2,
        park_residuals=True,
        park_extraction_w=120.0,
        standing_load_w=200.0,
    )
    assert _park_exploit_ok(zone, MODE_COOL) is True
    # Same numbers without n_rooms scaling would have failed (120 < 0.7*200).
    under = make_zone(
        "duo",
        23.0,
        n_rooms=2,
        park_residuals=True,
        park_extraction_w=50.0,
        standing_load_w=200.0,
    )
    assert _park_exploit_ok(under, MODE_COOL) is False


def test_multi_room_zone_parks_and_exploits_with_sibling():
    """Mirrored zone with adequate per-head residual parks when a sibling runs."""
    sat = make_zone(
        "sat",
        23.0,
        is_on=True,
        n_rooms=2,
        park_residuals=True,
        park_extraction_w=150.0,
        standing_load_w=200.0,  # 100 W/room; 150 covers it
    )
    hot = make_zone("hot", 26.0, is_on=True, standing_load_w=200.0)
    state = warmed_state([sat, hot])
    decision = tick([sat, hot], state)
    assert state.zone("sat").parked_since is not None
    cmd = find_cmd(decision, "sat")
    assert holding(cmd)


def test_margin_bins_learn_hysteresis_map():
    from custom_components.adaptive_comfort.core.park import (
        CLASSIFY_MIN_SAMPLES,
        ParkEstimator,
    )

    est = ParkEstimator()
    # Shallow margin: hysteresis keeps re-engaging compression.
    for _ in range(CLASSIFY_MIN_SAMPLES):
        est.update(300.0, True, margin_k=1.0)
    # Deep margin: head is fan-type (no compression).
    for _ in range(CLASSIFY_MIN_SAMPLES):
        est.update(0.0, False, margin_k=2.5)
    assert est.margin_bins["1.0"][1] > 0.7  # compression duty high
    assert est.margin_bins["2.5"][1] < 0.3  # fan-type region
    assert est.fan_type_min_margin_k() == 2.5
    assert est.fan_only_ratio is not None and 0.3 < est.fan_only_ratio < 0.7


def test_margin_bins_round_trip():
    from custom_components.adaptive_comfort.core.park import ParkEstimator

    est = ParkEstimator()
    for _ in range(8):
        est.update(150.0, True, margin_k=1.4)  # bins to "1.5"
    restored = ParkEstimator.from_dict(est.to_dict())
    assert "1.5" in restored.margin_bins
    assert restored.margin_bins["1.5"][2] == 8


def test_margin_bin_edges():
    from custom_components.adaptive_comfort.core.park import margin_bin

    assert margin_bin(None) is None
    assert margin_bin(1.0) == "1.0"
    assert margin_bin(1.24) == "1.0"
    assert margin_bin(1.26) == "1.5"
    assert margin_bin(3.0) == "3.0"


def test_control_state_key():
    from custom_components.adaptive_comfort.core.cop import activity_state, control_state_key
    from custom_components.adaptive_comfort.core.power import HeadActivity
    from custom_components.adaptive_comfort.core.types import STATE_COOLING, STATE_STANDBY

    assert control_state_key(True, False) == "conditioning"
    assert control_state_key(False, True) == "park"
    assert control_state_key(True, True) == "mixed"
    assert control_state_key(False, False) is None

    def state(depth_k, parked=False, action=STATE_COOLING):
        return activity_state([HeadActivity("z", 1, action, depth_k=depth_k, parked=parked)])

    assert state(-0.5) == "conditioning"
    assert state(0.0) == "conditioning"  # zero hold is not a positive hold
    assert state(1.0) == "park"
    assert state(None, parked=True) == "park"  # depth unknown: the park session decides
    assert state(1.0, action=STATE_STANDBY) is None  # not running: no control state
    assert state(None) == "conditioning"


# --- residual-hold vs fan-type: entry target, live coil-dry, settle bounds -----


def test_residual_hold_margin_prefers_deepest_compressing_bin():
    from custom_components.adaptive_comfort.core.park import ParkEstimator

    est = ParkEstimator()
    # 2.5 K: still meaningfully compressing.
    for _ in range(CLASSIFY_MIN_SAMPLES):
        est.update(300.0, True, margin_k=2.5)
    # 3.0 K: fan-type, no compression.
    for _ in range(CLASSIFY_MIN_SAMPLES):
        est.update(0.0, False, margin_k=3.0)
    assert est.residual_max_margin_k() == 2.5
    assert est.fan_type_min_margin_k() == 3.0
    # Edge bisects between the two to finer-than-0.5 K resolution.
    assert est.residual_edge_k() == 2.75


def test_residual_max_ignores_duty_high_idle_extraction():
    """Sibling house duty must not make a 0 W bin the residual ceiling."""
    est = ParkEstimator()
    for _ in range(CLASSIFY_MIN_SAMPLES):
        est.update(0.0, True, margin_k=3.0)
    for _ in range(CLASSIFY_MIN_SAMPLES):
        est.update(370.0, True, margin_k=0.5)
    assert est.residual_max_margin_k() == 0.5


def test_unknown_extraction_is_not_residual_max():
    est = ParkEstimator()
    for _ in range(CLASSIFY_MIN_SAMPLES):
        est.update(40.0, True, margin_k=1.5)
    assert est.residual_max_margin_k() is None


def test_from_dict_keeps_idle_bins_and_caps_preferred():
    """Idle high-duty bins are ceiling evidence, not deleted on restore.

    Dropping them made ``_mapped_without_residual`` false after restart and
    the hysteresis ceiling returned to DEPTH_MAX (3.0). A latched 3.0
    preferred on an idle-only map would re-enter at 2.5.
    """
    idle_only = ParkEstimator.from_dict(
        {"margin_bins": {"3.0": [0.0, 0.9, 20]}, "preferred_margin_k": 3.0}
    )
    assert "3.0" in idle_only.margin_bins
    assert idle_only.residual_max_margin_k() is None
    assert idle_only.preferred_margin_k == 1.0

    mixed = ParkEstimator.from_dict(
        {"margin_bins": {"3.0": [0.0, 0.38, 20], "0.5": [370.0, 0.9, 20]}}
    )
    assert "3.0" in mixed.margin_bins
    assert mixed.residual_max_margin_k() == 0.5


def test_residual_edge_falls_back_without_a_clean_pair():
    from custom_components.adaptive_comfort.core.park import ParkEstimator

    est = ParkEstimator()
    for _ in range(CLASSIFY_MIN_SAMPLES):
        est.update(300.0, True, margin_k=1.5)
    # Only a compressing bin is known: edge falls back to it.
    assert est.residual_edge_k() == 1.5
    assert est.fan_type_min_margin_k() is None


def test_current_is_fan_type_reads_live_margin_bin():
    from custom_components.adaptive_comfort.core.park import ParkEstimator

    est = ParkEstimator()
    for _ in range(CLASSIFY_MIN_SAMPLES):
        est.update(300.0, True, margin_k=1.5)
    for _ in range(CLASSIFY_MIN_SAMPLES):
        est.update(0.0, False, margin_k=3.0)
    assert est.current_is_fan_type(1.5) is False
    assert est.current_is_fan_type(3.0) is True
    assert est.current_is_fan_type(2.0) is None  # no evidence at that bin
    assert est.current_is_fan_type(None) is None


def test_park_entry_margin_prefers_residual_hold_over_fan_type():
    """Bins show 2.5 K still compressing / 3.0 K fan-type: entry targets the
    residual-hold depth, not the (shallower-cost but non-conditioning)
    fan-type shelf."""
    zone = make_zone(
        "sat",
        23.0,
        park_fan_type_min_margin_k=3.0,
        park_residual_edge_k=2.5,
    )
    state = ControllerState()
    assert hold_limits._park_entry_margin(zone, state) == 2.5
    assert hold_limits._park_preferred(zone, state) == 2.5


def test_park_entry_ignores_fan_margin_without_residual_hold():
    """No residual-hold evidence yet: entry undershoots preferred rather
    than jumping straight to the fan-type shelf."""
    zone = make_zone(
        "sat",
        23.0,
        park_fan_type_min_margin_k=3.0,
        park_preferred_margin_k=2.0,
    )
    state = ControllerState()
    assert hold_limits._park_entry_margin(zone, state) == 2.0 - hold_limits.PARK_ENTRY_UNDERSHOOT_K


def test_fan_type_park_steps_down_within_coil_dry():
    """Fan-type + wet coil: step depth down (continuum), not an immediate off."""
    satisfied, hot, state = _two_zone_setup()
    tick([satisfied, hot], state)  # probe park entered at NOW
    assert state.zone("sat").parked_since is not None
    assert state.zone("sat").head_depth_k >= 1.0
    soon = NOW + 120.0  # well inside dwell/probe window
    state.zone("sat").last_cool = soon - 60.0  # cooled recently -> coil wet
    state.zone("sat").last_cmd = soon - 3600.0
    fan_type_zone = make_zone("sat", 23.0, is_on=True, park_current_is_fan_type=True)
    decision = tick([fan_type_zone, hot], state, now=soon)
    assert "sat" in (decision.diag.get("park_coil_wet_step") or [])
    # One step from entry (≥1.0): still parked at a shallower positive depth,
    # or released once depth left positive hysteresis.
    depth = state.zone("sat").head_depth_k
    if state.zone("sat").parked_since is not None:
        assert depth is not None and depth < head_depth.PARK_MARGIN_K + 1e-9
        cmd = find_cmd(decision, "sat")
        assert holding(cmd)
    else:
        cmd = find_cmd(decision, "sat")
        assert not holding(cmd)


def test_residual_live_session_ignores_coil_dry():
    """A currently-compressing (residual) live session is conditioning, not
    a fan-type hold: COIL_DRY must not force it off."""
    satisfied, hot, state = _two_zone_setup(
        park_residuals=True, park_extraction_w=200.0, standing_load_w=100.0
    )
    tick([satisfied, hot], state)
    assert state.zone("sat").parked_since is not None
    soon = NOW + 120.0
    state.zone("sat").last_cool = soon - 60.0  # coil wet, but session is residual
    state.zone("sat").last_cmd = soon - 3600.0
    residual_zone = make_zone(
        "sat",
        23.0,
        is_on=True,
        park_residuals=True,
        park_extraction_w=200.0,
        standing_load_w=100.0,
        park_current_is_fan_type=False,
    )
    tick([residual_zone, hot], state, now=soon)
    assert state.zone("sat").parked_since is not None  # not released by coil-dry


def test_settle_does_not_blend_toward_overshoot_margin():
    """Out-of-band release is an overshoot/failed hold, not a proven
    residual-hold depth: preferred must not blend toward it. Before this
    fix an undershoot-then-relax sequence could even pull preferred *down*
    on a failed hold."""
    satisfied, hot, state = _two_zone_setup(
        park_residuals=True,
        park_extraction_w=200.0,
        standing_load_w=100.0,
        park_preferred_margin_k=2.0,
    )
    tick([satisfied, hot], state)  # entry undershoots to 1.5
    assert state.zone("sat").park_preferred == 2.0
    soon = NOW + 60.0
    warm = make_zone("sat", 26.0, is_on=True, park_residuals=True, park_extraction_w=200.0)
    state.zone("sat").last_cmd = soon - 3600.0
    tick([warm, hot], state, now=soon)
    assert state.zone("sat").parked_since is None
    assert state.zone("sat").park_preferred == 2.0  # unchanged, not blended down


def test_want_off_undercond_steps_down_past_residual_edge():
    """Soft-deprecate: under-cond step-down floors at PARK_MARGIN_K, not residual_edge."""
    satisfied, hot, state = _two_zone_setup(
        park_residuals=True,
        park_extraction_w=200.0,
        standing_load_w=100.0,
        park_residual_edge_k=2.0,
    )
    tick([satisfied, hot], state)  # entry at the residual-hold edge: 2.0
    assert state.zone("sat").park_margin == 2.0
    warmer = make_zone(
        "sat",
        23.0 + 0.2,
        is_on=True,
        park_residuals=True,
        park_extraction_w=200.0,
        standing_load_w=100.0,
        park_residual_edge_k=2.0,
    )
    tick([warmer, hot], state, now=NOW + modulation.RESPONSE_WAIT_DEFAULT_S)
    assert state.zone("sat").park_margin == 2.0 - head_depth.PARK_MARGIN_STEP_K


def test_unintentional_overshoot_walks_past_idle_shelf():
    """Below lo lifts the mapped idle 0.5 K shelf one step (West field case)."""
    bins = _residual_bins(**{"0.5": 20.0})
    west = make_zone(
        "west",
        20.7,
        is_on=True,
        park_residuals=True,
        park_extraction_w=20.0,
        park_residual_max_margin_k=0.5,
        park_residual_edge_k=0.5,
        park_margin_bins=bins,
        standing_load_w=40.0,
        head_mode=MODE_COOL,
        head_state="cooling",
    )
    hot = make_zone("hot", 26.0, is_on=True, head_mode=MODE_COOL, head_state="cooling")
    settings = Settings(
        hvac_mode=MODE_COOL,
        target=23.0,
        adaptive_blend=0.0,
        band_k=1.0,
        tracking=True,
        park_learning=True,
        multisplit=True,
    )
    state = warmed_state([west, hot])
    state.zone("west").on = True
    state.zone("hot").on = True
    state.zone("west").parked_since = NOW - 600.0
    state.zone("west").setting = HeadSetting(0.5)
    state.zone("west").park_preferred = 0.5
    state.zone("west").park_ref = 21.0
    state.zone("west").depth_changed_ts = NOW - 600.0  # one response wait ago
    state.zone("west").last_cmd = NOW
    later = NOW + tick_context.HEAD_REANCHOR_MIN_S + 1.0
    # Still inside zone chatter: off is forbidden, so below-lo walks instead of
    # releasing (the far-edge test covers off-allowed release).
    state.zone("west").since = later - 60.0
    decision = tick([west, hot], state, now=later, settings=settings)
    assert "west" in decision.diag.get("depth_overshoot_walk", [])
    assert decision.state.zone("west").head_depth_k == 1.0
    assert decision.state.zone("west").parked_since is not None


def test_overshoot_walk_stops_at_fan_type():
    bins = _residual_bins(**{"0.5": 10.0})
    west = make_zone(
        "west",
        20.7,
        is_on=True,
        park_residuals=True,
        park_extraction_w=10.0,
        park_residual_max_margin_k=0.5,
        park_current_is_fan_type=True,
        park_margin_bins=bins,
        standing_load_w=40.0,
        head_mode=MODE_COOL,
    )
    hot = make_zone("hot", 26.0, is_on=True, head_mode=MODE_COOL, head_state="cooling")
    settings = Settings(
        hvac_mode=MODE_COOL,
        target=23.0,
        adaptive_blend=0.0,
        band_k=1.0,
        tracking=True,
        park_learning=True,
        multisplit=True,
    )
    state = warmed_state([west, hot])
    state.zone("west").on = True
    state.zone("hot").on = True
    state.zone("west").parked_since = NOW - 600.0
    state.zone("west").setting = HeadSetting(0.5)
    state.zone("west").park_ref = 21.0
    state.zone("west").last_cmd = NOW
    later = NOW + tick_context.HEAD_REANCHOR_MIN_S + 1.0
    state.zone("west").since = later - 60.0
    decision = tick([west, hot], state, now=later, settings=settings)
    assert decision.state.zone("west").head_depth_k == 0.5


def test_advance_bank_is_not_unintentional_overshoot():
    """COP-advance sitting between tight and wide lo must not walk depth."""
    z_bank = make_zone("z", 21.4)
    z_past = make_zone("z", 20.7)
    assert not band_edges._unintentional_overshoot(
        z_bank, MODE_COOL, 22.0, 24.0, timing="advance", widen_k=0.7
    )
    assert band_edges._unintentional_overshoot(
        z_bank, MODE_COOL, 22.0, 24.0, timing="none", widen_k=0.0
    )
    assert band_edges._unintentional_overshoot(
        z_past, MODE_COOL, 22.0, 24.0, timing="advance", widen_k=0.7
    )


def test_overshoot_walk_lifts_ceiling_without_walk_stays_mapped():
    zone = make_zone(
        "z1",
        20.7,
        park_residuals=True,
        park_extraction_w=20.0,
        park_residual_max_margin_k=0.5,
        park_margin_bins=_residual_bins(**{"0.5": 20.0}),
    )
    assert hold_limits._overshoot_ceiling_k(zone, 0.5, walk=True) == head_depth.PARK_MARGIN_MAX_K
    assert hold_limits._overshoot_ceiling_k(zone, 0.5, walk=False) == 0.5


# --- B1-B5: leftover depth, frozen hold emit, duty-only bins -------------------


def test_clear_park_session_pops_head_depth():
    state = ControllerState()
    state.zone("z1").parked_since = NOW
    state.zone("z1").setting = HeadSetting(1.5)
    state.zone("z1").park_ref = 23.0
    state.zone("z1").setting = HeadSetting(1.5)
    head_depth.release_hold(state, "z1", NOW)
    assert state.zone("z1").head_depth_k is None
    assert state.zone("z1").parked_since is None
    assert state.zone("z1").park_margin is None


def test_head_depth_keeps_chase_floor_distinct_from_hold():
    from custom_components.adaptive_comfort.core.head_depth import HeadDepth

    state = ControllerState()
    hd = HeadDepth(state, "z1")
    state.zone("z1").track_delta = 0.7
    assert hd.chase_floor == -0.5
    synced = hd.sync(1.5)
    assert synced == 1.5
    assert hd.current == 1.5
    assert hd.hold_since is None  # a positive sign is not a kept-loaded session
    assert state.zone("z1").park_margin == 1.5
    assert state.zone("z1").track_delta >= head_depth.TRACK_DELTA_MIN_K
    hd.clear_hold()
    assert hd.current is None
    assert hd.hold_since is None


def test_sync_across_zero_keeps_session_and_end_charges_observed_probe():
    """Crossing zero is not on/off: the session (and its probe) survive the
    sign change; only ``end_session`` charges the probe budget."""
    from custom_components.adaptive_comfort.core.head_depth import HeadDepth

    state = ControllerState()
    zone = make_zone("z1", 23.0, park_samples=4)
    hd = HeadDepth(state, "z1")
    hd.sync(1.5)
    state.zone("z1").parked_since = NOW
    state.zone("z1").park_probe_entry = 0
    state.zone("z1").park_ref = 23.0
    later = NOW + 60.0
    hd.sync(-0.5)
    assert hd.current == -0.5
    assert hd.hold_since == NOW
    assert state.zone("z1").park_margin is None  # the d>0 mirror follows the sign
    assert state.zone("z1").park_probe_entry == 0
    hd.end_session(zone, later)
    assert hd.hold_since is None
    assert hd.current == -0.5  # the depth is kept
    assert state.zone("z1").park_probe_entry is None
    assert state.zone("z1").last_park_probe == later
    assert state.zone("z1").last_park_abort is None


def test_end_session_aborts_stillborn_probe():
    from custom_components.adaptive_comfort.core.head_depth import HeadDepth

    state = ControllerState()
    zone = make_zone("z1", 23.0, park_samples=0)
    hd = HeadDepth(state, "z1")
    hd.sync(1.5)
    state.zone("z1").parked_since = NOW
    state.zone("z1").park_probe_entry = 0
    later = NOW + 60.0
    hd.sync(-0.5)
    assert state.zone("z1").last_park_abort is None
    hd.end_session(zone, later)
    assert hd.current == -0.5
    assert state.zone("z1").last_park_abort == later
    assert state.zone("z1").last_park_probe is None


def test_stale_positive_depth_on_hot_zone_chases():
    """Leftover +depth without a park session must not hold a hot room."""
    bins = _residual_bins(**{"2.0": 200.0})
    zone = make_zone(
        "z1",
        26.0,
        is_on=True,
        park_residuals=True,
        park_extraction_w=200.0,
        park_margin_bins=bins,
        standing_load_w=100.0,
    )
    settings = Settings(
        hvac_mode=MODE_COOL,
        target=23.0,
        adaptive_blend=0.0,
        band_k=1.0,
        tracking=True,
        park_learning=True,
    )
    state = warmed_state([zone])
    state.zone("z1").on = True
    state.zone("z1").setting = HeadSetting(1.5)
    d = tick([zone], state, settings=settings)
    cmd = find_cmd(d, "z1")
    assert cmd is not None
    assert not holding(cmd)
    assert cmd.head_depth_k is not None and cmd.head_depth_k < 0
    assert cmd.reason != "depth_hold"
    assert "z1" not in d.diag.get("parked", [])


def test_stale_positive_depth_in_band_does_not_resurrect_session():
    """Leftover +depth without parked_since must not recreate a hold in-band."""
    zone = replace(
        make_zone(
            "z1",
            22.6,
            is_on=True,
            park_residuals=False,
            standing_load_w=100.0,
        ),
        free_float=tuple([24.5] * 24),
    )
    settings = Settings(
        hvac_mode=MODE_COOL,
        target=23.0,
        adaptive_blend=0.0,
        band_k=1.0,
        tracking=True,
        park_learning=True,
    )
    state = warmed_state([zone])
    state.zone("z1").on = True
    state.zone("z1").setting = HeadSetting(1.5)
    d = tick([zone], state, settings=settings)
    assert state.zone("z1").parked_since is None
    cmd = find_cmd(d, "z1")
    assert not holding(cmd)


def test_park_overcorrected_held_emits():
    """min-on forbids off: rewrite to hold_ceiling must emit (force on rewrite)."""
    satisfied, hot, state = _two_zone_setup(
        park_residuals=True, park_extraction_w=200.0, standing_load_w=100.0
    )
    tick([satisfied, hot], state)
    assert state.zone("sat").parked_since is not None
    state.zone("sat").since = NOW
    state.zone("sat").setting = HeadSetting(1.0)
    cooler = make_zone(
        "sat",
        21.0,
        is_on=True,
        park_residuals=True,
        park_extraction_w=200.0,
        standing_load_w=100.0,
        park_residual_max_margin_k=2.0,
        park_margin_bins=_residual_bins(**{"1.0": 80.0, "2.0": 200.0}),
    )
    later = NOW + modulation.RESPONSE_WAIT_DEFAULT_S
    state.zone("sat").since = later - 60.0  # anti-chatter forbids the off
    d = tick([cooler, hot], state, now=later)
    assert "sat" in d.diag.get("park_overcorrected_held", [])
    cmd = find_cmd(d, "sat")
    assert cmd is not None
    assert holding(cmd)
    # One paced +0.5 step (do not slam to DEPTH_MAX); emitted the same tick.
    assert cmd.head_depth_k == 1.5


def test_pick_depth_unknown_load_duty_only_chases():
    bins = {"1.5": [0.0, 1.0, CLASSIFY_MIN_SAMPLES]}
    depth, tag = pick_depth_k(
        mode=MODE_COOL,
        temp=23.2,
        lo=22.5,
        hi=23.9,
        standing_load_w=None,
        n_rooms=1,
        park_residuals=True,
        margin_bins=bins,
        track_delta=0.5,
    )
    assert depth == -0.5 and tag == "depth_track"


def test_update_duty_skips_virgin_bin_and_keeps_thermal_n():
    est = ParkEstimator()
    est.update_duty(True, margin_k=3.0)
    assert "3.0" not in est.margin_bins
    assert est.samples == 0
    for _ in range(CLASSIFY_MIN_SAMPLES):
        est.update(100.0, True, margin_k=1.5)
    n_before = est.margin_bins["1.5"][2]
    ext_before = est.margin_bins["1.5"][0]
    est.update_duty(False, margin_k=1.5)
    assert est.margin_bins["1.5"][2] == n_before
    assert est.margin_bins["1.5"][0] == ext_before
    assert est.samples == CLASSIFY_MIN_SAMPLES


# -- idle evidence is judged per depth and does not last forever -------------------------


def test_idle_verdict_belongs_to_its_own_depth():
    from custom_components.adaptive_comfort.core.park import depth_is_idle

    idle, useful = [0.0, 0.0, 8], [90.0, 1.0, 8]
    assert depth_is_idle({}, 1.0) is None
    assert depth_is_idle({"1.0": [0.0, 0.0, 1]}, 1.0) is None  # not enough samples
    assert depth_is_idle({"3.5": idle}, 1.0) is False  # a deeper idle proves nothing here
    assert depth_is_idle({"1.0": idle}, 2.0) is True  # less output than an idle depth
    assert depth_is_idle({"1.0": idle, "2.0": useful}, 2.0) is False


def test_idle_at_one_depth_does_not_block_every_depth():
    bins = {"3.5": [0.0, 0.0, 8]}
    zone = make_zone("z", 22.0, is_on=True, park_residuals=False, park_margin_bins=bins)
    assert hold_limits._extraction_none_at_depth(zone, 3.5)
    assert not hold_limits._extraction_none_at_depth(zone, 1.0)
    unmapped = replace(zone, park_margin_bins={})
    assert hold_limits._extraction_none_at_depth(unmapped, 1.0)


def test_idle_evidence_expires_unless_renewed_and_useful_evidence_stays():
    from custom_components.adaptive_comfort.core.park import IDLE_EVIDENCE_MAX_AGE_S as AGE

    est = ParkEstimator()
    for i in range(8):
        est.update(90.0, True, 1.0, NOW + i)
    for i in range(30):
        est.update(0.0, False, 3.5, NOW + i)
    assert est.residuals is False
    est.expire_idle(NOW + AGE - 60.0)
    assert set(est.margin_bins) == {"1.0", "3.5"}
    renewed = ParkEstimator.from_dict(est.to_dict())
    assert renewed.seen == est.seen
    renewed.update(0.0, False, 3.5, NOW + AGE - 60.0)
    est.expire_idle(NOW + AGE + 60.0)
    renewed.expire_idle(NOW + AGE + 60.0)
    assert set(est.margin_bins) == {"1.0"} and est.residuals is None
    assert set(renewed.margin_bins) == {"1.0", "3.5"} and renewed.residuals is False


def test_undated_idle_evidence_starts_ageing_when_first_seen():
    from custom_components.adaptive_comfort.core.park import IDLE_EVIDENCE_MAX_AGE_S as AGE

    est = ParkEstimator()
    for _ in range(8):
        est.update(0.0, False, 2.0)
    assert "seen" not in est.to_dict()  # unchanged store until the clock starts
    est.expire_idle(NOW)
    assert "2.0" in est.margin_bins
    est.seen["2.0"] = NOW + 99 * AGE  # a clock jump cannot protect it
    est.expire_idle(NOW)
    est.expire_idle(NOW + AGE)
    assert "2.0" not in est.margin_bins
