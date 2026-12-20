"""Tracking setpoint control: delta adaptation, refresh cadence, fallbacks."""

from custom_components.adaptive_comfort.core import controller, head_depth, power, tick_context
from custom_components.adaptive_comfort.core.types import (
    MODE_COOL,
    ControllerState,
    HeadObservation,
    HouseSnapshot,
    Settings,
    ZoneSnapshot,
)

NOW = 1_000_000.0


def make_zone(zone_id, temp, is_on=False, **kw):
    return ZoneSnapshot(
        zone_id=zone_id,
        name=zone_id,
        n_rooms=1,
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
        settings=settings or Settings(hvac_mode=MODE_COOL, target=23.0),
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
    snap = make_snapshot(zones, settings=settings, now=now)
    return controller.tick(snap, state)


def find_cmd(decision, zid):
    return next((c for c in decision.commands if c.zone_id == zid), None)


def test_demand_command_carries_track_delta():
    zone = make_zone("z1", 26.0)  # hot room, out of band -> demand
    state = warmed_state([zone])
    decision = tick([zone], state)
    cmd = find_cmd(decision, "z1")
    assert cmd is not None and cmd.hvac_mode == MODE_COOL
    assert cmd.track_delta is not None
    assert head_depth.TRACK_DELTA_MIN_K <= cmd.track_delta <= head_depth.TRACK_DELTA_MAX_K


def test_delta_starts_gentle_and_relaxes_past_target():
    """A start opens at the gentle default chase (it used to deepen to 1.0 on
    the first tick and stick there); past the target the depth eases."""
    zone = make_zone("z1", 26.0)
    state = warmed_state([zone])
    tick([zone], state)
    assert state.zone("z1").track_delta == head_depth.TRACK_DELTA_DEFAULT_K
    started = state.zone("z1").head_depth_k
    assert started == -head_depth.TRACK_DELTA_DEFAULT_K

    # Same zone now cooled past the room-frame setpoint: delta must shrink.
    # Keep zone chatter blocking the off so the head stays in the tracking loop
    # (plant-level min_on is separate; this is the in-run adaptation path).
    cold = make_zone("z1", 22.0, is_on=True)
    later = NOW + 600.0
    state.zone("z1").on = True
    state.zone("z1").since = later - 60.0
    state.zone("z1").last_cmd = later - 3600.0  # spacing satisfied
    tick([cold], state, now=later)
    assert state.zone("z1").head_depth_k > started  # eased toward neutral
    assert state.zone("z1").track_delta >= head_depth.TRACK_DELTA_MIN_K


def test_delta_clamped_to_bounds():
    zone = make_zone("z1", 40.0)  # absurdly hot: repeated deepening
    state = warmed_state([zone])
    for i in range(10):
        state.zone("z1").last_cmd = NOW + i * 600.0 - 3600.0
        zone = make_zone("z1", 40.0, is_on=True)
        state.zone("z1").on = True
        tick([zone], state, now=NOW + i * 600.0)
    assert state.zone("z1").track_delta <= head_depth.TRACK_DELTA_MAX_K


def test_running_zone_gets_refresh_commands_at_spacing():
    zone = make_zone("z1", 26.0, is_on=True)
    state = warmed_state([zone])
    state.zone("z1").last_cmd = NOW - tick_context.COMMAND_SPACING_S - 1.0
    state.zone("z1").last_setpoint = 23.35  # matches band center: no setpoint change
    decision = tick([zone], state)
    cmd = find_cmd(decision, "z1")
    assert cmd is not None, "tracking must refresh even without a setpoint change"
    assert cmd.track_delta is not None


def test_head_anchor_drift_refreshes_before_spacing():
    """Inflated entry internal→SP must re-anchor when the head sensor collapses.

    The adapter flags the head (device SP 26.3 from a 27 °C entry, live
    internal now 24); core re-sends the chase before COMMAND_SPACING_S.
    """
    zone = make_zone(
        "z1",
        26.0,
        is_on=True,
        heads=(
            HeadObservation(
                entity_id="climate.z1",
                available=True,
                selected_mode="cool",
                reported_action="cooling",
                observed_ts=NOW,
                state_since=NOW - 3600.0,
                reanchor_due=True,
            ),
        ),
    )
    state = warmed_state([zone])
    state.zone("z1").on = True
    state.zone("z1").track_delta = 0.7
    state.zone("z1").last_setpoint = 23.35
    # Spacing not elapsed, but re-anchor min has.
    state.zone("z1").last_cmd = NOW - tick_context.HEAD_REANCHOR_MIN_S - 1.0
    decision = tick([zone], state)
    cmd = find_cmd(decision, "z1")
    assert cmd is not None, "head-anchor drift must refresh before COMMAND_SPACING_S"
    assert cmd.head_depth_k is not None or cmd.track_delta is not None


def test_head_anchor_stable_waits_for_spacing():
    # No head flags a re-anchor: wait for COMMAND_SPACING_S.
    zone = make_zone(
        "z1",
        26.0,
        is_on=True,
        heads=(
            HeadObservation(
                entity_id="climate.z1",
                available=True,
                selected_mode="cool",
                reported_action="cooling",
                observed_ts=NOW,
                state_since=NOW - 3600.0,
                reanchor_due=False,
            ),
        ),
    )
    state = warmed_state([zone])
    state.zone("z1").on = True
    state.zone("z1").track_delta = 0.7
    state.zone("z1").last_setpoint = 23.35
    state.zone("z1").last_cmd = NOW - tick_context.HEAD_REANCHOR_MIN_S - 1.0
    decision = tick([zone], state)
    cmd = find_cmd(decision, "z1")
    assert cmd is None, "aligned head anchor must not spam before COMMAND_SPACING_S"


def test_tracking_disabled_yields_no_delta_and_no_refresh():
    settings = Settings(hvac_mode=MODE_COOL, target=23.0, tracking=False)
    zone = make_zone("z1", 26.0, is_on=True)
    state = warmed_state([zone])
    state.zone("z1").last_cmd = NOW - tick_context.COMMAND_SPACING_S - 1.0
    state.zone("z1").last_setpoint = 23.35
    decision = tick([zone], state, settings=settings)
    cmd = find_cmd(decision, "z1")
    assert cmd is None or cmd.track_delta is None


def test_track_delta_state_round_trips():
    state = ControllerState()
    state.zone("z1").track_delta = 1.2
    restored = ControllerState.from_dict(state.to_dict())
    assert restored.zone_values("track_delta") == {"z1": 1.2}


def test_outdoor_band_edges():
    assert power.outdoor_band(None) is None
    assert power.outdoor_band(18.0) == "mild"
    assert power.outdoor_band(25.0) == "warm"
    assert power.outdoor_band(29.9) == "warm"
    assert power.outdoor_band(30.0) == "hot"
