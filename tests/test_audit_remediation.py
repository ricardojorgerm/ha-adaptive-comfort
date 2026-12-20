"""Tests for the runtime-honesty / outdoor / thermal audit remediation."""

from __future__ import annotations

import random
import time

import pytest

from custom_components.adaptive_comfort.core import controller, power
from custom_components.adaptive_comfort.core.fan_assist import WINDOW_GRACE_S, _window_would_help
from custom_components.adaptive_comfort.core.head_depth import quantize_setpoint
from custom_components.adaptive_comfort.core.moisture import MoistureBaseline
from custom_components.adaptive_comfort.core.passive_fit import PRIOR_CONFIGURED, PassiveFit
from custom_components.adaptive_comfort.core.regime import _select_regime
from custom_components.adaptive_comfort.core.rls import RLS
from custom_components.adaptive_comfort.core.thermal import ThermalModel
from custom_components.adaptive_comfort.core.types import (
    MODE_AUTO,
    MODE_COOL,
    MODE_HEAT,
    ControllerState,
    Settings,
)
from tests.test_controller import NOW, make_snapshot, make_zone, warmed_state
from tests.thermal_fixtures import Moisture, trained_model


def test_quantize_setpoint_honours_device_step():
    assert quantize_setpoint(22.4, step=0.5) == 22.5
    assert quantize_setpoint(22.4, step=1.0) == 22.0
    assert quantize_setpoint(22.6, step=1.0) == 23.0
    assert quantize_setpoint(22.4, step=0.0) == 22.5  # invalid → 0.5


def test_baseline_learned_slot_no_median_fallback():
    model = power.BaselineModel()
    for ts in (0, 60, 120, 180):
        model.update(8.0, 300.0, report_ts=ts)
    assert model.value(8.0, fallback=False) == 300.0
    assert model.value(20.0, fallback=False) is None
    assert model.value(20.0, fallback=True) == 300.0


def test_estimated_active_ac_draw_empty_active_ignores_pac():
    assert power.estimated_active_ac_draw_w([], 800.0) == 800.0
    assert power.estimated_active_ac_draw_w([], None) == 0.0


def test_outdoor_airflow_ignores_k_mix():
    model = ThermalModel(30.0, prior=(0.4, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0))
    assert abs(model.outdoor_airflow_m3h(False) - 0.4 * 30.0) < 1e-9
    assert model.outdoor_airflow_m3h(False) < model.airflow_m3h


def test_outdoor_conductance_uses_the_door_regime():
    model = ThermalModel(30.0, prior=(0.15, 0.05, 0.0, 0.0, 0.0, 0.0, 0.0))
    model.fits[True] = PassiveFit((0.5, 0.05, 0.0, 0.0, 0.0, 0.0, 0.0), PRIOR_CONFIGURED)
    assert model.ua_out_w_per_k(False) == pytest.approx(model.c_eff_wh_per_k * 0.15)
    assert model.ua_out_w_per_k(True) == pytest.approx(model.c_eff_wh_per_k * 0.5)


def test_rls_trace_capped_under_weak_excitation():
    rls = RLS(2, lam=0.998, p0=100.0, trace_max=500.0)
    for _ in range(5000):
        # Near-zero phi → weak excitation; forgetting would wind P up.
        rls.update([1e-9, 0.0], 0.0)
    assert rls.trace <= 500.0 + 1e-6


def test_ventilate_blocked_when_t_out_synthetic():
    zone = make_zone("bed", 26.0, standing_load_w=50.0)
    snap = make_snapshot(
        [zone],
        Settings(hvac_mode=MODE_AUTO, auto_regime=True),
        t_out=15.0,
        t_out_synthetic=True,
    )
    centers = {"bed": 22.5}
    assert _select_regime(snap, MODE_COOL, centers) != "ventilate"


def test_window_not_suggested_when_t_out_synthetic():
    zone = make_zone("bed", 25.5, occupied=True)
    assert not _window_would_help(zone, 18.0, MODE_COOL, True, t_out_synthetic=True)
    assert _window_would_help(zone, 18.0, MODE_COOL, True, t_out_synthetic=False)


def test_window_grace_survives_brief_disqualification():
    # Force cool so mode does not fall to off when the zone briefly enters band
    # (off clears window_suggest_* entirely).
    settings = Settings(hvac_mode=MODE_COOL, window_suggest=True, auto_regime=False)
    hot = make_zone("bed", 25.5, occupied=True)
    state = warmed_state([hot])
    controller.tick(make_snapshot([hot], settings, t_out=18.0), state)
    since = state.zone("bed").window_since
    # Leave suggest pool by entering the comfort band.
    cool_enough = make_zone("bed", 22.5, occupied=True)
    controller.tick(
        make_snapshot([cool_enough], settings, t_out=18.0, now=NOW + 60.0),
        state,
    )
    assert state.zone("bed").window_since == since
    assert state.zone("bed").window_out_since is not None
    # Hot again: same since (no re-arm); still inside grace → no cool.
    decision = controller.tick(
        make_snapshot([hot], settings, t_out=18.0, now=NOW + 120.0),
        state,
    )
    assert state.zone("bed").window_since == since
    assert not any(c.hvac_mode == MODE_COOL for c in decision.commands)


def test_window_grace_rearms_after_sustained_out():
    settings = Settings(hvac_mode=MODE_COOL, window_suggest=True, auto_regime=False)
    hot = make_zone("bed", 25.5, occupied=True)
    state = warmed_state([hot])
    controller.tick(make_snapshot([hot], settings, t_out=18.0), state)
    cool_enough = make_zone("bed", 22.5, occupied=True)
    t_leave = NOW + 60.0
    controller.tick(make_snapshot([cool_enough], settings, t_out=18.0, now=t_leave), state)
    assert state.zone("bed").window_out_since is not None
    t_clear = t_leave + WINDOW_GRACE_S + 1.0
    controller.tick(make_snapshot([cool_enough], settings, t_out=18.0, now=t_clear), state)
    assert state.zone("bed").window_since is None
    t2 = t_clear + 60.0
    controller.tick(make_snapshot([hot], settings, t_out=18.0, now=t2), state)
    assert abs(state.zone("bed").window_since - t2) < 1e-6


def test_controller_state_persists_restart_fields():
    st = ControllerState()
    st.zone("a").last_cool = 123.0
    st.zone("a").mode_changes = [1.0, 2.0]
    st.zone("a").park_ref = 24.0
    st.zone("a").fan = True
    st.zone("a").window_since = 50.0
    st.zone("a").window_out_since = 60.0
    st.override_mode = MODE_HEAT
    st.override_since = 999.0
    st.override_zone = "a"
    restored = ControllerState.from_dict(st.to_dict())
    assert restored.zone("a").last_cool == 123.0
    assert restored.zone("a").mode_changes == [1.0, 2.0]
    assert restored.zone("a").park_ref == 24.0
    assert restored.zone("a").fan is True
    assert restored.zone("a").window_since == 50.0
    assert restored.zone("a").window_out_since == 60.0
    assert restored.override_mode == MODE_HEAT
    assert restored.override_since == 999.0
    assert restored.override_zone == "a"
    # An unscoped (pre-A5) override cannot be attributed to a room: dropped.
    legacy = st.to_dict()
    del legacy["override_zone"]
    unscoped = ControllerState.from_dict(legacy)
    assert (unscoped.override_mode, unscoped.override_since) == (None, 0.0)
    st.tevap_blocked = True
    st.tevap_active = {"edge"}
    restored = ControllerState.from_dict(st.to_dict())
    assert restored.tevap_blocked is True
    assert restored.tevap_active == {"edge"}


def test_process_power_events_drops_concurrent_same_ts():
    """Coordinator isolation: concurrent switches must not each learn the step."""
    from custom_components.adaptive_comfort.coordinator import (
        EVENT_SETTLE_S,
        AdaptiveComfortRuntime,
    )
    from custom_components.adaptive_comfort.core.power import DrawEstimator
    from custom_components.adaptive_comfort.core.series import TimeSeries

    rt = AdaptiveComfortRuntime.__new__(AdaptiveComfortRuntime)
    rt.draws = DrawEstimator()
    rt.p_load_series = TimeSeries(horizon_s=3600.0)
    ts = 10_000.0
    for t in range(int(ts - 300), int(ts + 300), 10):
        # Step of ~700 W across the transition.
        rt.p_load_series.append(float(t), 200.0 if t < ts else 900.0)
    rt._pending_events = [
        {"ts": ts, "zone": "a", "mode": MODE_COOL, "event_id": 1},
        {"ts": ts, "zone": "b", "mode": MODE_COOL, "event_id": 2},
    ]
    rt._all_events = [(ts, "a", 1), (ts, "b", 2)]
    AdaptiveComfortRuntime._process_power_events(rt, ts + EVENT_SETTLE_S + 1.0)
    assert rt.draws.draw_w("a", MODE_COOL) is None
    assert rt.draws.draw_w("b", MODE_COOL) is None


def test_process_power_events_learns_solo_transition():
    from custom_components.adaptive_comfort.coordinator import (
        EVENT_SETTLE_S,
        AdaptiveComfortRuntime,
    )
    from custom_components.adaptive_comfort.core.power import DrawEstimator
    from custom_components.adaptive_comfort.core.series import TimeSeries

    rt = AdaptiveComfortRuntime.__new__(AdaptiveComfortRuntime)
    rt.draws = DrawEstimator()
    rt.p_load_series = TimeSeries(horizon_s=3600.0)
    ts = 10_000.0
    for t in range(int(ts - 300), int(ts + 300), 10):
        rt.p_load_series.append(float(t), 200.0 if t < ts else 900.0)
    rt._pending_events = [{"ts": ts, "zone": "a", "mode": MODE_COOL, "event_id": 1}]
    rt._all_events = [(ts, "a", 1)]
    AdaptiveComfortRuntime._process_power_events(rt, ts + EVENT_SETTLE_S + 1.0)
    assert abs(rt.draws.draw_w("a", MODE_COOL) - 700.0) < 1.0


def test_react_should_not_run_in_shed_hysteresis_band():
    """Demand between restore and start must not re-enter controller.tick."""
    from custom_components.adaptive_comfort.coordinator import AdaptiveComfortRuntime
    from custom_components.adaptive_comfort.core.power import DrawEstimator
    from custom_components.adaptive_comfort.core.types import ControllerState, Settings

    rt = AdaptiveComfortRuntime.__new__(AdaptiveComfortRuntime)
    rt.settings = Settings(contracted_kva=3.45, shed_start_pct=0.88, shed_restore_pct=0.75)
    rt.controller_state = ControllerState()
    rt.controller_state.shed["bed"] = NOW
    rt.controller_state.last_shed_action = NOW
    rt.zones = {}
    rt.draws = DrawEstimator()
    rt.p_demand = 2800.0  # between 0.75*3450≈2588 and 0.88*3450≈3036
    rt.grid_over_since = None
    rt.shed_urgent = False
    assert not AdaptiveComfortRuntime._shed_needed_now(rt)
    assert not AdaptiveComfortRuntime._react_should_run_control(rt)


def test_react_runs_on_shed_engage():
    from custom_components.adaptive_comfort.coordinator import AdaptiveComfortRuntime
    from custom_components.adaptive_comfort.core.types import ControllerState, Settings

    rt = AdaptiveComfortRuntime.__new__(AdaptiveComfortRuntime)
    rt.settings = Settings(contracted_kva=3.45, shed_start_pct=0.88)
    rt.controller_state = ControllerState()
    rt.zones = {}
    rt.p_demand = 3200.0
    rt.grid_over_since = time.time() - 6.0
    rt.shed_urgent = False
    assert not AdaptiveComfortRuntime._shed_needed_now(rt)
    rt.grid_over_since = time.time() - 30.0
    assert AdaptiveComfortRuntime._react_should_run_control(rt)


def test_clear_park_unexpressible_charges_abort():
    from custom_components.adaptive_comfort.core.head_depth import release_hold
    from custom_components.adaptive_comfort.core.types import ControllerState

    state = ControllerState()
    state.zone("z").parked_since = NOW
    state.zone("z").park_probe_entry = 0
    release_hold(state, "z", NOW + 10.0)
    assert state.zone("z").parked_since is None
    assert state.zone("z").last_park_abort == NOW + 10.0


def test_honest_pac_positive_without_active_heads():
    assert power.estimate_ac_power(900.0, 300.0) == 600.0
    assert power.estimate_ac_power(200.0, 300.0) == 0.0


def test_rls_still_tracks_with_excitation():
    rng = random.Random(3)
    rls = RLS(1, lam=0.98, trace_max=1e6)
    for _ in range(200):
        rls.update([1.0], 4.0 + rng.gauss(0, 0.01))
    assert abs(rls.theta[0] - 4.0) < 0.15


def test_moisture_restore_drops_legacy_baselines_and_keeps_qualified_evidence():
    from custom_components.adaptive_comfort.coordinator import ZoneRuntime
    from custom_components.adaptive_comfort.core.types import RoomConfig, ZoneConfig

    cfg = ZoneConfig(
        zone_id="z",
        name="z",
        heads=("climate.a",),
        rooms=(RoomConfig(12.0, 2.5),),
    )
    learned = trained_model(days=1.0, moisture=Moisture(), volume_m3=cfg.sensed_room.volume_m3)
    assert learned.moisture.supported
    assert learned.moisture.sources_kg_h == pytest.approx(Moisture().source_kg_h, rel=0.1)
    thermal = learned.to_dict()
    for schema in (1, 2):
        legacy = {"moisture_sources_kg_h": 1.5, "moisture_schema": schema}
        fresh = ZoneRuntime(cfg)
        fresh.restore(legacy)
        assert fresh.model.moisture == MoistureBaseline()
        zone = ZoneRuntime(cfg)
        zone.restore({"thermal": thermal, **legacy})
        assert zone.model.moisture == learned.moisture
    # Schema-1 thermal moisture came from unqualified windows: never restored.
    zone = ZoneRuntime(cfg)
    zone.restore({"thermal": {**thermal, "schema": 1}})
    assert zone.model.moisture == MoistureBaseline()


def test_effective_forecast_reindexes():
    from custom_components.adaptive_comfort.coordinator import AdaptiveComfortRuntime
    from custom_components.adaptive_comfort.core.ambient import (
        AmbientEstimator,
        ForecastRow,
        HourCoverage,
        WeatherForecast,
    )
    from custom_components.adaptive_comfort.core.thermal import DiurnalModel

    runtime = AdaptiveComfortRuntime.__new__(AdaptiveComfortRuntime)
    rows = tuple(ForecastRow(1_000_000.0 + h * 3600.0, 20.0 + h) for h in range(24))
    runtime.weather_forecast = WeatherForecast(rows, fetched_ts=1_000_000.0)
    runtime.ambient = AmbientEstimator()
    runtime.outdoor_diurnal = DiurnalModel()
    runtime.diurnal_coverage = HourCoverage()
    runtime.t_out = 21.5
    # 1.5 h after fetch: index 0 = live t_out; h=1 reads the row times 2.5 h in.
    out = AdaptiveComfortRuntime._effective_forecast(runtime, 1_000_000.0 + 1.5 * 3600.0)
    assert out[0] == 21.5
    assert abs(out[1] - 22.5) < 0.01
