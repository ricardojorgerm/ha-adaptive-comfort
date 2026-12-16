"""Coupled forward model: one grid, one propagator, plans, tails, coupling, uncertainty."""

from __future__ import annotations

import math
from itertools import pairwise

import pytest

from custom_components.adaptive_comfort.core import model as M
from custom_components.adaptive_comfort.core.psychro import humidity_ratio
from custom_components.adaptive_comfort.core.response import (
    Direction,
    TimingPosterior,
    ZoneMode,
    advance,
)
from custom_components.adaptive_comfort.core.thermal import ThermalModel
from custom_components.adaptive_comfort.core.types import UnconditionedRoom
from tests.model_support import (
    OracleRoom,
    heat,
    inputs,
    off,
    oracle,
    passive_for,
    rates,
    started,
    step_target,
    topology,
    zone,
)

HEAT_ON = M.ActionPlan.start(Direction.HEAT, {"a": M.ZoneAction.condition(-1.0)})


def _single(temp: float = 20.0, zones=(), **kw):
    topo = topology([zone("a", 10.0)])
    return started(topo, {"a": temp}, zones, **kw)


# -- grid and plan contracts (M4) --------------------------------------------------------------


@pytest.mark.parametrize(
    "grid",
    [(), (1.0, 2.0), (0.0, 60.0, 60.0), (0.0, -1.0), (0.0, math.nan), (0.0, M.MAX_HORIZON_S + 1)],
)
def test_grid_must_start_now_and_increase(grid):
    model, _ = _single()
    snap = model.snapshot()
    with pytest.raises(ValueError):
        M.forecast(snap, inputs(snap), M.ActionPlan.all_off(), grid)


def test_planning_grid_has_exact_endpoints():
    grid = M.planning_grid(3 * 3600 + 17)
    assert grid[0] == 0.0 and grid[-1] == 3 * 3600 + 17
    assert all(b > a for a, b in pairwise(grid))
    assert grid[1] == 60.0 and 1800.0 in grid and 7200.0 in grid


def test_one_propagator_any_grid_same_answer():
    """Coarse and fine grids agree at shared points; plan steps off-grid are exact."""
    model, _ = _single()
    snap = model.snapshot()
    plan = HEAT_ON.then(1234.0, {"a": M.ZoneAction.off()})
    inp = inputs(snap, M.Profile((0.0, 5400.0), (10.0, 4.0), (0.3, 0.3)))
    fine = M.forecast(
        snap, inp, plan, tuple(float(t) for t in range(0, 7201, 30)), uncertainty=False
    )
    coarse = M.forecast(snap, inp, plan, (0.0, 3600.0, 7200.0), uncertainty=False)
    for t in (3600.0, 7200.0):
        assert coarse.value_at("a", t) == pytest.approx(fine.value_at("a", t), abs=1e-5)
    assert coarse.zones["a"].delivered_wh[-1] == pytest.approx(
        fine.zones["a"].delivered_wh[-1], rel=1e-9
    )
    assert fine.energy_audit_wh < 1e-6 and fine.valid


def test_plan_validation():
    with pytest.raises(ValueError):  # CONDITION without a direction
        M.ActionPlan.start(None, {"a": M.ZoneAction.condition()}).segments(["a"], 600)
    with pytest.raises(ValueError):
        HEAT_ON.then(0.0, {"a": M.ZoneAction.off()}).segments(["a"], 600)
    with pytest.raises(ValueError):
        M.ActionPlan.start(Direction.HEAT, {"zz": M.ZoneAction.off()}).segments(["a"], 600)
    segs = HEAT_ON.then(300.0, direction=Direction.COOL).segments(["a"], 600)
    assert [s.direction for s in segs] == [Direction.HEAT, Direction.COOL]
    assert segs[-1].actions["a"].depth_k == -1.0
    assert M.ZoneAction.condition(-0.74).depth_k == -0.5


# -- independent oracle --------------------------------------------------------------------------


def test_forecast_matches_independent_rk4_oracle_single_zone_start():
    model, _ = _single(20.0)
    snap = model.snapshot()
    response = snap.response("a", Direction.HEAT)
    params = response.params
    target, _ = response.target(ZoneMode.CONDITION, -1.0, None, M.PlantDrive())
    delay = params.command_s + params.activation_s + params.room_delay_s
    storage = snap.storage["a"]
    cap = snap.passive["a"].capacity_wh_k(26.0)
    room = OracleRoom(cap, storage.air_fraction, storage.tau_h, 0.2)
    grid = tuple(float(t) for t in range(0, 7201, 300))
    truth = oracle(
        [room],
        [],
        lambda t: 10.0,
        [20.0, 20.0],
        7200.0,
        delivery={0: (params, step_target(round(delay), target), True)},
    )
    fc = M.forecast(snap, inputs(snap, 10.0), HEAT_ON, grid, uncertainty=False)
    for t, temp in zip(grid, fc.zones["a"].temp_c, strict=True):
        assert temp == pytest.approx(truth[t][0], abs=1e-5), t
    for t, mass in zip(grid, fc.zones["a"].mass_c, strict=True):
        assert mass == pytest.approx(truth[t][1], abs=1e-5), t


def test_forecast_matches_oracle_two_linked_zones_with_outdoor_ramp():
    topo = topology([zone("a", 10.0), zone("b", 20.0)])
    passive = passive_for(topo, a=rates(26.0, 0.2, 0.3), b=rates(52.0, 0.1, 0.1))
    model, _ = started(topo, {"a": 21.0, "b": 17.0}, passive=passive)
    snap = model.snapshot()
    ca, cb = (snap.passive[z].capacity_wh_k(v) for z, v in (("a", 26.0), ("b", 52.0)))
    g = 0.5 * (ca * 0.3 + cb * 0.1)  # support-weighted mean of the two one-sided estimates
    st = snap.storage
    rooms = [
        OracleRoom(ca, st["a"].air_fraction, st["a"].tau_h, 0.2),
        OracleRoom(cb, st["b"].air_fraction, st["b"].tau_h, 0.1),
    ]
    out = M.Profile((0.0, 3600.0, 7200.0), (10.0, 4.0, 4.0), (0.3, 0.3, 0.3))
    truth = oracle(rooms, [(0, 1, g)], out.at, [21.0, 17.0, 21.0, 17.0], 7200.0)
    grid = (0.0, 600.0, 3000.0, 3600.0, 4980.0, 7200.0)
    fc = M.forecast(snap, inputs(snap, out), M.ActionPlan.all_off(), grid, uncertainty=False)
    for k, t in enumerate(grid):
        assert fc.zones["a"].temp_c[k] == pytest.approx(truth[t][0], abs=1e-5)
        assert fc.zones["b"].temp_c[k] == pytest.approx(truth[t][1], abs=1e-5)


def test_constant_equilibrium_is_flat():
    model, _ = _single(10.0)
    snap = model.snapshot()
    fc = M.forecast(
        snap,
        inputs(snap, 10.0),
        M.ActionPlan.all_off(),
        M.planning_grid(4 * 3600),
        uncertainty=False,
    )
    assert max(abs(v - 10.0) for v in fc.zones["a"].temp_c) < 1e-9


def test_mirrored_heat_and_cool_are_sign_symmetric():
    heat_model, _ = _single(20.0, outdoor_c=10.0)
    cool_model, _ = _single(20.0, outdoor_c=30.0)
    heat_post = heat_model.delivery.timing_posterior("a", Direction.HEAT)
    cool_model.delivery.set_timing(
        "a", Direction.COOL, TimingPosterior(list(heat_post.mean), list(heat_post.precision))
    )
    grid = M.planning_grid(3 * 3600)
    hs, cs = heat_model.snapshot(), cool_model.snapshot()
    h = M.forecast(hs, inputs(hs, 10.0), HEAT_ON, grid, uncertainty=False)
    cool_plan = M.ActionPlan.start(Direction.COOL, {"a": M.ZoneAction.condition(-1.0)})
    c = M.forecast(cs, inputs(cs, 30.0), cool_plan, grid, uncertainty=False)
    for a, b in zip(h.zones["a"].temp_c, c.zones["a"].temp_c, strict=True):
        assert a - 20.0 == pytest.approx(-(b - 20.0), abs=1e-9)
    for a, b in zip(h.zones["a"].delivered_wh, c.zones["a"].delivered_wh, strict=True):
        assert a == pytest.approx(-b, abs=1e-9)


# -- delivery timing: pre-start, running, fresh stop (M2) ---------------------------------------


def test_pre_start_waits_for_command_activation_and_room_delay():
    model, _ = _single(20.0)
    snap = model.snapshot()
    params = snap.response("a", Direction.HEAT).params
    delay = params.command_s + params.activation_s + params.room_delay_s
    grid = (0.0, delay - 1.0, delay + 120.0)
    fc = M.forecast(snap, inputs(snap, 20.0), HEAT_ON, grid, uncertainty=False)
    assert fc.zones["a"].delivered_w[1] == 0.0
    assert fc.zones["a"].delivered_w[2] > 0.0


def test_already_running_continues_without_a_new_delay():
    model, _ = _single(20.0, zones=(heat(),))
    snap = model.snapshot()
    assert snap.current_plan().steps[0].actions == (("a", M.ZoneAction.condition(-1.0)),)
    fc = M.forecast(
        snap, inputs(snap, 20.0), snap.current_plan(), (0.0, 60.0, 600.0), uncertainty=False
    )
    d = fc.zones["a"].delivered_w
    assert d[0] > 0.0 and d[1] == pytest.approx(d[0], rel=0.1)  # remaining commitment only


def test_fresh_stop_keeps_its_tail_but_diagnostic_zeroes_it():
    model, feed = _single(20.0, zones=(heat(),))
    model = feed.step(model, {"a": 20.0}, (off(),)).model
    snap = model.snapshot()
    grid = (0.0, 60.0, 300.0, 900.0, 3600.0)
    free = M.forecast(snap, inputs(snap, 10.0), M.ActionPlan.all_off(), grid, uncertainty=False)
    diag = M.passive_drift(snap, inputs(snap, 10.0), grid)
    zt = free.zones["a"]
    assert zt.delivered_w[1] > 0.0  # stop has not reached the room yet / coil discharging
    assert zt.phase[0] is M.Phase.COAST
    assert zt.delivered_wh[-1] > 0.0
    assert all(f >= d - 1e-12 for f, d in zip(zt.temp_c, diag.zones["a"].temp_c, strict=True))
    assert diag.kind is M.TrajectoryKind.PASSIVE_DIAGNOSTIC
    assert all(w == 0.0 for w in diag.zones["a"].delivered_w)
    # Energy: what the tail delivered equals the coil + drive residual at the stop.
    long = M.forecast(
        snap, inputs(snap, 10.0), M.ActionPlan.all_off(), (0.0, 6 * 3600.0), uncertainty=False
    )
    start_residual = M.forecast(
        snap, inputs(snap, 10.0), M.ActionPlan.all_off(), (0.0, 1.0), uncertainty=False
    )
    assert long.zones["a"].residual_wh < 1e-6
    assert long.zones["a"].delivered_wh[-1] > start_residual.zones["a"].residual_wh * 0.99


def test_cooling_stop_keeps_the_cooling_kernel_in_forecast_and_observation():
    cooling = M.ZoneObservation("a", ZoneMode.CONDITION, Direction.COOL, -1.0, True)
    model, feed = _single(20.0, zones=(cooling,), outdoor_c=20.0)
    snap = model.snapshot()
    cooling_params = snap.response("a", Direction.COOL).params
    before_stop = snap.runtime("a").delivery
    stopping = M.forecast(
        snap, inputs(snap, 20.0), M.ActionPlan.all_off(), (0.0, 60.0), uncertainty=False
    )
    expected = before_stop.delivery_k_h(cooling_params)
    capacity = snap.passive["a"].capacity_wh_k(snap.topology.zone_volume("a"))
    assert stopping.zones["a"].delivered_w == pytest.approx((expected * capacity,) * 2)

    stopped = feed.step(model, {}, (off(),)).model
    pending = stopped.state.zones["a"].delivery.pending
    assert [p.at_ts for p in pending] == [feed.ts + cooling_params.room_delay_s]
    coast = feed.step(stopped, {}, (off(),), dt_s=cooling_params.room_delay_s + 60.0).model
    expected_coil = advance(
        before_stop.scheduled(0.0, 0.0, False).due(0.0), cooling_params, 60.0
    ).state
    assert coast.state.zones["a"].delivery.coil_k == pytest.approx(expected_coil.coil_k)


def test_saturated_depth_is_clipped_and_reported():
    model, _ = _single(20.0)
    snap = model.snapshot()
    plan = M.ActionPlan.start(Direction.HEAT, {"a": M.ZoneAction.condition(-2.5)})
    limited = inputs(snap, 10.0, limits={"a": M.ZoneLimits(max_chase_k=1.0)})
    fc = M.forecast(snap, limited, plan, (0.0, 3600.0), uncertainty=False)
    ref = M.forecast(
        snap,
        inputs(snap, 10.0),
        M.ActionPlan.start(Direction.HEAT, {"a": M.ZoneAction.condition(-1.0)}),
        (0.0, 3600.0),
        uncertainty=False,
    )
    assert fc.zones["a"].saturated
    assert fc.zones["a"].temp_c[-1] == pytest.approx(ref.zones["a"].temp_c[-1])
    options = snap.attainable("a", Direction.HEAT, M.ZoneLimits(max_chase_k=1.0))
    assert any(o.saturated for o in options)


# -- coupling, aux boundaries and topology (S9) -------------------------------------------------


def _pair(kmix: float, temps: dict[str, float], door_open_kmix: float | None = None):
    topo = topology([zone("a", 10.0), zone("b", 10.0)])
    passive = passive_for(topo, a=rates(26.0, 0.2, kmix), b=rates(26.0, 0.2, kmix))
    model, _ = started(topo, temps, passive=passive)
    return model.snapshot()


def test_colder_coupled_neighbour_increases_heating_need():
    warm = _pair(0.3, {"a": 21.0, "b": 22.0})
    cold = _pair(0.3, {"a": 21.0, "b": 19.0})
    need_warm = M.required_delivery_k_h(warm, inputs(warm, 10.0), "a")
    need_cold = M.required_delivery_k_h(cold, inputs(cold, 10.0), "a")
    assert need_cold > need_warm > 0.0


def test_decoupled_neighbour_has_no_effect():
    warm = _pair(0.0, {"a": 21.0, "b": 22.0})
    cold = _pair(0.0, {"a": 21.0, "b": 19.0})
    assert M.required_delivery_k_h(cold, inputs(cold, 10.0), "a") == pytest.approx(
        M.required_delivery_k_h(warm, inputs(warm, 10.0), "a"), abs=1e-12
    )


def test_aux_boundary_19_vs_22_and_door_regime():
    topo = topology(
        [zone("a", 10.0)], [UnconditionedRoom("bath", 5.0, "wet", temp_sensor="sensor.bath")]
    )
    tm = ThermalModel(26.0, prior=(0.2, 0.05, 0.0, 0.0, 0.0, 0.0, 0.0))
    from custom_components.adaptive_comfort.core.passive_fit import PRIOR_CONFIGURED, PassiveFit

    tm.fits[True] = PassiveFit((0.2, 0.6, 0.0, 0.0, 0.0, 0.0, 0.0), PRIOR_CONFIGURED)
    passive = {"a": M.PassiveRates.from_thermal(tm)}
    needs = {}
    for aux_c in (19.0, 22.0):
        for door in (False, True):
            model, _ = started(topo, {"a": 21.0}, passive=passive, outdoor_c=10.0)
            feed_aux = M.AuxReading("bath", aux_c)
            obs = M.Observations(
                ts=model.state.filter.ts + 60,
                local_hour=3.0,
                sample_id=99,
                outdoor_c=10.0,
                readings=(M.NodeReading("a", 21.0, 0.1, "src.a"),),
                zones=(M.ZoneObservation("a", M.ZoneMode.OFF, door_open=door),),
                aux=(feed_aux,),
                passive=passive,
            )
            snap = M.observe(model, obs, 60.0).model.snapshot()
            needs[(aux_c, door)] = M.required_delivery_k_h(
                snap, inputs(snap, 10.0, door_open={"a": door}), "a"
            )
    assert needs[(19.0, True)] > needs[(22.0, True)]
    assert needs[(19.0, False)] > needs[(22.0, False)]
    # An open door couples more strongly to the cold bathroom.
    assert needs[(19.0, True)] - needs[(22.0, True)] > needs[(19.0, False)] - needs[(22.0, False)]


def test_missing_aux_telemetry_keeps_learned_contrast_and_widens():
    b = M.AuxBoundary()
    for k in range(10):
        b = b.observed(15.0, 1000.0 + 600 * k, 21.0)
    fresh_mean, fresh_sigma = b.estimate(1000.0 + 600 * 9, 21.0)
    stale_mean, stale_sigma = b.estimate(1000.0 + 600 * 9 + 4 * 3600, 21.0)
    assert fresh_mean == 15.0
    assert stale_mean == pytest.approx(15.0, abs=0.6)  # stays cold without a seasonal constant
    assert stale_sigma > fresh_sigma
    back = b.observed(16.0, 1000.0 + 600 * 9 + 4 * 3600, 21.0)
    assert back.estimate(back.last_ts, 21.0)[0] == 16.0
    # A warm shower (fast rise) does not teach the contrast.
    shower = back.observed(26.0, back.last_ts + 600, 21.0)
    assert shower.contrast.count == back.contrast.count


def test_mirrored_rooms_counted_once_and_flagged_proxy():
    zc = zone("w", 12.0, 10.0)
    agg = topology([zc])
    assert len(agg.nodes) == 1 and agg.nodes[0].proxy
    assert agg.zone_volume("w") == pytest.approx(22.0 * 2.6)
    tied = topology([zc], policy=M.MirrorPolicy.TIED)
    assert [n.node_id for n in tied.nodes] == ["w#0", "w#1"]
    assert tied.zone_volume("w") == pytest.approx(agg.zone_volume("w"))
    assert agg.zone_fingerprint("w") != tied.zone_fingerprint("w")
    model, _ = started(tied, {"w#0": 21.0})
    snap = model.snapshot()
    fc = M.forecast(
        snap,
        inputs(snap),
        M.ActionPlan.start(Direction.HEAT, {"w": M.ZoneAction.condition()}),
        (0.0, 3600.0),
    )
    assert set(fc.nodes) == {"w#0", "w#1"}
    model_a, _ = started(agg, {"w": 21.0})
    fa = M.forecast(
        model_a.snapshot(), inputs(model_a.snapshot()), M.ActionPlan.all_off(), (0.0, 600.0)
    )
    assert fa.zones["w"].proxy and "proxy:w" in fa.reasons


def test_exhaust_fan_raises_outdoor_exchange_only():
    p = rates(26.0, 0.2, 0.15)
    assert p.k_out(True, True) == pytest.approx(2.5 * p.k_out(True, False))
    assert p.k_mix(True, False) == pytest.approx(0.15)
    model, _ = _single(20.0, outdoor_c=10.0)
    snap = model.snapshot()
    vented = M.forecast(
        snap,
        inputs(snap, 10.0, outdoor_exhaust_on={"a": True}),
        M.ActionPlan.all_off(),
        (0.0, 3600.0),
        uncertainty=False,
    )
    still = M.forecast(
        snap, inputs(snap, 10.0), M.ActionPlan.all_off(), (0.0, 3600.0), uncertainty=False
    )
    assert vented.zones["a"].temp_c[-1] < still.zones["a"].temp_c[-1]


# -- inputs ------------------------------------------------------------------------------------


def test_colder_outdoor_never_warms_any_room():
    topo = topology([zone("a", 10.0), zone("b", 15.0)])
    model, _ = started(topo, {"a": 21.0, "b": 19.0})
    snap = model.snapshot()
    grid = M.planning_grid(6 * 3600)
    plan = M.ActionPlan.start(Direction.HEAT, {"a": M.ZoneAction.condition(-1.0)})
    warm = M.forecast(snap, inputs(snap, 12.0), plan, grid, uncertainty=False)
    cold = M.forecast(snap, inputs(snap, 2.0), plan, grid, uncertainty=False)
    for z in ("a", "b"):
        assert all(
            c <= w + 1e-12 for c, w in zip(cold.zones[z].temp_c, warm.zones[z].temp_c, strict=True)
        )


def test_rain_sink_cools_and_dst_shift_moves_local_hour():
    model, _ = _single(20.0)
    snap = model.snapshot()
    dry = M.forecast(
        snap, inputs(snap, 20.0), M.ActionPlan.all_off(), (0.0, 3600.0), uncertainty=False
    )
    wet = M.forecast(
        snap,
        inputs(snap, 20.0, rain_sink_k_h=M.Profile.constant(-0.5)),
        M.ActionPlan.all_off(),
        (0.0, 3600.0),
        uncertainty=False,
    )
    assert wet.zones["a"].temp_c[-1] < dry.zones["a"].temp_c[-1]
    inp = M.FutureInputs(
        local_hour=1.5, outdoor_c=M.Profile.constant(5.0), clock_shifts=((1800.0, -1.0),)
    )
    assert inp.local_hour_at(1700.0) == pytest.approx(1.5 + 1700 / 3600)
    assert inp.local_hour_at(1900.0) == pytest.approx(1.5 + 1900 / 3600 - 1.0)
    with pytest.raises(ValueError):
        M.Profile((0.0, 0.0), (1.0, 2.0))


def test_humidity_removal_then_wet_coil_re_evaporation():
    topo = topology([zone("a", 10.0)])
    model, feed = started(
        topo,
        {"a": 27.0},
        (M.ZoneObservation("a", M.ZoneMode.OFF, rh_pct=65.0),),
        outdoor_c=30.0,
        outdoor_rh=60.0,
    )
    model = feed.step(
        model, {"a": 27.0}, (M.ZoneObservation("a", M.ZoneMode.OFF, rh_pct=65.0),)
    ).model
    snap = model.snapshot()
    w_out = humidity_ratio(30.0, 60.0)
    inp = inputs(snap, 30.0, outdoor_w=M.Profile.constant(w_out))
    cool = M.ActionPlan.start(Direction.COOL, {"a": M.ZoneAction.condition(-1.5)}).then(
        3600.0, {"a": M.ZoneAction.fan()}
    )
    grid = (0.0, 1800.0, 3600.0, 3900.0, 5400.0)
    fc = M.forecast(snap, inp, cool, grid, uncertainty=False)
    zt = fc.zones["a"]
    assert zt.humidity_ratio is not None and zt.rh_pct is not None
    assert zt.humidity_ratio[2] < zt.humidity_ratio[0]  # latent removal while compressing
    assert zt.condensate_kg[2] > 0.0
    assert zt.condensate_kg[4] < zt.condensate_kg[2]  # fan over a wet coil re-evaporates
    assert zt.humidity_ratio[4] > zt.humidity_ratio[2]
    assert all(0.0 < rh <= 100.0 for rh in zt.rh_pct)


# -- uncertainty -------------------------------------------------------------------------------


def test_uncertainty_is_finite_ordered_and_grows_passively():
    model, _ = _single(20.0)
    snap = model.snapshot()
    fc = M.forecast(snap, inputs(snap, 10.0), M.ActionPlan.all_off(), M.planning_grid(4 * 3600))
    zt = fc.zones["a"]
    assert all(math.isfinite(s) and s >= 0.0 for s in zt.sigma_k)
    assert all(
        lo <= t <= hi for lo, t, hi in zip(zt.temp_low_c, zt.temp_c, zt.temp_high_c, strict=True)
    )
    assert zt.sigma_k[-1] > zt.sigma_k[1]


def test_named_scenarios_share_the_forward_function():
    model, _ = _single(20.0)
    snap = model.snapshot()
    grid = (0.0, 3600.0)
    runs = {
        name: M.forecast(snap, inputs(snap, 10.0), HEAT_ON, grid, uncertainty=False, scenario=name)
        for name in M.SCENARIO_NAMES
    }
    assert (
        runs["warm"].zones["a"].temp_c[-1]
        > runs["nominal"].zones["a"].temp_c[-1]
        > runs["cool"].zones["a"].temp_c[-1]
    )
    assert (
        runs["strong_delivery"].zones["a"].temp_c[-1] > runs["weak_delivery"].zones["a"].temp_c[-1]
    )
    assert runs["duty0"].zones["a"].delivered_wh[-1] == 0.0
    with pytest.raises(ValueError):
        M.forecast(snap, inputs(snap, 10.0), HEAT_ON, grid, scenario="bogus")


def test_forecast_never_mutates_the_snapshot_or_model():
    model, _ = _single(20.0, zones=(heat(),))
    before = model.to_dict()
    snap = model.snapshot()
    for _ in range(3):
        M.forecast(snap, inputs(snap, 10.0), M.ActionPlan.all_off(), M.planning_grid(3600))
    assert model.to_dict() == before
    assert snap.state is model.state


class _WestLike(ThermalModel):
    """A fit reporting the field's implausible k_out (2.2 /h) despite admission."""

    def k(self, door_open: bool = False) -> float:
        return 2.2


def test_quarantined_passive_fit_is_labelled():
    west = M.PassiveRates.from_thermal(_WestLike(57.2))
    assert west.quarantine == "implausible_rate"
    topo = topology([zone("a", 10.0)])
    model, _ = started(topo, {"a": 21.0}, passive={"a": west})
    snap = model.snapshot()
    fc = M.forecast(snap, inputs(snap), M.ActionPlan.all_off(), (0.0, 600.0))
    assert "passive_implausible_rate:a" in fc.reasons
    assert not snap.passive_trusted("a")


def test_runtime_is_bounded_for_planning_sized_work():
    import time

    topo = topology(
        [zone("a", 10.0), zone("b", 12.0, 10.0), zone("c", 20.0), zone("d", 8.0)],
        [UnconditionedRoom("hall", 6.0, temp_sensor="sensor.hall")],
    )
    model, _ = started(topo, {"a": 21.0, "b": 20.0, "c": 22.0, "d": 19.0})
    snap = model.snapshot()
    grid = M.planning_grid(8 * 3600)
    plan = M.ActionPlan.start(
        Direction.HEAT, {"a": M.ZoneAction.condition(), "c": M.ZoneAction.condition(0.5)}
    )
    t0 = time.perf_counter()
    fc = M.forecast(snap, inputs(snap, 5.0), plan, grid)
    assert time.perf_counter() - t0 < 2.0
    assert fc.valid and len(fc.grid_s) == len(grid)
