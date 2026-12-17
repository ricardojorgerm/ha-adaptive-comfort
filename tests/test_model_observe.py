"""observe(): bounded state filter, robustness, persistence and scorer handoff."""

from __future__ import annotations

import json
import math
from dataclasses import replace

import pytest

from custom_components.adaptive_comfort.core import model as M
from custom_components.adaptive_comfort.core import predictor as P
from custom_components.adaptive_comfort.core.planning import GateReason, skill_gate
from custom_components.adaptive_comfort.core.response import Direction
from tests.model_support import (
    Feed,
    OracleRoom,
    heat,
    off,
    oracle,
    passive_for,
    started,
    topology,
    zone,
)

TOPO = topology([zone("a", 10.0), zone("b", 12.0)])


def _model(**kw):
    return started(TOPO, {"a": 21.0, "b": 20.0}, **kw)


# -- time, duplicates and bad values ------------------------------------------------------------


def test_first_sample_initialises_and_needs_a_reading():
    update = M.observe(M.HouseModel.create(TOPO), Feed(TOPO, passive_for(TOPO)).sample({}), 0.0)
    assert not update.accepted and update.model.state.filter is None
    model, _ = _model()
    assert model.state.filter is not None
    assert model.state.filter.mean[:2] == (21.0, 20.0)


def test_duplicate_sample_is_ignored():
    model, feed = _model()
    again = M.observe(model, feed.sample({"a": 30.0, "b": 30.0}), 60.0)
    assert again.model is model and again.reasons == ("duplicate_sample",)


@pytest.mark.parametrize("running", [True, False])
def test_held_phase_keeps_existing_drive_without_learning_duty(running):
    model, feed = _model(zones=[heat(compressing=running), off("b")])
    plant = M.PlantObservation(running, Direction.HEAT, phase_held=True)
    held = feed.step(
        model, {"a": 21.0, "b": 20.0}, [heat(compressing=None), off("b")], plant=plant
    ).model
    before, during = model.state.zones["a"], held.state.zones["a"]
    assert during.compressing is running
    assert before.delivery.final_target == during.delivery.final_target
    assert not held.delivery.duty
    resumed = feed.step(held, {"a": 21.0, "b": 20.0}, [heat(compressing=running), off("b")]).model
    assert next(iter(resumed.delivery.duty.values())).total_h == pytest.approx(1 / 60)


def test_nonfinite_and_out_of_range_readings_are_rejected_not_fatal():
    model, feed = _model()
    update = feed.step(model, {"a": math.nan, "b": 1e6})
    assert update.accepted
    assert "reading_rejected:a" in update.reasons and "reading_rejected:b" in update.reasons
    assert all(math.isfinite(v) for v in update.model.state.filter.mean)


@pytest.mark.parametrize("sigma", [math.nan, math.inf, -0.1])
def test_invalid_reading_uncertainty_is_excluded_at_initialisation_and_update(sigma):
    model, feed = _model()
    feed.ts += 60
    feed.k += 1
    obs = feed.sample({"b": 20.0})
    obs = replace(obs, readings=(*obs.readings, M.NodeReading("a", 26.0, sigma)))
    for previous in (M.HouseModel.create(TOPO), model):
        update = M.observe(previous, obs, 60.0)
        assert update.accepted and "reading_rejected:a" in update.reasons
        assert all(i.node_id != "a" for i in update.innovations)
        assert update.model.state.filter.mean[0] < 22.0
        assert math.isfinite(update.model.state.filter.cov[0][0])


def test_unknown_node_and_future_reading_are_reported():
    model, feed = _model()
    feed.ts += 60
    feed.k += 1
    obs = feed.sample({"a": 21.0})
    obs = M.Observations(
        **{
            **obs.__dict__,
            "readings": (
                *obs.readings,
                M.NodeReading("zz", 20.0),
                M.NodeReading("b", 20.0, 0.1, "src.b", obs.ts + 600),
            ),
        }
    )
    update = M.observe(model, obs, 60.0)
    assert "unknown_node:zz" in update.reasons and "reading_future:b" in update.reasons


def test_clock_regression_and_zero_elapsed_do_not_propagate():
    model, feed = _model()
    feed.ts -= 120
    feed.k += 1
    back = M.observe(model, feed.sample({"a": 21.0, "b": 20.0}), -120.0)
    assert "clock_regression" in back.reasons
    assert back.model.state.filter.ts == model.state.filter.ts
    feed.ts += 120
    feed.k += 1
    same = M.observe(model, feed.sample({"a": 21.0, "b": 20.0}), 0.0)
    assert "zero_elapsed" in same.reasons


def test_long_step_propagates_without_learning_and_gap_reinitialises():
    model, feed = _model()
    long = feed.step(model, {"a": 20.5, "b": 19.8}, dt_s=1800.0)
    assert "long_step_no_learning" in long.reasons
    assert long.model.state.filter.ts == feed.ts
    model = long.model
    scorer = P.PredictorScorer()
    assert scorer.register(_off_forecast(model))
    gap = feed.step(model, {"a": 18.0, "b": 18.0}, dt_s=3 * 3600.0)
    assert scorer.observe(feed.ts, {"a": P.Observation(18.0, P.OFF, False)}) == []
    assert "gap_reinitialised" in gap.reasons and "initialised" in gap.events
    assert scorer.open_count() == 0
    assert gap.model.state.filter.mean[0] == 18.0
    assert scorer.outcomes(_quiet(15))[P.Outcome.LATE] == 1


def test_elapsed_mismatch_is_reported_and_clock_wins():
    model, feed = _model()
    feed.ts += 60
    feed.k += 1
    update = M.observe(model, feed.sample({"a": 21.0, "b": 20.0}), 600.0)
    assert "elapsed_mismatch" in update.reasons
    assert update.model.state.filter.ts == feed.ts


def test_stale_reading_is_not_reused():
    model, feed = _model()
    feed.ts += 60
    feed.k += 1
    obs = feed.sample({})
    stale = M.NodeReading("a", 21.0, 0.1, "src.a", model.state.filter.ts)
    update = M.observe(model, M.Observations(**{**obs.__dict__, "readings": (stale,)}), 60.0)
    assert "stale_reading:a" in update.reasons


# -- robust filter --------------------------------------------------------------------------------


def test_single_spike_is_rejected_and_persistent_shift_reanchors():
    model, feed = _model()
    for _ in range(5):
        model = feed.step(model, {"a": 21.0, "b": 20.0}).model
    spike = feed.step(model, {"a": 30.0, "b": 20.0})
    assert any(i.node_id == "a" and not i.accepted for i in spike.innovations)
    assert abs(spike.model.state.filter.mean[0] - 21.0) < 0.3
    model = spike.model
    events: list[str] = []
    for _ in range(3):
        update = feed.step(model, {"a": 30.0, "b": 20.0})
        model, events = update.model, events + list(update.events)
    assert "reanchored:a" in events
    assert model.state.filter.mean[0] == pytest.approx(30.0, abs=0.2)


def test_source_change_reanchors_and_pauses_learning():
    model, feed = _model()
    feed.sources["a"] = "other.sensor"
    update = feed.step(model, {"a": 22.5, "b": 20.0})
    assert "source_changed:a" in update.events
    filt = update.model.state.filter
    assert filt.mean[0] == 22.5
    assert filt.learn_after_ts[0] == feed.ts + M.SOURCE_SETTLE_S


def test_covariance_stays_bounded_symmetric_and_finite_without_readings():
    model, feed = _model()
    for _ in range(400):
        model = feed.step(model, {}).model
    cov = model.state.filter.cov
    n = len(cov)
    for i in range(n):
        assert M.VAR_MIN <= cov[i][i] <= M.VAR_MAX
        for j in range(n):
            assert cov[i][j] == cov[j][i] and math.isfinite(cov[i][j])


def test_filter_tracks_an_independent_passive_trajectory():
    """Truth from the RK4 oracle with storage warmer than air; readings each minute."""
    topo = topology([zone("a", 10.0)])
    model, feed = started(topo, {"a": 20.0}, outdoor_c=10.0)
    snap = model.snapshot()
    st, cap = snap.storage["a"], snap.passive["a"].capacity_wh_k(26.0)
    truth = oracle(
        [OracleRoom(cap, st.air_fraction, st.tau_h, 0.2)], [], lambda t: 10.0, [20.0, 21.5], 7200.0
    )
    errors, mass_errors = [], []
    for t in sorted(truth)[1:]:
        update = feed.step(model, {"a": truth[t][0]})
        model = update.model
        filt = model.state.filter
        errors.append(filt.mean[0] - truth[t][0])
        mass_errors.append((filt.mean[1] - truth[t][1], math.sqrt(filt.cov[1][1])))
    late = errors[len(errors) // 2 :]
    assert max(abs(e) for e in late) < 0.03
    # Storage is weakly observable (it trades off against the disturbance
    # state), so it is judged on calibration and convergence, not a point value.
    assert all(abs(err) <= 2.0 * sigma for err, sigma in mass_errors[10:])
    assert abs(mass_errors[-1][0]) < 0.6 * abs(mass_errors[14][0])


def test_running_zone_on_restart_is_taken_as_established():
    model, _ = started(topology([zone("a", 10.0)]), {"a": 20.0}, (heat(),))
    rt = model.state.zones["a"]
    assert rt.delivery.target_k_h > 0.0 and not rt.delivery.pending
    assert rt.delivery.delivery_k_h(model.delivery.params("a", Direction.HEAT)) == pytest.approx(
        rt.delivery.target_k_h
    )


def test_observed_start_and_stop_schedule_delays_once():
    model, feed = started(topology([zone("a", 10.0)]), {"a": 20.0}, (off(),))
    model = feed.step(model, {"a": 20.0}, (heat(compressing=None),)).model
    pending = model.state.zones["a"].delivery.pending
    params = model.delivery.params("a", Direction.HEAT)
    assert len(pending) == 1
    assert pending[0].at_ts == pytest.approx(feed.ts + params.activation_s + params.room_delay_s)
    for _ in range(3):  # restating the same activity never re-queues
        model = feed.step(model, {"a": 20.0}, (heat(compressing=None),)).model
    assert len(model.state.zones["a"].delivery.pending) <= 1
    model = feed.step(model, {"a": 20.0}, (heat(compressing=True),)).model
    model = feed.step(model, {"a": 20.0}, (off(),)).model
    final = model.state.zones["a"].delivery.final_target
    assert final == (0.0, False)


# -- persistence ------------------------------------------------------------------------------------


def _roundtrip(model: M.HouseModel, topo: M.Topology, now: float) -> M.HouseModel:
    return M.HouseModel.from_dict(json.loads(json.dumps(model.to_dict())), topo, now)


def test_persistence_roundtrip_reproduces_forecasts():
    model, feed = _model(zones=(heat(zone_id="a"), off("b")))
    for _ in range(5):
        model = feed.step(model, {"a": 21.1, "b": 20.0}, (heat(zone_id="a"), off("b"))).model
    restored = _roundtrip(model, TOPO, feed.ts + 30)
    assert restored.reasons == ()
    restored.passive = dict(model.passive)
    a, b = model.snapshot(), restored.snapshot()
    inp = M.persistence_inputs(a)
    fa = M.forecast(a, inp, a.current_plan(), M.planning_grid(3600), uncertainty=False)
    fb = M.forecast(b, inp, b.current_plan(), M.planning_grid(3600), uncertainty=False)
    assert fa.zones["a"].temp_c == pytest.approx(fb.zones["a"].temp_c, abs=1e-9)


def test_restore_invalidates_only_the_changed_zone():
    model, feed = _model()
    model.delivery.update_rate("a", Direction.HEAT, -1.0, 1.0, 20.0)
    model.delivery.update_rate("b", Direction.HEAT, -1.0, 1.0, 20.0)
    changed = topology([zone("a", 10.0), zone("b", 14.0)])
    restored = _roundtrip(model, changed, feed.ts + 30)
    assert "restore_zone_changed:b" in restored.reasons
    assert any(k.startswith("a|") for k in restored.delivery.rates)
    assert not any(k.startswith("b|") for k in restored.delivery.rates)
    assert restored.state.filter is None  # dynamic state is house-wide; rebuilt on next sample


def test_restore_rejects_future_schema_corrupt_blocks_and_stale_state():
    model, feed = _model()
    data = model.to_dict()
    future = M.HouseModel.from_dict({**data, "schema": M.SCHEMA_VERSION + 1}, TOPO, feed.ts)
    assert future.reasons == ("restore_future_or_unknown_schema",)
    corrupt = dict(data)
    corrupt["filter"] = {**data["filter"], "cov": [[math.nan]]}
    corrupt["storage"] = {"a": "garbage"}
    restored = M.HouseModel.from_dict(corrupt, TOPO, feed.ts + 30)
    assert "restore_corrupt:dynamic" in restored.reasons
    assert "restore_corrupt:storage" in restored.reasons
    assert restored.state.filter is None
    expired = M.HouseModel.from_dict(data, TOPO, feed.ts + 3 * 3600)
    assert "restore_state_expired" in expired.reasons
    ahead = M.HouseModel.from_dict(data, TOPO, feed.ts - 600)
    assert "restore_state_from_future" in ahead.reasons
    assert M.HouseModel.from_dict("nope", TOPO, feed.ts).reasons == ("restore_not_a_mapping",)


def test_restore_expires_delay_queues():
    model, feed = started(topology([zone("a", 10.0)]), {"a": 20.0}, (off(),))
    model = feed.step(model, {"a": 20.0}, (heat(compressing=None),)).model
    assert model.state.zones["a"].delivery.pending
    restored = _roundtrip(model, model.topology, feed.ts + 600)
    assert restored.state.zones["a"].delivery.pending == ()


# -- factual scoring and filter innovations --------------------------------------------------------


def _quiet(horizon):
    return P.StratumKey("a", P.Phase.QUIET, Direction.HEAT, horizon)


def _off_forecast(model, horizon=900.0):
    snap = model.snapshot()
    fc = M.forecast(
        snap, M.persistence_inputs(snap), M.ActionPlan.all_off(), M.planning_grid(horizon)
    )
    return P.Forecast(
        "a",
        fc.issued_ts,
        fc.zones["a"].temp_c[0],
        tuple(zip(fc.grid_s[1:], fc.zones["a"].temp_c[1:], strict=True)),
        P.ZonePlan.stay_off(plant_quiet=True),
        P.Phase.QUIET,
        Direction.HEAT,
        siblings=(("b", P.OFF),),
    )


@pytest.mark.parametrize("bias", [0.0, 0.3])
def test_trust_requires_independent_support_skill_and_low_bias(bias):
    scorer = P.PredictorScorer()
    plan = P.ZonePlan.stay_off(plant_quiet=True)
    key = _quiet(5)
    assert skill_gate(scorer.evidence(key, 0.0), half_band_k=0.6).reasons == (GateReason.MISSING,)
    for k in range(24):
        ts = (k // 6) * 86400.0 + (k % 6) * 600.0
        error = bias + (0.03 if k % 2 else -0.03)
        fc = P.Forecast(
            "a", ts, 21.0, ((300.0, 20.0 + error),), plan, P.Phase.QUIET, Direction.HEAT
        )
        assert scorer.register(fc)
        scorer.observe(ts + 300.0, {"a": P.Observation(20.0, P.OFF, False)})
        if k == 0:
            early = skill_gate(scorer.evidence(key, ts + 300.0), half_band_k=0.6)
            assert GateReason.FEW_EVENTS in early.reasons
    evidence = scorer.evidence(key, ts + 300.0)
    assert evidence.events == 24 and evidence.days == 4 and evidence.skill > 0.0
    gate = skill_gate(evidence, half_band_k=0.6)
    assert gate.passed is (bias == 0.0)
    assert gate.reasons == (() if bias == 0.0 else (GateReason.BIASED,))
    run = P.StratumKey("a", P.Phase.RUN, Direction.HEAT, 5)
    assert scorer.evidence(run, ts + 300.0) is None
    assert scorer.evidence(key, ts + 300.0 + P.STALE_AFTER_S + 1.0) is None


def test_factual_endpoints_are_distinct_from_filter_innovations():
    model, feed = _model()
    scorer = P.PredictorScorer()
    fc = _off_forecast(model)
    assert scorer.register(fc)
    assert not scorer.register(fc)
    scores = []
    for _ in range(15):
        ts = feed.ts + 60.0
        scores.extend(
            scorer.observe(
                ts,
                {
                    "a": P.Observation(20.9, P.OFF, False),
                    "b": P.Observation(19.95, P.OFF, False),
                },
            )
        )
        update = feed.step(model, {"a": 20.9, "b": 19.95})
        assert any(i.node_id == "a" and i.accepted for i in update.innovations)
        model = update.model
    assert [s.due_ts for s in scores] == [fc.issued_ts + 300, fc.issued_ts + 900]
    for s, horizon in zip(scores, (5, 15), strict=True):
        assert s.independent and s.predicted_c == pytest.approx(fc.at(60 * horizon))
        assert scorer.stats(_quiet(horizon)).events == 1
        assert scorer.outcomes(_quiet(horizon))[P.Outcome.DUPLICATE] == 1


def test_sibling_interrupts_joint_plan_without_erasing_earlier_endpoint():
    model, feed = _model()
    scorer = P.PredictorScorer()
    assert scorer.register(_off_forecast(model))
    for k in range(1, 16):
        sibling = P.OFF if k <= 5 else P.Action(M.ZoneMode.CONDITION, Direction.HEAT, -1.0)
        scorer.observe(
            feed.ts + 60 * k,
            {
                "a": P.Observation(21.0, P.OFF, k > 5),
                "b": P.Observation(20.0, sibling, k > 5),
            },
        )
    assert scorer.outcomes(_quiet(5))[P.Outcome.SCORED] == 1
    assert scorer.outcomes(_quiet(15))[P.Outcome.INTERRUPTED] == 1
    assert scorer.stats(_quiet(15)) is None


def test_restore_ignores_retired_forecast_ledger():
    model, feed = _model()
    data = model.to_dict()
    old = {**data, "reliability": {"cells": {"a|passive|900": {"n": 300}}}}
    restored = M.HouseModel.from_dict(old, TOPO, feed.ts)
    assert restored.reasons == ()
    assert restored.state.filter == model.state.filter
    assert "reliability" not in restored.to_dict()
