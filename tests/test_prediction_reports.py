"""HA mapping separates report freshness, standing truth and action evidence."""

from dataclasses import replace
from types import SimpleNamespace

import pytest

from custom_components.adaptive_comfort import prediction
from custom_components.adaptive_comfort.core import predictor as P
from custom_components.adaptive_comfort.core import source
from custom_components.adaptive_comfort.core.drift import TempSource
from custom_components.adaptive_comfort.core.power import ElectricalEvidence
from custom_components.adaptive_comfort.core.response import Direction, ZoneMode
from custom_components.adaptive_comfort.core.thermal import ThermalModel
from custom_components.adaptive_comfort.core.types import HeadObservation
from custom_components.adaptive_comfort.head_frame import DeviceLimits
from tests.model_support import T0, zone


def _runtime():
    zones, links = {}, {}
    for zid in ("a", "b"):
        cfg = zone(zid, 10)
        head = HeadObservation(cfg.heads[0], True, "off", "off", T0, T0 - 7200)
        links[head.entity_id] = SimpleNamespace(limits=DeviceLimits(), delivery=None)
        zones[zid] = SimpleNamespace(
            config=cfg,
            model=ThermalModel(26),
            heads=(head,),
            door_open=True,
            temp=21,
            temp_observed_ts=T0,
            temp_source=TempSource.EXTERNAL,
            temp_new_report=True,
            temp_trusted=True,
            temp_sigma_k=0.1,
            indoor_fans_on=False,
            outdoor_exhaust_on=False,
            rh=None,
        )
    return SimpleNamespace(
        zones=zones,
        rooms=(),
        actuator=SimpleNamespace(links=links),
        t_out=20,
        sample_id=1,
        electrical_at=lambda ts: ElectricalEvidence(ts, p_ac_w=0, compressing=False),
        ambient_estimate=SimpleNamespace(sigma_k=0.3),
        _forecast_q_hours=lambda now: ([1], [0]),
        _effective_forecast=lambda now: [20],
        _outdoor_humidity_ratio=lambda: None,
        controller_state=SimpleNamespace(mode="heat"),
        last_diag={},
        aux_estimates={},
    )


def test_standing_truth_scores_without_becoming_a_new_model_report():
    rt = _runtime()
    runtime = prediction.PredictionRuntime(rt)
    runtime.score(rt, T0)
    obs, inputs = runtime.inputs(rt, T0, 3)
    runtime.accept(rt, *prediction.infer(runtime.house, obs, inputs))
    runtime.register(rt, T0)
    for z in rt.zones.values():
        z.temp_new_report = False
    for minute in range(1, 6):
        rt.sample_id += 1
        now = T0 + minute * 60
        runtime.score(rt, now)
        obs, inputs = runtime.inputs(rt, now, 3)
        assert not obs.readings
        runtime.accept(rt, *prediction.infer(runtime.house, obs, inputs))
    key = P.StratumKey("a", P.Phase.QUIET, Direction.HEAT, 5)
    assert runtime.scorer.outcomes(key)[P.Outcome.SCORED] == 1
    assert runtime.house.state.filter.last_obs_ts == (T0, T0)
    assert runtime.house.state.filter.ts == now
    runtime.score(rt, T0 + source.POLICY_ROOM.max_stale_s + 1)
    assert runtime.observed["a"].temp_c is None


@pytest.mark.parametrize("missing", [False, True])
def test_unverified_head_keeps_model_running_without_claiming_solo_power(monkeypatch, missing):
    rt = _runtime()
    a, b = rt.zones.values()
    a.heads = (
        replace(a.heads[0], selected_mode="heat", reported_action="heating", achieved_depth_k=-1),
    )
    good = b.heads
    b.heads = () if missing else (replace(b.heads[0], available=False),)
    runtime = prediction.PredictionRuntime(rt)
    runtime.score(rt, T0)
    assert runtime.observed["b"].action is None
    data = runtime.inputs(rt, T0, 3)
    assert data is not None
    obs, inputs = data
    assert [z.zone_id for z in obs.zones] == ["a"]
    assert obs.zones[0].compressing is None
    assert obs.plant.p_ac_w is None
    runtime.accept(rt, *prediction.infer(runtime.house, obs, inputs))
    assert runtime.house.state.filter.last_obs_ts == (T0, T0)
    assert runtime.latest and "unverified_heads" in runtime.latest.reasons
    monkeypatch.setattr(
        prediction.planning, "passive_gate", lambda *a, **k: SimpleNamespace(passed=True)
    )
    assert not runtime.passive_trusted("a", "heat", half_band_k=0.7, now=T0)
    runtime.register(rt, T0)
    assert not runtime.scorer.open_count()
    rt.sample_id += 1
    b.heads = good
    for z in rt.zones.values():
        z.temp_observed_ts = T0 + 60
    runtime.score(rt, T0 + 60)
    data = runtime.inputs(rt, T0 + 60, 3)
    runtime.accept(rt, *prediction.infer(runtime.house, *data))
    assert runtime.house.state.zones["a"].mode == ZoneMode.CONDITION
    assert runtime.passive_trusted("a", "heat", half_band_k=0.7, now=T0 + 60)
    runtime.register(rt, T0 + 60)
    assert runtime.scorer.open_count()
