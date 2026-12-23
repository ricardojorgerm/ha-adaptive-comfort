"""Forecast trust and planner authority through the real 60 s sample.

Each test runs ``_async_tick``: HA sample → coupled model → snapshot →
``controller.tick`` (planner inside) → actuator service calls.
"""

from __future__ import annotations

import dataclasses
import time

import pytest

from custom_components.adaptive_comfort import coordinator
from custom_components.adaptive_comfort.core import controller, planning
from custom_components.adaptive_comfort.core.predictor import Phase
from custom_components.adaptive_comfort.intent import UserIntent
from custom_components.adaptive_comfort.sensor import HOUSE_SENSORS
from tests.test_actuation import Devices
from tests.test_checkpoint import runtime
from tests.test_planning_seam import Relaxing, skill


def heat_runtime(hass, temp: float, mode: str = "shadow"):
    devices = Devices(hass, {"climate.head": ("off", 22.5, 22.5)})
    rt = runtime(hass)
    rt.settings.hvac_mode = "heat"
    rt.settings.weather_band_k = 0
    rt.settings.predictive_control = mode
    hass.states.async_set("sensor.indoor", str(temp), {"unit_of_measurement": "°C"})
    return rt, devices


def capture_ticks(monkeypatch) -> list:
    """Record every (snapshot, decision) the runtime decides with."""
    seen = []
    real = controller.tick

    def tick(snap, state, planner=None):
        decision = real(snap, state, planner)
        seen.append((snap, decision))
        return decision

    monkeypatch.setattr(controller, "tick", tick)
    return seen


async def sample(hass, rt):
    await rt._async_tick()
    await hass.async_block_till_done()


async def test_snapshot_carries_forecast_and_trust_follows_quiet_skill(hass, monkeypatch):
    rt, _devices = heat_runtime(hass, 22.5)
    seen = capture_ticks(monkeypatch)
    await sample(hass, rt)
    zone, snap = rt.zones["room"], seen[-1][0].zones[0]
    assert len(snap.free_float) == 9
    assert snap.free_float == zone.free_float and zone.pred_60m == zone.free_float[1]
    assert not snap.free_float_trusted  # no scored evidence yet

    scorer = rt.prediction.scorer
    # Skill on active phases says nothing about the passive forecast.
    monkeypatch.setattr(
        scorer, "evidence", lambda key, now: None if key.phase is Phase.QUIET else skill()
    )
    await sample(hass, rt)
    assert not seen[-1][0].zones[0].free_float_trusted

    monkeypatch.setattr(scorer, "evidence", lambda key, now: skill(bias_k=0.5))
    await sample(hass, rt)
    assert not seen[-1][0].zones[0].free_float_trusted

    monkeypatch.setattr(scorer, "evidence", lambda key, now: skill())
    await sample(hass, rt)
    assert seen[-1][0].zones[0].free_float_trusted
    await rt.async_unload()


def decided(seen):
    _snap, decision = seen[-1]
    return decision.commands, decision.diag["want"], decision.diag["demand"]


async def corroborated(hass, rt, temp: float) -> None:
    """Two fresh reports: a single first report of a breach is not yet credible."""
    await sample(hass, rt)
    assert rt.last_diag["breach_pending"] == {"room": "below"}
    hass.states.async_set(
        "sensor.indoor", str(temp), {"unit_of_measurement": "°C"}, force_update=True
    )
    await sample(hass, rt)
    assert rt.last_diag["breach_pending"] == {}


async def test_shadow_planning_is_identical_to_the_non_predictive_path(hass, monkeypatch):
    seen = capture_ticks(monkeypatch)
    rt, devices = heat_runtime(hass, 20.0)
    await corroborated(hass, rt, 20.0)
    assert rt.last_diag["planning"]["approved"] == []
    assert seen[-1][1].planning_review is not None
    shadow = (devices.calls, decided(seen))
    await rt.async_unload()

    rt, devices = heat_runtime(hass, 20.0)
    monkeypatch.setattr(rt, "_planning_inputs", lambda snapshot: None)
    await corroborated(hass, rt, 20.0)
    assert "planning" not in rt.last_diag
    assert (devices.calls, decided(seen)) == shadow
    assert devices.calls  # real demand was served
    await rt.async_unload()


def established_breach(rt):
    # The first sample below the band is pending even with forecast skill.
    # Supply the earlier reports for tests about planner authority.
    now = time.time()
    for ts in (now - 240, now - 120):
        rt.zones["room"].evidence.observe(coordinator.TempSource.EXTERNAL.value, ts, 21.7, 0.2, ts)


def relaxing_model(monkeypatch, start_c: float) -> None:
    """Plan with a known forecaster; authority, evidence and faults stay the runtime's."""
    real = planning.PlanningInputs.from_model

    def from_model(*args, **kw):
        inputs = real(*args, **kw)
        return dataclasses.replace(inputs, forecaster=Relaxing({"room": start_c}, push_k_h=6.0))

    monkeypatch.setattr(coordinator.planning.PlanningInputs, "from_model", from_model)


@pytest.mark.parametrize(("mode", "starts"), [("shadow", True), ("automatic", False)])
async def test_approved_skilful_stage_commits_the_planners_choice(hass, monkeypatch, mode, starts):
    # 0.1 K below the band and recovering; a minimum heat run would overshoot.
    rt, devices = heat_runtime(hass, 21.7, mode)
    established_breach(rt)
    relaxing_model(monkeypatch, 21.7)
    monkeypatch.setattr(rt, "_planning_faults", lambda snapshot: ())
    monkeypatch.setattr(rt.prediction.scorer, "evidence", lambda key, now: skill())
    await sample(hass, rt)
    assert bool(devices.calls) is starts
    assert rt.last_diag["planning"]["committed"] == ({} if starts else {"room": False})
    await rt.async_unload()


async def test_approved_stage_without_evidence_withdraws_with_a_reason(hass, monkeypatch):
    # A credible breach (two fresh reports well below the band): the
    # conservative start stands while every stage is withdrawn.
    rt, devices = heat_runtime(hass, 21.0, "automatic")
    relaxing_model(monkeypatch, 21.0)
    monkeypatch.setattr(rt, "_planning_faults", lambda snapshot: ())
    await corroborated(hass, rt, 21.0)
    assert ("set_hvac_mode", "climate.head", "heat") in devices.calls
    withdrawn = rt.last_diag["planning"]["withdrawn"]["room"]
    assert withdrawn == {stage.value: ["missing"] for stage in planning.Stage}
    await rt.async_unload()


async def test_unsafe_sample_evidence_withholds_every_stage(hass, monkeypatch):
    rt, devices = heat_runtime(hass, 21.7, "automatic")
    established_breach(rt)
    relaxing_model(monkeypatch, 21.7)
    monkeypatch.setattr(rt.prediction.scorer, "evidence", lambda key, now: skill())
    await sample(hass, rt)
    assert ("set_hvac_mode", "climate.head", "heat") in devices.calls
    reasons = rt.last_diag["planning"]["withdrawn"]["room"]["start_timing"]
    assert "electrical_unqualified" in reasons
    await rt.async_unload()


async def test_readiness_distinguishes_earned_enabled_and_paused(hass, monkeypatch):
    rt, _devices = heat_runtime(hass, 22.5)
    relaxing_model(monkeypatch, 22.5)
    desc = next(d for d in HOUSE_SENSORS if d.key == "predictive_readiness")
    assert desc.value_fn(rt) is None
    await sample(hass, rt)
    assert desc.value_fn(rt) == "learning"
    assert desc.attr_fn(rt)["zones"]["room"]["missing"]["stop_hold"] == ["missing"]

    monkeypatch.setattr(rt.prediction.scorer, "evidence", lambda key, now: skill())
    await sample(hass, rt)
    attrs = desc.attr_fn(rt)
    assert desc.value_fn(rt) == "ready"
    assert attrs["direction"] == "heat" and attrs["approval_limit"] == "shadow"
    assert "electrical_unqualified" in attrs["withheld"]
    assert attrs["zones"]["room"]["ready"] == [s.value for s in planning.Stage]
    assert attrs["zones"]["room"]["enabled"] == []
    assert rt.last_diag["planning"]["committed"] == {}

    monkeypatch.setattr(rt, "_planning_faults", lambda snapshot: ())
    monkeypatch.setattr(
        rt.prediction.scorer,
        "evidence",
        lambda key, now: None if key.phase is Phase.QUIET else skill(),
    )
    await rt.async_set_predictive_control("automatic")
    await sample(hass, rt)
    assert desc.value_fn(rt) == "partial"
    assert desc.attr_fn(rt)["approval_limit"] == "automatic"
    zone = desc.attr_fn(rt)["zones"]["room"]
    assert zone["ready"] == zone["enabled"] == ["stop_hold", "coordination"]
    assert zone["missing"]["start_timing"] == ["missing"]
    assert zone["missing"]["efficiency_timing"] == ["prerequisite"]
    # No user intervention as evidence improves or becomes unreliable.
    monkeypatch.setattr(rt.prediction.scorer, "evidence", lambda key, now: skill())
    await sample(hass, rt)
    assert desc.attr_fn(rt)["zones"]["room"]["enabled"] == [s.value for s in planning.Stage]
    monkeypatch.setattr(rt.prediction.scorer, "evidence", lambda key, now: skill(bias_k=0.5))
    await sample(hass, rt)
    assert desc.attr_fn(rt)["zones"]["room"]["enabled"] == []
    await rt.async_apply_intent(UserIntent(preset="manual"))
    assert desc.value_fn(rt) == "paused"
    assert desc.attr_fn(rt)["reason"] == "manual"
    assert not desc.attr_fn(rt)["zones"]
    await rt.async_unload()
