"""Read-only advisories on the live 60 s sample (plan §8, §9, §12).

Real HA states, the real runtime tick, actuator and entity views. The
passive assessment and the timer advisor observe every sample, persist
through the checkpoint, and never change a command or a decision.
"""

from __future__ import annotations

import json
import time
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest

from custom_components.adaptive_comfort import binary_sensor, sensor
from custom_components.adaptive_comfort.const import CONF_GRID_POWER, DOMAIN
from custom_components.adaptive_comfort.coordinator import AdaptiveComfortRuntime
from custom_components.adaptive_comfort.core import controller, planning, plant
from custom_components.adaptive_comfort.core.advice import Finding, UncertainReason
from custom_components.adaptive_comfort.core.assessment_types import (
    AssessmentState,
    EndReason,
    Mark,
)
from custom_components.adaptive_comfort.core.planning import Stage
from custom_components.adaptive_comfort.core.types import Decision
from custom_components.adaptive_comfort.diagnostics import async_get_config_entry_diagnostics
from tests.planning_support import Kinematic, context, run, zone
from tests.test_actuation import Devices

ZONE, HEAD = "private-zone", "climate.private_ac"
TEMP, GRID = "sensor.private_temp", "sensor.private_grid"
START = datetime(2026, 1, 15, 6, 0, tzinfo=UTC)
CELSIUS = {"unit_of_measurement": "°C"}
WATTS = {"unit_of_measurement": "W"}
BASELINE_W = 200.0
VIEWS = {
    d.key: d for d in sensor.HOUSE_SENSORS if d.key in ("equipment_assessment", "timer_advice")
}


async def _skip(*_args):
    return None


def build(hass) -> tuple[AdaptiveComfortRuntime, SimpleNamespace]:
    sub = SimpleNamespace(
        title="Private room",
        subentry_type="zone",
        data={"climate_entities": [HEAD], "room_areas": [12], "temp_sensor": TEMP},
    )
    entry = SimpleNamespace(
        entry_id="private-hub", data={CONF_GRID_POWER: GRID}, subentries={ZONE: sub}
    )
    rt = AdaptiveComfortRuntime(hass, entry)
    rt.settings.hvac_mode = "heat"
    rt.settings.adaptive_blend = 0
    rt.baseline.slots[:] = [BASELINE_W] * len(rt.baseline.slots)
    return rt, entry


async def test_equipment_alert_tracks_current_findings_and_never_treats_stale_as_recovery(
    hass, monkeypatch
):
    rt, entry = build(hass)
    entities = []

    def add(batch, **kwargs):
        if not kwargs:
            entities.extend(batch)

    await binary_sensor.async_setup_entry(
        SimpleNamespace(data={DOMAIN: {entry.entry_id: rt}}), entry, add
    )
    (alert,) = [e for e in entities if isinstance(e, binary_sensor.EquipmentAlertSensor)]
    assert alert.is_on is None
    assessment = rt.advisory.assessment
    initial = assessment.status()
    expected = {
        AssessmentState.INSUFFICIENT_EVIDENCE: None,
        AssessmentState.NO_DETECTED_CHANGE: False,
        AssessmentState.MEASUREMENT_SUSPECT: True,
        AssessmentState.ROOM_RESPONSE_CHANGE: True,
        AssessmentState.SYSTEM_REVIEW: True,
    }
    for state, active in expected.items():
        status = replace(initial, state=state, stale=False)
        monkeypatch.setattr(assessment, "status", lambda now, current=status: current)
        assert alert.is_on is active
    stale = replace(initial, state=AssessmentState.SYSTEM_REVIEW, stale=True)
    monkeypatch.setattr(assessment, "status", lambda now: stale)
    assert alert.is_on is None


def lockout_review(now: float):
    """The room fell below band a minute after a stop: minimum OFF blocks the restart."""
    model = Kinematic({ZONE: 21.3}, {ZONE: -1.0})
    stopped = now - 60.0
    room = zone(
        ZONE,
        21.3,
        demand=True,
        baseline=run(-0.5),
        clock=plant.ZoneClock(on=False, since=stopped, starts=(stopped - 1800.0,)),
    )
    ctx = replace(context([room]), now_ts=now)
    # No scored forecast skill yet: every stage is withheld for this room.
    unscored = {stage: planning.GateResult.withheld(planning.GateReason.MISSING) for stage in Stage}
    return planning.PlanReview(ctx, planning.plan(ctx, model), model, {ZONE: unscored}, frozenset())


def with_review(tick):
    """The controller's decision, carrying this sample's plan for review."""

    def decide(snap, state, planner=None) -> Decision:
        decision = tick(snap, state, planner)
        return replace(decision, planning_review=lockout_review(snap.now_ts))

    return decide


def timeless(value):
    """A decision record without the planner's wall-clock timing (not a decision)."""
    if isinstance(value, dict):
        return {k: timeless(v) for k, v in value.items() if k != "duration_ms"}
    if isinstance(value, list | tuple):
        return [timeless(v) for v in value]
    return value


def scripted(snap, state, planner=None) -> Decision:
    return Decision([], state, {"mode_source": "script"})


async def minutes(hass, freezer, rt, devices, n, *, heating=False, temp=20.0):
    for _ in range(n):
        freezer.tick(timedelta(minutes=1))
        hass.states.async_set(TEMP, str(temp), CELSIUS)
        hass.states.async_set(GRID, str(BASELINE_W + (1200.0 if heating else 0.0)), WATTS)
        if heating:
            devices.set(HEAD, "heat", internal=temp, sp=24.0, action="heating")
        await rt._async_tick()
        await hass.async_block_till_done()


async def test_assessment_and_advice_never_change_commands_or_decisions(hass, freezer, monkeypatch):
    monkeypatch.setattr(controller, "tick", with_review(controller.tick))

    async def run_house(enabled: bool):
        freezer.move_to(START)
        devices = Devices(hass, {HEAD: ("off", 20.0, 20.0)})
        rt, _ = build(hass)
        if not enabled:
            monkeypatch.setattr(rt.advisory, "observe", _skip)

            async def skip(*a):
                return None

            monkeypatch.setattr(rt.advisory, "review", skip)
        trace = []
        for _ in range(12):
            await minutes(hass, freezer, rt, devices, 1)
            trace.append((timeless(rt.last_diag), rt.controller_state.to_dict()))
        await rt.async_unload()
        return rt, devices.calls, trace

    on, on_calls, on_trace = await run_house(True)
    off, off_calls, off_trace = await run_house(False)
    assert on_calls, "the room is below band: the controller must start heating"
    assert on_calls == off_calls
    assert on_trace == off_trace
    now = time.time()
    assert on.advisory.advisor.findings(now) and on.advisory.room_status
    assert on.advisory.assessment.to_dict()["last_ts"] is not None
    assert not off.advisory.advisor.findings(now) and not off.advisory.room_status


async def test_live_samples_close_assessment_episodes(hass, freezer, monkeypatch):
    monkeypatch.setattr(controller, "tick", scripted)
    freezer.move_to(START)
    devices = Devices(hass, {HEAD: ("off", 20.0, 20.0)})
    rt, _ = build(hass)
    assert rt.advisory.assessment.status().reasons == ("no completed episodes yet",)
    await minutes(hass, freezer, rt, devices, 25)
    assert rt.electrical.latest.compressing is False
    await minutes(hass, freezer, rt, devices, 20, heating=True, temp=20.5)
    assert rt.electrical.latest.compressing is True
    devices.set(HEAD, "off")
    await minutes(hass, freezer, rt, devices, 40, temp=21.0)
    report = rt.advisory.assessment.report(time.time())
    assert report.end_reasons == {EndReason.TAIL_COMPLETE: 1}
    assert report.whole_run.energy_wh > 0.0  # the qualified residual was integrated
    # The frozen pre-start forecast was there; an untrained model is not yet skilful.
    assert Mark.NO_FORECAST not in report.excluded and Mark.PASSIVE_SKILL in report.excluded
    assert report.status.reasons != ("no completed episodes yet",)
    # Measured once per 60 s sample, never on intent or meter paths.
    assert rt.operations.diagnostics()["duration_ms"]["assessment"]["n"] == rt.sample_id
    await rt.async_unload()


async def test_plan_review_publishes_timer_advice_and_room_status(hass, freezer, monkeypatch):
    monkeypatch.setattr(controller, "tick", with_review(scripted))
    freezer.move_to(START)
    devices = Devices(hass, {HEAD: ("off", 20.0, 20.0)})
    rt, entry = build(hass)
    await minutes(hass, freezer, rt, devices, 3)
    now = time.time()
    (finding,) = rt.advisory.advisor.findings(now)
    # Unscored forecast skill: the counterfactual is withheld, not guessed.
    assert finding.finding is Finding.UNCERTAIN
    assert finding.reasons == (UncertainReason.SUPPRESSED,)
    assert rt.advisory.advice_state(now) == Finding.UNCERTAIN
    assert set(rt.advisory.room_status) == {ZONE}
    assert devices.calls == []

    views = {key: (d.value_fn(rt), d.attr_fn(rt)) for key, d in VIEWS.items()}
    json.dumps(views, allow_nan=False)
    state, attrs = views["timer_advice"]
    assert state in VIEWS["timer_advice"].options
    (shown,) = attrs["findings"]
    assert shown["room"] == "Private room" and shown["finding"] == "uncertain"
    assert shown["message"].startswith("Timer impact is uncertain")
    state, attrs = views["equipment_assessment"]
    assert state == AssessmentState.INSUFFICIENT_EVIDENCE
    assert HEAD not in json.dumps(views) and ZONE not in json.dumps(views)

    hass_view = SimpleNamespace(data={DOMAIN: {entry.entry_id: rt}})
    dump = json.dumps(await async_get_config_entry_diagnostics(hass_view, entry)).lower()
    assert "private" not in dump
    assert '"timer_advice"' in dump and '"assessment"' in dump
    await rt.async_unload()


async def test_checkpoint_round_trip_and_corrupt_sections_reset_alone(hass, freezer, monkeypatch):
    monkeypatch.setattr(controller, "tick", with_review(scripted))
    freezer.move_to(START)
    devices = Devices(hass, {HEAD: ("off", 20.0, 20.0)})
    rt, _ = build(hass)
    await minutes(hass, freezer, rt, devices, 25)
    await minutes(hass, freezer, rt, devices, 15, heating=True)
    devices.set(HEAD, "off")
    await minutes(hass, freezer, rt, devices, 40)
    now = time.time()
    assert rt.advisory.advisor.findings(now)
    saved = json.loads(json.dumps(rt._persist(), allow_nan=False))

    restored, _ = build(hass)
    restored._restore(saved)
    assert restored.advisory.assessment.to_dict() == rt.advisory.assessment.to_dict()
    assert restored.advisory.advisor.findings(now) == rt.advisory.advisor.findings(now)
    assert restored.advisory.assessment.report(now).episodes_total >= 1

    broken, _ = build(hass)
    broken._restore({**saved, "assessment": ["not", "a", "section"]})
    assert broken.advisory.assessment.report(now).episodes_total == 0
    assert broken.advisory.advisor.to_dict() == rt.advisory.advisor.to_dict()
    assert broken.controller_state.to_dict() == restored.controller_state.to_dict()
    assert broken.baseline.to_dict() == restored.baseline.to_dict()

    broken, _ = build(hass)
    broken._restore({**saved, "advice": "garbled"})
    assert broken.advisory.advisor.findings(now) == []
    assert broken.advisory.assessment.to_dict() == rt.advisory.assessment.to_dict()
    assert broken.controller_state.to_dict() == restored.controller_state.to_dict()


@pytest.mark.parametrize("section", ["assessment", "advice"])
async def test_future_or_garbled_schema_starts_that_ledger_empty(hass, section):
    rt, _ = build(hass)
    rt._restore({section: {"schema": 99}})
    assert rt.advisory.to_persisted()[section] == build(hass)[0].advisory.to_persisted()[section]


async def test_advice_failure_is_isolated_and_recovers(hass, freezer, monkeypatch, caplog):
    monkeypatch.setattr(controller, "tick", with_review(scripted))
    freezer.move_to(START)
    devices = Devices(hass, {HEAD: ("off", 20.0, 20.0)})
    rt, _ = build(hass)
    with monkeypatch.context() as patch:

        def fail(_observation):
            raise RuntimeError("timer evidence unavailable")

        patch.setattr(rt.advisory.advisor, "observe", fail)
        await minutes(hass, freezer, rt, devices, 1)
    assert "timer evidence unavailable" in caplog.text
    assert rt.advisory.assessment.to_dict()["last_ts"] == time.time()
    await minutes(hass, freezer, rt, devices, 1)
    assert rt.advisory.advisor.findings(time.time())
    await rt.async_unload()


async def test_live_compressor_evidence_is_fresh_designated_and_unit_checked(
    hass, freezer, monkeypatch
):
    from custom_components.adaptive_comfort import telemetry
    from custom_components.adaptive_comfort.core.assessment_types import CorroborationKind

    freq, current = "sensor.frequency", "sensor.current"
    channels = telemetry.Channels(
        {},
        {
            "compressor_frequency": freq,
            "compressor_current": current,
            "total_ac_power": "sensor.total",
        },
        (),
    )
    monkeypatch.setattr(telemetry, "registered_channels", lambda *_: channels)
    freezer.move_to(START)
    rt, _ = build(hass)
    hass.states.async_set(freq, "45", {"unit_of_measurement": "Hz"})
    hass.states.async_set(current, "3000", {"unit_of_measurement": "mA"})

    def read():
        return rt.advisory._observation(rt, time.time(), 6.0, None)

    sample = read()
    assert sample.topology.compressor_sources == {
        CorroborationKind.COMPRESSOR_FREQUENCY: freq,
        CorroborationKind.COMPRESSOR_CURRENT: current,
    }
    assert {c.physical_source_id: c.value for c in sample.corroboration} == {freq: 45, current: 3}
    freezer.tick(timedelta(minutes=2))
    assert not read().corroboration
    hass.states.async_set(freq, "45", WATTS)
    hass.states.async_set(current, "-2", {"unit_of_measurement": "A"})
    assert not read().corroboration
    freezer.tick(timedelta(minutes=1))
    hass.states.async_set(freq, "0", {"unit_of_measurement": "Hz"})
    assert [c.value for c in read().corroboration] == [0]
    await rt.async_unload()
