"""HA exchange review through the real quiet fitting and restart paths."""

import json
import math
from dataclasses import replace

import pytest

from custom_components.adaptive_comfort.core import predictor
from custom_components.adaptive_comfort.core.drift import TempSource
from custom_components.adaptive_comfort.core.exchange import ExchangeWindow
from custom_components.adaptive_comfort.core.learning import LearningState
from custom_components.adaptive_comfort.core.mixing import STALE_S, MixingStatus
from custom_components.adaptive_comfort.core.model import PassiveRates
from custom_components.adaptive_comfort.core.power import ElectricalEvidence
from custom_components.adaptive_comfort.core.thermal_intervals import (
    IntervalKind,
    ZoneIntervalBuilder,
)
from custom_components.adaptive_comfort.core.types import HeadObservation
from custom_components.adaptive_comfort.sensor import ZONE_SENSORS
from tests.test_electrical_evidence import BASE, sample
from tests.test_exchange import house
from tests.thermal_fixtures import TS0


def room_sample(zone, ts, temp, mode="off"):
    zone.temp_source = TempSource.EXTERNAL
    zone.temp_trusted, zone.temp_observed_ts, zone.temp = True, ts, temp
    action = {"heat": "heating", "cool": "cooling", "off": "off"}[mode]
    zone.heads = tuple(HeadObservation(h, True, mode, action, ts, TS0) for h in zone.config.heads)


def paired_history(zone):
    """Known mixing, with a different mean temperature contrast on each run."""
    for run in range(10):
        room = 22.0
        for index in range(18):
            start = TS0 + run * 10800 + index * 300
            contrast = (index - 8) / 4 + run / 10
            change = 0.55 * contrast / 12
            local = room + change / 2
            window = ExchangeWindow(
                start_ts=start,
                end_ts=start + 300,
                sibling_id="east",
                direction="heat",
                door_open=True,
                sibling_door_open=True,
                local_hour=(start / 3600) % 24,
                room_c=local,
                sibling_c=local + contrast,
                outdoor_c=local,
                house_other_c=local + contrast,
                room_change_k=change,
                sibling_change_k=0.25 + change,
                solar_scale=0,
                rain_sink_k_per_h=0,
            )
            assert zone.intervals.exchange.add(window)
            room += change
    return window.end_ts


async def test_sibling_proposal_is_independent_until_quiet_holdout(hass):
    rt = house(hass)
    west = rt.zones["west"]
    west.intervals = ZoneIntervalBuilder(settle_s=0)
    end = paired_history(west)
    await rt._async_refresh_mixing(end)
    estimate = west.mixing
    assert estimate.supplies_prior(end)
    assert estimate.k_mix_h == pytest.approx(0.55, abs=0.01)
    assert west.model.k_mix(True) == pytest.approx(0.15)
    assert west.model.fit_samples(True) == 0
    assert rt.zones["east"].mixing is None
    desc = next(s for s in ZONE_SENSORS if s.key == "k_mix")
    assert desc.attr_fn(west, rt)["exchange_estimate"]["status"] == "improves"
    await rt._async_refresh_mixing(end + 1)
    assert west.mixing is estimate
    # Two distinct blocks of quiet evidence. First no contrast, then the
    # neighbour is 1 K warmer. Never model those 180 sibling windows as quiet.
    rt.ambient_trusted = True
    for m in range(121):
        now = end + 3600 + m * 60
        rt.electrical.latest = ElectricalEvidence(now, p_ac_w=0, compressing=False)
        rt.t_out = 22 + max(0, m - 60) * 0.55 / 60
        room_sample(west, now, rt.t_out)
        room_sample(rt.zones["east"], now, rt.t_out + (1 if m > 60 else 0))
        await rt._async_refresh_mixing(now)
        rt._update_zone_estimators(west, now, 12.0)
        if m == 60:
            assert west.model.fits[True].mixing_candidate is not None
            assert west.model.fit_samples(True) == 0
    assert west.model.fit_samples(True) == 12
    assert west.model.k_mix(True) == pytest.approx(0.55, abs=0.01)
    assert PassiveRates.from_thermal(west.model).k_mix(True) == west.model.k_mix(True)
    assert west.model.fits[True].delivery_basis_problem() == "passive_unvalidated"
    assert west.model.moisture.samples == 0
    assert west.model.cop is None
    state = json.loads(json.dumps(rt._persist(), allow_nan=False))
    again = house(hass)
    again._restore(state)
    restored = again.zones["west"]
    assert restored.model.k_mix(True) == west.model.k_mix(True)
    # Compare against the actual reported rate even when the other door
    # regime supplies it. Open-door observations stay out of closed runs.
    restored.door_open = False
    await again._async_refresh_mixing(now)
    assert restored.model.fit_is_fallback(False)
    assert restored.mixing.current_k_mix_h == restored.model.k_mix(False)
    assert restored.mixing.windows == 0


async def test_exchange_cache_withdraws_on_door_change_expiry_and_interruption(hass):
    rt = house(hass)
    west = rt.zones["west"]
    end = paired_history(west)
    await rt._async_refresh_mixing(end)
    assert west.mixing.supplies_prior(end)
    west.door_open = False
    await rt._async_refresh_mixing(end + 1)
    assert not west.mixing.supplies_prior(end + 1)
    west.door_open = True
    await rt._async_refresh_mixing(end + 2)
    assert west.mixing.supplies_prior(end + 2)
    rt._interrupt.set()
    await rt._async_refresh_mixing(end + STALE_S + 1)
    assert west.mixing is None
    rt._interrupt.clear()
    await rt._async_refresh_mixing(end + STALE_S + 2)
    assert west.mixing.status is MixingStatus.STALE


@pytest.mark.parametrize("age,power", [(60, 900), (0, None)])
async def test_old_or_unqualified_power_cannot_start_a_sibling_decay_record(hass, age, power):
    rt = house(hass)
    west = rt.zones["west"]
    rt.t_out, rt.ambient_trusted = 16, True
    for zone in rt.zones.values():
        room_sample(zone, TS0, 22)
    rt.electrical.latest = ElectricalEvidence(TS0 - age, p_ac_w=power, compressing=True)
    rt._update_zone_estimators(west, TS0, 9.0)
    assert west.intervals.plant_quiet_since is None
    now = TS0 + 60
    rt.electrical.latest = ElectricalEvidence(now, p_ac_w=0, compressing=False)
    room_sample(west, now, 21.99)
    rt._update_zone_estimators(west, now, 9.0)
    assert west.intervals.plant_quiet_since == now
    assert west.intervals.tail is None


@pytest.mark.parametrize("mode,sign", [("heat", 1), ("cool", -1)])
@pytest.mark.parametrize("spikes", [(), (12, 22)])
async def test_real_debounce_preserves_proposals_before_a_30_minute_restart(
    hass, mode, sign, spikes
):
    rt = house(hass)
    west, east = rt.zones["west"], rt.zones["east"]
    rt.t_out, rt.ambient_trusted = 22 - sign * 6, True
    # A short run in East only, followed by 30 min off. Include the real
    # three-minute electrical stop debounce and quantized external sensors.
    for minute in range(-20, 30):
        ts = TS0 + minute * 60
        running = minute < 0
        # A short plug surge seen on the meter-react path between two
        # thermal ticks. The grid and plug disagree, then both settle.
        if minute in spikes:
            rt.electrical.observe(sample(ts - 25, BASE, known=(750,), conditioning=False))
            rt.electrical.observe(sample(ts - 23, BASE, known=(0,), conditioning=False))
        rt.electrical.observe(sample(ts, BASE + 900 * running, known=(0,), conditioning=running))
        elapsed = max(0, minute) * 60
        drift = -0.5 * elapsed / 3600
        tail = 2 * 240 / 3600 * (1 - math.exp(-elapsed / 240))

        def reading(change):
            return round((22 + sign * change) / 0.00267) * 0.00267

        room_sample(west, ts, reading(drift))
        room_sample(east, ts, reading(drift + tail), mode if running else "off")
        for zone in (west, east):
            rt._update_zone_estimators(zone, ts, 9.0)
            if minute <= 3:
                assert not zone.intervals.counts.get("passive")
    for zone in (west, east):
        assert zone.intervals.plant_quiet_since == TS0 + 180
        assert zone.intervals.counts.get("accounting_step:phase_held", 0) == len(spikes)
        assert zone.intervals.counts.get("passive", 0) > 0, zone.intervals.diagnostics()
        assert zone.learning.state is LearningState.CHECKING_DECAY
        assert zone.learning.last_result == "pending_decay_check"
    # The restart ends the quiet period: every held interval trains, corrected
    # for whatever the run left behind.
    ts = TS0 + 30 * 60
    rt.electrical.observe(sample(ts, BASE + 900, known=(0,), conditioning=True))
    room_sample(west, ts, west.temp)
    room_sample(east, ts, east.temp, mode)
    for zone in (west, east):
        rt._update_zone_estimators(zone, ts, 9.0)
        counts = zone.intervals.counts
        assert not counts.get("settled_released")
        fit = zone.model.fits[True]
        assert fit.response.stats.count == counts["settling_released"] > 0
        assert fit.pending.stats.count == 0
        report = zone.learning.report(fit)
        assert report["last_result"] == "proposal_only"
        assert report["response_cycles"] == 1
        assert report["response_intervals"] == counts["settling_released"]
        assert report["raw_progress_pct"] == 0
        assert report["progress_pct"] == 8.3
        review = report["last_shutdown"]
        assert review["validation_blocker"] == "residual_bound_too_high"
        assert review["settled_intervals"] == 0
        assert review["corrected_intervals"] == report["response_intervals"]
        assert review["lowest_raw_bound_k_per_h"] > review["required_bound_k_per_h"]
        assert report["unconfirmed_stops"] == 1
        assert zone.learning.attention is None
        exported = rt.diagnostics()["zones"][zone.config.zone_id]["learning"]
        assert exported["recent_shutdowns"] == [review]


@pytest.mark.parametrize("mode", ["heat", "cool", "off"])
@pytest.mark.parametrize("gap", ["step", "missing_grid"])
async def test_gap_keeps_temperature_paths_but_never_supplies_energy(hass, mode, gap):
    rt = house(hass)
    rt.t_out, rt.ambient_trusted = 16, True
    west, east = rt.zones["west"], rt.zones["east"]
    west.intervals = ZoneIntervalBuilder(settle_s=0)
    east.intervals = ZoneIntervalBuilder(settle_s=0)
    running = mode != "off"
    phase = predictor.Phase.SIBLING_ONLY if running else predictor.Phase.QUIET
    power = BASE + 900 * running
    for minute in range(-5, 6):
        now = TS0 + minute * 60
        if minute == 2 and gap == "step":
            rt.electrical.observe(sample(now - 5, power, known=(700,), conditioning=running))
        grid = None if minute == 2 and gap == "missing_grid" else power
        evidence = rt.electrical.observe(sample(now, grid, known=(0,), conditioning=running))
        room_sample(west, now, 22 + minute * 0.01)
        room_sample(east, now, 21 + minute * 0.02, mode)
        east.heads = tuple(replace(h, achieved_depth_k=-0.5) for h in east.heads)
        rt.prediction.score(rt, now)
        if minute == 0:
            rt.prediction.scorer.register(
                predictor.Forecast(
                    "west",
                    now,
                    22,
                    ((300, 22.05),),
                    predictor.ZonePlan.hold(predictor.OFF, plant_on=running),
                    phase,
                )
            )
        if minute == 2:
            assert evidence.phase_held and not evidence.qualified
            # A meter callback during an executor job cannot overwrite this tick.
            rt._tick_electrical = evidence
            rt.electrical.latest = ElectricalEvidence(now + 1, p_ac_w=600, compressing=not running)
        west_result = west.intervals.add(rt._thermal_tick(west, now, 9, 1, 0))
        east_result = east.intervals.add(rt._thermal_tick(east, now, 9, 1, 0))
        rt.electrical.latest = evidence
    expected = IntervalKind.SIBLING if running else IntervalKind.PASSIVE
    assert west_result.closed.kind is expected
    assert east_result.closed.kind is (IntervalKind.DELIVERY if running else IntervalKind.PASSIVE)
    assert west_result.closed.energy_wh is east_result.closed.energy_wh is None
    key = predictor.StratumKey("west", phase, None, 5)
    assert rt.prediction.scorer.outcomes(key)[predictor.Outcome.SCORED] == 1


async def test_joint_shutdowns_reach_prediction_after_validation_and_expire(hass):
    from tests.test_shutdown_fit import shutdown

    rt = house(hass)
    west = rt.zones["west"]
    rt.ambient_trusted = True
    for i in range(24):
        for item in shutdown(i):
            ts = item.ts
            rt.t_out = item.t_out
            rt.electrical.latest = ElectricalEvidence(
                ts, p_ac_w=0 if item.plant_quiet else 900, compressing=item.compression_active
            )
            room_sample(west, ts, item.t_in, "off" if item.plant_quiet else "heat")
            room_sample(rt.zones["east"], ts, item.t_house)
            rt._update_zone_estimators(west, ts, item.local_hour, solar_scale=item.solar_scale)
        if i == 3:
            await rt._async_refresh_shutdowns(ts)
            assert west.learning.attention is None
            assert west.model.confidence(True) == 0
            assert west.learning.report(west.model.fits[True])["progress_pct"] == 33.3
    rt._interrupt.set()
    await rt._async_refresh_shutdowns(ts)
    assert west.model.fit_stage(True) == "prior"
    rt._interrupt.clear()
    await rt._async_refresh_shutdowns(ts)
    model = west.model
    history = model.shutdowns[True]
    assert history.validated, history.diagnostics()
    assert model.fit_stage(True) == "joint"
    assert not model.shutdowns[False].curves
    assert model.fit_is_fallback(False)
    assert 0 < model.confidence(False) < model.confidence(True)
    assert west.learning.attention is None
    assert model.fits[True].delivery_basis_problem() == "passive_unlearned"
    assert model.moisture.samples == 0 and model.q_transient == 0
    assert model.cop is None
    rates = PassiveRates.from_thermal(model)
    assert rates.quarantine is None
    assert rates.k_out(True) == pytest.approx(0.115, abs=0.015)
    assert rates.relative_sigma(True) == pytest.approx(0.75)
    assert rates.gain_sigma_k_h(True) == pytest.approx(0.4)
    assert rates.gain_k_h(12, True, 0, 0) == pytest.approx(history.result.theta[2])
    saved = json.loads(json.dumps(rt._persist(), allow_nan=False))
    again = house(hass)
    again._restore(saved)
    await again._async_refresh_shutdowns(ts)
    assert again.zones["west"].model.k(True) == model.k(True)
    saved["fingerprints"]["ambient"] = "changed"
    moved = house(hass)
    moved._restore(saved)
    assert not moved.zones["west"].model.shutdowns[True].curves
    await rt._async_refresh_shutdowns(ts + 15 * 86400)
    assert model.k(True) == 0.2 and model.confidence(True) == 0
    assert rates.k_out(True) == pytest.approx(0.115, abs=0.015)  # frozen forecast snapshot
