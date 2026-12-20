"""Thermal rate contracts, qualified learning and the plan's divergence replay."""

import math
from dataclasses import replace
from functools import cache

import pytest

from custom_components.adaptive_comfort.core.passive_fit import DEFAULT_PRIOR, regressors
from custom_components.adaptive_comfort.core.simulator import sinusoidal_outdoor
from custom_components.adaptive_comfort.core.thermal import (
    Q_TRANSIENT_MAX,
    DiurnalModel,
    ThermalModel,
    clearness_index,
    precip_weight,
    rain_sink_k_per_h,
)
from custom_components.adaptive_comfort.core.thermal_intervals import (
    IntervalKind,
    IntervalOutcome,
    ZoneInterval,
)
from custom_components.adaptive_comfort.core.types import ZoneSnapshot
from tests.thermal_fixtures import (
    TS0,
    Moisture,
    Run,
    Truth,
    feed,
    plan_house,
    plan_outdoor,
    trained_model,
    zone_ticks,
)

LEARNED_TRUTH = Truth(harmonics=(0.2, -0.3, 0.1, 0.1))


@cache
def _learned() -> ThermalModel:
    return trained_model(LEARNED_TRUTH)


def test_cold_start_uses_priors():
    model = ThermalModel(30.0)
    assert model.k() == DEFAULT_PRIOR[0]
    assert model.confidence() == 0.0
    assert model.cop is None
    assert model.free_float_rate(25.0, 30.0, 12.0) > 0.0
    assert model.q_hat(12.0) == 0.0
    assert model.disturbance_diag(12.0)["coeffs_closed"] is None


def test_watts_and_airflow_share_their_respective_exchange_scales():
    model = ThermalModel(30.0, prior=(0.5, 0.3, 0.0, 0.0, 0.0, 0.0, 0.0))
    assert model.ach == pytest.approx(0.8)
    assert model.outdoor_airflow_m3h() == pytest.approx(15.0)
    assert model.c_air_wh_per_k == pytest.approx(0.34 * 30.0)
    assert model.ua_out_w_per_k(False) == pytest.approx(model.c_eff_wh_per_k * 0.5)
    assert model.ua_mix_w_per_k == pytest.approx(model.c_eff_wh_per_k * 0.3)
    ff = model.free_float_rate(24.0, 30.0, 12.0, t_house_other=22.0)
    assert ff == pytest.approx(0.5 * 6.0 - 0.3 * 2.0)
    assert model.sensible_power_w(24.0, 30.0, -1.5, 12.0, t_house_other=22.0) == pytest.approx(
        model.c_eff_wh_per_k * (-1.5 - ff)
    )


def test_door_regime_borrows_a_trained_fit_and_marks_it():
    model = _learned()
    assert model.fit_is_fallback(False)
    assert not model.fit_is_fallback(True)
    assert model.k() == model.k(True)
    assert 0.0 < model.confidence() < model.confidence(True)
    diag = model.disturbance_diag(0.0)
    assert diag["fallback"]
    assert diag["coeffs_closed"] is None
    assert diag["coeffs_open"]["samples"] == model.fit_samples(True)


def test_default_door_migration_moves_qualified_history_once():
    raw = _learned().to_dict()
    raw["fit_closed"], raw["fit_open"] = raw["fit_open"], raw["fit_closed"]
    restored = ThermalModel.from_dict(raw, 27.0)
    moved = restored.fits[False]
    assert moved.samples > 0
    assert restored.migrate_default_closed_to_open()
    assert restored.fits[True] is moved
    assert restored.fits[False].samples == 0
    assert not restored.migrate_default_closed_to_open()


def test_default_door_migration_reuses_valid_legacy_centre_without_authority():
    model = ThermalModel.from_dict(
        {"fit_closed": {"theta": [0.4, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0], "samples": 90}},
        27.0,
    )
    assert model.migrate_default_closed_to_open()
    assert model.k(True) == pytest.approx(0.4)
    assert model.fit_samples(True) == 0
    assert model.confidence(True) == 0.0
    assert not model.migrate_default_closed_to_open()


def test_zone_snapshot_defaults_door_open():
    assert ZoneSnapshot(zone_id="z", name="z", n_rooms=1, temp=23.0).door_open


def test_diurnal_model_forecast():
    model = DiurnalModel()
    for step in range(24 * 12):
        hour = step / 12
        model.update(hour, sinusoidal_outdoor(hour))
    assert model.predict(15.0) == pytest.approx(sinusoidal_outdoor(15.0), abs=0.5)


def test_thermal_roundtrip_preserves_qualified_state():
    raw = _learned().to_dict()
    model = ThermalModel.from_dict(raw, 27.0)
    assert model.to_dict() == raw
    assert model.confidence(True) == pytest.approx(_learned().confidence(True))


def test_corrupt_regime_quarantines_dependent_summaries_and_keeps_other_regime():
    raw = _learned().to_dict()
    raw["fit_closed"]["committed"]["stats"]["info"][0][0] = math.nan
    raw["q_transient"] = 1.0
    raw["moisture"] = {"sources_kg_h": 0.1, "samples": 90}
    restored = ThermalModel.from_dict(raw, 27.0)
    assert restored.fits[False].stage == "quarantined"
    assert restored.fit_is_fallback(False)
    assert restored.confidence(True) == pytest.approx(_learned().confidence(True))
    assert not restored.moisture.supported
    assert restored.q_transient == 0.0


def _heating_run():
    return zone_ticks(
        LEARNED_TRUTH,
        start_ts=TS0 + 144 * 3600,
        hours=3,
        runs=(Run(144, 144.5, "heat", 2, 300),),
        moisture=Moisture(),
    )


def test_unused_quarantine_does_not_discard_new_evidence_on_every_restart():
    raw = _learned().to_dict()
    raw["fit_closed"]["committed"] = None
    model = ThermalModel.from_dict(raw, 27.0)
    assert model.fits[False].stage == "quarantined"
    feed(model, _heating_run())
    assert model.moisture.samples > 0
    assert model.delivery.ledgers["heat"].settled.episodes == 1
    restored = ThermalModel.from_dict(model.to_dict(), 27.0)
    assert restored.fits[False].quarantine == model.fits[False].quarantine
    assert restored.moisture == model.moisture
    assert restored.delivery.to_dict() == model.delivery.to_dict()
    assert restored.q_transient == model.q_transient


def test_stop_debounce_preserves_the_sole_run_until_settled():
    from custom_components.adaptive_comfort.core.power import ElectricalTracker
    from tests.test_electrical_evidence import BASE, sample

    def debounced():
        tracker = ElectricalTracker()
        for item in _heating_run():
            active = item.activity.reported_active
            evidence = tracker.observe(sample(item.ts, BASE + item.p_ac_w, conditioning=active))
            yield replace(
                item,
                compression_active=evidence.thermal_compression,
                plant_quiet=not active and evidence.thermal_compression is False,
                p_ac_w=evidence.p_ac_w,
            )

    model = ThermalModel.from_dict(_learned().to_dict(), 27.0)
    observations = feed(model, debounced())
    ledger = model.delivery.ledgers["heat"]
    assert ledger.settled.episodes == 1 and ledger.censored == 0
    first_tail = next(o.outcome for o in observations if o.outcome.kind is IntervalKind.TAIL)
    assert first_tail.interval.start_ts == TS0 + 144.5 * 3600
    assert first_tail.run_started_ts == TS0 + 144 * 3600
    assert first_tail.energy_wh == 0


def test_transient_overlay_does_not_change_fit_and_decays():
    model = ThermalModel.from_dict(_learned().to_dict(), 27.0)
    theta = model.fits[True].theta
    model.q_transient = 0.0
    baseline = model.free_float_rate(23.0, 19.0, 12.0, True)
    model.update_q_transient(-2.0)
    assert -Q_TRANSIENT_MAX < model.q_transient < 0.0
    cool = model.free_float_rate(23.0, 19.0, 12.0, True)
    assert cool == pytest.approx(baseline + model.q_transient)
    held = model.q_transient
    assert model.update_q_transient(-12.0) == held
    assert held < model.forget_q_transient(1.0) < 0.0
    assert model.fits[True].theta == theta


def test_weather_gains_are_shared_by_passive_rate_and_sensible_power():
    model = ThermalModel(30.0, prior=(0.07, 0.0, 0.8, 1.2, 0.0, 0.0, 0.0))
    assert model.q_eff(0.0, solar_scale=0.0) == model.q_mean()
    clear = model.free_float_rate(22.0, 20.0, 0.0)
    cloudy = model.free_float_rate(22.0, 20.0, 0.0, solar_scale=0.0, rain_sink_k_per_h=-0.4)
    watts = model.sensible_power_w(22.0, 20.0, 0.0, 0.0, solar_scale=0.0, rain_sink_k_per_h=-0.4)
    assert cloudy == pytest.approx(clear - 1.2 - 0.4)
    assert watts == pytest.approx(-cloudy * model.c_eff_wh_per_k)
    assert model.free_float_rate(25.0, 25.0, 0.0) > 0.0  # attractor above outdoor


def test_cloud_and_rain_bounds():
    assert clearness_index(None, None) == 1.0
    assert rain_sink_k_per_h(None, None) == 0.0
    assert precip_weight(None) == 0.0
    assert clearness_index(1.0) == pytest.approx(0.15)
    assert clearness_index(100) == clearness_index(1.0)
    assert -0.8 <= rain_sink_k_per_h(8.0, 90.0) < 0.0


def test_solar_regressors_leave_exchange_and_mean_intact():
    clear = regressors(1.0, 0.5, 0.0, 1.0)
    cloudy = regressors(1.0, 0.5, 0.0, 0.0)
    assert clear[:3] == cloudy[:3] == [1.0, 0.5, 1.0]
    assert cloudy[3:] == [0.0] * 4
    assert clear[3] != 0.0


@pytest.mark.parametrize("offset_k", [0.0, -2.0, 2.0])
def test_plan_divergence_replay_stays_bounded(offset_k):
    """Plan §13.4 Euler truth and bias. The old cold-biased fit reached -7e22 K/h."""
    model = ThermalModel(27.0)
    truth = Truth()
    temp = 22.0
    for i in range(12 * 24 * 20):
        hour = i / 12
        outside, other = plan_outdoor(hour), plan_house(hour)
        next_temp = temp + truth.rate(temp, outside, other, hour, 1.0) / 12
        measured = outside + offset_k * (outside < 13.0)
        ts = TS0 + i * 300.0
        interval = ZoneInterval(
            ts, ts + 300.0, temp, next_temp, (temp + next_temp) / 2.0, measured, other, hour % 24.0
        )
        model.observe(IntervalOutcome(interval, IntervalKind.PASSIVE))
        temp = next_temp
        if i in (287, 1439, 5759):
            drift = model.free_float_rate(22.0, 10.0, 12.0, True, 22.0, include_transient=False)
            assert -1.5 < drift < 0.0
            assert -3.0 <= model.q_hat(12.0, True) <= 3.0
    assert drift == pytest.approx(-0.74, abs=0.04 if offset_k == 0 else 0.35)
    assert model.confidence(True) > 0.5


@pytest.mark.parametrize("volume", [12.0, 90.0])
def test_cold_bias_with_jitter_noise_and_gaps_preserves_normalized_dynamics(volume):
    model = trained_model(
        volume_m3=volume,
        days=20.0,
        observed_outdoor=lambda outside, _hour: outside - 2.0 * (outside < 13.0),
        noise_k=0.025,
        jitter_s=12.0,
        gap_probability=0.003,
    )
    fit = model.fits[True]
    assert fit.samples > 2500
    assert model.free_float_rate(22.0, 10.0, 12.0, True, 22.0) == pytest.approx(-0.74, abs=0.4)
    assert 0.0 < model.confidence(True) <= 1.0
    assert fit.quarantine is None
    assert model.c_eff_wh_per_k == pytest.approx(model.furniture_factor * 0.34 * volume)


def test_only_confirmed_raw_readings_update_moisture_and_transient():
    from custom_components.adaptive_comfort.core.tail_decay import Residual
    from custom_components.adaptive_comfort.core.thermal_intervals import SettlingSample
    from tests.thermal_fixtures import passive_intervals

    model = ThermalModel.from_dict(_learned().to_dict(), 27.0)
    fit = model.fits[True]
    assert fit.delivery_basis_problem() is None
    start = fit.last_accepted_ts + 7200
    early, late = passive_intervals(hours=0.25, start_ts=start, moisture=Moisture())[:2]
    before = model.q_transient, model.moisture.samples
    update = model.observe_settling(SettlingSample(early, Residual(0.3, 0.01, 2700)))
    assert update.proposal_only and (model.q_transient, model.moisture.samples) == before
    control = ThermalModel.from_dict(model.to_dict(), 27.0)
    measured = model.observe_settling(
        SettlingSample(late, Residual(0.05, 0.0001, 3000, raw_bound_k_per_h=0.07), settled=True)
    )
    raw = control.observe(IntervalOutcome(late, IntervalKind.PASSIVE)).passive
    assert model.moisture.samples == before[1] + 1
    assert model.moisture == control.moisture
    assert model.q_transient == control.q_transient
    assert measured.innovation_k_per_h == raw.innovation_k_per_h
    assert 0 < measured.weight < raw.weight
    assert fit.pending.stats.count == control.fits[True].pending.stats.count
