"""AC delivery evidence: sign before magnitude, run episodes, mode-split ledgers (plan S8, P3)."""

import copy
import math
from functools import cache

import pytest

from custom_components.adaptive_comfort.core.delivery import (
    EPISODE_MIN_WH,
    LEDGER_FORGET,
    DeliveryEvidence,
    DeliveryObservation,
    ResponseStatus,
    along,
    delivery_status,
)
from custom_components.adaptive_comfort.core.moisture import (
    MOISTURE_MIN_SAMPLES,
    MoistureBaseline,
    moisture_balance_kg_h,
)
from custom_components.adaptive_comfort.core.psychro import AIR_DENSITY_KG_M3, H_FG_WH_KG
from custom_components.adaptive_comfort.core.thermal import ThermalModel
from custom_components.adaptive_comfort.core.thermal_intervals import (
    DeliveryPhase,
    IntervalKind,
    IntervalOutcome,
    ZoneInterval,
)
from custom_components.adaptive_comfort.core.types import MODE_COOL, MODE_HEAT
from tests.thermal_fixtures import TRUTH, VOLUME_M3, Moisture, Run, feed, zone_ticks

STEADY, STARTUP, HOLD, TAIL = (
    DeliveryPhase.STEADY,
    DeliveryPhase.STARTUP,
    DeliveryPhase.HOLD,
    DeliveryPhase.TAIL,
)
TRAINED_H = 144.0  # six days of settled quiet before the first run
P_AC_W = 30.0


def _runs(mode: str, heat_k_per_h: float, **kw) -> tuple[Run, ...]:
    """Three sole 2 h runs, 6 h apart, after the passive model has matured."""
    return tuple(
        Run(TRAINED_H + 6 * i, TRAINED_H + 6 * i + 2, mode, heat_k_per_h, P_AC_W, **kw)
        for i in range(3)
    )


@cache
def _scenario(runs: tuple[Run, ...], moisture: Moisture | None = None, n_rooms: int = 1):
    """Model and observations of one tick stream; the last run's tail settles to quiet."""
    model = ThermalModel(VOLUME_M3)
    ticks = zone_ticks(TRUTH, hours=runs[-1].end_h + 2.0, runs=runs, moisture=moisture)
    return model, tuple(feed(model, ticks, n_rooms=n_rooms))


def _deliveries(observations, phase: DeliveryPhase | None = None) -> list[DeliveryObservation]:
    return [
        o.delivery
        for o in observations
        if o.delivery is not None and (phase is None or o.delivery.phase is phase)
    ]


COOL = _runs(MODE_COOL, -2.0)
HEAT = _runs(MODE_HEAT, 2.0)
EXPECTED_K_PER_KWH = 2.0 * 2.0 / (P_AC_W * 2.0 / 1000.0)  # 4 K per 60 Wh


# -- sign before magnitude ------------------------------------------------------------------


@pytest.mark.parametrize(
    ("along_k_per_h", "phase", "status"),
    [
        (0.5, STEADY, ResponseStatus.CONSISTENT),
        (0.5, STARTUP, ResponseStatus.CONSISTENT),
        (0.15, STEADY, ResponseStatus.INDETERMINATE),
        (-0.15, STEADY, ResponseStatus.INDETERMINATE),
        (-0.15, TAIL, ResponseStatus.INDETERMINATE),
        (-0.5, STARTUP, ResponseStatus.LAG),
        (-0.5, TAIL, ResponseStatus.REBOUND),
        (-0.5, STEADY, ResponseStatus.WRONG_DIRECTION),
        (-0.5, HOLD, ResponseStatus.WRONG_DIRECTION),
    ],
)
def test_status_checks_sign_before_magnitude(along_k_per_h, phase, status):
    assert delivery_status(along_k_per_h, 0.1, phase) is status  # noise band is +-0.2


def test_direction_is_symmetric_between_modes():
    assert along(MODE_HEAT, 1.5) == 1.5
    assert along(MODE_COOL, -1.5) == 1.5
    assert along(MODE_COOL, 1.5) == -1.5


@pytest.mark.parametrize(
    "status",
    [ResponseStatus.LAG, ResponseStatus.REBOUND, ResponseStatus.WRONG_DIRECTION],
)
def test_only_sign_consistent_intervals_publish_a_magnitude(status):
    obs = DeliveryObservation(0.0, 300.0, MODE_COOL, STEADY, status, None, 0.5, 0.1, 20.0, 0.0)
    assert not obs.usable


# -- runs through the model -------------------------------------------------------------------


@pytest.mark.parametrize(("runs", "sign"), [(COOL, -1.0), (HEAT, 1.0)])
def test_runs_deliver_the_true_response_in_the_selected_direction(runs, sign):
    model, observations = _scenario(runs)
    steady = _deliveries(observations, STEADY)
    assert len(steady) > 30
    for obs in steady:
        assert obs.status is ResponseStatus.CONSISTENT and obs.usable
        assert obs.response_k_per_h == pytest.approx(sign * 2.0, abs=0.01)
        assert obs.sensible_w == pytest.approx(model.c_eff_wh_per_k * obs.response_k_per_h)
    ledger = model.delivery.ledgers[runs[0].mode]
    other = model.delivery.ledgers[MODE_HEAT if runs[0].mode == MODE_COOL else MODE_COOL]
    assert (ledger.total.episodes, ledger.censored, ledger.rejected) == (3, 0, {})
    assert ledger.response_k_per_kwh() == pytest.approx(EXPECTED_K_PER_KWH, rel=0.01)
    assert other.total.episodes == 0  # seasons never mix


def test_episode_includes_its_post_run_tail():
    _, observations = _scenario(COOL)
    tails = [o for o in observations if o.outcome.kind is IntervalKind.TAIL]
    run_ids = {o.outcome.run_started_ts for o in observations if o.delivery is not None}
    assert tails and len(run_ids) == 3  # one identity per run, tails included
    assert all(o.delivery.phase is TAIL for o in tails)


def test_heating_latent_is_zero_and_its_ratio_is_complete():
    model, observations = _scenario(HEAT)
    assert all(obs.latent_w == 0.0 for obs in _deliveries(observations))
    estimate = model.cop_estimate(MODE_HEAT)
    assert estimate.complete and estimate.plausible
    assert model.delivery.last_mode == MODE_HEAT and model.cop == estimate.value


def test_cooling_without_defended_latent_is_an_incomplete_lower_bound():
    model, observations = _scenario(COOL)
    assert all(obs.latent_w is None for obs in _deliveries(observations, STEADY))
    estimate = model.cop_estimate(MODE_COOL)
    assert not estimate.complete
    expected = model.c_eff_wh_per_k * 4.0 / (P_AC_W * 2.0)
    assert estimate.value == pytest.approx(expected, rel=0.01)  # sensible only
    assert model.cop is None  # never published as the zone COP


def test_cooling_with_defended_latent_counts_coil_removal_once():
    runs = _runs(MODE_COOL, -2.0, removal_kg_h=0.1)
    model, observations = _scenario(runs, Moisture())
    assert model.moisture.supported
    assert model.moisture.sources_kg_h == pytest.approx(Moisture().source_kg_h, abs=0.002)
    for obs in _deliveries(observations, STEADY):
        assert obs.latent_w == pytest.approx(0.1 * H_FG_WH_KG, rel=0.02)
    estimate = model.cop_estimate(MODE_COOL)
    assert estimate.complete
    delivered_wh = model.c_eff_wh_per_k * 4.0 + 0.1 * H_FG_WH_KG * 2.0
    assert estimate.value == pytest.approx(delivered_wh / (P_AC_W * 2.0), rel=0.02)
    assert model.cop == estimate.value


def test_wrong_direction_rejects_the_whole_episode():
    model, observations = _scenario(_runs(MODE_COOL, 1.5))
    assert {o.status for o in _deliveries(observations, STARTUP)} == {ResponseStatus.LAG}
    assert {o.status for o in _deliveries(observations, STEADY)} == {ResponseStatus.WRONG_DIRECTION}
    ledger = model.delivery.ledgers[MODE_COOL]
    assert ledger.total.episodes == 0
    assert ledger.rejected == {"wrong_direction": 3}
    assert model.cop_estimate(MODE_COOL) is None


def test_selected_hold_before_compression_is_not_evidence_against_direction():
    model, observations = _scenario(_runs(MODE_COOL, -2.0, lag_h=0.25))
    hold = _deliveries(observations, HOLD)
    assert hold and {o.status for o in hold} == {ResponseStatus.INDETERMINATE}
    assert model.delivery.ledgers[MODE_COOL].total.episodes == 3


def test_delivery_without_a_learned_passive_basis_is_unavailable():
    runs = (Run(1.0, 3.0, MODE_COOL, -2.0, P_AC_W),)
    model = ThermalModel(VOLUME_M3)
    observations = feed(model, zone_ticks(TRUTH, hours=6.0, runs=runs))
    deliveries = _deliveries(observations)
    assert deliveries and all(o.status is ResponseStatus.UNAVAILABLE for o in deliveries)
    assert {o.reason for o in deliveries} == {"passive_unlearned"}
    assert all(o.response_k_per_h is None for o in deliveries)
    assert model.delivery.ledgers[MODE_COOL].rejected == {"passive_unlearned": 1}


def test_mirrored_heads_split_the_plant_energy():
    single, _ = _scenario(COOL)
    double, _ = _scenario(COOL, n_rooms=2)
    one = single.delivery.ledgers[MODE_COOL].response_k_per_kwh()
    two = double.delivery.ledgers[MODE_COOL].response_k_per_kwh()
    assert two == pytest.approx(2.0 * one)


def test_response_is_identifiable_while_cop_carries_the_capacitance_prior():
    model, _ = _scenario(_runs(MODE_COOL, -2.0, removal_kg_h=0.1), Moisture())
    scaled = copy.deepcopy(model)
    scaled.furniture_factor *= 2.0
    base, doubled = model.cop_estimate(MODE_COOL), scaled.cop_estimate(MODE_COOL)
    assert doubled.response_k_per_kwh == base.response_k_per_kwh
    sums = model.delivery.ledgers[MODE_COOL].with_latent
    sensible = model.c_eff_wh_per_k * sums.response_k / sums.energy_wh
    assert doubled.value - base.value == pytest.approx(sensible)  # latent is not rescaled
    assert base.scale_source == "volume_prior"
    assert model.diagnostics(True)["scale"]["source"] == "volume_prior"


# -- ledger arithmetic ------------------------------------------------------------------------

DT_H = 300.0 / 3600.0


def _interval(start_ts: float) -> ZoneInterval:
    return ZoneInterval(start_ts, start_ts + 300.0, 22.0, 22.0, 22.0, 12.0, 22.0, 12.0)


def _stage(
    evidence: DeliveryEvidence,
    start_ts: float,
    response_k_per_h: float | None,
    *,
    mode: str = MODE_COOL,
    kind: IntervalKind = IntervalKind.DELIVERY,
    run: float = 0.0,
    energy_wh: float | None = 10.0,
    sole: bool = True,
    status: ResponseStatus = ResponseStatus.CONSISTENT,
    latent_w: float | None = 0.0,
) -> None:
    phase = TAIL if kind is IntervalKind.TAIL else STEADY
    outcome = IntervalOutcome(
        _interval(start_ts), kind, None, mode, phase, sole, energy_wh, run_started_ts=run
    )
    reason = "passive_unlearned" if status is ResponseStatus.UNAVAILABLE else None
    obs = DeliveryObservation(
        start_ts,
        start_ts + 300.0,
        mode,
        phase,
        status,
        reason,
        response_k_per_h,
        0.1,
        None,
        latent_w,
    )
    evidence.stage(outcome, obs, n_rooms=1)


def _episode(evidence, run: float, responses, energy_wh: float, **kw) -> None:
    for i, response in enumerate(responses):
        _stage(evidence, run + 300.0 * i, response, run=run, energy_wh=energy_wh, **kw)
    evidence.close(censored=False)


def test_ledger_is_a_forgotten_ratio_of_sums():
    evidence = DeliveryEvidence()
    _episode(evidence, 0.0, [-2.0] * 3, 10.0)  # 0.5 K over 30 Wh
    _episode(evidence, 1e4, [-1.0] * 6, 5.0)  # 0.5 K over 30 Wh
    _episode(evidence, 2e4, [-4.0] * 2, 15.0)  # 0.667 K over 30 Wh
    f = LEDGER_FORGET
    response = f * f * 0.5 + f * 0.5 + 4.0 * 2 * DT_H
    energy = (f * f + f + 1.0) * 30.0
    ledger = evidence.ledgers[MODE_COOL]
    assert ledger.response_k_per_kwh() == pytest.approx(response / (energy / 1000.0))
    assert evidence.ledgers[MODE_HEAT].total.episodes == 0


def test_ledger_needs_three_episodes():
    evidence = DeliveryEvidence()
    _episode(evidence, 0.0, [-2.0] * 3, 10.0)
    _episode(evidence, 1e4, [-2.0] * 3, 10.0)
    assert evidence.ledgers[MODE_COOL].response_k_per_kwh() is None
    assert evidence.estimate(MODE_COOL, 40.0, "volume_prior") is None


def test_censored_episodes_keep_matched_response_but_do_not_establish_cop():
    evidence = DeliveryEvidence()
    for run in (0.0, 3600.0, 7200.0):
        _stage(evidence, run, 2.0, mode=MODE_HEAT, run=run, energy_wh=30.0)
        evidence.close(censored=True)
    ledger = evidence.ledgers[MODE_HEAT]
    assert ledger.censored == 3
    assert ledger.response_k_per_kwh() == pytest.approx(2.0 * DT_H / 0.030)
    assert evidence.estimate(MODE_HEAT, 40.0, "volume_prior") is None


@pytest.mark.parametrize(
    ("override", "reason"),
    [
        ({"sole": False}, "shared_plant"),
        ({"energy_wh": None}, "energy_unknown"),
        ({"energy_wh": math.nan}, "energy_unknown"),
        ({"status": ResponseStatus.UNAVAILABLE, "response": None}, "passive_unlearned"),
        ({"status": ResponseStatus.WRONG_DIRECTION, "response": 1.0}, "wrong_direction"),
    ],
)
def test_one_defective_interval_rejects_the_episode(override, reason):
    evidence = DeliveryEvidence()
    response = override.pop("response", -2.0)
    _stage(evidence, 0.0, -2.0)
    _stage(evidence, 300.0, response, **override)
    _stage(evidence, 600.0, -2.0)
    evidence.close(censored=False)
    ledger = evidence.ledgers[MODE_COOL]
    assert ledger.total.episodes == 0 and ledger.rejected == {reason: 1}


def test_low_energy_episode_is_rejected():
    evidence = DeliveryEvidence()
    _episode(evidence, 0.0, [-2.0], EPISODE_MIN_WH / 2.0)
    assert evidence.ledgers[MODE_COOL].rejected == {"low_energy": 1}


def test_a_new_run_closes_the_previous_episode_censored():
    evidence = DeliveryEvidence()
    _stage(evidence, 0.0, -2.0, energy_wh=30.0, run=0.0)
    _stage(evidence, 300.0, -2.0, energy_wh=30.0, run=300.0)  # same mode, another run
    ledger = evidence.ledgers[MODE_COOL]
    assert (ledger.total.episodes, ledger.censored) == (1, 1)


def test_a_direction_change_closes_the_episode():
    evidence = DeliveryEvidence()
    _stage(evidence, 0.0, -2.0, energy_wh=30.0)
    _stage(evidence, 300.0, 2.0, energy_wh=30.0, mode=MODE_HEAT)
    assert evidence.ledgers[MODE_COOL].total.episodes == 1
    evidence.close(censored=False)
    assert evidence.ledgers[MODE_HEAT].total.episodes == 1
    assert evidence.last_mode == MODE_HEAT


def test_missing_in_run_coverage_invalidates_the_episode():
    evidence = DeliveryEvidence()
    _stage(evidence, 0.0, -2.0, energy_wh=30.0)
    _stage(evidence, 600.0, -2.0, energy_wh=30.0)
    evidence.close(censored=False)
    ledger = evidence.ledgers[MODE_COOL]
    assert ledger.total.episodes == 0
    assert ledger.rejected == {"thermal_gap": 1}


def test_tail_rebound_nets_out_of_its_episode():
    evidence = DeliveryEvidence()
    _stage(evidence, 0.0, -2.0, energy_wh=30.0)
    _stage(evidence, 300.0, -2.0, energy_wh=30.0)
    _stage(
        evidence,
        600.0,
        0.8,
        kind=IntervalKind.TAIL,
        energy_wh=0.0,
        status=ResponseStatus.REBOUND,
    )
    evidence.close(censored=False)
    sums = evidence.ledgers[MODE_COOL].total
    assert sums.response_k == pytest.approx((2.0 + 2.0 - 0.8) * DT_H)
    assert sums.energy_wh == 60.0


def test_tail_without_an_observed_run_is_not_an_episode():
    evidence = DeliveryEvidence()
    _stage(evidence, 0.0, -0.5, kind=IntervalKind.TAIL, energy_wh=0.0)
    assert evidence.diagnostics(40.0, "volume_prior")["open_episode"] is False


def test_cooling_completeness_requires_latent_on_every_interval():
    evidence = DeliveryEvidence()
    for run in (0.0, 1e4, 2e4):
        _stage(evidence, run, -2.0, run=run, energy_wh=30.0, latent_w=50.0)
        _stage(evidence, run + 300.0, -2.0, run=run, energy_wh=30.0, latent_w=None)
        evidence.close(censored=False)
    ledger = evidence.ledgers[MODE_COOL]
    assert (ledger.total.episodes, ledger.with_latent.episodes) == (3, 0)
    estimate = evidence.estimate(MODE_COOL, 40.0, "volume_prior")
    assert not estimate.complete
    assert estimate.value == pytest.approx(40.0 * ledger.total.response_k / ledger.total.energy_wh)


def test_evidence_roundtrip_and_section_quarantine():
    evidence = DeliveryEvidence()
    _episode(evidence, 0.0, [-2.0] * 3, 10.0)
    _episode(evidence, 1e4, [2.0] * 3, 10.0, mode=MODE_HEAT)
    data = evidence.to_dict()
    assert DeliveryEvidence.from_dict(copy.deepcopy(data)).to_dict() == data
    data["ledgers"][MODE_COOL]["total"] = [math.nan, 1.0, 0.0, 1]
    data["last_mode"] = "dry"
    restored = DeliveryEvidence.from_dict(data)
    assert restored.ledgers[MODE_COOL].total.episodes == 0  # corrupt section restarts
    assert restored.ledgers[MODE_HEAT].total.episodes == 1  # the other survives
    assert restored.last_mode is None


# -- moisture -----------------------------------------------------------------------------------


def _humid(w_start: float, w_end: float, w_out: float) -> ZoneInterval:
    return ZoneInterval(
        0.0,
        300.0,
        22.0,
        22.0,
        22.0,
        12.0,
        22.0,
        12.0,
        w_start=w_start,
        w_end=w_end,
        w_out_mean=w_out,
    )


def test_moisture_balance_matches_the_mass_balance():
    interval = _humid(0.008, 0.0079, 0.006)
    flow = 0.12 * VOLUME_M3
    expected = (
        AIR_DENSITY_KG_M3 * (flow * (0.006 - 0.00795) - VOLUME_M3 * (-0.0001 / interval.dt_h))
        + 0.03
    )
    assert moisture_balance_kg_h(interval, VOLUME_M3, flow, 0.03) == pytest.approx(expected)
    assert moisture_balance_kg_h(_interval(0.0), VOLUME_M3, flow, 0.0) is None


def test_moisture_source_is_an_unclipped_ewma_floored_only_at_use():
    baseline = MoistureBaseline()
    flow = 0.12 * VOLUME_M3
    drying = _humid(0.008, 0.0078, 0.008)  # a sink: negative implied source
    for _ in range(MOISTURE_MIN_SAMPLES - 1):
        assert baseline.observe_passive(drying, VOLUME_M3, flow)
        assert baseline.removal_kg_h(drying, VOLUME_M3, flow) is None  # not yet defended
    baseline.observe_passive(drying, VOLUME_M3, flow)
    assert baseline.supported and baseline.sources_kg_h < 0.0
    expected = moisture_balance_kg_h(drying, VOLUME_M3, flow, 0.0)
    assert baseline.removal_kg_h(drying, VOLUME_M3, flow) == pytest.approx(expected)


def test_moisture_learning_refuses_unpaired_or_absurd_intervals():
    baseline = MoistureBaseline()
    assert not baseline.observe_passive(_interval(0.0), VOLUME_M3, 3.0)
    assert not baseline.observe_passive(_humid(0.008, 0.016, 0.008), VOLUME_M3, 3.0)  # 3 kg/h
    assert baseline.samples == 0


def test_cooling_moisture_withholds_spikes_and_unexplained_humidification():
    baseline = MoistureBaseline(0.0, MOISTURE_MIN_SAMPLES)
    assert baseline.removal_kg_h(_humid(0.008, 0.008, 0.008), VOLUME_M3, 3.0) == 0.0
    assert baseline.removal_kg_h(_humid(0.008, 0.009, 0.008), VOLUME_M3, 3.0) is None
    assert baseline.removal_kg_h(_humid(0.019, 0.008, 0.008), VOLUME_M3, 3.0) is None


@pytest.mark.parametrize(
    "raw",
    [
        {"sources_kg_h": math.nan, "samples": 30},
        {"sources_kg_h": 5.0, "samples": 30},
        {"sources_kg_h": 0.02, "samples": -1},
        {"samples": 30},
    ],
)
def test_moisture_restore_rejects_invalid_state(raw):
    with pytest.raises((ValueError, KeyError)):
        MoistureBaseline.from_dict(raw)


def test_outdoor_moisture_flow_uses_outdoor_exchange_only():
    model = ThermalModel(30.0, prior=(0.1, 1.5, 0.0, 0.0, 0.0, 0.0, 0.0))
    assert model.outdoor_airflow_m3h(True) == pytest.approx(3.0)
    assert model.outdoor_airflow_m3h(True, outdoor_exhaust_on=True) == pytest.approx(7.5)
