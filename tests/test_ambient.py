"""Outdoor ambient apart from equipment, timestamp-aligned forecasts and aux
boundaries (plan S1, S2, S6, S9).

Equipment physics come from the oracle house: its outdoor probe reads the
unit's own exhaust (cooler while heating, warmer while cooling, relaxing
after a stop), quantized to 0.5 K, exactly what the filter must see through.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from itertools import pairwise
from zoneinfo import ZoneInfo

import pytest

from custom_components.adaptive_comfort.core.ambient import (
    CLIMATOLOGY_SIGMA_K,
    FORECAST_MAX_AGE_S,
    POST_RESTART_BIAS_VAR,
    TRUST_SIGMA_K,
    AmbientEstimator,
    AmbientPrior,
    AmbientSource,
    AuxBoundary,
    PlantActivity,
    ProbePhase,
    ambient_path,
    forecast_prior,
    parse_forecast,
)
from custom_components.adaptive_comfort.core.simulator import (
    COOL,
    HEAT,
    OFF,
    HeadCommand,
    HeadSpec,
    OracleHouse,
    PlantSpec,
    SimRoom,
)
from custom_components.adaptive_comfort.core.source import (
    POLICY_OUTDOOR_PROBE,
    POLICY_ROOM,
    POLICY_WEATHER,
    Observation,
    Quality,
    Quantity,
    SourceRegistry,
    observe,
)
from custom_components.adaptive_comfort.core.types import MODE_COOL, MODE_HEAT

T0 = 1_750_000_000.0
MIN = 60.0
HOUR = 3600.0
CLIMATOLOGY = AmbientPrior(15.0, CLIMATOLOGY_SIGMA_K, AmbientSource.CLIMATOLOGY)


def _constant(value: float) -> Callable[[float], float]:
    return lambda _hour: value


class Rig:
    """Oracle plant sampled like the runtime: admitted reports, metered activity."""

    def __init__(
        self,
        ambient: Callable[[float], float],
        *,
        weather_every_s: float | None = None,
        weather_offset_k: float = 0.0,
        weather_alias: bool = False,
    ) -> None:
        room = SimRoom("r", k=0.3, temp=20.0, mass_wh_per_k=1000.0, mass_ua_w_per_k=400.0)
        head = HeadSpec("h", "r", capacity_w=2500.0)
        self.house = OracleHouse([room], [head], PlantSpec(start_delay_s=120.0), ambient=ambient)
        self.est = AmbientEstimator()
        self.sources = SourceRegistry()
        self.weather_every_s = weather_every_s
        self.weather_offset_k = weather_offset_k
        self.weather_alias = weather_alias
        self.probe_alive = True
        self.prior: Callable[[float], AmbientPrior] = lambda _ts: CLIMATOLOGY
        self._weather: tuple[float, float] | None = None
        self.log: list[dict] = []

    @property
    def now(self) -> float:
        return T0 + self.house.t_s

    def activity(self) -> PlantActivity:
        reading = self.house.head_reading("h")
        directions = {"heating": {MODE_HEAT}, "cooling": {MODE_COOL}}.get(reading.action, set())
        standby = self.house.plant.spec.standby_w
        compressing = self.house.electrical_w >= standby + 50.0
        drive = self.house.electrical_w - standby if compressing else None
        return PlantActivity(frozenset(directions), compressing, drive)

    def _probe(self, now: float) -> Observation:
        raw = self.house.outdoor_reading() if self.probe_alive else "unavailable"
        obs = observe("sensor.probe", Quantity.TEMPERATURE, raw, received_ts=now, observed_ts=now)
        return self.sources.admit(obs, POLICY_OUTDOOR_PROBE)

    def _weather_obs(self, now: float, probe: Observation) -> Observation | None:
        if self.weather_alias:  # a "weather" entity that republishes the probe
            obs = observe(
                "weather#t", Quantity.TEMPERATURE, probe.raw, received_ts=now, observed_ts=now
            )
            return self.sources.admit(obs, POLICY_WEATHER)
        if self.weather_every_s is None:
            return None
        if self._weather is None or now - self._weather[0] >= self.weather_every_s:
            self._weather = (now, round(self.house.ambient_c() + self.weather_offset_k, 1))
        ts, value = self._weather
        obs = observe("weather#t", Quantity.TEMPERATURE, value, received_ts=now, observed_ts=ts)
        return self.sources.admit(obs, POLICY_WEATHER)

    def run(self, minutes: float, label: str = "") -> list[dict]:
        rows = []
        for _ in range(round(minutes)):
            self.house.advance(MIN)
            now = self.now
            probe = self._probe(now)
            weather = self._weather_obs(now, probe)
            estimate = self.est.update(
                now, probe=probe, weather=weather, activity=self.activity(), prior=self.prior(now)
            )
            rows.append(
                {
                    "label": label,
                    "truth": self.house.ambient_c(),
                    "probe": probe.value,
                    "estimate": estimate,
                    "error": abs(estimate.value_c - self.house.ambient_c()),
                }
            )
        self.log.extend(rows)
        return rows

    def command(self, mode: str) -> None:
        self.house.command("h", HeadCommand(OFF) if mode == OFF else HeadCommand(mode, drive=1.0))

    def episode(self, mode: str, run_min: float = 60.0, off_min: float = 60.0) -> list[dict]:
        self.command(mode)
        rows = self.run(run_min, "run")
        self.command(OFF)
        return rows + self.run(off_min, "off")


# -- S1: equipment transitions are not weather ------------------------------------------


@pytest.mark.parametrize(("mode", "ambient"), [(HEAT, 10.0), (COOL, 32.0)])
def test_first_run_moves_probe_not_ambient(mode, ambient):
    """No learned bias yet: the probe step is absorbed by the bias state."""
    rig = Rig(_constant(ambient))
    rig.run(60, "quiet")
    rows = rig.episode(mode)
    probe_error = max(abs(r["probe"] - ambient) for r in rows)
    assert probe_error >= 1.0  # the oracle probe really is biased by the run
    assert max(r["error"] for r in rows) <= 0.6
    end = rows[-1]["estimate"]
    assert end.trusted and end.source is AmbientSource.PROBE
    assert end.phase is ProbePhase.QUIET


@pytest.mark.parametrize(
    ("mode", "ambient", "direction"), [(HEAT, 10.0, MODE_HEAT), (COOL, 32.0, MODE_COOL)]
)
def test_natural_episodes_learn_the_probe_bias(mode, ambient, direction):
    rig = Rig(_constant(ambient))
    rig.run(60, "quiet")
    settled_bias = []
    for _ in range(4):
        rows = rig.episode(mode)
        run_rows = [r for r in rows if r["label"] == "run"]
        settled_bias.append(sum(r["probe"] - ambient for r in run_rows[-20:]) / 20)
    model = rig.est.models[direction]
    assert model.episodes == 4
    assert rig.est.last_episode == "fitted_bridge"  # no weather: quiet anchors bridge it
    observed = sum(settled_bias) / len(settled_bias)
    assert model.beta_k == pytest.approx(observed, abs=0.35)
    assert (model.beta_k < 0) == (mode == HEAT)  # learned, not assumed
    # With a learned bias the probe keeps ambient trusted and accurate mid-run,
    # once the modelled onset has settled; the onset itself is carried.
    rise_s = model.rise_s  # this episode refines the model when it closes
    rows = rig.episode(mode)
    assert all(r["estimate"].trusted for r in rows)
    assert max(r["error"] for r in rows) <= 0.35
    run_rows = [r for r in rows if r["label"] == "run"]  # the run is reported from row 0
    onset = [r["estimate"].source for k, r in enumerate(run_rows) if k * MIN < rise_s]
    settled = [r["estimate"].source for k, r in enumerate(run_rows) if k * MIN >= rise_s]
    assert onset and settled
    assert set(onset) == {AmbientSource.CARRIED}
    assert set(settled) == {AmbientSource.PROBE_CORRECTED}


def _feed(est, sources, start, minutes, value, activity, prior=CLIMATOLOGY):
    estimate = None
    for k in range(minutes):
        ts = start + 60.0 * k
        obs = observe("p", Quantity.TEMPERATURE, value, received_ts=ts, observed_ts=ts)
        estimate = est.update(
            ts,
            probe=sources.admit(obs, POLICY_OUTDOOR_PROBE),
            weather=None,
            activity=activity,
            prior=prior,
        )
    return estimate


def test_abrupt_probe_step_at_run_start_is_attributed_to_the_equipment():
    """A persisting jump is confirmed into the bias state, not split into ambient."""
    est, sources = AmbientEstimator(), SourceRegistry()
    _feed(est, sources, T0, 60, 10.0, PlantActivity(compressing=False))
    heating = PlantActivity(frozenset({MODE_HEAT}), True, 900.0)
    worst = min(_feed(est, sources, T0 + 3600 + 60 * k, 1, 8.0, heating).value_c for k in range(60))
    assert worst >= 9.5
    assert est.estimate.probe_bias_k == pytest.approx(-2.0, abs=0.5)


@pytest.mark.parametrize("direction", [MODE_HEAT, MODE_COOL, None])
@pytest.mark.parametrize("quiet_minutes", [0, 5, 60])
def test_unidentified_probe_cannot_refresh_ambient(direction, quiet_minutes):
    est, sources = AmbientEstimator(), SourceRegistry()
    quiet = PlantActivity(compressing=False)
    if quiet_minutes:
        _feed(est, sources, T0, quiet_minutes, 15.0, quiet)
    anchor = est.evidence_ts
    active = PlantActivity(frozenset({direction}) if direction else frozenset(), True)
    start = T0 + quiet_minutes * MIN
    value = 17.0 if direction == MODE_COOL else 13.0
    for k in range(120):
        estimate = _feed(est, sources, start + k * MIN, 1, value, active)
        assert estimate.value_c == pytest.approx(15.0, abs=0.05)
        assert estimate.evidence_ts == anchor
        assert not estimate.new_evidence
    assert not estimate.trusted and estimate.sigma_k > TRUST_SIGMA_K
    # Neither a stop nor the still-biased early tail establishes a quiet anchor.
    tail = _feed(est, sources, start + 2 * HOUR, 10, value, quiet)
    assert not tail.trusted and tail.evidence_ts == anchor
    recovered = _feed(est, sources, start + 2 * HOUR + 10 * MIN, 50, 15.0, quiet)
    assert recovered.trusted and recovered.source is AmbientSource.PROBE
    assert recovered.value_c == pytest.approx(15.0, abs=0.1)


@pytest.mark.parametrize("quiet_minutes", [0, 5, 60])
def test_abrupt_onset_against_a_learned_ramp_stays_out_of_ambient(quiet_minutes):
    """The unit steps 2 K at once while the model expects a 5 min ramp."""
    est, sources = AmbientEstimator(), SourceRegistry()
    model = est.models[MODE_HEAT]
    model.episodes, model.beta_k, model.disp_var = 10, -2.0, 0.05
    quiet = PlantActivity(compressing=False)
    if quiet_minutes:  # unobserved start: ambient and bias are not yet separated
        _feed(est, sources, T0, quiet_minutes, 15.0, quiet)
    heating = PlantActivity(frozenset({MODE_HEAT}), True)
    start = T0 + quiet_minutes * MIN
    for k in range(90):
        estimate = _feed(est, sources, start + k * MIN, 1, 13.0, heating)
        error = abs(estimate.value_c - 15.0)
        assert error <= 0.2
        assert error <= 2.0 * estimate.sigma_k
        onset = k * MIN < model.rise_s
        assert estimate.new_evidence is (not onset)
    assert estimate.trusted and estimate.source is AmbientSource.PROBE_CORRECTED


def test_restart_inside_a_run_waits_for_the_modelled_rise():
    rig = Rig(_constant(10.0))
    rig.run(60, "quiet")
    for _ in range(2):
        rig.episode(HEAT)
    rig.command(HEAT)
    rig.run(30, "run")
    restored = AmbientEstimator.from_dict(rig.est.to_dict())
    assert restored.phase is ProbePhase.HEAT
    rig.est = restored
    rows = rig.run(40, "run")
    rise_min = restored.models[MODE_HEAT].rise_s / MIN
    assert all(not r["estimate"].new_evidence for r in rows[: int(rise_min)])
    assert rows[-1]["estimate"].source is AmbientSource.PROBE_CORRECTED
    assert max(r["error"] for r in rows) <= 0.35


def test_learned_model_never_borrows_across_directions():
    rig = Rig(_constant(10.0))
    rig.run(60, "quiet")
    for _ in range(2):
        rig.episode(HEAT)
    assert rig.est.models[MODE_HEAT].episodes == 2
    assert rig.est.models[MODE_COOL].episodes == 0
    assert rig.est.models[MODE_COOL].target_var > rig.est.models[MODE_HEAT].target_var


def test_unattributed_compression_informs_bias_not_ambient():
    est = AmbientEstimator()
    sources = SourceRegistry()
    quiet = PlantActivity(compressing=False)
    unknown = PlantActivity(compressing=True)  # meter says running, no head direction
    _feed(est, sources, T0, 60, 12.0, quiet)
    estimate = _feed(est, sources, T0 + 3600, 30, 10.0, unknown)
    assert estimate.phase is ProbePhase.UNKNOWN
    assert estimate.value_c == pytest.approx(12.0, abs=0.3)


def test_defrost_or_conflict_is_an_unknown_probe_phase():
    assert PlantActivity(frozenset({MODE_HEAT}), True, defrosting=True).phase is ProbePhase.UNKNOWN
    assert PlantActivity(frozenset({MODE_HEAT, MODE_COOL}), True).phase is ProbePhase.UNKNOWN
    assert PlantActivity(frozenset({MODE_HEAT}), False).phase is ProbePhase.QUIET  # metered off
    assert PlantActivity(frozenset({MODE_COOL}), None).phase is ProbePhase.COOL  # no meter


# -- true fronts -------------------------------------------------------------------------


def _front(start_h: float, drop_k: float, rate_k_h: float, base: float = 10.0):
    return lambda h: base if h < start_h else max(base - drop_k, base - rate_k_h * (h - start_h))


def test_true_front_confirmed_by_weather_moves_ambient_during_a_run():
    rig = Rig(_front(2.0, 4.0, 2.0), weather_every_s=1800.0, weather_offset_k=0.5)
    rig.run(120, "quiet")
    assert rig.est.weather_offset_k == pytest.approx(0.5, abs=0.1)
    rows = rig.episode(HEAT, run_min=150, off_min=90)
    assert rows[-1]["truth"] == 6.0
    assert max(r["error"] for r in rows) <= 0.7
    assert rows[-1]["estimate"].value_c == pytest.approx(6.0, abs=0.4)


def test_probe_only_front_in_settled_quiet_is_followed():
    rig = Rig(_front(1.0, 3.0, 3.0))
    rig.run(60, "quiet")
    rows = rig.run(120, "front")
    assert max(r["error"] for r in rows) <= 0.3
    assert all(r["estimate"].source is AmbientSource.PROBE for r in rows)


# -- S2: report evidence, dropout, alias -------------------------------------------------


@pytest.mark.parametrize("prior", [CLIMATOLOGY, AmbientPrior(15.0, 1.5, AmbientSource.FORECAST)])
def test_hourly_weather_only_carries_between_reports_then_expires(prior):
    est, sources = AmbientEstimator(), SourceRegistry()

    def sample(minute, report):
        now = T0 + minute * MIN
        raw = observe("w", Quantity.TEMPERATURE, 15.0, received_ts=now, observed_ts=report)
        weather = sources.admit(raw, POLICY_WEATHER)
        return est.update(now, probe=None, weather=weather, activity=PlantActivity(), prior=prior)

    for hour in range(6):
        report = T0 + hour * HOUR
        rows = [sample(hour * 60 + k, report) for k in range(60)]
        assert rows[0].new_evidence and rows[0].source is AmbientSource.WEATHER
        assert all(r.trusted and r.sigma_k <= TRUST_SIGMA_K for r in rows)
        assert all(r.source is AmbientSource.CARRIED and not r.new_evidence for r in rows[1:])
        assert all(a.sigma_k < b.sigma_k for a, b in pairwise(rows))
    for minute in (390, 490):  # missed report, then stale even by the source age policy
        gap = sample(minute, report)
        assert not gap.trusted and not gap.new_evidence
        assert gap.evidence_ts == report and gap.sigma_k > TRUST_SIGMA_K
    recovered = sample(491, T0 + 491 * MIN)
    assert recovered.trusted and recovered.new_evidence


def test_weather_only_uncertainty_covers_its_error_on_a_moving_ambient():
    est, sources = AmbientEstimator(), SourceRegistry()

    def truth(hour):  # ±4 K diurnal swing, ~1 K/h at its steepest
        return 12.0 + 4.0 * math.sin(2.0 * math.pi * hour / 24.0)

    trusted = []
    for minute in range(48 * 60):
        now = T0 + minute * MIN
        report = T0 + (minute // 60) * HOUR
        value = round(truth((report - T0) / HOUR), 1)
        raw = observe("w", Quantity.TEMPERATURE, value, received_ts=now, observed_ts=report)
        estimate = est.update(
            now,
            probe=None,
            weather=sources.admit(raw, POLICY_WEATHER),
            activity=PlantActivity(),
            prior=CLIMATOLOGY,
        )
        if estimate.trusted:
            trusted.append((abs(estimate.value_c - truth(minute / 60.0)), estimate.sigma_k))
    assert len(trusted) >= 0.9 * 48 * 60
    assert all(error <= 2.0 * sigma for error, sigma in trusted)


def test_probe_outage_falls_back_on_paired_hourly_weather_then_recovers():
    rig = Rig(_constant(10.0), weather_every_s=HOUR, weather_offset_k=0.5)
    rig.run(24 * 60, "quiet")
    assert rig.est.weather_offset_k == pytest.approx(0.5, abs=0.05)
    rig.probe_alive = False
    outage = rig.run(6 * 60, "outage")
    assert all(r["estimate"].trusted for r in outage)
    assert max(r["error"] for r in outage) <= 0.2
    assert {r["estimate"].source for r in outage} == {
        AmbientSource.WEATHER,
        AmbientSource.CARRIED,
    }
    rig.probe_alive = True
    back = rig.run(30, "back")
    assert back[-1]["estimate"].source is AmbientSource.PROBE
    assert back[-1]["error"] <= 0.1


def test_unpaired_weather_is_not_promoted_during_a_probe_outage():
    """A configured probe defines the frame; unpaired weather keeps its site-offset prior."""
    est, sources = AmbientEstimator(), SourceRegistry()
    dead = sources.admit(
        observe("p", Quantity.TEMPERATURE, "unavailable", received_ts=T0, observed_ts=T0),
        POLICY_OUTDOOR_PROBE,
    )
    for minute in range(3 * 60):
        now = T0 + minute * MIN
        report = T0 + (minute // 60) * HOUR
        raw = observe("w", Quantity.TEMPERATURE, 15.0, received_ts=now, observed_ts=report)
        estimate = est.update(
            now,
            probe=dead,
            weather=sources.admit(raw, POLICY_WEATHER),
            activity=PlantActivity(),
            prior=CLIMATOLOGY,
        )
        assert not estimate.trusted


def test_repeated_polls_are_not_new_evidence():
    est = AmbientEstimator()
    sources = SourceRegistry()
    quiet = PlantActivity(compressing=False)
    obs = observe("p", Quantity.TEMPERATURE, 12.0, received_ts=T0, observed_ts=T0)
    first = est.update(
        T0,
        probe=sources.admit(obs, POLICY_OUTDOOR_PROBE),
        weather=None,
        activity=quiet,
        prior=CLIMATOLOGY,
    )
    assert first.new_evidence
    for k in range(1, 4):  # the same report, polled again
        again = observe("p", Quantity.TEMPERATURE, 12.0, received_ts=T0 + 60 * k, observed_ts=T0)
        estimate = est.update(
            T0 + 60 * k,
            probe=sources.admit(again, POLICY_OUTDOOR_PROBE),
            weather=None,
            activity=quiet,
            prior=CLIMATOLOGY,
        )
        assert not estimate.new_evidence
        assert estimate.evidence_ts == T0
    assert estimate.sigma_k > first.sigma_k  # no evidence: uncertainty only grows


def test_probe_dropout_loses_trust_and_follows_the_forecast_shape():
    rig = Rig(_constant(10.0))
    rig.run(60, "quiet")
    start = rig.now

    def ramp(ts: float) -> AmbientPrior:  # forecast issue: -1 K/h from now
        return AmbientPrior(10.0 - (ts - start) / HOUR, 1.5, AmbientSource.FORECAST, start)

    rig.prior = ramp
    rig.probe_alive = False
    rows = rig.run(180, "dropout")
    untrusted_after = next(i for i, r in enumerate(rows) if not r["estimate"].trusted)
    assert 30 <= untrusted_after <= 90  # minutes of carry before trust is lost
    end = rows[-1]["estimate"]
    assert not end.new_evidence and end.source is AmbientSource.FORECAST
    assert end.value_c == pytest.approx(7.0, abs=0.3)  # forecast shape, not frozen
    assert not end.synthetic  # the last measurement still informs the level


def test_forecast_reissue_does_not_move_a_measured_ambient():
    est = AmbientEstimator()
    quiet = PlantActivity(compressing=False)
    sources = SourceRegistry()
    obs = observe("p", Quantity.TEMPERATURE, 10.0, received_ts=T0, observed_ts=T0)
    est.update(
        T0,
        probe=sources.admit(obs, POLICY_OUTDOOR_PROBE),
        weather=None,
        activity=quiet,
        prior=AmbientPrior(10.0, 1.5, AmbientSource.FORECAST, T0 - 600),
    )
    revised = AmbientPrior(14.0, 1.5, AmbientSource.FORECAST, T0 + 30)  # new issue, +4 K
    estimate = est.update(T0 + 60, probe=None, weather=None, activity=quiet, prior=revised)
    assert estimate.value_c == pytest.approx(10.0, abs=0.01)


def test_virgin_install_follows_climatology_and_is_synthetic():
    est = AmbientEstimator()
    quiet = PlantActivity()
    for k in range(12):
        prior = AmbientPrior(15.0 + 0.5 * k, CLIMATOLOGY_SIGMA_K, AmbientSource.CLIMATOLOGY)
        estimate = est.update(T0 + 600 * k, probe=None, weather=None, activity=quiet, prior=prior)
        assert estimate.value_c == pytest.approx(prior.value_c)
    assert estimate.synthetic and not estimate.trusted
    assert estimate.source is AmbientSource.CLIMATOLOGY


def test_weather_that_republishes_the_probe_is_not_independent():
    rig = Rig(_constant(10.0), weather_alias=True)
    rig.run(60, "quiet")
    assert rig.est.weather_aliased
    rows = rig.episode(HEAT)
    # The alias carries the probe's own bias: if accepted, ambient would follow it.
    assert max(r["error"] for r in rows) <= 0.6
    assert AmbientSource.WEATHER not in {r["estimate"].source for r in rows}


def test_weather_offset_is_learned_against_the_settled_probe():
    rig = Rig(_constant(12.0), weather_every_s=600.0, weather_offset_k=-1.2)
    rig.run(180, "quiet")
    assert rig.est.weather_offset_k == pytest.approx(-1.2, abs=0.1)
    assert rig.est.weather_pairs >= 5
    assert not rig.est.weather_aliased


def test_restart_gap_hides_the_phase():
    rig = Rig(_constant(10.0))
    rig.run(60, "quiet")
    for _ in range(2):
        rig.episode(HEAT)
    restored = AmbientEstimator.from_dict(rig.est.to_dict())
    assert restored.models[MODE_HEAT].to_dict() == rig.est.models[MODE_HEAT].to_dict()
    assert restored.x == rig.est.x
    later = rig.now + 2 * HOUR
    obs = observe("p", Quantity.TEMPERATURE, 10.0, received_ts=later, observed_ts=later)
    estimate = restored.update(
        later,
        probe=SourceRegistry().admit(obs, POLICY_OUTDOOR_PROBE),
        weather=None,
        activity=PlantActivity(compressing=False),
        prior=CLIMATOLOGY,
    )
    assert restored.quiet_since == later  # the gap may have hidden a stop
    assert estimate.source is AmbientSource.PROBE_CORRECTED
    assert restored.p[1][1] >= POST_RESTART_BIAS_VAR * 0.5


def test_clock_regression_widens_ambient_instead_of_failing():
    est = AmbientEstimator()
    quiet = PlantActivity(compressing=False)
    est.update(T0, probe=None, weather=None, activity=quiet, prior=CLIMATOLOGY)
    before = est.p[0][0]
    est.update(T0 - 600, probe=None, weather=None, activity=quiet, prior=CLIMATOLOGY)
    assert est.p[0][0] > before


def test_corrupt_filter_state_keeps_learned_models():
    rig = Rig(_constant(10.0))
    rig.run(60, "quiet")
    rig.episode(HEAT)
    data = rig.est.to_dict()
    data["p"] = [[-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    restored = AmbientEstimator.from_dict(data)
    assert restored.ts is None  # filter re-initializes from the next prior
    assert restored.models[MODE_HEAT].episodes == 1
    assert AmbientEstimator.from_dict({"schema": 99}).models[MODE_HEAT].episodes == 0


# -- S6: forecast alignment ---------------------------------------------------------------


def _iso(moment: datetime) -> str:
    return moment.isoformat()


def _rows(start: datetime, temps, **extra):
    rows = []
    for h, temp in enumerate(temps):
        row = {"datetime": _iso(start + timedelta(hours=h)), "temperature": temp}
        row.update({k: v[h] for k, v in extra.items()})
        rows.append(row)
    return rows


START = datetime(2026, 1, 10, 12, 0, tzinfo=UTC)


def test_forecast_keeps_row_times_and_gaps():
    items = _rows(START, [10.0, None, 12.0, 13.0, None, None, None, None, 18.0])
    forecast = parse_forecast(
        items, fetched_ts=START.timestamp(), temperature_unit="°C", precipitation_unit="mm"
    )
    assert len(forecast.rows) == 9 and forecast.step_s == 3600.0
    t = START.timestamp()
    assert forecast.temperature_at(t + HOUR) == pytest.approx(11.0)  # 1 h gap: interpolated
    assert forecast.temperature_at(t + 2 * HOUR + 1800) == pytest.approx(12.5)
    assert forecast.temperature_at(t + 5 * HOUR) is None  # 5 h hole is not invented
    assert forecast.temperature_at(t - 3 * HOUR) is None


def test_forecast_rows_across_dst_stay_one_hour_apart():
    lisbon = ZoneInfo("Europe/Lisbon")
    utc_start = datetime(2026, 3, 29, 0, 0, tzinfo=UTC)  # 01:00 -> 02:00 local jump at 01:00 UTC
    items = [
        {
            "datetime": _iso((utc_start + timedelta(hours=h)).astimezone(lisbon)),
            "temperature": 10.0 + h,
        }
        for h in range(4)
    ]
    items.append(dict(items[1]))  # provider repeats a row: deduplicated by time
    forecast = parse_forecast(
        items, fetched_ts=utc_start.timestamp(), temperature_unit="°C", precipitation_unit=None
    )
    stamps = [row.ts for row in forecast.rows]
    assert [b - a for a, b in pairwise(stamps)] == [3600.0] * 3
    assert forecast.temperature_at(utc_start.timestamp() + 1.5 * HOUR) == pytest.approx(11.5)


def test_naive_or_missing_times_are_dropped():
    items = [
        {"datetime": "2026-01-10T12:00:00", "temperature": 30.0},  # naive: ambiguous
        {"temperature": 30.0},
        {"datetime": _iso(START), "temperature": 10.0},
    ]
    forecast = parse_forecast(
        items, fetched_ts=START.timestamp(), temperature_unit="°C", precipitation_unit=None
    )
    assert [row.temperature_c for row in forecast.rows] == [10.0]


def test_forecast_units_are_canonical():
    items = _rows(START, [50.0, 59.0], precipitation=[0.1, 0.0], cloud_coverage=[80, 20])
    forecast = parse_forecast(
        items, fetched_ts=START.timestamp(), temperature_unit="°F", precipitation_unit="in"
    )
    assert forecast.rows[0].temperature_c == pytest.approx(10.0)
    assert forecast.rows[1].temperature_c == pytest.approx(15.0)
    assert forecast.rows[0].precipitation_mm == pytest.approx(2.54)
    assert forecast.cloud_at(START.timestamp() + 1800) == pytest.approx(50.0)


def test_delayed_fetch_reads_rows_at_their_own_times():
    """The provider's first row is 2 h old when fetched: never shift rows to 'now'."""
    items = _rows(START, [10.0, 11.0, 12.0, 13.0, 14.0])
    now = START.timestamp() + 2 * HOUR
    forecast = parse_forecast(items, fetched_ts=now, temperature_unit="°C", precipitation_unit=None)
    prior = forecast_prior(forecast, now, climatology_c=0.0)
    assert prior.value_c == pytest.approx(12.0)
    assert prior.source is AmbientSource.FORECAST and prior.issued_ts == now


def test_stale_forecast_falls_back_to_climatology():
    items = _rows(START, [10.0] * 48)
    forecast = parse_forecast(
        items, fetched_ts=START.timestamp(), temperature_unit="°C", precipitation_unit=None
    )
    later = START.timestamp() + FORECAST_MAX_AGE_S + 60
    prior = forecast_prior(forecast, later, climatology_c=4.0)
    assert prior.source is AmbientSource.CLIMATOLOGY and prior.value_c == 4.0


def test_ambient_path_anchors_on_live_estimate_and_converges_to_forecast():
    items = _rows(START, [11.0] * 6)
    forecast = parse_forecast(
        items, fetched_ts=START.timestamp(), temperature_unit="°C", precipitation_unit=None
    )
    now = START.timestamp()
    times = [now + h * HOUR for h in range(12)]
    path = ambient_path(now, times, 9.0, forecast, weather_offset_k=1.0, fallback=lambda _ts: 0.0)
    assert path[0] == pytest.approx(9.0)  # live estimate, not the forecast row
    assert path[1] == pytest.approx(10.0 - 1.0 * 0.7165, abs=1e-3)  # error decays (tau 3 h)
    assert path[5] < 10.0  # forecast in the ambient frame is 11 - 1 = 10 K
    # Past the forecast the path continues into the fallback, no extrapolated slope.
    assert path[11] < path[6]


def test_ambient_path_adds_no_rain_term():
    """Rain is already in the forecast temperature (plan S6)."""
    items = _rows(
        START,
        [12.0, 9.0, 9.0],
        precipitation=[0.0, 8.0, 8.0],
        precipitation_probability=[0, 100, 100],
    )
    forecast = parse_forecast(
        items, fetched_ts=START.timestamp(), temperature_unit="°C", precipitation_unit="mm"
    )
    now = START.timestamp()
    path = ambient_path(
        now, [now, now + HOUR, now + 2 * HOUR], 12.0, forecast, 0.0, lambda _ts: 12.0
    )
    assert path == pytest.approx([12.0, 9.0, 9.0])


# -- S9: auxiliary boundaries -------------------------------------------------------------


def _aux_obs(value, ts, quality_ts=None, sources=None):
    obs = observe(
        "sensor.bath", Quantity.TEMPERATURE, value, received_ts=ts, observed_ts=quality_ts or ts
    )
    return (sources or SourceRegistry()).admit(obs, POLICY_ROOM)


class _Ambient:
    """Minimal trusted ambient estimate for boundary tests."""

    def __init__(self, value_c: float, trusted: bool = True) -> None:
        self.value_c = value_c
        self.trusted = trusted


def _train(boundary, sources, *, hours=24, house=22.0, alpha=0.2, contrast=-0.4, outdoor=None):
    ts = T0
    for k in range(int(hours * 12)):
        ts = T0 + 300.0 * k
        a = outdoor(k) if outdoor else 8.0 + 6.0 * ((k % 144) / 144.0)
        value = house + alpha * (a - house) + contrast
        boundary.update(_aux_obs(round(value, 2), ts, sources=sources), house, _Ambient(a), ts)
    return ts


def test_bathroom_contrast_is_held_when_its_sensor_goes_missing():
    """Owner's winter case: bathroom 19 °C, house 22 °C; no seasonal offset supplied."""
    boundary = AuxBoundary("bath", 7.8)
    sources = SourceRegistry()
    for k in range(3):
        boundary.update(
            _aux_obs(19.0, T0 + 300 * k, sources=sources), 22.0, _Ambient(8.0), T0 + 300 * k
        )
    missing = Observation("sensor.bath", Quantity.TEMPERATURE, Quality.UNAVAILABLE, T0 + 3600)
    estimate = boundary.update(missing, 21.0, _Ambient(8.0), T0 + 3600)
    assert estimate is not None and not estimate.observed
    assert estimate.temp_c == pytest.approx(18.0)  # contrast to the house preserved
    later = boundary.update(missing, 21.0, _Ambient(8.0), T0 + 6 * HOUR)
    assert later.sigma_k > estimate.sigma_k  # uncertainty grows with age


def test_learned_boundary_predicts_from_ambient_and_house():
    boundary = AuxBoundary("bath", 7.8)
    sources = SourceRegistry()
    end = _train(boundary, sources, alpha=0.3, contrast=-0.5)
    assert boundary.alpha == pytest.approx(0.3, abs=0.05)
    missing = Observation("sensor.bath", Quantity.TEMPERATURE, Quality.UNAVAILABLE, end + 12 * HOUR)
    estimate = boundary.update(missing, 21.0, _Ambient(2.0), end + 12 * HOUR)
    expected = 21.0 + 0.3 * (2.0 - 21.0) - 0.5
    assert estimate.temp_c == pytest.approx(expected, abs=0.3)
    assert not estimate.observed and estimate.sigma_k < 1.0


def test_stale_hall_reading_is_predicted_not_held():
    boundary = AuxBoundary("hall", 7.8)
    sources = SourceRegistry()
    end = _train(boundary, sources, alpha=0.1, contrast=0.0)
    stale = _aux_obs(25.0, end + 4 * HOUR, quality_ts=end, sources=sources)
    assert stale.quality is Quality.STALE
    estimate = boundary.update(stale, 22.0, _Ambient(10.0), end + 4 * HOUR)
    assert not estimate.observed
    assert estimate.temp_c == pytest.approx(22.0 + 0.1 * (10.0 - 22.0), abs=0.3)


def test_warm_shower_is_a_disturbance_not_a_boundary_shift():
    boundary = AuxBoundary("bath", 7.8)
    sources = SourceRegistry()
    end = _train(boundary, sources, alpha=0.2, contrast=-0.4)
    alpha, c = boundary.alpha, boundary.c
    shower = boundary.update(
        _aux_obs(28.0, end + 300, sources=sources), 22.0, _Ambient(10.0), end + 300
    )
    assert shower.observed and shower.disturbed
    assert shower.temp_c < 23.0  # robust value carries into the house mix
    assert boundary.alpha == pytest.approx(alpha, abs=0.01)
    assert boundary.c == pytest.approx(c, abs=0.05)
    calm = boundary.update(
        _aux_obs(19.2, end + 900, sources=sources), 22.0, _Ambient(10.0), end + 900
    )
    assert calm.observed and not calm.disturbed and calm.temp_c == 19.2


def test_room_never_observed_contributes_nothing_and_reappearance_is_observed():
    boundary = AuxBoundary("hall", 7.8)
    missing = Observation("sensor.hall", Quantity.TEMPERATURE, Quality.UNAVAILABLE, T0)
    assert boundary.update(missing, 22.0, _Ambient(10.0), T0) is None
    back = boundary.update(_aux_obs(20.5, T0 + 60), 22.0, _Ambient(10.0), T0 + 60)
    assert back.observed and back.temp_c == 20.5


def test_untrusted_ambient_does_not_train_the_boundary():
    boundary = AuxBoundary("bath", 7.8)
    sources = SourceRegistry()
    for k in range(30):
        ts = T0 + 300 * k
        boundary.update(_aux_obs(19.0, ts, sources=sources), 22.0, _Ambient(8.0, trusted=False), ts)
    assert boundary.samples == 0


def test_boundary_roundtrip():
    boundary = AuxBoundary("bath", 7.8)
    sources = SourceRegistry()
    _train(boundary, sources)
    restored = AuxBoundary.from_dict("bath", 7.8, boundary.to_dict())
    assert (restored.alpha, restored.c, restored.samples) == pytest.approx(
        (boundary.alpha, boundary.c, boundary.samples)
    )
    assert restored.last_obs == boundary.last_obs
    broken = AuxBoundary.from_dict("bath", 7.8, {"stats": [1, 2], "samples": -1})
    assert broken.samples == 0 and broken.last_obs is None


def test_trust_threshold_is_shared_with_room_readings():
    from custom_components.adaptive_comfort.core import drift

    assert drift.TRUST_SIGMA_K == TRUST_SIGMA_K
