"""Zone thermal model: validated passive rates and delivery evidence.

Rate model (one sensed room; effective air + furnishing node):

    dT/dt = k_out*(T_out - T_in) + k_mix*(T_house - T_in) + q(t)      [K/h]
    q(t)  = a0 + s(t)*(a1*cos wt + b1*sin wt + a2*cos 2wt + b2*sin 2wt)

T_house is the volume-weighted mean of the other conditioned zones and any
unconditioned-room sensors; s(t) is sky clearness. ``free_float_rate``
uses the active door-specific fit. Forecasting belongs to ``model.forecast``.
``ZoneIntervalBuilder`` supplies qualified intervals to ``ThermalModel.observe``
and complete quiet trajectories to the separate ``ShutdownFit``.

Scale: C_eff = furniture * 0.34 * V is a volume prior. Without an
independent heat measurement no electrical reading can anchor it - the old
COP <-> C_eff loop certified its own prior - so it is never learned here.
Watts derived from rates (``sensible_power_w``, standing load, COP) are
prior-scaled; ``delivery`` keeps the identifiable K/kWh response.

Outdoor *volume* flow for moisture stays the air-exchange hypothesis
(V_dot_out = k_out * V); house mixing never couples to outdoor humidity.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import NamedTuple

from . import psychro
from .delivery import (
    CopEstimate,
    DeliveryEvidence,
    DeliveryObservation,
    ResponseStatus,
    along,
    delivery_status,
)
from .moisture import MoistureBaseline
from .numeric import all_finite, finite_float
from .passive_fit import (
    INDOOR_FAN_K_MIX_MULT,
    OMEGA,
    OUTDOOR_FAN_K_OUT_MULT,
    PRIOR_CONFIGURED,
    PRIOR_DEFAULT,
    PRIOR_LEGACY,
    RATE_ADMIT_MAX_K_H,
    PassiveFit,
    PassiveUpdate,
    Quarantine,
    harmonic,
    passive_sample,
)
from .persisted import decode
from .rls import RLS
from .shutdown_fit import ShutdownFit
from .thermal_intervals import (
    DeliveryPhase,
    IntervalKind,
    IntervalOutcome,
    SettlingSample,
    ZoneInterval,
)
from .types import MODE_COOL, MODE_HEAT

THERMAL_SCHEMA = 2  # 1: unqualified RLS fits with per-coordinate clipping
# C_eff = furniture * 0.34 * V: unanchored volume prior (see module docstring).
FURNITURE_PRIOR = 4.0
SCALE_SOURCE = "volume_prior"
BORROWED_CONFIDENCE = 0.5  # the other door regime's evidence, not this one's
MAX_DELIVERY_RATE_K_H = 60.0  # a 5 K room swing in one fit window is a bad input

# -- transient overlay ------------------------------------------------------------------
Q_TRANSIENT_MAX = 3.0  # K/h
Q_TRANSIENT_ALPHA = 0.25  # EWMA on qualified passive intervals
Q_TRANSIENT_FORGET_TAU_H = 1.0  # e-fold toward 0 while unobservable

# -- forecast weather modifiers --------------------------------------------------------
CLOUD_DIFFUSE = 0.85  # overcast still has diffuse: scale = 1 - this * cloud
Q_RAIN_SINK_PER_MM = 0.15  # K/h of envelope sink per mm/h
Q_RAIN_SINK_MAX = 0.8
RAIN_PROB_MIN = 0.4
CONDITION_CLEARNESS = {
    "sunny": 1.0,
    "clear": 1.0,
    "clear-night": 1.0,
    "partlycloudy": 0.55,
    "cloudy": 0.25,
    "fog": 0.2,
    "rainy": 0.1,
    "pouring": 0.08,
    "lightning": 0.1,
    "lightning-rainy": 0.08,
    "snowy": 0.15,
    "snowy-rainy": 0.1,
    "hail": 0.1,
    "exceptional": 0.4,
    "windy": 0.7,
    "windy-variant": 0.7,
}


def _unit_interval(value: float) -> float:
    """Accept 0-1 or 0-100 coverage / probability."""
    v = float(value)
    if v > 1.0:
        v = v / 100.0
    return min(max(v, 0.0), 1.0)


def clearness_index(cloud_coverage: float | None = None, condition: str | None = None) -> float:
    """Solar scale in [0, 1]. Cloud preferred; condition is a coarse prior."""
    if cloud_coverage is not None:
        try:
            return max(0.0, min(1.0, 1.0 - CLOUD_DIFFUSE * _unit_interval(float(cloud_coverage))))
        except (TypeError, ValueError):
            pass
    if condition:
        return CONDITION_CLEARNESS.get(str(condition).lower(), 1.0)
    return 1.0


def precip_weight(precip_mm: float | None, probability: float | None = None) -> float:
    """Effective mm/h after probability. 0 when dry, unknown, or unlikely."""
    if precip_mm is None:
        return 0.0
    try:
        mm = float(precip_mm)
    except (TypeError, ValueError):
        return 0.0
    if mm <= 0.0:
        return 0.0
    if probability is None:
        return mm
    try:
        p = _unit_interval(float(probability))
    except (TypeError, ValueError):
        return mm
    if p < RAIN_PROB_MIN:
        return 0.0
    return mm * p


def rain_sink_k_per_h(precip_mm: float | None = None, probability: float | None = None) -> float:
    """Negative envelope sink (K/h) from wet mass. 0 when no usable precip."""
    w = precip_weight(precip_mm, probability)
    if w <= 0.0:
        return 0.0
    return -min(Q_RAIN_SINK_MAX, Q_RAIN_SINK_PER_MM * w)


class MixingSpace(NamedTuple):
    """One unconditioned space a zone exchanges air with."""

    temp_c: float
    volume_m3: float
    link: float = 1.0  # learned multiplier on the volume convention (1 = as the fit assumes)


def house_other_temperature(
    zone_id: str,
    zone_readings: Mapping[str, tuple[float, float]],
    aux: Iterable[MixingSpace] = (),
    own_c: float | None = None,
) -> float | None:
    """The boundary a zone's ``k_mix`` acts on, in the coupled model's link convention.

    ``zone_readings``: zone_id -> (temp °C, volume m³); the zone itself is
    excluded. Every other space enters by volume, as the passive fit assumes
    (``model._build_spec`` builds the network links from the same rule). An
    aux room's learned link multiplier ``m`` scales its share of the flow:
    ``m·V`` carries the room's temperature and the remaining ``(1 - m)·V``
    carries no contrast (the zone's own ``own_c``), so a decoupled cold room
    exerts no pull and a coupled one the full volume share. With ``m = 1``
    everywhere this is the plain volume-weighted mean the fit trains on.
    """
    total = 0.0
    weight = 0.0
    for zid, (temp, vol) in zone_readings.items():
        if zid == zone_id or vol <= 0:
            continue
        total += vol * temp
        weight += vol
    for space in aux:
        if space.volume_m3 <= 0:
            continue
        weight += space.volume_m3
        total += space.volume_m3 * space.temp_c
        if space.link != 1.0:
            if own_c is None:
                raise ValueError("a learned aux link is relative to the zone's own temperature")
            total += (space.link - 1.0) * space.volume_m3 * (space.temp_c - own_c)
    if weight <= 0:
        return None
    return total / weight


@dataclass(frozen=True, slots=True)
class ThermalObservation:
    """What one classified interval taught the model."""

    outcome: IntervalOutcome
    passive: PassiveUpdate | None = None
    delivery: DeliveryObservation | None = None


class ThermalModel:
    """Estimator for one zone, anchored on the sensed room's volume."""

    def __init__(self, volume_m3: float, *, prior: Sequence[float] | None = None) -> None:
        """``prior``: a configured passive parameter centre (validated, else ValueError)."""
        self.volume_m3 = volume_m3
        self.fits = {door: self._new_fit(prior) for door in (False, True)}
        self.shutdowns = {door: ShutdownFit() for door in (False, True)}
        self.furniture_factor = FURNITURE_PRIOR
        # Fast residual on q (K/h) from qualified passive intervals; not part of the fit.
        self.q_transient = 0.0
        self.moisture = MoistureBaseline()
        self.delivery = DeliveryEvidence()

    @staticmethod
    def _new_fit(prior: Sequence[float] | None) -> PassiveFit:
        return PassiveFit() if prior is None else PassiveFit(prior, PRIOR_CONFIGURED)

    # -- parameters --------------------------------------------------------------------

    def _fit(self, door_open: bool) -> PassiveFit:
        if self.fit_is_fallback(door_open):
            return self.fits[not door_open]
        return self.fits[door_open]

    def _active_door(self, door: bool) -> bool:
        return not door if self.fit_is_fallback(door) else door

    def uses_shutdowns(self, door: bool) -> bool:
        """Use joint rates until the ordinary fit validates."""
        return self.shutdowns[door].active_for(self.fits[door])

    def passive_parameters(self, door_open: bool) -> tuple[float, ...]:
        """Current coefficients, including the fallback used for predictions."""
        door = self._active_door(door_open)
        if self.uses_shutdowns(door):
            return self.shutdowns[door].result.theta
        return self.fits[door].theta

    def _scaled_k(
        self,
        door_open: bool,
        *,
        indoor_fans_on: bool = False,
        outdoor_exhaust_on: bool = False,
    ) -> tuple[float, float]:
        out_mult = OUTDOOR_FAN_K_OUT_MULT if outdoor_exhaust_on else 1.0
        mix_mult = INDOOR_FAN_K_MIX_MULT if indoor_fans_on else 1.0
        return self.k(door_open) * out_mult, self.k_mix(door_open) * mix_mult

    def k(self, door_open: bool = False) -> float:
        """Outdoor exchange constant k_out (h⁻¹)."""
        return self.passive_parameters(door_open)[0]

    def k_mix(self, door_open: bool = False) -> float:
        """Inter-zone / house mixing constant k_mix (h⁻¹)."""
        return self.passive_parameters(door_open)[1]

    def q_hat(self, local_hour: float, door_open: bool = False) -> float:
        """Clear-sky disturbance term in K/h (solar/internal gains per unit capacitance)."""
        theta = self.passive_parameters(door_open)
        return theta[2] + harmonic(theta, local_hour)

    def q_mean(self, door_open: bool = False) -> float:
        """Steady (a0) part of q_hat — people / appliances, not the solar bulge."""
        return self.passive_parameters(door_open)[2]

    def q_harmonic(self, local_hour: float, door_open: bool = False) -> float:
        return harmonic(self.passive_parameters(door_open), local_hour)

    def q_eff(
        self,
        local_hour: float,
        door_open: bool = False,
        *,
        solar_scale: float = 1.0,
        rain_sink_k_per_h: float = 0.0,
        include_transient: bool = True,
    ) -> float:
        """q used by prediction / standing load: a0 + scaled harmonics + overlays."""
        scale = min(max(float(solar_scale), 0.0), 1.0)
        theta = self.passive_parameters(door_open)
        q = theta[2] + scale * harmonic(theta, local_hour)
        if include_transient:
            q += self.q_transient
        return q + float(rain_sink_k_per_h)

    def update_q_transient(self, innovation_k_per_h: float) -> float:
        """EWMA a qualified passive innovation (observed - q_hat-only free-float rate)."""
        try:
            innov = float(innovation_k_per_h)
        except (TypeError, ValueError):
            return self.q_transient
        if not math.isfinite(innov) or abs(innov) > RATE_ADMIT_MAX_K_H:
            return self.q_transient
        self.q_transient += Q_TRANSIENT_ALPHA * (innov - self.q_transient)
        self.q_transient = min(max(self.q_transient, -Q_TRANSIENT_MAX), Q_TRANSIENT_MAX)
        return self.q_transient

    def forget_q_transient(self, dt_h: float) -> float:
        """Decay the overlay toward 0 while free-float cannot be observed."""
        if not (math.isfinite(dt_h) and dt_h > 0.0) or self.q_transient == 0.0:
            return self.q_transient
        self.q_transient *= math.exp(-dt_h / Q_TRANSIENT_FORGET_TAU_H)
        if abs(self.q_transient) < 1e-4:
            self.q_transient = 0.0
        return self.q_transient

    def q_coeffs(self, door_open: bool) -> dict[str, float | int] | None:
        """Learned harmonic coefficients for one door regime (no fallback).

        q(t) = a0 + a1·cos(ωt) + b1·sin(ωt) + a2·cos(2ωt) + b2·sin(2ωt),
        with ω = 2π/24 and t in local hours. None when that regime has no
        committed passive evidence.
        """
        fit = self.fits[door_open]
        if fit.samples == 0 and not self.uses_shutdowns(door_open):
            return None
        th = self.passive_parameters(door_open)
        return {
            "a0": round(th[2], 5),
            "a1": round(th[3], 5),
            "b1": round(th[4], 5),
            "a2": round(th[5], 5),
            "b2": round(th[6], 5),
            "samples": fit.samples,
        }

    def disturbance_diag(self, local_hour: float, door_open: bool = False) -> dict:
        """Diagnostics for the learned diurnal disturbance q(t)."""
        q = self.q_hat(local_hour, door_open)
        return {
            "q_hat_k_per_h": round(q, 5),
            "q_hat_w": round(q * self.c_eff_wh_per_k, 1),
            "q_transient_k_per_h": round(self.q_transient, 5),
            "q_eff_k_per_h": round(self.q_eff(local_hour, door_open), 5),
            "local_hour": round(local_hour % 24.0, 2),
            "active_regime": "door_open" if door_open else "door_closed",
            "fallback": self.fit_is_fallback(door_open),
            "coeffs_closed": self.q_coeffs(False),
            "coeffs_open": self.q_coeffs(True),
        }

    @property
    def ach(self) -> float:
        """Total equivalent air changes (outdoor + house mixing)."""
        return self.k(False) + self.k_mix(False)

    @property
    def airflow_m3h(self) -> float:
        return self.ach * self.volume_m3

    def outdoor_airflow_m3h(
        self,
        door_open: bool = False,
        *,
        outdoor_exhaust_on: bool = False,
    ) -> float:
        """Outdoor-exchange volume flow (m³/h) — for moisture coupling to outdoor w.

        House-mixing (`k_mix`) exchanges indoor air with other rooms, not outdoor
        humidity; using total ACH here inflated latent removal and moisture
        baselines.
        """
        k_out, _k_mix = self._scaled_k(
            door_open,
            indoor_fans_on=False,
            outdoor_exhaust_on=outdoor_exhaust_on,
        )
        return k_out * self.volume_m3

    @property
    def c_air_wh_per_k(self) -> float:
        return psychro.AIR_HEAT_WH_M3K * self.volume_m3

    @property
    def c_eff_wh_per_k(self) -> float:
        """Effective capacitance: a volume prior, never fitted (see module docstring)."""
        return self.c_air_wh_per_k * self.furniture_factor

    @property
    def scale_source(self) -> str:
        return SCALE_SOURCE

    @property
    def ua_w_per_k(self) -> float:
        """Closed-door outdoor UA (W/K): C_eff · k_out(False).

        Diagnostics use ``ua_out_w_per_k(door_open)`` so the published number
        matches the active regime (door-open is the no-sensor default).
        """
        return self.c_eff_wh_per_k * self.k(False)

    @property
    def ua_mix_w_per_k(self) -> float:
        """Effective mixing UA (W/K): C_eff · k_mix, fit-consistent."""
        return self.c_eff_wh_per_k * self.k_mix(False)

    def ua_out_w_per_k(
        self,
        door_open: bool = False,
        *,
        indoor_fans_on: bool = False,
        outdoor_exhaust_on: bool = False,
    ) -> float:
        k_out, _ = self._scaled_k(
            door_open,
            indoor_fans_on=indoor_fans_on,
            outdoor_exhaust_on=outdoor_exhaust_on,
        )
        return self.c_eff_wh_per_k * k_out

    def ua_mix_scaled_w_per_k(
        self,
        door_open: bool = False,
        *,
        indoor_fans_on: bool = False,
        outdoor_exhaust_on: bool = False,
    ) -> float:
        _k_out, k_mix = self._scaled_k(
            door_open,
            indoor_fans_on=indoor_fans_on,
            outdoor_exhaust_on=outdoor_exhaust_on,
        )
        return self.c_eff_wh_per_k * k_mix

    def confidence(self, door_open: bool = False) -> float:
        """Maturity x held-out reliability; halved for a borrowed door regime."""
        door = self._active_door(door_open)
        confidence = (
            self.shutdowns[door].confidence
            if self.uses_shutdowns(door)
            else self.fits[door].confidence()
        )
        if self.fit_is_fallback(door_open):
            confidence *= BORROWED_CONFIDENCE
        return confidence

    def fit_samples(self, door_open: bool = False) -> int:
        return self._fit(door_open).samples

    def fit_is_fallback(self, door_open: bool = False) -> bool:
        """True when this regime has no samples of its own and reports the
        other regime's fit (diagnostics would otherwise show two identical
        regimes and imply both were learned independently)."""
        return (
            not self.fits[door_open].samples
            and not self.uses_shutdowns(door_open)
            and (self.fits[not door_open].samples > 0 or self.uses_shutdowns(not door_open))
        )

    def migrate_default_closed_to_open(self) -> bool:
        """Move closed-regime learning into open when open is still empty.

        Used for zones with no door sensor after the default flipped from
        closed → open (assume inter-room mixing). Returns True if migrated.
        """
        closed, opened = self.fits[False], self.fits[True]
        if opened.samples > 0 or opened.prior_source != PRIOR_DEFAULT:
            return False
        if closed.samples == 0 and closed.prior_source != PRIOR_LEGACY:
            return False
        self.fits[True] = closed
        self.fits[False] = PassiveFit(closed.prior_mean, closed.prior_source)
        return True

    def fit_stage(self, door_open: bool = False) -> str:
        """Joint trajectory estimate, ordinary fit stage or quarantine."""
        if self.uses_shutdowns(self._active_door(door_open)):
            return "joint"
        return self._fit(door_open).stage

    # -- rates -------------------------------------------------------------------------

    def free_float_rate(
        self,
        t_in: float,
        t_out: float,
        local_hour: float,
        door_open: bool = False,
        t_house_other: float | None = None,
        *,
        indoor_fans_on: bool = False,
        outdoor_exhaust_on: bool = False,
        include_transient: bool = True,
        solar_scale: float = 1.0,
        rain_sink_k_per_h: float = 0.0,
    ) -> float:
        """No-AC dT/dt [K/h] with the committed passive parameters."""
        k_out, k_mix = self._scaled_k(
            door_open,
            indoor_fans_on=indoor_fans_on,
            outdoor_exhaust_on=outdoor_exhaust_on,
        )
        mix = k_mix * (t_house_other - t_in) if t_house_other is not None else 0.0
        q = self.q_eff(
            local_hour,
            door_open,
            solar_scale=solar_scale,
            rain_sink_k_per_h=rain_sink_k_per_h,
            include_transient=include_transient,
        )
        return k_out * (t_out - t_in) + mix + q

    def sensible_power_w(
        self,
        t_in: float,
        t_out: float,
        dtdt_per_h: float,
        local_hour: float,
        door_open: bool = False,
        t_house_other: float | None = None,
        *,
        indoor_fans_on: bool = False,
        outdoor_exhaust_on: bool = False,
        solar_scale: float = 1.0,
        rain_sink_k_per_h: float = 0.0,
    ) -> float:
        """Heat added by the AC (signed W, prior-scaled; negative while cooling).

        C_eff times the excess rate over ``free_float_rate``, so standing load
        uses the same passive physics the house model forecasts with.
        """
        excess = dtdt_per_h - self.free_float_rate(
            t_in,
            t_out,
            local_hour,
            door_open,
            t_house_other,
            indoor_fans_on=indoor_fans_on,
            outdoor_exhaust_on=outdoor_exhaust_on,
            solar_scale=solar_scale,
            rain_sink_k_per_h=rain_sink_k_per_h,
        )
        return self.c_eff_wh_per_k * excess

    # -- observation -------------------------------------------------------------------

    def observe(
        self, outcome: IntervalOutcome, *, n_rooms: int = 1, mixing_prior: float | None = None
    ) -> ThermalObservation:
        """The single learning entry point for one classified interval.

        ``n_rooms``: mirrored heads sharing this sensed room's zone.
        ``mixing_prior``: independent proposal for the next quiet candidate only.
        """
        if outcome.kind is IntervalKind.PASSIVE:
            self.delivery.close(censored=False)
            if outcome.held:  # trains when released with its residual
                return ThermalObservation(outcome)
            return ThermalObservation(
                outcome, passive=self._observe_passive(outcome.interval, mixing_prior)
            )
        if outcome.kind in (IntervalKind.DELIVERY, IntervalKind.TAIL):
            mode, phase = outcome.direction, outcome.phase
            if mode in (MODE_COOL, MODE_HEAT) and phase is not None:
                observation = self._delivery_observation(outcome.interval, mode, phase)
                self.delivery.stage(outcome, observation, n_rooms=n_rooms)
                return ThermalObservation(outcome, delivery=observation)
        self.interrupt_delivery()
        return ThermalObservation(outcome)

    def observe_settling(
        self, sample: SettlingSample, *, mixing_prior: float | None = None
    ) -> PassiveUpdate:
        """Learn passive rates from the step response to switching off.

        A corrected interval can only inform a proposal. Once the tail has
        dissipated use the original measurement, including for moisture and
        transient loads. Identify all releases from the same shutdown.
        """
        bound = sample.residual.raw_bound_k_per_h
        if sample.settled and bound is not None:
            return self._observe_passive(
                sample.interval,
                mixing_prior,
                quiet_ts=sample.interval.start_ts - sample.residual.age_s,
                raw_bound_k_per_h=bound,
            )
        learner = self.fits[sample.interval.door_open]
        return learner.observe(sample.interval, mixing_prior=mixing_prior, residual=sample.residual)

    def _observe_passive(
        self,
        interval: ZoneInterval,
        mixing_prior: float | None,
        *,
        quiet_ts: float | None = None,
        raw_bound_k_per_h: float = 0.0,
    ) -> PassiveUpdate:
        basis = self._fit(interval.door_open)
        prior_solution = basis.solution
        trusted = basis.delivery_basis_problem() is None
        learner = self.fits[interval.door_open]
        update = learner.observe(
            interval,
            mixing_prior=mixing_prior,
            quiet_ts=quiet_ts,
            raw_bound_k_per_h=raw_bound_k_per_h,
        )
        if update.accepted:
            if trusted and basis.delivery_basis_problem() is None:
                phi, y = passive_sample(interval)
                self.update_q_transient(y - prior_solution.predict(phi))
            else:
                self.forget_q_transient(interval.dt_h)
            if learner.delivery_basis_problem() is None:
                self.moisture.observe_passive(
                    interval, self.volume_m3, self._outdoor_flow(interval)
                )
        return update

    def _outdoor_flow(self, interval: ZoneInterval) -> float:
        return self.outdoor_airflow_m3h(
            interval.door_open, outdoor_exhaust_on=interval.outdoor_exhaust_on
        )

    def _delivery_observation(
        self, interval: ZoneInterval, mode: str, phase: DeliveryPhase
    ) -> DeliveryObservation:
        fit = self._fit(interval.door_open)
        problem = interval.measurement_problem() or fit.delivery_basis_problem()
        if problem is not None:
            return DeliveryObservation(
                interval.start_ts, interval.end_ts, mode, phase, ResponseStatus.UNAVAILABLE, problem
            )
        phi, y = passive_sample(interval)
        passive_rate = fit.predict(phi) + self.q_transient
        response = y - passive_rate
        variance = fit.predictive_variance(phi)
        sensible = self.c_eff_wh_per_k * response
        if (
            not all_finite((passive_rate, response, variance, sensible))
            or variance <= 0.0
            or abs(response) > MAX_DELIVERY_RATE_K_H
            or abs(passive_rate) > RATE_ADMIT_MAX_K_H + Q_TRANSIENT_MAX
        ):
            return DeliveryObservation(
                interval.start_ts,
                interval.end_ts,
                mode,
                phase,
                ResponseStatus.UNAVAILABLE,
                "thermal_implausible",
            )
        sigma = math.sqrt(variance)
        latent = 0.0  # a heating coil condenses nothing
        if mode == MODE_COOL:
            removal = self.moisture.removal_kg_h(
                interval, self.volume_m3, self._outdoor_flow(interval)
            )
            latent = None if removal is None else psychro.latent_power_w(removal)
        return DeliveryObservation(
            start_ts=interval.start_ts,
            end_ts=interval.end_ts,
            mode=mode,
            phase=phase,
            status=delivery_status(along(mode, response), sigma, phase),
            response_k_per_h=response,
            sigma_k_per_h=sigma,
            sensible_w=sensible,
            latent_w=latent,
        )

    # -- delivery ratio (prior-scaled) -------------------------------------------------------

    def cop_estimate(self, mode: str) -> CopEstimate | None:
        return self.delivery.estimate(mode, self.c_eff_wh_per_k, SCALE_SOURCE)

    @property
    def cop(self) -> float | None:
        """Complete, plausible prior-scaled ratio for the last observed direction."""
        mode = self.delivery.last_mode
        estimate = None if mode is None else self.cop_estimate(mode)
        if estimate is None or not (estimate.complete and estimate.plausible):
            return None
        return estimate.value

    def interrupt_delivery(self) -> None:
        """Close a partially observed episode when continuity is lost."""
        self.delivery.close(censored=True)

    # -- diagnostics & persistence ----------------------------------------------------------

    def diagnostics(self, door_open: bool) -> dict:
        return {
            "scale": {
                "c_eff_wh_per_k": round(self.c_eff_wh_per_k, 2),
                "furniture_factor": self.furniture_factor,
                "source": SCALE_SOURCE,
            },
            "active_regime": "door_open" if door_open else "door_closed",
            "fallback": self.fit_is_fallback(door_open),
            "confidence": round(self.confidence(door_open), 3),
            "fit_stage": self.fit_stage(door_open),
            "active_theta": self.passive_parameters(door_open),
            "passive": {
                "door_closed": self.fits[False].diagnostics(),
                "door_open": self.fits[True].diagnostics(),
            },
            "q_transient_k_per_h": round(self.q_transient, 5),
            "moisture": {
                "sources_kg_h": round(self.moisture.sources_kg_h, 5),
                "samples": self.moisture.samples,
                "supported": self.moisture.supported,
            },
            "delivery": self.delivery.diagnostics(self.c_eff_wh_per_k, SCALE_SOURCE),
        }

    def to_dict(self) -> dict:
        return {
            "schema": THERMAL_SCHEMA,
            "volume_m3": self.volume_m3,
            "fit_closed": self.fits[False].to_dict(),
            "fit_open": self.fits[True].to_dict(),
            "q_transient": self.q_transient,
            "moisture": self.moisture.to_dict(),
            "delivery": self.delivery.to_dict(),
        }

    @classmethod
    def from_dict(cls, data: dict, volume_m3: float) -> ThermalModel:
        """Restore section by section; a corrupt section never poisons the rest.

        Schema-1 (pre-qualification) state keeps only validated parameters as
        prior centres: its learned capacitance and season-mixed COP came from
        the circular COP <-> C_eff loop, its moisture from unqualified windows.
        """
        model = cls(volume_m3)
        schema = data.get("schema", 1)
        if schema == THERMAL_SCHEMA:
            discarded_fit = False
            for door, key in ((False, "fit_closed"), (True, "fit_open")):
                restored = decode(PassiveFit.restore, data.get(key))
                if restored is None:
                    fit = PassiveFit()
                    fit.quarantine = Quarantine("corrupt_section", "restore")
                    discarded_fit = True
                else:
                    fit, discarded = restored
                    discarded_fit |= discarded
                model.fits[door] = fit
            # These summaries pool both door regimes, so a failed passive
            # checkpoint leaves no way to subtract its dependent evidence.
            if discarded_fit:
                return model
            model.moisture = decode(MoistureBaseline.from_dict, data.get("moisture")) or (
                MoistureBaseline()
            )
            model.delivery = decode(DeliveryEvidence.from_dict, data.get("delivery")) or (
                DeliveryEvidence()
            )
            transient = finite_float(data.get("q_transient"))
            if transient is not None and abs(transient) <= Q_TRANSIENT_MAX:
                model.q_transient = transient
        elif schema == 1:
            model.fits[False] = PassiveFit.from_legacy(data.get("fit_closed"))
            model.fits[True] = PassiveFit.from_legacy(data.get("fit_open"))
        return model


class DiurnalModel:
    """Harmonic fit of a signal vs local hour (used to forecast outdoor temp
    when no weather entity is configured)."""

    def __init__(self, lam: float = 0.999) -> None:
        self.fit = RLS(5, lam)

    @staticmethod
    def _phi(local_hour: float) -> list[float]:
        wt = OMEGA * local_hour
        return [1.0, math.cos(wt), math.sin(wt), math.cos(2 * wt), math.sin(2 * wt)]

    def update(self, local_hour: float, value: float) -> None:
        self.fit.update(self._phi(local_hour), value)

    def predict(self, local_hour: float) -> float | None:
        if self.fit.samples < 12:
            return None
        return self.fit.predict(self._phi(local_hour))

    def forecast_hours(self, start_hour: float, hours: int) -> list[float] | None:
        if self.fit.samples < 12:
            return None
        return [self.fit.predict(self._phi((start_hour + h) % 24.0)) for h in range(hours)]

    def to_dict(self) -> dict:
        return self.fit.to_dict()

    @classmethod
    def from_dict(cls, data: dict) -> DiurnalModel:
        model = cls()
        model.fit = RLS.from_dict(data, 5)
        return model
