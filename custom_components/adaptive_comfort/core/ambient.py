"""Outdoor ambient and unconditioned-room boundaries, separated from equipment.

Pure Python. The configured outdoor sensor usually sits on the AC outdoor
unit and reads the unit's own exhaust: it falls ~2 K when heating starts and
rebounds several kelvin after a stop. This module keeps *ambient* as its own
state and treats every source through an observation equation (plan §5)::

    AC probe   y = A + b + ε_p          b: operating bias of the outdoor unit
    weather    w = A + o_w + ε_w        o_w: learned local weather offset
    b' = s·T + (b - s·T)·exp(-Δt/τ)     T while compressing (s = intensity), 0 quiet

A (ambient), b (probe bias) and T (this run's bias target) form a 3-state
Kalman filter, so repeated readings of a persistently biased probe can never
average the bias away. Ambient is anchored on the probe in *settled quiet*
operation (its placement offset is part of local ambient by definition), or
on weather when there is no probe. Time-aligned weather forecasts (else
climatology) enter only as a weak mean-reverting prior whose information
accrues with time, never with poll count.

Bias targets and time constants are learned from naturally occurring
episodes (quiet → run → settled quiet) against a paired reference: the
weather trajectory when it covers the episode, else a bridge between the
settled-quiet ambients before and after when weather was stable. Nothing
forces a sign; with no learned target the probe informs only the bias state
and ambient is carried forward with growing uncertainty.

Also here: timestamp-aligned hourly weather forecasts (gaps preserved, DST
safe) and auxiliary-room boundary nodes (S9) that never vanish from the
house mix when their sensor drops out.
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from enum import StrEnum
from itertools import pairwise
from statistics import median
from typing import Any

from .linalg import Matrix, inverse_spd, mat_mul, mat_vec, solve_spd, symmetrize, transpose
from .numeric import finite_float
from .source import Observation, Quantity, normalize
from .types import MODE_COOL, MODE_HEAT

AMBIENT_SCHEMA = 1

# --- ambient filter -------------------------------------------------------------
PROBE_NOISE_K = 0.2  # quiet probe vs local ambient (resolution + turbulence)
WEATHER_VAR_PRIOR = 1.0  # K², weather vs local ambient before pairs are learned
WEATHER_ONLY_VAR = 0.25**2  # K², report noise in the weather frame, no site offset
WEATHER_VAR_FLOOR = 0.1**2
AMBIENT_Q_K2_PER_H = 0.5  # weather-driven ambient variability (OU process noise)
BIAS_DRIFT_K2_PER_H = 0.05  # slow unmodelled probe-bias wander
UNKNOWN_BIAS_K2_PER_H = 20.0  # unattributed compression / conflict / defrost
TARGET_DRIFT_K2_PER_H = 0.01
POST_RESTART_BIAS_VAR = 1.0  # quiet at startup may be a post-stop tail
CLOCK_JUMP_VAR = 1.0
TRUST_SIGMA_K = 0.75  # ambient trusted for fitting, ventilation and COP bands
ANCHOR_SIGMA_K = 0.5  # episode anchor must be at least this good
SYNTHETIC_FRACTION = 0.8  # posterior ≥ this share of prior variance → no evidence left
GATE_SIGMAS = 5.0
CONFIRM_K = 0.5  # a gated reading confirmed by the next within this is accepted
PAIR_WINDOW_S = 300.0
WEATHER_OFFSET_ALPHA_MIN = 0.05
FORECAST_SIGMA_K = 1.5
FORECAST_SIGMA_GROWTH_K_PER_H = 0.25
CLIMATOLOGY_SIGMA_K = 4.0

# --- bias model and episodes --------------------------------------------------------
TAU_ON_PRIOR_S = 300.0
TAU_OFF_PRIOR_S = 600.0
TAU_MIN_S, TAU_MAX_S = 30.0, 7200.0
TAU_GRID_S = (60.0, 120.0, 240.0, 360.0, 600.0, 900.0, 1500.0, 2400.0, 3600.0)
BIAS_UNKNOWN_VAR = 4.0  # K², a direction with no learned episode
BIAS_PRIOR_VAR = 1.0  # K², episode-to-episode dispersion before evidence
BIAS_PRIOR_EPISODES = 2.0
BIAS_DISP_FLOOR = 0.05
BIAS_MAX_K = 10.0
EPISODE_ALPHA_MIN = 0.2
INTENSITY_MIN, INTENSITY_MAX = 0.5, 1.5
DRIVE_ALPHA = 0.05
SETTLE_MIN_S, SETTLE_MAX_S = 1200.0, 3600.0
SETTLE_TAUS = 4.0
DEFAULT_SETTLE_S = min(SETTLE_MAX_S, max(SETTLE_MIN_S, SETTLE_TAUS * TAU_OFF_PRIOR_S))
PHASE_GAP_S = 900.0  # a longer gap between updates hides the plant phase
EPISODE_MAX_S = 8 * 3600.0
EPISODE_SAMPLE_S = 120.0
EPISODE_MIN_ACTIVE_S = 600.0
EPISODE_MIN_ACTIVE_SAMPLES = 5
EPISODE_MIN_TAIL_SAMPLES = 3
TAIL_WINDOW_S = 600.0
BRIDGE_MAX_S = 3 * 3600.0
BRIDGE_MAX_DRIFT_K = 1.0
WEATHER_REF_MAX_GAP_S = 5400.0
REF_CONSISTENCY_K = 0.75
HUBER_K = 1.0
CO_MOVE_MIN_K = 0.8
CO_MOVE_RATIO = 0.4
ALIAS_TS_S = 2.0
ALIAS_VALUE_K = 0.01
ALIAS_MIN_PAIRS = 5

# --- forecast ------------------------------------------------------------------------
FORECAST_MAX_AGE_S = 12 * 3600.0
FORECAST_MAX_GAP_S = 3 * 3600.0  # interpolate temperature across at most this
FORECAST_ERROR_TAU_H = 3.0  # decay of the live-vs-forecast error into the horizon

# --- auxiliary boundaries ------------------------------------------------------------
AUX_SENSOR_VAR = 0.2**2
AUX_FIT_STEP_S = 300.0
AUX_FORGET = 0.999  # per accepted sample (~3.5 days at 5 min)
AUX_MIN_SAMPLES = 12
AUX_ALPHA_PRIOR = 0.2  # share of the outdoor-house contrast an interior room follows
AUX_ALPHA_PRIOR_WEIGHT = 125.0  # ≈ 5 samples at a 5 K contrast
AUX_C_RIDGE = 1e-3
AUX_RESID_VAR_PRIOR = 0.5**2
AUX_RESID_TAU_S = 3 * 3600.0  # persistence of the last observed residual
AUX_PERSIST_GROWTH_K2_PER_H = 0.25  # contrast-hold uncertainty before a fit exists
AUX_DISTURBANCE_SIGMAS = 3.0


class ProbePhase(StrEnum):
    QUIET = "quiet"
    HEAT = "heat"
    COOL = "cool"
    UNKNOWN = "unknown"  # unattributed compression, conflicting directions, defrost

    @property
    def direction(self) -> str | None:
        if self is ProbePhase.HEAT:
            return MODE_HEAT
        if self is ProbePhase.COOL:
            return MODE_COOL
        return None


@dataclass(frozen=True)
class PlantActivity:
    """What the shared outdoor unit is doing, from heads and the meter.

    ``directions`` are compressor directions the heads *report* acting in;
    ``compressing`` is electrical evidence (None without a usable meter).
    A defrost reverses the refrigerant cycle, so the probe's state is unknown.
    """

    directions: frozenset[str] = frozenset()
    compressing: bool | None = None
    drive_w: float | None = None
    defrosting: bool = False

    @property
    def phase(self) -> ProbePhase:
        if self.defrosting or len(self.directions) > 1:
            return ProbePhase.UNKNOWN
        if self.compressing is False:
            return ProbePhase.QUIET
        if MODE_HEAT in self.directions:
            return ProbePhase.HEAT
        if MODE_COOL in self.directions:
            return ProbePhase.COOL
        return ProbePhase.UNKNOWN if self.compressing else ProbePhase.QUIET


class AmbientSource(StrEnum):
    PROBE = "probe"  # settled-quiet AC probe
    PROBE_CORRECTED = "probe_corrected"  # AC probe through a learned operating bias
    WEATHER = "weather"
    CARRIED = "carried"  # no new evidence, still within trust
    FORECAST = "forecast"
    CLIMATOLOGY = "climatology"


@dataclass(frozen=True)
class AmbientPrior:
    """Weak time-aligned prior: a weather forecast (weather frame) or climatology.

    ``issued_ts`` identifies one forecast issue: within an issue the ambient
    deviation from the prior carries over (ambient follows its shape); a new
    issue or source only re-targets the slow mean reversion, so a revised
    forecast never moves a measured ambient.
    """

    value_c: float
    sigma_k: float
    source: AmbientSource
    issued_ts: float | None = None


@dataclass(frozen=True)
class AmbientEstimate:
    value_c: float
    sigma_k: float
    source: AmbientSource
    phase: ProbePhase
    trusted: bool  # good enough to fit against, ventilate on, or band COP by
    synthetic: bool  # no measured information left: value is prior only
    new_evidence: bool  # a measurement was applied in this update
    evidence_ts: float | None
    probe_bias_k: float
    ts: float


@dataclass
class BiasModel:
    """Learned operating bias of the AC probe for one compressor direction."""

    beta_k: float = 0.0  # target bias at unit intensity
    disp_var: float = BIAS_PRIOR_VAR  # episode-to-episode dispersion (K²)
    episodes: int = 0
    log_tau_on: float = math.log(TAU_ON_PRIOR_S)
    log_tau_off: float = math.log(TAU_OFF_PRIOR_S)
    drive_ref_w: float | None = None
    last_rmse_k: float | None = None

    @property
    def tau_on_s(self) -> float:
        return math.exp(self.log_tau_on)

    @property
    def tau_off_s(self) -> float:
        return math.exp(self.log_tau_off)

    @property
    def target_var(self) -> float:
        if self.episodes == 0:
            return BIAS_UNKNOWN_VAR
        n = float(self.episodes)
        disp = max(self.disp_var, BIAS_DISP_FLOOR)
        return (BIAS_PRIOR_VAR * BIAS_PRIOR_EPISODES + n * disp) / (BIAS_PRIOR_EPISODES + n)

    @property
    def rise_s(self) -> float:
        """Run onset after which the modelled bias has reached its target."""
        return min(SETTLE_MAX_S, SETTLE_TAUS * self.tau_on_s)

    @property
    def settle_s(self) -> float:
        return min(SETTLE_MAX_S, max(SETTLE_MIN_S, SETTLE_TAUS * self.tau_off_s))

    def intensity(self, drive_w: float | None) -> float:
        if drive_w is None or self.drive_ref_w is None or self.drive_ref_w <= 0.0:
            return 1.0
        return min(INTENSITY_MAX, max(INTENSITY_MIN, drive_w / self.drive_ref_w))

    def observe_drive(self, drive_w: float | None) -> None:
        if drive_w is None or drive_w <= 0.0 or not math.isfinite(drive_w):
            return
        ref = self.drive_ref_w
        self.drive_ref_w = drive_w if ref is None else ref + DRIVE_ALPHA * (drive_w - ref)

    def absorb(self, fit: EpisodeFit) -> None:
        if self.episodes == 0:
            self.beta_k = fit.beta_k
            self.log_tau_on = math.log(fit.tau_on_s)
            self.log_tau_off = math.log(fit.tau_off_s)
        else:
            alpha = max(1.0 / (self.episodes + 1), EPISODE_ALPHA_MIN)
            self.disp_var += alpha * ((fit.beta_k - self.beta_k) ** 2 - self.disp_var)
            self.beta_k += alpha * (fit.beta_k - self.beta_k)
            self.log_tau_on += alpha * (math.log(fit.tau_on_s) - self.log_tau_on)
            self.log_tau_off += alpha * (math.log(fit.tau_off_s) - self.log_tau_off)
        self.episodes += 1
        self.last_rmse_k = fit.rmse_k

    def to_dict(self) -> dict:
        return {
            "beta_k": self.beta_k,
            "disp_var": self.disp_var,
            "episodes": self.episodes,
            "tau_on_s": self.tau_on_s,
            "tau_off_s": self.tau_off_s,
            "drive_ref_w": self.drive_ref_w,
            "last_rmse_k": self.last_rmse_k,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> BiasModel:
        """Validated restore; out-of-bounds fields fall back to their priors."""
        model = cls()
        beta = finite_float(data.get("beta_k"), -BIAS_MAX_K, BIAS_MAX_K)
        episodes = data.get("episodes")
        if beta is None or not isinstance(episodes, int) or episodes < 0:
            return model
        model.beta_k = beta
        model.episodes = episodes
        model.disp_var = finite_float(data.get("disp_var"), 1e-6, 25.0) or BIAS_PRIOR_VAR
        tau_on = finite_float(data.get("tau_on_s"), TAU_MIN_S, TAU_MAX_S)
        tau_off = finite_float(data.get("tau_off_s"), TAU_MIN_S, TAU_MAX_S)
        model.log_tau_on = math.log(tau_on or TAU_ON_PRIOR_S)
        model.log_tau_off = math.log(tau_off or TAU_OFF_PRIOR_S)
        model.drive_ref_w = finite_float(data.get("drive_ref_w"), 1.0, 1e5)
        model.last_rmse_k = finite_float(data.get("last_rmse_k"), 0.0, 25.0)
        return model


# --- episodes -------------------------------------------------------------------------


@dataclass
class Episode:
    """One natural run: settled quiet → compressing in one direction → quiet."""

    direction: str
    start_ts: float
    anchor_c: float
    segments: list[tuple[float, ProbePhase, float]]  # (from_ts, phase, intensity)
    probe: list[tuple[float, float]] = field(default_factory=list)
    weather: list[tuple[float, float]] = field(default_factory=list)


@dataclass(frozen=True)
class EpisodeFit:
    direction: str
    beta_k: float
    tau_on_s: float
    tau_off_s: float
    rmse_k: float
    samples: int
    reference: str  # "weather" | "bridge"
    weather_co_moves: bool  # the "independent" weather moved with the equipment


def _relax(
    g: float, phase: ProbePhase, s: float, dt: float, tau_on: float, tau_off: float
) -> float:
    if dt <= 0.0:
        return g
    if phase.direction is not None:
        return s + (g - s) * math.exp(-dt / tau_on)
    if phase is ProbePhase.QUIET:
        return g * math.exp(-dt / tau_off)
    return g


def unit_response(
    segments: Sequence[tuple[float, ProbePhase, float]],
    times: Sequence[float],
    tau_on: float,
    tau_off: float,
) -> list[float]:
    """Bias response to a unit target through the episode's phase timeline."""
    out: list[float] = []
    g = 0.0
    idx = 0
    t_cur = segments[0][0]
    phase, s = segments[0][1], segments[0][2]
    for t in times:
        while idx + 1 < len(segments) and segments[idx + 1][0] <= t:
            boundary = segments[idx + 1][0]
            g = _relax(g, phase, s, boundary - t_cur, tau_on, tau_off)
            t_cur = boundary
            idx += 1
            phase, s = segments[idx][1], segments[idx][2]
        g = _relax(g, phase, s, t - t_cur, tau_on, tau_off)
        t_cur = t
        out.append(g)
    return out


def _huber_scale(g: Sequence[float], r: Sequence[float]) -> tuple[float, float] | None:
    """Robust closed-form scale for r ≈ β·g (IRLS on a Huber loss)."""
    weights = [1.0] * len(g)
    beta = 0.0
    for _ in range(3):
        sgg = math.fsum(w * gi * gi for w, gi in zip(weights, g, strict=True))
        if sgg < 0.5:
            return None
        beta = math.fsum(w * gi * ri for w, gi, ri in zip(weights, g, r, strict=True)) / sgg
        weights = [
            1.0 if abs(ri - beta * gi) <= HUBER_K else HUBER_K / abs(ri - beta * gi)
            for gi, ri in zip(g, r, strict=True)
        ]
    cost = 0.0
    for gi, ri in zip(g, r, strict=True):
        e = abs(ri - beta * gi)
        cost += 0.5 * e * e if e <= HUBER_K else HUBER_K * (e - 0.5 * HUBER_K)
    return beta, cost


def _best_relaxation(
    segments: Sequence[tuple[float, ProbePhase, float]],
    times: Sequence[float],
    residuals: Sequence[float],
) -> tuple[float, float, float, float] | None:
    """Grid τ_on x τ_off with β in closed form → (β, τ_on, τ_off, rmse)."""
    best: tuple[float, float, float, float] | None = None
    best_cost = math.inf
    for tau_on in TAU_GRID_S:
        for tau_off in TAU_GRID_S:
            g = unit_response(segments, times, tau_on, tau_off)
            solved = _huber_scale(g, residuals)
            if solved is None or solved[1] >= best_cost:
                continue
            beta, best_cost = solved
            rmse = math.sqrt(
                math.fsum((ri - beta * gi) ** 2 for gi, ri in zip(g, residuals, strict=True))
                / len(g)
            )
            best = (beta, tau_on, tau_off, rmse)
    return best


def _interp(points: Sequence[tuple[float, float]], t: float) -> float:
    """Linear interpolation with flat hold beyond the ends (points sorted)."""
    if t <= points[0][0]:
        return points[0][1]
    for (t0, v0), (t1, v1) in pairwise(points):
        if t <= t1:
            return v0 + (v1 - v0) * (t - t0) / (t1 - t0) if t1 > t0 else v1
    return points[-1][1]


def _weather_covers(points: Sequence[tuple[float, float]], start: float, end: float) -> bool:
    if not points or points[0][0] > start or start - points[0][0] > WEATHER_REF_MAX_GAP_S:
        return False
    if end - points[-1][0] > WEATHER_REF_MAX_GAP_S:
        return False
    return all(b[0] - a[0] <= WEATHER_REF_MAX_GAP_S for a, b in pairwise(points))


@dataclass(frozen=True)
class EpisodeOutcome:
    fit: EpisodeFit | None
    reason: str


def fit_episode(episode: Episode, end_ts: float, end_anchor_c: float) -> EpisodeOutcome:
    """Fit the probe's operating bias over one completed natural episode."""
    samples: list[tuple[float, float]] = []
    for ts, value in episode.probe:
        if not samples or ts - samples[-1][0] >= EPISODE_SAMPLE_S:
            samples.append((ts, value))
    times = [ts for ts, _ in samples]
    if not times:
        return EpisodeOutcome(None, "no_probe_samples")
    phases = unit_phase_at(episode.segments, times)
    active = [t for t, p in zip(times, phases, strict=True) if p.direction is not None]
    tail = [t for t, p in zip(times, phases, strict=True) if p is ProbePhase.QUIET]
    if (
        len(active) < EPISODE_MIN_ACTIVE_SAMPLES
        or active[-1] - active[0] < EPISODE_MIN_ACTIVE_S
        or len(tail) < EPISODE_MIN_TAIL_SAMPLES
    ):
        return EpisodeOutcome(None, "weak_excitation")
    duration = end_ts - episode.start_ts
    weather = sorted(episode.weather)
    fits: dict[str, tuple[float, float, float, float]] = {}
    if _weather_covers(weather, episode.start_ts, end_ts):
        w0 = _interp(weather, episode.start_ts)
        ref_end = episode.anchor_c + _interp(weather, end_ts) - w0
        if abs(ref_end - end_anchor_c) <= REF_CONSISTENCY_K:
            residuals = [
                value - (episode.anchor_c + _interp(weather, ts) - w0) for ts, value in samples
            ]
            if (solved := _best_relaxation(episode.segments, times, residuals)) is not None:
                fits["weather"] = solved
    if duration <= BRIDGE_MAX_S and abs(end_anchor_c - episode.anchor_c) <= BRIDGE_MAX_DRIFT_K:
        slope = (end_anchor_c - episode.anchor_c) / duration if duration > 0 else 0.0
        residuals = [
            value - (episode.anchor_c + slope * (ts - episode.start_ts)) for ts, value in samples
        ]
        if (solved := _best_relaxation(episode.segments, times, residuals)) is not None:
            fits["bridge"] = solved
    if not fits:
        return EpisodeOutcome(None, "unstable_reference")
    co_moves = (
        "weather" in fits
        and "bridge" in fits
        and abs(fits["bridge"][0]) >= CO_MOVE_MIN_K
        and abs(fits["weather"][0]) < CO_MOVE_RATIO * abs(fits["bridge"][0])
    )
    reference = "bridge" if co_moves or "weather" not in fits else "weather"
    beta, tau_on, tau_off, rmse = fits[reference]
    if abs(beta) > BIAS_MAX_K:
        return EpisodeOutcome(None, "implausible_bias")
    fit = EpisodeFit(
        episode.direction, beta, tau_on, tau_off, rmse, len(samples), reference, co_moves
    )
    return EpisodeOutcome(fit, f"fitted_{reference}")


def unit_phase_at(
    segments: Sequence[tuple[float, ProbePhase, float]], times: Iterable[float]
) -> list[ProbePhase]:
    out: list[ProbePhase] = []
    idx = 0
    for t in times:
        while idx + 1 < len(segments) and segments[idx + 1][0] <= t:
            idx += 1
        out.append(segments[idx][1])
    return out


# --- ambient filter --------------------------------------------------------------------

_A, _B, _T = 0, 1, 2


class AmbientEstimator:
    """Ambient, probe bias and run target as one small Kalman filter."""

    def __init__(self) -> None:
        self.x: list[float] = [0.0, 0.0, 0.0]
        self.p: Matrix = [[0.0] * 3 for _ in range(3)]
        self.ts: float | None = None
        self.phase = ProbePhase.QUIET
        self.last_direction: str | None = None  # direction of the last run (for τ_off)
        self.target_direction: str | None = None  # direction T currently describes
        self.quiet_since: float | None = None  # None: quiet with no known recent run
        # Quiet whose start was not observed (first sample, restart or stall): the
        # bias prior was inflated instead. An observed stop waits for its tail.
        self._quiet_unobserved = True
        self.run_since: float | None = None  # start of the current run (not persisted)
        self.intensity = 1.0
        self.models: dict[str, BiasModel] = {MODE_HEAT: BiasModel(), MODE_COOL: BiasModel()}
        self.weather_offset_k = 0.0
        self.weather_var = WEATHER_VAR_PRIOR
        self.weather_pairs = 0
        self.alias_pairs = 0
        self.independent_pairs = 0
        self.co_moves: deque[bool] = deque(maxlen=3)
        self.evidence_ts: float | None = None
        self.last_episode = ""
        self._episode: Episode | None = None
        self._pending: dict[str, float] = {}
        self._last_probe: tuple[float, float] | None = None
        self._last_weather: tuple[float, float] | None = None
        # (source, issue, prior mean) of the last update: shape carry-over identity.
        self._prior: tuple[AmbientSource, float | None, float] | None = None
        self._estimate: AmbientEstimate | None = None

    # -- public -------------------------------------------------------------------

    @property
    def estimate(self) -> AmbientEstimate | None:
        return self._estimate

    @property
    def weather_aliased(self) -> bool:
        """Weather follows the AC probe (same physical sensor): not independent."""
        if self.alias_pairs >= ALIAS_MIN_PAIRS and self.alias_pairs >= 4 * self.independent_pairs:
            return True
        return sum(self.co_moves) >= 2

    def update(
        self,
        now_ts: float,
        *,
        probe: Observation | None,
        weather: Observation | None,
        activity: PlantActivity,
        prior: AmbientPrior,
    ) -> AmbientEstimate:
        """Advance to ``now_ts`` and apply any *new* source reports."""
        prior_mean = prior.value_c - (
            self.weather_offset_k if prior.source is AmbientSource.FORECAST else 0.0
        )
        same_issue = self._prior is not None and self._prior[:2] == (prior.source, prior.issued_ts)
        reference = self._prior[2] if same_issue and self._prior is not None else prior_mean
        self._prior = (prior.source, prior.issued_ts, prior_mean)
        if self.ts is None:
            self._initialize(now_ts, prior_mean, prior.sigma_k)
        else:
            self._propagate(now_ts, prior_mean, reference, prior.sigma_k)
        phase = activity.phase
        if phase is not self.phase:
            self._enter_phase(phase, now_ts)
        if phase.direction is not None:
            model = self.models[phase.direction]
            model.observe_drive(activity.drive_w)
            self.intensity = model.intensity(activity.drive_w)
        self._track_episode(now_ts)

        kinds: list[AmbientSource] = []
        probe_new = probe is not None and probe.ok and probe.new_report
        weather_new = weather is not None and weather.ok and weather.new_report
        if weather_new and probe_new:
            self._count_alias_pair(probe, weather)
        if probe_new:
            self._last_probe = (probe.observed_ts or now_ts, probe.value)
            if self._episode is not None:
                self._episode.probe.append(self._last_probe)
            if self._apply(
                "probe",
                [1.0, 1.0, 0.0],
                probe.value,
                PROBE_NOISE_K**2,
                bias_only=not self._probe_identified(now_ts),
            ):
                kinds.append(
                    AmbientSource.PROBE
                    if self.phase is ProbePhase.QUIET and self._quiet_settled(now_ts)
                    else AmbientSource.PROBE_CORRECTED
                )
        if weather_new:
            w_ts = weather.observed_ts or now_ts
            self._last_weather = (w_ts, weather.value)
            if self._episode is not None:
                self._episode.weather.append(self._last_weather)
            self._learn_weather_offset(w_ts, weather.value, now_ts)
            if not self.weather_aliased:
                # Without a configured probe, the weather station defines the
                # ambient frame. A temporarily missing probe still has an offset.
                variance = WEATHER_ONLY_VAR if probe is None else self.weather_var
                age_h = (weather.age_s or 0.0) / 3600.0
                r = variance + AMBIENT_Q_K2_PER_H * age_h
                before = self.p[_A][_A]
                if self._apply(
                    "weather", [1.0, 0.0, 0.0], weather.value - self.weather_offset_k, r
                ):
                    kinds.append(AmbientSource.WEATHER)
                    if probe is not None and self.weather_pairs == 0:
                        # Every report shares the unknown site offset, so
                        # repeated reports cannot average it away.
                        self.p[_A][_A] = max(self.p[_A][_A], min(before, self.weather_var))
        self._close_episode(now_ts)
        return self._publish(now_ts, kinds, prior)

    # -- filter mechanics ------------------------------------------------------------

    def _initialize(self, now_ts: float, mean: float, sigma: float) -> None:
        self.ts = now_ts
        self.x = [mean, 0.0, 0.0]
        self.p = [
            [sigma**2, 0.0, 0.0],
            [0.0, POST_RESTART_BIAS_VAR, 0.0],
            [0.0, 0.0, BIAS_UNKNOWN_VAR],
        ]
        # Unknown history: a quiet start may be a post-stop tail.
        self.quiet_since = now_ts

    def _propagate(self, now_ts: float, mean: float, reference: float, sigma: float) -> None:
        """Ornstein-Uhlenbeck deviation from the prior: ``A - mean`` decays.

        ``reference`` is the prior mean the current deviation was measured
        against (the previous mean within one forecast issue, else ``mean``).
        """
        assert self.ts is not None
        dt = now_ts - self.ts
        self.ts = now_ts
        if dt < 0.0:
            # Clock went backwards: no dynamics over an unknown span.
            self.p[_A][_A] += CLOCK_JUMP_VAR
            return
        if dt == 0.0:
            return
        dt_h = dt / 3600.0
        kappa = AMBIENT_Q_K2_PER_H / (2.0 * max(sigma, 0.1) ** 2)
        e_a = math.exp(-kappa * dt_h)
        q_b = BIAS_DRIFT_K2_PER_H * dt_h
        direction = self.phase.direction
        if direction is not None:
            e_b = math.exp(-dt / self.models[direction].tau_on_s)
            gain_t = (1.0 - e_b) * self.intensity
        elif self.phase is ProbePhase.QUIET:
            tau_off = (
                self.models[self.last_direction].tau_off_s
                if self.last_direction
                else TAU_OFF_PRIOR_S
            )
            e_b = math.exp(-dt / tau_off)
            gain_t = 0.0
        else:
            e_b, gain_t = 1.0, 0.0
            q_b += UNKNOWN_BIAS_K2_PER_H * dt_h
        f = [[e_a, 0.0, 0.0], [0.0, e_b, gain_t], [0.0, 0.0, 1.0]]
        x = mat_vec(f, self.x)
        x[_A] = mean + e_a * (self.x[_A] - reference)
        q = [
            [max(sigma, 0.1) ** 2 * (1.0 - e_a * e_a), 0.0, 0.0],
            [0.0, q_b, 0.0],
            [0.0, 0.0, TARGET_DRIFT_K2_PER_H * dt_h],
        ]
        p = mat_mul(mat_mul(f, self.p), transpose(f))
        self.x = x
        self.p = symmetrize([[p[i][j] + q[i][j] for j in range(3)] for i in range(3)])
        if dt > PHASE_GAP_S:
            # Restart or stall: the plant phase over the gap is unknown, so the
            # probe bias is too, and any open episode lost its timeline.
            self.p[_B][_B] += POST_RESTART_BIAS_VAR
            if self.phase is ProbePhase.QUIET:
                self.quiet_since = now_ts
                self._quiet_unobserved = True
            elif self.phase.direction is not None:
                self.run_since = now_ts  # the bias transient restarts from unknown
            if self._episode is not None:
                self.last_episode = "aborted_gap"
                self._episode = None

    def _probe_identified(self, now_ts: float) -> bool:
        """May this probe reading inform ambient, or only the equipment bias?

        Settled quiet anchors ambient. Quiet of unobserved origin uses the
        inflated bias prior. An observed stop waits for its tail. A run informs
        ambient only once its onset transient has settled (an abrupt step
        against a modelled ramp is otherwise read as weather) and only through
        a learned bias model or a fresh, independent, locally paired weather
        reference that pins ambient while the probe tracks the bias.
        """
        if self.phase is ProbePhase.QUIET:
            return self._quiet_unobserved or self._quiet_settled(now_ts)
        direction = self.phase.direction
        if direction is None or self.run_since is None:
            return False
        model = self.models[direction]
        if now_ts - self.run_since < model.rise_s:
            return False
        return model.episodes > 0 or (
            self.weather_pairs > 0
            and not self.weather_aliased
            and self._last_weather is not None
            and now_ts - self._last_weather[0] <= WEATHER_REF_MAX_GAP_S
        )

    def _apply(
        self, source: str, h: list[float], z: float, r: float, *, bias_only: bool = False
    ) -> bool:
        """Scalar update with outlier confirmation. Return whether ambient was measured.

        ``bias_only``: the reading cannot separate ambient from the equipment.
        It updates the bias and target against the carried ambient, whose
        variance joins the noise, and leaves ambient and its uncertainty alone.
        """
        if bias_only:
            self._decouple_ambient()
        ph = mat_vec(self.p, h)
        s = math.fsum(hi * phi for hi, phi in zip(h, ph, strict=True)) + r
        nu = z - math.fsum(hi * xi for hi, xi in zip(h, self.x, strict=True))
        if nu * nu > GATE_SIGMAS**2 * s:
            pending = self._pending.get(source)
            if pending is None or abs(z - pending) > CONFIRM_K:
                self._pending[source] = z
                return False
            # A large change that persists is real: open the state it most
            # plausibly belongs to. Ambient only when the probe bias should be
            # settled (or for sources without one); otherwise the equipment.
            settled = self.phase is ProbePhase.QUIET and self._quiet_settled(self.ts or 0.0)
            culprit = _A if settled or h[_B] == 0.0 else _B
            self.p[culprit][culprit] += nu * nu
            ph = mat_vec(self.p, h)
            s = math.fsum(hi * phi for hi, phi in zip(h, ph, strict=True)) + r
        self._pending.pop(source, None)
        k = [v / s for v in ph]
        if bias_only:
            k[_A] = 0.0
        self.x = [xi + ki * nu for xi, ki in zip(self.x, k, strict=True)]
        # Joseph form keeps P symmetric positive semidefinite.
        ikh = [[(1.0 if i == j else 0.0) - k[i] * h[j] for j in range(3)] for i in range(3)]
        p = mat_mul(mat_mul(ikh, self.p), transpose(ikh))
        self.p = symmetrize([[p[i][j] + k[i] * r * k[j] for j in range(3)] for i in range(3)])
        if bias_only:
            # Keep ambient uncorrelated, so a later identified reading cannot
            # route this unidentified bias into ambient.
            self._decouple_ambient()
            return False
        self.evidence_ts = self.ts
        return True

    def _decouple_ambient(self) -> None:
        """Drop ambient's correlation with bias and target; marginals unchanged."""
        for i in (_B, _T):
            self.p[_A][i] = self.p[i][_A] = 0.0

    def _enter_phase(self, phase: ProbePhase, now_ts: float) -> None:
        self._quiet_unobserved = False
        self.run_since = now_ts if phase.direction is not None else None
        old = self.phase
        fresh_run = self._quiet_settled(now_ts)
        if old.direction is not None:
            self.last_direction = old.direction
        if phase is ProbePhase.QUIET:
            self.quiet_since = now_ts
        direction = phase.direction
        if direction is not None and (direction != self.target_direction or fresh_run):
            # A new run draws its target from the learned model; a restart
            # within one unsettled episode keeps what this run taught.
            model = self.models[direction]
            self.x[_T] = model.beta_k
            for i in range(3):
                self.p[_T][i] = self.p[i][_T] = 0.0
            self.p[_T][_T] = model.target_var
            self.target_direction = direction
        if (
            direction is not None
            and fresh_run
            and self._episode is None
            and math.sqrt(max(self.p[_A][_A], 0.0)) <= ANCHOR_SIGMA_K
        ):
            weather = []
            if self._last_weather and now_ts - self._last_weather[0] <= WEATHER_REF_MAX_GAP_S:
                weather.append(self._last_weather)
            self._episode = Episode(
                direction, now_ts, self.x[_A], [(now_ts, phase, self.intensity)], [], weather
            )
        elif self._episode is not None:
            if phase is ProbePhase.UNKNOWN or (
                direction is not None and direction != self._episode.direction
            ):
                self.last_episode = "aborted_phase"
                self._episode = None
            else:
                self._episode.segments.append((now_ts, phase, self.intensity))
        self.phase = phase

    def _quiet_settled(self, now_ts: float) -> bool:
        if self.phase is not ProbePhase.QUIET:
            return False
        if self.quiet_since is None:
            return True
        settle = (
            self.models[self.last_direction].settle_s if self.last_direction else DEFAULT_SETTLE_S
        )
        return now_ts - self.quiet_since >= settle

    # -- learning ----------------------------------------------------------------------

    def _count_alias_pair(self, probe: Observation, weather: Observation) -> None:
        if probe.observed_ts is None or weather.observed_ts is None:
            return
        gap = abs(probe.observed_ts - weather.observed_ts)
        if gap <= ALIAS_TS_S and abs(probe.value - weather.value) <= ALIAS_VALUE_K:
            self.alias_pairs += 1
        elif gap <= PAIR_WINDOW_S:
            self.independent_pairs += 1

    def _learn_weather_offset(self, w_ts: float, w_value: float, now_ts: float) -> None:
        """Weather vs ambient, paired with the probe in settled quiet only."""
        if (
            self._last_probe is None
            or abs(self._last_probe[0] - w_ts) > PAIR_WINDOW_S
            or not self._quiet_settled(now_ts)
            or self.weather_aliased
        ):
            return
        sample = w_value - self._last_probe[1]
        if self.weather_pairs == 0:
            self.weather_offset_k = sample
        else:
            alpha = max(1.0 / (self.weather_pairs + 1), WEATHER_OFFSET_ALPHA_MIN)
            resid = sample - self.weather_offset_k
            self.weather_offset_k += alpha * resid
            self.weather_var = max(
                WEATHER_VAR_FLOOR, self.weather_var + alpha * (resid * resid - self.weather_var)
            )
        self.weather_pairs += 1

    def _track_episode(self, now_ts: float) -> None:
        episode = self._episode
        if episode is None:
            return
        if now_ts - episode.start_ts > EPISODE_MAX_S:
            self.last_episode = "aborted_too_long"
            self._episode = None
            return
        last = episode.segments[-1]
        if self.phase.direction is not None and abs(last[2] - self.intensity) > 0.1:
            episode.segments.append((now_ts, self.phase, self.intensity))

    def _close_episode(self, now_ts: float) -> None:
        episode = self._episode
        if episode is None or not self._quiet_settled(now_ts):
            return
        self._episode = None
        tail = [v for ts, v in episode.probe if ts >= now_ts - TAIL_WINDOW_S]
        if len(tail) < EPISODE_MIN_TAIL_SAMPLES:
            self.last_episode = "no_settled_tail"
            return
        outcome = fit_episode(episode, now_ts, median(tail))
        self.last_episode = outcome.reason
        if outcome.fit is None:
            return
        if outcome.fit.reference == "bridge" and any(
            ts > episode.start_ts for ts, _ in episode.weather
        ):
            self.co_moves.append(outcome.fit.weather_co_moves)
        self.models[outcome.fit.direction].absorb(outcome.fit)

    # -- output ------------------------------------------------------------------------

    def _publish(
        self, now_ts: float, kinds: list[AmbientSource], prior: AmbientPrior
    ) -> AmbientEstimate:
        var = max(self.p[_A][_A], 0.0)
        sigma = math.sqrt(var)
        trusted = self.evidence_ts is not None and sigma <= TRUST_SIGMA_K
        synthetic = self.evidence_ts is None or var >= SYNTHETIC_FRACTION * prior.sigma_k**2
        if kinds:
            source = AmbientSource.WEATHER if AmbientSource.WEATHER in kinds else kinds[0]
        elif trusted:
            source = AmbientSource.CARRIED
        else:
            source = prior.source
        self._estimate = AmbientEstimate(
            value_c=self.x[_A],
            sigma_k=sigma,
            source=source,
            phase=self.phase,
            trusted=trusted,
            synthetic=synthetic,
            new_evidence=bool(kinds),
            evidence_ts=self.evidence_ts,
            probe_bias_k=self.x[_B],
            ts=now_ts,
        )
        return self._estimate

    # -- persistence ------------------------------------------------------------------

    def to_dict(self) -> dict:
        return {
            "schema": AMBIENT_SCHEMA,
            "x": list(self.x),
            "p": [list(row) for row in self.p],
            "ts": self.ts,
            "phase": self.phase.value,
            "last_direction": self.last_direction,
            "target_direction": self.target_direction,
            "quiet_since": self.quiet_since,
            "evidence_ts": self.evidence_ts,
            "models": {k: m.to_dict() for k, m in self.models.items()},
            "weather_offset_k": self.weather_offset_k,
            "weather_var": self.weather_var,
            "weather_pairs": self.weather_pairs,
            "alias_pairs": self.alias_pairs,
            "independent_pairs": self.independent_pairs,
            "co_moves": list(self.co_moves),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> AmbientEstimator:
        """Validated restore. Learned models survive a bad filter state."""
        est = cls()
        if data.get("schema") != AMBIENT_SCHEMA:
            return est
        for key, raw in (data.get("models") or {}).items():
            if key in est.models and isinstance(raw, Mapping):
                est.models[key] = BiasModel.from_dict(raw)
        offset = finite_float(data.get("weather_offset_k"), -15.0, 15.0)
        pairs = data.get("weather_pairs")
        if offset is not None and isinstance(pairs, int) and pairs >= 0:
            est.weather_offset_k = offset
            est.weather_pairs = pairs
            est.weather_var = finite_float(data.get("weather_var"), WEATHER_VAR_FLOOR, 25.0) or (
                WEATHER_VAR_PRIOR
            )
        for name in ("alias_pairs", "independent_pairs"):
            value = data.get(name)
            if isinstance(value, int) and value >= 0:
                setattr(est, name, value)
        est.co_moves.extend(v for v in data.get("co_moves") or () if isinstance(v, bool))
        x, p, ts = data.get("x"), data.get("p"), finite_float(data.get("ts"), 0.0, math.inf)
        if (
            ts is None
            or not isinstance(x, list)
            or len(x) != 3
            or any(finite_float(v, -100.0, 100.0) is None for v in x)
            or not isinstance(p, list)
            or len(p) != 3
            or any(not isinstance(row, list) or len(row) != 3 for row in p)
            or any(finite_float(v, -1e4, 1e4) is None for row in p for v in row)
            or inverse_spd(
                [[p[i][j] + (1e-9 if i == j else 0.0) for j in range(3)] for i in range(3)]
            )
            is None
        ):
            return est
        est.x = [float(v) for v in x]
        est.p = symmetrize([[float(v) for v in row] for row in p])
        est.ts = ts
        est._quiet_unobserved = False
        try:
            est.phase = ProbePhase(data.get("phase"))
        except ValueError:
            est.phase = ProbePhase.UNKNOWN
        if est.phase.direction is not None:
            est.run_since = ts  # its onset is not persisted: wait one rise
        for name in ("last_direction", "target_direction"):
            value = data.get(name)
            setattr(est, name, value if value in est.models else None)
        est.quiet_since = finite_float(data.get("quiet_since"), 0.0, math.inf)
        est.evidence_ts = finite_float(data.get("evidence_ts"), 0.0, math.inf)
        return est


# --- weather forecast --------------------------------------------------------------


@dataclass(frozen=True)
class ForecastRow:
    ts: float  # period start (epoch s)
    temperature_c: float | None = None
    cloud_pct: float | None = None
    condition: str | None = None
    precipitation_mm: float | None = None
    precipitation_pct: float | None = None


@dataclass(frozen=True)
class WeatherForecast:
    """Forecast rows keyed by their own timestamps; missing values stay gaps."""

    rows: tuple[ForecastRow, ...]
    fetched_ts: float
    step_s: float = 3600.0

    def age_s(self, now_ts: float) -> float:
        return max(0.0, now_ts - self.fetched_ts)

    def usable(self, now_ts: float) -> bool:
        return bool(self.rows) and self.age_s(now_ts) <= FORECAST_MAX_AGE_S

    def row_at(self, ts: float) -> ForecastRow | None:
        """The row whose period covers ``ts`` (period quantities: rain, condition)."""
        for row in reversed(self.rows):
            if row.ts <= ts:
                return row if ts < row.ts + self.step_s else None
        return None

    def _interpolate(self, ts: float, attr: str) -> float | None:
        points = [(r.ts, getattr(r, attr)) for r in self.rows if getattr(r, attr) is not None]
        if not points:
            return None
        if ts < points[0][0]:
            return points[0][1] if points[0][0] - ts <= self.step_s else None
        for (t0, v0), (t1, v1) in pairwise(points):
            if t0 <= ts <= t1:
                if t1 - t0 > FORECAST_MAX_GAP_S:
                    return None
                return v0 + (v1 - v0) * (ts - t0) / (t1 - t0)
        last_ts, last_v = points[-1]
        return last_v if ts - last_ts < self.step_s else None

    def temperature_at(self, ts: float) -> float | None:
        return self._interpolate(ts, "temperature_c")

    def cloud_at(self, ts: float) -> float | None:
        return self._interpolate(ts, "cloud_pct")

    def last_temperature_before(self, ts: float) -> tuple[float, float] | None:
        best = None
        for row in self.rows:
            if row.ts > ts:
                break
            if row.temperature_c is not None:
                best = (row.ts, row.temperature_c)
        return best


def _epoch(value: Any) -> float | None:
    if isinstance(value, datetime):
        moment = value
    elif isinstance(value, str):
        try:
            moment = datetime.fromisoformat(value)
        except ValueError:
            return None
    else:
        return None
    if moment.tzinfo is None:
        return None  # a naive time is ambiguous across DST: refuse it
    return moment.timestamp()


def parse_forecast(
    items: Iterable[Mapping[str, Any]],
    *,
    fetched_ts: float,
    temperature_unit: str | None,
    precipitation_unit: str | None,
) -> WeatherForecast:
    """Align provider rows by their own timestamps and canonical units.

    Rows without a usable time are dropped; rows with an unusable value keep
    their slot with that value missing, so later rows never shift.
    """
    by_ts: dict[float, ForecastRow] = {}
    for item in items:
        if not isinstance(item, Mapping):
            continue
        ts = _epoch(item.get("datetime"))
        if ts is None:
            continue
        temp, _ = normalize(item.get("temperature"), temperature_unit, Quantity.TEMPERATURE)
        cloud, _ = normalize(item.get("cloud_coverage"), "%", Quantity.PERCENT)
        rain, _ = normalize(item.get("precipitation"), precipitation_unit, Quantity.PRECIPITATION)
        prob, _ = normalize(
            item.get("precipitation_probability", item.get("precip_probability")),
            "%",
            Quantity.PERCENT,
        )
        condition = item.get("condition")
        by_ts[ts] = ForecastRow(
            ts,
            temp,
            cloud,
            str(condition) if isinstance(condition, str) and condition else None,
            rain,
            prob,
        )
    rows = tuple(by_ts[ts] for ts in sorted(by_ts))
    gaps = [b.ts - a.ts for a, b in pairwise(rows)]
    step = median(gaps) if gaps else 3600.0
    return WeatherForecast(rows, fetched_ts, step)


def forecast_prior(
    forecast: WeatherForecast | None, now_ts: float, climatology_c: float
) -> AmbientPrior:
    """Weak time-aligned prior for the ambient filter."""
    if forecast is not None and forecast.usable(now_ts):
        value = forecast.temperature_at(now_ts)
        if value is not None:
            sigma = FORECAST_SIGMA_K + FORECAST_SIGMA_GROWTH_K_PER_H * forecast.age_s(now_ts) / 3600
            return AmbientPrior(value, sigma, AmbientSource.FORECAST, forecast.fetched_ts)
    return AmbientPrior(climatology_c, CLIMATOLOGY_SIGMA_K, AmbientSource.CLIMATOLOGY)


def ambient_path(
    now_ts: float,
    times: Sequence[float],
    current_c: float,
    forecast: WeatherForecast | None,
    weather_offset_k: float,
    fallback: Callable[[float], float],
) -> list[float]:
    """Ambient at each requested epoch time, anchored on the live estimate.

    Forecast temperatures are moved into the ambient frame; time not covered
    by the forecast continues from its last value into the fallback (learned
    diurnal or climatology). The live-vs-forecast error at ``now`` decays
    over ``FORECAST_ERROR_TAU_H``. No equipment-derived trend is extrapolated.
    """
    usable = forecast if forecast is not None and forecast.usable(now_ts) else None

    def base(ts: float) -> float:
        if usable is not None:
            value = usable.temperature_at(ts)
            if value is not None:
                return value - weather_offset_k
            last = usable.last_temperature_before(ts)
            if last is not None:
                decay = math.exp(-(ts - last[0]) / (FORECAST_ERROR_TAU_H * 3600.0))
                return fallback(ts) + (last[1] - weather_offset_k - fallback(last[0])) * decay
        return fallback(ts)

    delta = current_c - base(now_ts)
    out = []
    for ts in times:
        decay = math.exp(-max(0.0, ts - now_ts) / (FORECAST_ERROR_TAU_H * 3600.0))
        out.append(base(ts) + delta * decay)
    return out


DIURNAL_COVERAGE_MAX_AGE_S = 30 * 3600.0  # every local hour seen within ~a day


@dataclass
class HourCoverage:
    """Last trusted-evidence time per local hour of day.

    A learned diurnal profile extrapolates wildly from a few hours of data;
    it may stand in for a forecast only once every hour of the day carries
    recent trusted evidence.
    """

    seen: list[float | None] = field(default_factory=lambda: [None] * 24)

    def mark(self, local_hour: float, ts: float) -> None:
        self.seen[int(local_hour) % 24] = ts

    def complete(self, now_ts: float, max_age_s: float = DIURNAL_COVERAGE_MAX_AGE_S) -> bool:
        return all(ts is not None and 0.0 <= now_ts - ts <= max_age_s for ts in self.seen)

    def to_dict(self) -> dict:
        return {"seen": list(self.seen)}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> HourCoverage:
        seen = data.get("seen")
        if not isinstance(seen, list) or len(seen) != 24:
            return cls()
        return cls([finite_float(ts, 0.0, math.inf) for ts in seen])


# --- auxiliary (unconditioned) rooms -------------------------------------------------


@dataclass(frozen=True)
class BoundaryEstimate:
    """Temperature boundary of one unconditioned room for the house mix."""

    name: str
    volume_m3: float
    temp_c: float
    sigma_k: float
    observed: bool  # a fresh report, not a model prediction
    observed_ts: float | None
    disturbed: bool  # the latest report was a transient (e.g. a warm shower)


class AuxBoundary:
    """Observed unconditioned room, predicted with uncertainty when it drops out.

    Learns ``T_aux - T_house = alpha·(A - T_house) + c`` by ridge-regularized,
    forgetting least squares (alpha ∈ [0, 1] toward a prior when outdoor and
    house co-vary). Before enough samples it holds the last observed
    contrast to the house. A room never observed contributes nothing; once
    observed it stays in the mix so other rooms' weights never jump.
    """

    def __init__(self, name: str, volume_m3: float) -> None:
        self.name = name
        self.volume_m3 = volume_m3
        self.stats = [0.0] * 6  # Σw, Σwx, Σwy, Σwx², Σwxy, Σwy²
        self.samples = 0
        self.alpha = AUX_ALPHA_PRIOR
        self.c = 0.0
        self.resid_var = AUX_RESID_VAR_PRIOR
        self.param_cov: Matrix | None = None
        self.last_obs: tuple[float, float, float] | None = None  # (ts, temp, house)
        self.last_resid = 0.0
        self.last_fit_ts: float | None = None
        self.disturbed = False

    def _predict(self, house_c: float, ambient_c: float) -> tuple[float, float]:
        x = ambient_c - house_c
        value = house_c + self.alpha * x + self.c
        var = self.resid_var
        if self.param_cov is not None:
            phi = (x, 1.0)
            var += sum(phi[i] * self.param_cov[i][j] * phi[j] for i in range(2) for j in range(2))
        return value, var

    def _residual_weight(self, x: float, y: float) -> tuple[float, float]:
        """(Clipped residual, regression weight). Transients are down-weighted."""
        if self.samples < AUX_MIN_SAMPLES:
            return 0.0, 1.0
        resid = y - (self.alpha * x + self.c)
        limit = AUX_DISTURBANCE_SIGMAS * math.sqrt(self.resid_var)
        if abs(resid) <= limit:
            return resid, 1.0
        return math.copysign(limit, resid), (limit / abs(resid)) ** 2

    def _learn(self, ts: float, x: float, y: float, weight: float) -> None:
        if self.samples >= AUX_MIN_SAMPLES:
            resid = y - (self.alpha * x + self.c)
            self.resid_var += 0.05 * weight * (resid * resid - self.resid_var)
        s = [v * AUX_FORGET for v in self.stats]
        for i, add in enumerate((1.0, x, y, x * x, x * y, y * y)):
            s[i] += weight * add
        self.stats = s
        self.samples += 1
        self.last_fit_ts = ts
        self._solve()

    def _solve(self) -> None:
        s = self.stats
        normal = [
            [s[3] + AUX_ALPHA_PRIOR_WEIGHT, s[1]],
            [s[1], s[0] + AUX_C_RIDGE],
        ]
        solved = solve_spd(normal, [s[4] + AUX_ALPHA_PRIOR_WEIGHT * AUX_ALPHA_PRIOR, s[2]])
        if solved is None:
            return
        alpha, c = solved
        if not 0.0 <= alpha <= 1.0:
            alpha = min(1.0, max(0.0, alpha))
            c = (s[2] - alpha * s[1]) / (s[0] + AUX_C_RIDGE)
        self.alpha, self.c = alpha, c
        inv = inverse_spd(normal)
        self.param_cov = None if inv is None else [[v * self.resid_var for v in row] for row in inv]

    def update(
        self,
        obs: Observation,
        house_c: float | None,
        ambient: AmbientEstimate | None,
        now_ts: float,
    ) -> BoundaryEstimate | None:
        """Observed value when fresh, else a prediction with honest uncertainty.

        A report far outside the learned contrast (a warm shower) is a local
        transient: the boundary carries the robust (clipped) value with the
        residual spread, so it cannot swing the house mix.
        """
        if obs.ok and obs.value is not None:
            ts = obs.observed_ts or now_ts
            self.disturbed = False
            value, var = obs.value, AUX_SENSOR_VAR
            if house_c is not None and ambient is not None:
                x, y = ambient.value_c - house_c, obs.value - house_c
                resid, weight = self._residual_weight(x, y)
                self.disturbed = weight < 1.0
                self.last_resid = resid
                if self.disturbed:
                    value = house_c + self.alpha * x + self.c + resid
                    var = self.resid_var + AUX_SENSOR_VAR
                if (
                    obs.new_report
                    and ambient.trusted
                    and (self.last_fit_ts is None or ts - self.last_fit_ts >= AUX_FIT_STEP_S)
                ):
                    self._learn(ts, x, y, weight)
            if house_c is not None:
                self.last_obs = (ts, value, house_c)
            return BoundaryEstimate(
                self.name, self.volume_m3, value, math.sqrt(var), True, ts, self.disturbed
            )
        if self.last_obs is None or house_c is None:
            return None
        last_ts, last_temp, last_house = self.last_obs
        age_s = max(0.0, now_ts - last_ts)
        if ambient is not None and self.samples >= AUX_MIN_SAMPLES:
            pred, var = self._predict(house_c, ambient.value_c)
            persist = math.exp(-age_s / AUX_RESID_TAU_S)
            value = pred + self.last_resid * persist
            var = var * (1.0 - persist * persist) + AUX_SENSOR_VAR * persist * persist
        else:
            # No fit yet: keep the observed contrast to the house.
            value = house_c + (last_temp - last_house)
            var = AUX_SENSOR_VAR + AUX_PERSIST_GROWTH_K2_PER_H * age_s / 3600.0
        return BoundaryEstimate(
            self.name, self.volume_m3, value, math.sqrt(var), False, last_ts, False
        )

    def to_dict(self) -> dict:
        return {
            "stats": list(self.stats),
            "samples": self.samples,
            "alpha": self.alpha,
            "c": self.c,
            "resid_var": self.resid_var,
            "last_obs": list(self.last_obs) if self.last_obs else None,
            "last_resid": self.last_resid,
            "last_fit_ts": self.last_fit_ts,
        }

    @classmethod
    def from_dict(cls, name: str, volume_m3: float, data: Mapping[str, Any]) -> AuxBoundary:
        """Validated restore; geometry comes from the current configuration."""
        boundary = cls(name, volume_m3)
        boundary._restore(data)
        return boundary

    def _restore(self, data: Mapping[str, Any]) -> None:
        stats = data.get("stats")
        samples = data.get("samples")
        alpha = finite_float(data.get("alpha"), 0.0, 1.0)
        c = finite_float(data.get("c"), -30.0, 30.0)
        resid_var = finite_float(data.get("resid_var"), 1e-6, 100.0)
        if (
            isinstance(stats, list)
            and len(stats) == 6
            and all(finite_float(v, -1e9, 1e9) is not None for v in stats)
            and isinstance(samples, int)
            and samples >= 0
            and None not in (alpha, c, resid_var)
        ):
            self.stats = [float(v) for v in stats]
            self.samples, self.alpha, self.c, self.resid_var = samples, alpha, c, resid_var
            self.last_fit_ts = finite_float(data.get("last_fit_ts"), 0.0, math.inf)
            self.last_resid = finite_float(data.get("last_resid"), -30.0, 30.0) or 0.0
            self._solve()
        last = data.get("last_obs")
        if (
            isinstance(last, list)
            and len(last) == 3
            and finite_float(last[0], 0.0, math.inf) is not None
            and all(finite_float(v, -60.0, 70.0) is not None for v in last[1:])
        ):
            self.last_obs = (float(last[0]), float(last[1]), float(last[2]))
