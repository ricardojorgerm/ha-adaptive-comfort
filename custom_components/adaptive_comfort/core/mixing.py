"""Inter-room mixing candidate from retained exchange windows, validated forward.

The passive fit's ``k_mix`` is identified only when the house is quiet,
which is exactly when indoor contrast is smallest. While another zone
conditions, ``ExchangeHistory`` keeps the off room's response to a contrast
that moves. This module asks one question of those windows, per door regime:
does ``k_mix·(T_house_other - T_in)`` predict how the room moves, out of
sample, better than no mixing and better than the current value?

Same units and boundary as ``ThermalModel.k_mix`` (1/h, volume-weighted
house-other temperature), same regressors and box as ``PassiveFit``:

    dT/dt = k_out·ΔT_out + k_mix·ΔT_house + a0 + s(t)·harmonics     [K/h]

**Levels, not rates.** Contiguous windows share their boundary reading, so
their changes telescope into the room's temperature trajectory. Regressing
that trajectory on the integrated regressors leaves only white sensor noise
(~0.03 K), where five-minute rates carry ~0.6 K/h of differenced
quantization noise and bury a 0.2 K/h mixing signal.

What makes two temperatures a weak causal claim is handled structurally:

* **Per-episode offset and drift.** Each contiguous run with one sibling,
  direction and door pair gets its own start offset and its own constant
  rate. Sensor offsets, the level of indoor gains and any steady direct
  effect of the sibling's equipment (a shared wall, a duct, the coil's throw
  through a door) are absorbed, not attributed to ``k_mix``: only the
  trajectory's curvature against the integrated contrast speaks.
* **Nuisance from the caller's prior.** ``k_out`` and the solar harmonics are
  co-estimated under the caller's prior (the regime's quiet fit when one
  exists). ``k_mix`` must be data-dominated (``K_MIX_SD_MAX``) or it is
  ``unidentified``: a bend that diurnal terms explain as well is not mixing.
* **Episode levels must agree.** The per-episode mean rates the within fit
  set aside get their own fit (same regressors, the caller's prior, plus a
  level signed toward the sibling's mode). If that between-episode ``k_mix``
  contradicts the within one (an equipment effect that ramps with the run
  bends the trajectory like rising contrast), or the signed level is
  significant (rooms drift toward the sibling's mode whatever the contrast),
  the candidate is ``confounded``. With one direction only, that level is
  indistinguishable from gains; a steady equipment effect is then still
  harmless, because the within fit never sees levels.
* **Forward-chained holdout.** Each later episode is scored by fits trained
  only on earlier episodes, against refits with ``k_mix`` pinned to zero and to
  the current value. The test episode's own offset and drift are profiled out
  (two nuisances), ``k_mix`` never sees it.

Deterministic over the retained windows and ``now``: no stored state, rows
older than ``STALE_S`` are ignored, so evidence rolling off, staleness or a
degraded holdout withdraws a proposal on the next call. Only ``improves``
can supply a prior for separate validation against later quiet intervals.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, replace
from enum import StrEnum
from typing import NamedTuple

from .exchange import ExchangeWindow
from .numeric import all_finite
from .passive_fit import (
    DEFAULT_PRIOR,
    FIT_NOISE_K_H,
    GAIN_MEAN_MAX,
    K_MIX_MIN,
    N_PARAMS,
    NOISE_CEIL_K_H,
    NOISE_FLOOR_K_H,
    PRIOR_STD,
    THETA_LOWER,
    THETA_UPPER,
    admission_problem,
    regressors,
    validate_theta,
)
from .rls import BoxRidgeSolution, NormalEquations, solve_box_ridge
from .types import MODE_HEAT

K_MIX_INDEX = 1
CONTIGUOUS_S = 1.0  # windows share their boundary reading
MIN_EPISODE_WINDOWS = 4  # offset and drift leave at least two points to bend
MIN_WINDOWS = 36  # three hours of admissible episode windows
MIN_EPISODES = 4
MIN_TEST_EPISODES = 3
MAX_TEST_EPISODES = 24  # bounds the forward-chained solves to the most recent evidence
K_MIX_SD_MAX = 0.05  # 1/h: a fifth of the prior std, so the data dominate
SKILL_MIN = 0.05  # held-out SSE reduction against a reference
EXCESS_MAX_K_H = 0.2  # level toward the sibling's mode, beyond gains
EXCESS_PRIOR_STD_K_H = 1.0
DISAGREE_MIN_H = 0.1  # between- vs within-episode k_mix
LEVEL_Z = 2.0
STALE_S = 14 * 86400.0
PIN_PRECISION = 1e8  # prior precision that holds k_mix at a reference value
MOVE_RESOLUTION_K = 0.05  # half a sensor step: smaller changes count as neither
CONTRAST_RESOLUTION_K = 0.1


class MixingStatus(StrEnum):
    STALE = "stale"
    INSUFFICIENT = "insufficient"
    UNIDENTIFIED = "unidentified"
    CONFOUNDED = "confounded"
    FAILED_HOLDOUT = "failed_holdout"
    CONSISTENT = "consistent"  # validated, but no better than the current k_mix
    IMPROVES = "improves"  # validated and beats the current k_mix out of sample


VALIDATED = frozenset({MixingStatus.CONSISTENT, MixingStatus.IMPROVES})


@dataclass(frozen=True, slots=True)
class _Episode:
    """Trajectory statistics with offset and drift profiled out, plus the
    episode's mean regressors and mean rate those nuisances absorbed."""

    direction: str
    windows: int
    stats: NormalEquations
    mean_phi: tuple[float, ...]
    mean_rate: float


@dataclass(frozen=True, slots=True)
class _Skill:
    skill: float | None
    wins: int


class _Noise(NamedTuple):
    initial: float
    floor: float
    ceil: float


# Trajectory residual (K): 0.1 K steps plus jitter. Episode mean rate (K/h).
WITHIN_NOISE = _Noise(0.05, 0.03, 1.0)
BETWEEN_NOISE = _Noise(FIT_NOISE_K_H, NOISE_FLOOR_K_H, NOISE_CEIL_K_H)


@dataclass(frozen=True, slots=True)
class _Prior:
    mean: tuple[float, ...]
    precision: tuple[float, ...]
    lower: tuple[float, ...]
    upper: tuple[float, ...]

    def pinned(self, value: float) -> _Prior:
        """The same problem with k_mix held at ``value``."""
        mean, precision = list(self.mean), list(self.precision)
        mean[K_MIX_INDEX], precision[K_MIX_INDEX] = value, PIN_PRECISION
        return replace(self, mean=tuple(mean), precision=tuple(precision))

    def directional(self) -> _Prior:
        """Plus a level signed toward the sibling's mode (K/h), centered on none."""
        return _Prior(
            (*self.mean, 0.0),
            (*self.precision, EXCESS_PRIOR_STD_K_H**-2),
            (*self.lower, -GAIN_MEAN_MAX),
            (*self.upper, GAIN_MEAN_MAX),
        )


def _sd(solution: BoxRidgeSolution, index: int) -> float:
    return math.sqrt(solution.covariance[index][index])


@dataclass(frozen=True, slots=True)
class MixingEstimate:
    status: MixingStatus
    reasons: tuple[str, ...]
    current_k_mix_h: float
    k_mix_h: float | None = None
    k_mix_sd_h: float | None = None
    skill_vs_null: float | None = None
    skill_vs_current: float | None = None
    wins_vs_null: int = 0
    wins_vs_current: int = 0
    windows: int = 0  # admissible windows inside episodes
    stale_windows: int = 0
    episodes: int = 0
    test_episodes: int = 0
    supporting_windows: int = 0  # room moved toward the sibling's temperature
    opposing_windows: int = 0  # room moved away from it
    between_k_mix_h: float | None = None
    directional_excess_k_h: float | None = None
    last_end_ts: float | None = None

    @property
    def validated(self) -> bool:
        return self.status in VALIDATED

    def supplies_prior(self, now: float) -> bool:
        """Whether this candidate may compete for promotion on quiet data."""
        return (
            self.status is MixingStatus.IMPROVES
            and self.last_end_ts is not None
            and 0 <= now - self.last_end_ts <= STALE_S
        )

    def diagnostics(self) -> dict:
        def rounded(value: float | None, digits: int = 3) -> float | None:
            return None if value is None else round(value, digits)

        return {
            "status": self.status.value,
            "reasons": list(self.reasons),
            "k_mix_h": rounded(self.k_mix_h, 4),
            "k_mix_sd_h": rounded(self.k_mix_sd_h, 4),
            "current_k_mix_h": rounded(self.current_k_mix_h, 4),
            "skill_vs_null": rounded(self.skill_vs_null),
            "skill_vs_current": rounded(self.skill_vs_current),
            "wins_vs_null": self.wins_vs_null,
            "wins_vs_current": self.wins_vs_current,
            "windows": self.windows,
            "stale_windows": self.stale_windows,
            "episodes": self.episodes,
            "test_episodes": self.test_episodes,
            "supporting_windows": self.supporting_windows,
            "opposing_windows": self.opposing_windows,
            "between_k_mix_h": rounded(self.between_k_mix_h, 4),
            "directional_excess_k_h": rounded(self.directional_excess_k_h),
            "last_end_ts": self.last_end_ts,
        }


def window_sample(window: ExchangeWindow) -> tuple[list[float], float] | None:
    """PassiveFit regressors and mean rate (K/h) of one window, or None if inadmissible."""
    hours = (window.end_ts - window.start_ts) / 3600.0
    rate = window.room_change_k / hours - window.rain_sink_k_per_h
    delta_out = window.outdoor_c - window.room_c
    delta_house = window.house_other_c - window.room_c
    phi = regressors(delta_out, delta_house, window.local_hour, window.solar_scale)
    return None if admission_problem(phi, rate) else (phi, rate)


def _detrended(values: Sequence[float], t: Sequence[float]) -> list[float]:
    """Residual of ``values`` after least squares on [1, t]."""
    n = len(t)
    t_mean, v_mean = sum(t) / n, sum(values) / n
    tt = sum((x - t_mean) ** 2 for x in t)
    slope = sum((x - t_mean) * (v - v_mean) for x, v in zip(t, values, strict=True)) / tt
    return [v - v_mean - slope * (x - t_mean) for x, v in zip(t, values, strict=True)]


def _episode(direction: str, run: Sequence[tuple[float, list[float], float]]) -> _Episode:
    """Trajectory z(t) = θ·∫φ from per-window (hours, φ, rate), offset and drift removed."""
    t: list[float] = [0.0]
    level: list[float] = [0.0]
    integral: list[list[float]] = [[0.0] * N_PARAMS]
    for hours, phi, rate in run:
        t.append(t[-1] + hours)
        level.append(level[-1] + rate * hours)
        integral.append([a + p * hours for a, p in zip(integral[-1], phi, strict=True)])
    columns = [_detrended([row[i] for row in integral], t) for i in range(N_PARAMS)]
    z = _detrended(level, t)
    stats = NormalEquations.zeros(N_PARAMS)
    for j, y in enumerate(z):
        stats.add([column[j] for column in columns], y)
    duration = t[-1]
    return _Episode(
        direction,
        len(run),
        stats,
        tuple(v / duration for v in integral[-1]),
        level[-1] / duration,
    )


def _episodes(windows: Sequence[ExchangeWindow]) -> list[_Episode]:
    """Unbroken runs of admissible windows with one sibling, direction and door pair."""
    episodes: list[_Episode] = []
    run: list[tuple[float, list[float], float]] = []
    key = None
    last_end = -math.inf

    def close() -> None:
        if len(run) >= MIN_EPISODE_WINDOWS:
            episodes.append(_episode(key[1], run))
        run.clear()

    for window in windows:
        sample = window_sample(window)
        this_key = (window.sibling_id, window.direction, window.sibling_door_open)
        if this_key != key or sample is None or window.start_ts - last_end > CONTIGUOUS_S:
            close()
            key = this_key
        last_end = window.end_ts
        if sample is not None:
            run.append(((window.end_ts - window.start_ts) / 3600.0, *sample))
    close()
    return episodes


def _pooled(episodes: Sequence[_Episode]) -> NormalEquations:
    stats = NormalEquations.zeros(N_PARAMS)
    for episode in episodes:
        stats = stats.merged(episode.stats, 1.0)
    return stats


def _fit(
    stats: NormalEquations, spent: int, noise: _Noise, prior: _Prior
) -> BoxRidgeSolution | None:
    """Box ridge MAP, re-solved once at the residual noise of the first solve.

    ``spent`` observations went to nuisances profiled out before ``stats``.
    """

    def solve(noise_var: float) -> BoxRidgeSolution | None:
        return solve_box_ridge(
            stats,
            noise_var=noise_var,
            prior_mean=prior.mean,
            prior_precision=prior.precision,
            lower=prior.lower,
            upper=prior.upper,
        )

    first = solve(noise.initial**2)
    dof = stats.count - spent - stats.n
    if first is None or dof < 1:
        return first
    return solve(min(max(stats.rss(first.theta) / dof, noise.floor**2), noise.ceil**2))


def _within(stats: NormalEquations, n_episodes: int, prior: _Prior) -> BoxRidgeSolution | None:
    """Fit to the trajectories' bends. Each episode spends its start point,
    offset and drift; a0 goes with the drift and stays at its prior."""
    return _fit(stats, 3 * n_episodes, WITHIN_NOISE, prior)


def _between(episodes: Sequence[_Episode], prior: _Prior) -> BoxRidgeSolution | None:
    """Fit to the episodes' mean rates, with a level signed toward the sibling's mode."""
    stats = NormalEquations.zeros(N_PARAMS + 1)
    for e in episodes:
        stats.add((*e.mean_phi, 1.0 if e.direction == MODE_HEAT else -1.0), e.mean_rate)
    return _fit(stats, 0, BETWEEN_NOISE, prior.directional())


def _forward_skill(episodes: Sequence[_Episode], prior: _Prior) -> tuple[_Skill, _Skill, int]:
    """Held-out skill vs k_mix = 0 and vs the current k_mix, chained forward."""
    priors = (prior, prior.pinned(K_MIX_MIN), prior.pinned(prior.mean[K_MIX_INDEX]))
    first_test = max(MIN_EPISODES - 1, len(episodes) - MAX_TEST_EPISODES)
    sse = [0.0, 0.0, 0.0]
    wins = [0, 0]
    tested = 0
    training = _pooled(episodes[:first_test])
    for k in range(first_test, len(episodes)):
        fits = [_within(training, k, p) for p in priors]
        training = training.merged(episodes[k].stats, 1.0)
        if any(fit is None for fit in fits):
            continue
        errors = [episodes[k].stats.rss(fit.theta) for fit in fits]
        tested += 1
        for i, error in enumerate(errors):
            sse[i] += error
        for i, reference in enumerate(errors[1:]):
            wins[i] += errors[0] < reference

    def skill(reference: float, won: int) -> _Skill:
        return _Skill(1.0 - sse[0] / reference if reference > 0.0 else None, won)

    return skill(sse[1], wins[0]), skill(sse[2], wins[1]), tested


def _moves(windows: Iterable[ExchangeWindow]) -> tuple[int, int]:
    """Windows where the room moved toward / away from the sibling's temperature."""
    toward = away = 0
    for w in windows:
        if abs(w.room_change_k) < MOVE_RESOLUTION_K or abs(w.contrast_k) < CONTRAST_RESOLUTION_K:
            continue
        if (w.room_change_k > 0) == (w.contrast_k > 0):
            toward += 1
        else:
            away += 1
    return toward, away


def derive_mixing(
    windows: Iterable[ExchangeWindow],
    *,
    door_open: bool,
    now: float,
    prior_theta: Sequence[float] = DEFAULT_PRIOR,
    prior_std: Sequence[float] = PRIOR_STD,
) -> MixingEstimate:
    """Candidate ``k_mix`` (1/h) for one door regime and whether it holds out of sample.

    ``prior_theta`` / ``prior_std`` are in ``PassiveFit`` theta convention;
    ``prior_theta[1]`` is the current ``k_mix`` compared against. Only windows
    ending in ``[now - STALE_S, now]`` count. Cost: one pass over at most
    ``MAX_WINDOWS`` windows, then at most ``MAX_TEST_EPISODES`` forward steps of
    three 7x7 box-ridge fits.
    """
    if len(prior_theta) != N_PARAMS or len(prior_std) != N_PARAMS:
        raise ValueError("prior must be in PassiveFit theta convention")
    if not (all_finite(prior_theta) and all_finite(prior_std) and min(prior_std) > 0.0):
        raise ValueError("prior must be finite with positive std")
    prior = _Prior(
        tuple(float(v) for v in prior_theta),
        tuple(s**-2 for s in prior_std),
        THETA_LOWER,
        THETA_UPPER,
    )
    regime = [w for w in windows if w.door_open == door_open and w.end_ts <= now]
    fresh = sorted((w for w in regime if now - w.end_ts <= STALE_S), key=lambda w: w.start_ts)
    stale = len(regime) - len(fresh)
    episodes = _episodes(fresh)
    admitted = sum(e.windows for e in episodes)
    supporting, opposing = _moves(fresh)

    if not episodes:
        status = MixingStatus.STALE if stale else MixingStatus.INSUFFICIENT
        return MixingEstimate(
            status,
            ("stale" if stale else "no_complete_episodes",),
            current_k_mix_h=prior.mean[K_MIX_INDEX],
            stale_windows=stale,
            supporting_windows=supporting,
            opposing_windows=opposing,
            last_end_ts=fresh[-1].end_ts if fresh else None,
        )

    within = _within(_pooled(episodes), len(episodes), prior)
    between = _between(episodes, prior)
    vs_null, vs_current, tested = _forward_skill(episodes, prior)
    k_mix = None if within is None else within.theta[K_MIX_INDEX]
    sd = None if within is None else _sd(within, K_MIX_INDEX)
    k_between = excess = None
    direction_driven = disagree = False
    if between is not None:
        k_between, excess = between.theta[K_MIX_INDEX], between.theta[N_PARAMS]
        direction_driven = excess > max(EXCESS_MAX_K_H, LEVEL_Z * _sd(between, N_PARAMS))
    if between is not None and within is not None:
        spread = math.hypot(sd, _sd(between, K_MIX_INDEX))
        disagree = abs(k_between - k_mix) > max(DISAGREE_MIN_H, LEVEL_Z * spread)
    majority = tested // 2 + 1

    def beats(result: _Skill) -> bool:
        return result.skill is not None and result.skill >= SKILL_MIN and result.wins >= majority

    few_windows = admitted < MIN_WINDOWS
    gates = (
        (MixingStatus.STALE, "stale", few_windows and stale > 0),
        (MixingStatus.INSUFFICIENT, "few_windows", few_windows),
        (MixingStatus.INSUFFICIENT, "few_episodes", len(episodes) < MIN_EPISODES),
        (MixingStatus.INSUFFICIENT, "few_test_episodes", tested < MIN_TEST_EPISODES),
        # Affirmative evidence against the contrast model outranks weak excitation.
        (MixingStatus.CONFOUNDED, "direction_driven", direction_driven),
        (MixingStatus.CONFOUNDED, "levels_disagree", disagree),
        (MixingStatus.UNIDENTIFIED, "solve_failed", within is None),
        (MixingStatus.UNIDENTIFIED, "weak_excitation", sd is None or sd > K_MIX_SD_MAX),
        (
            MixingStatus.UNIDENTIFIED,
            "implausible_fit",
            within is not None and validate_theta(within.theta) is not None,
        ),
        (MixingStatus.FAILED_HOLDOUT, "no_mixing", k_mix is None or k_mix <= K_MIX_MIN),
        (MixingStatus.FAILED_HOLDOUT, "no_skill_vs_null", not beats(vs_null)),
    )
    failed = [(status, reason) for status, reason, bad in gates if bad]
    if failed:
        status = failed[0][0]
    elif beats(vs_current):
        status = MixingStatus.IMPROVES
    else:
        status = MixingStatus.CONSISTENT
    return MixingEstimate(
        status,
        tuple(reason for _, reason in failed),
        current_k_mix_h=prior.mean[K_MIX_INDEX],
        k_mix_h=k_mix,
        k_mix_sd_h=sd,
        skill_vs_null=vs_null.skill,
        skill_vs_current=vs_current.skill,
        wins_vs_null=vs_null.wins,
        wins_vs_current=vs_current.wins,
        windows=admitted,
        stale_windows=stale,
        episodes=len(episodes),
        test_episodes=tested,
        supporting_windows=supporting,
        opposing_windows=opposing,
        between_k_mix_h=k_between,
        directional_excess_k_h=excess,
        last_end_ts=fresh[-1].end_ts if fresh else None,
    )
