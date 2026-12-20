"""Passive (no-AC) 1R1C parameters: qualified, regularized, held-out promoted.

    dT/dt = k_out*(T_out - T_in) + k_mix*(T_house - T_in) + q(t)      [K/h]
    q(t)  = a0 + s(t)*(a1*cos wt + b1*sin wt + a2*cos 2wt + b2*sin 2wt)

``PassiveFit`` holds three generations of exponentially forgotten
sufficient statistics:

* **committed** - the statistics the published parameters are solved from;
* **candidate** - committed merged with the previous block, solved and
  physically validated, waiting to be scored;
* **pending** - the block being collected now. Each sample is first scored
  (prequentially) by the committed and candidate parameters, then staged.

When a block closes the candidate is promoted only if it did not materially
worsen the held-out error on that block. A rejected candidate, an
ill-conditioned or nonfinite solve, or a physically implausible solution
leaves committed statistics, parameters and covariance untouched.

A validated sibling estimate can centre the mixing prior of a second
candidate on exactly the same quiet statistics. It must outperform both
the ordinary candidate and the incumbent on the following quiet block.
No sibling measurement is ever added to those statistics.

Corrected shutdown observations can centre another alternative using
separate, time-weighted statistics. Its predictions must win on at least
two later shutdowns and across the validation block. Only uncorrected
observations contribute to reliability, covariance and maturity.

Estimation is one jointly box-constrained ridge (MAP) problem: the prior
regularizes weakly excited directions (k_mix in a solo zone, harmonics
collinear with the outdoor swing) and the bounds act jointly through the
active set - never per-coordinate clipping after an unconstrained step,
which is what diverged before (plan S7).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from enum import StrEnum
from typing import Any

from .numeric import all_finite, finite_float
from .persisted import bump, counts, decode
from .rls import BoxRidgeSolution, NormalEquations, solve_box_ridge
from .stats import DecayingMoments
from .tail_decay import MAX_RECORD_S, RATE_TOL_K_H, Residual
from .thermal_intervals import ZoneInterval

# -- parameters --------------------------------------------------------------------
# theta = (k_out, k_mix, a0, a1, b1, a2, b2): exchange in 1/h, gains in K/h.
N_PARAMS = 7
N_PARAMS_LEGACY = 6  # schema-1 fits without k_mix
OMEGA = 2.0 * math.pi / 24.0  # rad per hour of local time
K_MIN, K_MAX = 0.02, 3.0
K_MIX_MIN, K_MIX_MAX = 0.0, 2.0
GAIN_MEAN_MAX = 3.0  # |a0|
GAIN_MEAN_INDEX = 2
GAIN_HARMONIC_MAX = 2.0  # |a1|, |b1|, |a2|, |b2|
THETA_LOWER = (K_MIN, K_MIX_MIN, -GAIN_MEAN_MAX, *(-GAIN_HARMONIC_MAX,) * 4)
THETA_UPPER = (K_MAX, K_MIX_MAX, GAIN_MEAN_MAX, *(GAIN_HARMONIC_MAX,) * 4)
THETA_NAMES = ("k_out_h", "k_mix_h", "a0", "a1", "b1", "a2", "b2")
DEFAULT_PRIOR = (0.2, 0.15, 0.0, 0.0, 0.0, 0.0, 0.0)
# Prior std: about a day of excited data dominates it; unexcited directions stay put.
# a0 rides a constant regressor that every sample excites, so its prior is only
# the physical box: a tighter one would act as a standing observation of zero
# gain that outweighs the drifting evidence below and biases a0 (and, through
# their collinearity, k_out). Harmonics keep a real prior for dark seasons.
PRIOR_STD = (0.25, 0.25, GAIN_MEAN_MAX, 0.5, 0.5, 0.5, 0.5)
PRIOR_PRECISION = tuple(1.0 / (s * s) for s in PRIOR_STD)
PRIOR_DEFAULT = "default"
PRIOR_CONFIGURED = "configured"
PRIOR_LEGACY = "legacy_fit"  # validated pre-qualification fit, used as prior centre only
# Effective exchange boost while configured vent fans are running.
OUTDOOR_FAN_K_OUT_MULT = 2.5
INDOOR_FAN_K_MIX_MULT = 2.0

# -- admission & physical validation ------------------------------------------------------
# A fit may not predict faster passive drift than it is allowed to learn from.
RATE_ADMIT_MAX_K_H = 8.0
DELTA_OUT_ADMIT_K = 40.0
DELTA_HOUSE_ADMIT_K = 15.0
GAIN_PLAUSIBLE_MAX_K_H = 3.0
GAIN_GRID = 96  # 15 min resolution for the extreme of q(t)
# Validation box: the support seen in training widened by a margin, never
# smaller than a moderate reference day nor larger than a severe one.
ENVELOPE_MIN_OUT_K = 10.0
ENVELOPE_MIN_HOUSE_K = 3.0
ENVELOPE_MARGIN = 0.25
ENVELOPE_CAP_OUT_K = 25.0
ENVELOPE_CAP_HOUSE_K = 8.0
CONDITION_MAX = 1e10

# -- estimation pipeline --------------------------------------------------------------
FIT_NOISE_K_H = 0.5  # initial 5 min increment noise (0.1 K sensor resolution)
NOISE_FLOOR_K_H = 0.1
NOISE_CEIL_K_H = 3.0
PASSIVE_FORGET = 0.9995  # per sample: ~2000 samples (about a week of quiet) of memory
BLOCK_SAMPLES = 12  # one hour of qualified 5 min intervals per checkpoint
HOLDOUT_REL_TOL = 0.10
HOLDOUT_ABS_TOL = 0.02  # (K/h)^2
HUBER_Z = 2.0
EPISODE_GAP_S = 450.0  # quiet samples further apart start a new independent episode
MATURE_WEIGHT = 300.0
MATURE_DAYS = 4
DAYS_TRACKED = 60
RELIABILITY_MIN_BLOCKS = 3
RELIABILITY_ALPHA = 0.2
SKILL_TARGET = 0.1
CALIBRATION_MAX = 4.0  # mean z^2 of held-out residuals
BIAS_REVOKE_K_H = 0.3  # twice the 0.15 K/h shadow-release bias target
# Gains drift (occupancy, appliances, season); the envelope does not. Random
# walk variances in (K/h)^2 per hour of elapsed time for a0 and each solar
# harmonic: about 0.2 and 0.05 K/h per sqrt(day) (~1 K/h of a0 over a month).
# Without it a gain step is explained for weeks by bending k_out against the
# old regime's statistics; k_out-a0 collinearity still slows it to days.
GAIN_DRIFT_VAR_PER_H = (0.0, 0.0, 0.2**2 / 24.0, *(0.05**2 / 24.0,) * 4)
DRIFT_MAX_H = 24.0 * 30.0
# Separate shutdowns must support a response proposal and independently
# confirm it. A systematic offset from raw observations suspends proposals.
MIN_RESPONSE_CYCLES = 2
SETTLING_BIAS_K_H = 0.15
SETTLING_CHECK_MIN = 12  # samples of each kind before the offset is judged
SETTLING_CHECK_HALF_LIFE_S = 7 * 86400.0
SETTLING_CHECK_Z = 2.0


def regressors(
    delta_out_in: float,
    delta_house_in: float,
    local_hour: float,
    solar_scale: float = 1.0,
) -> list[float]:
    """k_out, k_mix, a0, then clear-sky harmonics times contemporaneous clearness."""
    scale = min(max(float(solar_scale), 0.0), 1.0)
    wt = OMEGA * local_hour
    return [
        delta_out_in,
        delta_house_in,
        1.0,
        scale * math.cos(wt),
        scale * math.sin(wt),
        scale * math.cos(2 * wt),
        scale * math.sin(2 * wt),
    ]


def harmonic(theta: Sequence[float], local_hour: float) -> float:
    """Clear-sky diurnal part of q(t) (K/h)."""
    wt = OMEGA * local_hour
    return (
        theta[3] * math.cos(wt)
        + theta[4] * math.sin(wt)
        + theta[5] * math.cos(2 * wt)
        + theta[6] * math.sin(2 * wt)
    )


def passive_sample(interval: ZoneInterval) -> tuple[list[float], float]:
    """Regressors and target (K/h) of one synchronized interval."""
    delta_out = interval.t_out_mean - interval.t_in_mean
    if interval.outdoor_exhaust_on:
        delta_out *= OUTDOOR_FAN_K_OUT_MULT
    delta_house = 0.0
    if interval.t_house_mean is not None:
        delta_house = interval.t_house_mean - interval.t_in_mean
        if interval.indoor_fans_on:
            delta_house *= INDOOR_FAN_K_MIX_MULT
    phi = regressors(delta_out, delta_house, interval.local_hour_mid, interval.solar_scale)
    return phi, interval.rate_k_per_h - interval.rain_sink_k_per_h


def admission_problem(phi: Sequence[float], y: float) -> str | None:
    """Common bounds for synchronized quiet and sibling regressors."""
    if not (all_finite(phi) and math.isfinite(y)):
        return "nonfinite"
    if abs(y) > RATE_ADMIT_MAX_K_H:
        return "rate_limit"
    if abs(phi[0]) > DELTA_OUT_ADMIT_K or abs(phi[1]) > DELTA_HOUSE_ADMIT_K:
        return "regressor_range"
    return None


@dataclass(frozen=True, slots=True)
class Envelope:
    """Largest |regressor| seen for the outdoor and house legs (K)."""

    out_k: float = 0.0
    house_k: float = 0.0

    def including(self, phi: Sequence[float]) -> Envelope:
        return Envelope(max(self.out_k, abs(phi[0])), max(self.house_k, abs(phi[1])))

    def union(self, other: Envelope) -> Envelope:
        return Envelope(max(self.out_k, other.out_k), max(self.house_k, other.house_k))

    def validation_box(self) -> tuple[float, float]:
        def widen(seen: float, floor: float, cap: float) -> float:
            return min(cap, max(floor, seen * (1.0 + ENVELOPE_MARGIN)))

        return (
            widen(self.out_k, ENVELOPE_MIN_OUT_K, ENVELOPE_CAP_OUT_K),
            widen(self.house_k, ENVELOPE_MIN_HOUSE_K, ENVELOPE_CAP_HOUSE_K),
        )


def max_gain_k_per_h(theta: Sequence[float]) -> float:
    """max |q(t)| over the day for any clearness in [0, 1] (q is linear in clearness)."""
    a0 = theta[GAIN_MEAN_INDEX]
    worst = abs(a0)
    for i in range(GAIN_GRID):
        worst = max(worst, abs(a0 + harmonic(theta, 24.0 * i / GAIN_GRID)))
    return worst


def validate_theta(theta: Sequence[float], envelope: Envelope | None = None) -> str | None:
    """Why a parameter vector is physically unusable, or None.

    Finiteness, the joint box, the gain extreme, and the largest passive rate
    it predicts anywhere in the (widened) support envelope.
    """
    if len(theta) != N_PARAMS or not all_finite(theta):
        return "nonfinite"
    for value, low, high in zip(theta, THETA_LOWER, THETA_UPPER, strict=True):
        if not low - 1e-9 <= value <= high + 1e-9:
            return "out_of_bounds"
    gain = max_gain_k_per_h(theta)
    if gain > GAIN_PLAUSIBLE_MAX_K_H:
        return "gain_implausible"
    out_k, house_k = (envelope or Envelope()).validation_box()
    if gain + theta[0] * out_k + theta[1] * house_k > RATE_ADMIT_MAX_K_H:
        return "rate_implausible"
    return None


def _solution_problem(solution: BoxRidgeSolution | None, envelope: Envelope) -> str | None:
    if solution is None:
        return "solve_failed"
    if solution.condition > CONDITION_MAX:
        return "ill_conditioned"
    return validate_theta(solution.theta, envelope)


def _residual_variance(stats: NormalEquations, theta: Sequence[float]) -> float:
    dof = stats.weight - N_PARAMS
    if dof < 1.0:
        return FIT_NOISE_K_H**2
    return min(max(stats.rss(theta) / dof, NOISE_FLOOR_K_H**2), NOISE_CEIL_K_H**2)


@dataclass(frozen=True, slots=True)
class Support:
    """Independent evidence behind a block: quiet episodes, local days, recency."""

    episodes: int = 0
    days: tuple[int, ...] = ()
    last_ts: float | None = None

    def observed(self, interval: ZoneInterval, new_episode: bool) -> Support:
        days = self.days if interval.day in self.days else (*self.days, interval.day)
        return Support(self.episodes + int(new_episode), days[-DAYS_TRACKED:], interval.end_ts)

    def merged(self, newer: Support) -> Support:
        days = tuple(sorted(set(self.days) | set(newer.days)))[-DAYS_TRACKED:]
        last = max((t for t in (self.last_ts, newer.last_ts) if t is not None), default=None)
        return Support(self.episodes + newer.episodes, days, last)


@dataclass
class _Block:
    stats: NormalEquations
    envelope: Envelope = Envelope()
    support: Support = Support()

    @classmethod
    def empty(cls) -> _Block:
        return cls(NormalEquations.zeros(N_PARAMS))

    def merged(self, newer: _Block, forget: float) -> _Block:
        return _Block(
            self.stats.merged(newer.stats, forget),
            self.envelope.union(newer.envelope),
            self.support.merged(newer.support),
        )

    def to_dict(self) -> dict:
        return {
            "stats": self.stats.to_dict(),
            "envelope": [self.envelope.out_k, self.envelope.house_k],
            "episodes": self.support.episodes,
            "days": list(self.support.days),
            "last_ts": self.support.last_ts,
        }

    @classmethod
    def from_dict(cls, data: dict) -> _Block:
        out_k, house_k = (float(v) for v in data["envelope"])
        last = data.get("last_ts")
        episodes = int(data["episodes"])
        block = cls(
            NormalEquations.from_dict(data["stats"], N_PARAMS),
            Envelope(out_k, house_k),
            Support(
                episodes,
                tuple(int(d) for d in data["days"])[-DAYS_TRACKED:],
                None if last is None else float(last),
            ),
        )
        finite = all_finite([out_k, house_k]) and (last is None or math.isfinite(float(last)))
        if not finite or out_k < 0 or house_k < 0 or episodes < 0:
            raise ValueError("invalid block support")
        return block


@dataclass
class _Candidate:
    block: _Block
    solution: BoxRidgeSolution
    noise_var: float
    solve_noise_var: float
    mixing_prior: float | None = None
    response_prior: tuple[float, ...] | None = None

    def residual(
        self, phi: Sequence[float], y: float, extra_var: float = 0.0
    ) -> tuple[float, float]:
        return y - self.solution.predict(phi), (
            self.noise_var + self.solution.variance(phi) + extra_var
        )


@dataclass(frozen=True, slots=True)
class HoldoutSummary:
    mse: float
    mse_zero: float  # error of predicting zero drift
    bias: float
    calibration: float  # mean z^2 against the model's own predictive variance


@dataclass
class _Holdout:
    """Prequential scores of the block being collected: committed, ordinary, mixing and response."""

    weight: float = 0.0
    sse: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0, 0.0])
    err: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0, 0.0])
    z2: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0, 0.0])
    sse_zero: float = 0.0
    samples: int = 0
    last_cycle: float | None = None
    # Weighted squared error per measured shutdown, in the same order as sse.
    cycle_errors: list[list[float]] = field(default_factory=list)

    def response_wins(self) -> int:
        return sum(row[3] < min(row[0], row[1]) for row in self.cycle_errors)

    def add(
        self,
        w: float,
        y: float,
        scored: Sequence[tuple[float, float] | None],
        quiet_ts: float | None,
    ) -> None:
        self.samples += 1
        if quiet_ts is not None and (self.last_cycle is None or quiet_ts > self.last_cycle):
            self.cycle_errors.append([0.0] * 4)
            self.last_cycle = quiet_ts
        self.weight += w
        self.sse_zero += w * y * y
        for i, pair in enumerate(scored):
            if pair is None:
                continue
            e, var = pair
            self.sse[i] += w * e * e
            if quiet_ts is not None and quiet_ts == self.last_cycle:
                self.cycle_errors[-1][i] += w * e * e
            self.err[i] += w * e
            self.z2[i] += w * e * e / var

    def summary(self, index: int) -> HoldoutSummary:
        w = self.weight
        return HoldoutSummary(
            self.sse[index] / w, self.sse_zero / w, self.err[index] / w, self.z2[index] / w
        )

    def to_dict(self) -> dict:
        return {
            "weight": self.weight,
            # Keep the original pairs readable on downgrade.
            "sse": self.sse[:2],
            "err": self.err[:2],
            "z2": self.z2[:2],
            "mixing": [self.sse[2], self.err[2], self.z2[2]],
            "sse_zero": self.sse_zero,
            "response": [self.sse[3], self.err[3], self.z2[3]],
            "samples": self.samples,
            "cycle_errors": [row.copy() for row in self.cycle_errors],
            "last_cycle": self.last_cycle,
        }

    @classmethod
    def from_dict(cls, data: dict) -> _Holdout:
        out = cls(
            float(data["weight"]),
            [float(v) for v in data["sse"]],
            [float(v) for v in data["err"]],
            [float(v) for v in data["z2"]],
            float(data["sse_zero"]),
        )
        for scores, extra in zip(
            (out.sse, out.err, out.z2), data.get("mixing", (0, 0, 0)), strict=True
        ):
            if len(scores) != 2:
                raise ValueError("invalid holdout")
            scores.extend((float(extra), 0.0))
        for scores, extra in zip(
            (out.sse, out.err, out.z2), data.get("response", (0, 0, 0)), strict=True
        ):
            scores[3] = float(extra)
        out.samples = int(data.get("samples", 0))
        out.cycle_errors = [[float(v) for v in row] for row in data.get("cycle_errors", ())]
        out.last_cycle = finite_float(data.get("last_cycle"))
        if (
            not len(out.cycle_errors) <= out.samples < BLOCK_SAMPLES
            or bool(out.cycle_errors) != (out.last_cycle is not None)
            or any(len(row) != 4 or not all_finite(row) or min(row) < 0 for row in out.cycle_errors)
        ):
            raise ValueError("invalid holdout support")
        values = [out.weight, out.sse_zero, *out.sse, *out.err, *out.z2]
        if not all_finite(values) or min(out.weight, out.sse_zero, *out.sse, *out.z2) < 0:
            raise ValueError("invalid holdout")
        return out


class Withheld(StrEnum):
    """Why held-out evidence does not (yet) support predictive authority."""

    UNVALIDATED = "unvalidated"  # fewer than RELIABILITY_MIN_BLOCKS scored blocks
    CALIBRATION = "calibration"  # residuals far beyond the model's own uncertainty
    BIAS = "bias"
    NO_SKILL = "no_skill"  # no better than assuming zero drift


@dataclass
class Reliability:
    """EWMA over held-out blocks of whichever learned model was committed at the time."""

    blocks: int = 0
    mse: float = 0.0
    mse_zero: float = 0.0
    bias: float = 0.0
    calibration: float = 0.0

    def add(self, summary: HoldoutSummary) -> None:
        values = (summary.mse, summary.mse_zero, summary.bias, summary.calibration)
        if self.blocks == 0:
            self.mse, self.mse_zero, self.bias, self.calibration = values
        else:
            a = RELIABILITY_ALPHA
            self.mse += a * (summary.mse - self.mse)
            self.mse_zero += a * (summary.mse_zero - self.mse_zero)
            self.bias += a * (summary.bias - self.bias)
            self.calibration += a * (summary.calibration - self.calibration)
        self.blocks += 1

    @property
    def skill(self) -> float | None:
        if self.blocks == 0 or self.mse_zero <= 0.0:
            return None
        return 1.0 - self.mse / self.mse_zero

    @property
    def revoked(self) -> Withheld | None:
        """Abnormal held-out residuals: the fit must not be relied on at all."""
        if self.blocks < RELIABILITY_MIN_BLOCKS:
            return None
        if self.calibration > CALIBRATION_MAX:
            return Withheld.CALIBRATION
        if abs(self.bias) > BIAS_REVOKE_K_H:
            return Withheld.BIAS
        return None

    def assess(self) -> tuple[float, Withheld | None]:
        if self.blocks < RELIABILITY_MIN_BLOCKS:
            return 0.0, Withheld.UNVALIDATED
        revoked = self.revoked
        if revoked is not None:
            return 0.0, revoked
        skill = self.skill
        if skill is None or skill <= 0.0:
            return 0.0, Withheld.NO_SKILL
        return min(1.0, skill / SKILL_TARGET), None

    def to_dict(self) -> dict:
        return {
            "blocks": self.blocks,
            "mse": self.mse,
            "mse_zero": self.mse_zero,
            "bias": self.bias,
            "calibration": self.calibration,
        }

    @classmethod
    def from_dict(cls, data: dict) -> Reliability:
        out = cls(
            int(data["blocks"]),
            float(data["mse"]),
            float(data["mse_zero"]),
            float(data["bias"]),
            float(data["calibration"]),
        )
        values = [out.mse, out.mse_zero, out.bias, out.calibration]
        if out.blocks < 0 or not all_finite(values) or min(out.mse, out.mse_zero) < 0:
            raise ValueError("invalid reliability")
        return out


@dataclass(frozen=True, slots=True)
class Quarantine:
    """A fit withheld from use, kept for audit."""

    reason: str
    source: str  # "restore" | "legacy"
    theta: tuple[float, ...] | None = None

    def to_dict(self) -> dict:
        return {
            "reason": self.reason,
            "source": self.source,
            "theta": None if self.theta is None else list(self.theta),
        }

    @classmethod
    def from_dict(cls, data: dict) -> Quarantine:
        theta = data.get("theta")
        return cls(
            str(data["reason"]),
            str(data["source"]),
            None if theta is None else tuple(float(v) for v in theta),
        )


@dataclass
class SettlingCheck:
    """Innovations of early (``settling``) and later (``settled``) quiet intervals."""

    settled: DecayingMoments = field(default_factory=DecayingMoments)
    settling: DecayingMoments = field(default_factory=DecayingMoments)

    def add(self, settling: bool, ts: float, innovation: float, weight: float) -> None:
        moments = self.settling if settling else self.settled
        moments.decay_to(ts, SETTLING_CHECK_HALF_LIFE_S)
        moments.add(innovation, weight)

    def offset(self) -> float | None:
        """Mean settling minus settled innovation (K/h), once both are supported."""
        a, b = self.settling, self.settled
        if min(a.count, b.count) < SETTLING_CHECK_MIN:
            return None
        return a.mean - b.mean

    def biased(self) -> bool:
        offset = self.offset()
        if offset is None:
            return False
        a, b = self.settling, self.settled
        var_a, var_b = a.variance or 0.0, b.variance or 0.0
        se = math.sqrt(var_a / max(a.weight, 1.0) + var_b / max(b.weight, 1.0))
        return abs(offset) > max(SETTLING_BIAS_K_H, SETTLING_CHECK_Z * se)

    def to_dict(self) -> dict:
        return {"settled": self.settled.to_dict(), "settling": self.settling.to_dict()}

    @classmethod
    def from_dict(cls, data: dict) -> SettlingCheck:
        return cls(
            DecayingMoments.from_dict(data["settled"]),
            DecayingMoments.from_dict(data["settling"]),
        )


@dataclass(frozen=True, slots=True)
class PassiveUpdate:
    accepted: bool
    reason: str | None = None
    innovation_k_per_h: float | None = None  # against the committed parameters
    weight: float = 0.0  # robust (Huber) weight the sample entered with
    block_closed: bool = False
    fit_rejection: str | None = None  # an admitted interval can still end a failed check
    proposal_only: bool = False  # a corrected interval: informs only a proposal


def _response_prior(raw: Any) -> tuple[float, ...] | None:
    if not isinstance(raw, (tuple, list)) or len(raw) != N_PARAMS:
        return None
    prior = tuple(finite_float(v) for v in raw)
    return prior if None not in prior and validate_theta(prior) is None else None


class PassiveFit:
    """One door regime's passive parameters: committed, candidate, pending."""

    def __init__(
        self, prior_mean: Sequence[float] = DEFAULT_PRIOR, prior_source: str = PRIOR_DEFAULT
    ) -> None:
        prior = tuple(float(v) for v in prior_mean)
        problem = validate_theta(prior)
        if problem is not None:
            raise ValueError(f"invalid passive prior: {problem}")
        self.prior_mean = prior
        self.prior_source = prior_source
        self.noise_var = FIT_NOISE_K_H**2
        self.solve_noise_var = self.noise_var
        self.committed = _Block.empty()
        solution = self._solve(self.committed.stats, self.noise_var)
        if solution is None:  # the diagonal prior Hessian is always SPD
            raise ValueError("prior-only solve failed")
        self.solution = solution
        self.candidate: _Candidate | None = None
        self.mixing_candidate: _Candidate | None = None
        self.committed_mixing_prior: float | None = None
        self.response = _Block.empty()
        self.response_cycle: float | None = None
        self.response_candidate: _Candidate | None = None
        self.committed_response_prior: tuple[float, ...] | None = None
        self.pending = _Block.empty()
        self.holdout = _Holdout()
        self.reliability = Reliability()
        self.rejections: dict[str, int] = {}
        self.quarantine: Quarantine | None = None
        self.settling_check = SettlingCheck()
        self._last_end_ts: float | None = None

    # -- read side ----------------------------------------------------------------

    @property
    def samples(self) -> int:
        return self.committed.stats.count

    @property
    def last_accepted_ts(self) -> float | None:
        return self._last_end_ts

    @property
    def validation_progress(self) -> float:
        """Fraction of the evidence needed to make the first reliability assessment.

        The first block must produce a candidate. Subsequent blocks only
        count when the learner actually scores a committed fit. Completion
        says nothing about the result of the assessment.
        """
        initial = int(self.candidate is not None or self.samples > 0)
        blocks = initial + self.reliability.blocks + self.holdout.samples / BLOCK_SAMPLES
        return min(1.0, blocks / (1 + RELIABILITY_MIN_BLOCKS))

    @property
    def theta(self) -> tuple[float, ...]:
        return self.solution.theta

    def predict(self, phi: Sequence[float]) -> float:
        return self.solution.predict(phi)

    def predictive_variance(self, phi: Sequence[float]) -> float:
        """Interval noise plus parameter uncertainty along ``phi`` ((K/h)^2)."""
        return self.noise_var + self.solution.variance(phi)

    def identification(self) -> float:
        """Fraction of the prior k_out variance the data has removed."""
        prior_var = 1.0 / PRIOR_PRECISION[0]
        return min(1.0, max(0.0, 1.0 - self.solution.covariance[0][0] / prior_var))

    def support_maturity(self) -> float:
        weight = min(1.0, self.committed.stats.weight / MATURE_WEIGHT)
        return weight * min(1.0, len(self.committed.support.days) / MATURE_DAYS)

    def maturity(self) -> float:
        return self.support_maturity() * self.identification()

    def confidence(self) -> float:
        """Maturity times held-out reliability: trust for forecasting."""
        if self.samples == 0:
            return 0.0
        reliability, _ = self.reliability.assess()
        return self.maturity() * reliability

    @property
    def stage(self) -> str:
        if self.samples == 0:
            return "quarantined" if self.quarantine is not None else "prior"
        return "fitted" if self.support_maturity() >= 1.0 else "blending"

    def delivery_basis_problem(self) -> str | None:
        """Why this fit cannot be subtracted to isolate AC delivery (trust for delivery)."""
        if self.samples == 0:
            return "passive_unlearned"
        _, withheld = self.reliability.assess()
        return None if withheld is None else f"passive_{withheld.value}"

    # -- learning ------------------------------------------------------------------

    def _solve(
        self,
        stats: NormalEquations,
        noise_var: float,
        mixing_prior: float | None = None,
        response_prior: tuple[float, ...] | None = None,
    ) -> BoxRidgeSolution | None:
        prior = response_prior or self.prior_mean
        if mixing_prior is not None:
            prior = (prior[0], mixing_prior, *prior[2:])
        return solve_box_ridge(
            stats,
            noise_var=noise_var,
            prior_mean=prior,
            prior_precision=PRIOR_PRECISION,
            lower=THETA_LOWER,
            upper=THETA_UPPER,
        )

    def observe(
        self,
        interval: ZoneInterval,
        *,
        mixing_prior: float | None = None,
        residual: Residual | None = None,
        quiet_ts: float | None = None,
        raw_bound_k_per_h: float = 0.0,
    ) -> PassiveUpdate:
        """Admit one qualified passive interval: score it held-out, then stage it.

        ``residual``: a settling interval's fitted leftover from the last run.
        Corrected intervals only inform the prior of an alternative candidate.
        Raw intervals from a measured shutdown share one ``quiet_ts``.
        """
        problem = interval.measurement_problem()
        if problem is not None:
            bump(self.rejections, problem)
            return PassiveUpdate(False, problem)
        if not 0 <= raw_bound_k_per_h <= RATE_TOL_K_H:
            bump(self.rejections, "residual_uncertain")
            return PassiveUpdate(False, "residual_uncertain")
        phi, y = passive_sample(interval)
        extra_var = 0.0
        if residual is not None:
            if not 0 <= residual.age_s <= MAX_RECORD_S:
                bump(self.rejections, "invalid_age")
                return PassiveUpdate(False, "invalid_age")
            y -= residual.rate_k_per_h
            extra_var = residual.variance
        problem = admission_problem(phi, y) or (
            None if math.isfinite(extra_var) and extra_var >= 0.0 else "nonfinite"
        )
        if problem is not None:
            bump(self.rejections, problem)
            return PassiveUpdate(False, problem)
        e = y - self.predict(phi)
        var = self.predictive_variance(phi) + extra_var
        # Huber weight: a burst (shower, open window) is down-weighted, never
        # refused outright - hard rejection could lock out a genuine change.
        # Use the fit's predictive uncertainty. A burst can raise held-out
        # MSE for hours and would otherwise give itself full weight in the
        # next block. Persistent shifts still release a0 in _close_block.
        z = abs(e) / math.sqrt(var)
        w = 1.0 if z <= HUBER_Z else HUBER_Z / z
        settling = residual is not None
        self.settling_check.add(settling, interval.end_ts, e, w)
        if settling and self.settling_check.biased():
            bump(self.rejections, "settling_biased")
            # Only a proposal is withheld; raw learning is unaffected.
            return PassiveUpdate(False, "settling_biased", e, proposal_only=True)
        # Longer records tend to narrow the bound. Discount uncertain
        # measurements by their worst-case squared bias, without changing
        # the raw target or inflating the forecast's calibration variance.
        w *= self.noise_var / (self.noise_var + extra_var + raw_bound_k_per_h**2)
        if residual is not None:
            # One fitted curve supplies correlated residuals. Integrate their
            # weights over time so even a full record has at most one vote.
            cycle = interval.start_ts - residual.age_s
            block = self.response
            w *= interval.dt_h * 3600.0 / MAX_RECORD_S
            block.stats.add(phi, y, w, PASSIVE_FORGET)
            block.envelope = block.envelope.including(phi)
            block.support = block.support.observed(interval, cycle != self.response_cycle)
            self.response_cycle = cycle
            return PassiveUpdate(True, None, e, w, proposal_only=True)

        # A block may close part-way through a shutdown. Keep the remaining
        # raw observations for training, but never score a candidate against
        # the same curve that trained it, even across a checkpoint.
        cutoff = self.candidate.block.support.last_ts if self.candidate else None
        if quiet_ts is None or cutoff is None or quiet_ts > cutoff:
            scores = tuple(
                c.residual(phi, y) if c else None
                for c in (self.candidate, self.mixing_candidate, self.response_candidate)
            )
            self.holdout.add(w, y, ((e, var), *scores), quiet_ts)
        new_episode = self._last_end_ts is None or (
            interval.start_ts - self._last_end_ts > EPISODE_GAP_S
        )
        self._last_end_ts = interval.end_ts
        self.pending.stats.add(phi, y, w, PASSIVE_FORGET)
        self.pending.envelope = self.pending.envelope.including(phi)
        self.pending.support = self.pending.support.observed(interval, new_episode)
        closed = self.holdout.samples >= BLOCK_SAMPLES
        rejection = None
        if closed:
            before = self.rejections.copy()
            self._close_block(finite_float(mixing_prior, K_MIX_MIN, K_MIX_MAX))
            rejection = next((k for k, n in self.rejections.items() if n > before.get(k, 0)), None)
        return PassiveUpdate(True, None, e, w, closed, rejection)

    def _candidate(
        self,
        block: _Block,
        solve_var: float,
        mixing_prior: float | None = None,
        response_prior: tuple[float, ...] | None = None,
    ) -> _Candidate | None:
        solution = self._solve(block.stats, solve_var, mixing_prior, response_prior)
        problem = _solution_problem(solution, block.envelope)
        if solution is None or problem is not None:
            bump(self.rejections, problem or "solve_failed")
            return None
        noise = _residual_variance(block.stats, solution.theta)
        return _Candidate(block, solution, noise, solve_var, mixing_prior, response_prior)

    def _stage_mixing(self, prior: float | None) -> None:
        # Change only the prior centre, never its precision or the observations.
        self.mixing_candidate = None
        if self.candidate is not None and prior is not None:
            self.mixing_candidate = self._candidate(
                self.candidate.block, self.candidate.solve_noise_var, prior
            )

    def _stage_response(self) -> None:
        """Freeze a prior centre only. Its precision and all fit statistics stay raw."""
        self.response_candidate = None
        if (
            self.candidate is None
            or self.response.support.episodes < MIN_RESPONSE_CYCLES
            or self.settling_check.biased()
        ):
            return
        proposal = self._solve(self.response.stats, FIT_NOISE_K_H**2)
        if proposal is not None and _solution_problem(proposal, self.response.envelope) is None:
            self.response_candidate = self._candidate(
                self.candidate.block, self.candidate.solve_noise_var, response_prior=proposal.theta
            )

    def _promote(self, mixing_prior: float | None) -> HoldoutSummary:
        scored = self.holdout.summary(0)
        candidate = self.candidate
        if candidate is None:
            return scored
        challenger = self.holdout.summary(1)
        # Withdraw a stale proposal. A new estimate never gets credit for
        # this block: only the frozen alternative was scored on it.
        if self.mixing_candidate is not None and mixing_prior is not None:
            mixed = self.holdout.summary(2)
            if mixed.mse < min(scored.mse, challenger.mse) * (1.0 - SKILL_TARGET):
                candidate, challenger = self.mixing_candidate, mixed
        if (
            self.response_candidate is not None
            and self.holdout.response_wins() >= MIN_RESPONSE_CYCLES
            and not self.settling_check.biased()
        ):
            response = self.holdout.summary(3)
            if response.mse < min(scored.mse, challenger.mse) * (1.0 - SKILL_TARGET):
                candidate, challenger = self.response_candidate, response
        if challenger.mse > scored.mse * (1.0 + HOLDOUT_REL_TOL) + HOLDOUT_ABS_TOL:
            bump(self.rejections, "holdout_worse")
            return scored
        self.committed = candidate.block
        self.committed_mixing_prior = candidate.mixing_prior
        self.committed_response_prior = candidate.response_prior
        self.solution = candidate.solution
        self.noise_var = candidate.noise_var
        self.solve_noise_var = candidate.solve_noise_var
        return challenger

    def _close_block(self, mixing_prior: float | None) -> None:
        scored = self._promote(mixing_prior)
        if self.samples > 0:  # reliability describes learned fits, not the prior
            self.reliability.add(scored)
        # Held-out residuals far beyond the model's own uncertainty are evidence
        # that the gains moved (a step, not the slow walk): release a0 by the
        # block's mean error, its matched innovation, so the shift lands on a0
        # instead of bending k_out / k_mix against the old regime.
        shift_var = scored.bias**2 if scored.calibration > CALIBRATION_MAX else 0.0
        merged = self._drifted_committed(shift_var).merged(self.pending, PASSIVE_FORGET)
        self.candidate = self._candidate(merged, self.noise_var)
        self._stage_mixing(mixing_prior)
        self._stage_response()
        self.pending = _Block.empty()
        self.holdout = _Holdout()

    def _drifted_committed(self, shift_var: float) -> _Block:
        """Committed statistics after the gain random walk up to the pending block.

        ``shift_var``: extra a0 variance ((K/h)^2) for a detected gain step.
        """
        start, end = self.committed.support.last_ts, self.pending.support.last_ts
        if start is None or end is None:
            return self.committed
        elapsed_h = min(max(end - start, 0.0) / 3600.0, DRIFT_MAX_H)
        stats = self.committed.stats
        for index, rate in enumerate(GAIN_DRIFT_VAR_PER_H):
            var = rate * elapsed_h + (shift_var if index == GAIN_MEAN_INDEX else 0.0)
            stats = stats.diffused(index, var / self.noise_var)
        return replace(self.committed, stats=stats)

    # -- persistence ------------------------------------------------------------------

    def to_dict(self) -> dict:
        candidate = self.candidate
        return {
            "prior": list(self.prior_mean),
            "prior_source": self.prior_source,
            "noise_var": self.noise_var,
            "solve_noise_var": self.solve_noise_var,
            "committed": self.committed.to_dict(),
            "committed_mixing_prior": self.committed_mixing_prior,
            "candidate_mixing_prior": self.mixing_candidate.mixing_prior
            if self.mixing_candidate
            else None,
            "candidate": None
            if candidate is None
            else {
                "block": candidate.block.to_dict(),
                "noise_var": candidate.noise_var,
                "solve_noise_var": candidate.solve_noise_var,
            },
            "pending": self.pending.to_dict(),
            "holdout": self.holdout.to_dict(),
            "last_end_ts": self._last_end_ts,
            "reliability": self.reliability.to_dict(),
            "rejections": dict(self.rejections),
            "quarantine": None if self.quarantine is None else self.quarantine.to_dict(),
            "settling_check": self.settling_check.to_dict(),
            "response": {
                "block": self.response.to_dict() if self.response.stats.count else None,
                "cycle": self.response_cycle,
                "committed_prior": list(self.committed_response_prior)
                if self.committed_response_prior
                else None,
                "candidate_prior": list(self.response_candidate.response_prior)
                if self.response_candidate
                else None,
            },
        }

    @classmethod
    def from_dict(cls, data: dict) -> PassiveFit:
        return cls.restore(data)[0]

    @classmethod
    def restore(cls, data: dict) -> tuple[PassiveFit, bool]:
        """Return the fit and whether this restore discarded its passive basis."""
        fit = cls._from_statistics(data)
        discarded = not fit.samples and fit.quarantine is not None
        # A saved quarantine is audit history. Evidence learned since the
        # original failure does not depend on the discarded parameters.
        if fit.quarantine is None:
            fit.quarantine = decode(Quarantine.from_dict, data.get("quarantine"))
        return fit, discarded

    @classmethod
    def _from_statistics(cls, data: dict) -> PassiveFit:
        """Restore by re-solving stored statistics; anything invalid is quarantined.

        Parameters are never read back: they are re-derived from the stored
        statistics and must pass the same validation a live update does.
        """
        try:
            fit = cls(data["prior"], str(data.get("prior_source", PRIOR_DEFAULT)))
        except (KeyError, TypeError, ValueError):
            fit = cls()
            fit.quarantine = Quarantine("prior_invalid", "restore")
        fit.rejections = counts(data.get("rejections"))
        noise_var = finite_float(data.get("noise_var"))
        if noise_var is None or not NOISE_FLOOR_K_H**2 <= noise_var <= NOISE_CEIL_K_H**2:
            noise_var = FIT_NOISE_K_H**2
        solve_noise = finite_float(data.get("solve_noise_var", noise_var))
        committed = decode(_Block.from_dict, data.get("committed"))
        if committed is None:
            fit.quarantine = Quarantine("corrupt_statistics", "restore")
            return fit
        check = decode(SettlingCheck.from_dict, data.get("settling_check"))
        response = data.get("response")
        if "response" not in data and check is not None and check.settling.count:
            # 46eb4cb combined corrected and uncorrected observations in
            # inseparable sums. Keep at most one provisional vote from them.
            old = data.get("candidate")
            candidate = (
                decode(_Block.from_dict, old.get("block")) if isinstance(old, dict) else None
            )
            block = candidate or committed
            pending = decode(_Block.from_dict, data.get("pending"))
            if pending is not None:
                block = block.merged(pending, PASSIVE_FORGET)
            if block.stats.count:
                fit.response = replace(
                    block,
                    stats=block.stats.scaled(1.0 / max(1.0, block.stats.weight)),
                    support=replace(block.support, episodes=1),
                )
            fit.quarantine = Quarantine("mixed_settling_history", "restore")
            return fit
        if not isinstance(response, dict):
            response = {}
        fit.response = decode(_Block.from_dict, response.get("block")) or _Block.empty()
        fit.response_cycle = finite_float(response.get("cycle"))
        if committed.stats.count > 0:
            if solve_noise is None or not NOISE_FLOOR_K_H**2 <= solve_noise <= NOISE_CEIL_K_H**2:
                fit.quarantine = Quarantine("invalid_solve_variance", "restore")
                return fit
            prior = finite_float(data.get("committed_mixing_prior"), K_MIX_MIN, K_MIX_MAX)
            if data.get("committed_mixing_prior") is not None and prior is None:
                fit.quarantine = Quarantine("invalid_mixing_prior", "restore")
                return fit
            centre = _response_prior(response.get("committed_prior"))
            if response.get("committed_prior") is not None and (
                centre is None or prior is not None
            ):
                fit.quarantine = Quarantine("invalid_response_prior", "restore")
                return fit
            solution = fit._solve(committed.stats, solve_noise, prior, centre)
            problem = _solution_problem(solution, committed.envelope)
            if problem is not None or solution is None:
                theta = None if solution is None else solution.theta
                fit.quarantine = Quarantine(problem or "solve_failed", "restore", theta)
                return fit
            fit.committed, fit.solution, fit.noise_var = committed, solution, noise_var
            fit.solve_noise_var = solve_noise
            fit.committed_mixing_prior = prior
            fit.committed_response_prior = centre
            fit.reliability = decode(Reliability.from_dict, data.get("reliability")) or (
                Reliability()
            )
        fit.settling_check = check or SettlingCheck()
        fit._restore_candidate(data.get("candidate"))
        pending = decode(_Block.from_dict, data.get("pending"))
        holdout = decode(_Holdout.from_dict, data.get("holdout"))
        if pending is not None and holdout is not None:
            if "samples" not in data["holdout"]:
                holdout.samples = pending.stats.count
            if holdout.samples > pending.stats.count or holdout.samples >= BLOCK_SAMPLES:
                return fit
            fit.pending, fit.holdout = pending, holdout
            centre = _response_prior(response.get("candidate_prior"))
            if fit.candidate and centre and "response" in data["holdout"]:
                fit.response_candidate = fit._candidate(
                    fit.candidate.block, fit.candidate.solve_noise_var, response_prior=centre
                )
            if "mixing" in data["holdout"]:
                prior = finite_float(data.get("candidate_mixing_prior"), K_MIX_MIN, K_MIX_MAX)
                fit._stage_mixing(prior)
            fit._last_end_ts = finite_float(data.get("last_end_ts"))
        return fit

    def _restore_candidate(self, raw: Any) -> None:
        if raw is None:
            return
        if not isinstance(raw, dict):
            bump(self.rejections, "restore_candidate")
            return
        block = decode(_Block.from_dict, raw.get("block"))
        noise = finite_float(raw.get("noise_var"))
        solve_noise = finite_float(raw.get("solve_noise_var", self.noise_var))
        if (
            block is None
            or noise is None
            or not NOISE_FLOOR_K_H**2 <= noise <= NOISE_CEIL_K_H**2
            or solve_noise is None
            or not NOISE_FLOOR_K_H**2 <= solve_noise <= NOISE_CEIL_K_H**2
        ):
            bump(self.rejections, "restore_candidate")
            return
        solution = self._solve(block.stats, solve_noise)
        if _solution_problem(solution, block.envelope) is not None:
            bump(self.rejections, "restore_candidate")
            return
        assert solution is not None
        self.candidate = _Candidate(block, solution, noise, solve_noise)

    @classmethod
    def from_legacy(cls, raw: Any) -> PassiveFit:
        """Schema-1 RLS fit: a validated one centres the prior, an invalid one is quarantined.

        Its samples were never qualified (sibling runs, post-run decay, biased
        outdoor), so it seeds no statistics and earns no confidence.
        """
        if not isinstance(raw, dict):
            return cls()
        try:
            theta = [float(v) for v in raw.get("theta") or ()]
            samples = int(raw.get("samples", 0))
        except (TypeError, ValueError, OverflowError):
            fit = cls()
            fit.quarantine = Quarantine("legacy_malformed", "legacy")
            return fit
        if len(theta) == N_PARAMS_LEGACY:
            theta = [theta[0], 0.0, *theta[1:]]
        if samples <= 0 or len(theta) != N_PARAMS:
            return cls()
        problem = validate_theta(theta)
        if problem is not None:
            fit = cls()
            fit.quarantine = Quarantine(problem, "legacy", tuple(theta))
            return fit
        return cls(theta, PRIOR_LEGACY)

    def k_out_unbounded(self) -> float | None:
        """k_out the committed data wants without its physical floor (diagnostic).

        At the floor, a negative value means the outdoor term is confounded
        with the constant gain or house mixing; a small positive one means
        the envelope coupling is genuinely below the floor.
        """
        if not self.solution.at_bound[0] or not self.committed.stats.count:
            return None
        prior = self.committed_response_prior or self.prior_mean
        if self.committed_mixing_prior is not None:
            prior = (prior[0], self.committed_mixing_prior, *prior[2:])
        solution = solve_box_ridge(
            self.committed.stats,
            noise_var=self.solve_noise_var,
            prior_mean=prior,
            prior_precision=PRIOR_PRECISION,
            lower=(-K_MAX, *THETA_LOWER[1:]),
            upper=THETA_UPPER,
        )
        return None if solution is None else solution.theta[0]

    def diagnostics(self) -> dict:
        reliability, withheld = self.reliability.assess()
        cov = self.solution.covariance
        sd = [math.sqrt(max(cov[i][i], 0.0)) for i in range(N_PARAMS)]
        unbounded = self.k_out_unbounded()
        box_out, box_house = self.committed.envelope.validation_box()
        skill = self.reliability.skill
        return {
            "stage": self.stage,
            "prior_source": self.prior_source,
            "samples": self.samples,
            "effective_weight": round(self.committed.stats.weight, 1),
            "episodes": self.committed.support.episodes,
            "days": len(self.committed.support.days),
            "last_sample_ts": self.committed.support.last_ts,
            "theta": {n: round(v, 5) for n, v in zip(THETA_NAMES, self.theta, strict=True)},
            "std": {n: round(math.sqrt(max(cov[i][i], 0.0)), 5) for i, n in enumerate(THETA_NAMES)},
            "at_bound": [n for n, b in zip(THETA_NAMES, self.solution.at_bound, strict=True) if b],
            "k_out_unbounded_h": None if unbounded is None else round(unbounded, 4),
            # How strongly k_out trades off against each other parameter.
            "k_out_correlation": {
                n: round(cov[0][i] / (sd[0] * sd[i]), 3) if sd[0] * sd[i] > 0 else None
                for i, n in enumerate(THETA_NAMES)
                if i
            },
            "identification": round(self.identification(), 3),
            "condition": round(self.solution.condition, 1),
            "noise_std_k_per_h": round(math.sqrt(self.noise_var), 3),
            "validation_box_k": {"outdoor": round(box_out, 2), "house": round(box_house, 2)},
            "maturity": round(self.maturity(), 3),
            "settling_offset_k_per_h": None
            if (offset := self.settling_check.offset()) is None
            else round(offset, 3),
            "reliability": {
                "blocks": self.reliability.blocks,
                "skill": None if skill is None else round(skill, 3),
                "bias_k_per_h": round(self.reliability.bias, 4),
                "calibration": round(self.reliability.calibration, 3),
                "factor": round(reliability, 3),
                "withheld": None if withheld is None else withheld.value,
            },
            "confidence": round(self.confidence(), 3),
            "candidate_pending": self.candidate is not None,
            "mixing_prior_h": self.committed_mixing_prior,
            "mixing_candidate_pending": self.mixing_candidate is not None,
            "pending_samples": self.pending.stats.count,
            "validation_samples": self.holdout.samples,
            "validation_cycles": len(self.holdout.cycle_errors),
            "response_samples": self.response.stats.count,
            "response_cycles": self.response.support.episodes,
            "response_candidate_pending": self.response_candidate is not None,
            "response_prior_active": self.committed_response_prior is not None,
            "rejections": dict(self.rejections),
            "quarantine": None if self.quarantine is None else self.quarantine.to_dict(),
        }
