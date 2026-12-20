"""Estimate passive rates and decay times jointly over independent quiet records.

At elapsed time t the observed temperature change minus integrated rain is
theta · integral(phi dt) plus a local offset and two signed exponentials.
For each pair of time constants, project the offset and both amplitudes out
of *all* columns of each trajectory before solving for the shared theta.
Thus each stop may leave different amounts of heat, including opposite signs.
Never treat a corrected slope as an observation of passive drift.

Reserve the last four whole stops. Freeze the shared fit, estimate only the
local nuisance terms on each prefix and check the remaining measured changes.
Require improvement over persistence, the prior and the same prefix-fitted
decay with no passive drift.
This conditional regression check uses observed boundary conditions. It is
not forecast skill and never supplies the planner, moisture or COP with scores.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from itertools import pairwise
from statistics import median

from .numeric import require_finite
from .passive_fit import (
    CONDITION_MAX,
    N_PARAMS,
    PRIOR_PRECISION,
    PRIOR_STD,
    RATE_ADMIT_MAX_K_H,
    SKILL_TARGET,
    THETA_LOWER,
    THETA_UPPER,
    Envelope,
    PassiveFit,
    admission_problem,
    passive_sample,
    validate_theta,
)
from .rls import BoxRidgeSolution, NormalEquations, solve_box_ridge
from .tail_decay import MAX_RECORD_S, MIN_DWELL_S, MIN_REPORT_SPACING_S, MIN_REPORTS, SLOW_TAU_S
from .thermal_intervals import MAX_TICK_GAP_S, ThermalTick, integrate_ticks

TRAIN = 8
TEST = 4
MAX_CYCLES = 36
MAX_POINTS = 36
STALE_S = 14 * 86400
FAST_S = (120, 180, 240, 300, 450, 600, 900)
# Include slower alternatives so lingering fabric heat that scales with
# outdoor contrast cannot masquerade as a precise envelope coefficient.
SLOW_S = tuple(sorted((*SLOW_TAU_S, 2400, 5400, 7200)))
NOISE_K = 0.003
# Substantial outdoor contrast must be present across stops. With a single
# repeated load even a very clean curve cannot identify a building coefficient.
MIN_CONTRAST_K = 2.0
MAX_K_SD = 0.08
MAX_DRIFT_SPREAD = 0.25


@dataclass(frozen=True, slots=True)
class Curve:
    start: float
    # Duration in seconds, seven average passive regressors, rain-adjusted K.
    rows: tuple[tuple[float, ...], ...]

    def __deepcopy__(self, memo):
        # Forecasts freeze the estimator every minute. All rows are immutable.
        return self

    @property
    def end(self) -> float:
        return self.start + sum(r[0] for r in self.rows)

    def valid(self) -> bool:
        if (
            not math.isfinite(self.start)
            or not 5 <= len(self.rows) <= MAX_POINTS
            or any(len(row) != N_PARAMS + 2 for row in self.rows)
            or not MIN_DWELL_S <= self.end - self.start <= MAX_RECORD_S
        ):
            return False
        for dt, *values in self.rows:
            if not MIN_REPORT_SPACING_S <= dt <= 600:
                return False
            phi = values[:-1]
            if (
                phi[2] != 1
                or max(map(abs, phi[3:])) > 1
                or admission_problem(phi, values[-1] * 3600 / dt)
            ):
                return False
        return True

    @classmethod
    def capture(cls, reports: tuple[ThermalTick, ...]) -> Curve | None:
        if len(reports) < MIN_REPORTS or any(
            b.ts - a.ts < MIN_REPORT_SPACING_S for a, b in pairwise(reports)
        ):
            return None
        # A long sensor dropout is not a zero slope. Keep the longest intact
        # section and let the local offset absorb its new time origin.
        splits = [
            0,
            *(i for i, (a, b) in enumerate(pairwise(reports), 1) if b.ts - a.ts > MAX_TICK_GAP_S),
            len(reports),
        ]
        start, end = max(pairwise(splits), key=lambda p: p[1] - p[0])
        reports = reports[start:end]
        if len(reports) < MIN_REPORTS:
            return None
        # Skip only an impossible excursion that immediately reverses. A
        # sustained step or a gap beyond the normal tick limit still fails.
        clean = [reports[0]]
        for mid, right in pairwise(reports[1:]):
            left = clean[-1]
            span = right.ts - left.ts
            limit = RATE_ADMIT_MAX_K_H * span / 3600
            if (
                span <= MAX_TICK_GAP_S
                and abs(right.t_in - left.t_in) <= limit
                and min(abs(mid.t_in - left.t_in), abs(mid.t_in - right.t_in)) > limit
            ):
                continue
            clean.append(mid)
        clean.append(reports[-1])
        reports = tuple(clean)
        n = len(reports) - 1
        if n + 1 < MIN_REPORTS or max(r.t_in for r in reports) == min(r.t_in for r in reports):
            return None
        # Retain the whole path at roughly two-minute resolution. Integrate
        # all intervening measurements rather than replicating polled states.
        count = min(MAX_POINTS, max(5, round(n / 2)))
        edges = [round(i * n / count) for i in range(count + 1)]
        rows = []
        for i, j in pairwise(edges):
            interval = integrate_ticks(reports[i : j + 1])
            phi, y = passive_sample(interval)
            rows.append((interval.end_ts - interval.start_ts, *phi, y * interval.dt_h))
        curve = cls(reports[0].ts, tuple(rows))
        return curve if curve.valid() else None

    def levels(self) -> list[tuple[float, ...]]:
        total = [0.0] * (N_PARAMS + 2)
        points = [tuple(total)]
        for dt, *values in self.rows:
            total[0] += dt
            for i, v in enumerate(values[:-1], 1):
                total[i] += v * dt / 3600
            total[-1] += values[-1]
            points.append(tuple(total))
        return points


@dataclass(frozen=True, slots=True)
class Estimate:
    status: str
    theta: tuple[float, ...] | None = None
    fast_s: float | None = None
    slow_s: float | None = None
    k_sd: float | None = None
    spread: float | None = None
    skill: float | None = None
    wins: int = 0

    @property
    def validated(self) -> bool:
        return self.status == "validated"


def _project(points, fast, slow, prefix):
    """Orthogonal projection fitted on the prefix, applied to all rows."""
    times, *columns = zip(*points, strict=True)
    basis = [[1.0] * len(times), *[[math.exp(-t / tau) for t in times] for tau in (fast, slow)]]
    data = basis + list(columns)
    for i in range(3):
        vec = data[i]
        prefix_vec = vec[:prefix]
        norm = math.sumprod(prefix_vec, prefix_vec)
        if norm < 1e-12:
            return None
        for j in range(i + 1, len(data)):
            col = data[j]
            coef = math.sumprod(prefix_vec, col[:prefix]) / norm
            data[j] = [v - coef * x for v, x in zip(col, vec, strict=True)]
    return data[3:]


def _solve(stats, prior, noise):
    return solve_box_ridge(
        stats,
        noise_var=noise**2,
        prior_mean=prior,
        prior_precision=PRIOR_PRECISION,
        lower=THETA_LOWER,
        upper=THETA_UPPER,
    )


@dataclass(frozen=True, slots=True)
class _Profile:
    fit: BoxRidgeSolution
    fast: float
    slow: float
    loss: float


def _profile(
    train: list[list[tuple[float, ...]]], prior: tuple[float, ...], fast: float, slow: float
) -> _Profile | None:
    stats = NormalEquations.zeros(N_PARAMS)
    episodes = []
    for points in train:
        columns = _project(points, fast, slow, len(points))
        if columns is None:
            return None
        # The whole stop has a common weight. Form X'X and X'y directly
        # from the projected columns once per profile, before reweighting.
        *design, y = columns
        local = NormalEquations(
            info=[[math.sumprod(a, b) for b in design] for a in design],
            score=[math.sumprod(a, y) for a in design],
            yy=math.sumprod(y, y),
            weight=float(len(y)),
            count=len(y),
        )
        episodes.append(local)
        stats = stats.merged(local, 1.0)
    fit = _solve(stats, prior, NOISE_K)
    # One disturbance can spoil a shutdown. Limit its leverage on both
    # the coefficients and decay-time selection without erasing history.
    for _ in range(3):
        if fit is None:
            return None
        errors = [math.sqrt(s.rss(fit.theta) / (s.count - 3)) for s in episodes]
        noise = max(NOISE_K, median(errors))
        robust = NormalEquations.zeros(N_PARAMS)
        for local, e in zip(episodes, errors, strict=True):
            robust = robust.merged(local.scaled(min(1.0, (2 * noise / max(e, NOISE_K)) ** 2)), 1.0)
        fit = _solve(robust, prior, noise)
    if fit is None or fit.condition > CONDITION_MAX:
        return None
    loss = sum(min(s.rss(fit.theta) / (s.count - 3), (2 * noise) ** 2) for s in episodes)
    return _Profile(fit, fast, slow, loss)


def _score(profile, holdout, prior):
    loss = reference = flat = decay_only = 0.0
    wins = 0
    for points in holdout:
        split = max(4, len(points) // 2)
        columns = _project(points, profile.fast, profile.slow, split)
        if columns is None:
            return None, 0
        rows = list(zip(*columns, strict=True))

        def mse(theta, rows=rows, split=split):
            return sum((y - math.sumprod(phi, theta)) ** 2 for *phi, y in rows[split:]) / (
                len(rows) - split
            )

        err, base = mse(profile.fit.theta), mse(prior)
        # With theta = 0 the projected response is exactly the error of
        # extrapolating just this stop's offset and two decay amplitudes.
        decay = sum(y**2 for y in columns[-1][split:]) / (len(rows) - split)
        persistence = sum((p[-1] - points[split - 1][-1]) ** 2 for p in points[split:]) / (
            len(rows) - split
        )
        wins += err < min(base, persistence, decay)
        loss += err
        reference += base
        flat += persistence
        decay_only += decay
    ref = min(reference, flat, decay_only)
    return (1 - loss / ref if ref > 1e-12 else None), wins


def _waiting(n: int) -> Estimate:
    return Estimate("collecting" if n < TRAIN else "validating")


def estimate(curves: tuple[Curve, ...], prior: tuple[float, ...]) -> Estimate:
    if len(curves) < TRAIN + TEST:
        return _waiting(len(curves))
    train = [c.levels() for c in curves[:-TEST]]
    means = [tuple(x * 3600 / p[-1][0] for x in p[-1][1:-1]) for p in train]
    # A single bad weather observation cannot establish excitation.
    contrasts = sorted(p[0] for p in means)
    if contrasts[-2] - contrasts[1] < MIN_CONTRAST_K:
        return Estimate("weak_contrast")
    profiles = [
        p for fast in FAST_S for slow in SLOW_S if (p := _profile(train, prior, fast, slow))
    ]
    if not profiles:
        return Estimate("solve_failed")
    best = min(profiles, key=lambda p: p.loss)
    fit = best.fit
    envelope = Envelope()
    for c in curves:
        for row in c.rows:
            envelope = envelope.including(row[1:3])
    # Nearby decay profiles can have equally good residuals but incompatible
    # passive slopes. Include between-profile disagreement in identification.
    # Loss sums mean square errors (K²) over stops. Count at most one
    # independent residual per five minutes of a record. Retain profiles
    # within four noise variances in the resulting sum of squares.
    independent = max(1.0, median(p[-1][0] for p in train) / 300 - 3)
    margin = 4 * max(NOISE_K**2, best.loss / len(train)) / independent
    plausible = [p.fit for p in profiles if p.loss <= best.loss + margin]
    spread = max(abs(f.predict(phi) - fit.predict(phi)) for f in plausible for phi in means)
    sd = max(math.sqrt(f.covariance[0][0] + (f.theta[0] - fit.theta[0]) ** 2) for f in plausible)
    reason = validate_theta(fit.theta, envelope)
    if not reason and (sd > MAX_K_SD or spread > MAX_DRIFT_SPREAD or fit.at_bound[0]):
        reason = "unidentified"
    skill, wins = _score(best, [c.levels() for c in curves[-TEST:]], prior)
    if not reason and (skill is None or skill < SKILL_TARGET or wins <= TEST // 2):
        reason = "failed_holdout"
    return Estimate(reason or "validated", fit.theta, best.fast, best.slow, sd, spread, skill, wins)


class ShutdownFit:
    """Bounded, door-specific sample. Re-solve on changes, including after restore."""

    def __init__(self) -> None:
        self.curves: tuple[Curve, ...] = ()
        self.result: Estimate | None = None

    def observe(self, reports: tuple[ThermalTick, ...]) -> None:
        curve = Curve.capture(reports)
        if curve is None or (self.curves and curve.start <= self.curves[-1].end):
            return
        self.curves = (*self.curves, curve)[-MAX_CYCLES:]
        self.result = None

    def refresh(self, now: float) -> bool:
        fresh = tuple(c for c in self.curves if 0 <= now - c.end <= STALE_S)
        if len(fresh) != len(self.curves):
            self.curves = fresh
            self.result = None
        if not self.curves or self.result:
            return False
        if self.progress < 1:
            self.result = _waiting(len(fresh))
            return False
        return True

    @property
    def validated(self) -> bool:
        return self.result is not None and self.result.validated

    def active_for(self, raw: PassiveFit) -> bool:
        # A validated joint estimate stands in until the raw fit validates:
        # through its first tentative blocks, and also when its assessment
        # found no skill or revoked it. A validated raw fit has the final say.
        return self.validated and raw.reliability.assess()[1] is not None

    @property
    def progress(self) -> float:
        return min(len(self.curves) / (TRAIN + TEST), 1.0)

    @property
    def confidence(self) -> float:
        if not self.validated:
            return 0.0
        return (
            min(1.0, len(self.curves) / MAX_CYCLES)
            * self.result.skill
            * (1 - (self.result.k_sd / PRIOR_STD[0]) ** 2)
            / (1 + (self.result.spread / MAX_DRIFT_SPREAD) ** 2)
        )

    def diagnostics(self) -> dict:
        r = self.result
        return {
            "status": r.status if r else ("pending" if self.curves else "empty"),
            "cycles": len(self.curves),
            "training_required": TRAIN,
            "holdout_required": TEST,
            "theta": r.theta if r else None,
            "fast_s": r.fast_s if r else None,
            "slow_s": r.slow_s if r else None,
            "k_out_sd_h": r.k_sd if r else None,
            "drift_spread_k_h": r.spread if r else None,
            "holdout_skill": r.skill if r else None,
            "wins": r.wins if r else 0,
            "confidence": self.confidence,
        }

    def to_dict(self) -> dict:
        return {
            "schema": 1,
            "curves": [[c.start, [list(row) for row in c.rows]] for c in self.curves],
        }

    @classmethod
    def from_dict(cls, data: dict) -> ShutdownFit:
        fit = cls()
        raw = data["curves"]
        if data.get("schema") != 1 or not isinstance(raw, list) or len(raw) > MAX_CYCLES:
            raise ValueError("invalid shutdown history")
        for ts, rows in raw:
            if not isinstance(rows, list) or len(rows) > MAX_POINTS:
                raise ValueError("invalid shutdown rows")
            curve = Curve(
                require_finite(ts), tuple(tuple(require_finite(x) for x in row) for row in rows)
            )
            if not curve.valid() or (fit.curves and curve.start <= fit.curves[-1].end):
                raise ValueError("invalid shutdown")
            fit.curves += (curve,)
        return fit
