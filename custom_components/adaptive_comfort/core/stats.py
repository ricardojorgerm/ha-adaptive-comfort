"""Bounded sufficient statistics with exponential forgetting.

Small numerical helpers shared by the model's learners. Memory is O(1) per
statistic (or O(p²) for a p-feature regression), so evidence can be kept
indefinitely without unbounded growth, and every learner forgets at an
explicit rate instead of an implicit list length.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field

from .linalg import Matrix, Vector, correlation, solve_spd, zeros
from .numeric import finite_or


def half_life_factor(elapsed_s: float, half_life_s: float) -> float:
    """Multiplicative weight decay after ``elapsed_s`` (1 for no/negative time)."""
    if elapsed_s <= 0.0 or half_life_s <= 0.0 or not math.isfinite(elapsed_s):
        return 1.0
    return 0.5 ** (elapsed_s / half_life_s)


@dataclass
class DecayingMoments:
    """Weighted mean / variance with time-based exponential forgetting."""

    weight: float = 0.0
    mean: float = 0.0
    m2: float = 0.0
    count: int = 0  # undecayed number of contributions (support, not weight)
    last_ts: float | None = None

    def decay_to(self, ts: float, half_life_s: float) -> None:
        if self.last_ts is not None:
            f = half_life_factor(ts - self.last_ts, half_life_s)
            self.weight *= f
            self.m2 *= f
        if self.last_ts is None or ts > self.last_ts:
            self.last_ts = ts

    def add(self, value: float, weight: float = 1.0) -> bool:
        if not math.isfinite(value) or not math.isfinite(weight) or weight <= 0.0:
            return False
        total = self.weight + weight
        delta = value - self.mean
        self.mean += weight / total * delta
        self.m2 += weight * delta * (value - self.mean)
        self.weight = total
        self.count += 1
        return True

    @property
    def variance(self) -> float | None:
        if self.weight <= 0.0:
            return None
        return max(0.0, self.m2 / self.weight)

    def to_dict(self) -> dict:
        return {
            "w": self.weight,
            "mean": self.mean,
            "m2": self.m2,
            "n": self.count,
            "ts": self.last_ts,
        }

    @classmethod
    def from_dict(cls, data: dict) -> DecayingMoments:
        ts = data.get("ts")
        return cls(
            weight=max(0.0, finite_or(data.get("w"))),
            mean=finite_or(data.get("mean")),
            m2=max(0.0, finite_or(data.get("m2"))),
            count=max(0, int(finite_or(data.get("n")))),
            last_ts=finite_or(ts) if ts is not None else None,
        )


@dataclass
class RegressionMoments:
    """Forgetting sufficient statistics for weighted linear least squares.

    ``rows`` counts independent rows (never decayed); ``days`` keeps the set
    of distinct day ordinals that contributed (bounded), so identifiability
    gates can require breadth as well as weight.
    """

    n_features: int
    xtx: Matrix = field(default_factory=list)
    xty: Vector = field(default_factory=list)
    yty: float = 0.0
    weight: float = 0.0
    rows: int = 0
    days: list[int] = field(default_factory=list)

    MAX_DAYS = 64

    def __post_init__(self) -> None:
        n = self.n_features
        if not self.xtx or len(self.xtx) != n:
            self.xtx = zeros(n)
        if not self.xty or len(self.xty) != n:
            self.xty = [0.0] * n

    def decay(self, factor: float) -> None:
        if not (0.0 < factor < 1.0):
            return
        n = self.n_features
        for i in range(n):
            self.xty[i] *= factor
            for j in range(n):
                self.xtx[i][j] *= factor
        self.yty *= factor
        self.weight *= factor

    def add(
        self, x: Sequence[float], y: float, weight: float = 1.0, day: int | None = None
    ) -> bool:
        n = self.n_features
        if len(x) != n or weight <= 0.0:
            return False
        if not (all(math.isfinite(v) for v in x) and math.isfinite(y) and math.isfinite(weight)):
            return False
        for i in range(n):
            self.xty[i] += weight * x[i] * y
            for j in range(n):
                self.xtx[i][j] += weight * x[i] * x[j]
        self.yty += weight * y * y
        self.weight += weight
        self.rows += 1
        if day is not None and day not in self.days:
            self.days.append(day)
            if len(self.days) > self.MAX_DAYS:
                self.days.pop(0)
        return True

    def solve(
        self, prior_mean: Sequence[float], prior_precision: Sequence[float]
    ) -> tuple[Vector, Matrix] | None:
        """Ridge/MAP solution and its precision matrix (None if singular)."""
        n = self.n_features
        prec = [
            [self.xtx[i][j] + (prior_precision[i] if i == j else 0.0) for j in range(n)]
            for i in range(n)
        ]
        rhs = [self.xty[i] + prior_precision[i] * prior_mean[i] for i in range(n)]
        beta = solve_spd(prec, rhs)
        if beta is None:
            return None
        return beta, prec

    def centered_correlation(self, i: int, j: int, intercept: int) -> float:
        """Correlation of features i and j after removing their means."""
        if self.weight <= 0.0:
            return 1.0
        w = self.weight
        mean_i = self.xtx[i][intercept] / w
        mean_j = self.xtx[j][intercept] / w
        cov = [
            [self.xtx[i][i] / w - mean_i * mean_i, self.xtx[i][j] / w - mean_i * mean_j],
            [self.xtx[j][i] / w - mean_j * mean_i, self.xtx[j][j] / w - mean_j * mean_j],
        ]
        return correlation(cov, 0, 1)

    def centered_std(self, i: int, intercept: int) -> float:
        if self.weight <= 0.0:
            return 0.0
        mean_i = self.xtx[i][intercept] / self.weight
        return math.sqrt(max(0.0, self.xtx[i][i] / self.weight - mean_i * mean_i))

    def to_dict(self) -> dict:
        return {
            "n": self.n_features,
            "xtx": [list(r) for r in self.xtx],
            "xty": list(self.xty),
            "yty": self.yty,
            "w": self.weight,
            "rows": self.rows,
            "days": list(self.days),
        }

    @classmethod
    def from_dict(cls, data: dict, n_features: int) -> RegressionMoments:
        out = cls(n_features)
        xtx = data.get("xtx")
        xty = data.get("xty")
        if (
            isinstance(xtx, list)
            and len(xtx) == n_features
            and all(isinstance(r, list) and len(r) == n_features for r in xtx)
            and isinstance(xty, list)
            and len(xty) == n_features
        ):
            vals = [finite_or(v, math.nan) for r in xtx for v in r] + [
                finite_or(v, math.nan) for v in xty
            ]
            if all(math.isfinite(v) for v in vals):
                out.xtx = [[float(v) for v in r] for r in xtx]
                out.xty = [float(v) for v in xty]
                out.yty = max(0.0, finite_or(data.get("yty")))
                out.weight = max(0.0, finite_or(data.get("w")))
                out.rows = max(0, int(finite_or(data.get("rows"))))
                out.days = [int(d) for d in data.get("days", [])][-cls.MAX_DAYS :]
        return out
