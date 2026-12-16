"""Small pure-Python least-squares kernels (numpy deliberately avoided).

Two estimators live here; both refuse an update rather than commit a
nonfinite or indefinite state:

* ``RLS`` — recursive least squares with exponential forgetting. Retained for
  well-conditioned harmonic fits (outdoor diurnal climatology). A step that
  would produce a nonfinite parameter or covariance is refused and leaves
  the estimator untouched (transactional update).
* ``NormalEquations`` + ``solve_box_ridge`` — exponentially forgotten,
  weighted sufficient statistics solved as a regularized, box-constrained
  quadratic program. Bounds act jointly on the whole parameter vector through
  an active-set solve; nothing is clipped coordinate by coordinate after an
  unconstrained step (that pattern diverged under correlated regressors).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from .linalg import (
    Matrix,
    cho_solve,
    cholesky,
    inverse_spd,
    jacobi_eigh,
    matrix_finite,
)
from .numeric import all_finite

# Cap P-trace growth under weak excitation so one noisy sample cannot slam
# theta after long unexcited stretches (forgetting still divides by lam).
TRACE_MAX_FACTOR = 1e4
# Skip the 1/lam inflation when phi carries almost no information.
MIN_EXCITATION = 1e-6
# Relative symmetry tolerance accepted for restored sufficient statistics.
SYMMETRY_RTOL = 1e-9


class RLS:
    def __init__(
        self,
        n: int,
        lam: float = 0.998,
        p0: float = 100.0,
        theta0: list[float] | None = None,
        *,
        trace_max: float | None = None,
    ) -> None:
        self.n = n
        self.lam = lam
        self.theta: list[float] = list(theta0) if theta0 else [0.0] * n
        self.p: list[list[float]] = [[p0 if i == j else 0.0 for j in range(n)] for i in range(n)]
        self.samples = 0
        self.rejected = 0
        self.trace_max = float(trace_max) if trace_max is not None else TRACE_MAX_FACTOR * p0 * n

    def predict(self, phi: list[float]) -> float:
        return sum(t * x for t, x in zip(self.theta, phi, strict=True))

    def update(self, phi: list[float], y: float) -> float | None:
        """One RLS step; returns the pre-update residual, or None when refused.

        The new parameter vector and covariance are computed aside and only
        committed when both are finite with a nonnegative diagonal.
        """
        n = self.n
        if len(phi) != n or not (all_finite(phi) and math.isfinite(y)):
            self.rejected += 1
            return None
        p_phi = [sum(self.p[i][j] * phi[j] for j in range(n)) for i in range(n)]
        phi_p_phi = sum(phi[i] * p_phi[i] for i in range(n))
        denom = self.lam + phi_p_phi
        if not (math.isfinite(denom) and denom > 0.0):
            self.rejected += 1
            return None
        gain = [p_phi[i] / denom for i in range(n)]
        residual = y - self.predict(phi)
        theta = [self.theta[i] + gain[i] * residual for i in range(n)]
        # P = (P - K * (phi^T P)) / lam ; skip forgetting inflate when weakly excited.
        forget = self.lam if phi_p_phi >= MIN_EXCITATION else 1.0
        p = [[(self.p[i][j] - gain[i] * p_phi[j]) / forget for j in range(n)] for i in range(n)]
        for i in range(n):
            for j in range(i + 1, n):
                avg = 0.5 * (p[i][j] + p[j][i])
                p[i][j] = avg
                p[j][i] = avg
        trace = sum(p[i][i] for i in range(n))
        if math.isfinite(trace) and trace > self.trace_max:
            scale = self.trace_max / trace
            p = [[v * scale for v in row] for row in p]
        if not (all_finite(theta) and matrix_finite(p) and all(p[i][i] >= 0 for i in range(n))):
            self.rejected += 1
            return None
        self.theta, self.p = theta, p
        self.samples += 1
        return residual

    @property
    def trace(self) -> float:
        return sum(self.p[i][i] for i in range(self.n))

    def to_dict(self) -> dict:
        return {
            "theta": list(self.theta),
            "p": [list(row) for row in self.p],
            "samples": self.samples,
            "lam": self.lam,
        }

    @classmethod
    def from_dict(cls, data: dict, n: int) -> RLS:
        """Restore; a nonfinite parameter or covariance raises ValueError."""
        rls = cls(n, lam=float(data.get("lam", 0.998)))
        theta = data.get("theta")
        p = data.get("p")
        if theta and len(theta) == n:
            rls.theta = [float(v) for v in theta]
        if p and len(p) == n and all(len(row) == n for row in p):
            rls.p = [[float(v) for v in row] for row in p]
        if not (all_finite(rls.theta) and matrix_finite(rls.p)):
            raise ValueError("nonfinite RLS state")
        rls.samples = int(data.get("samples", 0))
        return rls


@dataclass
class NormalEquations:
    """Exponentially forgotten weighted sufficient statistics for y ≈ φᵀθ.

    ``info`` = Σ wφφᵀ, ``score`` = Σ wφy, ``yy`` = Σ wy², ``weight`` = Σ w
    (effective sample weight), ``count`` = raw samples (forgetting steps).
    """

    info: Matrix
    score: list[float]
    yy: float = 0.0
    weight: float = 0.0
    count: int = 0

    @classmethod
    def zeros(cls, n: int) -> NormalEquations:
        return cls([[0.0] * n for _ in range(n)], [0.0] * n)

    @property
    def n(self) -> int:
        return len(self.score)

    def copy(self) -> NormalEquations:
        return NormalEquations(
            [list(row) for row in self.info], list(self.score), self.yy, self.weight, self.count
        )

    def scaled(self, factor: float) -> NormalEquations:
        return NormalEquations(
            [[v * factor for v in row] for row in self.info],
            [v * factor for v in self.score],
            self.yy * factor,
            self.weight * factor,
            self.count,
        )

    def diffused(self, index: int, q: float) -> NormalEquations:
        """Random-walk time update of parameter ``index`` (information-form Kalman).

        Adds ``q`` (in units of the noise variance) to that parameter's
        variance A⁻¹ by Sherman-Morrison, without inverting A:

            c = q / (1 + q eᵀAe),  A' = A - c Ae eᵀA,  b' = b - c Ae eᵀb,
            yy' = yy - c (eᵀb)²

        The least-squares estimate and its residual sum are unchanged; only
        the confidence along that direction decays, so later data can move a
        drifting parameter without bending the others.
        """
        if q <= 0.0:
            return self.copy()
        n = self.n
        col = [self.info[i][index] for i in range(n)]
        c = q / (1.0 + q * col[index])
        eb = self.score[index]
        return NormalEquations(
            [[self.info[i][j] - c * col[i] * col[j] for j in range(n)] for i in range(n)],
            [self.score[i] - c * col[i] * eb for i in range(n)],
            max(0.0, self.yy - c * eb * eb),
            self.weight,
            self.count,
        )

    def add(self, phi: Sequence[float], y: float, weight: float = 1.0, forget: float = 1.0) -> None:
        """Forget once, then add one weighted sample (caller validated finiteness)."""
        n = self.n
        for i in range(n):
            wi = weight * phi[i]
            row = self.info[i]
            for j in range(n):
                row[j] = forget * row[j] + wi * phi[j]
            self.score[i] = forget * self.score[i] + wi * y
        self.yy = forget * self.yy + weight * y * y
        self.weight = forget * self.weight + weight
        self.count += 1

    def merged(self, newer: NormalEquations, forget: float) -> NormalEquations:
        """Older statistics forgotten across ``newer.count`` steps, plus newer."""
        older = self.scaled(forget**newer.count)
        n = self.n
        return NormalEquations(
            [[older.info[i][j] + newer.info[i][j] for j in range(n)] for i in range(n)],
            [older.score[i] + newer.score[i] for i in range(n)],
            older.yy + newer.yy,
            older.weight + newer.weight,
            self.count + newer.count,
        )

    def rss(self, theta: Sequence[float]) -> float:
        """Weighted residual sum of squares of θ on these statistics (≥ 0)."""
        n = self.n
        quad = sum(theta[i] * self.info[i][j] * theta[j] for i in range(n) for j in range(n))
        return max(
            0.0, self.yy - 2.0 * sum(t * s for t, s in zip(theta, self.score, strict=True)) + quad
        )

    def is_valid(self) -> bool:
        n = self.n
        if len(self.info) != n or any(len(row) != n for row in self.info):
            return False
        if not (matrix_finite(self.info) and all_finite(self.score)):
            return False
        if not (math.isfinite(self.yy) and math.isfinite(self.weight)):
            return False
        if self.yy < 0.0 or self.weight < 0.0 or self.count < 0:
            return False
        for i in range(n):
            if self.info[i][i] < 0.0:
                return False
            for j in range(i + 1, n):
                a, b = self.info[i][j], self.info[j][i]
                if abs(a - b) > SYMMETRY_RTOL * max(1.0, abs(a), abs(b)):
                    return False
        return True

    def to_dict(self) -> dict:
        return {
            "info": [list(row) for row in self.info],
            "score": list(self.score),
            "yy": self.yy,
            "weight": self.weight,
            "count": self.count,
        }

    @classmethod
    def from_dict(cls, data: dict, n: int) -> NormalEquations:
        """Restore; malformed, nonfinite or asymmetric statistics raise ValueError."""
        stats = cls(
            [[float(v) for v in row] for row in data["info"]],
            [float(v) for v in data["score"]],
            float(data["yy"]),
            float(data["weight"]),
            int(data["count"]),
        )
        if stats.n != n or not stats.is_valid():
            raise ValueError("invalid normal equations")
        # A Gram matrix of [features, target] must be PSD even when the
        # regularizer could hide a negative direction in its feature block.
        joint = [[*row, s] for row, s in zip(stats.info, stats.score, strict=True)]
        joint.append([*stats.score, stats.yy])
        values, _ = jacobi_eigh(joint)
        scale = max(1.0, *(abs(v) for v in values))
        if not all_finite(values) or min(values) < -SYMMETRY_RTOL * scale:
            raise ValueError("nonphysical normal equations")
        return stats


@dataclass(frozen=True, slots=True)
class BoxRidgeSolution:
    """Posterior mode and Laplace covariance of a box-constrained ridge solve."""

    theta: tuple[float, ...]
    # Inverse Hessian of the regularized objective (parameter covariance under
    # the noise variance used for the solve; constraints ignored).
    covariance: tuple[tuple[float, ...], ...]
    at_bound: tuple[bool, ...]
    condition: float

    def variance(self, phi: Sequence[float]) -> float:
        n = len(self.theta)
        return max(
            0.0,
            sum(phi[i] * self.covariance[i][j] * phi[j] for i in range(n) for j in range(n)),
        )

    def predict(self, phi: Sequence[float]) -> float:
        return sum(t * x for t, x in zip(self.theta, phi, strict=True))


def solve_box_ridge(
    stats: NormalEquations,
    *,
    noise_var: float,
    prior_mean: Sequence[float],
    prior_precision: Sequence[float],
    lower: Sequence[float],
    upper: Sequence[float],
) -> BoxRidgeSolution | None:
    """argmin Σw(y-φθ)²/σ² + Σp(θ-μ)²  s.t.  lower ≤ θ ≤ upper.

    Primal active-set method on the SPD Hessian H = A/σ² + diag(p): every
    iterate stays feasible, a blocking bound joins the active set, and a
    bound leaves it only when its KKT multiplier has the wrong sign. Exact
    for a convex QP of this size. Returns None when H is not positive
    definite or any intermediate is nonfinite.
    """
    n = stats.n
    if not (math.isfinite(noise_var) and noise_var > 0.0):
        return None
    hess = [
        [stats.info[i][j] / noise_var + (prior_precision[i] if i == j else 0.0) for j in range(n)]
        for i in range(n)
    ]
    grad0 = [stats.score[i] / noise_var + prior_precision[i] * prior_mean[i] for i in range(n)]
    if not (matrix_finite(hess) and all_finite(grad0)):
        return None
    covariance = inverse_spd(hess)
    if covariance is None:
        return None
    x = [min(max(float(prior_mean[i]), lower[i]), upper[i]) for i in range(n)]
    active: dict[int, float] = {}
    tol = 1e-12 * (1.0 + max(abs(g) for g in grad0))
    converged = False
    for _ in range(8 * n + 16):
        free = [i for i in range(n) if i not in active]
        if free:
            sub = [[hess[i][j] for j in free] for i in free]
            rhs = [grad0[i] - sum(hess[i][j] * x[j] for j in active) for i in free]
            low = cholesky(sub)
            if low is None:
                return None
            target = cho_solve(low, rhs)
            alpha = 1.0
            blocking: tuple[int, float] | None = None
            for pos, i in enumerate(free):
                step = target[pos] - x[i]
                if step < 0.0 and target[pos] < lower[i]:
                    a = (lower[i] - x[i]) / step
                    if a < alpha:
                        alpha, blocking = a, (i, lower[i])
                elif step > 0.0 and target[pos] > upper[i]:
                    a = (upper[i] - x[i]) / step
                    if a < alpha:
                        alpha, blocking = a, (i, upper[i])
            alpha = max(0.0, alpha)
            for pos, i in enumerate(free):
                x[i] += alpha * (target[pos] - x[i])
            if blocking is not None:
                active[blocking[0]] = blocking[1]
                x[blocking[0]] = blocking[1]
                continue
        # Gradient of ½θᵀHθ - gᵀθ; at a lower bound it must be ≥ 0, upper ≤ 0.
        gradient = {i: sum(hess[i][j] * x[j] for j in range(n)) - grad0[i] for i in active}
        release: int | None = None
        worst = tol
        for i, bound in active.items():
            violation = -gradient[i] if bound == lower[i] else gradient[i]
            if violation > worst:
                worst, release = violation, i
        if release is None:
            converged = True
            break
        del active[release]
    if not converged or not all_finite(x):
        return None
    try:
        eig, _ = jacobi_eigh(hess)
    except ValueError:
        return None
    if min(eig) <= 0.0:
        return None
    return BoxRidgeSolution(
        theta=tuple(x),
        covariance=tuple(tuple(row) for row in covariance),
        at_bound=tuple(i in active for i in range(n)),
        condition=max(eig) / min(eig),
    )
