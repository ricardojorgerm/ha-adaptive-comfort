"""Tiny dense linear algebra kernels for the pure-Python model (no numpy).

Every system in the model has fewer than ~20 unknowns, so nested lists are
adequate and keep the integration dependency-free. This module holds only
mathematical kernels:

* cyclic Jacobi eigendecomposition of small symmetric matrices,
* numerically stable phi-functions for exact exponential integrators,
* Cholesky factorisation / solves for small regularised least squares,
* a bounded Levenberg-Marquardt MAP solver with identifiability reporting.

Nothing here knows about rooms, heads or Home Assistant.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from .numeric import all_finite

Matrix = list[list[float]]
Vector = list[float]

# Series threshold for the phi-functions: below this |z| the closed forms
# lose digits to cancellation, the Taylor series converges in < 20 terms.
_PHI_SERIES_MAX = 0.5
_PHI_SERIES_TERMS = 18


def zeros(n: int, m: int | None = None) -> Matrix:
    return [[0.0] * (n if m is None else m) for _ in range(n)]


def identity(n: int) -> Matrix:
    return [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]


def mat_vec(a: Sequence[Sequence[float]], x: Sequence[float]) -> Vector:
    return [math.fsum(row[j] * x[j] for j in range(len(x))) for row in a]


def mat_mul(a: Sequence[Sequence[float]], b: Sequence[Sequence[float]]) -> Matrix:
    m = len(b[0]) if b else 0
    k = len(b)
    return [[math.fsum(row[t] * b[t][j] for t in range(k)) for j in range(m)] for row in a]


def transpose(a: Sequence[Sequence[float]]) -> Matrix:
    if not a:
        return []
    return [[a[i][j] for i in range(len(a))] for j in range(len(a[0]))]


def symmetrize(a: Sequence[Sequence[float]]) -> Matrix:
    n = len(a)
    return [[0.5 * (a[i][j] + a[j][i]) for j in range(n)] for i in range(n)]


def matrix_finite(a: Sequence[Sequence[float]]) -> bool:
    return all(all_finite(row) for row in a)


def jacobi_eigh(
    a: Sequence[Sequence[float]],
    *,
    tol: float = 1e-14,
    max_sweeps: int = 64,
) -> tuple[Vector, Matrix]:
    """Eigendecomposition of a symmetric matrix by cyclic Jacobi rotations.

    Returns ``(w, v)`` with ``a = v · diag(w) · vᵀ`` and eigenvectors in the
    *columns* of ``v``. Raises ``ValueError`` for non-square, non-finite or
    non-symmetric input, and when the sweep budget is exhausted.
    """
    n = len(a)
    if any(len(row) != n for row in a):
        raise ValueError("jacobi_eigh needs a square matrix")
    m = [list(map(float, row)) for row in a]
    if not matrix_finite(m):
        raise ValueError("jacobi_eigh got non-finite entries")
    scale = max((abs(x) for row in m for x in row), default=0.0)
    for i in range(n):
        for j in range(i + 1, n):
            if abs(m[i][j] - m[j][i]) > 1e-9 * max(scale, 1.0):
                raise ValueError("jacobi_eigh needs a symmetric matrix")
    v = identity(n)
    if n <= 1 or scale == 0.0:
        return [m[i][i] for i in range(n)], v
    for _ in range(max_sweeps):
        off = math.fsum(m[i][j] * m[i][j] for i in range(n) for j in range(i + 1, n))
        if off <= (tol * scale) ** 2:
            return [m[i][i] for i in range(n)], v
        for p in range(n - 1):
            for q in range(p + 1, n):
                apq = m[p][q]
                if abs(apq) <= 1e-300:
                    continue
                theta = (m[q][q] - m[p][p]) / (2.0 * apq)
                t = math.copysign(1.0, theta) / (abs(theta) + math.sqrt(theta * theta + 1.0))
                c = 1.0 / math.sqrt(t * t + 1.0)
                s = t * c
                for k in range(n):
                    mkp, mkq = m[k][p], m[k][q]
                    m[k][p] = c * mkp - s * mkq
                    m[k][q] = s * mkp + c * mkq
                for k in range(n):
                    mpk, mqk = m[p][k], m[q][k]
                    m[p][k] = c * mpk - s * mqk
                    m[q][k] = s * mpk + c * mqk
                for k in range(n):
                    vkp, vkq = v[k][p], v[k][q]
                    v[k][p] = c * vkp - s * vkq
                    v[k][q] = s * vkp + c * vkq
    raise ValueError("jacobi_eigh did not converge")


def _phi_series(z: float, k: int) -> float:
    """sum_{j>=0} z^j / (j + k)!"""
    term = 1.0 / math.factorial(k)
    total = term
    for j in range(1, _PHI_SERIES_TERMS):
        term *= z / (j + k)
        total += term
    return total


def phi1(z: float) -> float:
    """(e^z - 1) / z, stable at 0 (value 1)."""
    if abs(z) < _PHI_SERIES_MAX:
        return _phi_series(z, 1)
    return math.expm1(z) / z


def phi2(z: float) -> float:
    """(e^z - 1 - z) / z², stable at 0 (value 1/2)."""
    if abs(z) < _PHI_SERIES_MAX:
        return _phi_series(z, 2)
    return (math.expm1(z) - z) / (z * z)


def phi3(z: float) -> float:
    """(e^z - 1 - z - z²/2) / z³, stable at 0 (value 1/6)."""
    if abs(z) < _PHI_SERIES_MAX:
        return _phi_series(z, 3)
    return (math.expm1(z) - z - 0.5 * z * z) / (z * z * z)


def exp_convolution(mu: float, nu: float, h: float) -> float:
    """∫₀ʰ e^{-mu (h - s)} e^{-nu s} ds for mu, nu ≥ 0, stable when mu ≈ nu."""
    d = (mu - nu) * h
    if abs(d) < _PHI_SERIES_MAX:
        return math.exp(-mu * h) * h * phi1(d)
    return (math.exp(-nu * h) - math.exp(-mu * h)) / (mu - nu)


def cholesky(a: Sequence[Sequence[float]]) -> Matrix | None:
    """Lower Cholesky factor of a symmetric positive-definite matrix, or None."""
    n = len(a)
    low = zeros(n)
    for i in range(n):
        for j in range(i + 1):
            s = a[i][j] - math.fsum(low[i][k] * low[j][k] for k in range(j))
            if i == j:
                if not math.isfinite(s) or s <= 0.0:
                    return None
                low[i][i] = math.sqrt(s)
            else:
                low[i][j] = s / low[j][j]
    return low


def cho_solve(low: Sequence[Sequence[float]], b: Sequence[float]) -> Vector:
    n = len(low)
    y = [0.0] * n
    for i in range(n):
        y[i] = (b[i] - math.fsum(low[i][k] * y[k] for k in range(i))) / low[i][i]
    x = [0.0] * n
    for i in reversed(range(n)):
        x[i] = (y[i] - math.fsum(low[k][i] * x[k] for k in range(i + 1, n))) / low[i][i]
    return x


def solve_spd(a: Sequence[Sequence[float]], b: Sequence[float]) -> Vector | None:
    low = cholesky(a)
    if low is None:
        return None
    x = cho_solve(low, b)
    return x if all_finite(x) else None


def inverse_spd(a: Sequence[Sequence[float]]) -> Matrix | None:
    low = cholesky(a)
    if low is None:
        return None
    n = len(a)
    cols = [cho_solve(low, [1.0 if i == j else 0.0 for i in range(n)]) for j in range(n)]
    inv = transpose(cols)
    return symmetrize(inv) if matrix_finite(inv) else None


def correlation(a: Sequence[Sequence[float]], i: int, j: int) -> float:
    """Correlation implied by entries of a (cross-)moment matrix."""
    den = math.sqrt(max(a[i][i], 0.0) * max(a[j][j], 0.0))
    if den <= 0.0:
        return 1.0
    return max(-1.0, min(1.0, a[i][j] / den))


@dataclass(frozen=True)
class MapEstimate:
    """Bounded MAP solution of a small nonlinear least-squares problem.

    ``information`` is the data-only Fisher information (JᵀJ/sigma²) at the
    solution; ``identified`` marks parameters whose data information is
    large against the prior (others were left at the prior mean).
    """

    x: tuple[float, ...]
    cost: float
    prior_cost: float
    information: tuple[tuple[float, ...], ...]
    identified: tuple[bool, ...]
    iterations: int
    converged: bool


def map_levenberg_marquardt(
    residuals: Callable[[Sequence[float]], Sequence[float] | None],
    prior_mean: Sequence[float],
    prior_precision: Sequence[float],
    lower: Sequence[float],
    upper: Sequence[float],
    *,
    free: Sequence[bool] | None = None,
    sigma: float = 1.0,
    max_iterations: int = 8,
    fd_step: float = 1e-3,
    identify_ratio: float = 0.25,
    degenerate_corr: float = 0.97,
    tie_groups: Sequence[tuple[int, int]] = (),
) -> MapEstimate | None:
    """Minimise Σ(r/sigma)² + Σ p_i (x_i - m_i)² by bounded Levenberg-Marquardt.

    ``residuals`` returns the residual vector for a parameter vector (or None
    when that vector is infeasible). Jacobians are forward differences of the
    *same* function. Parameters with ``free=False`` stay at the prior mean.
    ``tie_groups`` lists pairs whose Jacobian columns may be degenerate
    (e.g. delay vs ramp): when their correlation exceeds ``degenerate_corr``
    the second member is frozen at its prior so an effective kernel is fitted
    instead of an arbitrary split. Returns None when no finite evaluation
    exists at the prior.
    """
    n = len(prior_mean)
    if not (len(prior_precision) == len(lower) == len(upper) == n):
        raise ValueError("map_levenberg_marquardt dimension mismatch")
    active = list(free) if free is not None else [True] * n
    sigma2 = max(sigma, 1e-9) ** 2

    def clamp(x: Sequence[float]) -> list[float]:
        return [min(max(v, lo), hi) for v, lo, hi in zip(x, lower, upper, strict=True)]

    def cost(x: Sequence[float]) -> tuple[float, float] | None:
        r = residuals(x)
        if r is None or not all_finite(r):
            return None
        data = math.fsum(v * v for v in r) / sigma2
        prior = math.fsum(
            prior_precision[i] * (x[i] - prior_mean[i]) ** 2 for i in range(n) if active[i]
        )
        return data, prior

    def jacobian(x: list[float], r0: Sequence[float]) -> list[list[float]] | None:
        cols: list[list[float]] = []
        for i in range(n):
            if not active[i]:
                cols.append([0.0] * len(r0))
                continue
            step = fd_step * max(1.0, abs(x[i]))
            xp = list(x)
            xp[i] = x[i] + step
            if xp[i] > upper[i]:
                xp[i] = x[i] - step
                step = -step
            rp = residuals(xp)
            if rp is None or not all_finite(rp):
                return None
            cols.append([(a - b) / step for a, b in zip(rp, r0, strict=True)])
        return cols

    x = clamp(prior_mean)
    base = cost(x)
    if base is None:
        return None
    current = base
    damping = 1e-3
    iterations = 0
    converged = False
    info: list[list[float]] = zeros(n)
    for iterations in range(1, max_iterations + 1):  # noqa: B007
        r0 = residuals(x)
        if r0 is None:
            break
        cols = jacobian(x, r0)
        if cols is None:
            break
        info = [
            [
                math.fsum(a * b for a, b in zip(cols[i], cols[j], strict=True)) / sigma2
                for j in range(n)
            ]
            for i in range(n)
        ]
        for i, j in tie_groups:
            if active[i] and active[j] and abs(correlation(info, i, j)) > degenerate_corr:
                active[j] = False
                x[j] = min(max(prior_mean[j], lower[j]), upper[j])
        grad = [
            (
                math.fsum(c * r for c, r in zip(cols[i], r0, strict=True)) / sigma2
                + prior_precision[i] * (x[i] - prior_mean[i])
            )
            if active[i]
            else 0.0
            for i in range(n)
        ]
        improved = False
        for _ in range(6):
            hess = [
                [
                    (info[i][j] + (prior_precision[i] if i == j else 0.0))
                    if active[i] and active[j]
                    else (1.0 if i == j else 0.0)
                    for j in range(n)
                ]
                for i in range(n)
            ]
            for i in range(n):
                hess[i][i] *= 1.0 + damping
                hess[i][i] += 1e-12
            delta = solve_spd(hess, [-g for g in grad])
            if delta is None:
                damping *= 10.0
                continue
            trial = clamp([x[i] + (delta[i] if active[i] else 0.0) for i in range(n)])
            trial_cost = cost(trial)
            if trial_cost is not None and sum(trial_cost) < sum(current) - 1e-12:
                step_size = max((abs(a - b) for a, b in zip(trial, x, strict=True)), default=0.0)
                x, current = trial, trial_cost
                damping = max(damping / 10.0, 1e-9)
                improved = True
                if step_size < 1e-6:
                    converged = True
                break
            damping *= 10.0
        if not improved or converged:
            converged = converged or not improved
            break
    identified = tuple(
        active[i] and info[i][i] >= identify_ratio * max(prior_precision[i], 1e-12)
        for i in range(n)
    )
    final = [
        x[i] if identified[i] else min(max(prior_mean[i], lower[i]), upper[i]) for i in range(n)
    ]
    final_cost = cost(final)
    if final_cost is None:
        return None
    return MapEstimate(
        x=tuple(final),
        cost=final_cost[0],
        prior_cost=base[0],
        information=tuple(tuple(row) for row in info),
        identified=identified,
        iterations=iterations,
        converged=converged,
    )
