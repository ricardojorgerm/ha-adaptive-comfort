"""Post-run residual decay: when the plant's last run no longer biases passive rates.

Once every head in the house falls silent, a room's reading is its passive
drift plus whatever the run left behind: its own coil and supply air, the
air-to-fabric disequilibrium, or a sibling's residual heat arriving by
mixing. Over the minutes a settle spans, the drift is a line and the
residual one exponential of either sign (decaying delivery leaves
``B < 0`` after heating, overheated air relaxing ``B > 0``):

    T(t) = a + s·t + B·exp(-t/τ),    τ ∈ [TAU_MIN_S, TAU_MAX_S]

``TAU_MAX_S`` is the fast time constant the fixed settle already assumes
(``thermal_intervals.PASSIVE_SETTLE_S`` = 3 τ_max). This record measures
how much residual is actually left instead of waiting 3 τ_max blind.

For every τ on a log grid, linear least squares over the room's own
reports gives (a, s, B) and the standard error of B. Every τ the data do
not reject (profile ``SSE_τ - SSE_min ≤ Z_TAU²·σ²``, the set widened by one
grid point each side) bounds the residual rate still in the reading at
instant t by ``(|B| + Z·se_B)·exp(-t/τ)/τ``; the verdict takes the worst.
σ² is the best fit's residual variance, floored at the sensor's own
quantization (``q²/12``, ``q`` the common divisor of its reported steps,
never finer than ``MIN_RESOLUTION_K``) and inflated for lag-1 correlated
residuals. A 0.1 K sensor therefore needs a long, clearly decayed record;
a fine one can qualify inside a short cycle. No precision is assumed that
the sensor has not shown.

Settled only when *all* hold (the diagnostic reason otherwise):

* ``dwell``       at least ``MIN_DWELL_S`` since the plant fell silent
* ``few_reports`` at least ``MIN_REPORTS`` distinct reports after
  ``FIT_SKIP_S`` (a report at the silent instant may still be the run-on's)
* ``flat``        the reading changed (a stuck or silent sensor is no evidence)
* ``slow_tail``   no slower exponential (τ up to 4 τ_max) that the data do
  not reject shows a significant amplitude (``|B| > Z·se_B``) still worth
  more than the tolerance: a visible lingering tail breaks the τ_max
  assumption, and a fast fit must not explain it away
* ``residual``    the worst unrejected residual rate ≤ ``RATE_TOL_K_H``

Tails slower than τ_max that the record cannot see (amplitude within the
noise, or τ beyond 4 τ_max, indistinguishable from drift) are outside both
this test and the fixed settle's assumption.

A verdict on instant t may use reports after t (an interval is judged at
its close); the earliest settled instant latches for the quiet period.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from itertools import pairwise

from .linalg import inverse_spd, mat_vec

TAU_MIN_S = 120.0
TAU_MAX_S = 900.0  # fast air / coil / supply time constant, as the fixed settle assumes
SLOW_TAU_S = (1350.0, 1800.0, 2700.0, 3600.0)  # lingering tails, refused when visible
TAU_GRID_POINTS = 9
FIT_SKIP_S = 60.0
MIN_DWELL_S = TAU_MAX_S  # see at least one full fast time constant before release
MIN_REPORTS = 12
MAX_REPORTS = 270  # a 45 min fixed settle at 10 s reports
RATE_TOL_K_H = 0.1  # what three τ_max leave of a ~2 K/h post-stop transient
MIN_RESOLUTION_K = 1e-3  # no sensor is trusted finer than this, however it reports
Z = 2.0  # amplitude confidence
Z_TAU = 3.3  # roughly 0.1% two-sided per look, since each minute tests again
_MAX_RHO = 0.8  # caps the correlation inflation at 9x

_TAU_GRID_S = tuple(
    TAU_MIN_S * (TAU_MAX_S / TAU_MIN_S) ** (i / (TAU_GRID_POINTS - 1))
    for i in range(TAU_GRID_POINTS)
)


class TailReason(StrEnum):
    DECAYED = "decayed"
    DWELL = "dwell"
    FEW_REPORTS = "few_reports"
    FLAT = "flat"
    SLOW_TAIL = "slow_tail"
    RESIDUAL = "residual"


@dataclass(frozen=True, slots=True)
class TailVerdict:
    reason: TailReason
    residual_k_per_h: float | None = None  # worst unrejected residual rate at the instant
    tau_s: float | None = None  # best fast fit, or the lingering tail that refused

    @property
    def settled(self) -> bool:
        return self.reason is TailReason.DECAYED


@dataclass(frozen=True, slots=True)
class _Fit:
    tau_s: float
    sse: float
    tail_k: float  # B at the fit origin
    tail_var: float  # (XᵀX)⁻¹ entry of B: se_B² = σ²·tail_var
    residuals: tuple[float, ...]


def _fit(times_h: Sequence[float], temps: Sequence[float], tau_s: float) -> _Fit | None:
    """Least squares of T = a + s·t + B·exp(-t/τ)."""
    tau_h = tau_s / 3600.0
    rows = [(1.0, t, math.exp(-t / tau_h)) for t in times_h]
    gram = [[math.fsum(r[i] * r[j] for r in rows) for j in range(3)] for i in range(3)]
    inverse = inverse_spd(gram)
    if inverse is None:
        return None
    moments = [math.fsum(r[i] * y for r, y in zip(rows, temps, strict=True)) for i in range(3)]
    coef = mat_vec(inverse, moments)
    residuals = tuple(
        y - math.fsum(c * x for c, x in zip(coef, r, strict=True))
        for r, y in zip(rows, temps, strict=True)
    )
    return _Fit(tau_s, math.fsum(e * e for e in residuals), coef[2], inverse[2][2], residuals)


def _correlation_inflation(residuals: Sequence[float]) -> float:
    """Variance inflation (1 + rho)/(1 - rho) for lag-1 correlated (quantized) residuals."""
    energy = math.fsum(e * e for e in residuals)
    if energy <= 0.0:
        return 1.0
    rho = math.fsum(a * b for a, b in pairwise(residuals)) / energy
    rho = min(max(rho, 0.0), _MAX_RHO)
    return (1.0 + rho) / (1.0 - rho)


def _resolution_k(temps: Sequence[float]) -> float | None:
    """The sensor's reporting quantum: the common divisor of its steps; None when flat.

    A drifting room steps several quanta per report, so the smallest step
    overstates the quantum. Steps that share no divisor above
    ``MIN_RESOLUTION_K`` (an unquantized or rescaled sensor) fall back to it,
    and the residual scatter then sets the noise.
    """
    quantum = None
    for a, b in pairwise(temps):
        step = abs(b - a)
        if step == 0.0:
            continue
        quantum = step if quantum is None else _common_divisor(quantum, step)
        if quantum <= MIN_RESOLUTION_K:
            return MIN_RESOLUTION_K
    return quantum


def _common_divisor(a: float, b: float) -> float:
    """Euclid on floats, treating remainders within a quarter of the floor as exact."""
    tol = 0.25 * MIN_RESOLUTION_K
    a, b = max(a, b), min(a, b)
    while b > tol:
        r = math.fmod(a, b)
        a, b = b, (0.0 if r < tol or b - r < tol else r)
    return a


class TailDecay:
    """Room reports since the plant fell silent, and whether the residual has decayed."""

    def __init__(self, quiet_ts: float) -> None:
        self.quiet_ts = quiet_ts
        self.settled_ts: float | None = None
        self.last: TailVerdict | None = None
        self._times_h: list[float] = []
        self._temps: list[float] = []
        self._last_report_ts = -math.inf

    @property
    def reports(self) -> int:
        return len(self._temps)

    def observe(self, report_ts: float, temp_c: float) -> None:
        """One room report; repeats, values reported before the skip and non-finite skip.

        Collection stops once settled (the verdict latched) or full.
        """
        if self.settled_ts is not None or len(self._temps) >= MAX_REPORTS:
            return
        if not (math.isfinite(report_ts) and math.isfinite(temp_c)):
            return
        if report_ts <= self._last_report_ts or report_ts < self.quiet_ts + FIT_SKIP_S:
            return
        self._last_report_ts = report_ts
        self._times_h.append((report_ts - self.quiet_ts - FIT_SKIP_S) / 3600.0)
        self._temps.append(temp_c)

    def settled_at(self, ts: float) -> bool:
        return self.settled_ts is not None and ts >= self.settled_ts

    def evaluate(self, at_ts: float) -> TailVerdict:
        """Verdict on the residual left at ``at_ts``, from every report so far.

        Reports after ``at_ts`` (an interval judged at its close) pin the tail
        down better. The earliest settled instant latches: each plausible
        tail only decays after it.
        """
        if self.settled_at(at_ts):
            return self.last
        verdict = self._verdict(at_ts)
        if verdict.settled:
            self.settled_ts = at_ts
        if self.settled_ts is None or verdict.settled:
            self.last = verdict
        return verdict

    def _verdict(self, ts: float) -> TailVerdict:
        if ts - self.quiet_ts < MIN_DWELL_S:
            return TailVerdict(TailReason.DWELL)
        n = len(self._temps)
        if n < MIN_REPORTS:
            return TailVerdict(TailReason.FEW_REPORTS)
        resolution = _resolution_k(self._temps)
        if resolution is None:
            return TailVerdict(TailReason.FLAT)
        fits = [f for tau in _TAU_GRID_S if (f := _fit(self._times_h, self._temps, tau))]
        slow = [f for tau in SLOW_TAU_S if (f := _fit(self._times_h, self._temps, tau))]
        if not fits:
            return TailVerdict(TailReason.FEW_REPORTS)
        best = min(fits, key=lambda f: f.sse)
        sigma2 = max(resolution**2 / 12.0, best.sse / (n - 4))
        sigma2 *= _correlation_inflation(best.residuals)
        plausible = best.sse + Z_TAU * Z_TAU * sigma2
        at_s = ts - self.quiet_ts - FIT_SKIP_S

        def rate(fit: _Fit, amplitude_k: float) -> float:
            return amplitude_k * math.exp(-at_s / fit.tau_s) * 3600.0 / fit.tau_s

        def spread(fit: _Fit) -> float:
            return Z * math.sqrt(sigma2 * fit.tail_var)

        visible = [f for f in slow if f.sse <= plausible and abs(f.tail_k) > spread(f)]
        lingering = max(visible, key=lambda f: rate(f, abs(f.tail_k)), default=None)
        if lingering is not None and rate(lingering, abs(lingering.tail_k)) > RATE_TOL_K_H:
            left = rate(lingering, abs(lingering.tail_k))
            return TailVerdict(TailReason.SLOW_TAIL, left, lingering.tau_s)
        # The grid brackets every plausible τ, so a sharp profile between two
        # grid points still bounds the tail at both of its neighbours.
        index = [i for i, f in enumerate(fits) if f.sse <= plausible]
        bracket = fits[max(index[0] - 1, 0) : index[-1] + 2]
        residual = max(rate(f, abs(f.tail_k) + spread(f)) for f in bracket)
        reason = TailReason.DECAYED if residual <= RATE_TOL_K_H else TailReason.RESIDUAL
        return TailVerdict(reason, residual, best.tau_s)

    def diagnostics(self) -> dict:
        last = self.last
        return {
            "quiet_ts": self.quiet_ts,
            "reports": self.reports,
            "settled_ts": self.settled_ts,
            "reason": None if last is None else last.reason.value,
            "residual_k_per_h": None if last is None else last.residual_k_per_h,
            "tau_s": None if last is None else last.tau_s,
        }
