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
Before raw learning, profile the interval's residual over fast decay
times for each possible slow time. This guards against a slow component
that still looks like drift on a short record.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, replace
from enum import StrEnum
from itertools import pairwise

from .linalg import inverse_spd, mat_vec

TAU_MIN_S = 120.0
TAU_MAX_S = 900.0  # fast air / coil / supply time constant, as the fixed settle assumes
# Lingering tails: when visible they block an early settle and join the τ grid
# that corrects the quiet period's intervals.
SLOW_TAU_S = (1350.0, 1800.0, 2700.0, 3600.0)
TAU_GRID_POINTS = 9
FIT_SKIP_S = 60.0
MIN_DWELL_S = TAU_MAX_S  # see at least one full fast time constant before release
MIN_REPORTS = 12
# The record follows the whole quiet period, not a fixed settle: a slow room
# keeps correcting its intervals for as long as its tail can be seen.
MAX_RECORD_S = 3 * 3600.0
MIN_REPORT_SPACING_S = 30.0
# Reports after a settle needed before a slow tail may take it back.
WITHDRAW_WINDOW_S = 1200.0
MAX_REPORTS = int(MAX_RECORD_S / MIN_REPORT_SPACING_S)
RATE_TOL_K_H = 0.1  # what three τ_max leave of a ~2 K/h post-stop transient
# A settling interval may train the passive fit once its residual is known
# this well: half the 5 min interval noise the fit assumes before it learns.
RESIDUAL_MAX_SD_K_H = 0.25
MIN_RESOLUTION_K = 1e-3  # no sensor is trusted finer than this, however it reports
Z = 2.0  # amplitude confidence
Z_TAU = 3.3  # roughly 0.1% two-sided per look, since each minute tests again
Z_RAW = 2.58  # nominal two-sided 99% profile for a single residual rate
REFINEMENTS = 4  # bisect the fast grid around each slow mode's best fit
_MAX_RHO = 0.8  # caps the correlation inflation at 9x

_TAU_GRID_S = tuple(
    TAU_MIN_S * (TAU_MAX_S / TAU_MIN_S) ** (i / (TAU_GRID_POINTS - 1))
    for i in range(TAU_GRID_POINTS)
)
_FAST_GRID = tuple((tau,) for tau in _TAU_GRID_S)
# Coil and supply air decaying fast on top of furnishings and fabric decaying slowly.
_TWO_MODE_GRID = tuple((fast, slow) for fast in _TAU_GRID_S for slow in SLOW_TAU_S)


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
    """T = a + s·t + Σ B_k·exp(-t/τ_k) over one record: one fast mode, or fast plus slow."""

    taus_s: tuple[float, ...]
    sse: float
    amplitudes_k: tuple[float, ...]  # B_k at the fit origin
    amplitude_cov: tuple[tuple[float, ...], ...]  # (XᵀX)⁻¹ block of the B_k (times σ²)
    residuals: tuple[float, ...]

    @property
    def tau_s(self) -> float:
        return self.taus_s[-1]  # the slowest mode

    @property
    def tail_k(self) -> float:
        return self.amplitudes_k[-1]

    @property
    def tail_var(self) -> float:
        return self.amplitude_cov[-1][-1]

    def decays(self, t0_s: float, t1_s: float) -> tuple[float, ...]:
        """exp(-t1/τ) - exp(-t0/τ) per mode: the basis change each amplitude multiplies."""
        return tuple(math.exp(-t1_s / tau) - math.exp(-t0_s / tau) for tau in self.taus_s)

    def change(self, t0_s: float, t1_s: float) -> float:
        """Residual temperature change (K) between two instants of the record."""
        return math.fsum(
            b * d for b, d in zip(self.amplitudes_k, self.decays(t0_s, t1_s), strict=True)
        )

    def change_var(self, t0_s: float, t1_s: float) -> float:
        """dᵀ(XᵀX)⁻¹d of that change, to be scaled by σ²."""
        d = self.decays(t0_s, t1_s)
        cov = self.amplitude_cov
        return math.fsum(d[i] * cov[i][j] * d[j] for i in range(len(d)) for j in range(len(d)))

    def rate(self, at_s: float, amplitude_k: float) -> float:
        """Residual rate (K/h) an amplitude of the slowest mode still drives at an instant."""
        return amplitude_k * math.exp(-at_s / self.tau_s) * 3600.0 / self.tau_s


@dataclass(frozen=True, slots=True)
class _Analysis:
    best: _Fit
    bracket: tuple[_Fit, ...]  # every τ the data do not reject (widened one grid point in 1-D)
    sigma2: float
    plausible: float  # SSE bound of the τ the data do not reject
    fits: tuple[_Fit, ...]

    def spread(self, fit: _Fit) -> float:
        return Z * math.sqrt(self.sigma2 * fit.tail_var)

    def residual(self, start_s: float, end_s: float) -> Residual | str:
        """Mean residual rate over seconds since the plant fell silent."""
        t0, t1 = start_s - FIT_SKIP_S, end_s - FIT_SKIP_S
        if t0 < 0.0 or t1 <= t0:
            return "before_record"
        dt_h = (t1 - t0) / 3600.0
        best = self.best
        rate = best.change(t0, t1) / dt_h
        amplitude_var = self.sigma2 * best.change_var(t0, t1) / (dt_h * dt_h)
        spread = max(abs(f.change(t0, t1) / dt_h - rate) for f in self.bracket)
        variance = amplitude_var + spread * spread
        if variance > RESIDUAL_MAX_SD_K_H**2:
            return "residual_uncertain"
        return Residual(rate, variance, start_s)


@dataclass(frozen=True, slots=True)
class Residual:
    """The run's leftover in one interval: mean rate (K/h) and its variance ((K/h)^2)."""

    rate_k_per_h: float
    variance: float
    age_s: float  # interval start, seconds after the plant fell silent
    raw_bound_k_per_h: float | None = None

    @property
    def raw_safe(self) -> bool:
        return self.raw_bound_k_per_h is not None and 0 <= self.raw_bound_k_per_h <= RATE_TOL_K_H


def _fit(times_h: Sequence[float], temps: Sequence[float], *taus_s: float) -> _Fit | None:
    """Least squares of T = a + s·t + Σ B_k·exp(-t/τ_k)."""
    rates = [3600.0 / tau for tau in taus_s]
    rows = [(1.0, t, *(math.exp(-t * r) for r in rates)) for t in times_h]
    k = len(rows[0]) if rows else 2 + len(taus_s)
    gram = [[math.fsum(row[i] * row[j] for row in rows) for j in range(k)] for i in range(k)]
    inverse = inverse_spd(gram)
    if inverse is None:
        return None
    moments = [math.fsum(row[i] * y for row, y in zip(rows, temps, strict=True)) for i in range(k)]
    coef = mat_vec(inverse, moments)
    residuals = tuple(
        y - math.fsum(c * x for c, x in zip(coef, row, strict=True))
        for row, y in zip(rows, temps, strict=True)
    )
    tail = range(2, k)
    return _Fit(
        tuple(taus_s),
        math.fsum(e * e for e in residuals),
        tuple(coef[i] for i in tail),
        tuple(tuple(inverse[i][j] for j in tail) for i in tail),
        residuals,
    )


def _correlation_inflation(residuals: Sequence[float]) -> float:
    """Variance inflation (1 + rho)/(1 - rho) for lag-1 correlated (quantized) residuals."""
    energy = math.fsum(e * e for e in residuals)
    if energy <= 0.0:
        return 1.0
    rho = math.fsum(a * b for a, b in pairwise(residuals)) / energy
    rho = min(max(rho, 0.0), _MAX_RHO)
    return (1.0 + rho) / (1.0 - rho)


def _noise_variance(fit: _Fit, resolution: float) -> float:
    dof = len(fit.residuals) - 2 - 2 * len(fit.taus_s)
    return max(resolution**2 / 12.0, fit.sse / dof) * _correlation_inflation(fit.residuals)


def _raw_bound(profile: Sequence[tuple[_Fit, float]], t0: float, t1: float) -> float:
    """Largest absolute interval rate consistent with the residual profile."""
    dt_h = (t1 - t0) / 3600.0
    return max(
        (abs(fit.change(t0, t1)) + math.sqrt(budget * max(0.0, fit.change_var(t0, t1)))) / dt_h
        for fit, budget in profile
    )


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
        self.withdrawn = 0  # settled verdicts a longer record took back
        self.last: TailVerdict | None = None
        self._times_h: list[float] = []
        self._temps: list[float] = []
        self._last_report_ts = -math.inf

    @property
    def reports(self) -> int:
        return len(self._temps)

    def observe(self, report_ts: float, temp_c: float) -> None:
        """One room report; repeats, values reported before the skip and non-finite skip.

        Collection continues after a settled verdict, so a slow tail that only
        shows on a longer record can still withdraw it, and stops when full.
        Reports closer than ``MIN_REPORT_SPACING_S`` are thinned so a long
        record stays cheap to fit.
        """
        if len(self._temps) >= MAX_REPORTS:
            return
        if not (math.isfinite(report_ts) and math.isfinite(temp_c)):
            return
        if report_ts < self.quiet_ts + FIT_SKIP_S:
            return
        if report_ts - self._last_report_ts < MIN_REPORT_SPACING_S:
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
        fast tail only decays after it. A slow tail that a longer record
        shows withdraws the latch.
        """
        if self.settled_at(at_ts):
            lingering = self._premature()
            if lingering is None:
                return self.last
            self.settled_ts, self.withdrawn = None, self.withdrawn + 1
            self.last = lingering
            return lingering
        verdict = self._verdict(at_ts)
        if verdict.settled:
            self.settled_ts = at_ts
        if self.settled_ts is None or verdict.settled:
            self.last = verdict
        return verdict

    def _analysis(self, grid: Sequence[tuple[float, ...]]) -> _Analysis | TailReason:
        """Fits of every report over a grid of mode sets, or why none can be trusted yet."""
        n = len(self._temps)
        if n < MIN_REPORTS:
            return TailReason.FEW_REPORTS
        resolution = _resolution_k(self._temps)
        if resolution is None:
            return TailReason.FLAT
        fits = [f for taus in grid if (f := _fit(self._times_h, self._temps, *taus))]
        if not fits:
            return TailReason.FEW_REPORTS
        best = min(fits, key=lambda f: f.sse)
        sigma2 = _noise_variance(best, resolution)
        plausible = best.sse + Z_TAU * Z_TAU * sigma2
        index = [i for i, f in enumerate(fits) if f.sse <= plausible]
        if len(best.taus_s) == 1:
            # A 1-D grid brackets every plausible τ, so a sharp profile between
            # two grid points still bounds the tail at both of its neighbours.
            bracket = tuple(fits[max(index[0] - 1, 0) : index[-1] + 2])
        else:
            # At a coarse grid edge a single slow time constant can win
            # narrowly and suggest unrealistically precise drift. Include
            # its neighbours at the same fast time constant as in 1-D.
            neighbours = set()
            for i in index:
                fast, slow = fits[i].taus_s
                j = SLOW_TAU_S.index(slow)
                neighbours.update((fast, t) for t in SLOW_TAU_S[max(0, j - 1) : j + 2])
            bracket = tuple(f for f in fits if f.taus_s in neighbours)
        return _Analysis(best, bracket, sigma2, plausible, tuple(fits))

    def _raw_profile(self, analysis: _Analysis) -> list[tuple[_Fit, float]]:
        """Profile the remaining heat separately under every slow time constant.

        For a fixed pair of decay times the least-squares cost of changing
        the interval temperature by delta is delta² / change_var. A pair
        already above the minimum SSE has less of the confidence region
        left for that change. Keep even the least favourable slow mode.
        Refine the fast time locally so a coil between grid points cannot
        masquerade as an opposing fabric contribution.
        """
        resolution = _resolution_k(self._temps)
        if resolution is None:
            return []
        profile = []
        for slow in SLOW_TAU_S:
            fits = [f for f in analysis.fits if f.tau_s == slow]
            if not fits:
                return []
            i = min(range(len(fits)), key=lambda j: fits[j].sse)
            best = fits[i]
            lo = fits[max(0, i - 1)].taus_s[0]
            hi = fits[min(len(fits) - 1, i + 1)].taus_s[0]
            for _ in range(REFINEMENTS):
                centre = best.taus_s[0]
                left, right = (lo + centre) / 2, (centre + hi) / 2
                for fast in (left, right):
                    if fast == centre:
                        continue
                    trial = _fit(self._times_h, self._temps, fast, slow)
                    if trial is None:
                        return []
                    fits.append(trial)
                    if trial.sse < best.sse:
                        best = trial
                if best.taus_s[0] < centre:
                    hi = centre
                elif best.taus_s[0] > centre:
                    lo = centre
                else:
                    lo, hi = left, right
            limit = best.sse + Z_RAW**2 * _noise_variance(best, resolution)
            profile.extend((f, limit - f.sse) for f in fits if f.sse <= limit)
        return profile

    def _lingering(self, fast: _Analysis) -> list[_Fit]:
        """Slow exponentials the data do not reject whose amplitude is significant."""
        slow = [f for tau in SLOW_TAU_S if (f := _fit(self._times_h, self._temps, tau))]
        return [f for f in slow if f.sse <= fast.plausible and abs(f.tail_k) > fast.spread(f)]

    def _late_fits(self) -> list[_Fit]:
        """Slow modes the reports since the settle show.

        Past the settle the fast modes are spent, so those reports must follow
        a line. Fabric that first looked like drift bends it: a slow mode that
        clearly beats the line, with a significant amplitude, is visible.
        """
        if self.settled_ts is None:
            return []
        start_h = (self.settled_ts - self.quiet_ts - FIT_SKIP_S) / 3600.0
        late = [(t, y) for t, y in zip(self._times_h, self._temps, strict=True) if t >= start_h]
        if len(late) < MIN_REPORTS or late[-1][0] - start_h < WITHDRAW_WINDOW_S / 3600.0:
            return []
        times, temps = [t for t, _ in late], [y for _, y in late]
        resolution = _resolution_k(temps)
        line = _fit(times, temps)
        if resolution is None or line is None:
            return []
        sigma2 = max(resolution**2 / 12.0, line.sse / (len(late) - 2))
        sigma2 *= _correlation_inflation(line.residuals)
        seen = []
        for tau in SLOW_TAU_S:
            fit = _fit(times, temps, tau)
            if fit is None or line.sse - fit.sse <= Z_TAU * Z_TAU * sigma2:
                continue
            if abs(fit.tail_k) > Z * math.sqrt(sigma2 * fit.tail_var):
                seen.append(fit)
        return seen

    def _premature(self) -> TailVerdict | None:
        """A late slow mode that was still worth more than the tolerance at the settle."""
        at_s = self.settled_ts - self.quiet_ts - FIT_SKIP_S
        worst = max(
            ((f.rate(at_s, abs(f.tail_k)), f.tau_s) for f in self._late_fits()), default=None
        )
        if worst is None or worst[0] <= RATE_TOL_K_H:
            return None
        return TailVerdict(TailReason.SLOW_TAIL, worst[0], worst[1])

    def _slow_tail(self, ts: float, fast: _Analysis | None = None) -> TailVerdict | None:
        """A visible slow tail still worth more than the tolerance at ``ts``."""
        fast = fast or self._analysis(_FAST_GRID)
        if isinstance(fast, TailReason):
            return None
        at_s = ts - self.quiet_ts - FIT_SKIP_S
        visible = self._lingering(fast)
        lingering = max(visible, key=lambda f: f.rate(at_s, abs(f.tail_k)), default=None)
        if lingering is None:
            return None
        left = lingering.rate(at_s, abs(lingering.tail_k))
        if left <= RATE_TOL_K_H:
            return None
        return TailVerdict(TailReason.SLOW_TAIL, left, lingering.tau_s)

    def _verdict(self, ts: float) -> TailVerdict:
        if ts - self.quiet_ts < MIN_DWELL_S:
            return TailVerdict(TailReason.DWELL)
        fast = self._analysis(_FAST_GRID)
        if isinstance(fast, TailReason):
            return TailVerdict(fast)
        at_s = ts - self.quiet_ts - FIT_SKIP_S
        residual = max(f.rate(at_s, abs(f.tail_k) + fast.spread(f)) for f in fast.bracket)
        if residual > RATE_TOL_K_H:
            return TailVerdict(TailReason.RESIDUAL, residual, fast.best.tau_s)
        # Only a settle the fast modes allow needs the slower look.
        return self._slow_tail(ts, fast) or TailVerdict(
            TailReason.DECAYED, residual, fast.best.tau_s
        )

    def residuals(self, spans: Sequence[tuple[float, float]], at_ts: float) -> list[Residual | str]:
        """Mean residual rate the run left over each [start_ts, end_ts], from reports to ``at_ts``.

        The residual is one exponential of τ on the fast grid, extended over
        the slow grid when the record shows a lingering tail. The estimate is
        the best fit's; its variance adds that fit's amplitude uncertainty to
        the spread of every τ the data do not reject, so an early interval
        under a poorly pinned tail carries a wide variance. Returns the reason
        per span when the record cannot separate the residual from drift.
        """
        if at_ts - self.quiet_ts < MIN_DWELL_S:
            return [TailReason.DWELL.value] * len(spans)
        analysis = self._analysis(_FAST_GRID)
        if isinstance(analysis, TailReason):
            return [analysis.value] * len(spans)
        slow = self.withdrawn or self._late_fits() or self._lingering(analysis)
        # A fast-only correction can be useful for proposals even when a
        # second mode is indistinguishable from drift. Raw validation needs
        # a bound under that alternative too, even before a visible bend.
        profile = []
        validate = any(self.settled_at(start) for start, _ in spans)
        if slow or validate:
            check = self._analysis(_TWO_MODE_GRID)
            if validate and isinstance(check, _Analysis):
                profile = self._raw_profile(check)
            if slow:
                if isinstance(check, TailReason):
                    return [check.value] * len(spans)
                analysis = check
        results = []
        for start, end in spans:
            t0, t1 = start - self.quiet_ts, end - self.quiet_ts
            residual = analysis.residual(t0, t1)
            if isinstance(residual, Residual) and self.settled_at(start) and profile:
                bound = max(
                    abs(residual.rate_k_per_h) + Z * math.sqrt(residual.variance),
                    _raw_bound(profile, t0 - FIT_SKIP_S, t1 - FIT_SKIP_S),
                )
                residual = replace(residual, raw_bound_k_per_h=bound)
            results.append(residual)
        return results

    def diagnostics(self) -> dict:
        last = self.last
        return {
            "quiet_ts": self.quiet_ts,
            "reports": self.reports,
            "settled_ts": self.settled_ts,
            "withdrawn": self.withdrawn,
            "reason": None if last is None else last.reason.value,
            "residual_k_per_h": None if last is None else last.residual_k_per_h,
            "tau_s": None if last is None else last.tau_s,
        }
