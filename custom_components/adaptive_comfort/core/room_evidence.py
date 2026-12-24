"""Per-zone room-temperature evidence for ordinary comfort decisions.

The runtime keeps raw readings for learning and diagnostics; control reads
this evidence instead, built from **distinct report times** only (duplicate
polling, meter callbacks and intent re-checks add nothing). It does three
things and nothing else:

* **Isolated spikes** — a report further from the recent accepted level than
  physics allows (``SPIKE_MIN_K`` plus ``MAX_RATE_K_H`` times the gap) is held
  as a suspect. A second report agreeing with it, or the same value still
  standing ``SUSPECT_PERSIST_S`` later, accepts it as a real step; a report
  back near the level discards it. Either way good history is kept.
* **Crossing confirmation** — a reading past a decision threshold counts
  only once it is credible: two agreeing reports past it by a large margin,
  several fresh reports spanning ``CONFIRM_SPAN_S``, or a run that has stayed
  past it for ``CONFIRM_MAX_S`` (the bounded path for slow sensors and real
  persistent drift).
* **Trend** — a robust (Theil-Sen) slope with an honest uncertainty from the
  accepted reports since a given time; ``None`` when the reports cannot
  support one.

Each source keeps its own history, so a switch to head proxies and back
never wipes the dedicated sensor's record and never mixes two biases in one
trend. Nothing here corrects a persistent calibration offset (no reference
exists), forecasts, or grants predictive authority.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from statistics import median

# A report this far (plus the physically plausible movement over the gap)
# from the recent accepted level is a suspect, never a measurement yet.
SPIKE_MIN_K = 0.5
SPIKE_SIGMA_FACTOR = 1.5
MAX_RATE_K_H = 6.0
# A suspect standing this long with no contradicting report is accepted.
SUSPECT_PERSIST_S = 300.0
# History kept per source; references and levels use shorter windows.
HISTORY_S = 3600.0
REF_WINDOW_S = 900.0
LEVEL_WINDOW_S = 150.0
LEVEL_REPORTS = 3
# Crossing confirmation (roughly 3-5 minutes for a marginal breach).
CONFIRM_REPORTS = 3
CONFIRM_SPAN_S = 180.0
CONFIRM_MAX_S = 300.0
LARGE_EXCURSION_K = 0.5
LARGE_SIGMA_FACTOR = 3.0
# Trend support: enough reports over enough time, or a slow sensor's pair.
TREND_WINDOW_S = 1200.0
TREND_MIN_REPORTS = 3
TREND_MIN_SPAN_S = 240.0
TREND_SLOW_SPAN_S = 600.0
# Residual floor: 0.1 K quantisation noise (q / sqrt(12)).
RESIDUAL_FLOOR_K = 0.03


@dataclass(frozen=True)
class Trend:
    """Robust slope of accepted reports (K/h) with its 1-sigma uncertainty."""

    slope_k_h: float
    sigma_k_h: float
    reports: int
    span_s: float


@dataclass(frozen=True)
class EvidenceView:
    """Immutable per-tick view the controller reads (core, no HA types)."""

    source: str
    reports: tuple[tuple[float, float], ...]  # accepted (report ts, value), oldest first
    sigma_k: float
    latest_raw: float | None = None
    suspect: tuple[float, float] | None = None
    rejected: int = 0
    switched_ts: float | None = None
    as_of: float | None = None  # when the tracker was last offered a reading

    @property
    def level(self) -> float | None:
        """Median of the latest accepted reports (spike-free, one-report lag at most).

        A report that has stood unchallenged for ``LEVEL_WINDOW_S`` is the
        level by itself: report-on-change and slow sensors go quiet after a
        step, and the step must not stay diluted by the reports before it.
        """
        if not self.reports:
            return None
        last_ts = self.reports[-1][0]
        if self.as_of is not None and self.as_of - last_ts >= LEVEL_WINDOW_S:
            return self.reports[-1][1]
        recent = [v for ts, v in self.reports[-LEVEL_REPORTS:] if last_ts - ts <= LEVEL_WINDOW_S]
        return median(recent)

    @property
    def latest_ts(self) -> float | None:
        return self.reports[-1][0] if self.reports else None

    def large_k(self) -> float:
        return max(LARGE_EXCURSION_K, LARGE_SIGMA_FACTOR * self.sigma_k)

    def crossing(self, threshold: float, *, above: bool, now: float) -> str:
        """``confirmed`` / ``pending`` / ``none`` for a reading past ``threshold``.

        Judged on the latest unbroken run of accepted reports past the
        threshold (strictly), so jitter back across it restarts the count.
        """
        run: list[tuple[float, float]] = []
        for ts, v in reversed(self.reports):
            if (v > threshold) if above else (v < threshold):
                run.append((ts, v))
            else:
                break
        if not run:
            return "none"
        past = [abs(v - threshold) for _ts, v in run]
        if len(run) >= 2 and min(past[:2]) >= self.large_k():
            return "confirmed"
        span = run[0][0] - run[-1][0]
        if len(run) >= CONFIRM_REPORTS and span >= CONFIRM_SPAN_S:
            return "confirmed"
        if now - run[-1][0] >= CONFIRM_MAX_S:
            return "confirmed"
        return "pending"

    def trend(
        self, *, since: float, now: float, min_span_s: float = TREND_MIN_SPAN_S
    ) -> Trend | None:
        """Theil-Sen slope over accepted reports in ``[max(since, now - window), now]``."""
        start = max(since, now - TREND_WINDOW_S)
        pts = [(ts, v) for ts, v in self.reports if start <= ts <= now]
        if len(pts) < 2:
            return None
        span = pts[-1][0] - pts[0][0]
        if not (
            (len(pts) >= TREND_MIN_REPORTS and span >= min_span_s) or span >= TREND_SLOW_SPAN_S
        ):
            return None
        slopes = [
            (pts[j][1] - pts[i][1]) / (pts[j][0] - pts[i][0])
            for i in range(len(pts))
            for j in range(i + 1, len(pts))
            if pts[j][0] > pts[i][0]
        ]
        if not slopes:
            return None
        slope = median(slopes)
        t0 = pts[0][0]
        intercept = median(v - slope * (ts - t0) for ts, v in pts)
        resid = [abs(v - intercept - slope * (ts - t0)) for ts, v in pts]
        scale = max(1.4826 * median(resid), RESIDUAL_FLOOR_K)
        sigma = scale * math.sqrt(12.0 / len(pts)) / span
        return Trend(slope * 3600.0, sigma * 3600.0, len(pts), span)


@dataclass
class _History:
    accepted: deque = field(default_factory=deque)
    last_seen_ts: float | None = None
    suspects: list[tuple[float, float]] = field(default_factory=list)


class RoomEvidence:
    """Mutable per-zone tracker (lives in the runtime; not persisted).

    History rebuilds within minutes after a restart; until then crossings
    wait for confirmation and trends are unknown, which is the conservative
    side for every consumer.
    """

    def __init__(self) -> None:
        self._histories: dict[str, _History] = {}
        self.active: str | None = None
        self.sigma_k = 0.2
        self.latest_raw: float | None = None
        self.rejected = 0
        self.switched_ts: float | None = None
        self._last_source: str | None = None  # survives a dropout
        self.last_outcome = "none"
        self.observed_at: float | None = None

    def missing(self) -> None:
        """No usable reading this tick: keep every history, expose nothing."""
        self.active = None
        self.latest_raw = None
        self.last_outcome = "missing"

    def observe(
        self,
        source: str,
        report_ts: float | None,
        value: float,
        sigma_k: float,
        now: float,
        *,
        new_report: bool = True,
    ) -> str:
        """Offer this tick's reading; returns what happened to it.

        ``duplicate`` (no new report), ``accepted``, ``suspect``, ``step``
        (a confirmed suspect), ``persisted`` (a standing suspect accepted)
        or ``rejected`` (a suspect contradicted by a report near the level).
        """
        if self._last_source is not None and source != self._last_source:
            self.switched_ts = now
        self.active = self._last_source = source
        self.sigma_k = max(float(sigma_k), 0.0)
        self.latest_raw = value
        self.observed_at = now
        hist = self._histories.setdefault(source, _History())
        self._prune(hist, now)
        if report_ts is None and not new_report:
            self.last_outcome = self._standing(hist, value, now)
            return self.last_outcome
        ts = now if report_ts is None else float(report_ts)
        if hist.last_seen_ts is not None and ts <= hist.last_seen_ts:
            self.last_outcome = self._standing(hist, value, now)
            return self.last_outcome
        hist.last_seen_ts = ts
        self.last_outcome = self._judge(hist, ts, value)
        return self.last_outcome

    def _standing(self, hist: _History, value: float, now: float) -> str:
        """No new report: a lone suspect still standing long enough becomes real."""
        if len(hist.suspects) == 1:
            ts, v = hist.suspects[0]
            if abs(v - value) < 1e-9 and now - ts >= SUSPECT_PERSIST_S:
                hist.accepted.append((ts, v))
                hist.suspects.clear()
                return "persisted"
        return "duplicate"

    def _judge(self, hist: _History, ts: float, value: float) -> str:
        recent = [(t, v) for t, v in hist.accepted if ts - t <= REF_WINDOW_S]
        if not recent:
            hist.accepted.append((ts, value))
            hist.suspects.clear()
            return "accepted"
        ref = median(v for _t, v in recent[-LEVEL_REPORTS:])
        gap_h = max(0.0, ts - recent[-1][0]) / 3600.0
        allowance = max(SPIKE_MIN_K, SPIKE_SIGMA_FACTOR * self.sigma_k) + MAX_RATE_K_H * gap_h
        if abs(value - ref) <= allowance:
            if hist.suspects:
                self.rejected += len(hist.suspects)
                hist.suspects.clear()
                hist.accepted.append((ts, value))
                return "rejected"
            hist.accepted.append((ts, value))
            return "accepted"
        if hist.suspects:
            mean = sum(v for _t, v in hist.suspects) / len(hist.suspects)
            if abs(value - mean) <= max(SPIKE_MIN_K, SPIKE_SIGMA_FACTOR * self.sigma_k):
                hist.accepted.extend(hist.suspects)
                hist.accepted.append((ts, value))
                hist.suspects.clear()
                return "step"
            self.rejected += len(hist.suspects)
        hist.suspects[:] = [(ts, value)]
        return "suspect"

    @staticmethod
    def _prune(hist: _History, now: float) -> None:
        while hist.accepted and now - hist.accepted[0][0] > HISTORY_S:
            hist.accepted.popleft()
        hist.suspects[:] = [(t, v) for t, v in hist.suspects if now - t <= HISTORY_S]

    def view(self) -> EvidenceView | None:
        if self.active is None:
            return None
        hist = self._histories.get(self.active)
        if hist is None or not hist.accepted:
            return None
        return EvidenceView(
            source=self.active,
            reports=tuple(hist.accepted),
            sigma_k=self.sigma_k,
            latest_raw=self.latest_raw,
            suspect=hist.suspects[-1] if hist.suspects else None,
            rejected=self.rejected,
            switched_ts=self.switched_ts,
            as_of=self.observed_at,
        )

    def diagnostics(self, now: float) -> dict:
        view = self.view()
        out: dict = {
            "source": self.active,
            "outcome": self.last_outcome,
            "raw": self.latest_raw,
            "rejected_spikes": self.rejected,
        }
        if view is None:
            return out
        trend = view.trend(since=now - TREND_WINDOW_S, now=now)
        out.update(
            level=view.level,
            sigma_k=round(view.sigma_k, 3),
            reports=len(view.reports),
            latest_report_age_s=None if view.latest_ts is None else round(now - view.latest_ts),
            suspect=view.suspect,
            trend_k_h=None if trend is None else round(trend.slope_k_h, 2),
            trend_sigma_k_h=None if trend is None else round(trend.sigma_k_h, 2),
        )
        return out
