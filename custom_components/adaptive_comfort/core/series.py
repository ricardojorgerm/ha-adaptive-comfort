"""Lightweight time series ring buffer used by the sampler and estimators."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass


@dataclass(frozen=True)
class IntervalMean:
    """Time-weighted mean over an interval and the fraction of it covered."""

    value: float
    coverage: float  # 0-1: share of [start, end] backed by a held report


class TimeSeries:
    """Append-only (ts, value) buffer with a bounded time horizon.

    Points are *reports*: a value holds from its timestamp until the next
    report (or until a caller-supplied hold limit, beyond which the series
    is uncovered). Callers append at the source's report time so repeated
    polls of one report add no points.
    """

    def __init__(self, horizon_s: float = 26 * 3600.0) -> None:
        self.horizon_s = horizon_s
        self._data: deque[tuple[float, float]] = deque()

    def append(self, ts: float, value: float) -> None:
        if self._data and ts <= self._data[-1][0]:
            return
        self._data.append((ts, value))
        cutoff = ts - self.horizon_s
        while self._data and self._data[0][0] < cutoff:
            self._data.popleft()

    def clear(self) -> None:
        """Forget history (source discontinuity: no derivative across it)."""
        self._data.clear()

    def __len__(self) -> int:
        return len(self._data)

    @property
    def latest(self) -> tuple[float, float] | None:
        return self._data[-1] if self._data else None

    def window(self, start_ts: float, end_ts: float) -> list[float]:
        return [v for ts, v in self._data if start_ts <= ts <= end_ts]

    def max_window(self, start_ts: float, end_ts: float) -> float | None:
        vals = self.window(start_ts, end_ts)
        return max(vals) if vals else None

    def value_at(self, ts: float, max_age_s: float = 900.0) -> float | None:
        """Most recent value at or before ts, if fresh enough."""
        best: tuple[float, float] | None = None
        for t, v in reversed(self._data):
            if t <= ts:
                best = (t, v)
                break
        if best is None or ts - best[0] > max_age_s:
            return None
        return best[1]

    def interval_mean(
        self, start_ts: float, end_ts: float, max_hold_s: float
    ) -> IntervalMean | None:
        """Step-hold, time-weighted mean of [start, end] with coverage.

        Each report holds until the next report or ``max_hold_s``, whichever
        comes first; time no report covers is excluded and lowers coverage.
        """
        if end_ts <= start_ts:
            return None
        points = list(self._data)
        covered = 0.0
        total = 0.0
        for i, (ts, value) in enumerate(points):
            if ts > end_ts:
                break
            nxt = points[i + 1][0] if i + 1 < len(points) else end_ts
            seg_start = max(ts, start_ts)
            seg_end = min(nxt, ts + max_hold_s, end_ts)
            if seg_end <= seg_start:
                continue
            covered += seg_end - seg_start
            total += value * (seg_end - seg_start)
        if covered <= 0.0:
            return None
        return IntervalMean(total / covered, covered / (end_ts - start_ts))
