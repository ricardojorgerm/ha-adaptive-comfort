"""Small, in-memory runtime timings and decision history for diagnostics."""

from __future__ import annotations

from collections import defaultdict, deque
from collections.abc import Iterator
from contextlib import contextmanager
from copy import deepcopy
from math import ceil, isfinite
from statistics import median
from time import perf_counter

_TRACE_FIELDS = (
    "intent_revision",
    "requested_mode",
    "effective_preset",
    "mode",
    "mode_source",
    "plan_id",
    "want",
    "commanded_action",
    "pending_reason",
    "release_ts",
    "predictive_status",
    "rollback_reason",
    "shed",
    "compression_evidence",
)


class Operations:
    def __init__(self) -> None:
        self._timings: dict[str, deque[float]] = defaultdict(lambda: deque(maxlen=256))
        self._trace: deque[dict] = deque(maxlen=64)

    @contextmanager
    def measure(self, name: str) -> Iterator[None]:
        start = perf_counter()
        try:
            yield
        finally:
            self.duration(name, perf_counter() - start)

    def duration(self, name: str, seconds: float) -> None:
        if isfinite(seconds) and seconds >= 0:
            self._timings[name].append(seconds * 1000)

    def record(self, ts: float, decision: dict) -> None:
        row = {key: deepcopy(decision[key]) for key in _TRACE_FIELDS if key in decision}
        self._trace.append({"ts": ts, **row})

    def diagnostics(self) -> dict:
        summary = {}
        for name, window in self._timings.items():
            ms = sorted(window)
            summary[name] = {
                "n": len(ms),
                "median": round(median(ms), 3),
                "p95": round(ms[ceil(0.95 * len(ms)) - 1], 3),
                "p99": round(ms[ceil(0.99 * len(ms)) - 1], 3),
            }
        return {"duration_ms": summary, "trace": deepcopy(list(self._trace))}
