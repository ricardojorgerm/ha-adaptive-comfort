"""Measurement-integrity cross-checks for the passive assessment (plan §8 steps 1-2).

* :class:`CounterReconciliation` compares the integrated qualified residual
  with merged consumption counters over windows long enough to resolve their
  steps. Windows open and close on counter steps, so quantization stays below
  one step; counter increments never stand in for power.
* :class:`TelemetryAgreement` checks optional, designated compressor telemetry
  (deduplicated to one physical source per kind) against the debounced meter
  outside edge grace windows, so zero-current / zero-frequency evidence that
  contradicts the meter is flagged rather than averaged away.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Mapping

from .assessment_types import (
    AssessmentConfig,
    AssessmentObservation,
    CorroborationKind,
)
from .numeric import is_finite
from .power import IntervalEnergy

TELEMETRY_KINDS = (CorroborationKind.COMPRESSOR_FREQUENCY, CorroborationKind.COMPRESSOR_CURRENT)
MIN_RESULTS = 3


def designated_reading(
    obs: AssessmentObservation, kind: CorroborationKind, source: str | None
) -> float | None:
    """The value of the one designated physical source; aliases never count twice."""
    if source is None:
        return None
    for item in obs.corroboration:
        if (
            item.kind is kind
            and item.physical_source_id == source
            and item.mapping_certain
            and is_finite(item.value)
        ):
            return item.value
    return None


def telemetry_contradicts(compressing: bool, values: list[float]) -> bool:
    """Zero drive while the meter says compressing, or drive while it says quiet."""
    if compressing:
        return any(v <= 0.0 for v in values)
    return any(v > 0.0 for v in values)


def telemetry_disagrees(obs: AssessmentObservation, compressing: bool) -> bool | None:
    """Designated telemetry against the meter; ``None`` when nothing can be checked.

    Frequency is drive itself: zero while compressing or non-zero while quiet
    contradicts. Current only proves absence: the outdoor unit's electronics,
    fans and crankcase heater draw current with the compressor stopped, so
    non-zero current while quiet is not evidence of drive.
    """
    sources = obs.topology.compressor_sources
    hz = designated_reading(
        obs,
        CorroborationKind.COMPRESSOR_FREQUENCY,
        sources.get(CorroborationKind.COMPRESSOR_FREQUENCY),
    )
    amps = designated_reading(
        obs, CorroborationKind.COMPRESSOR_CURRENT, sources.get(CorroborationKind.COMPRESSOR_CURRENT)
    )
    checked = [v for v in (hz, amps if compressing else None) if v is not None]
    if not checked:
        return None
    return telemetry_contradicts(compressing, checked)


def qualified_residual_w(obs: AssessmentObservation) -> float | None:
    """Qualified signed residual: unbiased in quiet tails, never forced to zero."""
    ev = obs.electrical
    return ev.residual_w if ev.qualified and is_finite(ev.residual_w) else None


class CounterReconciliation:
    """Integrated qualified residual vs merged counter Wh between counter steps."""

    def __init__(self, config: AssessmentConfig) -> None:
        self._cfg = config
        self._acc: IntervalEnergy | None = None
        self._start_ts = 0.0
        self._start_wh = 0.0
        self._last_wh: float | None = None
        self.results: deque[tuple[float, float, float, bool]] = deque(maxlen=config.counter_results)

    def reset(self) -> None:
        self._acc = None
        self._last_wh = None
        self.results.clear()

    def update(self, obs: AssessmentObservation) -> bool:
        """Advance one sample; True when a reconciliation result was filed."""
        counter = obs.counter_wh
        if not is_finite(counter) or obs.counter_reset_unresolved:
            self._acc, self._last_wh = None, None
            return False
        prev, self._last_wh = self._last_wh, counter
        if prev is not None and counter < prev:
            self._acc = None
            return False
        stepped = prev is not None and counter > prev
        filed = False
        if self._acc is not None:
            self._acc.add(obs.ts, qualified_residual_w(obs))
            mean = self._acc.mean_w()
            if mean is None:
                self._acc = None  # unqualified sample or gap voids the window
            else:
                integrated = mean * (obs.ts - self._start_ts) / 3600.0
                counted = counter - self._start_wh
                if stepped and counted >= self._cfg.counter_min_wh:
                    ok = abs(integrated - counted) <= self._cfg.counter_tolerance * counted
                    self.results.append((obs.ts, counted, integrated, ok))
                    filed, self._acc = True, None
                elif integrated - counted > self._cfg.counter_stall_wh:
                    self.results.append((obs.ts, counted, integrated, False))
                    filed, self._acc = True, None
        if stepped and self._acc is None:
            self._acc = IntervalEnergy()
            self._acc.restart(obs.ts)
            self._start_ts, self._start_wh = obs.ts, counter
        return filed

    def issue(self) -> str | None:
        if len(self.results) < MIN_RESULTS:
            return None
        bad = sum(1 for *_, ok in self.results if not ok)
        return "meter_counter_disagreement" if 2 * bad > len(self.results) else None

    def to_dict(self) -> dict:
        return {"results": [list(r) for r in self.results]}

    def restore(self, data: Mapping) -> None:
        for item in data.get("results", []):
            if (
                isinstance(item, list)
                and len(item) == 4
                and all(is_finite(v) for v in item[:3])
                and isinstance(item[3], bool)
            ):
                self.results.append((float(item[0]), float(item[1]), float(item[2]), item[3]))


class TelemetryAgreement:
    """Daily counts of designated telemetry contradicting the debounced meter."""

    def __init__(self, config: AssessmentConfig) -> None:
        self._cfg = config
        self._state: bool | None = None
        self._since: float | None = None
        self.days: dict[int, list[int]] = {}  # local day -> [checked, contradicting]

    def reset(self) -> None:
        self._state = self._since = None
        self.days.clear()

    def update(self, obs: AssessmentObservation) -> None:
        compressing = obs.electrical.compressing
        if compressing is None:
            self._state = self._since = None
            return
        if compressing != self._state:
            self._state, self._since = compressing, obs.ts
            return
        if self._since is None or obs.ts - self._since < self._cfg.telemetry_edge_grace_s:
            return
        disagrees = telemetry_disagrees(obs, compressing)
        if disagrees is None:
            return
        counts = self.days.setdefault(obs.local_day, [0, 0])
        counts[0] += 1
        counts[1] += int(disagrees)
        for day in sorted(self.days)[: -self._cfg.telemetry_days]:
            del self.days[day]

    def issue(self) -> str | None:
        checked = sum(c for c, _ in self.days.values())
        bad = sum(b for _, b in self.days.values())
        if checked < self._cfg.telemetry_min_samples:
            return None
        if bad / checked > self._cfg.telemetry_inconsistent_fraction:
            return "telemetry_disagrees_with_meter"
        return None

    def to_dict(self) -> dict:
        return {"days": {str(d): list(v) for d, v in self.days.items()}}

    def restore(self, data: Mapping) -> None:
        for key, value in (data.get("days") or {}).items():
            try:
                day = int(key)
            except (TypeError, ValueError):
                continue
            if (
                isinstance(value, list)
                and len(value) == 2
                and all(isinstance(v, int) and v >= 0 for v in value)
                and value[1] <= value[0]
            ):
                self.days[day] = [value[0], value[1]]
