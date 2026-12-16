"""Observation qualification shared by every Home Assistant reader.

Pure Python. The adapter hands raw state text, the declared unit and the
source's own report time to :func:`observe`; everything downstream sees one
typed :class:`Observation` in canonical units (°C, %, W, Wh, mm) with an
explicit :class:`Quality`. A :class:`SourceTracker` per source then decides
whether a sample is a *new report* (repeated polls of an unchanged report add
no evidence) and whether it has gone stale against that source's own learned
reporting cadence.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from enum import StrEnum
from typing import Any

# A source clock may lead ours slightly (NTP skew, cloud timestamps).
MAX_CLOCK_SKEW_S = 120.0
# Report-cadence EWMA (on gaps between distinct reports).
INTERVAL_ALPHA = 0.2
UNAVAILABLE_STATES = frozenset({"unknown", "unavailable", "none", ""})


class Quantity(StrEnum):
    TEMPERATURE = "temperature"  # °C
    HUMIDITY = "humidity"  # relative humidity, %
    POWER = "power"  # W
    ENERGY = "energy"  # Wh
    PRECIPITATION = "precipitation"  # mm per forecast step
    PERCENT = "percent"  # 0-100 (cloud cover, probability)


class Quality(StrEnum):
    OK = "ok"
    STALE = "stale"  # valid number, but older than the source's age policy
    ABSENT = "absent"  # not configured or no state object
    UNAVAILABLE = "unavailable"  # unknown / unavailable state
    NON_NUMERIC = "non_numeric"
    NON_FINITE = "non_finite"
    BAD_UNIT = "bad_unit"
    OUT_OF_RANGE = "out_of_range"
    FUTURE = "future"  # report time ahead of our clock beyond skew


def _linear(scale: float, offset: float = 0.0) -> Callable[[float], float]:
    return lambda value: value * scale + offset


@dataclass(frozen=True)
class QuantitySpec:
    canonical_unit: str
    default_unit: str  # assumed when the source declares no unit
    low: float
    high: float
    noise_var: float  # canonical-unit² resolution/noise prior
    units: Mapping[str, Callable[[float], float]]


_FAHRENHEIT = _linear(5.0 / 9.0, -32.0 * 5.0 / 9.0)
SPECS: dict[Quantity, QuantitySpec] = {
    Quantity.TEMPERATURE: QuantitySpec(
        "°C",
        "°C",
        -60.0,
        70.0,
        0.15**2,
        {
            "°C": _linear(1.0),
            "C": _linear(1.0),
            "°F": _FAHRENHEIT,
            "F": _FAHRENHEIT,
            "K": _linear(1.0, -273.15),
        },
    ),
    Quantity.HUMIDITY: QuantitySpec("%", "%", 0.0, 100.0, 2.0**2, {"%": _linear(1.0)}),
    Quantity.POWER: QuantitySpec(
        "W",
        "W",
        -1.0e6,
        1.0e6,
        10.0**2,
        {
            "W": _linear(1.0),
            "kW": _linear(1e3),
            "MW": _linear(1e6),
            "mW": _linear(1e-3),
            "BTU/h": _linear(0.29307107),
        },
    ),
    Quantity.ENERGY: QuantitySpec(
        "Wh",
        "kWh",
        -1.0e12,
        1.0e12,
        1.0,
        {
            "Wh": _linear(1.0),
            "kWh": _linear(1e3),
            "MWh": _linear(1e6),
            "GWh": _linear(1e9),
            "mWh": _linear(1e-3),
            "J": _linear(1 / 3600),
            "kJ": _linear(1e3 / 3600),
            "MJ": _linear(1e6 / 3600),
            "GJ": _linear(1e9 / 3600),
        },
    ),
    Quantity.PRECIPITATION: QuantitySpec(
        "mm",
        "mm",
        0.0,
        500.0,
        0.1**2,
        {
            "mm": _linear(1.0),
            "cm": _linear(10.0),
            "in": _linear(25.4),
            "mm/h": _linear(1.0),
            "in/h": _linear(25.4),
        },
    ),
    Quantity.PERCENT: QuantitySpec("%", "%", 0.0, 100.0, 1.0, {"%": _linear(1.0)}),
}


@dataclass(frozen=True)
class Observation:
    """One reading of one source, normalized at the adapter boundary."""

    source_id: str
    quantity: Quantity
    quality: Quality
    received_ts: float
    value: float | None = None  # canonical units, only when quality is OK/STALE
    raw: Any = None
    unit: str | None = None  # declared unit (None → spec default assumed)
    observed_ts: float | None = None  # source report time (not our poll time)
    physical_source_id: str | None = None  # alias group (defaults to source_id)
    variance: float | None = None
    sequence: int = 0  # count of distinct reports from this source
    new_report: bool = False  # this admission carried a report not seen before

    @property
    def ok(self) -> bool:
        return self.quality is Quality.OK and self.value is not None

    @property
    def age_s(self) -> float | None:
        if self.observed_ts is None:
            return None
        return max(0.0, self.received_ts - self.observed_ts)


def parse_number(raw: Any) -> tuple[float | None, Quality]:
    """Availability, numeric form and finiteness (no unit semantics)."""
    if raw is None or (isinstance(raw, str) and raw.strip().lower() in UNAVAILABLE_STATES):
        return None, Quality.UNAVAILABLE
    if isinstance(raw, bool):
        return None, Quality.NON_NUMERIC
    try:
        number = float(raw)
    except (TypeError, ValueError, OverflowError):
        return None, Quality.NON_NUMERIC
    if not math.isfinite(number):
        return None, Quality.NON_FINITE
    return number, Quality.OK


def normalize(
    raw: Any, unit: str | None, quantity: Quantity, *, bounds: tuple[float, float] | None = None
) -> tuple[float | None, Quality]:
    """Validate availability, numeric form, finiteness, unit and range."""
    number, quality = parse_number(raw)
    if number is None:
        return None, quality
    spec = SPECS[quantity]
    convert = spec.units.get(unit if unit else spec.default_unit)
    if convert is None:
        return None, Quality.BAD_UNIT
    value = convert(number)
    low, high = bounds if bounds is not None else (spec.low, spec.high)
    if not low <= value <= high:
        return None, Quality.OUT_OF_RANGE
    return value, Quality.OK


def observe(
    source_id: str,
    quantity: Quantity,
    raw: Any,
    *,
    received_ts: float,
    unit: str | None = None,
    observed_ts: float | None = None,
    bounds: tuple[float, float] | None = None,
    physical_source_id: str | None = None,
) -> Observation:
    """Qualify one raw reading. Report time must be the source's, not ours."""
    value, quality = normalize(raw, unit, quantity, bounds=bounds)
    if (
        quality is Quality.OK
        and observed_ts is not None
        and observed_ts > received_ts + MAX_CLOCK_SKEW_S
    ):
        value, quality = None, Quality.FUTURE
    return Observation(
        source_id=source_id,
        quantity=quantity,
        quality=quality,
        received_ts=received_ts,
        value=value,
        raw=raw,
        unit=unit,
        observed_ts=observed_ts,
        physical_source_id=physical_source_id,
        variance=SPECS[quantity].noise_var if value is not None else None,
    )


def absent(source_id: str, quantity: Quantity, received_ts: float) -> Observation:
    return Observation(source_id, quantity, Quality.ABSENT, received_ts)


@dataclass(frozen=True)
class AgePolicy:
    """Staleness is relative to the source's own learned report cadence."""

    min_stale_s: float
    max_stale_s: float
    interval_multiple: float = 4.0


# Cloud-polled AC probes report every 1-5 min; change-only Zigbee room sensors
# may stay silent up to their 1 h maximum reporting interval.
POLICY_OUTDOOR_PROBE = AgePolicy(300.0, 2700.0)
POLICY_WEATHER = AgePolicy(2400.0, 3 * 3600.0, 3.0)
POLICY_ROOM = AgePolicy(600.0, 2 * 3600.0)
POLICY_HEAD = AgePolicy(300.0, 1800.0)
POLICY_POWER = AgePolicy(120.0, 900.0)


@dataclass
class SourceTracker:
    """Distinct-report clock of one source (sequence, cadence, staleness)."""

    policy: AgePolicy
    last_ts: float | None = None
    last_value: float | None = None
    interval_s: float | None = None
    sequence: int = 0

    @property
    def stale_after_s(self) -> float:
        if self.interval_s is None:
            return self.policy.max_stale_s
        return min(
            self.policy.max_stale_s,
            max(self.policy.min_stale_s, self.policy.interval_multiple * self.interval_s),
        )

    def admit(self, obs: Observation) -> Observation:
        """Stamp sequence/new_report and downgrade to STALE by report age."""
        if obs.quality is not Quality.OK or obs.value is None:
            return obs
        ts = obs.observed_ts
        if ts is None:
            # No report clock: only a changed value proves a new report.
            new = self.last_value is None or obs.value != self.last_value
        elif self.last_ts is None or ts < self.last_ts:
            # First sight, or the source clock went backwards (reset): new.
            new = True
        else:
            new = ts > self.last_ts
            if new:
                gap = min(max(ts - self.last_ts, 1.0), self.policy.max_stale_s)
                self.interval_s = (
                    gap
                    if self.interval_s is None
                    else self.interval_s + INTERVAL_ALPHA * (gap - self.interval_s)
                )
        if new:
            self.sequence += 1
            self.last_ts = ts
            self.last_value = obs.value
        quality = obs.quality
        age = obs.age_s
        if age is not None and age > self.stale_after_s:
            quality = Quality.STALE
        return replace(obs, quality=quality, sequence=self.sequence, new_report=new)

    def to_dict(self) -> dict:
        return {"last_ts": self.last_ts, "interval_s": self.interval_s}

    def restore(self, data: Mapping[str, Any]) -> None:
        last = data.get("last_ts")
        interval = data.get("interval_s")
        if isinstance(last, (int, float)) and math.isfinite(last) and last > 0:
            self.last_ts = float(last)
        if (
            isinstance(interval, (int, float))
            and math.isfinite(interval)
            and 0 < interval <= self.policy.max_stale_s
        ):
            self.interval_s = float(interval)


@dataclass
class SourceRegistry:
    """One tracker per source id; persisted so a restart re-reads no report twice."""

    trackers: dict[str, SourceTracker] = field(default_factory=dict)

    def tracker(self, source_id: str, policy: AgePolicy) -> SourceTracker:
        tracker = self.trackers.get(source_id)
        if tracker is None or tracker.policy != policy:
            tracker = SourceTracker(policy)
            self.trackers[source_id] = tracker
        return tracker

    def admit(self, obs: Observation, policy: AgePolicy) -> Observation:
        return self.tracker(obs.source_id, policy).admit(obs)

    def to_dict(self) -> dict:
        return {sid: t.to_dict() for sid, t in self.trackers.items() if t.last_ts is not None}

    def restore(self, data: Mapping[str, Any], policies: Mapping[str, AgePolicy]) -> None:
        """Seed known sources only; unknown ids belong to removed entities."""
        for sid, policy in policies.items():
            raw = data.get(sid)
            if isinstance(raw, Mapping):
                self.tracker(sid, policy).restore(raw)


@dataclass
class SourceContinuity:
    """Identity of the source behind a derived series (e.g. a zone temperature).

    A switch (external sensor → head proxy, or back) is a discontinuity: the
    caller flushes derivative history and withholds trust until a fresh
    settled window of new reports has accumulated under the new source.
    """

    source: str | None = None
    since_ts: float | None = None
    reports: int = 0
    epoch: int = 0

    def observe(self, source: str | None, now_ts: float, new_report: bool) -> bool:
        """Record this tick's source; True when it switched (a discontinuity)."""
        switched = source != self.source
        if switched:
            self.source = source
            self.since_ts = now_ts
            self.reports = 0
            self.epoch += 1
        if new_report:
            self.reports += 1
        return switched

    def settled(self, now_ts: float, settle_s: float, min_reports: int) -> bool:
        return (
            self.since_ts is not None
            and now_ts - self.since_ts >= settle_s
            and self.reports >= min_reports
        )
