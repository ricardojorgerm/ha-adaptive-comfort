"""Forecast scoring: factual outcomes, bounded evidence and its withdrawal (plan §6, M3).

A :class:`Forecast` is one zone's predicted temperature path under one explicit
:class:`ZonePlan`, issued from what was known at ``issued_ts``. It is scored
only against the *factual* realized trajectory: every observation inside the
window must show the planned action (and plant condition, when the plan names
one) and any declared sibling actions. The observation feed must be continuous,
and each endpoint needs valid readings bracketing its exact due time.
Everything else is counted, never scored (see :class:`Outcome`).

Call order per sample: :meth:`PredictorScorer.observe` resolves due forecasts
against the new observation *before* any estimator learns from it; new
forecasts are registered afterwards. Each score carries persistence (the
temperature at issue) on the identical window, so skill is always relative.

Scores accumulate per (zone, phase, direction, horizon) stratum as bounded
day-bucketed sufficient statistics. :class:`EndpointStats` field names match
``planning.SkillEvidence``: the authority gate itself lives with the planner
(``planning.skill_gate``); this module only decides whether evidence is still
usable (:class:`Withdrawn`). Fit maturity (``ThermalModel.confidence``) is a
separate question and is never read here.

Pure Python: no Home Assistant imports, no actuator imports.
"""

from __future__ import annotations

import math
from collections import Counter, deque
from collections.abc import Callable, Iterable, Mapping
from dataclasses import astuple, dataclass, field, fields
from enum import StrEnum
from itertools import pairwise
from statistics import quantiles
from typing import Any

from .numeric import require_finite
from .response import Direction, ZoneMode

# Scored endpoints (minutes after issue). A forecast is scored at every horizon
# its path reaches; its event window ends at the last of them.
HORIZONS_MIN: tuple[int, ...] = (5, 15, 30, 60, 120)

MAX_GAP_S = 300.0  # longest hole tolerated in the feed or in a temperature bracket
SETTLE_S = 120.0  # after a plan boundary the step being left is still accepted
MIN_SPACING_S = 30.0  # the same question asked again sooner is a repeated evaluation
MAX_OPEN_PER_ZONE = 512
PLAUSIBLE_C = (-40.0, 70.0)  # outside this a forecast is a numerical failure
RESPONSE_K = 0.1  # first response / peak threshold (sensor resolution scale)
DEPTH_MATCH_K = 0.25  # half the 0.5 K depth grid
COAST_S = 1800.0  # off for less than this: delivery may still be decaying
STARTUP_S = 900.0  # conditioning for less than this: still starting up

NOMINAL_COVERAGE = 0.8  # central interval between the 1st and 9th error deciles
MIN_CALIBRATION = 12  # errors before an interval (and its coverage) is defined
STALE_AFTER_S = 2 * 86_400.0
DETERIORATION_STREAK = 3  # consecutive independent errors outside the interval
MAX_DAYS = 28  # day buckets kept per stratum
ERROR_WINDOW = 120  # recent independent errors kept per stratum for the interval
SCHEMA = 3


def utc_day(ts: float) -> int:
    return int(ts // 86_400)


# -- vocabulary ------------------------------------------------------------------------


class Phase(StrEnum):
    """Operating context a forecast starts from (stratifies its evidence)."""

    QUIET = "quiet"  # zone settled off, whole plant quiet
    SIBLING_ONLY = "sibling_only"  # zone settled off, plant running or unknown
    COAST = "coast"  # zone off but delivery may still be decaying (stop, after-run)
    STARTUP = "startup"  # conditioning plan from off, or a fresh run
    RUN = "run"  # established run in the plan direction
    PARKED = "parked"  # positive hysteresis hold
    FAN = "fan"  # indoor fan only


class Outcome(StrEnum):
    SCORED = "scored"
    LATE = "late"  # the feed stalled across the due time
    MISSING = "missing"  # samples arrived but no valid temperature bracketed the due time
    UNVERIFIED = "unverified"  # realized action, plant state or feed unknown in the window
    COUNTERFACTUAL = "counterfactual"  # the plan was never taken
    INTERRUPTED = "interrupted"  # the plan was taken, then left before the due time
    DUPLICATE = "duplicate"  # same question within MIN_SPACING_S of an open one
    INVALID = "invalid"  # non-finite or non-physical forecast
    OVERFLOW = "overflow"  # too many open forecasts for the zone
    EXPIRED = "expired"  # still open when saved; a restart hides the realized actions


class EventKind(StrEnum):
    RESPONSE = "response"  # first move of RESPONSE_K in the plan direction
    PEAK = "peak"  # largest excursion in the plan direction, and when
    CROSSING = "crossing"  # first crossing of a band edge


class Withdrawn(StrEnum):
    """Why existing evidence must not be used now."""

    STALE = "stale"
    DETERIORATING = "deteriorating"


@dataclass(frozen=True, slots=True)
class Action:
    """One zone's operation, planned or realized; mirrored heads act as one.

    ``depth_k`` is the signed head depth while conditioning. In a plan
    ``None`` accepts any depth; in an observation it means unknown.
    """

    mode: ZoneMode
    direction: Direction | None = None
    depth_k: float | None = None

    def __post_init__(self) -> None:
        conditioning = self.mode is ZoneMode.CONDITION
        if conditioning != (self.direction is not None):
            raise ValueError("a direction is required for CONDITION and only for it")
        if self.depth_k is not None and not conditioning:
            raise ValueError("depth applies only to CONDITION")

    def admits(self, realized: Action | None) -> bool | None:
        """Whether ``realized`` is this action; None when that is unknowable."""
        if realized is None:
            return None
        if realized.mode != self.mode or realized.direction != self.direction:
            return False
        if self.depth_k is None:
            return True
        if realized.depth_k is None:
            return None
        return abs(realized.depth_k - self.depth_k) < DEPTH_MATCH_K


OFF = Action(ZoneMode.OFF)


@dataclass(frozen=True, slots=True)
class Observation:
    """One zone at one sample: room-frame temperature, action and plant state."""

    temp_c: float | None
    action: Action | None  # None: unknown or conflicting heads
    plant_on: bool | None = None  # shared compressor running; None unknown


def _all(*verdicts: bool | None) -> bool | None:
    if False in verdicts:
        return False
    return None if None in verdicts else True


def _any(*verdicts: bool | None) -> bool | None:
    if True in verdicts:
        return True
    return None if None in verdicts else False


@dataclass(frozen=True, slots=True)
class Step:
    """From ``at_s`` after issue the zone does ``action``; ``plant_on`` None = either."""

    at_s: float
    action: Action
    plant_on: bool | None = None

    def admits(self, obs: Observation) -> bool | None:
        if self.plant_on is None:
            return self.action.admits(obs.action)
        plant = None if obs.plant_on is None else obs.plant_on == self.plant_on
        return _all(self.action.admits(obs.action), plant)


@dataclass(frozen=True, slots=True)
class ZonePlan:
    """The zone action sequence a forecast is conditioned on.

    Steps start at non-decreasing offsets, the first at 0. Two steps at 0 state
    a switch ("stop now" while heating): for ``settle_s`` after any boundary the
    step being left is still accepted, absorbing acknowledgement lag.
    """

    steps: tuple[Step, ...]
    settle_s: float = SETTLE_S

    def __post_init__(self) -> None:
        if not self.steps or self.steps[0].at_s != 0.0:
            raise ValueError("a plan starts at offset 0")
        if any(b.at_s < a.at_s for a, b in pairwise(self.steps)):
            raise ValueError("plan steps must not go back in time")

    @classmethod
    def hold(cls, action: Action, *, plant_on: bool | None = None) -> ZonePlan:
        return cls((Step(0.0, action, plant_on),))

    @classmethod
    def stay_off(cls, *, plant_quiet: bool) -> ZonePlan:
        """Free float; an all-off forecast also needs the plant to stay quiet."""
        return cls.hold(OFF, plant_on=False if plant_quiet else None)

    def _active(self, offset_s: float) -> int:
        return max(i for i, step in enumerate(self.steps) if step.at_s <= offset_s)

    @property
    def first(self) -> Action:
        """Action in force once the plan starts (after any switch at 0)."""
        return self.steps[self._active(0.0)].action

    def admits(self, offset_s: float, obs: Observation) -> bool | None:
        i = self._active(offset_s)
        verdict = self.steps[i].admits(obs)
        if verdict is True or i == 0 or offset_s >= self.steps[i].at_s + self.settle_s:
            return verdict
        return _any(verdict, self.steps[i - 1].admits(obs))


def classify_phase(
    plan: ZonePlan, current: Action | None, since_s: float | None, plant_on: bool | None
) -> Phase:
    """Phase of a forecast from its plan and the realized state at issue.

    ``since_s`` is how long ``current`` has held. Unknown history falls into the
    transitional phase of the plan's kind (COAST, STARTUP), never a settled one.
    """
    target = plan.first
    if target.mode is ZoneMode.FAN:
        return Phase.FAN
    held = since_s if current is not None and since_s is not None else -math.inf
    if target.mode is ZoneMode.OFF:
        if current != OFF or held < COAST_S:
            return Phase.COAST
        return Phase.QUIET if plant_on is False else Phase.SIBLING_ONLY
    if target.depth_k is not None and target.depth_k > 0.0:
        return Phase.PARKED
    running = current is not None and (current.mode, current.direction) == (
        target.mode,
        target.direction,
    )
    return Phase.RUN if running and held >= STARTUP_S else Phase.STARTUP


# -- forecasts -------------------------------------------------------------------------


def _lerp(t0: float, y0: float, t1: float, y1: float, t: float) -> float:
    return y0 if t1 == t0 else y0 + (y1 - y0) * (t - t0) / (t1 - t0)


@dataclass(frozen=True, slots=True)
class Forecast:
    """Predicted room temperature for one zone under one plan.

    ``path`` holds ``(offset_s, temp_c)`` with finite, increasing, positive
    offsets; ``initial_c`` is the observed temperature at issue (offset 0, and
    the persistence reference). Between points the path is linear.
    ``direction`` stratifies the evidence (plan direction, or the season for
    off plans) and orients response/peak events; ``band`` enables crossings.
    ``horizons`` restricts scoring to the horizons actually published (a
    sparse recorded forecast must not be credited with interpolated ones);
    by default every horizon the path reaches is scored.
    ``siblings`` gives the other zone actions assumed to hold throughout the
    window. Only their actions need to be observed.
    """

    zone_id: str
    issued_ts: float
    initial_c: float
    path: tuple[tuple[float, float], ...]
    plan: ZonePlan
    phase: Phase
    direction: Direction | None = None
    band: tuple[float, float] | None = None
    horizons: tuple[int, ...] | None = None
    siblings: tuple[tuple[str, Action], ...] = ()

    def __post_init__(self) -> None:
        offsets = [offset for offset, _ in self.path]
        if not offsets or not all(math.isfinite(o) for o in offsets) or offsets[0] <= 0.0:
            raise ValueError("path offsets must be finite and positive")
        if any(b <= a for a, b in pairwise(offsets)):
            raise ValueError("path offsets must increase")
        if not self.horizons_min:
            raise ValueError("no scored horizon within the path")
        if self.horizons is not None and set(self.horizons) != set(self.horizons_min):
            raise ValueError("horizons must be scored horizons within the path")
        if self.direction is not None and not isinstance(self.direction, Direction):
            raise ValueError("direction must be a Direction")
        if self.band is not None and not self.band[0] < self.band[1]:
            raise ValueError("band must be (lo, hi) with lo < hi")
        sibling_ids = {zone for zone, _ in self.siblings}
        if self.zone_id in sibling_ids or len(sibling_ids) != len(self.siblings):
            raise ValueError("sibling conditions require distinct other zones")
        if self.siblings:
            object.__setattr__(
                self, "siblings", tuple(sorted(self.siblings, key=lambda row: row[0]))
            )

    @property
    def horizons_min(self) -> tuple[int, ...]:
        end = self.path[-1][0]
        wanted = HORIZONS_MIN if self.horizons is None else self.horizons
        return tuple(h for h in HORIZONS_MIN if h * 60.0 <= end and h in wanted)

    @property
    def end_s(self) -> float:
        return self.horizons_min[-1] * 60.0

    @property
    def plausible(self) -> bool:
        lo, hi = PLAUSIBLE_C
        temps = (self.initial_c, *(temp for _, temp in self.path))
        return all(math.isfinite(t) and lo <= t <= hi for t in temps)

    def at(self, offset_s: float) -> float:
        """Predicted temperature ``offset_s`` after issue (within the path)."""
        points = ((0.0, self.initial_c), *self.path)
        for (t0, y0), (t1, y1) in pairwise(points):
            if offset_s <= t1:
                return _lerp(t0, y0, t1, y1, offset_s)
        return self.path[-1][1]

    def event_points(self) -> list[tuple[float, float]]:
        """Path points inside the event window, ending exactly at ``end_s``."""
        end = self.end_s
        return [*(p for p in self.path if p[0] < end), (end, self.at(end))]


@dataclass(slots=True)
class _Events:
    """First response, peak excursion and band crossing along a point stream.

    Fed once with a forecast's path and once, online, with realized readings,
    so predicted and realized events share one definition.
    """

    temp0: float
    sign: float  # +1 heat, -1 cool, 0 no direction
    band: tuple[float, float] | None
    last: tuple[float, float]
    response_s: float | None = None
    crossing_s: float | None = None
    peak_k: float = 0.0
    peak_s: float = 0.0

    @classmethod
    def start(cls, forecast: Forecast) -> _Events:
        sign = forecast.direction.sign if forecast.direction is not None else 0.0
        return cls(forecast.initial_c, sign, forecast.band, (0.0, forecast.initial_c))

    def feed(self, offset_s: float, temp_c: float) -> None:
        t0, y0 = self.last
        if self.sign:
            rise0, rise1 = self.sign * (y0 - self.temp0), self.sign * (temp_c - self.temp0)
            if self.response_s is None and rise1 >= RESPONSE_K:
                self.response_s = _lerp(rise0, t0, rise1, offset_s, RESPONSE_K)
            if rise1 > self.peak_k:
                self.peak_k, self.peak_s = rise1, offset_s
        if self.band is not None and self.crossing_s is None:
            crossings = [
                _lerp(y0, t0, temp_c, offset_s, edge)
                for edge in self.band
                if self.temp0 != edge and (temp_c - edge) * (self.temp0 - edge) <= 0.0
            ]
            self.crossing_s = min(crossings, default=None)
        self.last = (offset_s, temp_c)

    def kinds(self) -> tuple[EventKind, ...]:
        directed = (EventKind.RESPONSE, EventKind.PEAK) if self.sign else ()
        return (*directed, *((EventKind.CROSSING,) if self.band is not None else ()))

    def time(self, kind: EventKind) -> float | None:
        if kind is EventKind.RESPONSE:
            return self.response_s
        if kind is EventKind.CROSSING:
            return self.crossing_s
        return self.peak_s if self.peak_k >= RESPONSE_K else None


# -- statistics ------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class StratumKey:
    zone_id: str
    phase: Phase
    direction: Direction | None
    horizon_min: int


@dataclass(frozen=True, slots=True)
class EventKey:
    zone_id: str
    phase: Phase
    direction: Direction | None
    kind: EventKind


@dataclass(frozen=True, slots=True)
class EndpointScore:
    """One factual endpoint outcome (error sign: predicted - actual)."""

    key: StratumKey
    issued_ts: float
    predicted_c: float
    actual_c: float
    initial_c: float
    independent: bool  # window does not overlap an earlier scored one in the stratum
    covered: bool | None  # independent trial against an earlier interval, else None

    @property
    def due_ts(self) -> float:
        return self.issued_ts + self.key.horizon_min * 60.0

    @property
    def error_k(self) -> float:
        return self.predicted_c - self.actual_c

    @property
    def persistence_error_k(self) -> float:
        return self.initial_c - self.actual_c


@dataclass(slots=True)
class ErrorTally:
    """Additive endpoint statistics: the one definition of bias, MAE and skill."""

    n: int = 0
    independent: int = 0
    sum_err: float = 0.0
    sum_abs: float = 0.0
    sum_ref_abs: float = 0.0
    max_abs: float = 0.0
    max_ref_abs: float = 0.0
    trials: int = 0
    covered: int = 0

    def add(self, score: EndpointScore) -> None:
        error, reference = score.error_k, abs(score.persistence_error_k)
        self.n += 1
        self.independent += score.independent
        self.sum_err += error
        self.sum_abs += abs(error)
        self.sum_ref_abs += reference
        self.max_abs = max(self.max_abs, abs(error))
        self.max_ref_abs = max(self.max_ref_abs, reference)
        if score.covered is not None:
            self.trials += 1
            self.covered += score.covered

    @classmethod
    def of(cls, scores: Iterable[EndpointScore]) -> ErrorTally:
        tally = cls()
        for score in scores:
            tally.add(score)
        return tally

    @classmethod
    def merged(cls, tallies: Iterable[ErrorTally]) -> ErrorTally:
        total = cls()
        for t in tallies:
            for name in ("n", "independent", "sum_err", "sum_abs", "sum_ref_abs", "trials"):
                setattr(total, name, getattr(total, name) + getattr(t, name))
            total.covered += t.covered
            total.max_abs = max(total.max_abs, t.max_abs)
            total.max_ref_abs = max(total.max_ref_abs, t.max_ref_abs)
        return total

    @property
    def bias_k(self) -> float | None:
        return self.sum_err / self.n if self.n else None

    @property
    def mae_k(self) -> float | None:
        return self.sum_abs / self.n if self.n else None

    @property
    def reference_mae_k(self) -> float | None:
        return self.sum_ref_abs / self.n if self.n else None

    @property
    def skill(self) -> float | None:
        """1 - MAE / persistence MAE on the same windows (None: persistence exact)."""
        if not self.n or self.sum_ref_abs <= 0.0:
            return None
        return 1.0 - self.sum_abs / self.sum_ref_abs

    @property
    def coverage(self) -> float | None:
        return self.covered / self.trials if self.trials >= MIN_CALIBRATION else None


def _interval(errors: Iterable[float]) -> tuple[float, float] | None:
    values = list(errors)
    if len(values) < MIN_CALIBRATION:
        return None
    deciles = quantiles(values, n=10, method="inclusive")
    return deciles[0], deciles[-1]


@dataclass(frozen=True, slots=True)
class EndpointStats:
    """Evidence for one stratum; the gate fields mirror ``planning.SkillEvidence``."""

    events: int  # independent (non-overlapping) scored windows
    days: int  # distinct days with an independent score
    bias_k: float
    mae_k: float
    reference_mae_k: float  # persistence on identical windows
    coverage: float | None  # prequential share inside the calibrated interval
    nominal_coverage: float
    peak_error_k: float
    reference_peak_error_k: float
    n: int  # all scored endpoints, overlapping windows included
    error_interval_k: tuple[float, float] | None = None
    last_ts: float | None = None  # due time of the newest score

    @classmethod
    def of(
        cls,
        tally: ErrorTally,
        *,
        days: int,
        error_interval_k: tuple[float, float] | None = None,
        last_ts: float | None = None,
    ) -> EndpointStats | None:
        if not tally.n:
            return None
        return cls(
            events=tally.independent,
            days=days,
            bias_k=tally.sum_err / tally.n,
            mae_k=tally.sum_abs / tally.n,
            reference_mae_k=tally.sum_ref_abs / tally.n,
            coverage=tally.coverage,
            nominal_coverage=NOMINAL_COVERAGE,
            peak_error_k=tally.max_abs,
            reference_peak_error_k=tally.max_ref_abs,
            n=tally.n,
            error_interval_k=error_interval_k,
            last_ts=last_ts,
        )

    @property
    def skill(self) -> float | None:
        return 1.0 - self.mae_k / self.reference_mae_k if self.reference_mae_k > 0.0 else None


@dataclass(slots=True)
class _EventTally:
    hits: int = 0
    misses: int = 0  # realized, not predicted
    false_alarms: int = 0  # predicted, not realized
    quiet: int = 0  # neither
    sum_dt_s: float = 0.0  # predicted - realized time, over hits
    sum_abs_dt_s: float = 0.0
    sum_dk: float = 0.0  # predicted - realized peak excursion, over peak hits
    sum_abs_dk: float = 0.0

    def add(self, kind: EventKind, predicted: _Events, realized: _Events) -> None:
        p, r = predicted.time(kind), realized.time(kind)
        if p is None or r is None:
            if p is None and r is None:
                self.quiet += 1
            elif p is None:
                self.misses += 1
            else:
                self.false_alarms += 1
            return
        self.hits += 1
        self.sum_dt_s += p - r
        self.sum_abs_dt_s += abs(p - r)
        if kind is EventKind.PEAK:
            dk = predicted.peak_k - realized.peak_k
            self.sum_dk += dk
            self.sum_abs_dk += abs(dk)


@dataclass(frozen=True, slots=True)
class EventStats:
    hits: int
    misses: int
    false_alarms: int
    quiet: int
    timing_bias_s: float | None  # predicted - realized, over hits
    timing_mae_s: float | None
    peak_bias_k: float | None  # PEAK only
    peak_mae_k: float | None


def _day[T](days: dict[int, T], day: int, factory: Callable[[], T]) -> T:
    bucket = days.get(day)
    if bucket is None:
        bucket = days[day] = factory()
        for old in sorted(days)[:-MAX_DAYS]:
            del days[old]
    return bucket


@dataclass(slots=True)
class _Stratum:
    days: dict[int, ErrorTally] = field(default_factory=dict)
    errors: deque[float] = field(default_factory=lambda: deque(maxlen=ERROR_WINDOW))
    outcomes: Counter[Outcome] = field(default_factory=Counter)
    last_due_ts: float | None = None  # end of the newest independent window
    last_ts: float | None = None
    miss_streak: int = 0


@dataclass(slots=True)
class _EventStratum:
    days: dict[int, _EventTally] = field(default_factory=dict)
    last_end_ts: float | None = None


@dataclass(slots=True)
class _Open:
    """A registered forecast awaiting its realized trajectory."""

    forecast: Forecast
    due_min: list[int]
    predicted: _Events
    realized: _Events
    seen_ts: float  # newest sample processed
    temp: tuple[float, float]  # newest valid (ts, °C)
    confirmed: bool = False  # the plan was observed after its first settle window
    complete: bool = True  # every endpoint scored from continuous temperature

    @classmethod
    def start(cls, forecast: Forecast) -> _Open:
        predicted = _Events.start(forecast)
        for offset, temp in forecast.event_points():
            predicted.feed(offset, temp)
        origin = (forecast.issued_ts, forecast.initial_c)
        return cls(
            forecast,
            list(forecast.horizons_min),
            predicted,
            _Events.start(forecast),
            forecast.issued_ts,
            origin,
        )

    def due_ts(self, horizon_min: int) -> float:
        return self.forecast.issued_ts + horizon_min * 60.0


# -- scorer ----------------------------------------------------------------------------


class PredictorScorer:
    """Registers forecasts, scores factual outcomes and keeps bounded evidence."""

    def __init__(
        self,
        *,
        day_of: Callable[[float], int] = utc_day,
        max_gap_s: float = MAX_GAP_S,
        min_spacing_s: float = MIN_SPACING_S,
    ) -> None:
        self._day_of = day_of
        self._max_gap_s = max_gap_s
        self._min_spacing_s = min_spacing_s
        self._open: list[_Open] = []
        self._strata: dict[StratumKey, _Stratum] = {}
        self._events: dict[EventKey, _EventStratum] = {}
        self._last_ts: float | None = None
        # Audit summary of pre-schema-2 samples, never mixed into new strata.
        self.legacy: dict[str, dict[int, dict[str, float]]] = {}

    # -- registration ---------------------------------------------------------------

    def register(self, forecast: Forecast) -> bool:
        """Open ``forecast`` for scoring; a rejection is counted per horizon."""
        rejected = self._admission(forecast)
        for horizon in forecast.horizons_min:
            stratum = self._stratum(_key(forecast, horizon))
            if rejected is not None:
                stratum.outcomes[rejected] += 1
        if rejected is not None:
            return False
        self._open.append(_Open.start(forecast))
        return True

    def _admission(self, forecast: Forecast) -> Outcome | None:
        if not forecast.plausible:
            return Outcome.INVALID
        same_zone = [o.forecast for o in self._open if o.forecast.zone_id == forecast.zone_id]
        if any(
            (f.plan, f.phase, f.direction, f.siblings)
            == (forecast.plan, forecast.phase, forecast.direction, forecast.siblings)
            and abs(f.issued_ts - forecast.issued_ts) < self._min_spacing_s
            for f in same_zone
        ):
            return Outcome.DUPLICATE
        if len(same_zone) >= MAX_OPEN_PER_ZONE:
            return Outcome.OVERFLOW
        return None

    # -- resolution -----------------------------------------------------------------

    def observe(self, ts: float, observations: Mapping[str, Observation]) -> list[EndpointScore]:
        """Score open forecasts against one sample, before any learner sees it.

        ``observations`` holds every zone sampled at ``ts``; a zone left out
        has no data this sample. A sample at or before the previous one adds
        no evidence.
        """
        if self._last_ts is not None and ts <= self._last_ts:
            return []
        self._last_ts = ts
        scores: list[EndpointScore] = []
        still_open: list[_Open] = []
        for tracker in self._open:
            if self._advance(tracker, ts, observations, scores):
                still_open.append(tracker)
        self._open = still_open
        return scores

    def _advance(
        self,
        tracker: _Open,
        ts: float,
        observations: Mapping[str, Observation],
        scores: list[EndpointScore],
    ) -> bool:
        """Apply one sample to an open forecast; False once it is resolved."""
        forecast = tracker.forecast
        if ts <= tracker.seen_ts:
            return True
        if ts - tracker.seen_ts > self._max_gap_s:
            for horizon in tracker.due_min:
                late = tracker.due_ts(horizon) <= ts
                self._count(forecast, horizon, Outcome.LATE if late else Outcome.UNVERIFIED)
            return False
        offset = ts - forecast.issued_ts
        siblings = _all(
            *(
                action.admits(realized.action if (realized := observations.get(zone)) else None)
                for zone, action in forecast.siblings
            )
        )
        obs = observations.get(forecast.zone_id)
        if siblings is None:
            outcome = Outcome.UNVERIFIED
        elif siblings is False:
            outcome = Outcome.INTERRUPTED
        elif obs is None:
            return True
        else:
            verdict = forecast.plan.admits(offset, obs)
            if verdict is True:
                outcome = None
            elif verdict is None:
                outcome = Outcome.UNVERIFIED
            else:
                outcome = Outcome.INTERRUPTED if tracker.confirmed else Outcome.COUNTERFACTUAL
        if outcome is not None:
            for horizon in tracker.due_min:
                self._count(forecast, horizon, outcome)
            return False
        assert obs is not None
        tracker.seen_ts = ts
        tracker.confirmed |= offset >= forecast.plan.settle_s
        temp = obs.temp_c
        if temp is not None and math.isfinite(temp):
            self._bracket(tracker, ts, temp, scores)
        else:
            self._expire_unbracketed(tracker, ts)
        if tracker.due_min:
            return True
        if tracker.complete:
            self._record_events(tracker)
        return False

    def _bracket(self, tracker: _Open, ts: float, temp: float, scores: list[EndpointScore]) -> None:
        """Resolve endpoints between the previous valid reading and this one."""
        forecast = tracker.forecast
        t_a, y_a = tracker.temp
        bracketed = ts - t_a <= self._max_gap_s
        tracker.complete &= bracketed
        while tracker.due_min and tracker.due_ts(tracker.due_min[0]) <= ts:
            horizon = tracker.due_min.pop(0)
            if bracketed:
                actual = _lerp(t_a, y_a, ts, temp, tracker.due_ts(horizon))
                scores.append(self._score(forecast, horizon, actual))
            else:
                self._count(forecast, horizon, Outcome.MISSING)
        end_ts = forecast.issued_ts + forecast.end_s
        point_ts = min(ts, end_ts)
        tracker.realized.feed(point_ts - forecast.issued_ts, _lerp(t_a, y_a, ts, temp, point_ts))
        tracker.temp = (ts, temp)

    def _expire_unbracketed(self, tracker: _Open, ts: float) -> None:
        """No reading now: endpoints whose bracket can no longer close are missing."""
        if ts - tracker.temp[0] <= self._max_gap_s:
            return
        tracker.complete = False
        while tracker.due_min and tracker.due_ts(tracker.due_min[0]) <= ts:
            self._count(tracker.forecast, tracker.due_min.pop(0), Outcome.MISSING)

    def _score(self, forecast: Forecast, horizon: int, actual: float) -> EndpointScore:
        key = _key(forecast, horizon)
        stratum = self._stratum(key)
        due = forecast.issued_ts + horizon * 60.0
        predicted = forecast.at(horizon * 60.0)
        independent = stratum.last_due_ts is None or forecast.issued_ts >= stratum.last_due_ts
        # All factual endpoints measure error. Only disjoint windows test and
        # then update the interval, so sensor cadence cannot shrink its history.
        interval = _interval(stratum.errors) if independent else None
        error = predicted - actual
        covered = None if interval is None else interval[0] <= error <= interval[1]
        score = EndpointScore(
            key, forecast.issued_ts, predicted, actual, forecast.initial_c, independent, covered
        )
        _day(stratum.days, self._day_of(forecast.issued_ts), ErrorTally).add(score)
        stratum.outcomes[Outcome.SCORED] += 1
        stratum.last_ts = due
        if independent:
            stratum.errors.append(error)
            stratum.last_due_ts = due
            stratum.miss_streak = stratum.miss_streak + 1 if covered is False else 0
        return score

    def _record_events(self, tracker: _Open) -> None:
        forecast = tracker.forecast
        for kind in tracker.predicted.kinds():
            key = EventKey(forecast.zone_id, forecast.phase, forecast.direction, kind)
            stratum = self._events.setdefault(key, _EventStratum())
            if stratum.last_end_ts is not None and forecast.issued_ts < stratum.last_end_ts:
                continue  # overlapping window: the same realized event again
            stratum.last_end_ts = forecast.issued_ts + forecast.end_s
            day = _day(stratum.days, self._day_of(forecast.issued_ts), _EventTally)
            day.add(kind, tracker.predicted, tracker.realized)

    def _count(self, forecast: Forecast, horizon: int, outcome: Outcome) -> None:
        self._stratum(_key(forecast, horizon)).outcomes[outcome] += 1

    def _stratum(self, key: StratumKey) -> _Stratum:
        return self._strata.setdefault(key, _Stratum())

    # -- queries --------------------------------------------------------------------

    def stats(self, key: StratumKey) -> EndpointStats | None:
        """All retained evidence for ``key``, fresh or not (diagnostics)."""
        stratum = self._strata.get(key)
        if stratum is None:
            return None
        return EndpointStats.of(
            ErrorTally.merged(stratum.days.values()),
            days=sum(1 for tally in stratum.days.values() if tally.independent),
            error_interval_k=_interval(stratum.errors),
            last_ts=stratum.last_ts,
        )

    def withdrawn(self, key: StratumKey, now_ts: float) -> Withdrawn | None:
        """Why the evidence for ``key`` must not be used at ``now_ts``, if it must not."""
        stratum = self._strata.get(key)
        if stratum is None or stratum.last_ts is None:
            return None
        if now_ts - stratum.last_ts > STALE_AFTER_S:
            return Withdrawn.STALE
        if stratum.miss_streak >= DETERIORATION_STREAK:
            return Withdrawn.DETERIORATING
        return None

    def evidence(self, key: StratumKey, now_ts: float) -> EndpointStats | None:
        """Usable evidence for the authority gate: None if absent or withdrawn."""
        return None if self.withdrawn(key, now_ts) else self.stats(key)

    def outcomes(self, key: StratumKey) -> Counter[Outcome]:
        stratum = self._strata.get(key)
        return Counter() if stratum is None else Counter(stratum.outcomes)

    def event_stats(self, key: EventKey) -> EventStats | None:
        stratum = self._events.get(key)
        if stratum is None:
            return None
        t = _EventTally()
        for day in stratum.days.values():
            for f in fields(_EventTally):
                setattr(t, f.name, getattr(t, f.name) + getattr(day, f.name))
        peak = key.kind is EventKind.PEAK and t.hits
        return EventStats(
            t.hits,
            t.misses,
            t.false_alarms,
            t.quiet,
            t.sum_dt_s / t.hits if t.hits else None,
            t.sum_abs_dt_s / t.hits if t.hits else None,
            t.sum_dk / t.hits if peak else None,
            t.sum_abs_dk / t.hits if peak else None,
        )

    def strata(self) -> list[StratumKey]:
        return sorted(self._strata, key=_sort_key)

    def event_strata(self) -> list[EventKey]:
        return sorted(self._events, key=_sort_key)

    def open_count(self, zone_id: str | None = None) -> int:
        return sum(1 for o in self._open if zone_id in (None, o.forecast.zone_id))

    # -- persistence ----------------------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        """Bounded snapshot. Open forecasts are not kept: they persist as ``expired``."""
        expired = Counter(_key(o.forecast, h) for o in self._open for h in o.due_min)
        return {
            "schema": SCHEMA,
            "endpoints": [
                {
                    "key": _key_out(key),
                    "days": [[day, *astuple(t)] for day, t in sorted(st.days.items())],
                    "errors": list(st.errors),
                    "outcomes": {
                        str(outcome): count
                        for outcome, count in (
                            st.outcomes + Counter({Outcome.EXPIRED: expired[key]})
                        ).items()
                    },
                    "last_due_ts": st.last_due_ts,
                    "last_ts": st.last_ts,
                    "miss_streak": st.miss_streak,
                }
                for key, st in self._strata.items()
            ],
            "events": [
                {
                    "key": _key_out(key),
                    "days": [[day, *astuple(t)] for day, t in sorted(st.days.items())],
                    "last_end_ts": st.last_end_ts,
                }
                for key, st in self._events.items()
            ],
            "legacy": {
                zone: {str(h): s for h, s in by_h.items()} for zone, by_h in self.legacy.items()
            },
        }

    @classmethod
    def from_dict(cls, data: Any, **options: Any) -> PredictorScorer:
        """Restore what validates; a corrupt entry is dropped, never repaired.

        A dump without ``schema`` is the pre-phase scorer: its samples are
        summarised into :attr:`legacy` for audit only. A newer schema starts
        fresh (evidence is re-earned rather than misread).
        """
        scorer = cls(**options)
        if not isinstance(data, Mapping):
            return scorer
        if "schema" not in data:
            scorer.legacy = _legacy_summary(data.get("scored"))
            return scorer
        schema = data["schema"]
        if schema not in (2, SCHEMA):
            return scorer
        for item in data.get("endpoints") or ():
            try:
                key = StratumKey(*_key_in(item["key"], int))
                scorer._strata[key] = _stratum_in(item, schema)
            except (TypeError, ValueError, KeyError, IndexError):
                continue
        for item in data.get("events") or ():
            try:
                key = EventKey(*_key_in(item["key"], EventKind))
                scorer._events[key] = _EventStratum(
                    _days_in(item["days"], _EventTally), _optional(item.get("last_end_ts"))
                )
            except (TypeError, ValueError, KeyError, IndexError):
                continue
        scorer.legacy = _legacy_in(data.get("legacy"))
        return scorer


def _key(forecast: Forecast, horizon: int) -> StratumKey:
    return StratumKey(forecast.zone_id, forecast.phase, forecast.direction, horizon)


def _sort_key(key: StratumKey | EventKey) -> tuple[str, ...]:
    return tuple(str(part or "") for part in astuple(key))


def _key_out(key: StratumKey | EventKey) -> list[Any]:
    zone, phase, direction, last = astuple(key)
    return [zone, str(phase), None if direction is None else str(direction), last]


def _key_in(raw: Any, last: Callable[[Any], Any]) -> tuple[Any, ...]:
    zone, phase, direction, tail = raw
    return (
        str(zone),
        Phase(phase),
        None if direction is None else Direction(direction),
        last(tail),
    )


def _optional(value: Any) -> float | None:
    return None if value is None else require_finite(value)


def _days_in[T](rows: Any, cls: type[T]) -> dict[int, T]:
    """Day buckets of a tally dataclass: integer fields must be whole and >= 0."""
    columns = fields(cls)  # type: ignore[arg-type]
    days: dict[int, T] = {}
    for day, *values in rows:
        if len(values) != len(columns):
            raise ValueError("tally width")
        parsed = []
        for column, raw in zip(columns, values, strict=True):
            number = require_finite(raw)
            if isinstance(column.default, int):
                if number < 0 or number != int(number):
                    raise ValueError("count must be a whole number >= 0")
                number = int(number)
            parsed.append(number)
        days[int(day)] = cls(*parsed)
    return {day: days[day] for day in sorted(days)[-MAX_DAYS:]}


def _stratum_in(item: Mapping[str, Any], schema: int) -> _Stratum:
    errors = [require_finite(e) for e in item.get("errors") or ()]
    outcomes = Counter({Outcome(k): int(v) for k, v in (item.get("outcomes") or {}).items()})
    if any(v < 0 for v in outcomes.values()):
        raise ValueError("negative outcome count")
    days = _days_in(item["days"], ErrorTally)
    miss_streak = max(0, int(item.get("miss_streak") or 0))
    # Schema 2 calibrated on every endpoint. Only retain that calibration
    # when the day buckets account for every lifetime score as independent.
    # Otherwise even independent misses were judged against a suspect interval.
    if schema == 2 and outcomes[Outcome.SCORED] != sum(t.independent for t in days.values()):
        errors.clear()
        miss_streak = 0
        for tally in days.values():
            tally.trials = tally.covered = 0
    return _Stratum(
        days=days,
        errors=deque(errors[-ERROR_WINDOW:], maxlen=ERROR_WINDOW),
        outcomes=outcomes,
        last_due_ts=_optional(item.get("last_due_ts")),
        last_ts=_optional(item.get("last_ts")),
        miss_streak=miss_streak,
    )


def _legacy_summary(scored: Any) -> dict[str, dict[int, dict[str, float]]]:
    """Bias / MAE / n of the pre-phase scorer's samples, by zone and horizon."""
    summary: dict[str, dict[int, dict[str, float]]] = {}
    for key, samples in (scored or {}).items() if isinstance(scored, Mapping) else ():
        zone, _, horizon = str(key).rpartition("|")
        try:
            errors = [require_finite(s["error_k"]) for s in samples]
            if errors:
                summary.setdefault(zone, {})[int(horizon)] = {
                    "bias_k": round(math.fsum(errors) / len(errors), 3),
                    "mae_k": round(math.fsum(abs(e) for e in errors) / len(errors), 3),
                    "n": len(errors),
                }
        except (TypeError, ValueError, KeyError):
            continue
    return summary


def _legacy_in(raw: Any) -> dict[str, dict[int, dict[str, float]]]:
    out: dict[str, dict[int, dict[str, float]]] = {}
    for zone, by_horizon in (raw or {}).items() if isinstance(raw, Mapping) else ():
        try:
            out[str(zone)] = {
                int(h): {
                    "bias_k": require_finite(s["bias_k"]),
                    "mae_k": require_finite(s["mae_k"]),
                    "n": int(s["n"]),
                }
                for h, s in by_horizon.items()
            }
        except (TypeError, ValueError, KeyError, AttributeError):
            continue
    return out
