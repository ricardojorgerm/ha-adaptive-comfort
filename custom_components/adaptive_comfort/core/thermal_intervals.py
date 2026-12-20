"""Synchronized thermal intervals: which ticks may teach which estimator.

The HA adapter emits one ``ThermalTick`` per zone per control tick. The
``ZoneIntervalBuilder`` integrates ticks into ~5 min ``ZoneInterval``s: the
temperature increment over [t0, t1] paired with the time-averaged outdoor,
house and indoor temperatures of exactly those ticks (no smoothed endpoints
against a current outdoor reading). Any discontinuity drops the open
interval, so a derivative never spans an unknown transition.

Each closed interval is classified:

* ``PASSIVE`` - every head in the house available and selected off, no
  compression evidence, and the plant settled: quiet for ``PASSIVE_SETTLE_S``
  (three fast coil / supply-air / fabric time constants after any head's
  run), or earlier once this room's own reports show the residual of the
  run has decayed (``tail_decay.TailDecay``). The measured path needs a
  quiet start that ends known activity (own heads selected, or qualified
  compression) on an external sensor with real report times; startup, gaps,
  clock steps, sensor dropouts and segment changes keep the full settle.
  Only unheld intervals train the passive model directly. A zone left idle while a
  sibling runs is *not* passive.
* ``DELIVERY`` - this zone selects a compressor direction, with a phase
  (start-up lag, steady, hold) so a lagging response is not read as the
  wrong direction.
* ``TAIL`` - this zone's own sole run just ended and the plant is otherwise
  quiet but not yet settled. Its first off interval can include the electrical
  stop debounce. Only fully quiet intervals enter the residual record.
  While a residual record is open, every quiet interval on it (tail,
  settling or settled ``PASSIVE`` marked ``held``) waits ``SETTLING_RELEASE_S``
  or until the record ends, and is then released as a ``SettlingSample``: the
  step response to switching off, with the fitted residual (fast coil, plus
  slow fabric once the record shows one). Corrected readings can propose
  parameters. Only confirmed late intervals train and validate the raw fit.
* ``SIBLING`` - local heads off and settled, one other zone conditioning.
  Exchange evidence only, never passive training or local AC delivery.
* ``UNSUPPORTED`` - anything else (fan only, unavailable
  or ambiguous heads, still settling after someone else's run).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from enum import StrEnum
from typing import Protocol

from .drift import TempSource
from .exchange import ExchangeHistory, ExchangeWindow, SiblingReading
from .numeric import all_finite
from .persisted import bump
from .tail_decay import MAX_RECORD_S, RATE_TOL_K_H, Residual, TailDecay, TailReason
from .types import MODE_COOL, MODE_FAN, MODE_HEAT
from .types import THERMAL_INTERVAL_S as INTERVAL_S

MAX_TICK_GAP_S = 150.0
PASSIVE_SETTLE_S = 2700.0  # three ~15 min fast (air / coil / supply) time constants
# A held interval is released this long after it closes: about two of the
# slowest fabric time constants the record can resolve, so a slow tail that
# only a longer record shows still corrects it. The rest go when the record
# ends (the next run, a segment change, or MAX_RECORD_S).
SETTLING_RELEASE_S = 5400.0
# Past the fixed settle, a record keeps holding intervals only while it still
# measures a residual; one that cannot measure hands over to the fixed settle.
MEASURED_RESIDUAL = frozenset({TailReason.RESIDUAL, TailReason.SLOW_TAIL})
DELIVERY_LAG_S = 600.0
_REPORTED_DIRECTIONS = {"heating": MODE_HEAT, "cooling": MODE_COOL, "drying": MODE_COOL}


def local_day(ts: float, local_hour: float) -> int:
    """Local calendar day of an epoch instant (stable for UTC offsets < 12 h)."""
    return round((ts - local_hour * 3600.0) / 86400.0)


# -- head activity ----------------------------------------------------------------------


class HeadReading(Protocol):
    """Per-head observation consumed here (``heads.HeadObservation`` conforms)."""

    @property
    def available(self) -> bool: ...

    @property
    def selected_mode(self) -> str | None: ...

    @property
    def directions(self) -> frozenset[str] | None: ...

    @property
    def reported_action(self) -> str | None: ...

    @property
    def observed_ts(self) -> float: ...


class ZoneActivity(StrEnum):
    """What one zone's heads do this tick, from selection and reported action."""

    OFF = "off"  # every head available and selected off
    FAN = "fan"  # fan-only selected, no compressor direction
    HEAT = "heat"
    HEAT_IDLE = "heat_idle"  # heat selected, no head reports heating (hold / idle)
    COOL = "cool"
    COOL_IDLE = "cool_idle"
    CONFLICT = "conflict"  # opposite compressor directions selected in one zone
    UNKNOWN = "unknown"  # unavailable head, unknown or ambiguous (auto) selection

    @property
    def direction(self) -> str | None:
        if self in (ZoneActivity.HEAT, ZoneActivity.HEAT_IDLE):
            return MODE_HEAT
        if self in (ZoneActivity.COOL, ZoneActivity.COOL_IDLE):
            return MODE_COOL
        return None

    @property
    def reported_active(self) -> bool:
        return self in (ZoneActivity.HEAT, ZoneActivity.COOL)

    @property
    def group(self) -> str:
        """Segment group: a direction, or the activity itself."""
        return self.direction or self.value


def zone_activity(
    heads: Sequence[HeadReading], *, at_ts: float | None = None, max_age_s: float = 1800.0
) -> ZoneActivity:
    """Classify a zone's heads. Unknown is never mistaken for off."""
    if not heads or not all(h.available for h in heads):
        return ZoneActivity.UNKNOWN
    if at_ts is not None and any(not 0.0 <= at_ts - h.observed_ts <= max_age_s for h in heads):
        return ZoneActivity.UNKNOWN
    selections = [h.directions for h in heads]
    if any(d is None or len(d) > 1 for d in selections):
        return ZoneActivity.UNKNOWN
    directions: set[str] = set()
    for d in selections:
        directions |= d or frozenset()
    reports = {h.reported_action for h in heads}
    if reports.intersection({"preheating", "defrosting"}):
        return ZoneActivity.UNKNOWN
    active_modes = set()
    for head, selected in zip(heads, selections, strict=True):
        reported = _REPORTED_DIRECTIONS.get(head.reported_action)
        if reported is None:
            continue
        if reported not in (selected or ()):
            return ZoneActivity.CONFLICT
        active_modes.add(reported)
    if len(directions) > 1:
        return ZoneActivity.CONFLICT
    if not directions:
        if "fan" in reports or any(h.selected_mode == MODE_FAN for h in heads):
            return ZoneActivity.FAN
        return ZoneActivity.OFF
    direction = directions.pop()
    if direction == MODE_HEAT:
        return ZoneActivity.HEAT if direction in active_modes else ZoneActivity.HEAT_IDLE
    return ZoneActivity.COOL if direction in active_modes else ZoneActivity.COOL_IDLE


# -- ticks and intervals ------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ThermalTick:
    """One control-tick observation for one zone, built by the HA adapter.

    ``plant_quiet``: every head in the house is available and selected off
    and no compression evidence exists. ``sole_active``: every head outside
    this zone is available and selected off. ``compression_active``: fresh,
    qualified electrical evidence of compression (None when unknown); with
    this zone's own selected heads it is the only proof that a quiet start
    ends real activity rather than an unknown or unqualified plant.
    """

    ts: float
    local_hour: float
    t_in: float | None
    temp_source: str | None
    temp_trusted: bool
    t_out: float | None
    ambient_trusted: bool
    activity: ZoneActivity
    plant_quiet: bool
    sole_active: bool
    t_house: float | None = None
    house_key: str | None = None  # composition of the house-other mean
    door_open: bool = True
    indoor_fans_on: bool = False
    outdoor_exhaust_on: bool = False
    solar_scale: float = 1.0
    rain_sink_k_per_h: float = 0.0
    w_in: float | None = None  # indoor humidity ratio from a trusted reading
    w_out: float | None = None  # outdoor humidity ratio paired with trusted ambient
    p_ac_w: float | None = None  # plant electrical residual; None when unqualified
    temp_observed_ts: float | None = None  # actual room report, when given by the adapter
    sibling: SiblingReading | None = None
    compression_active: bool | None = None
    phase_held: bool = False  # established phase through a brief gap, no electrical energy
    unverified_zones: tuple[str, ...] = ()  # heads unavailable or contradictory this tick


@dataclass(frozen=True, slots=True)
class ZoneInterval:
    """Synchronized interval: endpoint temperatures and time-averaged inputs."""

    start_ts: float
    end_ts: float
    t_start: float
    t_end: float
    t_in_mean: float
    t_out_mean: float
    t_house_mean: float | None
    local_hour_mid: float
    solar_scale: float = 1.0
    rain_sink_k_per_h: float = 0.0
    door_open: bool = True
    indoor_fans_on: bool = False
    outdoor_exhaust_on: bool = False
    w_start: float | None = None
    w_end: float | None = None
    w_out_mean: float | None = None
    w_in_mean: float | None = None

    @property
    def dt_h(self) -> float:
        return (self.end_ts - self.start_ts) / 3600.0

    @property
    def rate_k_per_h(self) -> float:
        return (self.t_end - self.t_start) / self.dt_h

    @property
    def day(self) -> int:
        return local_day(0.5 * (self.start_ts + self.end_ts), self.local_hour_mid)

    def measurement_problem(self) -> str | None:
        """Check operands before computing a derivative or evaluating harmonics."""
        optional = () if self.t_house_mean is None else (self.t_house_mean,)
        if not all_finite(
            (
                *optional,
                self.start_ts,
                self.end_ts,
                self.t_start,
                self.t_end,
                self.t_in_mean,
                self.t_out_mean,
                self.local_hour_mid,
                self.solar_scale,
                self.rain_sink_k_per_h,
            )
        ):
            return "nonfinite"
        if not INTERVAL_S <= self.end_ts - self.start_ts <= 2.0 * INTERVAL_S:
            return "duration"
        return None


class IntervalKind(StrEnum):
    PASSIVE = "passive"
    SIBLING = "sibling_only"
    DELIVERY = "delivery"
    TAIL = "tail"
    UNSUPPORTED = "unsupported"


class DeliveryPhase(StrEnum):
    STARTUP = "startup"  # within DELIVERY_LAG_S of the run's first reported activity
    STEADY = "steady"
    HOLD = "hold"  # direction selected, no head reports compression
    TAIL = "tail"


@dataclass(frozen=True, slots=True)
class IntervalOutcome:
    interval: ZoneInterval
    kind: IntervalKind
    reason: str | None = None  # why an interval is unsupported
    direction: str | None = None
    phase: DeliveryPhase | None = None
    sole_active: bool = False
    # Plant electrical Wh over exactly this interval (trapezoid over the same
    # ticks); None when any tick lacked a qualified reading.
    energy_wh: float | None = None
    # Identity of the run a delivery or tail interval belongs to: the first
    # tick that selected its direction (episodes never span two runs).
    run_started_ts: float | None = None
    # A passive interval held on the residual record: it trains when released
    # as a ``SettlingSample``, never directly.
    held: bool = False


@dataclass(frozen=True, slots=True)
class SettlingSample:
    """A whole-plant quiet interval on a residual record, with the run's fitted residual.

    ``settled``: eligible for uncorrected learning at release. The original
    verdict must still stand after checking for slow decay.
    """

    interval: ZoneInterval
    residual: Residual
    settled: bool = False


@dataclass(slots=True)
class ShutdownReview:
    """One decay record across all release batches, including refused intervals."""

    quiet_ts: float
    end_reason: str = ""
    reports: int = 0
    settled: int = 0
    corrected: int = 0
    refused: dict[str, int] = field(default_factory=dict)
    best_bound: float | None = None

    @property
    def blocker(self) -> str | None:
        """Explain the final check even when the provisional verdict was decayed."""
        if self.settled:
            return None
        if self.best_bound is not None and self.best_bound > RATE_TOL_K_H:
            return "residual_bound_too_high"
        if self.end_reason == TailReason.DECAYED:
            return (
                "residual_uncertain"
                if "residual_uncertain" in self.refused
                else "no_settled_interval"
            )
        return self.end_reason

    def diagnostics(self) -> dict:
        return {
            "quiet_ts": self.quiet_ts,
            "end_reason": self.end_reason,
            "validation_blocker": self.blocker,
            "reports": self.reports,
            "settled_intervals": self.settled,
            "corrected_intervals": self.corrected,
            "refused_intervals": dict(self.refused),
            "lowest_raw_bound_k_per_h": self.best_bound,
            "required_bound_k_per_h": RATE_TOL_K_H,
        }


@dataclass(frozen=True, slots=True)
class TickResult:
    elapsed_h: float
    passive_observable: bool  # the plant is quiet and settled at this tick
    closed: IntervalOutcome | None = None
    discarded: str | None = None  # why an open interval was dropped
    input_problem: str | None = None  # also reported when no interval could start
    # Settling intervals released this tick, oldest first, before ``closed``.
    settling: tuple[SettlingSample, ...] = ()
    checking_decay: bool = False
    shutdown: ShutdownReview | None = None
    # Distinct reports on the finished record, before any residual correction.
    trajectory: tuple[ThermalTick, ...] = ()


@dataclass
class _Run:
    """This zone's current or last run in one direction."""

    direction: str
    started_ts: float  # first tick that selected the direction
    active_since: float | None = None  # first tick a head reported compression
    ended_ts: float | None = None
    sole: bool = True  # no other zone ran at any tick of the run


def _tick_problem(tick: ThermalTick) -> str | None:
    if tick.t_in is None or not math.isfinite(tick.t_in):
        return "temp_missing"
    if not tick.temp_trusted:
        return "temp_untrusted"
    if tick.temp_observed_ts is not None and not (
        math.isfinite(tick.temp_observed_ts) and tick.temp_observed_ts <= tick.ts
    ):
        return "temp_report_time"
    if tick.t_out is None or not math.isfinite(tick.t_out) or not tick.ambient_trusted:
        return "ambient_untrusted"
    house = () if tick.t_house is None else (tick.t_house,)
    if not all_finite((*house, tick.local_hour, tick.solar_scale, tick.rain_sink_k_per_h)):
        return "inputs_nonfinite"
    return None


def _known_activity(tick: ThermalTick) -> bool:
    """Real plant activity, never an unknown or unqualified plant."""
    own = tick.activity not in (ZoneActivity.OFF, ZoneActivity.UNKNOWN)
    return own or (tick.compression_active is True and not tick.phase_held)


def _segment_key(tick: ThermalTick) -> tuple:
    return (
        tick.activity.group,
        tick.temp_source,
        tick.house_key,
        tick.t_house is None,
        tick.door_open,
        tick.indoor_fans_on,
        tick.outdoor_exhaust_on,
    )


def _trapezoid_mean(
    ticks: Sequence[ThermalTick], value: Callable[[ThermalTick], float | None]
) -> float | None:
    """Time-weighted mean over the ticks; None when any value is missing."""
    values = [value(t) for t in ticks]
    if any(v is None or not math.isfinite(v) for v in values):
        return None
    total = sum(
        0.5 * (values[i] + values[i + 1]) * (ticks[i + 1].ts - ticks[i].ts)
        for i in range(len(ticks) - 1)
    )
    return total / (ticks[-1].ts - ticks[0].ts)


def integrate_ticks(ticks: Sequence[ThermalTick]) -> ZoneInterval:
    first, last = ticks[0], ticks[-1]
    span_h = (last.ts - first.ts) / 3600.0
    w_in_mean = _trapezoid_mean(ticks, lambda t: t.w_in)
    return ZoneInterval(
        start_ts=first.ts,
        end_ts=last.ts,
        t_start=first.t_in,
        t_end=last.t_in,
        t_in_mean=_trapezoid_mean(ticks, lambda t: t.t_in),
        t_out_mean=_trapezoid_mean(ticks, lambda t: t.t_out),
        t_house_mean=_trapezoid_mean(ticks, lambda t: t.t_house),
        # Elapsed epoch time, not averaged clock hours: robust to a DST jump.
        local_hour_mid=(first.local_hour + 0.5 * span_h) % 24.0,
        solar_scale=_trapezoid_mean(ticks, lambda t: t.solar_scale),
        rain_sink_k_per_h=_trapezoid_mean(ticks, lambda t: t.rain_sink_k_per_h),
        door_open=first.door_open,
        indoor_fans_on=first.indoor_fans_on,
        outdoor_exhaust_on=first.outdoor_exhaust_on,
        w_start=first.w_in if w_in_mean is not None else None,
        w_end=last.w_in if w_in_mean is not None else None,
        w_out_mean=_trapezoid_mean(ticks, lambda t: t.w_out),
        w_in_mean=w_in_mean,
    )


def _energy_wh(ticks: Sequence[ThermalTick]) -> float | None:
    mean_w = _trapezoid_mean(ticks, lambda t: t.p_ac_w)
    if mean_w is None:
        return None
    return mean_w * (ticks[-1].ts - ticks[0].ts) / 3600.0


class ZoneIntervalBuilder:
    """Accumulates one zone's ticks into synchronized intervals and classifies them.

    Any discontinuity (tick gap, clock step, untrusted or switched source,
    door / fan / house-composition change, change of activity group) drops
    the open interval. Plant quiet time and the zone's run are tracked
    across intervals; a gap resets both because what happened is unknown.
    """

    def __init__(
        self,
        *,
        length_s: float = INTERVAL_S,
        settle_s: float = PASSIVE_SETTLE_S,
        lag_s: float = DELIVERY_LAG_S,
    ) -> None:
        self.length_s = length_s
        self.settle_s = settle_s
        # This room's learned coil settle (``DeliveryBook.settle_s``), replacing
        # ``settle_s`` once runs have taught it. Only used when the room's own
        # reports cannot measure the decay.
        self.learned_settle_s: float | None = None
        self.lag_s = lag_s
        self.plant_quiet_since: float | None = None
        self.off_since: float | None = None
        self.exchange = ExchangeHistory()
        self.counts: dict[str, int] = {}
        # Measured residual decay since the plant fell silent, and the segment
        # (source, door, fans, house composition) its reports belong to.
        self.tail: TailDecay | None = None
        self._tail_key: tuple | None = None
        self._settling: list[tuple[ZoneInterval, bool]] = []  # held, with settled flag
        self._released: list[SettlingSample] = []
        self._last_release: dict | None = None
        self._review: ShutdownReview | None = None
        self._completed: ShutdownReview | None = None
        self._reports: list[ThermalTick] = []
        self._trajectory: tuple[ThermalTick, ...] = ()
        self._activity_seen = False  # a quiet start is timed only after known activity
        self._ticks: list[ThermalTick] = []
        self._last_ts: float | None = None
        self._run: _Run | None = None

    @property
    def fixed_settle_s(self) -> float:
        return self.settle_s if self.learned_settle_s is None else self.learned_settle_s

    @property
    def open_start_ts(self) -> float | None:
        """Start of the open interval: the boundary electrical energy integrates from."""
        return self._ticks[0].ts if self._ticks else None

    def add(self, tick: ThermalTick) -> TickResult:
        self._completed = None
        self._trajectory = ()
        previous = self._last_ts
        if not math.isfinite(tick.ts):
            self._reset()
            bump(self.counts, "discarded:clock_nonfinite")
            return TickResult(0.0, False, discarded="clock_nonfinite")
        if tick.ts == previous:
            return TickResult(0.0, self._settled(tick.ts), checking_decay=self.tail is not None)
        self._last_ts = tick.ts
        if previous is not None and tick.ts < previous:
            # Adopt the new timeline (no lockout after a clock step) but trust
            # nothing that spanned it.
            self._reset()
            bump(self.counts, "discarded:clock_backwards")
            return TickResult(0.0, False, discarded="clock_backwards")
        elapsed_s = 0.0 if previous is None else tick.ts - previous
        discarded = None
        if elapsed_s > MAX_TICK_GAP_S:
            discarded = "gap" if self._ticks else None
            self._reset()
        if tick.phase_held:
            # Keep genuine temperature reports. A held phase cannot start a
            # quiet clock or supply the first evidence of a sibling run.
            previous = self._ticks[-1].sibling if self._ticks else None
            peer = tick.sibling
            if (
                previous is None
                or peer is None
                or previous.zone_id != peer.zone_id
                or previous.direction != peer.direction
                or tick.compression_active is not True
            ):
                peer = None
            tick = replace(
                tick,
                p_ac_w=None,
                sibling=peer,
                plant_quiet=(
                    tick.plant_quiet
                    and tick.compression_active is False
                    and self.plant_quiet_since is not None
                ),
            )
            bump(self.counts, "accounting_step:phase_held")
        self._track(tick)
        problem = _tick_problem(tick)
        if problem is not None:
            self._end_tail(problem)  # a dropout breaks the measured record
            discarded = problem if self._ticks else discarded
            self._ticks = []
        else:
            self._observe_tail(tick)
            if self._ticks and _segment_key(self._ticks[0]) != _segment_key(tick):
                discarded, self._ticks = "segment_change", []
        closed = None
        if problem is None:
            self._ticks.append(tick)
            if tick.ts - self._ticks[0].ts >= self.length_s:
                closed = self._close()
                self._ticks = [tick]
        if discarded is not None:
            bump(self.counts, f"discarded:{discarded}")
        if self.tail is not None:
            self.tail.evaluate(tick.ts)
        released, self._released = tuple(self._released), []
        return TickResult(
            elapsed_s / 3600.0,
            self._settled(tick.ts),
            closed,
            discarded,
            problem,
            released,
            checking_decay=self.tail is not None,
            shutdown=self._completed,
            trajectory=self._trajectory,
        )

    def _reset(self) -> None:
        self._end_tail("reset")
        self._run = self.off_since = self.plant_quiet_since = None
        self._activity_seen = False
        self._ticks = []

    def _settled(self, ts: float) -> bool:
        """Measured decay when this room has a residual record; else the fixed settle."""
        since = self.plant_quiet_since
        if since is None:
            return False
        if self.tail is not None:
            return self.tail.settled_at(ts)
        return ts - since >= max(self.settle_s, self.fixed_settle_s)

    def _end_tail(self, outcome: str | None = None) -> None:
        """Close the residual record, counting how its quiet period ended."""
        tail = self.tail
        if tail is None:
            return
        if outcome is None:
            outcome = "none" if tail.last is None else tail.last.reason.value
        if outcome in (
            TailReason.DECAYED,
            TailReason.SLOW_TAIL,
            TailReason.RESIDUAL,
            "record_full",
        ):
            self._trajectory = tuple(self._reports)
        self._reports.clear()
        bump(self.counts, f"tail_decay:{outcome}")
        self._release(self._last_ts)
        if self._review is not None:
            self._review.end_reason = outcome
            self._review.reports = tail.reports
            self._completed, self._review = self._review, None
        self.tail = self._tail_key = None

    def _release(self, at_ts: float | None, before_ts: float = math.inf) -> None:
        """Correct held intervals ending by ``before_ts`` with every report so far."""
        tail = self.tail
        held = [h for h in self._settling if h[0].end_ts <= before_ts]
        self._settling = [h for h in self._settling if h[0].end_ts > before_ts]
        if tail is None or at_ts is None or not held:
            return
        if self._review is None:
            self._review = ShutdownReview(tail.quiet_ts)
        review = self._review
        spans = [(i.start_ts, i.end_ts) for i, _ in held]
        for (interval, settled), residual in zip(held, tail.residuals(spans, at_ts), strict=True):
            if isinstance(residual, str):
                bump(self.counts, f"settling_refused:{residual}")
                bump(review.refused, residual)
                continue
            # The original verdict must still stand. A measured bound
            # replaces the fallback clock only on this complete record.
            settled = settled and tail.settled_at(interval.start_ts) and residual.raw_safe
            if settled:
                review.settled += 1
            else:
                review.corrected += 1
            bound = residual.raw_bound_k_per_h
            if bound is not None and (review.best_bound is None or bound < review.best_bound):
                review.best_bound = bound
            self._last_release = {
                "quiet_ts": tail.quiet_ts,
                "interval_start_ts": interval.start_ts,
                "raw_bound_k_per_h": residual.raw_bound_k_per_h,
                "settled": settled,
            }
            bump(self.counts, "settled_released" if settled else "settling_released")
            self._released.append(SettlingSample(interval, residual, settled))

    def _observe_tail(self, tick: ThermalTick) -> None:
        """Feed one reading to the residual record while it can still measure the residual."""
        if self.tail is None:
            return
        quiet_s = tick.ts - self.plant_quiet_since
        if quiet_s >= MAX_RECORD_S:
            self._end_tail("record_full")
            return
        if quiet_s >= max(self.settle_s, self.fixed_settle_s) and not self.tail.settled_at(tick.ts):
            last = self.tail.last
            if last is None or last.reason not in MEASURED_RESIDUAL:
                self._end_tail()  # nothing measured: the fixed settle takes over
                return
        if _segment_key(tick) != self._tail_key:
            self._end_tail("segment_change")
        elif tick.temp_observed_ts is not None:  # a re-polled value is not a report
            before = self.tail.reports
            self.tail.observe(tick.temp_observed_ts, tick.t_in)
            if self.tail.reports > before and tick.ts - tick.temp_observed_ts <= MAX_TICK_GAP_S:
                self._reports.append(
                    replace(
                        tick,
                        ts=tick.temp_observed_ts,
                        local_hour=(tick.local_hour + (tick.temp_observed_ts - tick.ts) / 3600)
                        % 24,
                    )
                )

    def _track(self, tick: ThermalTick) -> None:
        if tick.activity is not ZoneActivity.OFF:
            self.off_since = None
        elif self.off_since is None:
            self.off_since = tick.ts
        if not tick.plant_quiet:
            self.plant_quiet_since = None
            self._activity_seen |= _known_activity(tick)
            self._end_tail()
        elif self.plant_quiet_since is None:
            self.plant_quiet_since = tick.ts
            if self._activity_seen and tick.temp_source == TempSource.EXTERNAL:
                self.tail, self._tail_key = TailDecay(tick.ts), _segment_key(tick)
            self._activity_seen = False  # each quiet start must follow its own activity
        direction = tick.activity.direction
        run = self._run
        if direction is None:
            if not tick.sole_active:
                self._run = None  # a sibling runs: the old tail is no longer this zone's alone
            elif run is not None and run.ended_ts is None:
                run.ended_ts = tick.ts
            return
        if run is None or run.direction != direction or run.ended_ts is not None:
            run = self._run = _Run(direction, tick.ts)
        if tick.activity.reported_active and run.active_since is None:
            run.active_since = tick.ts
        run.sole = run.sole and tick.sole_active

    def _close(self) -> IntervalOutcome:
        ticks = self._ticks
        interval = integrate_ticks(ticks)
        if self.tail is not None:
            self.tail.evaluate(ticks[0].ts)  # judged with the interval's own reports
            self._release(ticks[-1].ts, ticks[-1].ts - SETTLING_RELEASE_S)
        kind, reason, direction, phase = self._classify(interval)
        held = self._holds(kind, reason)
        if held:
            self._settling.append((interval, kind is IntervalKind.PASSIVE))
        bump(self.counts, kind.value if reason is None else f"{kind.value}:{reason}")
        run = self._run if direction is not None else None
        return IntervalOutcome(
            interval=interval,
            kind=kind,
            reason=reason,
            direction=direction,
            phase=phase,
            sole_active=all(t.sole_active for t in ticks),
            energy_wh=_energy_wh(ticks),
            run_started_ts=None if run is None else run.started_ts,
            held=held and kind is IntervalKind.PASSIVE,
        )

    def _holds(self, kind: IntervalKind, reason: str | None) -> bool:
        """A quiet interval on this room's residual record, settled or not."""
        if self.tail is None or not all(t.plant_quiet for t in self._ticks):
            return False
        return kind in (IntervalKind.PASSIVE, IntervalKind.TAIL) or (
            kind is IntervalKind.UNSUPPORTED and reason == "settling"
        )

    def _exchange_window(self, interval: ZoneInterval) -> ExchangeWindow | None:
        """Only off intervals reach here. Require fresh evidence from both rooms."""
        if self.off_since is None or interval.start_ts - self.off_since < self.fixed_settle_s:
            return None
        ticks = self._ticks
        first, last = ticks[0], ticks[-1]
        if first.temp_source != TempSource.EXTERNAL or interval.t_house_mean is None:
            return None
        if first.indoor_fans_on or first.outdoor_exhaust_on:
            return None
        source = first.sibling
        if source is None or interval.measurement_problem() is not None:
            return None
        room_ts = peer_ts = 0.0
        for tick in ticks:
            peer = tick.sibling
            if peer is None or tick.plant_quiet or tick.sole_active:
                return None
            if tick.temp_observed_ts is None or (tick.p_ac_w is None and not tick.phase_held):
                return None
            if peer.zone_id != source.zone_id or peer.direction != source.direction:
                return None
            if peer.door_open != source.door_open:
                return None
            if tick.temp_observed_ts < room_ts or not peer_ts <= peer.observed_ts <= tick.ts:
                return None
            room_ts, peer_ts = tick.temp_observed_ts, peer.observed_ts
        # Both sensors must have reported inside this interval, even if an
        # older but still usable report arrived late.
        if min(room_ts, peer_ts) <= first.ts:
            return None
        mean = _trapezoid_mean(ticks, lambda t: t.sibling.temp_c)
        if mean is None:
            return None
        return ExchangeWindow(
            start_ts=interval.start_ts,
            end_ts=interval.end_ts,
            sibling_id=source.zone_id,
            direction=source.direction,
            door_open=interval.door_open,
            sibling_door_open=source.door_open,
            local_hour=interval.local_hour_mid,
            room_c=interval.t_in_mean,
            sibling_c=mean,
            outdoor_c=interval.t_out_mean,
            house_other_c=interval.t_house_mean,
            room_change_k=interval.t_end - interval.t_start,
            sibling_change_k=last.sibling.temp_c - source.temp_c,
            solar_scale=interval.solar_scale,
            rain_sink_k_per_h=interval.rain_sink_k_per_h,
        )

    def _classify(
        self, interval: ZoneInterval
    ) -> tuple[IntervalKind, str | None, str | None, DeliveryPhase | None]:
        ticks = self._ticks
        first = ticks[0]
        start_report, end_report = first.temp_observed_ts, ticks[-1].temp_observed_ts
        if start_report is not None and end_report is not None and end_report <= start_report:
            return IntervalKind.UNSUPPORTED, "temp_report_repeated", None, None
        activity = first.activity
        direction = activity.direction
        run = self._run
        if direction is not None:
            if not any(t.activity.reported_active for t in ticks):
                phase = DeliveryPhase.HOLD
            elif (
                run is not None
                and run.active_since is not None
                and (first.ts - run.active_since < self.lag_s)
            ):
                phase = DeliveryPhase.STARTUP
            else:
                phase = DeliveryPhase.STEADY
            return IntervalKind.DELIVERY, None, direction, phase
        if activity is not ZoneActivity.OFF:
            return IntervalKind.UNSUPPORTED, activity.value, None, None
        if not all(t.plant_quiet for t in ticks):
            # The compressor debounce can outlast the head's off report.
            # Attribute only the first off interval of a sole run, and only
            # if it shows uninterrupted compression up to a confirmed stop.
            quiet = self.plant_quiet_since
            if (
                run is not None
                and run.sole
                and run.ended_ts == first.ts
                and quiet is not None
                and all(t.compression_active is True for t in ticks if t.ts < quiet)
            ):
                return IntervalKind.TAIL, None, run.direction, DeliveryPhase.TAIL
            window = self._exchange_window(interval)
            if window is not None and self.exchange.add(window):
                return IntervalKind.SIBLING, None, None, None
            return IntervalKind.UNSUPPORTED, "plant_active", None, None
        if self._settled(first.ts):
            return IntervalKind.PASSIVE, None, None, None
        if run is not None and run.ended_ts is not None and run.sole:
            return IntervalKind.TAIL, None, run.direction, DeliveryPhase.TAIL
        return IntervalKind.UNSUPPORTED, "settling", None, None

    def diagnostics(self) -> dict:
        run = self._run
        return {
            "plant_quiet_since": self.plant_quiet_since,
            "off_since": self.off_since,
            "tail_decay": None if self.tail is None else self.tail.diagnostics(),
            "settling_held": len(self._settling),
            "last_release": self._last_release,
            "exchange": self.exchange.summary() | self.exchange.to_dict(),
            "open_start_ts": self.open_start_ts,
            "open_ticks": len(self._ticks),
            "run": None
            if run is None
            else {
                "direction": run.direction,
                "started_ts": run.started_ts,
                "active_since": run.active_since,
                "ended_ts": run.ended_ts,
                "sole": run.sole,
            },
            "counts": dict(self.counts),
        }
