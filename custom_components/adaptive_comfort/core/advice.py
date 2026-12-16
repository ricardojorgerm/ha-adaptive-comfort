"""Minimum-time advice and user feedback (plan §9).

Diagnostic only. ``evaluate_timers`` re-plans with exactly one
*user-configured* timer (minimum ON or minimum OFF) relaxed while every
equipment constraint, the observed initial state, the uncertainty scenarios
and the competing rooms stay identical, and returns observations; the
relaxed plan is discarded. ``TimerAdvisor`` aggregates independent episodes
over several days and publishes deduplicated findings. ``zone_status``
explains per room what runs and why a request waits. Nothing here can issue
a command, edit a timer or alter a decision.
"""

from __future__ import annotations

import math
import statistics
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from enum import StrEnum

from . import planning, plant
from .model import ZoneAction
from .numeric import finite_float
from .planning import (
    Family,
    Forecaster,
    GateResult,
    PlanningBudget,
    PlanningContext,
    PlanResult,
    Restriction,
    Stage,
    ZoneContext,
)
from .types import MODE_COOL, MODE_HEAT

SCHEMA = 1

# A new independent episode starts after this long without a constrained tick.
EPISODE_GAP_S = 15.0 * 60.0
# Support needed before blaming a timer (independent episodes, distinct days).
MIN_EPISODES = 6
MIN_DAYS = 3
# Simulated benefit (K·h) that counts as material in every scenario.
MIN_BENEFIT_KH = 0.05
# Share of episodes that must agree for a stable finding.
STABLE_FRACTION = 2.0 / 3.0
# Recovery: this many latest episodes without benefit, or this long quiet.
RECOVERY_EPISODES = 3
RECOVERY_QUIET_S = 3.0 * 86_400.0
# Memory bounds.
WINDOW_S = 14.0 * 86_400.0
MAX_EPISODES_PER_KEY = 64


class UserTimer(StrEnum):
    """User-configured guards that the diagnostic may relax (one at a time)."""

    MIN_ON = "min_on"
    MIN_OFF = "min_off"


class Finding(StrEnum):
    MIN_ON_COSTLY = "min_on_costly"
    MIN_OFF_COSTLY = "min_off_costly"
    LOW_OUTPUT_SUFFICIENT = "low_output_sufficient"
    UNCERTAIN = "uncertain"


COSTLY_FINDING: Mapping[UserTimer, Finding] = {
    UserTimer.MIN_ON: Finding.MIN_ON_COSTLY,
    UserTimer.MIN_OFF: Finding.MIN_OFF_COSTLY,
}


class Suppression(StrEnum):
    """Conditions under which a tick adds no timer evidence (plan §9)."""

    SENSOR_FAILURE = "sensor_failure"
    UNCONFIRMED_COMMAND = "unconfirmed_command"
    SHEDDING = "shedding"
    OVERRIDE = "override"
    UNVALIDATED_FORECAST = "unvalidated_forecast"
    USER_OWNERSHIP = "user_ownership"


class UncertainReason(StrEnum):
    INSUFFICIENT_SUPPORT = "insufficient_support"
    UNSTABLE_BENEFIT = "unstable_benefit"
    SUPPRESSED = "suppressed"


@dataclass(frozen=True)
class TimerObservation:
    """One decision tick in which a user timer bound the chosen plan."""

    zone_id: str
    ts: float
    day: int  # local calendar day ordinal (distinct-day support)
    timer: UserTimer
    direction: str
    configured_min: float
    step_s: float  # tick spacing: actual constrained time contributed
    # Chosen minus relaxed-best discomfort (K·h), one entry per scenario.
    avoidable_kh: tuple[float, ...]
    avoidable_wh: float  # chosen minus relaxed energy (simulated)
    extra_starts: int  # relaxed minus chosen starts (simulated)
    legal_alternative_solves: bool  # low output / delay / modulation already in tolerance
    next_eligible_ts: float | None
    suppressed: frozenset[Suppression] = frozenset()

    @property
    def robust_benefit_kh(self) -> float:
        return min(self.avoidable_kh) if self.avoidable_kh else 0.0

    @property
    def mean_benefit_kh(self) -> float:
        return statistics.fmean(self.avoidable_kh) if self.avoidable_kh else 0.0


@dataclass(frozen=True)
class TimerEpisode:
    """Contiguous constrained ticks: one independent event."""

    start_ts: float
    end_ts: float
    day: int
    direction: str
    configured_min: float
    constrained_s: float
    # Per-tick counterfactuals overlap, so the episode keeps maxima, not sums.
    robust_benefit_kh: float
    mean_benefit_kh: float
    avoidable_wh: float
    extra_starts: int
    solved_by_alternative: bool
    next_eligible_ts: float | None

    @classmethod
    def start(cls, o: TimerObservation) -> TimerEpisode:
        return cls(
            start_ts=o.ts,
            end_ts=o.ts,
            day=o.day,
            direction=o.direction,
            configured_min=o.configured_min,
            constrained_s=o.step_s,
            robust_benefit_kh=o.robust_benefit_kh,
            mean_benefit_kh=o.mean_benefit_kh,
            avoidable_wh=o.avoidable_wh,
            extra_starts=o.extra_starts,
            solved_by_alternative=o.legal_alternative_solves,
            next_eligible_ts=o.next_eligible_ts,
        )

    def extend(self, o: TimerObservation) -> TimerEpisode:
        return TimerEpisode(
            start_ts=self.start_ts,
            end_ts=o.ts,
            day=self.day,
            direction=o.direction,
            configured_min=o.configured_min,
            constrained_s=self.constrained_s + o.step_s,
            robust_benefit_kh=max(self.robust_benefit_kh, o.robust_benefit_kh),
            mean_benefit_kh=max(self.mean_benefit_kh, o.mean_benefit_kh),
            avoidable_wh=max(self.avoidable_wh, o.avoidable_wh),
            extra_starts=max(self.extra_starts, o.extra_starts),
            solved_by_alternative=self.solved_by_alternative or o.legal_alternative_solves,
            next_eligible_ts=o.next_eligible_ts,
        )

    def to_dict(self) -> dict:
        return {
            "start_ts": self.start_ts,
            "end_ts": self.end_ts,
            "day": self.day,
            "direction": self.direction,
            "configured_min": self.configured_min,
            "constrained_s": self.constrained_s,
            "robust_benefit_kh": self.robust_benefit_kh,
            "mean_benefit_kh": self.mean_benefit_kh,
            "avoidable_wh": self.avoidable_wh,
            "extra_starts": self.extra_starts,
            "solved_by_alternative": self.solved_by_alternative,
            "next_eligible_ts": self.next_eligible_ts,
        }

    @classmethod
    def from_dict(cls, data: Mapping) -> TimerEpisode:
        numbers = {
            key: float(data[key])
            for key in (
                "start_ts",
                "end_ts",
                "configured_min",
                "constrained_s",
                "robust_benefit_kh",
                "mean_benefit_kh",
                "avoidable_wh",
            )
        }
        if not all(math.isfinite(v) for v in numbers.values()):
            raise ValueError("non-finite episode")
        if data["direction"] not in (MODE_HEAT, MODE_COOL):
            raise ValueError("episode direction")
        next_ts = data.get("next_eligible_ts")
        return cls(
            **numbers,
            day=int(data["day"]),
            direction=str(data["direction"]),
            extra_starts=int(data["extra_starts"]),
            solved_by_alternative=bool(data["solved_by_alternative"]),
            next_eligible_ts=None if next_ts is None else float(next_ts),
        )


@dataclass(frozen=True)
class TimerFinding:
    zone_id: str
    timer: UserTimer
    finding: Finding
    direction: str
    configured_min: float
    episodes: int
    days: int
    constrained_min: float  # observed, not simulated
    avoidable_kh_median: float  # simulated, robust across scenarios
    avoidable_wh: float  # simulated
    extra_starts: int  # simulated
    first_ts: float | None
    last_ts: float | None
    next_eligible_ts: float | None
    reasons: tuple[UncertainReason, ...] = ()


@dataclass(frozen=True)
class AdvicePublication:
    active: tuple[TimerFinding, ...]
    changed: tuple[TimerFinding, ...]  # new or different finding: notify once
    cleared: tuple[tuple[str, UserTimer], ...]


_Key = tuple[str, UserTimer]


@dataclass
class _Ledger:
    episodes: list[TimerEpisode] = field(default_factory=list)
    last_ts: float = -math.inf
    suppressed_ts: float | None = None


class TimerAdvisor:
    """Bounded, persisted aggregation of timer observations into findings."""

    def __init__(self) -> None:
        self._ledgers: dict[_Key, _Ledger] = {}
        self._published: dict[_Key, Finding] = {}

    # -- ingestion ---------------------------------------------------------

    def observe(self, o: TimerObservation) -> None:
        ledger = self._ledgers.setdefault((o.zone_id, o.timer), _Ledger())
        if o.ts <= ledger.last_ts:
            return  # repeated or stale evaluation adds no evidence
        ledger.last_ts = o.ts
        if o.suppressed:
            ledger.suppressed_ts = o.ts
            return
        episodes = ledger.episodes
        if episodes and o.ts - episodes[-1].end_ts <= EPISODE_GAP_S:
            episodes[-1] = episodes[-1].extend(o)
        else:
            episodes.append(TimerEpisode.start(o))
            del episodes[:-MAX_EPISODES_PER_KEY]

    def prune(self, now_ts: float) -> None:
        cutoff = now_ts - WINDOW_S
        for key, ledger in list(self._ledgers.items()):
            ledger.episodes = [e for e in ledger.episodes if e.end_ts >= cutoff]
            if ledger.suppressed_ts is not None and ledger.suppressed_ts < cutoff:
                ledger.suppressed_ts = None
            if not ledger.episodes and ledger.suppressed_ts is None:
                del self._ledgers[key]

    def episodes(self, zone_id: str, timer: UserTimer) -> tuple[TimerEpisode, ...]:
        ledger = self._ledgers.get((zone_id, timer))
        return () if ledger is None else tuple(ledger.episodes)

    # -- findings ----------------------------------------------------------

    def findings(self, now_ts: float) -> list[TimerFinding]:
        found = (
            self._finding(key, ledger, now_ts) for key, ledger in sorted(self._ledgers.items())
        )
        return [f for f in found if f is not None]

    def publish(self, now_ts: float) -> AdvicePublication:
        """Current findings plus the subset that changed since the last publish."""
        active = self.findings(now_ts)
        current = {(f.zone_id, f.timer): f for f in active}
        changed = tuple(f for key, f in current.items() if self._published.get(key) != f.finding)
        cleared = tuple(key for key in self._published if key not in current)
        self._published = {key: f.finding for key, f in current.items()}
        return AdvicePublication(tuple(active), changed, cleared)

    def _finding(self, key: _Key, ledger: _Ledger, now_ts: float) -> TimerFinding | None:
        episodes = [e for e in ledger.episodes if e.end_ts >= now_ts - WINDOW_S]
        suppressed_ts = ledger.suppressed_ts
        if (
            suppressed_ts is not None
            and now_ts - WINDOW_S <= suppressed_ts <= now_ts
            and (not episodes or suppressed_ts > episodes[-1].end_ts)
        ):
            return _summary(key, [], Finding.UNCERTAIN, (UncertainReason.SUPPRESSED,))
        if not episodes:
            return None
        if _recovered(episodes, now_ts):
            return None
        days = {e.day for e in episodes}
        if len(episodes) < MIN_EPISODES or len(days) < MIN_DAYS:
            return _summary(
                key, episodes, Finding.UNCERTAIN, (UncertainReason.INSUFFICIENT_SUPPORT,)
            )
        if _share(episodes, lambda e: e.solved_by_alternative) >= STABLE_FRACTION:
            return _summary(key, episodes, Finding.LOW_OUTPUT_SUFFICIENT)
        robust = [e.robust_benefit_kh for e in episodes]
        if (
            _share(episodes, lambda e: e.robust_benefit_kh >= MIN_BENEFIT_KH) >= STABLE_FRACTION
            and statistics.median(robust) >= MIN_BENEFIT_KH
        ):
            return _summary(key, episodes, COSTLY_FINDING[key[1]])
        if _share(episodes, lambda e: e.mean_benefit_kh >= MIN_BENEFIT_KH) >= STABLE_FRACTION:
            return _summary(key, episodes, Finding.UNCERTAIN, (UncertainReason.UNSTABLE_BENEFIT,))
        return None

    # -- persistence -------------------------------------------------------

    def to_dict(self) -> dict:
        return {
            "schema": SCHEMA,
            "episodes": {
                f"{zid}|{timer}": [e.to_dict() for e in ledger.episodes]
                for (zid, timer), ledger in self._ledgers.items()
            },
            "last_ts": {
                f"{zid}|{timer}": ledger.last_ts
                for (zid, timer), ledger in self._ledgers.items()
                if math.isfinite(ledger.last_ts)
            },
            "suppressed_ts": {
                f"{zid}|{timer}": ledger.suppressed_ts
                for (zid, timer), ledger in self._ledgers.items()
                if ledger.suppressed_ts is not None
            },
            "published": {f"{zid}|{timer}": f for (zid, timer), f in self._published.items()},
        }

    @classmethod
    def from_dict(cls, data: Mapping) -> TimerAdvisor:
        """Restore what validates; a future schema or corrupt section starts empty."""
        advisor = cls()
        if not isinstance(data, Mapping) or data.get("schema") != SCHEMA:
            return advisor
        for raw_key, items in _mapping(data.get("episodes")).items():
            key = _parse_key(raw_key)
            if key is None or not isinstance(items, list):
                continue
            ledger = _Ledger()
            for item in items[-MAX_EPISODES_PER_KEY:]:
                try:
                    ledger.episodes.append(TimerEpisode.from_dict(item))
                except (TypeError, ValueError, KeyError):
                    continue
            ledger.episodes.sort(key=lambda e: e.start_ts)
            advisor._ledgers[key] = ledger
        for field_name in ("last_ts", "suppressed_ts"):
            for raw_key, value in _mapping(data.get(field_name)).items():
                key = _parse_key(raw_key)
                number = finite_float(value)
                if key is None or number is None:
                    continue
                ledger = advisor._ledgers.setdefault(key, _Ledger())
                setattr(ledger, field_name, number)
        for raw_key, value in _mapping(data.get("published")).items():
            key = _parse_key(raw_key)
            if key is not None and value in Finding.__members__.values():
                advisor._published[key] = Finding(value)
        return advisor


def _recovered(episodes: list[TimerEpisode], now_ts: float) -> bool:
    if now_ts - episodes[-1].end_ts > RECOVERY_QUIET_S:
        return True
    latest = episodes[-RECOVERY_EPISODES:]
    return len(latest) == RECOVERY_EPISODES and all(
        e.mean_benefit_kh < MIN_BENEFIT_KH for e in latest
    )


def _share(episodes: list[TimerEpisode], predicate: Callable[[TimerEpisode], bool]) -> float:
    return sum(1 for e in episodes if predicate(e)) / len(episodes)


def _summary(
    key: _Key,
    episodes: list[TimerEpisode],
    finding: Finding,
    reasons: tuple[UncertainReason, ...] = (),
) -> TimerFinding:
    zone_id, timer = key
    last = episodes[-1] if episodes else None
    return TimerFinding(
        zone_id=zone_id,
        timer=timer,
        finding=finding,
        direction=last.direction if last else MODE_HEAT,
        configured_min=last.configured_min if last else 0.0,
        episodes=len(episodes),
        days=len({e.day for e in episodes}),
        constrained_min=sum(e.constrained_s for e in episodes) / 60.0,
        avoidable_kh_median=(
            statistics.median(e.robust_benefit_kh for e in episodes) if episodes else 0.0
        ),
        avoidable_wh=sum(e.avoidable_wh for e in episodes),
        extra_starts=sum(e.extra_starts for e in episodes),
        first_ts=episodes[0].start_ts if episodes else None,
        last_ts=last.end_ts if last else None,
        next_eligible_ts=last.next_eligible_ts if last else None,
        reasons=reasons,
    )


def _mapping(value: object) -> Mapping:
    return value if isinstance(value, Mapping) else {}


def _parse_key(raw: object) -> _Key | None:
    zone_id, _, timer = str(raw).rpartition("|")
    if not zone_id or timer not in UserTimer.__members__.values():
        return None
    return zone_id, UserTimer(timer)


# ---------------------------------------------------------------------------
# Relaxed-guard simulations (plan §9): one user timer relaxed, nothing issued.
# ---------------------------------------------------------------------------

# Forecast skill a timer counterfactual relies on: holding a committed run
# (stop/hold) for minimum ON, timing a restart for minimum OFF.
TIMER_STAGE: Mapping[UserTimer, Stage] = {
    UserTimer.MIN_ON: Stage.STOP_HOLD,
    UserTimer.MIN_OFF: Stage.START_TIMING,
}


def _relaxed_limits(limits: plant.GuardLimits, timer: UserTimer) -> plant.GuardLimits:
    if timer is UserTimer.MIN_ON:
        return replace(limits, min_on_s=0.0)
    return replace(limits, min_off_s=0.0)


def _configured_s(limits: plant.GuardLimits, timer: UserTimer) -> float:
    return limits.min_on_s if timer is UserTimer.MIN_ON else limits.min_off_s


def _binding(ctx: PlanningContext, result: PlanResult, z: ZoneContext) -> dict[UserTimer, float]:
    """User timers constraining this zone in the planner's best legal plan.

    Minimum OFF binds a demand zone the plan cannot start because of it;
    minimum ON binds a zone the plan runs while the plant run is committed
    (or that it starts now, committing a whole run). Values are release times.
    """
    bound: dict[UserTimer, float] = {}
    running = result.shadow.first_actions[z.zone_id].running
    start = plant.check_start(z.clock, ctx.limits, ctx.now_ts)
    if z.demand and not running and start.guard == plant.GUARD_MIN_OFF:
        assert start.release_ts is not None
        bound[UserTimer.MIN_OFF] = start.release_ts
    if running:
        committed = plant.plant_min_on(ctx.plant_clock, ctx.limits, ctx.now_ts)
        if not committed.allowed and committed.release_ts is not None:
            bound[UserTimer.MIN_ON] = committed.release_ts
        elif not z.current.running:
            bound[UserTimer.MIN_ON] = ctx.now_ts + ctx.limits.min_on_s
    return bound


def _suppressions(
    z: ZoneContext,
    timer: UserTimer,
    result: PlanResult,
    gates: Mapping[Stage, GateResult],
    runtime: frozenset[Suppression],
) -> frozenset[Suppression]:
    derived = set(runtime)
    if Restriction.SHED in z.restrictions:
        derived.add(Suppression.SHEDDING)
    if Restriction.NOT_ACTUATED in z.restrictions:
        derived.add(Suppression.USER_OWNERSHIP)
    gate = gates.get(TIMER_STAGE[timer])
    if result.fallback is not None or gate is None or not gate.passed:
        derived.add(Suppression.UNVALIDATED_FORECAST)
    return frozenset(derived)


def evaluate_timers(
    ctx: PlanningContext,
    forecaster: Forecaster,
    result: PlanResult,
    *,
    day: int,
    step_s: float,
    evidence: Mapping[str, Mapping[Stage, GateResult]],
    runtime: Mapping[str, frozenset[Suppression]] | None = None,
    budget: PlanningBudget | None = None,
) -> list[TimerObservation]:
    """Timer observations for this tick (diagnostic; the relaxed plan is discarded).

    ``result`` is this tick's plan in ``ctx``. For each zone a user timer
    binds, the planner is re-run with only that timer at zero; the best
    legal plan (full authority, so authority is not mistaken for a timer
    effect) and the relaxed best are re-scored on one grid and common
    scenarios. ``evidence`` holds per-zone forecast-skill gates
    (``planning.zone_gates``) so advice works before any stage is approved;
    ``runtime`` adds adapter suppressions (sensor failure, unconfirmed
    command, override).
    """
    runtime = runtime or {}
    relaxed: dict[UserTimer, PlanResult] = {}
    out: list[TimerObservation] = []
    for z in sorted(ctx.zones, key=lambda zone: zone.zone_id):
        for timer, release_ts in sorted(_binding(ctx, result, z).items()):
            suppressed = _suppressions(
                z, timer, result, evidence.get(z.zone_id, {}), runtime.get(z.zone_id, frozenset())
            )
            observation = TimerObservation(
                zone_id=z.zone_id,
                ts=ctx.now_ts,
                day=day,
                timer=timer,
                direction=ctx.direction,
                configured_min=_configured_s(ctx.limits, timer) / 60.0,
                step_s=step_s,
                avoidable_kh=(),
                avoidable_wh=0.0,
                extra_starts=0,
                legal_alternative_solves=False,
                next_eligible_ts=release_ts,
                suppressed=suppressed,
            )
            if not suppressed:
                if timer not in relaxed:
                    relaxed_ctx = replace(ctx, limits=_relaxed_limits(ctx.limits, timer))
                    relaxed[timer] = planning.plan(relaxed_ctx, forecaster, budget=budget)
                observation = _counterfactual(
                    ctx, forecaster, result, relaxed[timer], z, observation, budget
                )
            out.append(observation)
    return out


def _counterfactual(
    ctx: PlanningContext,
    forecaster: Forecaster,
    result: PlanResult,
    relaxed: PlanResult,
    z: ZoneContext,
    observation: TimerObservation,
    budget: PlanningBudget | None,
) -> TimerObservation:
    legal, alternative = result.shadow, relaxed.shadow
    compared = planning.evaluate_candidates(ctx, forecaster, [legal, alternative], budget=budget)
    legal_score, alt_score = compared.score(legal), compared.score(alternative)
    if relaxed.fallback is not None or legal_score is None or alt_score is None:
        return replace(observation, suppressed=frozenset({Suppression.UNVALIDATED_FORECAST}))
    room, alt_room = legal_score.rooms[z.zone_id], alt_score.rooms[z.zone_id]
    return replace(
        observation,
        avoidable_kh=tuple(
            a - b for a, b in zip(room.scenario_kh, alt_room.scenario_kh, strict=True)
        ),
        avoidable_wh=legal_score.energy_wh - alt_score.energy_wh,
        extra_starts=alt_score.starts - legal_score.starts,
        legal_alternative_solves=(
            room.worst_kh <= planning.COMFORT_TOLERANCE_KH
            and _lower_output(result.baseline.first_actions[z.zone_id], legal, z.zone_id)
        ),
    )


def _lower_output(baseline: ZoneAction, legal: planning.Candidate, zone_id: str) -> bool:
    """The legal plan runs gentler than the controller's baseline, or later (plan §9:
    low-delta operation, delayed start or earlier legal modulation)."""
    if not baseline.running:
        return False
    steps = legal.schedules[zone_id]
    deferred = not steps[0].action.running
    gentler = any(s.action.running and s.action.depth_k > baseline.depth_k for s in steps)
    return deferred or gentler


# ---------------------------------------------------------------------------
# Status (plan §9): what each room is doing and why a request is pending.
# ---------------------------------------------------------------------------


class PendingReason(StrEnum):
    NO_DEMAND = "no_demand"
    NO_TRUSTED_PREDICTION = "no_trusted_prediction"
    AWAITING_ACK = "awaiting_ack"
    STALE_SENSOR = "stale_sensor"
    PLANT_LOCK = "plant_lock"
    MODE_STABILITY = "mode_stability"
    ROOM_PROTECTION = "room_protection"
    SHED = "shed"
    USER_OWNERSHIP = "user_ownership"


@dataclass(frozen=True)
class RuntimeFacts:
    """Adapter-owned observations the planner does not see (one per zone)."""

    sensor_source: str | None = None
    sensor_age_s: float | None = None
    sensor_stale: bool = False
    awaiting_ack: bool = False  # a dispatched command is not yet acknowledged
    mode_hold_until_ts: float | None = None  # direction dwell / stability hold
    observed_fan: bool | None = None
    observed_compression: bool | None = None
    response_window_s: float | None = None  # expected delay to a room response


@dataclass(frozen=True)
class ZoneStatus:
    zone_id: str
    plan_id: str
    band_lo_c: float
    band_hi_c: float
    temp_c: float | None
    action: ZoneAction  # this tick's first action
    family: Family
    pending: PendingReason | None  # None: served (running) this tick
    release_ts: float | None  # when the binding wait ends, if known
    if_stopped: tuple[float, float] | None  # forecast (low, high) if stopped now
    if_continued: tuple[float, float] | None  # ... if running now
    likely_peak_c: float | None  # forecast extreme on the far side
    rejected: str | None  # closest rejected alternative
    rejected_tier: str | None
    next_transition_ts: float | None
    facts: RuntimeFacts = field(default_factory=RuntimeFacts)

    def as_dict(self) -> dict:
        return {
            "zone": self.zone_id,
            "plan_id": self.plan_id,
            "band": [self.band_lo_c, self.band_hi_c],
            "temp_c": self.temp_c,
            "sensor_source": self.facts.sensor_source,
            "sensor_age_s": self.facts.sensor_age_s,
            "action": self.action.as_dict(),
            "family": self.family.value,
            "observed_fan": self.facts.observed_fan,
            "observed_compression": self.facts.observed_compression,
            "response_window_s": self.facts.response_window_s,
            "pending": None if self.pending is None else self.pending.value,
            "release_ts": self.release_ts,
            "if_stopped": None if self.if_stopped is None else list(self.if_stopped),
            "if_continued": None if self.if_continued is None else list(self.if_continued),
            "likely_peak_c": self.likely_peak_c,
            "rejected": self.rejected,
            "rejected_tier": self.rejected_tier,
            "next_transition_ts": self.next_transition_ts,
        }


def _pending(
    ctx: PlanningContext, result: PlanResult, z: ZoneContext, facts: RuntimeFacts
) -> tuple[PendingReason | None, float | None]:
    """Most fundamental reason a request waits (ownership, data, plant, policy)."""
    zid = z.zone_id
    if result.first_actions[zid].running:
        return None, None
    if Restriction.NOT_ACTUATED in z.restrictions:
        return PendingReason.USER_OWNERSHIP, None
    if Restriction.SHED in z.restrictions:
        return PendingReason.SHED, None
    if facts.sensor_stale:
        return PendingReason.STALE_SENSOR, None
    if facts.awaiting_ack:
        return PendingReason.AWAITING_ACK, None
    if facts.mode_hold_until_ts is not None and facts.mode_hold_until_ts > ctx.now_ts:
        return PendingReason.MODE_STABILITY, facts.mode_hold_until_ts
    if result.shadow.first_actions[zid].running and zid in result.unauthorized.get(
        result.shadow.candidate_id, {}
    ):
        return PendingReason.NO_TRUSTED_PREDICTION, None
    if not z.demand:
        return PendingReason.NO_DEMAND, None
    start = plant.check_start(z.clock, ctx.limits, ctx.now_ts)
    if not start.allowed:
        return PendingReason.PLANT_LOCK, start.release_ts
    if result.baseline.first_actions[zid].running:
        return PendingReason.ROOM_PROTECTION, _next_start_ts(ctx, result, zid)
    return None, None


def _next_start_ts(ctx: PlanningContext, result: PlanResult, zone_id: str) -> float | None:
    return next(
        (ctx.now_ts + s.at_s for s in result.chosen.schedules[zone_id] if s.action.running),
        None,
    )


def _next_transition_ts(ctx: PlanningContext, steps: Sequence[planning.ZoneStep]) -> float | None:
    return next((ctx.now_ts + s.at_s for s in steps if s.at_s > 0.0), None)


def zone_status(
    ctx: PlanningContext, result: PlanResult, runtime: Mapping[str, RuntimeFacts]
) -> dict[str, ZoneStatus]:
    """Per-room status for the hub (plan §9); the decision trace stays in operations."""
    score = result.score()
    runner = result.ranked.runner_up if result.ranked else None
    out: dict[str, ZoneStatus] = {}
    for z in ctx.zones:
        zid = z.zone_id
        facts = runtime.get(zid, RuntimeFacts())
        pending, release = _pending(ctx, result, z, facts)
        room = None if score is None else score.rooms.get(zid)
        peak = None
        if room is not None and ctx.direction in (MODE_HEAT, MODE_COOL):
            peak = room.high_c if ctx.direction == MODE_HEAT else room.low_c
        band = z.bands.now
        out[zid] = ZoneStatus(
            zone_id=zid,
            plan_id=result.plan_id,
            band_lo_c=band.lo,
            band_hi_c=band.hi,
            temp_c=z.temp_c,
            action=result.first_actions[zid],
            family=result.chosen.options[zid].family,
            pending=pending,
            release_ts=release,
            if_stopped=result.range_if(zid, running=False),
            if_continued=result.range_if(zid, running=True),
            likely_peak_c=peak,
            rejected=None if runner is None else runner.candidate_id,
            rejected_tier=None if runner is None else runner.tier.value,
            next_transition_ts=_next_transition_ts(ctx, result.chosen.schedules[zid]),
            facts=facts,
        )
    return out


@dataclass(frozen=True)
class TickAdvice:
    timer_observations: tuple[TimerObservation, ...]
    zone_statuses: Mapping[str, ZoneStatus]


def evaluate_tick_advice(
    ctx: PlanningContext,
    forecaster: Forecaster,
    result: PlanResult,
    *,
    day: int,
    step_s: float,
    evidence: Mapping[str, Mapping[Stage, GateResult]],
    runtime: Mapping[str, RuntimeFacts] | None = None,
    suppressions: Mapping[str, frozenset[Suppression]] | None = None,
    budget: PlanningBudget | None = None,
) -> TickAdvice:
    """Evaluate timer observations and room status from one tick's control result.

    Sensor and acknowledgement faults inform both outputs. The caller owns
    the advisor ledger and can supply additional per-room suppressions.
    """
    facts = runtime or {}
    timer_suppressions = dict(suppressions or {})
    for zone_id, room in facts.items():
        reasons = set(timer_suppressions.get(zone_id, ()))
        if room.sensor_stale:
            reasons.add(Suppression.SENSOR_FAILURE)
        if room.awaiting_ack:
            reasons.add(Suppression.UNCONFIRMED_COMMAND)
        if reasons:
            timer_suppressions[zone_id] = frozenset(reasons)
    timers = evaluate_timers(
        ctx,
        forecaster,
        result,
        day=day,
        step_s=step_s,
        evidence=evidence,
        runtime=timer_suppressions,
        budget=budget,
    )
    return TickAdvice(tuple(timers), zone_status(ctx, result, facts))


# ---------------------------------------------------------------------------
# Wording (plan §9 table). Localised rendering belongs to the adapter; this is
# the default English text and the single place that maps findings to words.
# ---------------------------------------------------------------------------

_FAR_EDGE = {MODE_HEAT: ("upper", "heat"), MODE_COOL: ("lower", "cooling")}
_UNMET_SIDE = {MODE_HEAT: "below", MODE_COOL: "above"}


def render(finding: TimerFinding, *, room_name: str, clock: Callable[[float], str]) -> str:
    """Default English text; ``clock`` formats an epoch as local wall time."""
    if finding.finding is Finding.MIN_ON_COSTLY:
        edge, output = _FAR_EDGE[finding.direction]
        minutes = f"{finding.configured_min:g}"
        return (
            f"{room_name} often exceeds its {edge} band before the {minutes}-minute minimum "
            f"ends. The lowest proven output still delivers too much {output}."
        )
    if finding.finding is Finding.MIN_OFF_COSTLY:
        side = _UNMET_SIDE[finding.direction]
        text = f"{room_name} was {side} its band while restart was blocked."
        if finding.next_eligible_ts is not None:
            text += f" The next eligible start is at {clock(finding.next_eligible_ts)}."
        return text
    if finding.finding is Finding.LOW_OUTPUT_SUFFICIENT:
        return f"Holding at low output is expected to keep {room_name} in range."
    return "Timer impact is uncertain. Waiting for comparable ordinary runs."
