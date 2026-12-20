"""Receding-horizon planning over the shared house model (plan §7).

The planner turns a frozen :class:`PlanningContext` into a bounded set of legal
continuations, rolls each through the *same* model forecast under one common
set of uncertainty scenarios on one time grid, scores every path against each
room's contemporaneous band and ranks the candidates in tiers::

    feasible → severe (critical rails) → worst room → weighted discomfort
             → no room sacrificed → efficiency (Wh, starts, noise in Wh units)

Only the first action of the winner is applied; the next tick re-plans.

Purity: the planner reads a model snapshot and guard projections and returns
records. It never mutates controller state, model state, estimators, probe
budgets or clocks. Diagnostic variants (relaxed user timers, see ``advice``)
reuse the same entry point with a different guard projection and are never
dispatched.
"""

from __future__ import annotations

import hashlib
import math
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from enum import StrEnum
from itertools import pairwise
from typing import Protocol

from . import comfort, model, plant
from .head_depth import DEPTH_MIN_K, DEPTH_STEP_K, PARK_MARGIN_MAX_K
from .model import ZoneAction
from .predictor import Phase as EvidencePhase
from .predictor import StratumKey
from .response import DepthOption, Direction, ZoneMode
from .types import MODE_COOL, MODE_HEAT, MODE_OFF

# ---------------------------------------------------------------------------
# Time grid: ``model.planning_grid`` owns the lattice (plan §7: 1 min to
# 30 min, 5 min to the decision window); the planner only inserts exact
# candidate transitions and band changes.
# ---------------------------------------------------------------------------

GRID_MID_MIN_SPAN_S = 7200.0  # 5 min resolution covers at least two hours
DEFAULT_HORIZON_S = 8.0 * 3600.0  # comfort.MODE_HORIZON_H arbitration horizon
# Hard cap on grid points (lattice + exact transitions). Exact transitions are
# inserted earliest-first; the lattice alone is ~75 points at 8 h.
GRID_MAX_POINTS = 160
_GRID_EPS_S = 1e-6


def decision_grid(window_s: float, boundaries_s: Iterable[float] = ()) -> tuple[float, ...]:
    """The model's lattice over ``[0, window_s]`` (5 min after the first 30 min)
    with ``boundaries_s`` inserted exactly, so no interval straddles a command
    or band edge. Boundaries outside the window or past the point cap are dropped.
    """
    points = set(model.planning_grid(window_s, mid_until_s=window_s))
    for b in sorted(b for b in boundaries_s if math.isfinite(b)):
        if len(points) >= GRID_MAX_POINTS:
            break
        if _GRID_EPS_S < b < window_s - _GRID_EPS_S:
            points.add(round(float(b), 6))
    return tuple(sorted(points))


# ---------------------------------------------------------------------------
# Bands and paths.
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Band:
    """Closed comfort interval in °C (room frame)."""

    lo: float
    hi: float

    def __post_init__(self) -> None:
        if not (math.isfinite(self.lo) and math.isfinite(self.hi)) or self.lo > self.hi:
            raise ValueError(f"invalid band {self.lo!r}..{self.hi!r}")

    @property
    def center(self) -> float:
        return 0.5 * (self.lo + self.hi)


@dataclass(frozen=True)
class BandSchedule:
    """Piecewise-constant band over the horizon: ``((from_s, band), ...)``.

    The first piece starts at 0. Later pieces encode foreseeable band changes
    (quiet-night start, preset schedule) built by the same band service the
    controller uses; the planner never derives bands itself.
    """

    pieces: tuple[tuple[float, Band], ...]

    def __post_init__(self) -> None:
        if not self.pieces or self.pieces[0][0] != 0.0:
            raise ValueError("band schedule must start at 0 s")
        starts = [start for start, _ in self.pieces]
        if any(b <= a for a, b in pairwise(starts)):
            raise ValueError("band schedule pieces must be strictly increasing")

    @classmethod
    def constant(cls, band: Band) -> BandSchedule:
        return cls(((0.0, band),))

    def at(self, t_s: float) -> Band:
        band = self.pieces[0][1]
        for start, piece in self.pieces:
            if start > t_s:
                break
            band = piece
        return band

    @property
    def boundaries_s(self) -> tuple[float, ...]:
        return tuple(start for start, _ in self.pieces[1:])

    @property
    def now(self) -> Band:
        return self.pieces[0][1]


@dataclass(frozen=True)
class RoomPath:
    """One room's predicted temperature on the grid (piecewise linear)."""

    times_s: tuple[float, ...]
    temps_c: tuple[float, ...]

    def __post_init__(self) -> None:
        if len(self.times_s) != len(self.temps_c) or len(self.times_s) < 2:
            raise ValueError("a path needs at least two aligned samples")
        if not all(math.isfinite(v) for v in (*self.times_s, *self.temps_c)):
            raise ValueError("path contains non-finite values")
        if any(b <= a for a, b in zip(self.times_s, self.times_s[1:], strict=False)):
            raise ValueError("path times must be strictly increasing")


# ---------------------------------------------------------------------------
# Per-room scoring of one path (one scenario).
# ---------------------------------------------------------------------------


def _band_area_kh(t0: float, t1: float, band: Band, dt_s: float) -> tuple[float, float]:
    """(above, below) K·h for one linear segment against one band (comfort's kernel)."""
    dt_h = dt_s / 3600.0
    return (
        comfort.positive_area(t0 - band.hi, t1 - band.hi, dt_h),
        comfort.positive_area(band.lo - t0, band.lo - t1, dt_h),
    )


@dataclass(frozen=True)
class RoomOutcome:
    """Comfort record of one room along one scenario path (unweighted)."""

    above_kh: float
    below_kh: float
    rail_kh: float
    terminal_above_kh: float
    terminal_below_kh: float
    peak_above_k: float
    peak_above_s: float
    peak_below_k: float
    peak_below_s: float
    low_c: float
    low_s: float
    high_c: float
    high_s: float

    @property
    def terminal_kh(self) -> float:
        return self.terminal_above_kh + self.terminal_below_kh

    @property
    def total_kh(self) -> float:
        return self.above_kh + self.below_kh + self.terminal_kh

    @property
    def peak_k(self) -> float:
        return max(self.peak_above_k, self.peak_below_k)


def _segments(
    path: RoomPath, schedule: BandSchedule
) -> Iterable[tuple[float, float, float, float]]:
    """Yield (t0_s, t1_s, temp0, temp1) split at band-schedule boundaries."""
    cuts = schedule.boundaries_s
    for (ta, va), (tb, vb) in zip(
        zip(path.times_s, path.temps_c, strict=True),
        zip(path.times_s[1:], path.temps_c[1:], strict=True),
        strict=False,
    ):
        start, start_v = ta, va
        for cut in cuts:
            if ta < cut < tb:
                cut_v = va + (vb - va) * (cut - ta) / (tb - ta)
                yield start, cut, start_v, cut_v
                start, start_v = cut, cut_v
        yield start, tb, start_v, vb


def score_room_path(
    path: RoomPath,
    schedule: BandSchedule,
    rails: Band,
    *,
    terminal_s: float,
) -> RoomOutcome:
    """Integrate K·h outside the contemporaneous band and the critical rails.

    The final interval is included. ``terminal_s`` extends the last slope
    beyond the horizon and charges the foreseeable excursion (plan §7 step 4:
    never reward a horizon that ends just before a violation).
    """
    above = below = rail = 0.0
    peak_above = peak_below = 0.0
    peak_above_s = peak_below_s = path.times_s[0]
    for t0, t1, v0, v1 in _segments(path, schedule):
        band = schedule.at(t0)
        a, b = _band_area_kh(v0, v1, band, t1 - t0)
        above += a
        below += b
        ra, rb = _band_area_kh(v0, v1, rails, t1 - t0)
        rail += ra + rb
        for t, v in ((t0, v0), (t1, v1)):
            if v - band.hi > peak_above:
                peak_above, peak_above_s = v - band.hi, t
            if band.lo - v > peak_below:
                peak_below, peak_below_s = band.lo - v, t
    low_i = min(range(len(path.temps_c)), key=path.temps_c.__getitem__)
    high_i = max(range(len(path.temps_c)), key=path.temps_c.__getitem__)
    term_above = term_below = 0.0
    if terminal_s > 0.0:
        slope = (path.temps_c[-1] - path.temps_c[-2]) / (path.times_s[-1] - path.times_s[-2])
        end_v = path.temps_c[-1]
        term_above, term_below = _band_area_kh(
            end_v, end_v + slope * terminal_s, schedule.at(path.times_s[-1]), terminal_s
        )
    return RoomOutcome(
        above_kh=above,
        below_kh=below,
        rail_kh=rail,
        terminal_above_kh=term_above,
        terminal_below_kh=term_below,
        peak_above_k=peak_above,
        peak_above_s=peak_above_s,
        peak_below_k=peak_below,
        peak_below_s=peak_below_s,
        low_c=path.temps_c[low_i],
        low_s=path.times_s[low_i],
        high_c=path.temps_c[high_i],
        high_s=path.times_s[high_i],
    )


def unmet_kh(outcome: RoomOutcome, direction: str) -> float:
    """K·h on the side the active direction is meant to fix."""
    if direction == MODE_HEAT:
        return outcome.below_kh + outcome.terminal_below_kh
    if direction == MODE_COOL:
        return outcome.above_kh + outcome.terminal_above_kh
    return outcome.total_kh


def overshoot_kh(outcome: RoomOutcome, direction: str) -> float:
    """K·h pushed past the far edge (cool: below lo; heat: above hi)."""
    if direction == MODE_HEAT:
        return outcome.above_kh + outcome.terminal_above_kh
    if direction == MODE_COOL:
        return outcome.below_kh + outcome.terminal_below_kh
    return 0.0


# ---------------------------------------------------------------------------
# Candidate score (all rooms, all scenarios) and shared-unit penalties.
# ---------------------------------------------------------------------------

# Declared comfort tolerance (K·h per room) inside which energy may decide.
COMFORT_TOLERANCE_KH = 0.02
SEVERE_TOLERANCE_KH = 0.002
# Upper-tail weight on the scenario spread of weighted discomfort.
TAIL_WEIGHT = 0.5
# Shared Wh-equivalent units for the efficiency tier (policy priors).
START_EQUIVALENT_WH = 30.0  # inverter ramp at poor efficiency plus start wear
REVERSAL_EQUIVALENT_WH = 150.0  # direction change: refrigerant migration, coil swap
NOISE_WH_PER_HEAD_MIN = 0.2  # occupied head-minute of operation
WET_COIL_WH_PER_MIN = 1.0  # fan over a wet coil re-evaporates paid latent work
# Efficiency margin a challenger must clear in every scenario to displace
# the current action.
CURRENT_TIE_MIN_WH = 10.0


@dataclass(frozen=True)
class RoomSummary:
    """One room across all scenarios of one candidate."""

    zone_id: str
    discomfort_kh: float  # mean over scenarios (band + terminal)
    worst_kh: float  # max over scenarios
    scenario_kh: tuple[float, ...]  # band + terminal K.h per scenario, forecaster order
    rail_kh: float  # max over scenarios
    peak_k: float
    low_c: float  # lowest across scenarios (low quantile bound)
    low_s: float
    high_c: float  # highest across scenarios (high quantile bound)
    high_s: float
    unmet_kh: float
    overshoot_kh: float
    weight: float  # occupancy weight x rooms
    occupied: bool | None


@dataclass(frozen=True)
class ScenarioScore:
    """One candidate under one scenario; candidates are compared pairwise on these."""

    severe_kh: float  # rail K·h summed over rooms
    worst_room_kh: float
    weighted_kh: float
    efficiency_wh: float  # this scenario's energy plus the schedule costs


@dataclass(frozen=True)
class PlanScore:
    rooms: Mapping[str, RoomSummary]
    scenarios: tuple[ScenarioScore, ...]  # forecaster scenario order
    severe_kh: float  # max over scenarios
    worst_room_kh: float  # max over rooms and scenarios
    weighted_kh: float  # mean + TAIL_WEIGHT * upper tail over scenarios
    weighted_spread_kh: float
    occupied_kh: float
    unoccupied_kh: float
    energy_wh: float  # mean over scenarios
    energy_spread_wh: float
    starts: int
    direction_changes: int
    noise_min: float
    wet_coil_min: float

    @classmethod
    def from_rooms(
        cls,
        *,
        rooms: Mapping[str, RoomSummary],
        rails_kh: Sequence[float],
        energy_wh: Sequence[float],
        starts: int,
        direction_changes: int,
        noise_min: float,
        wet_coil_min: float,
    ) -> PlanScore:
        """Aggregate per-room, per-scenario outcomes (``rails_kh``/``energy_wh``
        and every room's ``scenario_kh`` share the forecaster's scenario order)."""
        n = len(rails_kh)
        if n == 0 or len(energy_wh) != n or any(len(r.scenario_kh) != n for r in rooms.values()):
            raise ValueError("every room and total needs one value per scenario")
        schedule_wh = (
            START_EQUIVALENT_WH * starts
            + REVERSAL_EQUIVALENT_WH * direction_changes
            + NOISE_WH_PER_HEAD_MIN * noise_min
            + WET_COIL_WH_PER_MIN * wet_coil_min
        )
        scenarios = tuple(
            ScenarioScore(
                severe_kh=rails_kh[i],
                worst_room_kh=max((r.scenario_kh[i] for r in rooms.values()), default=0.0),
                weighted_kh=sum(r.weight * r.scenario_kh[i] for r in rooms.values()),
                efficiency_wh=energy_wh[i] + schedule_wh,
            )
            for i in range(n)
        )
        weighted = [s.weighted_kh for s in scenarios]
        mean_weighted = sum(weighted) / n
        return cls(
            rooms=dict(rooms),
            scenarios=scenarios,
            severe_kh=max(rails_kh),
            worst_room_kh=max(s.worst_room_kh for s in scenarios),
            weighted_kh=mean_weighted + TAIL_WEIGHT * (max(weighted) - mean_weighted),
            weighted_spread_kh=max(weighted) - min(weighted),
            occupied_kh=sum(r.discomfort_kh for r in rooms.values() if r.occupied is not False),
            unoccupied_kh=sum(r.discomfort_kh for r in rooms.values() if r.occupied is False),
            energy_wh=sum(energy_wh) / n,
            energy_spread_wh=max(energy_wh) - min(energy_wh),
            starts=starts,
            direction_changes=direction_changes,
            noise_min=noise_min,
            wet_coil_min=wet_coil_min,
        )

    @property
    def efficiency_wh(self) -> float:
        """Mean energy plus starts, reversals, noise and wet-coil exposure in Wh."""
        return sum(s.efficiency_wh for s in self.scenarios) / len(self.scenarios)

    def room_worst(self, zone_id: str) -> float:
        room = self.rooms.get(zone_id)
        return 0.0 if room is None else room.worst_kh


# ---------------------------------------------------------------------------
# Ranking (plan §7 step 4).
# ---------------------------------------------------------------------------


class Tier(StrEnum):
    """Where a candidate was eliminated."""

    INFEASIBLE = "infeasible"
    SEVERE = "severe"
    WORST_ROOM = "worst_room"
    DISCOMFORT = "discomfort"
    ROOM_SACRIFICE = "room_sacrifice"
    EFFICIENCY = "efficiency"


class NoFeasiblePlan(RuntimeError):
    """Every candidate violated a guard or failed validation."""


@dataclass(frozen=True)
class Evaluation:
    """A scored candidate as seen by the ranking.

    ``score`` is ``None`` only for candidates whose forecast could not be
    scored; those are infeasible by construction.
    """

    candidate_id: str
    score: PlanScore | None
    feasible: bool = True
    is_current: bool = False
    is_baseline: bool = False
    invalid_reason: str | None = None

    def __post_init__(self) -> None:
        if self.feasible and self.score is None:
            raise ValueError(f"{self.candidate_id}: a feasible evaluation needs a score")


@dataclass(frozen=True)
class Rejection:
    candidate_id: str
    tier: Tier
    # Component differences (rejected - chosen) in shared units, for the log.
    deltas: Mapping[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class RankedPlans:
    chosen: Evaluation
    survivors: tuple[Evaluation, ...]  # passed every comfort tier
    rejections: Mapping[str, Rejection]
    kept_current: bool

    def rejection(self, candidate_id: str) -> Rejection:
        return self.rejections[candidate_id]

    @property
    def runner_up(self) -> Rejection | None:
        """Closest rejected alternative (latest tier, then smallest Wh gap)."""
        order = list(Tier)
        best: Rejection | None = None
        for rej in self.rejections.values():
            if best is None:
                best = rej
                continue
            key = (-order.index(rej.tier), abs(rej.deltas.get("efficiency_wh", 0.0)))
            if key < (-order.index(best.tier), abs(best.deltas.get("efficiency_wh", 0.0))):
                best = rej
        return best


_COMFORT_TIERS: tuple[tuple[Tier, str, float], ...] = (
    (Tier.SEVERE, "severe_kh", SEVERE_TOLERANCE_KH),
    (Tier.WORST_ROOM, "worst_room_kh", COMFORT_TOLERANCE_KH),
    (Tier.DISCOMFORT, "weighted_kh", COMFORT_TOLERANCE_KH),
)


def _deltas(ev: Evaluation, chosen: Evaluation) -> dict[str, float]:
    a, b = ev.score, chosen.score
    if a is None or b is None:
        return {}
    return {
        "severe_kh": a.severe_kh - b.severe_kh,
        "worst_room_kh": a.worst_room_kh - b.worst_room_kh,
        "weighted_kh": a.weighted_kh - b.weighted_kh,
        "energy_wh": a.energy_wh - b.energy_wh,
        "starts": float(a.starts - b.starts),
        "direction_changes": float(a.direction_changes - b.direction_changes),
        "noise_min": a.noise_min - b.noise_min,
        "efficiency_wh": a.efficiency_wh - b.efficiency_wh,
    }


def _beats(a: Evaluation, b: Evaluation, metric: str, tolerance: float) -> bool:
    """``a`` is better than ``b`` by more than ``tolerance`` in every common scenario."""
    return all(
        getattr(sa, metric) + tolerance < getattr(sb, metric)
        for sa, sb in zip(a.score.scenarios, b.score.scenarios, strict=True)
    )


def _comfort_key(ev: Evaluation) -> tuple[float, float, float, float, str]:
    s = ev.score
    return (s.severe_kh, s.worst_room_kh, s.weighted_kh, s.efficiency_wh, ev.candidate_id)


def _reference(pool: Sequence[Evaluation]) -> Evaluation:
    """The decision an efficiency move departs from.

    Candidates sharing the baseline's first actions form one group compared
    through its best continuation (then the current action's group, then the
    comfort-best plan).
    """
    for group in (
        [e for e in pool if e.is_baseline],
        [e for e in pool if e.is_current],
        list(pool),
    ):
        if group:
            return min(group, key=_comfort_key)
    raise NoFeasiblePlan("empty pool")


def rank_evaluations(
    evaluations: Iterable[Evaluation],
    *,
    efficiency_authority: bool = True,
) -> RankedPlans:
    """Tiered, order-independent ranking with an uncertainty-sized current tie.

    Candidates share scenarios, so uncertainty is judged pairwise: the
    current action leaves a tier only when some candidate beats it by more
    than the tier tolerance in every scenario, and keeps the efficiency tie
    unless the winner saves ``CURRENT_TIE_MIN_WH`` in every scenario. Without
    ``efficiency_authority`` energy never moves the choice off the reference.
    """
    evs = sorted(evaluations, key=lambda e: e.candidate_id)
    pool = [e for e in evs if e.feasible]
    if not pool:
        raise NoFeasiblePlan("no feasible candidate")
    dropped: list[tuple[Evaluation, Tier]] = [(e, Tier.INFEASIBLE) for e in evs if not e.feasible]

    for tier, metric, tol in _COMFORT_TIERS:
        best = min(getattr(e.score, metric) for e in pool)
        keep = []
        for ev in pool:
            tied = getattr(ev.score, metric) <= best + tol
            if tied or (ev.is_current and not any(_beats(o, ev, metric, tol) for o in pool)):
                keep.append(ev)
            else:
                dropped.append((ev, tier))
        pool = keep

    reference = _reference(pool)
    keep = []
    for ev in pool:
        sacrificed = any(
            ev.score.room_worst(zid) > reference.score.room_worst(zid) + COMFORT_TOLERANCE_KH
            for zid in set(ev.score.rooms) | set(reference.score.rooms)
        )
        if sacrificed:
            dropped.append((ev, Tier.ROOM_SACRIFICE))
        else:
            keep.append(ev)
    survivors = sorted(keep, key=lambda e: (e.score.efficiency_wh, e.candidate_id))

    if efficiency_authority:
        chosen = survivors[0]
    else:
        chosen = reference
    kept_current = False
    current = next((e for e in survivors if e.is_current), None)
    if (
        current is not None
        and current is not chosen
        and not _beats(chosen, current, "efficiency_wh", CURRENT_TIE_MIN_WH)
    ):
        chosen, kept_current = current, True
    dropped.extend((e, Tier.EFFICIENCY) for e in survivors if e is not chosen)
    return RankedPlans(
        chosen=chosen,
        survivors=tuple(survivors),
        rejections={
            e.candidate_id: Rejection(e.candidate_id, tier, _deltas(e, chosen))
            for e, tier in dropped
        },
        kept_current=kept_current,
    )


# ---------------------------------------------------------------------------
# Evidence gates and staged authority (plan §6 trust, §11 stage 6).
# ---------------------------------------------------------------------------


class Stage(StrEnum):
    """Capabilities assessed per zone, subject to their own prerequisites."""

    STOP_HOLD = "stop_hold"
    START_TIMING = "start_timing"
    COORDINATION = "coordination"
    EFFICIENCY_TIMING = "efficiency_timing"


STAGE_PREREQUISITES: Mapping[Stage, tuple[Stage, ...]] = {
    Stage.STOP_HOLD: (),
    Stage.START_TIMING: (Stage.STOP_HOLD,),
    Stage.COORDINATION: (Stage.STOP_HOLD,),
    Stage.EFFICIENCY_TIMING: (Stage.START_TIMING, Stage.COORDINATION),
}

MIN_EFFECTIVE_EVENTS = 12
MIN_DISTINCT_DAYS = 4
BIAS_FRACTION_OF_HALF_BAND = 0.25
COVERAGE_SLACK = 0.1
PEAK_WORSENING_FRACTION = 0.1


class GateReason(StrEnum):
    MISSING = "missing"
    INVALID = "invalid"
    FEW_EVENTS = "few_events"
    FEW_DAYS = "few_days"
    BIASED = "biased"
    NO_SKILL = "no_skill"
    PEAK_WORSE = "peak_worse"
    MISCALIBRATED = "miscalibrated"


class SkillEvidence(Protocol):
    """Held-out forecast skill for one stratum (``predictor.EndpointStats``).

    The scorer owns how evidence is collected and withdrawn; the planner owns
    whether it is enough for authority (``skill_gate``).
    """

    @property
    def events(self) -> int: ...  # independent, non-overlapping episodes
    @property
    def days(self) -> int: ...
    @property
    def bias_k(self) -> float: ...
    @property
    def mae_k(self) -> float: ...
    @property
    def reference_mae_k(self) -> float: ...  # persistence on identical windows
    @property
    def coverage(self) -> float | None: ...  # share inside the calibrated interval
    @property
    def nominal_coverage(self) -> float: ...
    @property
    def peak_error_k(self) -> float | None: ...
    @property
    def reference_peak_error_k(self) -> float | None: ...


@dataclass(frozen=True)
class GateResult:
    passed: bool
    reasons: tuple[GateReason, ...] = ()

    @classmethod
    def ok(cls) -> GateResult:
        return cls(True)

    @classmethod
    def withheld(cls, *reasons: GateReason) -> GateResult:
        return cls(False, tuple(reasons))

    @classmethod
    def all_of(cls, results: Iterable[GateResult]) -> GateResult:
        reasons: list[GateReason] = []
        for result in results:
            reasons.extend(r for r in result.reasons if r not in reasons)
        return cls.withheld(*reasons) if reasons else cls.ok()


def skill_gate(evidence: SkillEvidence | None, *, half_band_k: float) -> GateResult:
    """Withhold predictive authority unless supported, unbiased, skilful and calibrated."""
    if evidence is None:
        return GateResult.withheld(GateReason.MISSING)
    numbers = (evidence.bias_k, evidence.mae_k, evidence.reference_mae_k)
    if not all(math.isfinite(v) for v in numbers) or evidence.mae_k < 0.0:
        return GateResult.withheld(GateReason.INVALID)
    checks = (
        (evidence.events >= MIN_EFFECTIVE_EVENTS, GateReason.FEW_EVENTS),
        (evidence.days >= MIN_DISTINCT_DAYS, GateReason.FEW_DAYS),
        (abs(evidence.bias_k) <= BIAS_FRACTION_OF_HALF_BAND * half_band_k, GateReason.BIASED),
        (evidence.mae_k < evidence.reference_mae_k, GateReason.NO_SKILL),
        (_peak_ok(evidence), GateReason.PEAK_WORSE),
        (
            evidence.coverage is not None
            and evidence.coverage >= evidence.nominal_coverage - COVERAGE_SLACK,
            GateReason.MISCALIBRATED,
        ),
    )
    reasons = tuple(reason for ok, reason in checks if not ok)
    return GateResult.withheld(*reasons) if reasons else GateResult.ok()


def _peak_ok(evidence: SkillEvidence) -> bool:
    if evidence.peak_error_k is None or evidence.reference_peak_error_k is None:
        return True
    limit = evidence.reference_peak_error_k * (1.0 + PEAK_WORSENING_FRACTION)
    return evidence.peak_error_k <= limit


def enabled_stages(
    approved: Iterable[Stage], gates: Mapping[Stage, GateResult]
) -> frozenset[Stage]:
    """Stages that are approved, evidence-gated and whose prerequisites hold."""
    approved_set = frozenset(approved)
    missing = GateResult.withheld(GateReason.MISSING)
    enabled: set[Stage] = set()
    for stage in Stage:
        prerequisites_met = enabled.issuperset(STAGE_PREREQUISITES[stage])
        if stage in approved_set and prerequisites_met and gates.get(stage, missing).passed:
            enabled.add(stage)
    return frozenset(enabled)


# Forecast phases whose factual skill each capability relies on (plan §6:
# trust is earned per use). Stop/hold predicts runs, coasts and holds; start
# timing predicts waiting and starting; coordination predicts a zone started
# beside running siblings. Efficiency additionally needs trusted energy.
STAGE_EVIDENCE: Mapping[Stage, tuple[EvidencePhase, ...]] = {
    Stage.STOP_HOLD: (EvidencePhase.RUN, EvidencePhase.COAST, EvidencePhase.PARKED),
    Stage.START_TIMING: (EvidencePhase.QUIET, EvidencePhase.STARTUP),
    Stage.COORDINATION: (EvidencePhase.SIBLING_ONLY, EvidencePhase.STARTUP),
    Stage.EFFICIENCY_TIMING: (EvidencePhase.STARTUP, EvidencePhase.RUN),
}
# Horizons (minutes) on which a decision's consequences mostly fall.
DECISION_HORIZONS_MIN: tuple[int, ...] = (15, 30, 60)


class EvidenceSource(Protocol):
    """Usable scored evidence (``predictor.PredictorScorer.evidence``)."""

    def evidence(self, key: StratumKey, now_ts: float) -> SkillEvidence | None: ...


def _phase_gate(
    source: EvidenceSource,
    zone_id: str,
    phase: EvidencePhase,
    direction: Direction | None,
    *,
    half_band_k: float,
    now_ts: float,
) -> GateResult:
    """Skill on every decision horizon of one zone, phase and direction."""
    return GateResult.all_of(
        skill_gate(
            source.evidence(StratumKey(zone_id, phase, direction, h), now_ts),
            half_band_k=half_band_k,
        )
        for h in DECISION_HORIZONS_MIN
    )


def zone_gates(
    source: EvidenceSource,
    zone_id: str,
    direction: str,
    *,
    half_band_k: float,
    now_ts: float,
) -> dict[Stage, GateResult]:
    """Per-stage evidence gates for one zone in the elected (or seasonal) direction."""
    stratum_direction = Direction(direction)
    phases = {phase for needed in STAGE_EVIDENCE.values() for phase in needed}
    by_phase = {
        phase: _phase_gate(
            source, zone_id, phase, stratum_direction, half_band_k=half_band_k, now_ts=now_ts
        )
        for phase in phases
    }
    return {
        stage: GateResult.all_of(by_phase[phase] for phase in needed)
        for stage, needed in STAGE_EVIDENCE.items()
    }


def passive_gate(
    source: EvidenceSource,
    zone_id: str,
    mode: str,
    *,
    half_band_k: float,
    now_ts: float,
) -> GateResult:
    """Trust in a zone's free-float (all-off) forecast: factual QUIET-phase skill.

    The one definition of forecast trust (``ZoneSnapshot.free_float_trusted``).
    ``mode`` is the house direction the forecasts were filed under (``off``
    files them undirected), matching ``PredictionRuntime.register``.
    """
    direction = Direction(mode) if mode in (MODE_HEAT, MODE_COOL) else None
    return _phase_gate(
        source, zone_id, EvidencePhase.QUIET, direction, half_band_k=half_band_k, now_ts=now_ts
    )


# ---------------------------------------------------------------------------
# Actions, context and candidate families (plan §7 steps 1-2).
# ---------------------------------------------------------------------------


class Restriction(StrEnum):
    """Eligibility limits supplied by the controller for one zone."""

    NOT_ACTUATED = "not_actuated"  # disabled or user-owned: observed action kept
    SHED = "shed"  # contracted-power shedding: stop only, never hold
    NO_HELPER = "no_helper"  # quiet night / vacant: never recruited as helper or fan
    COIL_WET = "coil_wet"  # cooled recently: a fan re-evaporates paid latent work
    SATURATED = "saturated"  # measured delivery contradicts a gentle output


class Family(StrEnum):
    BASELINE = "baseline"  # the controller's conservative decision this tick
    AS_IS = "as_is"
    INACTION = "inaction"
    EARLIEST_STOP = "earliest_stop"
    CONTINUE = "continue"
    START = "start"
    DEFERRED_START = "deferred_start"
    LOW_DELTA = "low_delta"
    STRONG_CHASE = "strong_chase"
    ZERO_HOLD = "zero_hold"
    POSITIVE_HOLD = "positive_hold"
    EQUILIBRIUM = "equilibrium"
    HELPER = "helper"
    FAN_ASSIST = "fan_assist"
    REVERSAL = "reversal"  # run out, stop, restart in the opposite direction (diagnostic)


_FORBIDDEN_FAMILIES: Mapping[Restriction, frozenset[Family]] = {
    Restriction.COIL_WET: frozenset({Family.FAN_ASSIST}),
    Restriction.SATURATED: frozenset({Family.LOW_DELTA, Family.EQUILIBRIUM}),
}

# Requested run beyond the earliest legal stop (0 = stop as soon as legal,
# None = keep running through the horizon).
RUN_EXTENSIONS_S: tuple[float | None, ...] = (0.0, 900.0, 2700.0, None)
# A running zone may also overrun its legal stop by a few minutes (plan §3.3).
CONTINUE_EXTENSIONS_S: tuple[float | None, ...] = (300.0, 900.0, 2700.0, None)
# Deferred-start offsets for zones that are inside their band now.
DEFER_OFFSETS_S: tuple[float, ...] = (600.0, 1200.0, 1800.0, 3600.0)
FAN_ASSIST_S = 1800.0
GENTLE_DEPTH_K = -DEPTH_STEP_K
MAX_CANDIDATES = 120
_MAX_GUARD_STEPS = 8


def _on_equilibrium_grid(depth_k: float) -> bool:
    steps = depth_k / DEPTH_STEP_K
    return DEPTH_MIN_K <= depth_k <= PARK_MARGIN_MAX_K and abs(steps - round(steps)) < 1e-9


@dataclass(frozen=True)
class ZoneContext:
    """Read-only per-zone planning inputs, built from the controller's tick."""

    zone_id: str
    n_rooms: int
    temp_c: float | None
    bands: BandSchedule  # active band supplied by the controller
    occupied: bool | None  # effective occupancy
    demand: bool  # the conservative observed-demand policy wants this zone
    current: ZoneAction
    baseline: ZoneAction
    clock: plant.ZoneClock
    chase_floor_k: float  # live tracking chase on the 0.5 K grid (negative)
    hold_depths_k: tuple[float, ...] = ()  # residual holds supported by park evidence
    restrictions: frozenset[Restriction] = frozenset()
    stages: frozenset[Stage] = frozenset()  # evidence-gated authority for this zone
    # Depth whose attainable delivery balances the passive load, solved by the
    # model from the coupled state (plan §7 step 7); None when unsupported.
    equilibrium_depth_k: float | None = None
    # Seconds from now until the coil counts as dry (same rule as the tick).
    coil_wet_until_s: float = 0.0

    def __post_init__(self) -> None:
        if self.n_rooms < 1:
            raise ValueError(f"{self.zone_id}: n_rooms must be >= 1")
        if self.chase_floor_k > GENTLE_DEPTH_K:
            raise ValueError(f"{self.zone_id}: chase floor must be a chase depth")
        if any(d <= 0.0 for d in self.hold_depths_k):
            raise ValueError(f"{self.zone_id}: hold depths must be positive")
        if self.equilibrium_depth_k is not None and not _on_equilibrium_grid(
            self.equilibrium_depth_k
        ):
            raise ValueError(f"{self.zone_id}: equilibrium depth must be on the equilibrium grid")
        if not math.isfinite(self.coil_wet_until_s) or self.coil_wet_until_s < 0.0:
            raise ValueError(f"{self.zone_id}: coil wet time must be finite and >= 0")

    @property
    def weight(self) -> float:
        occupancy = comfort.UNOCCUPIED_WEIGHT if self.occupied is False else 1.0
        return occupancy * self.n_rooms

    def unmet_now(self, direction: str) -> bool:
        """Outside the band on the side ``direction`` is meant to fix."""
        if self.temp_c is None:
            return False
        band = self.bands.now
        if direction == MODE_HEAT:
            return self.temp_c < band.lo
        if direction == MODE_COOL:
            return self.temp_c > band.hi
        return False

    @property
    def in_band_now(self) -> bool:
        band = self.bands.now
        return self.temp_c is not None and band.lo <= self.temp_c <= band.hi


@dataclass(frozen=True)
class PlanningContext:
    now_ts: float
    direction: str  # elected compressor direction (heat / cool / off)
    zones: tuple[ZoneContext, ...]
    rails: Band  # critical house envelope (comfort.house_envelope)
    limits: plant.GuardLimits
    plant_clock: plant.PlantClock
    coil_dry_s: float  # the controller's coil-dry rule (cooling leaves a wet coil)
    horizon_s: float = DEFAULT_HORIZON_S  # upper bound on the decision window
    fan_assist: bool = False
    energy_trusted: bool = False  # electrical / COP evidence valid for efficiency
    previous_direction: str | None = None  # last compressor direction (reversal cost)

    def __post_init__(self) -> None:
        ids = [z.zone_id for z in self.zones]
        if len(set(ids)) != len(ids):
            raise ValueError("duplicate zone ids in planning context")
        for direction in (self.direction, self.previous_direction or MODE_OFF):
            if direction not in (MODE_HEAT, MODE_COOL, MODE_OFF):
                raise ValueError(f"unknown direction {direction!r}")
        running = any(z.current.running for z in self.zones)
        if running and self.previous_direction not in (None, self.direction):
            # Heads run in the plant's direction; reversing is assessed with
            # ``assess_reversal``, never by re-labelling a running plan.
            raise ValueError("running zones must run in the context direction")

    def zone(self, zone_id: str) -> ZoneContext:
        for z in self.zones:
            if z.zone_id == zone_id:
                return z
        raise KeyError(zone_id)

    @property
    def conditioning(self) -> bool:
        return self.direction in (MODE_HEAT, MODE_COOL)


@dataclass(frozen=True)
class ZoneOption:
    """A requested continuation for one zone before guards make it legal.

    ``extension_s`` is requested run beyond the earliest legal stop (fan:
    beyond its start); ``None`` keeps the action through the horizon.
    ``settle`` replaces the stop with a lower-output action held through the
    horizon (a depth change is always legal during a commitment).
    """

    zone_id: str
    family: Family
    intent: ZoneAction
    start_s: float = 0.0
    extension_s: float | None = 0.0
    settle: ZoneAction | None = None

    def __post_init__(self) -> None:
        if self.settle is not None and (self.extension_s is None or not self.settle.running):
            raise ValueError("settle needs a finite run and a running action")


def _option(
    z: ZoneContext,
    family: Family,
    intent: ZoneAction,
    *,
    start_s: float = 0.0,
    extension_s: float | None = 0.0,
    settle: ZoneAction | None = None,
) -> ZoneOption:
    return ZoneOption(z.zone_id, family, intent, start_s, extension_s, settle)


def _settle_depths(z: ZoneContext) -> tuple[float, ...]:
    """Lower-output holds a run may settle into: zero hold, park evidence, equilibrium."""
    extra = () if z.equilibrium_depth_k is None else (z.equilibrium_depth_k,)
    return tuple(dict.fromkeys((0.0, *z.hold_depths_k, *extra)))


def _depth_family(z: ZoneContext, depth_k: float) -> Family:
    if depth_k > 0.0:
        return Family.POSITIVE_HOLD
    if depth_k == 0.0:
        return Family.ZERO_HOLD
    if depth_k < z.chase_floor_k:
        return Family.STRONG_CHASE
    if depth_k > z.chase_floor_k:
        return Family.LOW_DELTA
    return Family.START


def _chase_depths(ctx: PlanningContext, z: ZoneContext) -> tuple[float, ...]:
    """Live chase, the gentlest chase, and one stronger step only when needed."""
    depths = [z.chase_floor_k, GENTLE_DEPTH_K]
    if z.unmet_now(ctx.direction):
        depths.append(max(z.chase_floor_k - DEPTH_STEP_K, DEPTH_MIN_K))
    return tuple(dict.fromkeys(depths))


def _start_options(ctx: PlanningContext, z: ZoneContext) -> list[ZoneOption]:
    """Start now (stop, keep, or settle into a hold after the commitment), or later."""

    def family(depth_k: float) -> Family:
        return _depth_family(z, depth_k) if z.demand else Family.HELPER

    options = [
        _option(z, family(depth), ZoneAction.condition(depth), extension_s=ext)
        for depth in _chase_depths(ctx, z)
        for ext in RUN_EXTENSIONS_S
    ]
    options.extend(
        _option(z, family(hold), ZoneAction.condition(depth), settle=ZoneAction.condition(hold))
        for depth in _chase_depths(ctx, z)
        for hold in _settle_depths(z)
    )
    if z.in_band_now:
        gentle = z.chase_floor_k if Restriction.SATURATED in z.restrictions else GENTLE_DEPTH_K
        options.extend(
            _option(
                z,
                Family.DEFERRED_START,
                ZoneAction.condition(gentle),
                start_s=offset,
                extension_s=ext,
            )
            for offset in DEFER_OFFSETS_S
            for ext in (0.0, None)
        )
        options.extend(
            _option(
                z,
                Family.DEFERRED_START,
                ZoneAction.condition(gentle),
                start_s=offset,
                settle=ZoneAction.condition(hold),
            )
            for offset in DEFER_OFFSETS_S
            for hold in _settle_depths(z)
        )
    options.extend(_equilibrium_options(z))
    return options


def _equilibrium_options(z: ZoneContext) -> list[ZoneOption]:
    """Hold the model-solved balancing depth through the horizon (verified by rollout)."""
    depth = z.equilibrium_depth_k
    if depth is None or (z.current.running and depth == z.current.depth_k):
        return []
    return [_option(z, Family.EQUILIBRIUM, ZoneAction.condition(depth), extension_s=None)]


def _running_options(ctx: PlanningContext, z: ZoneContext) -> list[ZoneOption]:
    """Continue, re-chase, or hold now; or finish the commitment and settle."""
    current = z.current
    options = [
        _option(z, Family.CONTINUE, current, extension_s=ext) for ext in CONTINUE_EXTENSIONS_S
    ]
    for depth in _chase_depths(ctx, z):
        if depth != current.depth_k:
            options.extend(
                _option(z, _depth_family(z, depth), ZoneAction.condition(depth), extension_s=ext)
                for ext in CONTINUE_EXTENSIONS_S
            )
    for hold in _settle_depths(z):
        if hold == current.depth_k:
            continue
        family = Family.EQUILIBRIUM if hold == z.equilibrium_depth_k else _depth_family(z, hold)
        options.append(_option(z, family, ZoneAction.condition(hold), extension_s=None))
        options.append(_option(z, family, current, settle=ZoneAction.condition(hold)))
    return options


def _stop_options(z: ZoneContext, bridges: Iterable[float]) -> list[ZoneOption]:
    """Off now, or the earliest legal stop bridged at a supported depth."""
    if not z.current.running:
        return [_option(z, Family.INACTION, ZoneAction.off(), extension_s=None)]
    depths = dict.fromkeys((z.current.depth_k, *bridges))
    return [_option(z, Family.EARLIEST_STOP, ZoneAction.condition(depth)) for depth in depths]


def zone_options(ctx: PlanningContext, z: ZoneContext) -> tuple[ZoneOption, ...]:
    """Every supported continuation for one zone, filtered by its restrictions."""
    # Any continuation beyond release can operate a non-demand room as a
    # helper, including equilibrium and deferred starts. Keep guard run-out.
    if (
        Restriction.NOT_ACTUATED in z.restrictions
        or Restriction.SHED in z.restrictions
        or not ctx.conditioning
        or (Restriction.NO_HELPER in z.restrictions and not z.demand)
    ):
        return (released_option(z),)
    options = _stop_options(z, (0.0, *z.hold_depths_k))
    options.extend(_running_options(ctx, z) if z.current.running else _start_options(ctx, z))
    if ctx.fan_assist and not z.demand and not z.current.running:
        options.append(_option(z, Family.FAN_ASSIST, ZoneAction.fan(), extension_s=FAN_ASSIST_S))
    forbidden: set[Family] = set()
    for restriction in z.restrictions:
        forbidden |= _FORBIDDEN_FAMILIES.get(restriction, frozenset())
    return tuple(o for o in options if o.family not in forbidden)


def _baseline_option(ctx: PlanningContext, z: ZoneContext) -> ZoneOption:
    """The controller's decision this tick as a short legal continuation.

    Its first action is the controller's own; the continuation is minimal
    (a start owes its commitment, a running zone the shortest overrun). The
    ranking compares the whole baseline first-action group through its best
    continuation, so this choice does not bias the reference.
    """
    if Restriction.NOT_ACTUATED in z.restrictions:
        return _option(z, Family.AS_IS, z.current, extension_s=None)
    action = z.baseline
    if action.mode is ZoneMode.OFF:
        if z.current.running:
            return _option(z, Family.BASELINE, z.current)
        return _option(z, Family.BASELINE, ZoneAction.off(), extension_s=None)
    if action.mode is ZoneMode.FAN:
        return _option(z, Family.BASELINE, action, extension_s=FAN_ASSIST_S)
    extension = CONTINUE_EXTENSIONS_S[0] if z.current.running else 0.0
    return _option(z, Family.BASELINE, action, extension_s=extension)


# ---------------------------------------------------------------------------
# Legal phases: guards come from ``plant`` only (plan §4: one guard authority).
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ZoneStep:
    at_s: float
    action: ZoneAction


def _earliest(
    check: str, clock: plant.ZoneClock, limits: plant.GuardLimits, at_ts: float
) -> tuple[float, plant.GuardResult | None]:
    """Earliest legal time >= ``at_ts`` for ``plant.check_start``/``check_stop``.

    Looked up by name at call time so the plant module stays the only
    authority (and can be observed in tests).
    """
    guard = getattr(plant, check)
    blocked: plant.GuardResult | None = None
    t = at_ts
    for _ in range(_MAX_GUARD_STEPS):
        result = guard(clock, limits, t)
        if result.allowed:
            return t, blocked
        if result.release_ts is None or result.release_ts <= t:
            raise RuntimeError(f"guard {result.guard} reported no progress")
        blocked, t = result, result.release_ts
    raise RuntimeError("guard projection did not converge")


def _zone_steps(
    ctx: PlanningContext, z: ZoneContext, option: ZoneOption
) -> tuple[list[ZoneStep], plant.GuardResult | None]:
    """Legal steps for one zone (zone guards only; plant min-on is house-level)."""
    intent = option.intent
    if option.family is Family.AS_IS or intent.mode is ZoneMode.OFF:
        return [ZoneStep(0.0, intent)], None
    now = ctx.now_ts
    steps: list[ZoneStep] = []
    blocked = None
    if intent.mode is ZoneMode.FAN:
        start = option.start_s
    elif z.current.running:
        start = 0.0
    else:
        start_ts, blocked = _earliest("check_start", z.clock, ctx.limits, now + option.start_s)
        start = start_ts - now
    if start > 0.0:
        steps.append(ZoneStep(0.0, ZoneAction.off()))
    steps.append(ZoneStep(start, intent))
    if option.extension_s is None:
        return steps, blocked
    if intent.mode is ZoneMode.FAN:
        stop = start + option.extension_s
    else:
        clock = z.clock if z.current.running else plant.after_transition(z.clock, now + start, True)
        stop_ts, _ = _earliest("check_stop", clock, ctx.limits, now + start)
        stop = stop_ts - now + option.extension_s
    steps.append(ZoneStep(stop, option.settle or ZoneAction.off()))
    return steps, blocked


def _running_at(steps: Sequence[ZoneStep], t_s: float) -> bool:
    action = ZoneAction.off()
    for step in steps:
        if step.at_s > t_s:
            break
        action = step.action
    return action.running


def _first_plant_violation(
    ctx: PlanningContext, schedules: Mapping[str, list[ZoneStep]]
) -> tuple[float, float] | None:
    """(stop_s, release_s) of the first all-off instant before plant min-on."""
    times = sorted({s.at_s for steps in schedules.values() for s in steps})
    was_running = any(z.current.running for z in ctx.zones)
    clock = ctx.plant_clock
    for t in times:
        running = any(_running_at(steps, t) for steps in schedules.values())
        if running and not was_running:
            clock = plant.observe_compression(plant.PlantClock(), ctx.now_ts + t, True)
        elif was_running and not running:
            result = plant.plant_min_on(clock, ctx.limits, ctx.now_ts + t)
            if not result.allowed and result.release_ts is not None:
                return t, result.release_ts - ctx.now_ts
            clock = plant.PlantClock()
        was_running = running
    return None


def _hold_until(steps: list[ZoneStep], stop_s: float, release_s: float) -> list[ZoneStep]:
    """Move this zone's stop at ``stop_s`` to ``release_s`` (mandatory run-out)."""
    kept = [s for s in steps if not (s.at_s == stop_s and s.action.mode is ZoneMode.OFF)]
    later = [s for s in kept if s.at_s > release_s]
    earlier = [s for s in kept if s.at_s <= release_s]
    return [*earlier, ZoneStep(release_s, ZoneAction.off()), *later]


def _running_before(z: ZoneContext, steps: Sequence[ZoneStep], t_s: float) -> bool:
    if t_s <= 0.0:
        return z.current.running
    return _running_at(steps, t_s - _GRID_EPS_S)


def _enforce_plant_min_on(
    ctx: PlanningContext, schedules: dict[str, list[ZoneStep]]
) -> dict[str, list[ZoneStep]]:
    """The house may not go all-off before the plant minimum: run out one zone.

    The zone that keeps the plant loaded is a demand zone if one is stopping
    at that instant, else the lowest zone id (order-independent); candidates
    that bridge at other depths or keep another zone are enumerated
    separately.
    """
    for _ in range(len(schedules) + 1):
        violation = _first_plant_violation(ctx, schedules)
        if violation is None:
            return schedules
        stop_s, release_s = violation
        stopping = [
            z
            for z in ctx.zones
            if _running_before(z, schedules[z.zone_id], stop_s)
            and not _running_at(schedules[z.zone_id], stop_s)
        ]
        runner = min(stopping, key=lambda z: (not z.demand, z.zone_id))
        schedules[runner.zone_id] = _hold_until(schedules[runner.zone_id], stop_s, release_s)
    raise RuntimeError("plant run-out did not converge")


def _normalized(steps: Sequence[ZoneStep]) -> tuple[ZoneStep, ...]:
    """Last step wins at equal times; drop repeats of the same action."""
    by_time: dict[float, ZoneStep] = {}
    for step in steps:
        by_time[step.at_s] = step
    out: list[ZoneStep] = []
    for t in sorted(by_time):
        step = by_time[t]
        if out and out[-1].action == step.action:
            continue
        out.append(step)
    return tuple(out)


@dataclass(frozen=True)
class Handoff:
    """Runs before ``at_s`` are in ``previous``; every head is off at ``at_s``."""

    at_s: float
    previous: str


@dataclass(frozen=True)
class Candidate:
    """One legal whole-house continuation: one compressor direction at a time.

    ``direction`` holds throughout unless a ``handoff`` (reversal assessment)
    runs the previous direction out first.
    """

    candidate_id: str
    family: Family
    varied_zone: str | None
    direction: str
    schedules: Mapping[str, tuple[ZoneStep, ...]]
    options: Mapping[str, ZoneOption]
    blocked: Mapping[str, plant.GuardResult]  # guards that delayed a requested start
    is_baseline: bool = False
    is_current: bool = False
    handoff: Handoff | None = None

    def direction_at(self, t_s: float) -> str:
        """Compressor direction any RUN step at ``t_s`` is in."""
        if self.handoff is not None and t_s < self.handoff.at_s:
            return self.handoff.previous
        return self.direction

    @property
    def first_actions(self) -> dict[str, ZoneAction]:
        return {zid: steps[0].action for zid, steps in self.schedules.items()}

    @property
    def transitions_s(self) -> tuple[float, ...]:
        return tuple(
            sorted({s.at_s for steps in self.schedules.values() for s in steps if s.at_s > 0.0})
        )

    def action_at(self, zone_id: str, t_s: float) -> ZoneAction:
        action = ZoneAction.off()
        for step in self.schedules[zone_id]:
            if step.at_s > t_s:
                break
            action = step.action
        return action


def _schedule_id(schedules: Mapping[str, Sequence[ZoneStep]]) -> str:
    """Identity of a legal plan: equal schedules are one candidate."""

    def step(s: ZoneStep) -> str:
        depth = f"{s.action.depth_k:+.1f}" if s.action.running else ""
        return f"{s.action.mode}{depth}@{s.at_s:.1f}"

    return "|".join(
        f"{zid}:{','.join(step(s) for s in schedules[zid])}" for zid in sorted(schedules)
    )


def compose(
    ctx: PlanningContext,
    assignment: Mapping[str, ZoneOption],
    *,
    family: Family | None = None,
    varied_zone: str | None = None,
    baseline_actions: Mapping[str, ZoneAction] | None = None,
) -> Candidate:
    """Legal house candidate from per-zone options (missing zones keep baseline)."""
    options = {z.zone_id: assignment.get(z.zone_id) or _baseline_option(ctx, z) for z in ctx.zones}
    schedules: dict[str, list[ZoneStep]] = {}
    blocked: dict[str, plant.GuardResult] = {}
    for z in ctx.zones:
        steps, guard = _zone_steps(ctx, z, options[z.zone_id])
        schedules[z.zone_id] = steps
        if guard is not None:
            blocked[z.zone_id] = guard
    final = {
        zid: _normalized(steps) for zid, steps in _enforce_plant_min_on(ctx, schedules).items()
    }
    first = {zid: steps[0].action for zid, steps in final.items()}
    current = {z.zone_id: z.current for z in ctx.zones}
    return Candidate(
        candidate_id=_schedule_id(final),
        family=family or (options[varied_zone].family if varied_zone else Family.BASELINE),
        varied_zone=varied_zone,
        direction=ctx.direction,
        schedules=final,
        options=options,
        blocked=blocked,
        is_baseline=baseline_actions is not None and first == dict(baseline_actions),
        is_current=first == current,
    )


def released_option(z: ZoneContext) -> ZoneOption:
    """The zone's minimal continuation: inaction or earliest legal stop (as-is if unowned)."""
    if Restriction.NOT_ACTUATED in z.restrictions:
        return _option(z, Family.AS_IS, z.current, extension_s=None)
    return _stop_options(z, ())[0]


def _house_stop(ctx: PlanningContext, baseline_actions: Mapping[str, ZoneAction]) -> Candidate:
    """Feasible inaction / earliest legal shutdown for every zone at once."""
    stops = {z.zone_id: released_option(z) for z in ctx.zones}
    family = Family.EARLIEST_STOP if any(z.current.running for z in ctx.zones) else Family.INACTION
    return compose(ctx, stops, family=family, baseline_actions=baseline_actions)


def neighbours(
    ctx: PlanningContext,
    around: Mapping[str, ZoneOption],
    baseline_actions: Mapping[str, ZoneAction],
) -> Iterable[Candidate]:
    """Every single-zone change of ``around`` (one coordinate-descent sweep)."""
    for z in sorted(ctx.zones, key=lambda zone: zone.zone_id):
        for option in zone_options(ctx, z):
            if option == around.get(z.zone_id):
                continue
            yield compose(
                ctx,
                {**around, z.zone_id: option},
                varied_zone=z.zone_id,
                baseline_actions=baseline_actions,
            )


def enumerate_plans(ctx: PlanningContext) -> list[Candidate]:
    """Baseline, house-wide stop and every single-zone deviation (bounded, unique)."""
    base_options = {z.zone_id: _baseline_option(ctx, z) for z in ctx.zones}
    seed = compose(ctx, base_options, family=Family.BASELINE)
    baseline_actions = seed.first_actions
    candidates = {seed.candidate_id: replace(seed, is_baseline=True)}
    stop = _house_stop(ctx, baseline_actions)
    candidates.setdefault(stop.candidate_id, stop)
    for cand in neighbours(ctx, base_options, baseline_actions):
        if len(candidates) >= MAX_CANDIDATES:
            break
        candidates.setdefault(cand.candidate_id, cand)
    return list(candidates.values())


# ---------------------------------------------------------------------------
# Staged authority per deviation (plan §11 stage 6).
# ---------------------------------------------------------------------------


def required_stage(z: ZoneContext, baseline: ZoneAction, chosen: ZoneAction) -> Stage | None:
    """Capability a first action needs to differ from the conservative baseline.

    Fans and helper recruitment are coordination; changing a running zone is
    stop/hold; changing whether or how a demand zone starts is start timing.
    """
    if chosen == baseline:
        return None
    if ZoneMode.FAN in (baseline.mode, chosen.mode):
        return Stage.COORDINATION
    if z.current.running:
        return Stage.STOP_HOLD
    if chosen.running and not z.demand:
        return Stage.COORDINATION
    return Stage.START_TIMING


def missing_authority(
    ctx: PlanningContext, baseline: Candidate, candidate: Candidate
) -> dict[str, Stage]:
    """Zones whose first-action deviation lacks an enabled stage."""
    base, first = baseline.first_actions, candidate.first_actions
    missing: dict[str, Stage] = {}
    for z in ctx.zones:
        stage = required_stage(z, base[z.zone_id], first[z.zone_id])
        if stage is not None and stage not in z.stages:
            missing[z.zone_id] = stage
    return missing


def efficiency_authorized(ctx: PlanningContext) -> bool:
    """Energy may decide only with trusted electrical evidence and the stage everywhere."""
    actuated = [z for z in ctx.zones if Restriction.NOT_ACTUATED not in z.restrictions]
    return ctx.energy_trusted and all(Stage.EFFICIENCY_TIMING in z.stages for z in actuated)


# ---------------------------------------------------------------------------
# Rollouts: one model, one grid, common scenarios (plan §7 steps 2-3).
# ---------------------------------------------------------------------------

# Last slope extended past the window and charged as terminal risk.
TERMINAL_RISK_S = 1800.0
# Delivery coast after a stop that the decision window must still cover.
LIKELY_TAIL_S = 1800.0


@dataclass(frozen=True)
class Rollout:
    """One scenario's forecast of one candidate on the planning grid."""

    paths: Mapping[str, RoomPath]  # zone id -> room temperature (what bands judge)
    energy_wh: float  # electrical Wh over the horizon


class Forecaster(Protocol):
    """The single model behind every candidate.

    ``scenarios`` are the model's deterministic joint uncertainty draws,
    nominal first. The planner rolls every candidate through the same draws
    on the same grid, so differences between candidates are differences of
    action only. Implementations work on a private copy of dynamic state and
    must not learn from, or mutate anything during, a rollout.
    """

    @property
    def scenarios(self) -> tuple[str, ...]: ...

    def rollout(
        self, candidate: Candidate, grid_s: tuple[float, ...], scenario: str
    ) -> Rollout: ...


class InvalidForecast(ValueError):
    """A rollout that cannot be scored; ``reason`` is a short code."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


def _checked(ctx: PlanningContext, rollout: Rollout, grid_s: tuple[float, ...]) -> Rollout:
    for z in ctx.zones:
        path = rollout.paths.get(z.zone_id)
        if path is None:
            raise InvalidForecast(f"forecast:missing:{z.zone_id}")
        if path.times_s != grid_s:
            raise InvalidForecast(f"forecast:grid:{z.zone_id}")
    if not math.isfinite(rollout.energy_wh) or rollout.energy_wh < 0.0:
        raise InvalidForecast("forecast:energy")
    return rollout


# ---------------------------------------------------------------------------
# Schedule costs and candidate scores.
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ScheduleCosts:
    """Shared-unit penalties read from the legal schedule (not the model)."""

    starts: int  # compressor starts (house goes from nothing running to running)
    direction_changes: int
    noise_min: float  # occupied head-minutes of fan or compressor operation
    wet_coil_min: float  # head-minutes of fan over a coil still wet from cooling


def _spans(
    steps: Sequence[ZoneStep], horizon_s: float
) -> Iterable[tuple[float, float, ZoneAction]]:
    ends = [s.at_s for s in steps[1:]] + [horizon_s]
    for step, end in zip(steps, ends, strict=True):
        if step.at_s < horizon_s:
            yield step.at_s, min(end, horizon_s), step.action


def _plant_starts(ctx: PlanningContext, candidate: Candidate, window_s: float) -> int:
    running = any(z.current.running for z in ctx.zones)
    starts = 0
    for t in (0.0, *(t for t in candidate.transitions_s if t < window_s)):
        now_running = any(candidate.action_at(zid, t).running for zid in candidate.schedules)
        starts += now_running and not running
        running = now_running
    return starts


def _wet_coil_s(
    ctx: PlanningContext, z: ZoneContext, steps: Sequence[ZoneStep], window_s: float
) -> float:
    if ctx.direction != MODE_COOL:
        return 0.0
    wet_until = z.coil_wet_until_s
    exposed = 0.0
    for t0, t1, action in _spans(steps, window_s):
        if action.running:
            wet_until = max(wet_until, t1 + ctx.coil_dry_s)
        elif action.mode is ZoneMode.FAN:
            exposed += max(0.0, min(t1, wet_until) - t0)
    return exposed


def _direction_changes(ctx: PlanningContext, candidate: Candidate, window_s: float) -> int:
    """Compressor reversals: runs whose direction differs from the last one run."""
    running_now = any(z.current.running for z in ctx.zones)
    last = ctx.direction if running_now else ctx.previous_direction
    changes = 0
    for t in (0.0, *(t for t in candidate.transitions_s if t < window_s)):
        if not any(candidate.action_at(zid, t).running for zid in candidate.schedules):
            continue
        direction = candidate.direction_at(t)
        changes += last in (MODE_HEAT, MODE_COOL) and direction != last
        last = direction
    return changes


def schedule_costs(ctx: PlanningContext, candidate: Candidate, window_s: float) -> ScheduleCosts:
    """Starts, reversals, noise and wet-coil exposure within the scored window."""
    noise_s = wet_s = 0.0
    for z in ctx.zones:
        steps = candidate.schedules[z.zone_id]
        active = sum(t1 - t0 for t0, t1, a in _spans(steps, window_s) if a.mode is not ZoneMode.OFF)
        if z.occupied is not False:
            noise_s += active * z.n_rooms
        wet_s += _wet_coil_s(ctx, z, steps, window_s) * z.n_rooms
    return ScheduleCosts(
        starts=_plant_starts(ctx, candidate, window_s),
        direction_changes=_direction_changes(ctx, candidate, window_s),
        noise_min=noise_s / 60.0,
        wet_coil_min=wet_s / 60.0,
    )


def _room_summary(z: ZoneContext, outcomes: Sequence[RoomOutcome], direction: str) -> RoomSummary:
    totals = tuple(o.total_kh for o in outcomes)
    low = min(outcomes, key=lambda o: o.low_c)
    high = max(outcomes, key=lambda o: o.high_c)
    return RoomSummary(
        zone_id=z.zone_id,
        discomfort_kh=sum(totals) / len(totals),
        worst_kh=max(totals),
        scenario_kh=totals,
        rail_kh=max(o.rail_kh for o in outcomes),
        peak_k=max(o.peak_k for o in outcomes),
        low_c=low.low_c,
        low_s=low.low_s,
        high_c=high.high_c,
        high_s=high.high_s,
        unmet_kh=sum(unmet_kh(o, direction) for o in outcomes) / len(outcomes),
        overshoot_kh=sum(overshoot_kh(o, direction) for o in outcomes) / len(outcomes),
        weight=z.weight,
        occupied=z.occupied,
    )


def score_candidate(
    ctx: PlanningContext, candidate: Candidate, rollouts: Sequence[Rollout]
) -> PlanScore:
    """Per-room K.h, rails, energy and schedule costs across common scenarios."""
    if not rollouts:
        raise ValueError("at least one scenario rollout is required")
    zones = sorted(ctx.zones, key=lambda z: z.zone_id)
    outcomes = {
        z.zone_id: [
            score_room_path(r.paths[z.zone_id], z.bands, ctx.rails, terminal_s=TERMINAL_RISK_S)
            for r in rollouts
        ]
        for z in zones
    }
    costs = schedule_costs(ctx, candidate, rollouts[0].paths[zones[0].zone_id].times_s[-1])
    return PlanScore.from_rooms(
        rooms={z.zone_id: _room_summary(z, outcomes[z.zone_id], ctx.direction) for z in zones},
        rails_kh=[sum(outcomes[z.zone_id][i].rail_kh for z in zones) for i in range(len(rollouts))],
        energy_wh=[r.energy_wh for r in rollouts],
        starts=costs.starts,
        direction_changes=costs.direction_changes,
        noise_min=costs.noise_min,
        wet_coil_min=costs.wet_coil_min,
    )


def helper_zones(ctx: PlanningContext, candidate: Candidate) -> tuple[str, ...]:
    """Non-demand zones the candidate operates beyond their own release."""
    return tuple(
        z.zone_id
        for z in ctx.zones
        if not z.demand
        and candidate.options[z.zone_id] != released_option(z)
        and any(s.action.mode is not ZoneMode.OFF for s in candidate.schedules[z.zone_id])
    )


# ---------------------------------------------------------------------------
# Bounded search (plan §7, §10): screen on the nominal scenario, refine by
# coordinate descent, validate finalists on every scenario, rank.
# ---------------------------------------------------------------------------

FINALISTS = 12
SEARCH_PASSES = 2
MAX_POOL = 2 * MAX_CANDIDATES


@dataclass(frozen=True)
class PlanningBudget:
    """Wall-time and rollout bounds for one plan (clock injectable for tests)."""

    deadline_s: float = 2.0
    max_rollouts: int = 600
    clock: Callable[[], float] = time.monotonic


class Fallback(StrEnum):
    """Why the conservative baseline was returned without a validated ranking."""

    NO_FEASIBLE = "no_feasible"
    BUDGET = "budget"


@dataclass(frozen=True)
class PlanStats:
    enumerated: int
    screened: int  # candidates with a nominal rollout
    validated: int  # candidates with every scenario
    rollouts: int
    passes: int
    duration_s: float
    truncated: bool


class _Session:
    """Rollout cache and budget meter local to one ``plan`` call."""

    def __init__(
        self,
        ctx: PlanningContext,
        forecaster: Forecaster,
        grid_s: tuple[float, ...],
        budget: PlanningBudget,
    ) -> None:
        self.ctx = ctx
        self.forecaster = forecaster
        self.grid_s = grid_s
        self.budget = budget
        self.scenarios = tuple(forecaster.scenarios)
        if not self.scenarios or len(set(self.scenarios)) != len(self.scenarios):
            raise ValueError("forecaster must name distinct scenarios, nominal first")
        self.started = budget.clock()
        self.rollouts = 0
        self.truncated = False
        self.done: dict[str, list[Rollout]] = {}
        self.invalid: dict[str, str] = {}

    def _spent(self) -> bool:
        elapsed = self.budget.clock() - self.started
        if self.rollouts >= self.budget.max_rollouts or elapsed >= self.budget.deadline_s:
            self.truncated = True
        return self.truncated

    def roll(self, candidate: Candidate, count: int) -> None:
        """Roll the first ``count`` scenarios (stops silently when out of budget)."""
        cid = candidate.candidate_id
        done = self.done.setdefault(cid, [])
        while len(done) < count and cid not in self.invalid and not self._spent():
            self.rollouts += 1
            scenario = self.scenarios[len(done)]
            try:
                rollout = self.forecaster.rollout(candidate, self.grid_s, scenario)
                done.append(_checked(self.ctx, rollout, self.grid_s))
            except InvalidForecast as err:
                self.invalid[cid] = err.reason
            except (ValueError, ArithmeticError):
                self.invalid[cid] = "forecast:error"

    def complete(self, candidate: Candidate, count: int | None = None) -> bool:
        want = len(self.scenarios) if count is None else count
        return len(self.done.get(candidate.candidate_id, ())) >= want

    def evaluation(self, candidate: Candidate, count: int | None = None) -> Evaluation | None:
        """Scored (or invalid) evaluation over the first ``count`` scenarios."""
        cid = candidate.candidate_id
        flags = {"is_current": candidate.is_current, "is_baseline": candidate.is_baseline}
        if cid in self.invalid:
            return Evaluation(cid, None, feasible=False, invalid_reason=self.invalid[cid], **flags)
        if not self.complete(candidate, count):
            return None
        rollouts = self.done[cid][: len(self.scenarios) if count is None else count]
        return Evaluation(cid, score_candidate(self.ctx, candidate, rollouts), **flags)


def decision_window_s(ctx: PlanningContext, pool: Sequence[Candidate]) -> float:
    """The longer of two hours or the latest commitment + likely tail + restart lock.

    Every candidate is scored on this one window (capped by ``ctx.horizon_s``)
    plus terminal risk. Past it a re-plan can act again, so open-loop drift
    there says nothing about this tick's choice.
    """
    latest = max((t for c in pool for t in c.transitions_s if t < ctx.horizon_s), default=0.0)
    window = max(GRID_MID_MIN_SPAN_S, latest + LIKELY_TAIL_S + ctx.limits.min_off_s)
    return min(ctx.horizon_s, window)


def _grid_for(ctx: PlanningContext, pool: Sequence[Candidate]) -> tuple[float, ...]:
    window = decision_window_s(ctx, pool)
    transitions = {t for c in pool for t in c.transitions_s}
    bands = {t for z in ctx.zones for t in z.bands.boundaries_s}
    return decision_grid(window, transitions | bands)


def _screen_order(evaluations: Sequence[Evaluation]) -> list[str]:
    """Nominal ranking order: chosen, comfort survivors by Wh, then the rest by comfort."""
    feasible = [e for e in evaluations if e.feasible]
    try:
        ranked = rank_evaluations(feasible)
    except NoFeasiblePlan:
        return []
    head = [ranked.chosen.candidate_id] + [
        e.candidate_id for e in ranked.survivors if e is not ranked.chosen
    ]
    rest = sorted((e for e in feasible if e.candidate_id not in head), key=_comfort_key)
    return head + [e.candidate_id for e in rest]


@dataclass(frozen=True)
class PlanResult:
    """One receding-horizon decision: apply ``first_actions`` and re-plan next tick."""

    plan_id: str
    now_ts: float
    grid_s: tuple[float, ...]
    scenarios: tuple[str, ...]
    baseline: Candidate
    chosen: Candidate  # best plan within the enabled stages
    shadow: Candidate  # best plan with full authority (diagnostic)
    ranked: RankedPlans | None
    shadow_ranked: RankedPlans | None
    candidates: Mapping[str, Candidate]
    evaluations: Mapping[str, Evaluation]  # validated on every scenario (or invalid)
    unauthorized: Mapping[str, Mapping[str, Stage]]  # candidate -> zone -> missing stage
    fallback: Fallback | None
    stats: PlanStats

    @property
    def first_actions(self) -> dict[str, ZoneAction]:
        return self.chosen.first_actions

    @property
    def deviates(self) -> bool:
        """The applied first action differs from the conservative baseline."""
        return self.chosen.first_actions != self.baseline.first_actions

    def score(self, candidate: Candidate | None = None) -> PlanScore | None:
        ev = self.evaluations.get((candidate or self.chosen).candidate_id)
        return None if ev is None else ev.score

    def binding(self, zone_id: str) -> plant.GuardResult | None:
        """Guard that delays the chosen plan's start in this zone, if any."""
        return self.chosen.blocked.get(zone_id)

    def range_if(self, zone_id: str, *, running: bool) -> tuple[float, float] | None:
        """Forecast (low, high) of the best validated plan that runs / stops the zone now."""
        pool = [
            ev
            for cid, ev in self.evaluations.items()
            if ev.feasible and self.candidates[cid].first_actions[zone_id].running == running
        ]
        if not pool:
            return None
        room = min(pool, key=_comfort_key).score.rooms[zone_id]  # type: ignore[union-attr]
        return room.low_c, room.high_c

    def diagnostics(self) -> dict:
        """Compact, JSON-safe record of the decision for traces and HA diagnostics."""
        score = self.score()
        runner = self.ranked.runner_up if self.ranked else None
        return {
            "plan_id": self.plan_id,
            "chosen": self.chosen.candidate_id,
            "family": self.chosen.family.value,
            "baseline": self.baseline.candidate_id,
            "shadow": self.shadow.candidate_id,
            "deviates": self.deviates,
            "kept_current": bool(self.ranked and self.ranked.kept_current),
            "fallback": self.fallback.value if self.fallback else None,
            "first_actions": {zid: a.as_dict() for zid, a in sorted(self.first_actions.items())},
            "binding": {zid: g.as_dict() for zid, g in sorted(self.chosen.blocked.items())},
            "rooms": {}
            if score is None
            else {
                zid: {
                    "kh": round(r.discomfort_kh, 4),
                    "worst_kh": round(r.worst_kh, 4),
                    "peak_k": round(r.peak_k, 3),
                    "low_c": round(r.low_c, 2),
                    "low_s": r.low_s,
                    "high_c": round(r.high_c, 2),
                    "high_s": r.high_s,
                }
                for zid, r in sorted(score.rooms.items())
            },
            "energy_wh": None if score is None else round(score.energy_wh, 1),
            "rejected": None
            if runner is None
            else {
                "candidate": runner.candidate_id,
                "tier": runner.tier.value,
                "deltas": {k: round(v, 4) for k, v in runner.deltas.items()},
            },
            "unauthorized": {
                zid: stage.value
                for zid, stage in self.unauthorized.get(self.shadow.candidate_id, {}).items()
            },
            "stats": {
                "enumerated": self.stats.enumerated,
                "screened": self.stats.screened,
                "validated": self.stats.validated,
                "rollouts": self.stats.rollouts,
                "passes": self.stats.passes,
                "duration_ms": round(self.stats.duration_s * 1000.0, 2),
                "truncated": self.stats.truncated,
            },
        }


def _plan_id(now_ts: float, candidate: Candidate) -> str:
    digest = hashlib.sha256(f"{now_ts:.3f}|{candidate.candidate_id}".encode()).hexdigest()
    return digest[:12]


def plan(
    ctx: PlanningContext,
    forecaster: Forecaster,
    *,
    budget: PlanningBudget | None = None,
) -> PlanResult:
    """Choose this tick's first actions by rolling legal continuations (pure).

    Order of work under the budget: the conservative candidates (baseline and
    house-wide stop) on every scenario; every single-zone deviation on the
    nominal scenario; up to ``SEARCH_PASSES - 1`` coordinate sweeps around
    the nominal best; finalists on every scenario; then each helper's own
    comfort test against its released counterpart (M5). A truncated search
    ranks only what was validated. If the baseline itself ran out of budget
    during validation, keep it without ranking.
    """
    budget = budget or PlanningBudget()
    pool = enumerate_plans(ctx)
    baseline = pool[0]
    baseline_actions = baseline.first_actions
    candidates = {c.candidate_id: c for c in pool}
    grid_s = _grid_for(ctx, pool)
    session = _Session(ctx, forecaster, grid_s, budget)

    mandatory = [c for c in pool if c.varied_zone is None]
    for cand in mandatory:
        session.roll(cand, len(session.scenarios))
    for cand in pool:
        session.roll(cand, 1)

    passes = 1
    best_id: str | None = None
    while passes < SEARCH_PASSES and not session.truncated:
        order = _screen_order(
            [e for c in candidates.values() if (e := session.evaluation(c, 1)) is not None]
        )
        if not order or order[0] == best_id:
            break
        best_id = order[0]
        fresh = [
            c
            for c in neighbours(ctx, candidates[best_id].options, baseline_actions)
            if c.candidate_id not in candidates
        ][: max(0, MAX_POOL - len(candidates))]
        passes += 1
        for cand in fresh:
            candidates[cand.candidate_id] = cand
            session.roll(cand, 1)

    order = _screen_order(
        [e for c in candidates.values() if (e := session.evaluation(c, 1)) is not None]
    )
    current = [cid for cid in order if candidates[cid].is_current][:1]
    finalists = dict.fromkeys([*(c.candidate_id for c in mandatory), *order[:FINALISTS], *current])
    for cid in finalists:
        session.roll(candidates[cid], len(session.scenarios))

    evaluations = _validated(ctx, session, candidates, finalists, baseline_actions)
    unauthorized = {
        cid: missing
        for cid in evaluations
        if (missing := missing_authority(ctx, baseline, candidates[cid]))
    }
    authorized = [ev for cid, ev in evaluations.items() if cid not in unauthorized]
    fallback: Fallback | None = None
    if baseline.candidate_id not in evaluations:
        # A missing baseline comparison is not evidence in favour of stopping.
        ranked = shadow_ranked = None
        chosen = shadow = baseline
        fallback = Fallback.BUDGET
    else:
        try:
            ranked = rank_evaluations(authorized, efficiency_authority=efficiency_authorized(ctx))
            chosen = candidates[ranked.chosen.candidate_id]
        except NoFeasiblePlan:
            ranked, chosen = None, baseline
            fallback = Fallback.NO_FEASIBLE
        try:
            shadow_ranked = rank_evaluations(
                evaluations.values(), efficiency_authority=ctx.energy_trusted
            )
            shadow = candidates[shadow_ranked.chosen.candidate_id]
        except NoFeasiblePlan:
            shadow_ranked, shadow = None, chosen

    return PlanResult(
        plan_id=_plan_id(ctx.now_ts, chosen),
        now_ts=ctx.now_ts,
        grid_s=grid_s,
        scenarios=session.scenarios,
        baseline=baseline,
        chosen=chosen,
        shadow=shadow,
        ranked=ranked,
        shadow_ranked=shadow_ranked,
        candidates=dict(candidates),
        evaluations=evaluations,
        unauthorized=unauthorized,
        fallback=fallback,
        stats=PlanStats(
            enumerated=len(candidates),
            screened=sum(1 for c in candidates.values() if session.complete(c, 1)),
            validated=sum(1 for c in candidates.values() if session.complete(c)),
            rollouts=session.rollouts,
            passes=passes,
            duration_s=budget.clock() - session.started,
            truncated=session.truncated,
        ),
    )


def _validated(
    ctx: PlanningContext,
    session: _Session,
    candidates: dict[str, Candidate],
    finalists: Iterable[str],
    baseline_actions: Mapping[str, ZoneAction],
) -> dict[str, Evaluation]:
    """Full-scenario evaluations, with each helper tested against its release (M5)."""
    evaluations: dict[str, Evaluation] = {}
    for cid in list(finalists):
        ev = session.evaluation(candidates[cid])
        if ev is not None and ev.feasible:
            ev = _helper_test(ctx, session, candidates, candidates[cid], ev, baseline_actions)
        if ev is not None:
            evaluations[cid] = ev
    for cid, reason in session.invalid.items():
        cand = candidates[cid]
        evaluations.setdefault(
            cid,
            Evaluation(
                cid,
                None,
                feasible=False,
                is_current=cand.is_current,
                is_baseline=cand.is_baseline,
                invalid_reason=reason,
            ),
        )
    return evaluations


def _helper_test(
    ctx: PlanningContext,
    session: _Session,
    candidates: dict[str, Candidate],
    candidate: Candidate,
    ev: Evaluation,
    baseline_actions: Mapping[str, ZoneAction],
) -> Evaluation | None:
    """Test own-room harm. None means a release rollout ran out of budget."""
    score = ev.score
    assert score is not None
    for zid in helper_zones(ctx, candidate):
        release = compose(
            ctx,
            {**candidate.options, zid: released_option(ctx.zone(zid))},
            varied_zone=zid,
            baseline_actions=baseline_actions,
        )
        release = candidates.setdefault(release.candidate_id, release)
        session.roll(release, len(session.scenarios))
        counterpart = session.evaluation(release)
        if counterpart is None:
            return None
        if counterpart.score is None:
            return replace(ev, feasible=False, invalid_reason=f"helper_unverified:{zid}")
        active = score.rooms[zid].scenario_kh
        released = counterpart.score.rooms[zid].scenario_kh
        if any(a - b > COMFORT_TOLERANCE_KH for a, b in zip(active, released, strict=True)):
            return replace(ev, feasible=False, invalid_reason=f"helper_harms_own_room:{zid}")
    return ev


@dataclass(frozen=True)
class Comparison:
    """Given candidates rolled on one grid and every common scenario."""

    grid_s: tuple[float, ...]
    scenarios: tuple[str, ...]
    evaluations: Mapping[str, Evaluation]  # complete or invalid; absent if out of budget
    rollouts: int
    truncated: bool

    def score(self, candidate: Candidate) -> PlanScore | None:
        ev = self.evaluations.get(candidate.candidate_id)
        return None if ev is None else ev.score


def evaluate_candidates(
    ctx: PlanningContext,
    forecaster: Forecaster,
    candidates: Sequence[Candidate],
    *,
    budget: PlanningBudget | None = None,
) -> Comparison:
    """Score candidates from different searches against each other (diagnostics).

    Plans made under different contexts (a relaxed timer, the opposite
    direction) use different grids; comparing them needs one grid and the
    same scenarios, scored in ``ctx``. Candidates are rolled in order.
    """
    unique = list({c.candidate_id: c for c in candidates}.values())
    session = _Session(ctx, forecaster, _grid_for(ctx, unique), budget or PlanningBudget())
    for cand in unique:
        session.roll(cand, len(session.scenarios))
    evaluations = {c.candidate_id: ev for c in unique if (ev := session.evaluation(c)) is not None}
    return Comparison(
        grid_s=session.grid_s,
        scenarios=session.scenarios,
        evaluations=evaluations,
        rollouts=session.rollouts,
        truncated=session.truncated,
    )


# ---------------------------------------------------------------------------
# Reversal after overshoot (plan §7 step 8): compare staying (passive
# recovery, stopping helpers, reducing drive) with a legal opposite-direction
# transition on one grid and common scenarios. Diagnostic: it returns a
# verdict and never changes the stay plan's first action.
# ---------------------------------------------------------------------------


class ReversalReason(StrEnum):
    NO_OVERSHOOT = "no_overshoot"  # no room is forecast past its far edge
    INELIGIBLE = "ineligible"  # trigger shed / not ours, or the plant never stops
    UNVERIFIED = "unverified"  # forecasts invalid or budget exhausted
    WITHIN_UNCERTAINTY = "within_uncertainty"  # gain not sustained in every scenario
    SIBLING_HARM = "sibling_harm"  # another room ends worse beyond tolerance
    JUSTIFIED = "justified"
    SEVERE_ESCAPE = "severe_escape"  # rail time falls in every scenario


@dataclass(frozen=True)
class ReversalVerdict:
    reason: ReversalReason
    trigger_zone: str | None = None
    stay: Candidate | None = None  # best staying plan on the common grid
    reverse: Candidate | None = None  # best legal opposite-direction continuation
    gain_kh: tuple[float, ...] = ()  # trigger-room K·h saved, per scenario
    sibling_harm_kh: float = 0.0  # largest sibling worsening in any scenario
    restart_s: float | None = None  # first legal opposite-direction start
    rollouts: int = 0

    @property
    def justified(self) -> bool:
        return self.reason in (ReversalReason.JUSTIFIED, ReversalReason.SEVERE_ESCAPE)

    def diagnostics(self) -> dict:
        return {
            "reason": self.reason.value,
            "justified": self.justified,
            "trigger": self.trigger_zone,
            "stay": None if self.stay is None else self.stay.candidate_id,
            "reverse": None if self.reverse is None else self.reverse.candidate_id,
            "gain_kh": [round(g, 4) for g in self.gain_kh],
            "sibling_harm_kh": round(self.sibling_harm_kh, 4),
            "restart_s": self.restart_s,
            "rollouts": self.rollouts,
        }


def overshoot_trigger(result: PlanResult) -> str | None:
    """Room the staying plan leaves furthest past its far edge (beyond tolerance)."""
    score = result.score()
    if score is None:
        return None
    worst = sorted((-room.overshoot_kh, zid) for zid, room in score.rooms.items())
    if not worst or -worst[0][0] <= COMFORT_TOLERANCE_KH:
        return None
    return worst[0][1]


def _run_out_s(steps: Sequence[ZoneStep]) -> float:
    """When this zone's last run ends (inf if it runs through the horizon)."""
    end = 0.0
    for step, nxt in zip(steps, (*steps[1:], None), strict=True):
        if step.action.running:
            end = math.inf if nxt is None else nxt.at_s
    return end


_OPPOSITE: Mapping[str, str] = {MODE_HEAT: MODE_COOL, MODE_COOL: MODE_HEAT}


def reversal_candidates(ctx: PlanningContext, trigger: str) -> list[Candidate]:
    """Legal continuations that run ``ctx.direction`` out and restart reversed.

    Every running zone runs out to its earliest legal stop (house-level plant
    minimum included); once all heads are off the trigger room starts in the
    opposite direction as soon as its own guards allow, at each start depth
    and extension. Empty when some head never stops (e.g. user-owned).
    """
    prefix = _house_stop(ctx, {})
    handoff_s = max(_run_out_s(steps) for steps in prefix.schedules.values())
    if not math.isfinite(handoff_s):
        return []
    z = ctx.zone(trigger)
    clock = z.clock
    if z.current.running:
        stopped_ts = ctx.now_ts + _run_out_s(prefix.schedules[trigger])
        clock = plant.after_transition(clock, stopped_ts, False)
    # The trigger room as it stands after the handoff, in the opposite direction.
    fresh = replace(z, current=ZoneAction.off(), baseline=ZoneAction.off(), clock=clock)
    after = replace(
        ctx, direction=_OPPOSITE[ctx.direction], previous_direction=ctx.direction, zones=(fresh,)
    )
    out: dict[str, Candidate] = {}
    for depth in _chase_depths(after, fresh):
        for ext in RUN_EXTENSIONS_S:
            option = _option(
                fresh,
                Family.REVERSAL,
                ZoneAction.condition(depth),
                start_s=handoff_s,
                extension_s=ext,
            )
            steps, blocked = _zone_steps(after, fresh, option)
            schedules = {zid: list(zone_steps) for zid, zone_steps in prefix.schedules.items()}
            schedules[trigger] = [*schedules[trigger], *(s for s in steps if s.at_s >= handoff_s)]
            final = {
                zid: _normalized(zone_steps)
                for zid, zone_steps in _enforce_plant_min_on(ctx, schedules).items()
            }
            cid = f"reverse:{after.direction}|{_schedule_id(final)}"
            out[cid] = Candidate(
                candidate_id=cid,
                family=Family.REVERSAL,
                varied_zone=trigger,
                direction=after.direction,
                schedules=final,
                options={**prefix.options, trigger: option},
                blocked={} if blocked is None else {trigger: blocked},
                handoff=Handoff(handoff_s, ctx.direction) if handoff_s > 0.0 else None,
            )
    return list(out.values())


def assess_reversal(
    ctx: PlanningContext,
    forecaster: Forecaster,
    stay: PlanResult,
    *,
    budget: PlanningBudget | None = None,
) -> ReversalVerdict:
    """Is a legal transition to the opposite direction better than staying?

    ``stay`` is this tick's plan in ``ctx``. Staying is represented by that
    plan's choice and the house-wide stop (passive recovery); both are
    re-rolled with the reversal candidates on one grid and common scenarios.
    A reversal is justified only when the trigger room gains more than the
    comfort tolerance in every scenario and no sibling worsens beyond it in
    any; a real rail breach escapes the sibling test when house rail time
    falls in every scenario.
    """
    if ctx.direction not in _OPPOSITE or stay.now_ts != ctx.now_ts:
        raise ValueError("reversal needs the conditioning context the stay plan was made in")
    trigger = overshoot_trigger(stay)
    if trigger is None:
        return ReversalVerdict(ReversalReason.NO_OVERSHOOT)
    if ctx.zone(trigger).restrictions & {Restriction.NOT_ACTUATED, Restriction.SHED}:
        return ReversalVerdict(ReversalReason.INELIGIBLE, trigger)
    reversals = reversal_candidates(ctx, trigger)
    if not reversals:
        return ReversalVerdict(ReversalReason.INELIGIBLE, trigger)
    staying = list({c.candidate_id: c for c in (stay.chosen, _house_stop(ctx, {}))}.values())
    compared = evaluate_candidates(ctx, forecaster, [*staying, *reversals], budget=budget)
    # Staying must be fully judged (a partial stay set would flatter
    # reversing); a truncated reversal set can only understate it.
    stay_evals = [compared.evaluations.get(c.candidate_id) for c in staying]
    stay_ok = [e for e in stay_evals if e is not None and e.feasible]
    rev_ok = [
        e
        for c in reversals
        if (e := compared.evaluations.get(c.candidate_id)) is not None and e.feasible
    ]
    if None in stay_evals or not stay_ok or not rev_ok:
        return ReversalVerdict(ReversalReason.UNVERIFIED, trigger, rollouts=compared.rollouts)
    kept, reversed_ = min(stay_ok, key=_comfort_key), min(rev_ok, key=_comfort_key)
    by_id = {c.candidate_id: c for c in (*staying, *reversals)}
    kept_score, rev_score = kept.score, reversed_.score
    assert kept_score is not None and rev_score is not None
    gain = tuple(
        a - b
        for a, b in zip(
            kept_score.rooms[trigger].scenario_kh,
            rev_score.rooms[trigger].scenario_kh,
            strict=True,
        )
    )
    harm = max(
        (
            b - a
            for zid, room in rev_score.rooms.items()
            if zid != trigger
            for a, b in zip(kept_score.rooms[zid].scenario_kh, room.scenario_kh, strict=True)
        ),
        default=0.0,
    )
    reverse = by_id[reversed_.candidate_id]
    restart = next(
        s.at_s
        for s in reverse.schedules[trigger]
        if s.action.running and reverse.direction_at(s.at_s) == reverse.direction
    )
    if kept_score.severe_kh > SEVERE_TOLERANCE_KH and _beats(
        reversed_, kept, "severe_kh", SEVERE_TOLERANCE_KH
    ):
        reason = ReversalReason.SEVERE_ESCAPE
    elif min(gain) <= COMFORT_TOLERANCE_KH:
        reason = ReversalReason.WITHIN_UNCERTAINTY
    elif harm > COMFORT_TOLERANCE_KH:
        reason = ReversalReason.SIBLING_HARM
    else:
        reason = ReversalReason.JUSTIFIED
    return ReversalVerdict(
        reason=reason,
        trigger_zone=trigger,
        stay=by_id[kept.candidate_id],
        reverse=reverse,
        gain_kh=gain,
        sibling_harm_kh=harm,
        restart_s=restart,
        rollouts=compared.rollouts,
    )


# A reversal must stay justified for the same trigger room this long before
# the controller acts on it (plan §7 step 8: sustained, not a one-tick blip).
REVERSAL_SUSTAIN_S = 600.0


@dataclass(frozen=True)
class ReversalWatch:
    """Sustain clock for justified reversals, cleared when the trigger changes.

    A severe escape is due at once: rail risk is never made to wait.
    """

    trigger_zone: str | None = None
    since_ts: float | None = None
    severe: bool = False

    def update(self, verdict: ReversalVerdict, now_ts: float) -> ReversalWatch:
        if not verdict.justified:
            return ReversalWatch()
        severe = verdict.reason is ReversalReason.SEVERE_ESCAPE
        if verdict.trigger_zone == self.trigger_zone and self.since_ts is not None:
            return replace(self, severe=severe)
        return ReversalWatch(verdict.trigger_zone, now_ts, severe)

    def due(self, now_ts: float) -> bool:
        if self.since_ts is None:
            return False
        return self.severe or now_ts - self.since_ts >= REVERSAL_SUSTAIN_S

    def to_dict(self) -> dict:
        return {"trigger": self.trigger_zone, "since_ts": self.since_ts, "severe": self.severe}

    @classmethod
    def from_dict(cls, data: object) -> ReversalWatch:
        """Restore a valid watch; anything else restarts the sustain clock."""
        if not isinstance(data, Mapping):
            return cls()
        trigger, since = data.get("trigger"), data.get("since_ts")
        valid = (
            isinstance(trigger, str)
            and isinstance(since, int | float)
            and not isinstance(since, bool)
            and math.isfinite(since)
        )
        if not valid:
            return cls()
        return cls(trigger, float(since), bool(data.get("severe", False)))


# ---------------------------------------------------------------------------
# The coupled model as the planner's forecaster (plan §4: one public
# interface; the planner never re-implements physics).
# ---------------------------------------------------------------------------

# Joint draws every candidate is rolled through: shared weather and state
# error, then delivery error, so a candidate cannot win on luck in one draw.
PLANNING_SCENARIOS: tuple[str, ...] = (
    "nominal",
    "warm",
    "cool",
    "weak_delivery",
    "strong_delivery",
)


def to_action_plan(candidate: Candidate) -> model.ActionPlan:
    """The candidate's legal schedule as the model's timed action plan."""
    runs = any(s.action.running for steps in candidate.schedules.values() for s in steps)
    initial = {zid: steps[0].action for zid, steps in candidate.schedules.items()}
    plan = model.ActionPlan.start(
        Direction(candidate.direction_at(0.0)) if runs else None,
        initial,
        label=candidate.family.value,
    )
    handoff_s = None if candidate.handoff is None else candidate.handoff.at_s
    for t in candidate.transitions_s:
        changed = {
            zid: step.action
            for zid, steps in candidate.schedules.items()
            for step in steps
            if step.at_s == t
        }
        if t == handoff_s:
            plan = plan.then(t, changed, direction=Direction(candidate.direction))
        else:
            plan = plan.then(t, changed)
    return plan


@dataclass(frozen=True)
class ModelForecaster:
    """``Forecaster`` over ``model.forecast`` from one read-only snapshot."""

    snapshot: model.ModelSnapshot
    inputs: model.FutureInputs
    scenarios: tuple[str, ...] = PLANNING_SCENARIOS

    def rollout(self, candidate: Candidate, grid_s: tuple[float, ...], scenario: str) -> Rollout:
        trajectory = model.forecast(
            self.snapshot,
            self.inputs,
            to_action_plan(candidate),
            grid_s,
            uncertainty=False,
            scenario=scenario,
        )
        if not trajectory.valid:
            invalid = [r for r in trajectory.reasons if r.startswith(("invalid", "energy"))]
            raise InvalidForecast(f"forecast:{','.join(invalid) or 'invalid'}")
        return Rollout(
            paths={
                zid: RoomPath(trajectory.grid_s, zone.temp_c)
                for zid, zone in trajectory.zones.items()
            },
            energy_wh=trajectory.electrical_wh[-1],
        )


def _no_equilibrium(_zone_id: str, _direction: str) -> float | None:
    return None


@dataclass(frozen=True)
class PlanningInputs:
    """What the adapter supplies to plan one 60 s sample (read-only).

    ``approved`` contains all capabilities in Automatic and none in Shadow.
    Per-zone scored evidence (``zone_gates``) may only narrow it.
    ``withheld`` names adapter faults that withdraw every stage this sample:
    the plan is still made and recorded, with the authority of shadow.
    """

    forecaster: Forecaster
    evidence: EvidenceSource
    approved: frozenset[Stage]
    withheld: tuple[str, ...] = ()
    equilibrium: Callable[[str, str], float | None] = _no_equilibrium
    budget: PlanningBudget = field(default_factory=PlanningBudget)

    @classmethod
    def from_model(
        cls,
        snapshot: model.ModelSnapshot,
        inputs: model.FutureInputs,
        evidence: EvidenceSource,
        approved: frozenset[Stage],
        withheld: tuple[str, ...] = (),
    ) -> PlanningInputs:
        return cls(
            ModelForecaster(snapshot, inputs),
            evidence,
            approved,
            withheld,
            equilibrium=lambda zone_id, direction: model_equilibrium_depth_k(
                snapshot, inputs, zone_id, direction
            ),
        )

    def stages(
        self, zone_id: str, direction: str, *, half_band_k: float, now_ts: float
    ) -> tuple[dict[Stage, GateResult], frozenset[Stage]]:
        """(evidence gates, enabled stages) for one zone in ``direction``."""
        gates = zone_gates(
            self.evidence, zone_id, direction, half_band_k=half_band_k, now_ts=now_ts
        )
        approved = frozenset() if self.withheld else self.approved
        return gates, enabled_stages(approved, gates)


@dataclass(frozen=True)
class PlanReview:
    """One sample's plan, kept for diagnostics and advice; never re-dispatched."""

    context: PlanningContext
    result: PlanResult
    forecaster: Forecaster
    gates: Mapping[str, Mapping[Stage, GateResult]]
    approved: frozenset[Stage]
    withheld: tuple[str, ...] = ()

    @property
    def run_changes(self) -> dict[str, bool]:
        """Zones whose chosen first action runs or stops unlike the baseline.

        This is what the controller commits; signed depth stays with its own
        continuum (``HeadDepth``), so a depth-only deviation is advisory.
        """
        base = self.result.baseline.first_actions
        return {
            zid: action.running
            for zid, action in self.result.first_actions.items()
            if action.running != base[zid].running
        }

    def _missing(self, zid: str, stage: Stage) -> list[str]:
        return [r.value for r in self.gates[zid][stage].reasons] or ["prerequisite"]

    def readiness(self) -> dict:
        """Report earned capabilities independently of approval and transient faults."""
        zones = {}
        earned = 0
        for z in self.context.zones:
            zid = z.zone_id
            ready = enabled_stages(Stage, self.gates[zid])
            earned += len(ready)
            zones[zid] = {
                "ready": [s.value for s in Stage if s in ready],
                "enabled": [s.value for s in Stage if s in z.stages],
                "missing": {s.value: self._missing(zid, s) for s in Stage if s not in ready},
            }
        state = "learning"
        if not zones:
            state = "paused"
        elif earned == len(zones) * len(Stage):
            state = "ready"
        elif earned:
            state = "partial"
        return {
            "state": state,
            "direction": self.context.direction,
            "withheld": list(self.withheld),
            "zones": zones,
        }

    def withdrawn(self) -> dict[str, dict[str, list[str]]]:
        """Approved stages each zone lost this sample, with the reasons."""
        return {
            z.zone_id: {
                stage.value: list(self.withheld) or self._missing(z.zone_id, stage)
                for stage in sorted(self.approved - z.stages)
            }
            for z in self.context.zones
            if self.approved - z.stages
        }

    def diagnostics(self) -> dict:
        return {
            **self.result.diagnostics(),
            "approved": sorted(stage.value for stage in self.approved),
            "committed": self.run_changes,
            "withdrawn": self.withdrawn(),
        }


# Largest mismatch (K/h) between required and attainable delivery that still
# counts as balancing; the rollout then verifies the whole trajectory.
EQUILIBRIUM_TOLERANCE_K_H = 0.25


def equilibrium_depth_k(
    options: Iterable[DepthOption], required_k_h: float, direction: str
) -> float | None:
    """Attainable depth whose expected delivery balances the passive load.

    ``required_k_h`` is signed (positive = heating needed). None when the
    load points the other way, or no unsaturated option comes close. Equal
    mismatches prefer the gentler (more positive) depth in either direction.
    """
    if required_k_h * Direction(direction).sign <= 0.0:
        return None
    # The final heating step requires observed excess, even if its predicted load fits.
    usable = [o for o in options if not o.saturated and o.depth_k <= PARK_MARGIN_MAX_K]
    if not usable:
        return None
    best = min(usable, key=lambda o: (abs(o.expected_k_h - required_k_h), -o.depth_k))
    if abs(best.expected_k_h - required_k_h) > EQUILIBRIUM_TOLERANCE_K_H:
        return None
    return best.depth_k


def model_equilibrium_depth_k(
    snapshot: model.ModelSnapshot,
    inputs: model.FutureInputs,
    zone_id: str,
    direction: str,
) -> float | None:
    """``ZoneContext.equilibrium_depth_k`` from the model's coupled state."""
    required = model.required_delivery_k_h(snapshot, inputs, zone_id)
    limits = inputs.limits.get(zone_id)
    return equilibrium_depth_k(
        snapshot.attainable(zone_id, Direction(direction), limits), required, direction
    )
