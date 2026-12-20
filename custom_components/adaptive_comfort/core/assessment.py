"""Autonomous, read-only passive equipment assessment (plan §8, §10, §12).

``PassiveAssessment`` consumes one finalized :class:`AssessmentObservation`
per sample and returns findings. It holds no reference to any actuator,
setting, schedule or planner and has no output a device could act on: the
only effects of ``observe`` are on its own evidence.

Pipeline per sample:

1. topology fingerprint check: a change ends the open episode and expires
   only the affected evidence (energy, a zone's outcomes, coil or
   compressor metrics), archiving what was dropped;
2. :class:`EpisodeSegmenter` closes natural episodes from the shared
   electrical evidence; :class:`CounterReconciliation` and
   :class:`TelemetryAgreement` cross-check the meter;
3. each closed episode is filed in the ledger (marked ones with their
   duration and energy); steady ones join their stratum's frozen reference
   while it is forming or their weather/time region is thin, and only while
   no relevant finding is active or drifting; otherwise the rolling recent cohort;
4. channels are compared recent-vs-reference with day-block intervals, the
   evaluation is classified, and the day's candidate advances the
   persistence tracker (enter after repeated days, escalate on distinct
   channels in several rooms, recover after fresh days under the exit
   threshold; missing data marks a finding stale and never recovers it).
"""

from __future__ import annotations

import hashlib
import re
from collections import Counter
from collections.abc import Callable, Iterable, Mapping
from copy import deepcopy
from dataclasses import dataclass, field, replace
from typing import Any

from .assessment_codec import CodecError, decode, encode
from .assessment_integrity import TELEMETRY_KINDS, CounterReconciliation, TelemetryAgreement
from .assessment_match import (
    EXOGENOUS,
    ORIENTATION,
    MatchResult,
    ReferenceIndex,
    channel_change,
    channel_value,
    day_block_interval,
)
from .assessment_segment import EpisodeSegmenter
from .assessment_types import (
    AdvisoryStatus,
    AssessmentConfig,
    AssessmentObservation,
    AssessmentReport,
    AssessmentState,
    AssessmentTopology,
    AssessmentUpdate,
    Channel,
    ChannelChange,
    CopReport,
    EndReason,
    EnergyLedger,
    ExclusionTotals,
    Mark,
    Measurand,
    ReferenceSummary,
    RunEpisode,
    Verdict,
)
from .numeric import is_finite
from .response import Direction

SCHEMA = 1
_COIL_CHANNELS = (Channel.COIL, Channel.COIL_DELAY)
ZONE_CHANNELS = (Channel.THERMAL, Channel.DELIVERY_AT_DRIVE, Channel.RESPONSE, *_COIL_CHANNELS)
HOUSE_CHANNELS = (Channel.ELECTRICAL, Channel.COMPRESSOR)
_OPTIONAL_CHANNELS = (*_COIL_CHANNELS, Channel.COMPRESSOR)  # reported only when observed
_MAX_TRACKED_DAYS = 60
_ENERGY_CHANNELS = frozenset({Channel.RESPONSE, Channel.ELECTRICAL, Channel.DELIVERY_AT_DRIVE})

Key = tuple[Channel, str | None]


# --------------------------------------------------------------------------- strata


class _Stratum:
    """Reference and recent cohorts of one operating stratum."""

    def __init__(self, key: str, config: AssessmentConfig) -> None:
        self.key = key
        self.version = 0
        self.index = ReferenceIndex(config)
        self.recent: list[RunEpisode] = []
        self._null: dict[tuple[str | None, Channel], MatchResult] = {}

    @property
    def reference(self) -> Mapping[int, RunEpisode]:
        return self.index.reference

    def changed(self) -> None:
        self.version += 1
        self._null.clear()

    def null(self, zone_id: str | None, channel: Channel) -> MatchResult:
        """Reference against itself, leave-one-day-out (cached per version)."""
        key = (zone_id, channel)
        if key not in self._null:
            self._null[key] = self.index.compare(
                list(self.reference.values()), zone_id, channel, leave_day_out=True
            )
        return self._null[key]

    def episodes(self) -> Iterable[RunEpisode]:
        yield from self.reference.values()
        yield from self.recent

    def last_day(self) -> int:
        return max((ep.local_day for ep in self.episodes()), default=-(10**9))

    def summary(self) -> ReferenceSummary:
        days = sorted({ep.local_day for ep in self.reference.values()})
        return ReferenceSummary(
            stratum=self.key,
            version=self.version,
            runs=len(self.reference),
            days=len(days),
            from_day=days[0] if days else None,
            to_day=days[-1] if days else None,
            recent_runs=len(self.recent),
        )


# --------------------------------------------------------------------------- ledger


class _Ledger:
    """Whole-run totals; marked episodes keep their duration and energy."""

    def __init__(self) -> None:
        self.total = 0
        self.eligible = 0
        self.whole = [0, 0.0, 0.0]
        self.excluded: dict[Mark, list] = {}
        self.end_reasons: Counter[EndReason] = Counter()

    def add(self, ep: RunEpisode) -> None:
        duration = ep.end_ts - ep.start_ts
        energy = ep.energy.total_wh or 0.0
        self.total += 1
        self.eligible += int(ep.steady)
        self.whole = [self.whole[0] + 1, self.whole[1] + duration, self.whole[2] + energy]
        self.end_reasons[ep.end_reason] += 1
        zone_marks = {mark for outcome in ep.zones.values() for mark in outcome.marks}
        for mark in ep.marks - zone_marks:
            self._exclude(mark, ep.marked_s.get(mark, duration), ep.marked_wh.get(mark, energy))
        for mark in zone_marks:
            self._exclude(mark, duration, energy)

    def _exclude(self, mark: Mark, duration: float, energy: float) -> None:
        row = self.excluded.setdefault(mark, [0, 0.0, 0.0])
        row[0] += 1
        row[1] += duration
        row[2] += energy

    def totals(self) -> dict[Mark, ExclusionTotals]:
        return {m: ExclusionTotals(r[0], r[1], r[2]) for m, r in sorted(self.excluded.items())}

    def to_dict(self) -> dict:
        return {
            "total": self.total,
            "eligible": self.eligible,
            "whole": self.whole.copy(),
            "excluded": {m.value: r.copy() for m, r in self.excluded.items()},
            "end_reasons": {r.value: n for r, n in self.end_reasons.items()},
        }

    def restore(self, data: Mapping) -> None:
        total, eligible = data.get("total"), data.get("eligible")
        if not (_count(total) and _count(eligible) and eligible <= total):
            raise CodecError("ledger counts")
        whole = _totals_row(data.get("whole"))
        if whole[0] != total or whole[1] < 0:
            raise CodecError("ledger whole-run totals")
        excluded = {
            decode(Mark, m): _totals_row(row) for m, row in (data.get("excluded") or {}).items()
        }
        end_reasons: Counter[EndReason] = Counter()
        for reason, n in (data.get("end_reasons") or {}).items():
            if not _count(n):
                raise CodecError("end reason count")
            end_reasons[decode(EndReason, reason)] = n
        self.total, self.eligible = total, eligible
        self.whole, self.excluded, self.end_reasons = whole, excluded, end_reasons


def _count(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _totals_row(row: Any) -> list:
    if not (
        isinstance(row, list)
        and len(row) == 3
        and _count(row[0])
        and is_finite(row[1])
        and is_finite(row[2])
    ):
        raise CodecError("totals row")
    return [row[0], float(row[1]), float(row[2])]


# --------------------------------------------------------------------------- tracker


@dataclass(frozen=True, slots=True)
class _Candidate:
    """One evaluation's classification."""

    state: AssessmentState
    zones: tuple[str, ...] = ()
    channels: tuple[Channel, ...] = ()
    reasons: tuple[str, ...] = ()
    keys: frozenset[Key] = frozenset()
    onset_day: int | None = None


@dataclass(slots=True)
class _Tracker:
    """Persistence of findings across evaluated days."""

    state: AssessmentState = AssessmentState.INSUFFICIENT_EVIDENCE
    since_ts: float | None = None
    revision: int = 0
    zones: tuple[str, ...] = ()
    channels: tuple[Channel, ...] = ()
    reasons: tuple[str, ...] = ()
    keys: frozenset[Key] = frozenset()
    onset_day: int | None = None
    evidence_days: tuple[int, ...] = ()
    notified: int = 0
    pending: bool = False  # last decisive candidate was adverse: reference frozen
    days: dict[int, int] = field(default_factory=dict)  # fresh decisive day -> severity

    def advance(
        self, day: int, cand: _Candidate, ts: float, cfg: AssessmentConfig
    ) -> tuple[bool, str | None]:
        """Apply one fresh evaluation; returns (notify, history event)."""
        severity = self.state.severity
        if cand.state is AssessmentState.INSUFFICIENT_EVIDENCE:
            if severity == 0:
                self._show(cand, ts)
            return False, None  # missing data never establishes recovery
        self.days[day] = cand.state.severity
        for old in sorted(self.days)[:-_MAX_TRACKED_DAYS]:
            del self.days[old]
        self.pending = cand.state.severity > 0
        ordered = [self.days[d] for d in sorted(self.days)]
        if cand.state.severity > severity:
            window = ordered[-cfg.enter_days :]
            if len(window) == cfg.enter_days and min(window) >= cand.state.severity:
                event = "escalate" if severity else "enter"
                self._show(cand, ts, evidence=sorted(self.days)[-cfg.enter_days :])
                notify = cand.state.severity > max(self.notified, cfg.notify_min_severity - 1)
                if notify:
                    self.notified = cand.state.severity
                return notify, event
            if severity == 0:
                awaiting = f"{cand.state.value} awaiting confirmation on another day"
                self._show(_Candidate(AssessmentState.NO_DETECTED_CHANGE, reasons=(awaiting,)), ts)
            return False, None
        if cand.state.severity < severity:
            window = ordered[-cfg.recovery_days :]
            if (
                len(window) == cfg.recovery_days
                and max(window) < severity
                and max(window) == cand.state.severity
            ):
                event = "recover" if cand.state.severity == 0 else "deescalate"
                self._show(cand, ts)
                if cand.state.severity == 0:
                    self.notified = 0
                return False, event
            return False, None
        if severity:  # same level: refresh details, keep onset
            self.zones, self.channels, self.reasons = cand.zones, cand.channels, cand.reasons
            self.keys = cand.keys
            self.evidence_days = tuple(sorted({*self.evidence_days, day})[-_MAX_TRACKED_DAYS:])
        else:
            self._show(cand, ts)
        return False, None

    def _show(self, cand: _Candidate, ts: float, evidence: Iterable[int] = ()) -> None:
        if cand.state is not self.state:
            self.revision += 1
            self.since_ts = ts
            self.onset_day = cand.onset_day if cand.state.is_finding else None
            self.evidence_days = ()
        self.state = cand.state
        self.zones, self.channels, self.reasons = cand.zones, cand.channels, cand.reasons
        self.keys = cand.keys
        if cand.state.is_finding:
            self.evidence_days = tuple(sorted({*self.evidence_days, *evidence}))

    def reset(self, ts: float, reason: str) -> None:
        self.days.clear()
        self.pending = False
        if self.state is not AssessmentState.INSUFFICIENT_EVIDENCE:
            self._show(
                _Candidate(AssessmentState.INSUFFICIENT_EVIDENCE, reasons=(reason,)),
                ts,
            )
        self.notified = 0

    def to_dict(self) -> dict:
        return {
            "state": self.state.value,
            "since_ts": self.since_ts,
            "revision": self.revision,
            "zones": list(self.zones),
            "channels": [c.value for c in self.channels],
            "reasons": list(self.reasons),
            "keys": sorted([c.value, z] for c, z in self.keys),
            "onset_day": self.onset_day,
            "evidence_days": list(self.evidence_days),
            "notified": self.notified,
            "pending": self.pending,
            "days": {str(d): s for d, s in self.days.items()},
        }

    @classmethod
    def from_dict(cls, data: Mapping) -> _Tracker:
        keys = frozenset(
            (decode(Channel, c), decode(str | None, z)) for c, z in data.get("keys") or ()
        )
        days = decode(dict[int, int], data.get("days") or {})
        if any(not 0 <= s <= 3 for s in days.values()):
            raise CodecError("tracker severity")
        return cls(
            state=decode(AssessmentState, data.get("state")),
            since_ts=decode(float | None, data.get("since_ts")),
            revision=decode(int, data.get("revision", 0)),
            zones=decode(tuple[str, ...], data.get("zones") or []),
            channels=decode(tuple[Channel, ...], data.get("channels") or []),
            reasons=decode(tuple[str, ...], data.get("reasons") or []),
            keys=keys,
            onset_day=decode(int | None, data.get("onset_day")),
            evidence_days=decode(tuple[int, ...], data.get("evidence_days") or []),
            notified=decode(int, data.get("notified", 0)),
            pending=decode(bool, data.get("pending", False)),
            days=days,
        )


# --------------------------------------------------------------------------- classification


def _drifting(change: ChannelChange, cfg: AssessmentConfig) -> bool:
    """An adverse-side effect already past the exit threshold: freeze the reference."""
    if change.effect is None:
        return False
    return (
        abs(change.effect) >= cfg.exit_threshold
        and change.effect * ORIENTATION[change.channel] <= 0.0
    )


def _onset(change: ChannelChange, cfg: AssessmentConfig) -> int | None:
    """First day of the trailing run of day effects beyond the practical threshold."""
    onset = None
    for day, effect in reversed(change.day_effects):
        beyond = abs(effect) >= cfg.effect_threshold
        if ORIENTATION[change.channel] == 0:
            beyond = beyond and (change.effect or 0.0) * effect > 0
        else:
            beyond = beyond and effect * ORIENTATION[change.channel] < 0
        if not beyond:
            break
        onset = day
    return onset


_SUSPECT_REASON = {
    Channel.RESPONSE: "lower response per kWh without a room change routes to measurement review",
    Channel.DELIVERY_AT_DRIVE: "less delivery at similar drive without a room change",
    Channel.ELECTRICAL: "electrical drive shifted for an equivalent call without a room change",
    Channel.COIL: "coil proxy changed while rooms are unchanged: check probe mapping",
    Channel.COIL_DELAY: "coil response slowed while rooms are unchanged: check probe mapping",
    Channel.COMPRESSOR: "compressor drive shifted without a room change",
}


def classify(
    changes: Iterable[ChannelChange],
    integrity_issues: Iterable[str],
    held: frozenset[Key],
    cfg: AssessmentConfig,
) -> _Candidate:
    """Route channel verdicts to one advisory state (plan §8 step 6)."""
    changes = list(changes)
    issues = tuple(integrity_issues)
    by_key: dict[Key, ChannelChange] = {(c.channel, c.zone_id): c for c in changes}
    if any(k not in by_key or not by_key[k].verdict.decisive for k in held):
        return _Candidate(
            AssessmentState.INSUFFICIENT_EVIDENCE,
            reasons=("evidence behind the current finding is unavailable",),
        )
    adverse = [c for c in changes if c.verdict is Verdict.ADVERSE]
    thermal = [c for c in changes if c.channel is Channel.THERMAL]
    rooms = sorted(c.zone_id for c in adverse if c.channel is Channel.THERMAL and c.zone_id)
    if rooms:
        return _room_or_system(rooms, adverse, by_key, issues, cfg)
    suspect = [c for c in adverse if c.channel is not Channel.THERMAL]
    if suspect or issues:
        reasons = sorted({_SUSPECT_REASON[c.channel] for c in suspect}) + list(issues)
        return _Candidate(
            AssessmentState.MEASUREMENT_SUSPECT,
            zones=tuple(sorted({c.zone_id for c in suspect if c.zone_id})),
            channels=tuple(sorted({c.channel for c in suspect})),
            reasons=tuple(reasons),
            keys=frozenset((c.channel, c.zone_id) for c in suspect),
            onset_day=min((d for c in suspect if (d := _onset(c, cfg)) is not None), default=None),
        )
    if any(c.verdict.decisive for c in thermal):
        improved = sorted(c.zone_id for c in thermal if c.verdict is Verdict.IMPROVED and c.zone_id)
        reasons = (
            (f"response improved versus reference in {', '.join(improved)}",) if improved else ()
        )
        return _Candidate(AssessmentState.NO_DETECTED_CHANGE, reasons=reasons)
    reasons = sorted({r for c in thermal for r in c.reasons}) or ["no comparable eligible runs"]
    return _Candidate(AssessmentState.INSUFFICIENT_EVIDENCE, reasons=tuple(reasons))


def _room_or_system(
    rooms: list[str],
    adverse: list[ChannelChange],
    by_key: Mapping[Key, ChannelChange],
    issues: tuple[str, ...],
    cfg: AssessmentConfig,
) -> _Candidate:
    witnesses = [
        c
        for c in adverse
        if c.channel.measurand is Measurand.COMPRESSOR
        or (c.channel.measurand is Measurand.COIL and c.zone_id in rooms)
    ]
    electrical = by_key.get((Channel.ELECTRICAL, None))
    input_valid = electrical is not None and electrical.verdict.decisive and not issues
    keys = {(Channel.THERMAL, z) for z in rooms}
    reasons: list[str] = []
    if len(rooms) >= 2 and witnesses and input_valid:
        state = AssessmentState.SYSTEM_REVIEW
        keys |= {(c.channel, c.zone_id) for c in witnesses}
        reasons.append(f"weaker delivery in {len(rooms)} rooms at equivalent demand")
        reasons.append("corroborated by " + ", ".join(sorted({c.channel.value for c in witnesses})))
        lower_input = (
            electrical.verdict is Verdict.ADVERSE
            and electrical.effect is not None
            and electrical.effect < 0
        )
        reasons.append(
            "electrical input lower for the same call: possible failure to ramp"
            if lower_input
            else "electrical input sustained"
        )
    else:
        state = AssessmentState.ROOM_RESPONSE_CHANGE
        for z in rooms:
            coil = by_key.get((Channel.COIL, z))
            delay = by_key.get((Channel.COIL_DELAY, z))
            if (
                coil is not None
                and coil.verdict is Verdict.UNCHANGED
                and (delay is None or delay.verdict is not Verdict.ADVERSE)
            ):
                reasons.append(
                    f"{z}: coil response unchanged; investigate sensing, distribution, "
                    "mixing or local load"
                )
            drive = by_key.get((Channel.DELIVERY_AT_DRIVE, z))
            if drive is not None and drive.verdict is Verdict.UNCHANGED:
                reasons.append(f"{z}: delivery at similar drive unchanged; drive differs")
        if len(rooms) >= 2 and not witnesses:
            reasons.append("several rooms weaker without a distinct equipment-side channel")
        elif len(rooms) >= 2 and not input_valid:
            reasons.append("equipment-side change without validated electrical input")
    reasons.extend(issues)
    onsets = [d for k in keys if (d := _onset(by_key[k], cfg)) is not None]
    return _Candidate(
        state,
        zones=tuple(rooms),
        channels=tuple(sorted({c for c, _ in keys})),
        reasons=tuple(reasons),
        keys=frozenset(keys),
        onset_day=min(onsets, default=None),
    )


# --------------------------------------------------------------------------- topology


def _digest(*parts: object) -> str:
    return hashlib.sha256(repr(parts).encode()).hexdigest()[:16]


def fingerprint(topology: AssessmentTopology) -> dict:
    """Hashed identity of everything that makes stored evidence comparable."""
    return {
        "electrical": _digest(topology.electrical_source, topology.units),
        "zones": {
            z: _digest(
                t.sensor_source,
                sorted(t.heads),
                round(t.volume_m3, 3),
                t.observed_rooms,
                t.served_rooms,
                t.model_version,
            )
            for z, t in topology.zones.items()
        },
        "coil": {h: _digest(src) for h, src in topology.coil_sources.items()},
        "compressor": {k.value: _digest(src) for k, src in topology.compressor_sources.items()},
        "head_zone": {h: z for z, t in topology.zones.items() for h in t.heads},
    }


def _changed(old: Mapping, new: Mapping) -> set[str]:
    return {k for k in old.keys() | new.keys() if old.get(k) != new.get(k)}


def _support_notes(obs: AssessmentObservation) -> set[str]:
    """Reduced-support reasons, by kind only (no source identities)."""
    top = obs.topology
    notes: set[str] = set()
    if top.ambiguous_channels:
        notes.add(f"{len(top.ambiguous_channels)} ambiguous telemetry channel(s) omitted")
    for item in obs.corroboration:
        if not item.mapping_certain:
            notes.add(f"uncertain {item.kind.value} mapping omitted")
        elif item.kind in TELEMETRY_KINDS and item.physical_source_id != (
            top.compressor_sources.get(item.kind)
        ):
            notes.add(f"undesignated {item.kind.value} ignored")
    zones_of: dict[str, set[str]] = {}
    for head, src in top.coil_sources.items():
        if (zone := top.zone_of_head(head)) is not None:
            zones_of.setdefault(src, set()).add(zone)
    if any(len(zs) > 1 for zs in zones_of.values()):
        notes.add("coil probe shared across zones omitted")
    proxies = sum(1 for t in top.zones.values() if t.proxy)
    if proxies:
        notes.add(f"{proxies} zone sensor(s) stand in for unobserved rooms")
    return notes


# --------------------------------------------------------------------------- COP

BOOTSTRAP_SEED_COP = 4242


@dataclass(frozen=True, slots=True)
class _CopRow:
    """One episode's delivered and electrical energy over the same window."""

    day: int
    electrical_wh: float
    model_wh: float | None  # model delivered (+ verified latent), None if not qualified
    independent_wh: float | None  # complete air-side metering, if every room has it
    sensible_only: bool
    end_ts: float
    anchored: bool


def _cop_row(ep: RunEpisode, cfg: AssessmentConfig, rejected: Counter[str]) -> _CopRow | None:
    """Shared boundary gates first, then the model estimate's own requirements."""
    electrical = ep.energy.total_wh
    why = None
    if ep.end_reason is not EndReason.TAIL_COMPLETE:
        why = "delivery tail incomplete"
    elif not ep.energy.qualified or not is_finite(electrical) or electrical < cfg.min_energy_wh:
        why = "electrical energy unqualified or small"
    elif ep.unmapped_heads or not ep.zones or any(o.proxy for o in ep.zones.values()):
        why = "room coverage incomplete"
    elif ep.fan_only:
        why = "fan-only heads deliver unmodelled heat"
    if why or electrical is None:
        rejected[why or "electrical energy unqualified or small"] += 1
        return None
    outcomes = list(ep.zones.values())
    independent = None
    if all(o.independent_delivery_wh is not None for o in outcomes):
        total = sum(o.independent_delivery_wh or 0.0 for o in outcomes)
        if total > 0.0:
            independent = total
    model = None
    sensible_only = False
    anchored = all(o.scale_anchored for o in outcomes)
    if any(not o.eligible for o in outcomes):
        rejected["transient ambiguity in a room"] += 1
    elif any(not is_finite(o.model_delivery_wh) for o in outcomes):
        rejected["absolute scale unanchored or model delivery unavailable"] += 1
    elif not anchored and any(o.scale_anchored for o in outcomes):
        rejected["mixed delivery scales"] += 1
    elif not anchored and ep.phases.on_s <= 0.0:
        rejected["absolute scale unanchored"] += 1
    else:
        model = sum(o.model_delivery_wh or 0.0 for o in outcomes)
        if ep.direction is Direction.COOL:
            if all(o.latent_wh is not None for o in outcomes):
                model += sum(o.latent_wh or 0.0 for o in outcomes)
            else:
                sensible_only = True
        if model <= 0.0:
            rejected["no net useful modelled delivery"] += 1
            model = None
    return _CopRow(ep.local_day, electrical, model, independent, sensible_only, ep.end_ts, anchored)


def _model_wh(row: _CopRow) -> float | None:
    return row.model_wh


def _independent_wh(row: _CopRow) -> float | None:
    return row.independent_wh


def _ratio_of_sums(
    rows: Iterable[_CopRow], delivered: Callable[[_CopRow], float | None]
) -> float | None:
    """Sum of delivered over sum of electrical, over rows that carry ``delivered``."""
    pairs = [(d, r.electrical_wh) for r in rows if (d := delivered(r)) is not None]
    electrical = sum(e for _, e in pairs)
    return sum(d for d, _ in pairs) / electrical if pairs and electrical > 0.0 else None


# --------------------------------------------------------------------------- facade


class PassiveAssessment:
    """Read-only passive assessment over the finalized observation stream."""

    def __init__(self, config: AssessmentConfig | None = None) -> None:
        self.config = config or AssessmentConfig()
        cfg = self.config
        self._segmenter = EpisodeSegmenter(cfg)
        self._counter = CounterReconciliation(cfg)
        self._telemetry = TelemetryAgreement(cfg)
        self._strata: dict[str, _Stratum] = {}
        self._ledger = _Ledger()
        self._tracker = _Tracker()
        self._fingerprint: dict | None = None
        self._reference_version = 0
        self._history: list[dict] = []
        self._cop_historical: dict[Direction, tuple[float, float]] = {}
        self._cop_measured_historical: dict[Direction, tuple[float, float]] = {}
        self._cop: dict[Direction, CopReport] = {}
        self._cop_ts: float | None = None
        self._changes: tuple[ChannelChange, ...] | None = None
        self._support: set[str] = set()
        self._support_topology: AssessmentTopology | None = None
        self._last_fresh_ts: float | None = None
        self._last_ts: float | None = None
        self._latest_day: int | None = None
        self.restore_issues: tuple[str, ...] = ()

    # ------------------------------------------------------------------ stream

    def observe(self, obs: AssessmentObservation) -> AssessmentUpdate:
        """Consume one finalized sample; never produces anything a device acts on."""
        if not is_finite(obs.ts) or obs.ts == self._segmenter.last_ts:
            return AssessmentUpdate((), self.status())
        closed = self._check_topology(obs)
        closed += self._segmenter.push(obs)
        self._counter.update(obs)
        self._telemetry.update(obs)
        if obs.topology is not self._support_topology:
            self._support_topology = obs.topology
            self._support |= _support_notes(obs)
        elif obs.corroboration:
            self._support |= _support_notes(obs)
        self._last_ts = obs.ts
        return self._conclude(closed, obs.ts)

    def ingest(
        self, episodes: Iterable[RunEpisode], now_ts: float | None = None
    ) -> AssessmentUpdate:
        """File already-closed episodes, oldest first (offline replay of a record).

        Episodes are filed exactly as if the live segmenter had closed them;
        their ids must be unique for this instance.
        """
        closed = list(episodes)
        for ep in closed:
            self._segmenter.next_episode_id = max(
                self._segmenter.next_episode_id, ep.episode_id + 1
            )
        ts = now_ts if is_finite(now_ts) else max((ep.end_ts for ep in closed), default=None)
        if ts is not None:
            self._last_ts = max(self._last_ts or ts, ts)
        return self._conclude(closed, self._last_ts)

    def _conclude(self, closed: list[RunEpisode], ts: float | None) -> AssessmentUpdate:
        steady = [ep for ep in closed if self._file(ep)]
        notify = False
        if steady and ts is not None:
            latest = max(steady, key=lambda ep: (ep.local_day, ep.end_ts))
            notify = self._evaluate(ts, latest.local_day, latest.end_ts)
        return AssessmentUpdate(tuple(closed), self.status(ts), notify)

    def _file(self, ep: RunEpisode) -> bool:
        """Ledger every episode; admit steady ones to a cohort. True if admitted."""
        self._ledger.add(ep)
        if not ep.steady:
            return False
        stratum = self._strata.get(ep.stratum)
        if stratum is None:
            stratum = self._strata[ep.stratum] = _Stratum(ep.stratum, self.config)
        if self._admission_open(ep) and self._unsupported(stratum, ep):
            stratum.index.add(ep)
            self._reference_changed(stratum)
            self._thin(stratum)
        else:
            stratum.recent.append(ep)
        self._latest_day = max(self._latest_day or ep.local_day, ep.local_day)
        self._prune()
        return True

    def _admission_open(self, ep: RunEpisode) -> bool:
        """Freeze only references that could absorb the suspected decline."""
        tracker = self._tracker
        if tracker.state is AssessmentState.SYSTEM_REVIEW or self._integrity_issues():
            return False
        if any(z is None or z in ep.zones for _, z in tracker.keys):
            return False
        if not tracker.pending:
            return True
        # A pending finding has no tracker keys yet. Rebuild its scope after
        # restore from the same matched cohorts, before admitting new runs.
        if self._changes is None:
            self._changes = self._compute_changes()
        return not any(
            (c.zone_id is None or c.zone_id in ep.zones) and _drifting(c, self.config)
            for c in self._changes
        )

    def _unsupported(self, stratum: _Stratum, ep: RunEpisode) -> bool:
        """Still forming, or the episode's *exogenous* region (weather, time) is thin.

        Room temperature, starting load and depth at the start are shaped by
        how well the plant has been keeping up, so novelty there is exactly
        what a decline looks like: such episodes are compared (or counted
        unmatched), never admitted as new reference coverage.
        """
        cfg = self.config
        reference = stratum.reference.values()
        if (
            len(stratum.reference) < cfg.reference_runs
            or len({r.local_day for r in reference}) < cfg.reference_days
        ):
            return True
        return len(stratum.index.neighbours(ep, EXOGENOUS)) < cfg.admit_below_neighbors

    def _thin(self, stratum: _Stratum) -> None:
        """Bounded reference: drop the most redundant (then oldest) episode."""
        index = stratum.index
        while len(index) > self.config.max_reference:
            victim = max(
                index.reference.values(),
                key=lambda ep: (index.redundancy(ep.episode_id), -ep.local_day, -ep.episode_id),
            )
            index.remove(victim.episode_id)
            self._reference_changed(stratum)

    def _reference_changed(self, stratum: _Stratum) -> None:
        stratum.changed()
        self._reference_version += 1

    def _prune(self) -> None:
        cfg = self.config
        latest = self._latest_day
        assert latest is not None
        for stratum in self._strata.values():
            keep = [ep for ep in stratum.recent if ep.local_day > latest - cfg.recent_window_days]
            keep = keep[-cfg.max_recent :]
            kept = {ep.episode_id for ep in keep}
            for ep in stratum.recent:
                if ep.episode_id not in kept:
                    stratum.index.forget(ep.episode_id)
            stratum.recent = keep
        while len(self._strata) > cfg.max_strata:
            oldest = min(self._strata.values(), key=lambda s: (s.last_day(), s.key))
            self._archive("stratum_retired", [oldest.summary()])
            del self._strata[oldest.key]
            self._reference_version += 1

    # ------------------------------------------------------------------ evaluation

    def _integrity_issues(self) -> tuple[str, ...]:
        return tuple(i for i in (self._counter.issue(), self._telemetry.issue()) if i)

    def _compute_changes(self) -> tuple[ChannelChange, ...]:
        held = self._tracker.keys
        strata = list(self._strata.values())
        zones = sorted({z for s in strata for ep in s.recent for z in ep.zones})
        zones = sorted({*zones, *(z for _, z in held if z)})
        out: list[ChannelChange] = []
        for zone_id in zones:
            for ch in ZONE_CHANNELS:
                out.append(self._change(strata, ch, zone_id, held))
        for ch in HOUSE_CHANNELS:
            out.append(self._change(strata, ch, None, held))
        return tuple(
            c
            for c in out
            if c.channel not in _OPTIONAL_CHANNELS
            or c.verdict is not Verdict.INSUFFICIENT
            or c.recent_runs
            or (c.channel, c.zone_id) in held
            or self._observed(c.channel, c.zone_id)
        )

    def _observed(self, channel: Channel, zone_id: str | None) -> bool:
        """An optional channel is reported once its source is configured or seen."""
        cfg = self.config
        top = self._fingerprint
        if top is not None:
            if channel is Channel.COMPRESSOR and top["compressor"]:
                return True
            heads = [h for h, z in top.get("head_zone", {}).items() if z == zone_id]
            if channel in _COIL_CHANNELS and any(h in top["coil"] for h in heads):
                return True
        return any(
            channel_value(ep, zone_id, channel, cfg) is not None
            for s in self._strata.values()
            for ep in s.episodes()
        )

    def _change(
        self, strata: list[_Stratum], channel: Channel, zone_id: str | None, held: frozenset[Key]
    ) -> ChannelChange:
        recent = MatchResult()
        for s in strata:
            recent.merge(s.index.compare(s.recent, zone_id, channel))

        def null() -> MatchResult:
            out = MatchResult()
            for s in strata:
                out.merge(s.null(zone_id, channel))
            return out

        return channel_change(
            channel, zone_id, recent, null, self.config, held=(channel, zone_id) in held
        )

    def _evaluate(self, ts: float, day: int, evidence_ts: float) -> bool:
        self._changes = self._compute_changes()
        held = self._tracker.keys
        candidate = classify(self._changes, self._integrity_issues(), held, self.config)
        # A rolling comparison can remain decisive after a dropout. Confirm or
        # clear a finding only on days that contribute evidence to that finding.
        fresh = {
            (c.channel, c.zone_id)
            for c in self._changes
            if c.verdict.decisive and any(d == day for d, _ in c.day_effects)
        }
        notify = False
        required = held | candidate.keys
        if required <= fresh or (
            candidate.state is AssessmentState.NO_DETECTED_CHANGE
            and held & fresh
            and self._recovery_round(held, day)
        ):
            self._last_fresh_ts = max(self._last_fresh_ts or evidence_ts, evidence_ts)
            notify, event = self._tracker.advance(day, candidate, ts, self.config)
            if event:
                self._record(event, ts)
        drifting = any(_drifting(c, self.config) for c in self._changes)
        self._tracker.pending = drifting or candidate.state.severity > 0
        self._cop = {d: self._cop_report(d, ts) for d in Direction}
        self._cop_ts = ts
        return notify

    def _recovery_round(self, held: frozenset[Key], day: int) -> bool:
        """Each affected channel needs its own new day, not the same calendar day.

        A completed round consumes all evidence through that day. Unrelated
        calls, old comparisons and a silent room cannot advance recovery.
        """
        previous = max(self._tracker.days, default=day - self.config.recent_window_days)
        recovered = {
            (c.channel, c.zone_id)
            for c in self._changes or ()
            if c.verdict is Verdict.UNCHANGED
            and c.day_effects
            and c.day_effects[-1][0] > previous
            and (day - c.day_effects[-1][0]) * 86400 < self.config.stale_after_s
            and (
                abs(c.day_effects[-1][1]) < self.config.exit_threshold
                or c.day_effects[-1][1] * ORIENTATION[c.channel] > 0
            )
        }
        return held <= recovered

    def _record(self, event: str, ts: float, **extra: Any) -> None:
        t = self._tracker
        self._history.append(
            {
                "ts": ts,
                "event": event,
                "state": t.state.value,
                "zones": list(t.zones),
                "channels": [c.value for c in t.channels],
                "reasons": list(t.reasons),
                "onset_day": t.onset_day,
                "evidence_days": list(t.evidence_days),
                "reference_version": self._reference_version,
                **extra,
            }
        )
        del self._history[: -self.config.max_history]

    def _archive(self, event: str, summaries: list[ReferenceSummary]) -> None:
        self._record(event, self._last_ts or 0.0, references=[encode(s) for s in summaries])

    # ------------------------------------------------------------------ topology

    def _check_topology(self, obs: AssessmentObservation) -> list[RunEpisode]:
        if obs.topology is self._support_topology and self._fingerprint is not None:
            return []  # the adapter reuses one topology object until something changes
        new = fingerprint(obs.topology)
        old = self._fingerprint
        self._fingerprint = new
        if old is None or old == new:
            return []
        closed = self._segmenter.abort(EndReason.TOPOLOGY)
        self._last_ts = obs.ts
        self._invalidate(old, new)
        self._support.clear()
        self._support_topology = None
        return closed

    def _invalidate(self, old: Mapping, new: Mapping) -> None:
        energy = old["electrical"] != new["electrical"]
        zones = _changed(old["zones"], new["zones"])
        old_head_zone = old.get("head_zone", {})
        head_zone = {**old_head_zone, **new.get("head_zone", {})}
        coil_zones = {head_zone[h] for h in _changed(old["coil"], new["coil"]) if h in head_zone}
        compressor = old["compressor"] != new["compressor"]
        affected: list[str] = []
        if energy:
            affected.append("electrical")
            self._counter.reset()
        if zones:
            affected.append("zones")
        if coil_zones:
            affected.append("coil")
        if compressor:
            affected.append("compressor")
            self._telemetry.reset()
        if not affected:
            return
        retired = [s.summary() for s in self._strata.values()]

        def strip(ep: RunEpisode) -> RunEpisode:
            outcomes = {
                z: replace(o, coil_lift_k=None, coil_delay_s=None) if z in coil_zones else o
                for z, o in ep.zones.items()
                if z not in zones
            }
            return replace(
                ep,
                zones=outcomes,
                unmapped_heads=tuple(
                    h for h in ep.heads if h in ep.unmapped_heads or old_head_zone.get(h) in zones
                ),
                energy=EnergyLedger(qualified=False, on_wh=None, tail_wh=None)
                if energy
                else ep.energy,
                compressor_hz=None if compressor else ep.compressor_hz,
            )

        for key, old_stratum in list(self._strata.items()):
            fresh = _Stratum(key, self.config)
            fresh.version = old_stratum.version + 1
            for ep in old_stratum.reference.values():
                fresh.index.add(strip(ep))
            fresh.recent = [strip(ep) for ep in old_stratum.recent]
            self._strata[key] = fresh
        self._reference_version += 1
        self._changes = None
        self._cop.clear()  # current estimates rested on expired evidence; history stays
        held = self._tracker.keys
        touched = energy and self._tracker.state is AssessmentState.SYSTEM_REVIEW
        touched |= any(
            (z is not None and z in zones)
            or (energy and c in _ENERGY_CHANNELS)
            or (c in _COIL_CHANNELS and z in coil_zones)
            or (compressor and c is Channel.COMPRESSOR)
            for c, z in held
        )
        was_finding = self._tracker.state.is_finding
        reason = "evidence expired after a change of " + ", ".join(affected)
        if touched or not was_finding:
            self._tracker.reset(self._last_ts or 0.0, reason)
            self._last_fresh_ts = None
        else:
            self._tracker.days.clear()
        self._record(
            "invalidated",
            self._last_ts or 0.0,
            parts=affected,
            references=[encode(s) for s in retired],
        )

    # ------------------------------------------------------------------ COP

    def _cop_report(self, direction: Direction, now: float) -> CopReport:
        """Ratio of sums over the recent window; model estimate and measurement apart."""
        cfg = self.config
        latest = self._latest_day
        rows: list[_CopRow] = []
        rejected: Counter[str] = Counter()
        for s in self._strata.values():
            for ep in s.episodes():
                if ep.direction is not direction or latest is None:
                    continue
                if ep.local_day > latest - cfg.recent_window_days:
                    row = _cop_row(ep, cfg, rejected)
                    if row is not None:
                        rows.append(row)
        report = CopReport(direction=direction)
        metered = [r for r in rows if r.independent_wh is not None]
        measured = _ratio_of_sums(metered, _independent_wh)
        if measured is not None and self._supported(metered):
            newest = max(r.end_ts for r in metered)
            self._cop_measured_historical[direction] = (measured, newest)
            report = replace(
                report, measured=measured, measured_reason="", measured_age_s=max(0.0, now - newest)
            )
        modelled = [r for r in rows if r.model_wh is not None and r.anchored]
        reasons = [f"{n} episode(s): {why}" for why, n in sorted(rejected.items())]
        prior = False
        if not self._supported(modelled):
            # Never pool the room-volume prior with independent scale anchors.
            unanchored = [r for r in rows if r.model_wh is not None and not r.anchored]
            if unanchored:
                reasons.append("absolute scale unanchored; volume-prior diagnostic only")
                if self._supported(unanchored):
                    modelled = unanchored
                    prior = True
        if not self._supported(modelled):
            days = len({r.day for r in modelled})
            reasons.insert(
                0,
                f"qualified episodes {len(modelled)}/{cfg.recent_runs} "
                f"over {days}/{cfg.recent_days} days",
            )
            return replace(report, estimate_reasons=tuple(reasons), episodes=len(modelled))
        by_day: dict[int, list[_CopRow]] = {}
        for r in modelled:
            by_day.setdefault(r.day, []).append(r)
        days = sorted(by_day)
        estimate = _ratio_of_sums(modelled, _model_wh)
        interval = day_block_interval(
            days,
            lambda sample: _ratio_of_sums([r for d in sample for r in by_day[d]], _model_wh),
            len(days),
            cfg.interval_level,
            cfg.bootstrap_draws,
            BOOTSTRAP_SEED_COP,
        )
        newest = max(r.end_ts for r in modelled)
        if estimate is not None and not prior:
            self._cop_historical[direction] = (estimate, newest)
        return replace(
            report,
            estimate=None if prior else estimate,
            prior_scaled_estimate=estimate if prior else None,
            estimate_interval=interval,
            estimate_reasons=tuple(reasons),
            sensible_only=any(r.sensible_only for r in modelled),
            episodes=len(modelled),
            age_s=max(0.0, now - newest),
        )

    def _supported(self, rows: list[_CopRow]) -> bool:
        cfg = self.config
        return len(rows) >= cfg.recent_runs and len({r.day for r in rows}) >= cfg.recent_days

    # ------------------------------------------------------------------ outputs

    def status(self, now_ts: float | None = None) -> AdvisoryStatus:
        t = self._tracker
        now = now_ts if is_finite(now_ts) else self._last_ts
        age = (
            max(0.0, now - self._last_fresh_ts)
            if now is not None and self._last_fresh_ts is not None
            else None
        )
        stale = age is None or age > self.config.stale_after_s
        reasons = t.reasons
        if t.state is AssessmentState.INSUFFICIENT_EVIDENCE and not reasons:
            reasons = self._insufficient_reasons()
        return AdvisoryStatus(
            state=t.state,
            since_ts=t.since_ts,
            revision=t.revision,
            stale=stale,
            zones=t.zones,
            channels=t.channels,
            reasons=reasons,
            onset_day=t.onset_day,
            evidence_days=t.evidence_days,
            reference_version=self._reference_version,
            data_age_s=age,
            message=self._message(t, stale),
        )

    def _insufficient_reasons(self) -> tuple[str, ...]:
        ledger = self._ledger
        if not ledger.total:
            return ("no completed episodes yet",)
        if not ledger.eligible:
            top = sorted(ledger.excluded.items(), key=lambda kv: -kv[1][0])[:3]
            marks = ", ".join(f"{m.value} x{r[0]}" for m, r in top)
            return (f"no eligible episodes among {ledger.total}: {marks}",)
        return ("waiting for comparable runs",)

    def _message(self, t: _Tracker, stale: bool) -> str:
        rooms = ", ".join(t.zones)
        suffix = (
            " Evidence is stale; the finding cannot clear without fresh runs."
            if (stale and t.state.is_finding)
            else ""
        )
        if t.state is AssessmentState.SYSTEM_REVIEW:
            text = (
                f"Persistent unexplained loss of delivered heating or cooling in {rooms}, "
                "corroborated by an independent equipment-side signal. A professional "
                "evaluation may be worthwhile."
            )
        elif t.state is AssessmentState.ROOM_RESPONSE_CHANGE:
            text = (
                f"Room response in {rooms} is weaker than in comparable earlier runs. "
                "Possible causes include room sensing, air distribution, mixing or local loads."
            )
        elif t.state is AssessmentState.MEASUREMENT_SUSPECT:
            text = "Measurements disagree; equipment health is not assessed until they agree."
        elif t.state is AssessmentState.NO_DETECTED_CHANGE:
            text = (
                "No change detected against earlier comparable runs. A reference learned "
                "here cannot establish original health."
            )
        else:
            text = "Not enough comparable runs to assess the equipment yet."
        return text + suffix

    def report(self, now_ts: float | None = None) -> AssessmentReport:
        now = now_ts if is_finite(now_ts) else self._last_ts
        if self._changes is None and any(s.recent for s in self._strata.values()):
            self._changes = self._compute_changes()
        return AssessmentReport(
            ts=now,
            status=self.status(now),
            changes=self._changes or (),
            cop=tuple(self._present_cop(d, now) for d in Direction),
            references=tuple(s.summary() for s in self._strata.values()),
            episodes_total=self._ledger.total,
            episodes_eligible=self._ledger.eligible,
            excluded=self._ledger.totals(),
            whole_run=ExclusionTotals(*self._ledger.whole),
            end_reasons=dict(sorted(self._ledger.end_reasons.items())),
            integrity_issues=self._integrity_issues(),
            reduced_support=tuple(sorted(self._support)),
            history=tuple(self._history),
            restore_issues=self.restore_issues,
        )

    def _present_cop(self, direction: Direction, now: float | None) -> CopReport:
        report = self._cop.get(direction)
        if report is None:
            report = CopReport(direction=direction, estimate_reasons=("awaiting evaluation",))
        elapsed = (
            max(0.0, now - self._cop_ts) if now is not None and self._cop_ts is not None else 0.0
        )
        stale = self.config.stale_after_s
        age = None if report.age_s is None else report.age_s + elapsed
        if age is not None and age > stale:
            report = replace(
                report,
                estimate=None,
                prior_scaled_estimate=None,
                estimate_interval=None,
                estimate_reasons=("model COP evidence stale", *report.estimate_reasons),
            )
        if report.estimate is None and direction in self._cop_historical:
            value, ts = self._cop_historical[direction]
            report = replace(report, historical=value, historical_ts=ts)
        measured_age = None if report.measured_age_s is None else report.measured_age_s + elapsed
        if measured_age is not None and measured_age > stale:
            report = replace(report, measured=None, measured_reason="metered COP evidence stale")
        if report.measured is None and direction in self._cop_measured_historical:
            value, ts = self._cop_measured_historical[direction]
            report = replace(report, historical_measured=value, historical_measured_ts=ts)
        return replace(report, age_s=age, measured_age_s=measured_age)

    def diagnostics(self, now_ts: float | None = None, *, anonymize: bool = True) -> dict:
        """JSON-ready report; zone and head identities replaced by ordinal aliases."""
        data = encode(self.report(now_ts))
        if not anonymize:
            return data
        return _alias(data, self._identities())

    def _identities(self) -> dict[str, str]:
        zones: set[str] = set()
        heads: set[str] = set()
        for s in self._strata.values():
            for ep in s.episodes():
                zones.update(ep.zones)
                heads.update(ep.heads)
                heads.update(ep.fan_only)
        zones.update(z for z in self._tracker.zones)
        if self._fingerprint:
            zones.update(self._fingerprint["zones"])
            heads.update(self._fingerprint["head_zone"])
        aliases = {z: f"zone_{i}" for i, z in enumerate(sorted(zones), 1)}
        aliases.update({h: f"head_{i}" for i, h in enumerate(sorted(heads - zones), 1)})
        return aliases

    # ------------------------------------------------------------------ persistence

    def to_dict(self) -> dict:
        """Bounded, JSON-ready state. The open episode is never persisted."""
        return {
            "schema": SCHEMA,
            "fingerprint": deepcopy(self._fingerprint),
            "next_episode_id": self._segmenter.next_episode_id,
            "reference_version": self._reference_version,
            "strata": [
                {
                    "key": s.key,
                    "version": s.version,
                    "reference": [encode(ep) for ep in s.reference.values()],
                    "recent": [encode(ep) for ep in s.recent],
                }
                for s in self._strata.values()
            ],
            "ledger": self._ledger.to_dict(),
            "tracker": self._tracker.to_dict(),
            "counter": self._counter.to_dict(),
            "telemetry": self._telemetry.to_dict(),
            "cop_historical": {d.value: list(v) for d, v in self._cop_historical.items()},
            "cop_measured_historical": {
                d.value: list(v) for d, v in self._cop_measured_historical.items()
            },
            "history": deepcopy(self._history),
            "support": sorted(self._support),
            "last_fresh_ts": self._last_fresh_ts,
            "last_ts": self._last_ts,
            "latest_day": self._latest_day,
        }

    @classmethod
    def from_dict(
        cls, data: Mapping | None, config: AssessmentConfig | None = None
    ) -> PassiveAssessment:
        """Validate and restore; corrupt sections reset alone and are reported."""
        self = cls(config)
        if not data:
            return self
        if not isinstance(data, Mapping):
            self.restore_issues = ("assessment state must be a mapping",)
            return self
        schema = data.get("schema")
        if not isinstance(schema, int) or isinstance(schema, bool) or schema < 1:
            self.restore_issues = ("unrecognized assessment schema: state not restored",)
            return self
        if schema > SCHEMA:
            self.restore_issues = (f"future assessment schema {schema}: state not restored",)
            return self
        issues: list[str] = []
        sections = (
            ("fingerprint", self._restore_fingerprint),
            ("strata", self._restore_strata),
            ("ledger", lambda v: self._ledger.restore(v or {})),
            ("tracker", self._restore_tracker),
            ("counter", lambda v: self._counter.restore(v or {})),
            ("telemetry", lambda v: self._telemetry.restore(v or {})),
            ("cop_historical", lambda v: self._restore_cop(v, self._cop_historical)),
            (
                "cop_measured_historical",
                lambda v: self._restore_cop(v, self._cop_measured_historical),
            ),
            ("history", self._restore_history),
            ("scalars", lambda _: self._restore_scalars(data)),
        )
        for name, restore in sections:
            try:
                dropped = restore(data.get(name))
            except (CodecError, TypeError, ValueError, KeyError, AttributeError) as err:
                issues.append(f"{name} reset: {err}")
                continue
            if dropped:
                issues.append(f"{name}: {dropped} corrupt item(s) dropped")
        if data.get("fingerprint") is not None and self._fingerprint is None:
            self._strata.clear()
            self._tracker.reset(self._last_ts or 0.0, "stored evidence identity is invalid")
            self._last_fresh_ts = None
        self.restore_issues = tuple(issues)
        return self

    def _restore_fingerprint(self, value: Any) -> None:
        if value is None:
            return
        if not isinstance(value, dict) or not {"electrical", "zones", "coil", "compressor"} <= set(
            value
        ):
            raise CodecError("fingerprint shape")
        self._fingerprint = {
            "electrical": decode(str, value["electrical"]),
            **{key: decode(dict[str, str], value[key]) for key in ("zones", "coil", "compressor")},
            "head_zone": decode(dict[str, str], value.get("head_zone", {})),
        }

    def _restore_strata(self, value: Any) -> int:
        cfg = self.config
        dropped = 0
        seen: set[int] = set()
        for raw in (value or [])[: cfg.max_strata]:
            key = decode(str, raw.get("key"))
            stratum = _Stratum(key, cfg)
            stratum.version = decode(int, raw.get("version", 0))
            for bucket, limit in (("reference", cfg.max_reference), ("recent", cfg.max_recent)):
                for item in (raw.get(bucket) or [])[-limit:]:
                    try:
                        ep = decode(RunEpisode, item)
                    except CodecError:
                        dropped += 1
                        continue
                    if ep.stratum != key or ep.episode_id in seen or ep.end_ts < ep.start_ts:
                        dropped += 1
                        continue
                    seen.add(ep.episode_id)
                    if bucket == "reference":
                        stratum.index.add(ep)
                    else:
                        stratum.recent.append(ep)
            self._strata[key] = stratum
        if seen:
            self._segmenter.next_episode_id = max(self._segmenter.next_episode_id, max(seen) + 1)
        return dropped

    def _restore_tracker(self, value: Any) -> None:
        if value is not None:
            self._tracker = _Tracker.from_dict(value)

    def _restore_cop(self, value: Any, history: dict[Direction, tuple[float, float]]) -> None:
        history.update(decode(dict[Direction, tuple[float, float]], value or {}))

    def _restore_history(self, value: Any) -> int:
        items = list(value or [])[-self.config.max_history :]
        good = [h for h in items if isinstance(h, dict) and is_finite(h.get("ts"))]
        self._history = good
        return len(items) - len(good)

    def _restore_scalars(self, data: Mapping) -> None:
        self._last_fresh_ts = decode(float | None, data.get("last_fresh_ts"))
        self._last_ts = decode(float | None, data.get("last_ts"))
        self._latest_day = decode(int | None, data.get("latest_day"))
        self._reference_version = decode(int, data.get("reference_version", 0))
        nxt = decode(int, data.get("next_episode_id", 1))
        self._segmenter.next_episode_id = max(self._segmenter.next_episode_id, nxt)
        self._support = set(decode(tuple[str, ...], data.get("support") or []))


def _alias(value: Any, aliases: Mapping[str, str]) -> Any:
    if not aliases:
        return value
    pattern = re.compile(
        r"(?<![\w.])("
        + "|".join(re.escape(k) for k in sorted(aliases, key=len, reverse=True))
        + r")(?![\w.])"
    )

    def walk(v: Any) -> Any:
        if isinstance(v, str):
            return pattern.sub(lambda m: aliases[m.group(1)], v)
        if isinstance(v, dict):
            return {walk(k): walk(x) for k, x in v.items()}
        if isinstance(v, list):
            return [walk(x) for x in v]
        return v

    return walk(value)


__all__ = ["SCHEMA", "PassiveAssessment", "classify", "fingerprint"]
