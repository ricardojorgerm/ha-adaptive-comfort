"""Read-only explanation of passive learning for users.

Fit confidence stays at 0 % until a fit has been validated on held-out data,
which can take days. This module says what the learner is doing meanwhile,
how far it has got, and whether something needs the owner's attention. It
never feeds control, learning or forecast skill.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass, field
from enum import StrEnum

from .drift import TempSource
from .passive_fit import BLOCK_SAMPLES, RELIABILITY_MIN_BLOCKS, PassiveFit, PassiveUpdate
from .power import ElectricalEvidence, EvidenceIssue
from .shutdown_fit import ShutdownFit
from .tail_decay import TailReason
from .thermal_intervals import MAX_TICK_GAP_S, ShutdownReview, ThermalTick, TickResult, ZoneActivity

# A broken input must persist this long before it asks for attention.
FAULT_DWELL_S = 15 * 60
# With no accepted quiet interval for this long, the house may never go quiet.
NO_PROGRESS_S = 24 * 3600
# Consecutive failures before the owner is told.
REPEATED_FAILURES = 3
# Outcomes of the decay check, not faults: a raw interval whose leftover
# decay is still too uncertain waits for joint learning instead.
DECAY_REFUSALS = frozenset({"residual_uncertain"})


class LearningState(StrEnum):
    """What passive learning is doing this sample, most actionable first."""

    ROOM_SENSOR = "room_sensor"  # room temperature missing, stale or stuck
    ROOM_SENSOR_SETTLING = (
        "room_sensor_settling"  # reporting, not yet steady (e.g. after a restart)
    )
    OUTDOOR_SENSOR = "outdoor_sensor"
    HEAD_REPORT = "head_report"  # a head is unavailable or contradicts itself
    GRID_METER = "grid_meter"
    BATTERY_METER = "battery_meter"
    LOAD_METER = "load_meter"
    POWER_BALANCE = "power_balance"  # the meters disagree with each other
    POWER_SETTLING = "power_settling"  # waiting for a clean compressor reading
    BASELINE = "baseline"  # still learning the house load with the AC off
    AC_RUNNING = "ac_running"
    OTHER_ROOM_RUNNING = "other_room_running"  # inter-room exchange still recorded
    SETTLING = "settling"  # step response after a run; learned when its residual is fitted
    CHECKING_DECAY = "checking_decay"
    COLLECTING = "collecting"
    VALIDATING = "validating"
    LEARNED = "learned"
    POOR_FIT = "poor_fit"  # validated, but no better than "no change"
    REJECTED = "rejected"


class Attention(StrEnum):
    """A persistent condition the owner can act on."""

    INPUT = "input"  # see ``fault`` for which one
    STUCK_ROOM_SENSOR = "stuck_room_sensor"
    INTERVALS_REJECTED = "intervals_rejected"
    FITS_REJECTED = "fits_rejected"
    NO_QUIET_PERIODS = "no_quiet_periods"
    DECAY_UNCERTAIN = "decay_uncertain"
    JOINT_UNCERTAIN = "joint_uncertain"


INPUT_FAULTS = frozenset(
    {
        LearningState.ROOM_SENSOR,
        LearningState.ROOM_SENSOR_SETTLING,
        LearningState.OUTDOOR_SENSOR,
        LearningState.HEAD_REPORT,
        LearningState.GRID_METER,
        LearningState.BATTERY_METER,
        LearningState.LOAD_METER,
        LearningState.POWER_BALANCE,
        LearningState.POWER_SETTLING,
    }
)

_METER_FAULTS = (
    (frozenset({EvidenceIssue.NO_GRID, EvidenceIssue.GRID_STALE}), LearningState.GRID_METER),
    (frozenset({EvidenceIssue.BATTERY_UNAVAILABLE}), LearningState.BATTERY_METER),
    (frozenset({EvidenceIssue.KNOWN_LOAD_UNAVAILABLE}), LearningState.LOAD_METER),
    (frozenset({EvidenceIssue.ACCOUNTING_STEP}), LearningState.POWER_SETTLING),
    (frozenset({EvidenceIssue.BASELINE_UNLEARNED}), LearningState.BASELINE),
)

REPEATED_REPORT = "temp_report_repeated"
# The room sensor reports, but has not yet given enough steady readings to train on.
SETTLING_REPORT = "temp_untrusted"


def power_state(evidence: ElectricalEvidence) -> LearningState:
    """Name the root electrical cause: a missing meter before its symptoms."""
    issues = frozenset(evidence.issues)
    for causes, state in _METER_FAULTS:
        if issues & causes:
            return state
    return LearningState.POWER_BALANCE if issues else LearningState.POWER_SETTLING


def learning_state(
    tick: ThermalTick,
    result: TickResult,
    evidence: ElectricalEvidence,
    fit: PassiveFit,
    rejection: str | None,
) -> LearningState:
    problem = result.input_problem
    settling = problem == SETTLING_REPORT and tick.temp_source == TempSource.EXTERNAL
    if problem == "ambient_untrusted":
        return LearningState.OUTDOOR_SENSOR
    if (problem and not settling) or rejection == REPEATED_REPORT:
        return LearningState.ROOM_SENSOR
    if tick.unverified_zones:
        return LearningState.HEAD_REPORT
    if tick.activity is not ZoneActivity.OFF:
        return LearningState.AC_RUNNING
    if not tick.sole_active:
        return LearningState.OTHER_ROOM_RUNNING
    if settling:
        # Normal warm-up; it only becomes a fault if it outlasts FAULT_DWELL_S.
        return LearningState.ROOM_SENSOR_SETTLING
    if tick.compression_active is None:
        return power_state(evidence)
    if not result.passive_observable:
        return LearningState.SETTLING
    if rejection:
        return LearningState.REJECTED
    if result.checking_decay:
        return LearningState.CHECKING_DECAY
    if not fit.samples and fit.candidate is None:
        return LearningState.COLLECTING
    if fit.reliability.blocks < RELIABILITY_MIN_BLOCKS:
        return LearningState.VALIDATING
    _, withheld = fit.reliability.assess()
    return LearningState.POOR_FIT if withheld else LearningState.LEARNED


@dataclass
class LearningMonitor:
    """Per-zone status for this session. Progress itself is read from the persisted fit."""

    state: LearningState | None = None
    since: float | None = None
    fault: LearningState | None = None
    fault_since: float | None = None
    started: float | None = None
    last_tick: float | None = None
    last_result: str | None = None
    last_rejection: str | None = None
    rejected_at: float | None = None
    repeated_reports: int = 0
    failed_intervals: int = 0
    failed_blocks: int = 0
    unconfirmed_stops: int = 0
    shutdowns: deque[ShutdownReview] = field(default_factory=lambda: deque(maxlen=8))
    attention: Attention | None = None
    joint: ShutdownFit | None = None

    def observe(
        self,
        tick: ThermalTick,
        result: TickResult,
        evidence: ElectricalEvidence,
        fit: PassiveFit,
        updates: Sequence[PassiveUpdate] = (),
        *,
        joint: ShutdownFit | None = None,
    ) -> None:
        now = tick.ts
        if self.last_tick is None or not 0.0 <= now - self.last_tick <= MAX_TICK_GAP_S:
            self._restart(now)
        self.last_tick = now
        rejection = self._record(result, updates)
        if rejection and rejection != self.last_rejection:
            self.last_rejection, self.rejected_at = rejection, now
        state = learning_state(tick, result, evidence, fit, rejection)
        if joint and state in (LearningState.COLLECTING, LearningState.VALIDATING):
            if joint.active_for(fit):
                state = LearningState.LEARNED
            elif joint.result and joint.result.status == "validating":
                state = LearningState.VALIDATING
        if state != self.state:
            self.state, self.since = state, now
        if state not in INPUT_FAULTS:
            self.fault = self.fault_since = None
        elif state != self.fault:
            self.fault, self.fault_since = state, now
        self.review(now, fit, joint)

    def review(self, now: float, fit: PassiveFit, joint: ShutdownFit | None) -> None:
        self.joint = joint
        self.attention = self._attention(now, fit)

    def progress(self, fit: PassiveFit) -> float:
        if self.joint is None or fit.reliability.blocks >= RELIABILITY_MIN_BLOCKS:
            return fit.validation_progress
        return max(fit.validation_progress, self.joint.progress)

    def _restart(self, now: float) -> None:
        """A gap breaks continuity: counts and dwell clocks start again."""
        self.started = now
        self.fault = self.fault_since = None
        self.repeated_reports = self.failed_intervals = self.failed_blocks = 0
        self.unconfirmed_stops = 0

    def _record(self, result: TickResult, updates: Sequence[PassiveUpdate]) -> str | None:
        """Update the failure counters; return this sample's rejection, if any."""
        rejection = result.input_problem
        closed = result.closed
        if closed is not None:
            self.last_result = (
                "pending_decay_check" if closed.held else closed.reason or closed.kind.value
            )
            repeated = closed.reason == REPEATED_REPORT
            self.repeated_reports = self.repeated_reports + 1 if repeated else 0
            rejection = closed.reason if repeated else rejection
        elif result.discarded:
            self.last_result = result.discarded
        review = result.shutdown
        if review is not None:
            self.shutdowns.append(review)
            if not review.settled and not review.corrected:
                self.last_result = review.blocker
            # Count once per measured stop. Short runs, gaps and changes of
            # sensor or door regime do not establish persistent decay.
            if review.settled:
                self.unconfirmed_stops = 0
            elif review.end_reason in (
                TailReason.DECAYED,
                TailReason.SLOW_TAIL,
                TailReason.RESIDUAL,
            ):
                self.unconfirmed_stops += 1
        for update in updates:
            if update.accepted and not update.proposal_only:
                self.unconfirmed_stops = 0
            if update.accepted:
                self.failed_intervals = 0
            elif not update.proposal_only and update.reason not in DECAY_REFUSALS:
                # A withheld correction or an unsettled raw interval is expected
                # after short shutdowns; only measurement or fit failures count.
                self.failed_intervals += 1
            if update.block_closed:
                self.failed_blocks = self.failed_blocks + 1 if update.fit_rejection else 0
            rejection = update.reason or update.fit_rejection
            self.last_result = rejection or (
                "proposal_only" if update.proposal_only else "accepted"
            )
        return rejection

    def _attention(self, now: float, fit: PassiveFit) -> Attention | None:
        if self.fault_since is not None and now - self.fault_since >= FAULT_DWELL_S:
            return Attention.INPUT
        if self.repeated_reports >= REPEATED_FAILURES:
            return Attention.STUCK_ROOM_SENSOR
        if self.failed_intervals >= REPEATED_FAILURES:
            return Attention.INTERVALS_REJECTED
        if self.failed_blocks >= REPEATED_FAILURES:
            return Attention.FITS_REJECTED
        validated = fit.reliability.assess()[1] is None
        if validated or (self.joint and self.joint.active_for(fit)):
            return None
        last_progress = fit.last_accepted_ts or self.started
        # Joint learning is the path past unsettled stops, including for a raw
        # fit that was assessed and found no better than "no change".
        if self.joint and self.joint.curves:
            last_progress = max(last_progress or 0, self.joint.curves[-1].end)
            # A pending executor job is not a failed review. Settled readings
            # can still advance validation independently of a failed joint fit.
            if (
                self.joint.progress >= 1
                and self.joint.result
                and self.unconfirmed_stops >= REPEATED_FAILURES
            ):
                return Attention.JOINT_UNCERTAIN
        elif self.unconfirmed_stops >= REPEATED_FAILURES:
            return Attention.DECAY_UNCERTAIN
        if last_progress is not None and now - last_progress >= NO_PROGRESS_S:
            return Attention.NO_QUIET_PERIODS
        return None

    def diagnostics(self, fit: PassiveFit) -> dict:
        return {
            "state": self.state,
            **self.report(fit),
            "recent_shutdowns": [s.diagnostics() for s in self.shutdowns],
        }

    def report(self, fit: PassiveFit) -> dict:
        _, withheld = fit.reliability.assess()
        reason = withheld.value if withheld else None
        active = bool(self.joint and self.joint.active_for(fit))
        if active:
            reason = None
        elif self.joint and self.joint.progress >= 1 and withheld is not None:
            reason = self.joint.result.status if self.joint.result else "pending"
        quarantine = fit.quarantine
        return {
            "since": self.since,
            "attention": self.attention,
            "fault": self.fault if self.attention is Attention.INPUT else None,
            "progress_pct": round(self.progress(fit) * 100.0, 1),
            "raw_progress_pct": round(fit.validation_progress * 100.0, 1),
            "joint": self.joint.diagnostics() if self.joint else None,
            "joint_active": active,
            "intervals_in_block": fit.holdout.samples,
            "response_intervals": fit.response.stats.count,
            "response_cycles": fit.response.support.episodes,
            "response_candidate_pending": fit.response_candidate is not None,
            "response_prior_active": fit.committed_response_prior is not None,
            "intervals_per_block": BLOCK_SAMPLES,
            "learned_intervals": fit.samples,
            "validation_blocks": fit.reliability.blocks,
            "required_validation_blocks": RELIABILITY_MIN_BLOCKS,
            "confidence_withheld": reason,
            "last_accepted": fit.last_accepted_ts,
            "last_result": self.last_result,
            "last_shutdown": self.shutdowns[-1].diagnostics() if self.shutdowns else None,
            "unconfirmed_stops": self.unconfirmed_stops,
            "last_rejection": self.last_rejection,
            "last_rejection_at": self.rejected_at,
            "previous_fit_quarantined": quarantine.reason if quarantine else None,
        }
