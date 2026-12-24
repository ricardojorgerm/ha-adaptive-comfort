"""Power pipeline: acquisition, qualified electrical evidence, baseline, shedding.

The house only has a meter-side (grid) power sensor. The AC draw is
inferred by combining a time-of-day baseline (learned while all heads
are off) with robust step deltas measured when heads switch. An optional
battery sensor is signed: discharge adds to house load (AC on battery
stays visible); charge subtracts (charging is not AC). Do not also list
the battery entity as a known load — that double-subtracts.

Compression has one definition (``above_compression_floor``) and one
debounce (``ElectricalTracker``). Plant, start counting and park duty all
read the same ``ElectricalEvidence`` record; shedding keeps its own
conservative best-effort inputs and never waits on qualification.
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from enum import StrEnum
from statistics import median

from .numeric import finite_float
from .source import Observation, Quality
from .types import MODE_COOL, MODE_HEAT, STATE_COOLING, STATE_HEATING, STATE_STANDBY

BASELINE_SLOTS = 48  # 30-minute time-of-day slots
MIN_PLAUSIBLE_STEP_W = 60.0
MAX_PLAUSIBLE_STEP_W = 4000.0


OUTDOOR_BANDS = ("mild", "warm", "hot")  # below 25 °C, below 30 °C, above


def outdoor_band(t_out: float | None) -> str | None:
    """Coarse outdoor-condition band for empirical COP bookkeeping.

    Head-count and weather are confounded in practice (many heads run in hot
    afternoons, single heads at mild night), so per-band tables let the two
    effects be separated during analysis.
    """
    if t_out is None:
        return None
    if t_out < 25.0:
        return OUTDOOR_BANDS[0]
    if t_out < 30.0:
        return OUTDOOR_BANDS[1]
    return OUTDOOR_BANDS[2]


# -- load composition -------------------------------------------------------------


def battery_discharge_w(
    p_battery: float | None,
    battery_positive_discharging: bool = True,
) -> float:
    """Signed battery contribution: positive = discharging, negative = charging."""
    if p_battery is None:
        return 0.0
    return p_battery if battery_positive_discharging else -p_battery


def signed_load_w(
    p_grid: float, discharge_w: float = 0.0, known_loads: Iterable[float] = ()
) -> float:
    """Grid + battery discharge - known loads, unclamped (negative = accounting error)."""
    return p_grid + discharge_w - sum(known_loads)


# -- compression evidence -----------------------------------------------------------

COMPRESSION_FLOOR_W = 75.0  # default = fan_floor_w(1); callers pass the live floor
# A rise must hold this long to start a run; park duty samples need the same settle.
COMPRESSION_SETTLE_S = 60.0
# A run ends only after this long continuously below the floor. It is also the
# longest gap across which a run state may be carried without observation.
START_DEBOUNCE_S = 180.0
START_WINDOW_S = 24.0 * 3600.0
# Electrical samples further apart than this cannot be integrated as one segment.
MAX_SAMPLE_GAP_S = 180.0
# Battery / known-load change between samples that makes composition depend on
# meter report skew (a step lands in one meter before the other). Samples stay
# quarantined this long after the step so a late grid report cannot pass as AC.
ACCOUNTING_STEP_W = 150.0
ACCOUNTING_SETTLE_S = 60.0
# Load below the learned baseline by more than this is an accounting error.
NEGATIVE_RESIDUAL_TOL_W = 150.0
P_AC_MAX_PLAUSIBLE_W = 6000.0


def above_compression_floor(p_ac_w: float, floor_w: float) -> bool:
    """The one compression edge (inclusive), shared by plant, starts and park."""
    return p_ac_w >= floor_w


@dataclass(frozen=True)
class HeadActivity:
    """One zone's heads on this tick, shared by the electrical and COP paths."""

    zone_id: str
    n_heads: int
    action: str  # STATE_COOLING | STATE_HEATING | STATE_FAN_ONLY | STATE_STANDBY
    off_for_s: float | None = None  # seconds in standby; None while any head runs
    depth_k: float | None = None  # signed commanded depth (None when not commanded)
    parked: bool = False

    @property
    def conditioning(self) -> bool:
        return self.action in (STATE_COOLING, STATE_HEATING)

    @property
    def drawing(self) -> bool:
        """Fans (and possibly compression) draw power for these heads."""
        return self.action != STATE_STANDBY or self.parked


def drawing_heads(activities: Iterable[HeadActivity]) -> int:
    """Head count behind the fan floor: running, fan-only and parked heads."""
    return sum(a.n_heads for a in activities if a.drawing)


class EvidenceIssue(StrEnum):
    """Why a sample cannot stand as AC electrical evidence."""

    NO_GRID = "no_grid"
    GRID_STALE = "grid_stale"
    BATTERY_UNAVAILABLE = "battery_unavailable"
    KNOWN_LOAD_UNAVAILABLE = "known_load_unavailable"
    ACCOUNTING_STEP = "accounting_step"
    BASELINE_UNLEARNED = "baseline_unlearned"
    NEGATIVE_RESIDUAL = "negative_residual"
    IMPLAUSIBLE = "implausible"


# Issues that make the composed load itself untrustworthy (not just the residual).
ACCOUNTING_ISSUES = frozenset(
    {
        EvidenceIssue.NO_GRID,
        EvidenceIssue.GRID_STALE,
        EvidenceIssue.BATTERY_UNAVAILABLE,
        EvidenceIssue.KNOWN_LOAD_UNAVAILABLE,
        EvidenceIssue.ACCOUNTING_STEP,
    }
)

# A single skewed grid/plug pair can also produce a negative or oversized
# residual. Independent simultaneous faults still cancel phase continuity.
_STEP_ISSUES = frozenset(
    {EvidenceIssue.ACCOUNTING_STEP, EvidenceIssue.NEGATIVE_RESIDUAL, EvidenceIssue.IMPLAUSIBLE}
)


@dataclass(frozen=True)
class PowerSample:
    """One electrical observation, built from qualified meter readings (W)."""

    ts: float
    grid: Observation
    battery: Observation | None = None  # None = no battery configured
    battery_positive_discharging: bool = True
    known: tuple[Observation, ...] = ()  # one per configured known load
    baseline_w: float | None = None  # learned slot only, never a cross-slot median
    floor_w: float = COMPRESSION_FLOOR_W
    conditioning: bool = False  # some head reports heating or cooling
    head_modes: tuple[tuple[str | None, str | None], ...] = ()  # selection and action per head

    @property
    def discharge_w(self) -> float | None:
        """Signed battery term (+ discharge / - charge); None while unreadable."""
        if self.battery is None:
            return 0.0
        if self.battery.value is None:
            return None
        return battery_discharge_w(self.battery.value, self.battery_positive_discharging)

    @property
    def accounting(self) -> tuple[float | None, ...]:
        return (self.discharge_w, *(obs.value for obs in self.known))

    @property
    def load_w(self) -> float | None:
        """Signed composed load from every readable term; None without a grid value."""
        if self.grid.value is None:
            return None
        known = (obs.value for obs in self.known if obs.value is not None)
        return signed_load_w(self.grid.value, self.discharge_w or 0.0, known)


@dataclass(frozen=True)
class ElectricalEvidence:
    """One quality-qualified, debounced compression record (plant, starts, park)."""

    ts: float
    floor_w: float = COMPRESSION_FLOOR_W
    p_ac_w: float | None = None  # qualified AC residual; None while any issue holds
    residual_w: float | None = None  # raw signed load - learned baseline (diagnostic)
    load_w: float | None = None  # composed load (>= 0) only while accounting is clean
    issues: tuple[EvidenceIssue, ...] = ()
    # Debounced run state. None until the phase is known: a run held the
    # settle, or a stop held the debounce (after start-up or a hidden gap).
    compressing: bool | None = None
    run_since: float | None = None  # first above-floor sample of the current run
    start_observed: bool = False  # the run began after a settled stop we saw
    settled_above: bool | None = None  # this sample's side, held >= COMPRESSION_SETTLE_S
    phase_held: bool = False  # continuity only, never a wattage or duty observation

    @property
    def qualified(self) -> bool:
        return self.p_ac_w is not None

    @property
    def thermal_compression(self) -> bool | None:
        """Phase usable for temperature paths, including a bounded meter interruption."""
        return self.compressing if self.qualified or self.phase_held else None


def _accounting_stepped(before: tuple[float | None, ...], after: tuple[float | None, ...]) -> bool:
    if len(before) != len(after):
        return True
    return any(
        a is not None and b is not None and abs(a - b) >= ACCOUNTING_STEP_W
        for a, b in zip(before, after, strict=True)
    )


def qualify_sample(
    sample: PowerSample, previous: PowerSample | None
) -> tuple[float | None, tuple[EvidenceIssue, ...]]:
    """Raw signed AC residual and every reason it cannot stand as evidence.

    The grid must be a fresh report (a silent meter is dead, not steady).
    Battery and known loads only need a readable value: change-only plugs
    and an idle battery legitimately go quiet, but a step in either between
    samples depends on meter report skew.
    """
    load = sample.load_w
    if load is None:
        return None, (EvidenceIssue.NO_GRID,)
    issues: list[EvidenceIssue] = []
    if sample.grid.quality is not Quality.OK:
        issues.append(EvidenceIssue.GRID_STALE)
    if sample.discharge_w is None:
        issues.append(EvidenceIssue.BATTERY_UNAVAILABLE)
    if any(obs.value is None for obs in sample.known):
        issues.append(EvidenceIssue.KNOWN_LOAD_UNAVAILABLE)
    if previous is not None and _accounting_stepped(previous.accounting, sample.accounting):
        issues.append(EvidenceIssue.ACCOUNTING_STEP)
    if sample.baseline_w is None:
        issues.append(EvidenceIssue.BASELINE_UNLEARNED)
        return None, tuple(issues)
    residual = load - sample.baseline_w
    if residual < -NEGATIVE_RESIDUAL_TOL_W:
        issues.append(EvidenceIssue.NEGATIVE_RESIDUAL)
    elif residual > P_AC_MAX_PLAUSIBLE_W:
        issues.append(EvidenceIssue.IMPLAUSIBLE)
    return residual, tuple(issues)


class ElectricalTracker:
    """The one compression debounce, fed only by qualified evidence.

    A run starts once the qualified draw holds at/above the floor for
    ``COMPRESSION_SETTLE_S`` (backdated to its first such sample) while some
    head is conditioning, and ends after ``START_DEBOUNCE_S`` continuously
    below — inverter dips do not end it. A start counts as observed only after
    a settled stop, so a restart, a clock step or a gap that hides the phase
    never recounts a run. Unqualified samples hold the state for at most
    ``START_DEBOUNCE_S``; then it becomes unknown. An accounting step keeps
    samples unqualified for ``ACCOUNTING_SETTLE_S`` whichever meter reports
    it first.
    """

    def __init__(self) -> None:
        self._above: bool | None = None
        self._side_since = 0.0
        self._run_since: float | None = None
        self._run_observed = False
        self._armed = False
        self._last_qualified_ts: float | None = None
        self._accounting_until = 0.0
        self._previous: PowerSample | None = None
        self.latest = ElectricalEvidence(ts=0.0)
        # Cover the recent room fits even with between-tick meter callbacks.
        # A truncated window can never prove continuous fan-only operation.
        self._sides: deque[tuple[float, bool | None]] = deque(maxlen=1024)

    def observe(self, sample: PowerSample) -> ElectricalEvidence:
        """Qualify one sample and advance the debounce; a repeated timestamp is a no-op."""
        previous = self._previous
        if previous is not None and sample.ts == previous.ts:
            return self.latest
        if previous is not None and sample.ts < previous.ts:
            self._forget()
            self._accounting_until = 0.0
            previous = None
        self._previous = sample
        last = self._last_qualified_ts
        if last is not None and sample.ts - last > START_DEBOUNCE_S:
            self._forget()
        residual, issues = qualify_sample(sample, previous)
        if EvidenceIssue.ACCOUNTING_STEP in issues:
            self._accounting_until = sample.ts + ACCOUNTING_SETTLE_S
        elif sample.ts < self._accounting_until:
            issues = (*issues, EvidenceIssue.ACCOUNTING_STEP)
        p_ac = None if issues or residual is None else max(0.0, residual)
        load = None if ACCOUNTING_ISSUES.intersection(issues) else sample.load_w
        if p_ac is not None:
            above = above_compression_floor(p_ac, sample.floor_w) and sample.conditioning
            self._advance(sample.ts, above)
            self._last_qualified_ts = sample.ts
        held = sample.ts - self._side_since
        running = self._run_since is not None
        compressing = True if running else (False if self._armed else None)
        # A gap cannot confirm a tentative start or stop, even on recovery.
        if p_ac is None and self._above is not compressing:
            self._above = None
        # Only an established phase with unchanged heads may continue.
        phase_held = (
            compressing is not None
            and bool(issues)
            and (len(issues) == 1 or _STEP_ISSUES.issuperset(issues))
            and previous is not None
            and previous.conditioning == sample.conditioning
            and previous.head_modes == sample.head_modes
            and (self.latest.phase_held or self.latest.settled_above is compressing)
        )
        self.latest = ElectricalEvidence(
            ts=sample.ts,
            floor_w=sample.floor_w,
            p_ac_w=p_ac,
            residual_w=residual,
            load_w=None if load is None else max(0.0, load),
            issues=issues,
            compressing=compressing,
            phase_held=phase_held,
            run_since=self._run_since,
            start_observed=running and self._run_observed,
            settled_above=(
                self._above if p_ac is not None and held >= COMPRESSION_SETTLE_S else None
            ),
        )
        self._sides.append((sample.ts, self.latest.settled_above))
        return self.latest

    def interval_compression(self, start_ts: float, end_ts: float) -> bool | None:
        """Did any settled compression occur in this thermal fit?

        A settled above-floor sample inside (start, end] supports a cycling
        hold. Only uninterrupted, settled below-floor evidence from at or
        before ``start`` through ``end`` proves fan-only. A gap, an unsettled
        edge, a held (unqualified) sample or a truncated history is unknown.
        """
        if end_ts <= start_ts:
            return None
        later = end_ts
        fan_only = True
        for ts, above in reversed(self._sides):
            if ts > end_ts:
                continue
            if ts > start_ts and above is True:
                return True
            if above is not False or later - ts > MAX_SAMPLE_GAP_S:
                fan_only = False
            if ts <= start_ts:
                return False if fan_only else None
            later = ts
        return None

    def _advance(self, ts: float, above: bool) -> None:
        if above != self._above:
            self._above, self._side_since = above, ts
        held = ts - self._side_since
        if above and self._run_since is None and held >= COMPRESSION_SETTLE_S:
            self._run_since, self._run_observed, self._armed = self._side_since, self._armed, False
        elif not above and held >= START_DEBOUNCE_S:
            self._run_since, self._armed = None, True

    def _forget(self) -> None:
        """Forget a hidden phase without ending a still-active meter quarantine."""
        self._above, self._run_since, self._run_observed, self._armed = None, None, False, False
        self._last_qualified_ts = None
        self._sides.clear()

    def to_dict(self) -> dict:
        return {
            "above": self._above,
            "side_since": self._side_since,
            "run_since": self._run_since,
            "run_observed": self._run_observed,
            "armed": self._armed,
            "last_qualified_ts": self._last_qualified_ts,
        }

    @classmethod
    def from_dict(cls, data: Mapping) -> ElectricalTracker:
        """Restore the edge state; anything inconsistent restores as unknown."""
        tracker = cls()
        above = data.get("above")
        side_since = finite_float(data.get("side_since"))
        last = finite_float(data.get("last_qualified_ts"))
        run_since = finite_float(data.get("run_since"))
        if not isinstance(above, bool) or side_since is None or last is None:
            return tracker
        if side_since > last or (run_since is not None and run_since > last):
            return tracker
        tracker._above, tracker._side_since, tracker._last_qualified_ts = above, side_since, last
        tracker._run_since = run_since
        tracker._run_observed = run_since is not None and data.get("run_observed") is True
        tracker._armed = data.get("armed") is True
        return tracker


START_PEAK_SPAN_S = 900.0  # a start surges, then settles, within this time
START_PEAKS_KEPT = 8
START_PEAKS_MIN = 3


class StartCounter:
    """Compressor starts read from the shared electrical evidence (no own detector).

    A start is a run whose rising edge followed a settled stop. Events carry
    the control-state key so inner-loop (park hysteresis) restarts are
    separable from outer-loop (controller cycling) restarts.

    The peak draw of recent starts is kept too: a gentle request does not
    make a gentle start, so power headroom needs the measured one.
    """

    def __init__(self) -> None:
        self.events: list[tuple[float, str]] = []  # (run start ts, state_key)
        self.peaks: list[float] = []  # peak draw (W) of each recent start
        self._peak: tuple[float, float] | None = None  # (run start ts, W) so far

    @property
    def draw_w(self) -> float | None:
        """Second-highest recent peak: high, yet one stray appliance cannot set it."""
        return sorted(self.peaks)[-2] if len(self.peaks) >= START_PEAKS_MIN else None

    def _follow_peak(self, evidence: ElectricalEvidence) -> None:
        run = evidence.run_since if evidence.start_observed else None
        opening = run is not None and evidence.ts - run <= START_PEAK_SPAN_S
        if self._peak is not None and (not opening or self._peak[0] != run):
            self.peaks = [*self.peaks, round(self._peak[1], 1)][-START_PEAKS_KEPT:]
            self._peak = None
        if opening and evidence.p_ac_w is not None:
            self._peak = (run, max(evidence.p_ac_w, self._peak[1] if self._peak else 0.0))

    def record(self, evidence: ElectricalEvidence, state_key: str | None) -> bool:
        """Count the evidence's run once; replaying the same run is a no-op."""
        self._follow_peak(evidence)
        run = evidence.run_since
        if run is None or not (
            evidence.qualified and evidence.compressing and evidence.start_observed
        ):
            return False
        if self.events and self.events[-1][0] >= run:
            return False
        self.events.append((run, state_key or "unknown"))
        cutoff = evidence.ts - 2 * START_WINDOW_S
        self.events = [event for event in self.events if event[0] >= cutoff]
        return True

    def per_hour(self, now: float, window_s: float = START_WINDOW_S) -> float:
        n = sum(1 for ts, _ in self.events if ts >= now - window_s)
        return n / (window_s / 3600.0)

    def by_state(self, now: float, window_s: float = START_WINDOW_S) -> dict[str, int]:
        out: dict[str, int] = {}
        for ts, key in self.events:
            if ts >= now - window_s:
                out[key] = out.get(key, 0) + 1
        return out

    def to_dict(self) -> dict:
        return {"events": [[ts, key] for ts, key in self.events[-500:]], "peaks": self.peaks}

    @classmethod
    def from_dict(cls, data: Mapping) -> StartCounter:
        counter = cls()
        for item in data.get("events", []):
            pair = isinstance(item, (list, tuple)) and len(item) == 2
            ts = finite_float(item[0]) if pair else None
            if ts is not None:
                counter.events.append((ts, str(item[1])))
        counter.events.sort()
        peaks = [finite_float(w, 0.0) for w in data.get("peaks") or []]
        counter.peaks = [w for w in peaks if w is not None][-START_PEAKS_KEPT:]
        return counter


ENERGY_MERGE_MAX = "max"
ENERGY_MERGE_SUM = "sum"


class EnergyMerge:
    """House Wh from optional consumption counters. Never a 60 s wattmeter.

    ``max``: each head duplicates outdoor energy (this WF-RAC); the copies
    step at different times, so each counter's lag behind the credited total
    is kept and only progress beyond it counts. ``sum``: heads partition real
    kWh. Non-finite / negative readings are ignored. A
    downward step is an unresolved reset until the next reading: back at or
    above the pre-drop total it was a glitch (count from the old total);
    continuing from the low value confirms a new origin (count from there).
    """

    def __init__(self, mode: str = ENERGY_MERGE_MAX) -> None:
        self.mode = mode if mode in (ENERGY_MERGE_MAX, ENERGY_MERGE_SUM) else ENERGY_MERGE_MAX
        self.last_wh: dict[str, float] = {}
        self.pending_reset_wh: dict[str, float] = {}
        self.lag_wh: dict[str, float] = {}  # max mode: Wh credited not yet seen here
        self.house_wh: float = 0.0

    @property
    def unresolved_reset(self) -> bool:
        return bool(self.pending_reset_wh)

    def _advance(self, eid: str, raw: float) -> float | None:
        prev = self.last_wh.get(eid)
        if prev is None or raw >= prev:
            self.pending_reset_wh.pop(eid, None)
            self.last_wh[eid] = raw
            return None if prev is None else raw - prev
        low = self.pending_reset_wh.get(eid)
        if low is None or raw < low:
            self.pending_reset_wh[eid] = raw
            return None
        del self.pending_reset_wh[eid]
        self.last_wh[eid] = raw
        return raw - low

    def update(self, readings_wh: Mapping[str, float | None]) -> float:
        """Integrate one sample. Returns Wh added this call (0 if none)."""
        known = set(self.last_wh)
        deltas = {
            eid: delta
            for eid, raw in readings_wh.items()
            if raw is not None
            and math.isfinite(raw)
            and raw >= 0.0
            and (delta := self._advance(eid, raw)) is not None
        }
        if not deltas:
            return 0.0
        if self.mode == ENERGY_MERGE_SUM:
            delta = math.fsum(deltas.values())
        else:
            delta = max(0.0, *(d - self.lag_wh.get(eid, 0.0) for eid, d in deltas.items()))
            # A counter that first appears now is aligned with the credited total.
            for eid in known:
                lag = self.lag_wh.get(eid, 0.0) + delta - deltas.get(eid, 0.0)
                self.lag_wh[eid] = max(0.0, lag)
        self.house_wh += delta
        return delta

    def to_dict(self) -> dict:
        return {
            "mode": self.mode,
            "last_wh": dict(self.last_wh),
            "pending_reset_wh": dict(self.pending_reset_wh),
            "lag_wh": dict(self.lag_wh),
            "house_wh": self.house_wh,
        }

    @classmethod
    def from_dict(cls, data: Mapping, *, mode: str | None = None) -> EnergyMerge:
        merge = cls(mode=str(mode or data.get("mode") or ENERGY_MERGE_MAX))
        merge.house_wh = finite_float(data.get("house_wh")) or 0.0
        # A store without lags (older release) restores every counter aligned.
        for attr in ("last_wh", "pending_reset_wh", "lag_wh"):
            raw = data.get(attr)
            if not isinstance(raw, Mapping):
                continue
            store = getattr(merge, attr)
            for key, value in raw.items():
                if (wh := finite_float(value)) is not None and wh >= 0.0:
                    store[str(key)] = wh
        return merge


# Slots learned under charge-inclusive p_load (schema < 2) are not reusable:
# p_ac = clean_load - dirty_baseline -> 0 until EWMA forgets.
BASELINE_SCHEMA = 3
BASELINE_WARMUP_S = 180.0  # first profile, after the all-off dwell
BASELINE_CONFIRM_MIN_S = 20 * 3600  # another visit to the slot, including DST
BASELINE_CONFIRM_MAX_S = 14 * 86400
BASELINE_OUTLIER_W = 2 * ACCOUNTING_STEP_W


class BaselineModel:
    """Robust non-AC load per local half hour. Only quiet observations train it.

    A single appliance can add load for an entire slot. Require a second
    visit before adopting a large rise. Sustained lower readings directly
    contradict a high background and can repair it on the first visit.
    """

    def __init__(self, alpha: float = 0.1) -> None:
        self.alpha = alpha
        self.slots: list[float | None] = [None] * BASELINE_SLOTS
        self.quarantined: dict[int, float] = {}
        self._rises: dict[int, tuple[float, float]] = {}  # slot -> (report time, watts)
        self._recent: deque[float] = deque(maxlen=3)
        self._recent_slot: int | None = None
        self._recent_since = 0.0
        self._last_report: float | None = None

    @staticmethod
    def slot_for(local_hour: float) -> int:
        return int(local_hour * 2.0) % BASELINE_SLOTS

    def _isolated_high(self, idx: int, watts: float) -> bool:
        """Check both neighbours and typical daily variation, including midnight."""
        left, right = self.slots[idx - 1], self.slots[(idx + 1) % BASELINE_SLOTS]
        if left is None or right is None or watts < max(left, right) + BASELINE_OUTLIER_W:
            return False
        return self._profile_high(watts)

    def _profile_high(self, watts: float) -> bool:
        """Screen against this home's normal variation once background data exists."""
        known = [s for s in self.slots if s is not None]
        if not known:
            return False
        center = median(known)
        mad = median(abs(s - center) for s in known)
        return watts >= center + max(BASELINE_OUTLIER_W, 6 * mad)

    def update(self, local_hour: float, p_load: float, *, report_ts: float) -> None:
        """Feed distinct grid reports while every head is confirmed off."""
        watts = finite_float(p_load, 0)
        if watts is None or finite_float(report_ts, 0) is None:
            return
        if self._last_report is not None and report_ts <= self._last_report:
            return
        idx = self.slot_for(local_hour)
        if (
            idx != self._recent_slot
            or self._last_report is None
            or report_ts - self._last_report > MAX_SAMPLE_GAP_S
        ):
            self._recent.clear()
            self._recent_since = report_ts
        self._last_report, self._recent_slot = report_ts, idx
        self._recent.append(watts)
        if len(self._recent) < self._recent.maxlen:
            return
        level = median(self._recent)
        cur = self.slots[idx]
        if cur is None:
            # A new home has no reference. Wait through brief loads without
            # assuming any absolute wattage is too high for the household.
            if not any(s is not None for s in self.slots):
                if report_ts - self._recent_since < BASELINE_WARMUP_S:
                    return
                if abs(watts - level) >= ACCOUNTING_STEP_W:
                    return  # the load just changed, wait for the median to catch up
            rise = self._profile_high(level)
        else:
            rise = level - cur >= ACCOUNTING_STEP_W
        if rise:
            pending = self._rises.get(idx)
            if (
                pending is None
                or report_ts - pending[0] > BASELINE_CONFIRM_MAX_S
                or report_ts < pending[0]
                or abs(pending[1] - level) > max(ACCOUNTING_STEP_W, 0.2 * level)
            ):
                self._rises[idx] = (report_ts, level)
                return
            if report_ts - pending[0] < BASELINE_CONFIRM_MIN_S:
                return
        self._rises.pop(idx, None)
        self.quarantined.pop(idx, None)
        if cur is None or rise or cur - level >= NEGATIVE_RESIDUAL_TOL_W:
            self.slots[idx] = level
        else:
            self.slots[idx] = cur + self.alpha * (level - cur)

    def value(self, local_hour: float, *, fallback: bool = True) -> float | None:
        """Cross-slot medians are for display and shedding only."""
        idx = self.slot_for(local_hour)
        if self.slots[idx] is not None or not fallback:
            return self.slots[idx]
        known = [s for s in self.slots if s is not None]
        return median(known) if known else None

    def coverage(self) -> dict:
        """Learned half hours, indexed from local midnight, and withheld values."""
        filled = sum(1 for s in self.slots if s is not None)
        return {
            "slots_filled": filled,
            "slots_total": BASELINE_SLOTS,
            "fraction": filled / BASELINE_SLOTS,
            "quarantined_w": {str(i): w for i, w in self.quarantined.items()},
            "pending_rise_w": {str(i): w for i, (_, w) in self._rises.items()},
            "slots_w": list(self.slots),
        }

    def to_dict(self) -> dict:
        return {
            "slots": list(self.slots),
            "schema": BASELINE_SCHEMA,
            "quarantined": {str(i): w for i, w in self.quarantined.items()},
            "rises": {str(i): list(pair) for i, pair in self._rises.items()},
        }

    @classmethod
    def from_dict(cls, data: dict) -> BaselineModel:
        model = cls()
        schema = data.get("schema")
        if schema not in (2, BASELINE_SCHEMA):
            return model
        slots = data.get("slots")
        if not isinstance(slots, list) or len(slots) != BASELINE_SLOTS:
            return model
        model.slots = [finite_float(s, 0) for s in slots]
        if schema == 2:
            # Screen the original profile once. A subsequently confirmed
            # recurring load must survive future restarts.
            model.quarantined = {
                i: w
                for i, w in enumerate(model.slots)
                if w is not None and model._isolated_high(i, w)
            }
            for idx in model.quarantined:
                model.slots[idx] = None
            return model
        quarantine = data.get("quarantined")
        rises = data.get("rises")
        for i, slot in enumerate(model.slots):
            if slot is None and isinstance(quarantine, dict):
                old = finite_float(quarantine.get(str(i)), 0)
                if old is not None:
                    model.quarantined[i] = old
            pair = rises.get(str(i)) if isinstance(rises, dict) else None
            if isinstance(pair, list) and len(pair) == 2:
                ts, watts = (finite_float(v, 0) for v in pair)
                if ts is not None and watts is not None:
                    model._rises[i] = (ts, watts)
        return model


def measure_step(pre_samples: list[float], post_samples: list[float]) -> float | None:
    """Robust load step across a head on/off event (medians of both windows)."""
    if len(pre_samples) < 3 or len(post_samples) < 3:
        return None
    return median(post_samples) - median(pre_samples)


class DrawEstimator:
    """Robust per-(zone, mode) electrical-draw statistics from step events.

    Mirrored heads switch together, so a measured step is the combined
    zone draw; callers divide by the head count for per-head figures.
    """

    def __init__(self, max_events: int = 50) -> None:
        self.events: dict[str, deque[float]] = {}

    @staticmethod
    def _key(zone_id: str, mode: str) -> str:
        return f"{zone_id}|{mode}"

    def add_event(self, zone_id: str, mode: str, delta_w: float) -> bool:
        """Add one |step| observation; returns False if rejected as outlier."""
        mag = abs(delta_w)
        if not (MIN_PLAUSIBLE_STEP_W <= mag <= MAX_PLAUSIBLE_STEP_W):
            return False
        key = self._key(zone_id, mode)
        bucket = self.events.setdefault(key, deque(maxlen=50))
        if len(bucket) >= 5:
            med = median(bucket)
            mad = median([abs(x - med) for x in bucket])
            # MAD can be zero for a stable draw; keep a relative floor so
            # gross outliers (another appliance switching) are still rejected.
            threshold = max(5.0 * mad, 0.3 * med, 150.0)
            if abs(mag - med) > threshold:
                return False
        bucket.append(mag)
        return True

    def draw_w(self, zone_id: str, mode: str) -> float | None:
        bucket = self.events.get(self._key(zone_id, mode))
        if bucket:
            return median(bucket)
        # Fall back to the other mode's draw for the same zone.
        for key, other in self.events.items():
            if key.startswith(f"{zone_id}|") and other:
                return median(other)
        return None

    def to_dict(self) -> dict:
        return {"events": {k: list(v) for k, v in self.events.items()}}

    @classmethod
    def from_dict(cls, data: dict) -> DrawEstimator:
        est = cls()
        for key, values in data.get("events", {}).items():
            est.events[key] = deque([float(v) for v in values], maxlen=50)
        return est


def estimate_ac_power(
    p_load: float,
    baseline: float | None,
    p_max_plausible: float = 6000.0,
) -> float | None:
    """Continuous AC power estimate while any head is on."""
    if baseline is None:
        return None
    return min(max(0.0, p_load - baseline), p_max_plausible)


def allocate_power(
    p_ac_w: float,
    zones: list[tuple[str, float, float]],
) -> dict[str, float]:
    """Split total AC power across active zones.

    zones: (zone_id, learned_draw_w, modulation_proxy) for each active zone,
    where modulation_proxy is |T_set - T_in| clamped to a small floor so a
    zone at setpoint still gets standby share.
    """
    weights = {z: max(draw, 1.0) * max(mod, 0.2) for z, draw, mod in zones}
    total = sum(weights.values())
    if total <= 0:
        return dict.fromkeys(weights, 0.0)
    return {z: p_ac_w * w / total for z, w in weights.items()}


class IntervalEnergy:
    """Mean qualified power over one matched interval (step hold between samples).

    Each sample's watts are held over (previous sample, sample]. One
    unqualified sample or a gap over ``MAX_SAMPLE_GAP_S`` voids the interval:
    a partly unknown input must not masquerade as a lower draw.
    """

    def __init__(self) -> None:
        self._start: float | None = None
        self._last_ts: float | None = None
        self._wh = 0.0
        self._valid = True

    def restart(self, ts: float) -> None:
        self._start = self._last_ts = ts
        self._wh, self._valid = 0.0, True

    def add(self, ts: float, watts: float | None) -> None:
        """Hold ``watts`` over (previous sample, ts]; None marks it unknown."""
        last = self._last_ts
        if last is None:
            self.restart(ts)
            return
        if ts <= last:
            return
        if watts is None or ts - last > MAX_SAMPLE_GAP_S:
            self._valid = False
        else:
            self._wh += watts * (ts - last) / 3600.0
        self._last_ts = ts

    def mean_w(self) -> float | None:
        if self._start is None or self._last_ts is None or not self._valid:
            return None
        span = self._last_ts - self._start
        return self._wh * 3600.0 / span if span > 0.0 else None


# -- contracted-power shedding ------------------------------------------------

SHED_SUSTAINED_S = 30.0
SHED_CRITICAL_PCT = 0.96
SHED_PEAK_WINDOW_S = 120.0
UNKNOWN_DRAW_W = 800.0  # a head whose draw is not learned yet
KNOWN_LOAD_SPIKE_W = 800.0
DEFAULT_AC_DRAW_W = 400.0


def estimated_active_ac_draw_w(
    zone_draws: list[float | None],
    p_ac_est: float | None = None,
) -> float:
    """Conservative in-service AC draw when the meter lags or under-reports."""
    learned = sum(w for w in zone_draws if w is not None)
    if p_ac_est is not None and p_ac_est > 0:
        return max(learned, p_ac_est)
    if learned > 0:
        return learned
    if any(w is None for w in zone_draws):
        return DEFAULT_AC_DRAW_W * len(zone_draws)
    return 0.0


def contracted_demand_w(
    p_grid: float | None,
    known_loads: list[float] | None = None,
    active_ac_w: float = 0.0,
    p_grid_peak: float | None = None,
    discharge_w: float = 0.0,
) -> float | None:
    """Best-effort whole-house demand for shedding (max of meter and parts sum).

    Third term is ``max(0, known + residual_p_ac - discharge)`` so battery
    discharge does not trip the import limiter, while charging still counts
    via ``p_grid``. Do not pass ``max(learned, p_ac)`` as ``active_ac_w``.
    """
    parts: list[float] = []
    if p_grid is not None:
        parts.append(p_grid)
    if p_grid_peak is not None:
        parts.append(p_grid_peak)
    known_sum = sum(known_loads or [])
    lag = max(0.0, known_sum + active_ac_w - discharge_w)
    if lag > 0.0 or known_sum > 0.0 or active_ac_w > 0.0:
        parts.append(lag)
    return max(parts) if parts else None


def shed_needed(
    p_demand: float | None,
    limit_w: float,
    start_pct: float,
    over_since_s: float | None,
    *,
    sustained_s: float = SHED_SUSTAINED_S,
    critical_pct: float = SHED_CRITICAL_PCT,
    urgent: bool = False,
) -> bool:
    """True when contracted demand has exceeded the shed threshold long enough."""
    if p_demand is None:
        return False
    if urgent or p_demand >= critical_pct * limit_w:
        return True
    if p_demand <= start_pct * limit_w:
        return False
    return over_since_s is not None and over_since_s >= sustained_s


def restore_allowed(
    p_demand: float | None,
    limit_w: float,
    restore_pct: float,
    zone_draw_w: float | None,
    margin_w: float = 100.0,
) -> bool:
    """True when there is headroom to restore a zone with the given draw.

    ``p_demand`` is contracted demand (same quantity as shed), not raw import.
    """
    if p_demand is None:
        return False
    if p_demand >= restore_pct * limit_w:
        return False
    draw = zone_draw_w if zone_draw_w is not None else UNKNOWN_DRAW_W
    return (limit_w - p_demand) > (draw + margin_w)


# -- recent AC draw ------------------------------------------------------------------

DRAW_WINDOW_S = 2 * 3600.0
DRAW_MIN_COVERAGE = 0.5  # of the window, in qualified samples


class DrawAverage:
    """Time-weighted mean qualified AC draw over the recent window, per direction.

    Off time inside the window counts as 0 W, so the mean is what the house
    actually consumed. Only qualified evidence counts; a gap or unqualified
    sample is left out, never read as 0 W. A change of direction restarts the
    window, because a heating mean says nothing about a cooling load. Not
    persisted: after a restart the window refills.
    """

    def __init__(self, window_s: float = DRAW_WINDOW_S) -> None:
        self.window_s = window_s
        self.mode: str | None = None
        self.last_ts: float | None = None
        self.samples: deque[tuple[float, float, float]] = deque()  # (ts, dt, watts)

    def observe(self, ts: float, mode: str | None, watts: float | None) -> None:
        if mode not in (MODE_COOL, MODE_HEAT) or mode != self.mode:
            self.samples.clear()
            self.mode = mode if mode in (MODE_COOL, MODE_HEAT) else None
            self.last_ts = ts
            return
        last, self.last_ts = self.last_ts, ts
        value = finite_float(watts)
        if last is not None and value is not None and ts > last:
            self.samples.append((ts, min(ts - last, MAX_SAMPLE_GAP_S), max(value, 0.0)))
        while self.samples and self.samples[0][0] < ts - self.window_s:
            self.samples.popleft()

    def mean_w(self, mode: str) -> float | None:
        """Mean draw in ``mode``, or None until half the window is covered."""
        if mode != self.mode:
            return None
        covered = math.fsum(dt for _, dt, _ in self.samples)
        if covered < DRAW_MIN_COVERAGE * self.window_s:
            return None
        return math.fsum(dt * w for _, dt, w in self.samples) / covered
