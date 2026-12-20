"""Typed records for the passive equipment assessment (plan §8, §10, §12).

The assessment is a read-only consumer. Every record here describes something
that was *observed* or *derived from observations*; none can express a device
request, a setting, a preset, a schedule or a probe. The adapter builds one
:class:`AssessmentObservation` per finalized 60 s sample from the same stream
control uses:

* ``electrical`` is the shared ``power.ElectricalEvidence`` from the one
  ``power.ElectricalTracker`` debounce; the assessment never re-detects
  compression and integrates the qualified *signed* residual (never forced to
  zero from ``hvac_action``);
* ``counter_wh`` is the merged ``power.EnergyMerge.house_wh`` total, used only
  for long-window reconciliation, never as power;
* ``ambient`` is the finalized ``ambient.AmbientEstimate`` (trusted, not
  synthetic, or the covariate is unavailable);
* each zone's ``passive`` is the common model's free forecast (future drive
  off), issued from the posterior *before* learning from that sample.

Units: °C, K, W, Wh, seconds of epoch time. ``local_day`` / ``local_hour`` come
from the adapter's clock, so DST only touches covariates, never durations.
"""

from __future__ import annotations

from bisect import bisect_right
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Protocol

from .ambient import AmbientEstimate
from .numeric import is_finite
from .power import MAX_SAMPLE_GAP_S, ElectricalEvidence
from .predictor import HORIZONS_MIN
from .response import Direction


class CorroborationKind(StrEnum):
    """Semantic keys shared with the adapter's ``telemetry.discover_channels``."""

    COIL_TEMP = "indoor_coil_temperature"  # °C, one physical head
    COMPRESSOR_FREQUENCY = "compressor_frequency"  # Hz, outdoor unit
    COMPRESSOR_CURRENT = "compressor_current"  # A, outdoor unit


class Mark(StrEnum):
    """Why an episode (or one zone in it) is excluded from steady comparisons.

    Marked episodes still count in whole-run summaries with their duration and
    energy; nothing is erased.
    """

    # episode scope
    SHORT_QUIET = "short_quiet"  # no settled, observed quiet pre-event window
    MID_RUN_START = "mid_run_start"  # split by a context change while compressing
    AMBIENT_UNAVAILABLE = "ambient_unavailable"
    AMBIGUOUS_DIRECTION = "ambiguous_direction"
    DEFROST_SUSPECTED = "defrost_suspected"
    GAP = "gap"
    INTERRUPTED = "interrupted"  # restart, clock discontinuity or topology change
    ELECTRICAL_UNQUALIFIED = "electrical_unqualified"
    PRE_LOAD_OFFSET = "pre_load_offset"
    TELEMETRY_INCONSISTENT = "telemetry_inconsistent"
    # zone scope
    WINDOW_OPEN = "window_open"
    NO_FORECAST = "no_forecast"
    PASSIVE_SKILL = "passive_skill"
    SOURCE_CHANGE = "source_change"
    TEMP_COVERAGE = "temp_coverage"
    DISTURBANCE = "disturbance"


class EndReason(StrEnum):
    TAIL_COMPLETE = "tail_complete"
    NEXT_START = "next_start"
    CONTEXT_CHANGE = "context_change"
    MAX_LENGTH = "max_length"
    GAP = "gap"
    RESTART = "restart"
    CLOCK = "clock"
    TOPOLOGY = "topology"

    @property
    def interrupting(self) -> bool:
        return self in (EndReason.GAP, EndReason.RESTART, EndReason.CLOCK, EndReason.TOPOLOGY)


class Measurand(StrEnum):
    """Physical quantity behind a channel; distinctness is judged on this."""

    ROOM = "room"
    METER = "meter"
    COIL = "coil"
    COMPRESSOR = "compressor"
    DERIVED = "derived"  # room / meter: never an independent witness


class Channel(StrEnum):
    THERMAL = "thermal_delivery"  # K beyond the frozen passive path, equivalent demand
    DELIVERY_AT_DRIVE = "delivery_at_drive"  # same K, additionally matched on drive
    RESPONSE = "response_per_kwh"  # K/kWh; a conditional indicator, never COP
    ELECTRICAL = "electrical_drive"  # Wh to the primary horizon for an equivalent call
    COIL = "coil_lift"  # sign * (coil - room) over stable operation, K
    COIL_DELAY = "coil_response_delay"  # seconds from electrical start
    COMPRESSOR = "compressor_drive"  # designated outdoor-unit frequency, Hz

    @property
    def measurand(self) -> Measurand:
        return _MEASURAND[self]

    @property
    def zone_scoped(self) -> bool:
        return self not in (Channel.ELECTRICAL, Channel.COMPRESSOR)


_MEASURAND = {
    Channel.THERMAL: Measurand.ROOM,
    Channel.DELIVERY_AT_DRIVE: Measurand.ROOM,
    Channel.RESPONSE: Measurand.DERIVED,
    Channel.ELECTRICAL: Measurand.METER,
    Channel.COIL: Measurand.COIL,
    Channel.COIL_DELAY: Measurand.COIL,
    Channel.COMPRESSOR: Measurand.COMPRESSOR,
}


class Verdict(StrEnum):
    ADVERSE = "adverse"  # one-sided channels: worse; two-sided channels: shifted
    IMPROVED = "improved"
    UNCHANGED = "unchanged"
    NOT_INFORMATIVE = "not_informative"  # reference response below its own noise
    INSUFFICIENT = "insufficient"

    @property
    def decisive(self) -> bool:
        return self in (Verdict.ADVERSE, Verdict.IMPROVED, Verdict.UNCHANGED)


class AssessmentState(StrEnum):
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"
    NO_DETECTED_CHANGE = "no_detected_change"
    MEASUREMENT_SUSPECT = "measurement_suspect"
    ROOM_RESPONSE_CHANGE = "room_response_change"
    SYSTEM_REVIEW = "system_review"

    @property
    def severity(self) -> int:
        return _SEVERITY[self]

    @property
    def is_finding(self) -> bool:
        return self.severity > 0


_SEVERITY = {
    AssessmentState.INSUFFICIENT_EVIDENCE: 0,
    AssessmentState.NO_DETECTED_CHANGE: 0,
    AssessmentState.MEASUREMENT_SUSPECT: 1,
    AssessmentState.ROOM_RESPONSE_CHANGE: 2,
    AssessmentState.SYSTEM_REVIEW: 3,
}


def ambient_usable(estimate: AmbientEstimate | None) -> bool:
    """Ambient may serve as a matching covariate only when trusted and measured."""
    return (
        estimate is not None
        and estimate.trusted
        and not estimate.synthetic
        and is_finite(estimate.value_c)
    )


# --------------------------------------------------------------------------- inputs


@dataclass(frozen=True, slots=True)
class PassiveForecast:
    """Free forecast frozen from the common model: future drive off.

    Issued from the posterior before learning from the sample it rides on,
    starting at the sensed state. ``offsets_s`` are seconds after
    ``issued_ts``; ``sigma_k`` is the calibrated 1-sigma at each point.
    ``capacity_wh_per_k`` / ``loss_w_per_k`` are zone totals for the model
    delivered-energy estimate; ``scale_anchored`` says whether that absolute
    scale rests on an anchor rather than a volume prior.
    """

    issued_ts: float
    model_version: str
    offsets_s: tuple[float, ...]
    temps_c: tuple[float, ...]
    sigma_k: tuple[float, ...]
    trusted: bool
    skill_mae_k: float | None = None
    delivery_latency_s: float = 0.0
    capacity_wh_per_k: float | None = None
    loss_w_per_k: float | None = None
    scale_anchored: bool = False

    def well_formed(self) -> bool:
        n = len(self.offsets_s)
        if n < 2 or len(self.temps_c) != n or len(self.sigma_k) != n:
            return False
        if not is_finite(self.issued_ts) or not is_finite(self.delivery_latency_s):
            return False
        if not all(is_finite(v) for v in (*self.offsets_s, *self.temps_c, *self.sigma_k)):
            return False
        if any(s < 0 for s in self.sigma_k) or self.delivery_latency_s < 0:
            return False
        return all(b > a for a, b in zip(self.offsets_s, self.offsets_s[1:], strict=False))

    def at(self, ts: float) -> tuple[float, float] | None:
        """(temperature, sigma) at absolute ``ts`` by linear interpolation."""
        offset = ts - self.issued_ts
        offsets = self.offsets_s
        if offset < offsets[0] or offset > offsets[-1]:
            return None
        i = min(max(bisect_right(offsets, offset) - 1, 0), len(offsets) - 2)
        w = (offset - offsets[i]) / (offsets[i + 1] - offsets[i])
        temp = self.temps_c[i] + w * (self.temps_c[i + 1] - self.temps_c[i])
        sigma = self.sigma_k[i] + w * (self.sigma_k[i + 1] - self.sigma_k[i])
        return temp, sigma


class _ZonePathLike(Protocol):
    @property
    def temp_c(self) -> Sequence[float]: ...

    @property
    def sigma_k(self) -> Sequence[float]: ...


class _PathLike(Protocol):
    @property
    def issued_ts(self) -> float: ...

    @property
    def grid_s(self) -> Sequence[float]: ...

    @property
    def zones(self) -> Mapping[str, _ZonePathLike]: ...


def passive_forecast(
    path: _PathLike,
    zone_id: str,
    *,
    model_version: str,
    trusted: bool,
    skill_mae_k: float | None = None,
    delivery_latency_s: float = 0.0,
    capacity_wh_per_k: float | None = None,
    loss_w_per_k: float | None = None,
    scale_anchored: bool = False,
) -> PassiveForecast | None:
    """Freeze one zone of the common model's drive-off path (``model.passive_drift``).

    Structural: any record with ``issued_ts``, ``grid_s`` and per-zone
    ``temp_c`` / ``sigma_k`` works, so the assessment never imports the model.
    """
    zone = path.zones.get(zone_id)
    if zone is None:
        return None
    forecast = PassiveForecast(
        issued_ts=path.issued_ts,
        model_version=model_version,
        offsets_s=tuple(path.grid_s),
        temps_c=tuple(zone.temp_c),
        sigma_k=tuple(zone.sigma_k),
        trusted=trusted,
        skill_mae_k=skill_mae_k,
        delivery_latency_s=delivery_latency_s,
        capacity_wh_per_k=capacity_wh_per_k,
        loss_w_per_k=loss_w_per_k,
        scale_anchored=scale_anchored,
    )
    return forecast if forecast.well_formed() else None


@dataclass(frozen=True, slots=True)
class ZoneObservation:
    """One sensed thermal node (zone) at one finalized sample."""

    zone_id: str
    temp_c: float | None  # room frame, external sensor preferred, corrected once
    temp_valid: bool  # adapter quality gate: fresh report, finite, in range, not proxy
    temp_source: str  # physical source id; a change is a discontinuity
    temp_sigma_k: float = 0.05
    door_open: bool | None = None  # None -> open (repository default)
    window_open: bool | None = None
    humidity_ratio: float | None = None  # kg/kg dry air
    innovation_k_per_h: float | None = None  # one-step innovation under observed inputs
    depth_k: float | None = None  # achieved signed head depth on the 0.5 K grid
    passive: PassiveForecast | None = None
    latent_w: float | None = None  # cooling latent removal (W, >= 0)
    latent_verified: bool = False
    independent_delivery_w: float | None = None  # signed total W into this zone, including latent


@dataclass(frozen=True, slots=True)
class Corroboration:
    """Optional telemetry keyed by its *physical* source for deduplication.

    The adapter includes a channel only through unambiguous entity
    relationships (``telemetry.discover_channels``); ``mapping_certain=False``
    readings are omitted and reported as reduced support.
    """

    kind: CorroborationKind
    physical_source_id: str
    value: float
    head_id: str | None = None
    mapping_certain: bool = True


@dataclass(frozen=True, slots=True)
class OperatingContext:
    """Observed operating context; a change segments episodes."""

    direction: Direction | None  # resolved observed direction, None if unknown
    active_heads: frozenset[str] = frozenset()  # physical heads selecting heat/cool
    fan_only_heads: frozenset[str] = frozenset()
    fan_by_head: Mapping[str, str] = field(default_factory=dict)
    shed: bool = False
    manual: bool = False
    direction_conflict: bool = False
    defrost_suspected: bool = False

    def run_signature(self) -> tuple:
        fans = tuple(sorted((h, f) for h, f in self.fan_by_head.items() if h in self.active_heads))
        return (
            self.direction,
            tuple(sorted(self.active_heads)),
            fans,
            tuple(sorted(self.fan_only_heads)),
            self.shed,
            self.manual,
        )

    def tail_signature(self) -> tuple:
        return (tuple(sorted(self.fan_only_heads)), self.shed, self.manual)


@dataclass(frozen=True, slots=True)
class ZoneTopology:
    sensor_source: str
    heads: tuple[str, ...]  # physical head ids, never display names
    volume_m3: float
    observed_rooms: int = 1
    served_rooms: int = 1
    model_version: str = ""

    @property
    def proxy(self) -> bool:
        """One sensor stands in for unobserved served rooms (mirrored zone)."""
        return self.served_rooms > self.observed_rooms


@dataclass(frozen=True, slots=True)
class AssessmentTopology:
    """Fingerprint inputs; a change invalidates only the affected evidence."""

    electrical_source: str  # identity of the electrical chain (dedicated or composed)
    zones: Mapping[str, ZoneTopology]
    coil_sources: Mapping[str, str] = field(default_factory=dict)  # head -> physical coil
    compressor_sources: Mapping[CorroborationKind, str] = field(default_factory=dict)
    ambiguous_channels: tuple[str, ...] = ()  # omitted by discovery: reduced support
    units: str = "C|W|Wh"

    def zone_of_head(self, head_id: str) -> str | None:
        for zone_id, zone in self.zones.items():
            if head_id in zone.heads:
                return zone_id
        return None


@dataclass(frozen=True, slots=True)
class AssessmentObservation:
    """One finalized sample of the control stream, as seen by the assessment."""

    ts: float
    local_day: int  # local calendar day ordinal (day-block statistics)
    local_hour: float
    topology: AssessmentTopology
    electrical: ElectricalEvidence
    context: OperatingContext
    zones: Mapping[str, ZoneObservation]
    ambient: AmbientEstimate | None = None
    solar_clearness: float | None = None
    corroboration: tuple[Corroboration, ...] = ()
    counter_wh: float | None = None  # power.EnergyMerge.house_wh
    counter_reset_unresolved: bool = False  # power.EnergyMerge.unresolved_reset
    p_sigma_w: float | None = None  # 1-sigma of the residual's baseline, if known
    restarted: bool = False  # first sample after a restart or reload


# --------------------------------------------------------------------------- config


@dataclass(frozen=True, slots=True)
class Calipers:
    """Maximum covariate distance for a comparable pair (all must hold)."""

    ambient_k: float = 3.0
    room_k: float = 1.5
    hour_h: float = 3.0
    load_k_per_h: float = 0.75
    depth_k: float = 0.5
    humidity_ratio: float = 0.003
    solar: float = 0.35
    drive_log: float = 0.223  # ln 1.25, delivery-at-drive only


@dataclass(frozen=True, slots=True)
class AssessmentConfig:
    """Development defaults for shadow evaluation, not validated field limits."""

    horizons_min: tuple[int, ...] = HORIZONS_MIN
    primary_horizon_min: int = 30
    curve_step_min: int = 10
    curve_span_min: int = 120
    # segmentation
    min_quiet_s: float = 1200.0
    tail_s: float = 1800.0
    max_sample_gap_s: float = MAX_SAMPLE_GAP_S
    censor_gap_s: float = 900.0
    max_episode_samples: int = 960
    t0_window_s: float = 180.0
    forecast_max_age_s: float = 180.0
    min_temp_coverage: float = 0.9
    # response measurement
    useful_response_k: float = 0.1
    disturbance_k_per_h: float = 1.5
    pre_load_max_w: float = 200.0
    min_energy_wh: float = 40.0
    max_energy_rel_sigma: float = 0.3
    max_passive_sigma_k: float = 0.35
    max_passive_mae_k: float = 0.35
    min_informative_k: float = 0.15
    coil_settle_s: float = 600.0
    coil_response_k: float = 5.0
    min_coil_lift_k: float = 1.0
    min_coil_delay_s: float = 60.0  # fractional shifts below one sample are unstable
    min_compressor_hz: float = 1.0
    telemetry_edge_grace_s: float = 240.0
    telemetry_inconsistent_fraction: float = 0.2
    # cohorts
    calipers: Calipers = field(default_factory=Calipers)
    min_neighbors: int = 3
    max_neighbors: int = 8
    admit_below_neighbors: int = 6  # extend the reference only where support is thinner
    reference_runs: int = 12
    reference_days: int = 5
    recent_runs: int = 6
    recent_days: int = 3
    recent_window_days: int = 7
    null_min_days: int = 3
    max_reference: int = 120
    max_recent: int = 48
    max_strata: int = 8
    max_history: int = 20
    # statistics and persistence of findings
    effect_threshold: float = 0.30
    exit_threshold: float = 0.15
    interval_level: float = 0.90
    bootstrap_draws: int = 200
    enter_days: int = 2
    recovery_days: int = 3
    notify_min_severity: int = 2  # room/system findings; measurement issues stay in status
    stale_after_s: float = 3 * 86400.0
    # integrity: merged counters and optional compressor telemetry
    counter_min_wh: float = 2000.0
    counter_tolerance: float = 0.3
    counter_stall_wh: float = 1500.0
    counter_results: int = 6
    telemetry_days: int = 7
    telemetry_min_samples: int = 60


# --------------------------------------------------------------------------- outcomes


@dataclass(frozen=True, slots=True)
class ZoneCovariates:
    """Pre-event covariates frozen at the start (zone part)."""

    room_c: float | None
    start_load_k_per_h: float | None  # demand implied by the frozen passive slope
    depth_k: float | None
    door_open: bool
    humidity_ratio: float | None


@dataclass(frozen=True, slots=True)
class ZoneOutcome:
    zone_id: str
    covariates: ZoneCovariates
    marks: frozenset[Mark] = frozenset()
    excess_k: Mapping[int, float] = field(default_factory=dict)  # horizon_min -> K
    excess_sigma_k: Mapping[int, float] = field(default_factory=dict)
    curve_k: tuple[float | None, ...] = ()
    time_to_useful_s: float | None = None
    peak_k: float | None = None
    peak_s: float | None = None
    area_k_h: float | None = None
    model_delivery_wh: float | None = None
    latent_wh: float | None = None
    independent_delivery_wh: float | None = None
    coil_lift_k: float | None = None
    coil_delay_s: float | None = None
    proxy: bool = False
    scale_anchored: bool = False
    model_version: str = ""

    @property
    def eligible(self) -> bool:
        return not self.marks


@dataclass(frozen=True, slots=True)
class PhaseDurations:
    pre_quiet_s: float
    startup_s: float | None  # start -> first useful room response anywhere
    on_s: float
    cycling_off_s: float
    cycles: int
    tail_s: float
    gap_s: float


@dataclass(frozen=True, slots=True)
class EnergyLedger:
    """Qualified signed residual integrated once over the episode windows."""

    qualified: bool
    on_wh: float | None
    tail_wh: float | None
    at_horizon_wh: Mapping[int, float] = field(default_factory=dict)
    sigma_wh: Mapping[int, float] = field(default_factory=dict)
    pre_load_w: float | None = None
    min_residual_w: float | None = None

    @property
    def total_wh(self) -> float | None:
        if self.on_wh is None or self.tail_wh is None:
            return None
        return self.on_wh + self.tail_wh


@dataclass(frozen=True, slots=True)
class RunEpisode:
    """One natural episode: electrical start -> stop -> recovery tail."""

    episode_id: int
    start_ts: float
    stop_ts: float | None
    end_ts: float
    end_reason: EndReason
    local_day: int
    local_hour: float
    direction: Direction | None
    heads: tuple[str, ...]  # physical heads selecting heat/cool
    fans: tuple[tuple[str, str], ...]
    fan_only: tuple[str, ...]  # heads blowing over a coil without selecting a mode
    unmapped_heads: tuple[str, ...]  # active heads with no zone: room coverage incomplete
    shed: bool
    manual: bool
    ambient_c: float | None
    solar_clearness: float | None
    latency_s: float
    marks: frozenset[Mark]
    marked_s: Mapping[Mark, float]
    marked_wh: Mapping[Mark, float]
    phases: PhaseDurations
    energy: EnergyLedger
    zones: Mapping[str, ZoneOutcome]
    compressor_hz: float | None = None

    @property
    def stratum(self) -> str:
        direction = self.direction.value if self.direction else "unknown"
        fans = ",".join(f"{h}={f}" for h, f in self.fans)
        flags = ("shed" if self.shed else "") + ("manual" if self.manual else "")
        return f"{direction}|{','.join(self.heads)}|{fans}|{','.join(self.fan_only)}|{flags}"

    @property
    def steady(self) -> bool:
        return not self.marks and self.direction is not None


# --------------------------------------------------------------------------- results


@dataclass(frozen=True, slots=True)
class ChannelChange:
    """Recent cohort vs matched reference for one channel (and zone)."""

    channel: Channel
    zone_id: str | None
    verdict: Verdict
    effect: float | None = None  # median relative change, recent vs matched reference
    interval: tuple[float, float] | None = None  # day-block interval of the effect
    normal_band: tuple[float, float] | None = None  # null-cohort variability
    threshold: float | None = None
    day_effects: tuple[tuple[int, float], ...] = ()
    recent_runs: int = 0
    recent_days: int = 0
    reference_runs: int = 0
    reference_days: int = 0
    unmatched: int = 0
    reasons: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class CopReport:
    """COP publication for one direction (plan §8 step 7).

    The interval, age and support describe the displayed model statistic.
    A volume-prior diagnostic never supplies an absolute estimate or history.
    """

    direction: Direction
    measured: float | None = None
    measured_reason: str = "no independent delivered-heat measurement"
    measured_age_s: float | None = None
    historical_measured: float | None = None
    historical_measured_ts: float | None = None
    estimate: float | None = None
    estimate_interval: tuple[float, float] | None = None
    estimate_reasons: tuple[str, ...] = ()
    scale_dependent: bool = True
    sensible_only: bool = False
    episodes: int = 0
    age_s: float | None = None
    historical: float | None = None
    historical_ts: float | None = None
    prior_scaled_estimate: float | None = None


@dataclass(frozen=True, slots=True)
class AdvisoryStatus:
    state: AssessmentState
    since_ts: float | None
    revision: int
    stale: bool
    zones: tuple[str, ...] = ()
    channels: tuple[Channel, ...] = ()
    reasons: tuple[str, ...] = ()
    onset_day: int | None = None
    evidence_days: tuple[int, ...] = ()
    reference_version: int = 0
    data_age_s: float | None = None
    message: str = ""

    @property
    def alert_active(self) -> bool | None:
        """Missing or stale evidence cannot establish a finding or a recovery."""
        if self.stale or self.state is AssessmentState.INSUFFICIENT_EVIDENCE:
            return None
        return self.state.is_finding


@dataclass(frozen=True, slots=True)
class ExclusionTotals:
    count: int = 0
    duration_s: float = 0.0
    energy_wh: float = 0.0


@dataclass(frozen=True, slots=True)
class ReferenceSummary:
    stratum: str
    version: int
    runs: int
    days: int
    from_day: int | None
    to_day: int | None
    recent_runs: int
    health_verified: bool = False  # a reference can never establish original health


@dataclass(frozen=True, slots=True)
class AssessmentReport:
    ts: float | None
    status: AdvisoryStatus
    changes: tuple[ChannelChange, ...]
    cop: tuple[CopReport, ...]
    references: tuple[ReferenceSummary, ...]
    episodes_total: int
    episodes_eligible: int
    excluded: Mapping[Mark, ExclusionTotals]
    whole_run: ExclusionTotals  # every episode, marked or not: nothing is erased
    end_reasons: Mapping[EndReason, int]
    integrity_issues: tuple[str, ...]
    reduced_support: tuple[str, ...]
    history: tuple[Mapping[str, object], ...]
    restore_issues: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class AssessmentUpdate:
    completed: tuple[RunEpisode, ...]
    status: AdvisoryStatus
    # True once per finding level on entry or escalation (room/system by default);
    # the adapter decides whether an opted-in notification is actually sent.
    notify: bool = False
