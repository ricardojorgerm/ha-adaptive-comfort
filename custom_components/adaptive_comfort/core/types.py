"""Shared dataclasses for the Adaptive Comfort core."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from typing import TYPE_CHECKING, Protocol

from .numeric import finite_float

if TYPE_CHECKING:
    from .power import ElectricalEvidence
    from .room_evidence import EvidenceView

# Head operating-state categories used for drift learning and gating.
STATE_STANDBY = "standby"
STATE_FAN_ONLY = "fan_only"
STATE_HEATING = "heating"
STATE_COOLING = "cooling"
HEAD_STATES = (STATE_STANDBY, STATE_FAN_ONLY, STATE_HEATING, STATE_COOLING)

MODE_OFF = "off"
MODE_HEAT = "heat"
MODE_COOL = "cool"
MODE_AUTO = "auto"
MODE_FAN = "fan_only"

PRESET_NONE = "none"
PRESET_ECO = "eco"
PRESET_AWAY = "away"
PRESET_BOOST = "boost"
PRESET_MANUAL = "manual"

ROOM_TYPE_REGULAR = "regular"
ROOM_TYPE_WET = "wet"

THERMAL_INTERVAL_S = 300.0


# -- head observations and guard results (records shared by command and
# assessment paths; ``heads`` and ``plant`` own the logic over them) ---------

COMPRESSOR_DIRECTIONS = frozenset({MODE_HEAT, MODE_COOL})
# Compressor directions a selected HA hvac mode can request. Modes absent
# here (or no reading at all) are unknown and treated conservatively.
_SELECTED_DIRECTIONS: dict[str, frozenset[str]] = {
    "off": frozenset(),
    "fan_only": frozenset(),
    "heat": frozenset({MODE_HEAT}),
    "cool": frozenset({MODE_COOL}),
    "dry": frozenset({MODE_COOL}),
    "heat_cool": COMPRESSOR_DIRECTIONS,
    "auto": COMPRESSOR_DIRECTIONS,
}
_ACTION_STATES = {
    "cooling": STATE_COOLING,
    "drying": STATE_COOLING,
    "heating": STATE_HEATING,
    "preheating": STATE_HEATING,
    "defrosting": STATE_HEATING,
    "fan": STATE_FAN_ONLY,
    "idle": STATE_STANDBY,
    "off": STATE_STANDBY,
}
_SELECTED_STATES = {"cool": STATE_COOLING, "heat": STATE_HEATING, "fan_only": STATE_FAN_ONLY}


def operating_state(selected_mode: str | None, reported_action: str | None) -> str:
    """Drift/activity category: the reported action, else the selected mode."""
    if selected_mode in (None, MODE_OFF):
        return STATE_STANDBY
    if reported_action in _ACTION_STATES:
        return _ACTION_STATES[reported_action]
    return _SELECTED_STATES.get(selected_mode, STATE_STANDBY)


_CONDITIONING_MODES = {STATE_HEATING: MODE_HEAT, STATE_COOLING: MODE_COOL}


def conditioning_mode(state: str | None) -> str | None:
    """Plant direction an operating state conditions in; None when not conditioning."""
    return _CONDITIONING_MODES.get(state)  # type: ignore[arg-type]


@dataclass(frozen=True, slots=True)
class HeadObservation:
    """What one physical head reports, plus its device-frame error.

    ``selected_mode`` keeps the last known value while ``available`` is
    false so a lost head is never mistaken for an idle one.
    ``achieved_depth_k`` is the signed depth its device setpoint realizes
    against the live internal reading (cool ``sp - internal``, heat
    ``internal - sp``). ``saturated`` marks a commanded depth the device
    limits cannot express; ``reanchor_due`` marks a chase/zero-hold head
    whose device setpoint left the commanded depth by the re-anchor epsilon.
    """

    entity_id: str
    available: bool
    selected_mode: str | None
    reported_action: str | None
    observed_ts: float
    state_since: float
    internal_c: float | None = None
    device_sp_c: float | None = None
    fan_setting: str | None = None
    achieved_depth_k: float | None = None
    saturated: bool = False
    reanchor_due: bool = False
    # The latest send to this head timed out, was rejected or contradicted,
    # and how many sends the same request has had.
    delivery_failed: bool = False
    delivery_attempts: int = 0
    # Compressor directions sent to this head that no later report settled.
    # They outlive the delivery record (Manual, hub Off, a superseded target).
    unresolved_directions: frozenset[str] = frozenset()

    @property
    def directions(self) -> frozenset[str] | None:
        """Compressor directions the selection can request; None if unknown."""
        if self.selected_mode is None:
            return None
        return _SELECTED_DIRECTIONS.get(self.selected_mode)

    @property
    def operating_state(self) -> str:
        return operating_state(self.selected_mode if self.available else None, self.reported_action)


@dataclass(frozen=True)
class GuardResult:
    """Legality of one action. ``release_ts`` is when it becomes legal."""

    allowed: bool
    guard: str | None = None
    release_ts: float | None = None
    scope: str = "zone"

    @classmethod
    def ok(cls) -> GuardResult:
        return cls(True)

    def as_dict(self) -> dict:
        return {"guard": self.guard, "release_ts": self.release_ts, "scope": self.scope}


class Handoff(StrEnum):
    CLEAR = "clear"
    CONFLICT = "conflict"
    WAITING_FOR_LEGAL_STOP = "waiting_for_legal_stop"
    STOPPING_OPPOSITE = "stopping_opposite"
    CONFIRMING_CLEAR = "confirming_clear"


@dataclass(frozen=True)
class RoomConfig:
    """One physical room hosting one AC head."""

    area_m2: float
    height_m: float = 2.6

    @property
    def volume_m3(self) -> float:
        return self.area_m2 * self.height_m


@dataclass(frozen=True)
class ZoneConfig:
    """A climatized area: N mirrored heads, one room per head.

    Rooms are never merged: the thermal fit runs on the sensed room
    (index 0 by convention) and extensive quantities are summed over rooms.
    """

    zone_id: str
    name: str
    heads: tuple[str, ...]
    rooms: tuple[RoomConfig, ...]
    temp_sensor: str | None = None
    humidity_sensor: str | None = None
    door_sensor: str | None = None
    presence_sensor: str | None = None
    indoor_fan_entities: tuple[str, ...] = ()
    outdoor_exhaust_fan_entities: tuple[str, ...] = ()

    @property
    def n_rooms(self) -> int:
        return len(self.rooms)

    @property
    def sensed_room(self) -> RoomConfig:
        return self.rooms[0]

    @property
    def total_volume_m3(self) -> float:
        return sum(r.volume_m3 for r in self.rooms)


@dataclass(frozen=True)
class UnconditionedRoom:
    name: str
    area_m2: float
    room_type: str = ROOM_TYPE_REGULAR
    height_m: float = 2.6
    temp_sensor: str | None = None  # optional: contributes weak indoor evidence

    @property
    def volume_m3(self) -> float:
        return self.area_m2 * self.height_m


class PredictiveMode(StrEnum):
    AUTOMATIC = "automatic"
    SHADOW = "shadow"


@dataclass
class Settings:
    """Runtime-tunable settings, backed by HA number/switch/climate entities."""

    target: float = 22.5
    band_k: float = 0.7
    min_on_min: float = 20.0
    min_off_min: float = 10.0
    contracted_kva: float = 3.45
    power_factor: float = 1.0
    shed_start_pct: float = 0.88
    shed_restore_pct: float = 0.75
    adaptive_blend: float = 0.3
    coordination: bool = True
    # House-level: vacant house → Away preset; homecoming clears track deltas.
    presence_adaptation: bool = True
    # Zone-level: vacant widen, vacant band-hold, skip vacant fan-assist,
    # and down-weight vacant zones in mode integrals. Pack recruitment does
    # not use occupancy. Off → treat occupancy as
    # unknown for those paths (sensors still update for diagnostics).
    zone_presence_adaptation: bool = True
    shedding_enabled: bool = True
    multisplit: bool = True
    fan_assist: bool = True  # fan-only for opposite-demand zones on a multi-split
    # Tracking setpoint control: command device setpoints relative to the
    # head's *live* internal sensor (internal - delta) instead of a static
    # drift translation, so the inverter sees a small, steady error and
    # modulates at low speed instead of ramping and self-terminating.
    tracking: bool = True
    # Characterize and exploit above-setpoint head behavior instead of
    # assuming it: bounded probes measure whether parked heads idle or
    # hold residual compression, then parking replaces hard-off when
    # residual output can carry a satisfied zone's standing load
    # (multi-split, siblings on).
    park_learning: bool = True
    # Regime policy: per-tick choice among 'ventilate' (outdoor beats the
    # compressor: gate cooling demand), 'continuous' (load can feed the
    # compressor floor: hold zones parked instead of cycling them off), and
    # 'cycling' (default behavior with true offs and drained coils).
    auto_regime: bool = True
    # Overnight: when outdoor air is at/near the coolest target, force the
    # ventilate / cycling path instead of continuous park-holds (opt-in;
    # field data showed ~280 W overnight compression against cool outdoor air).
    night_ventilate: bool = False
    # Opt-in: keep already-loaded heads parked instead of releasing to off
    # so the compressor keeps running for house standing load when every
    # zone is in-band. N≥2 stay as a pack; N=1 elects a leftover anchor.
    # See controller._update_anchor / _pack_residual_ids.
    prefer_continuous: bool = False
    # Per-open-head electrical fan floor (W). Gate = 20 + this * heads.
    fan_floor_per_head_w: float = 55.0
    # Outdoor unit's minimum continuous draw (W, datasheet or measured). When
    # set (> 0), the regime goes continuous once the recent measured AC draw
    # reaches it: the load can sustain the compressor at minimum speed.
    # 0 keeps the capacity-prior standing-load rule.
    min_heat_draw_w: float = 0.0
    min_cool_draw_w: float = 0.0
    # Many units raise their cooling floor in mild outdoor air (e.g. at or
    # below 22 °C). 0 reuses min_cool_draw_w.
    min_cool_draw_mild_w: float = 0.0
    cool_mild_outdoor_c: float = 22.0
    # Hold mechanical conditioning briefly while the user is expected to ventilate manually.
    window_suggest: bool = False
    hvac_mode: str = MODE_AUTO
    preset: str = PRESET_NONE
    zone_offsets: dict[str, float] = field(default_factory=dict)
    zone_enabled: dict[str, bool] = field(default_factory=dict)
    # Per-zone: at night (heat or cool), prefer other zones so this room's
    # heads stay off (dryness / snoring). Out-of-band still uses the normal
    # comfort band. Two hours before night, bank this zone to the
    # conditioning hold edge (cool lo / heat hi). Mirrored heads defer together.
    zone_quiet_night: dict[str, bool] = field(default_factory=dict)

    # Automatic uses only capabilities supported by the current evidence.
    predictive_control: PredictiveMode = PredictiveMode.AUTOMATIC

    @property
    def limit_w(self) -> float:
        # 3.45 kVA -> 3450 W at PF 1.0 (Portuguese contracted power convention).
        return self.contracted_kva * 1000.0 * self.power_factor


@dataclass
class ZoneSnapshot:
    """Per-zone inputs for one controller tick (precomputed by the runtime)."""

    zone_id: str
    name: str
    n_rooms: int
    temp: float | None  # corrected room temperature
    rh: float | None = None
    door_open: bool = True  # no door sensor → assume open (inter-room mixing)
    occupied: bool | None = None  # None = no presence sensor
    is_on: bool = False  # any head actively conditioning
    head_state: str = STATE_STANDBY
    # The house model's all-off forecast: ``free_float[i]`` is i hours from
    # now (index 0 = now); ``pred_60m`` is its one-hour point.
    pred_60m: float | None = None
    free_float: tuple[float, ...] = ()
    # The scorer's skill gate passed for this zone's passive forecast
    # (``planning.passive_gate``). The only forecast-trust input.
    free_float_trusted: bool = False
    draw_w: float | None = None  # learned total electrical draw of the zone
    enabled: bool = True
    # Park-behavior knowledge (from ParkEstimator): None until classified.
    park_residuals: bool | None = None
    # Parked observations accumulated so far (probe bookkeeping: a probe
    # only counts against the probe budget if it produced observations).
    park_samples: int = 0
    # Physical conditioning direction of the head right now (MODE_COOL /
    # MODE_HEAT / None), independent of the house's dominant mode. Lets the
    # controller keep tracking a zone that is running out its minimum
    # runtime after the house has gone idle.
    head_mode: str | None = None
    # One observation per physical head (mirrors included). Device-frame
    # translation stays in the adapter; core reads selected direction,
    # availability, and the per-head re-anchor / saturation flags.
    heads: tuple[HeadObservation, ...] = ()
    park_extraction_w: float | None = None  # sensed-room / per-head parked output (W)
    # Learned park depth (K) to start from on the next park entry.
    park_preferred_margin_k: float | None = None
    # Shallowest (min) fan-type shelf — mode on, no compression (diagnostics).
    park_fan_type_min_margin_k: float | None = None
    # Deepest (max) still-compressing residual bin (diagnostics).
    park_residual_max_margin_k: float | None = None
    # Entry target: residual↔fan-type edge (bisect of max residual and min
    # fan-type, finer than the 0.5 K grid).
    park_residual_edge_k: float | None = None
    # Is the *current* session margin fan-type? (live electrical class).
    park_current_is_fan_type: bool | None = None
    # Hysteresis map copy for depth selection: bin -> [ext_w, duty, n].
    park_margin_bins: dict[str, list[float]] = field(default_factory=dict)
    # Estimated standing heat load of the *zone* at current conditions
    # (W, >=0, sensed-room inflow x n_rooms). Park extraction is per-head;
    # exploit compares extraction to standing_load_w / n_rooms.
    standing_load_w: float | None = None
    # Signed house-mixing heat flow into the sensed room at current
    # conditions: c_eff * k_mix * (T_house_other - T_zone), sensed-room /
    # per-head frame (W). Positive = heat flowing from the house into this
    # zone. Used to judge whether a sibling's conditioning already covers
    # this zone's own standing load via mixing alone (free-ride policy).
    mixing_gain_w: float | None = None
    # Raw mixing coupling strength c_eff * k_mix (W/K), independent of the
    # instantaneous ΔT - a "how thermally central is this room to the rest
    # of the house" proxy (used as an anchor-selection tie-break).
    mixing_coupling_w_per_k: float | None = None
    # Distinct-report room evidence (spike screening, crossing confirmation,
    # trend). ``temp`` is its spike-free level; None means no history (tests,
    # restarts): readings then count as confirmed and trends are unknown.
    evidence: EvidenceView | None = None
    # Measured plant-output-to-room delay (s) when the delivery path has
    # learned it; None uses the bounded conservative fallback.
    response_delay_s: float | None = None


@dataclass(frozen=True)
class ModeInputs:
    """Inputs that depend on the conditioning direction (plan M6).

    The adapter fills one record per direction before arbitration; the
    controller resolves the elected direction's record after selection, so
    a reversal never reuses the previous season's ledgers or loads. Missing
    keys mean "no evidence for this direction" (priors apply).
    """

    cop_by_head_count: Mapping[int, float] = field(default_factory=dict)
    cop_by_head_count_banded: Mapping[int, float] = field(default_factory=dict)
    cop_by_depth: Mapping[float, float] = field(default_factory=dict)
    cop_by_band: Mapping[str, float] = field(default_factory=dict)
    # Zone id → zone-total standing load (W) in this direction.
    standing_load_w: Mapping[str, float] = field(default_factory=dict)
    response_delay_s: Mapping[str, float] = field(default_factory=dict)


@dataclass
class HouseSnapshot:
    """Everything the controller needs for one tick."""

    now_ts: float
    local_hour: float
    settings: Settings
    zones: list[ZoneSnapshot]
    t_out: float | None = None
    # True when t_out is climatology after a configured outdoor source dropped
    # out (not a virgin install that never had outdoor). Discretionary
    # actuation (ventilate, window grace) must not trust this number.
    t_out_synthetic: bool = False
    t_rm: float | None = None  # 7-day running-mean outdoor temperature
    house_occupied: bool | None = None
    p_grid: float | None = None
    p_demand: float | None = None  # conservative demand used for shedding
    p_grid_over_since: float | None = None  # s demand has exceeded shed threshold
    shed_urgent: bool = False  # immediate shed (critical overload or known-load spike)
    forecast_hours: tuple[float, ...] = ()  # hourly outdoor forecast, aligned with free_float
    cop_by_head_count: dict[int, float] = field(default_factory=dict)  # empirical COP hints
    # Head-count COP for the live outdoor band only (cross-N helper drop).
    cop_by_head_count_banded: dict[int, float] = field(default_factory=dict)
    # Signed depth-bin COP for the snapshot mode (chase / hold economics).
    cop_by_depth: dict[float, float] = field(default_factory=dict)
    # Empirical COP by outdoor band ('mild'|'warm'|'hot') for the mode in
    # ``cop_by_band_mode`` (sample-gated, aggregated across head counts).
    # COP-timed widen: advance/defer predictive demand with a bounded wider
    # half-band (center fixed). Not a center-shift precool.
    cop_by_band: dict[str, float] = field(default_factory=dict)
    # Mode the ``cop_by_band`` map was filtered for (None when empty / idle).
    # Arbitrage must ignore the map when this disagrees with the tick's mode.
    cop_by_band_mode: str | None = None
    # Temperatures from unconditioned rooms as (temp, weight) pairs; weak
    # extra indoor evidence for cold-start mode arbitration.
    aux_indoor: tuple[tuple[float, float], ...] = ()
    # Electrical AC residual (W) and the live fan-floor used as the compression
    # threshold — plant-level min_on keys off these, not per-zone timers.
    p_ac: float | None = None
    compression_floor_w: float = 75.0
    # Qualified compression evidence from the power pipeline. ``None`` means
    # not supplied: the plant falls back to the shared p_ac threshold, and
    # with no p_ac either the run clock holds (missing evidence).
    compression_active: bool | None = None
    # When present, even an unknown qualified phase supersedes raw watts.
    electrical: ElectricalEvidence | None = None
    # 24 h compressor start rate (StartCounter.per_hour). Tevap-loading
    # helpers roll back above TEVAP_STARTS_MAX.
    starts_per_hour: float | None = None
    # Recent qualified mean AC draw (W) in the elected direction
    # (power.DrawAverage); None until the window is covered.
    ac_draw_mean_w: float | None = None
    # Direction-specific inputs (M6); empty → legacy flat fields above.
    mode_inputs: Mapping[str, ModeInputs] = field(default_factory=dict)
    # False on same-sample callbacks (user intent, meter react): decide and
    # act, but do not step once-per-sample learning or depth adaptation.
    adapt: bool = True

    def inputs_for(self, mode: str) -> ModeInputs:
        """Direction-specific inputs for ``mode`` (plan M6).

        With ``mode_inputs`` populated, a direction without a record has no
        evidence (never the other season's). Legacy snapshots carry flat
        maps built for ``cop_by_band_mode``; they are reused only when that
        tag is unset or matches.
        """
        if self.mode_inputs:
            return self.mode_inputs.get(mode, ModeInputs())
        if self.cop_by_band_mode not in (None, mode):
            return ModeInputs()
        return ModeInputs(
            cop_by_head_count=self.cop_by_head_count,
            cop_by_head_count_banded=self.cop_by_head_count_banded,
            cop_by_depth=self.cop_by_depth,
            cop_by_band=self.cop_by_band,
            standing_load_w={
                z.zone_id: z.standing_load_w for z in self.zones if z.standing_load_w is not None
            },
        )


@dataclass
class Command:
    """Zone-level actuation request; the runtime fans it out to mirrored heads."""

    zone_id: str
    hvac_mode: str  # MODE_OFF | MODE_HEAT | MODE_COOL
    setpoint: float | None = None  # desired *room* temperature (pre drift translation)
    reason: str = ""
    # When set, the runtime commands the head at (internal - track_delta) in
    # cooling / (internal + track_delta) in heating, falling back to the
    # drift translation of `setpoint` if the internal reading is unusable.
    track_delta: float | None = None
    # Signed head depth (K): cool SP = internal + head_depth_k, heat
    # SP = internal - head_depth_k. Negative = chase track; 0 = zero-hold;
    # positive = frozen hysteresis residual hold. HA/COP still call that
    # hold "park"; this command no longer carries a separate park flag.
    head_depth_k: float | None = None
    # Positive holds only: cumulative shift (K) of each head's frozen setpoint
    # toward less output, on top of the depth steps. Lets a hold follow the
    # head's own reading down as its output falls (controller ``_seek_lower``).
    hold_trim_k: float = 0.0


@dataclass
class ControllerState:
    """Persistent controller memory carried between ticks."""

    mode: str = MODE_OFF  # active dominant mode: off/heat/cool
    mode_since: float = 0.0
    # How ``mode`` was set: model | fallback | override | forced. Only a
    # model/fallback election is protected by the Auto mode dwell.
    mode_source: str = "model"
    # Auto may idle without forgetting the conditioning direction's dwell.
    last_auto_mode: str | None = None
    last_auto_since: float = 0.0
    # Emergency reversal, scoped to one zone and one direction: the timer
    # (override_since) never transfers between zones or directions.
    override_mode: str | None = None
    override_since: float = 0.0
    override_zone: str | None = None
    # A proposed reversal must be justified continuously. Restart breaks continuity.
    planning_reversal: dict = field(default_factory=dict)
    zone_on: dict[str, bool] = field(default_factory=dict)
    zone_since: dict[str, float] = field(default_factory=dict)  # last on/off transition
    zone_last_cmd: dict[str, float] = field(default_factory=dict)
    zone_last_setpoint: dict[str, float] = field(default_factory=dict)
    # Recent start / direction-change timestamps (plant start budget).
    zone_mode_changes: dict[str, list[float]] = field(default_factory=dict)
    zone_fan: dict[str, bool] = field(default_factory=dict)  # fan-assist active
    # Fan-assist session: (start ts, opposite deviation K at start) to check
    # the predicted effect appears; cancelled fans back off from this ts.
    zone_fan_ref: dict[str, tuple[float, float]] = field(default_factory=dict)
    zone_fan_backoff: dict[str, float] = field(default_factory=dict)
    zone_last_heat: dict[str, float] = field(default_factory=dict)  # warm-coil / residual clock
    zone_last_cool: dict[str, float] = field(default_factory=dict)  # coil-wet lockout
    window_suggest_since: dict[str, float] = field(default_factory=dict)
    # Last time the zone left the window-suggest pool; grace clock is kept
    # across brief disqualification until this ages past WINDOW_GRACE_S.
    window_suggest_out_since: dict[str, float] = field(default_factory=dict)
    zone_track_delta: dict[str, float] = field(default_factory=dict)  # tracking-control depth (K)
    zone_parked_since: dict[str, float] = field(default_factory=dict)  # parked-state entry time
    zone_last_park_probe: dict[str, float] = field(default_factory=dict)  # consumed-probe spacing
    zone_last_park_abort: dict[str, float] = field(
        default_factory=dict
    )  # stillborn-probe retry spacing
    zone_park_probe_entry: dict[str, int] = field(
        default_factory=dict
    )  # park_samples at probe entry
    regime: str = "cycling"  # 'ventilate' | 'continuous' | 'cycling'
    regime_since: float = 0.0
    regime_mode: str | None = None  # direction the regime dwell belongs to
    zone_park_margin: dict[str, float] = field(
        default_factory=dict
    )  # adaptive margin above internal (K)
    zone_park_ref: dict[str, float] = field(
        default_factory=dict
    )  # room temp at last margin decision
    # Working copy of learned park depth; synced to ParkEstimator after each tick.
    zone_park_preferred: dict[str, float] = field(default_factory=dict)
    # Signed head depth continuum (K): cool SP = internal + depth.
    zone_head_depth_k: dict[str, float] = field(default_factory=dict)
    # Deprecated: kept for persistence round-trip of older saves.
    zone_force_chase_until: dict[str, float] = field(default_factory=dict)
    shed: dict[str, float] = field(default_factory=dict)  # zone_id -> shed ts
    last_shed_action: float = 0.0
    # prefer_continuous leftover when the pack has drained to N=1
    # (None when the policy is off or no zone currently qualifies).
    anchor_zone: str | None = None
    anchor_since: float = 0.0
    # sibling-sustain: observed, ORDERED (rider_zone -> lead_zone -> [ewma
    # in-band ratio, samples]) evidence that a zone stays in-band via house
    # mixing while a specific sibling conditions. Opportunistic-only: never
    # forces a reverse-direction probe, purely accumulates from ticks where
    # the rider was already off/free-riding.
    sibling_sustain: dict[str, dict[str, tuple[float, int]]] = field(default_factory=dict)
    # Plant compression run clock (epoch s). Set on rising edge of
    # p_ac >= compression_floor; cleared after START_DEBOUNCE_S below the
    # floor (brief inverter dips do not reset min_on). Enforced against
    # this clock, not per-zone zone_since.
    plant_compress_since: float = 0.0
    plant_below_since: float = 0.0  # first sub-floor sample while run live
    # COP-timed efficiency band: hysteretic half-band widen (K) and direction
    # ('advance'|'defer'|'none'). Center stays fixed. Withdraw only after the
    # COP advantage falls below EXIT *and* every zone has crossed back inside
    # the unwidened band on the widen side — so a cool-advance bank cannot
    # snap the floor up under a room and look like a heat demand.
    cop_widen_k: float = 0.0
    cop_timing: str = "none"
    # Mode that engaged the widen (heat/cool); held across ticks so a false
    # opposite-mode flip cannot restretch the wrong edge while recovering.
    cop_widen_mode: str | None = None
    # Tevap-loading helpers: latched off after an overshoot until rooms
    # recover inside the unwidened far-edge buffer.
    tevap_blocked: bool = False
    tevap_active: set[str] = field(default_factory=set)
    # Transient (never persisted): last commanded mode per zone, so direction
    # and hub-Off reconciliation re-assert on intent change, not on a stale
    # pre-restart assumption about what the heads are doing.
    zone_last_cmd_mode: dict[str, str] = field(default_factory=dict)
    # Transient (never persisted): when each zone's signed depth last changed
    # by an issued command. Modulation waits a response time after it and
    # judges only evidence that arrived since; after a restart the clock is
    # adopted at the first tick (re-observe before stepping).
    zone_depth_changed_ts: dict[str, float] = field(default_factory=dict)
    # Transient (never persisted): the "seek lower" probe of a steady hold.
    # ``zone_hold_trim_k`` is the cumulative frozen-setpoint shift it has
    # issued, ``zone_seek_ts`` its last step (awaiting proof the compressor
    # kept running) and ``zone_seek_backoff_ts`` the last time the hold had
    # to give output back, after which the probe rests.
    zone_hold_trim_k: dict[str, float] = field(default_factory=dict)
    zone_seek_ts: dict[str, float] = field(default_factory=dict)
    zone_seek_backoff_ts: dict[str, float] = field(default_factory=dict)
    # Exact (depth, trim) before the pending probe, for an exact rollback,
    # and when the current hold was first seen (``zone_seek_seen_ts`` its
    # latest tick) so an inherited response clock cannot start a probe.
    zone_seek_prev: dict[str, tuple[float, float]] = field(default_factory=dict)
    # What the pending probe asked of the head (K between its reading and its
    # setpoint), and where such a probe last stopped the compressor:
    # (mode, when, gap).
    zone_seek_gap_k: dict[str, float] = field(default_factory=dict)
    zone_seek_cutoff: dict[str, tuple[str, float, float]] = field(default_factory=dict)
    zone_seek_hold_ts: dict[str, float] = field(default_factory=dict)
    zone_seek_seen_ts: dict[str, float] = field(default_factory=dict)

    # Timestamp fields guarded against clock discontinuities (see clamp_future).
    _TS_MAPS = (
        "zone_since",
        "zone_last_cmd",
        "zone_parked_since",
        "zone_last_park_probe",
        "zone_last_park_abort",
        "zone_last_cool",
        "zone_last_heat",
        "zone_fan_backoff",
        "window_suggest_since",
        "window_suggest_out_since",
        "shed",
        "zone_depth_changed_ts",
        "zone_seek_ts",
        "zone_seek_backoff_ts",
        "zone_seek_hold_ts",
        "zone_seek_seen_ts",
    )
    _TS_SCALARS = (
        "mode_since",
        "last_auto_since",
        "override_since",
        "regime_since",
        "anchor_since",
        "plant_compress_since",
        "plant_below_since",
        "last_shed_action",
    )

    def clamp_future(self, now: float) -> None:
        """Re-anchor timestamps from the future (backward clock jump) at ``now``.

        Guards then wait at most one guard length from detection instead of
        the size of the jump. Forward jumps need nothing: elapsed time only
        satisfies guards sooner.
        """
        for name in self._TS_MAPS:
            stamps = getattr(self, name)
            for key, ts in stamps.items():
                if ts > now:
                    stamps[key] = now
        for name in self._TS_SCALARS:
            if getattr(self, name) > now:
                setattr(self, name, now)
        for key, starts in self.zone_mode_changes.items():
            self.zone_mode_changes[key] = [min(t, now) for t in starts]
        for key, (since, dev) in self.zone_fan_ref.items():
            if since > now:
                self.zone_fan_ref[key] = (now, dev)

    def to_dict(self) -> dict:
        return {
            "mode": self.mode,
            "mode_since": self.mode_since,
            "mode_source": self.mode_source,
            "last_auto_mode": self.last_auto_mode,
            "last_auto_since": self.last_auto_since,
            "zone_on": dict(self.zone_on),
            "zone_since": dict(self.zone_since),
            "zone_track_delta": dict(self.zone_track_delta),
            "zone_parked_since": dict(self.zone_parked_since),
            "zone_last_park_probe": dict(self.zone_last_park_probe),
            "zone_park_probe_entry": dict(self.zone_park_probe_entry),
            "zone_park_margin": dict(self.zone_park_margin),
            "zone_last_park_abort": dict(self.zone_last_park_abort),
            "zone_park_ref": dict(self.zone_park_ref),
            "zone_park_preferred": dict(self.zone_park_preferred),
            "zone_head_depth_k": dict(self.zone_head_depth_k),
            "zone_force_chase_until": dict(self.zone_force_chase_until),
            "zone_fan": dict(self.zone_fan),
            "zone_fan_ref": {k: list(v) for k, v in self.zone_fan_ref.items()},
            "zone_fan_backoff": dict(self.zone_fan_backoff),
            "zone_last_cool": dict(self.zone_last_cool),
            "zone_last_heat": dict(self.zone_last_heat),
            "zone_mode_changes": {k: list(v) for k, v in self.zone_mode_changes.items()},
            "window_suggest_since": dict(self.window_suggest_since),
            "window_suggest_out_since": dict(self.window_suggest_out_since),
            "regime": self.regime,
            "regime_since": self.regime_since,
            "regime_mode": self.regime_mode,
            "anchor_zone": self.anchor_zone,
            "anchor_since": self.anchor_since,
            "plant_compress_since": self.plant_compress_since,
            "plant_below_since": self.plant_below_since,
            "cop_widen_k": self.cop_widen_k,
            "cop_timing": self.cop_timing,
            "cop_widen_mode": self.cop_widen_mode,
            "tevap_blocked": self.tevap_blocked,
            "tevap_active": sorted(self.tevap_active),
            "override_mode": self.override_mode,
            "override_since": self.override_since,
            "override_zone": self.override_zone,
            "sibling_sustain": {
                rider: {sib: [ratio, samples] for sib, (ratio, samples) in subs.items()}
                for rider, subs in self.sibling_sustain.items()
            },
        }

    @classmethod
    def from_dict(cls, data: dict) -> ControllerState:
        st = cls()
        st.mode = data.get("mode", MODE_OFF)
        st.mode_since = data.get("mode_since", 0.0)
        st.mode_source = str(data.get("mode_source", "model"))
        auto_mode = data.get("last_auto_mode")
        auto_since = finite_float(data.get("last_auto_since"), low=0.0)
        if auto_mode in (MODE_COOL, MODE_HEAT) and auto_since is not None:
            st.last_auto_mode = auto_mode
            st.last_auto_since = auto_since
        st.zone_on = dict(data.get("zone_on", {}))
        st.zone_since = dict(data.get("zone_since", {}))
        st.zone_track_delta = {
            str(k): float(v) for k, v in data.get("zone_track_delta", {}).items()
        }
        st.zone_parked_since = {
            str(k): float(v) for k, v in data.get("zone_parked_since", {}).items()
        }
        st.zone_last_park_probe = {
            str(k): float(v) for k, v in data.get("zone_last_park_probe", {}).items()
        }
        st.zone_park_probe_entry = {
            str(k): int(v) for k, v in data.get("zone_park_probe_entry", {}).items()
        }
        st.zone_park_margin = {
            str(k): float(v) for k, v in data.get("zone_park_margin", {}).items()
        }
        st.zone_last_park_abort = {
            str(k): float(v) for k, v in data.get("zone_last_park_abort", {}).items()
        }
        st.zone_park_ref = {str(k): float(v) for k, v in data.get("zone_park_ref", {}).items()}
        st.zone_park_preferred = {
            str(k): float(v) for k, v in data.get("zone_park_preferred", {}).items()
        }
        st.zone_head_depth_k = {
            str(k): float(v) for k, v in data.get("zone_head_depth_k", {}).items()
        }
        st.zone_force_chase_until = {
            str(k): float(v) for k, v in data.get("zone_force_chase_until", {}).items()
        }
        st.zone_fan = {str(k): bool(v) for k, v in data.get("zone_fan", {}).items()}
        st.zone_fan_ref = {
            str(k): (float(v[0]), float(v[1])) for k, v in data.get("zone_fan_ref", {}).items()
        }
        st.zone_fan_backoff = {
            str(k): float(v) for k, v in data.get("zone_fan_backoff", {}).items()
        }
        st.zone_last_cool = {str(k): float(v) for k, v in data.get("zone_last_cool", {}).items()}
        st.zone_last_heat = {str(k): float(v) for k, v in data.get("zone_last_heat", {}).items()}
        st.zone_mode_changes = {
            str(k): [float(t) for t in v] for k, v in data.get("zone_mode_changes", {}).items()
        }
        st.window_suggest_since = {
            str(k): float(v) for k, v in data.get("window_suggest_since", {}).items()
        }
        st.window_suggest_out_since = {
            str(k): float(v) for k, v in data.get("window_suggest_out_since", {}).items()
        }
        st.regime = str(data.get("regime", "cycling"))
        st.regime_since = float(data.get("regime_since", 0.0))
        rmode = data.get("regime_mode")
        st.regime_mode = str(rmode) if rmode in (MODE_HEAT, MODE_COOL) else None
        st.anchor_zone = data.get("anchor_zone")
        st.anchor_since = float(data.get("anchor_since", 0.0))
        st.plant_compress_since = float(data.get("plant_compress_since", 0.0))
        st.plant_below_since = float(data.get("plant_below_since", 0.0))
        st.cop_widen_k = max(0.0, float(data.get("cop_widen_k", 0.0)))
        timing = str(data.get("cop_timing", "none"))
        st.cop_timing = timing if timing in ("advance", "defer", "none") else "none"
        wmode = data.get("cop_widen_mode")
        st.cop_widen_mode = str(wmode) if wmode in (MODE_HEAT, MODE_COOL) else None
        if st.cop_widen_k <= 0.0 or st.cop_timing == "none":
            st.cop_widen_mode = None
        st.tevap_blocked = bool(data.get("tevap_blocked", False))
        st.tevap_active = {str(z) for z in data.get("tevap_active", [])}
        # An override timer is only meaningful with its zone: older saves
        # without one restart arbitration instead of transferring elapsed time.
        ozone = data.get("override_zone")
        omode = data.get("override_mode")
        if ozone is not None:
            st.override_zone = str(ozone)
            st.override_mode = str(omode) if omode in (MODE_HEAT, MODE_COOL) else None
            try:
                st.override_since = float(data.get("override_since", 0.0))
            except (TypeError, ValueError):
                st.override_zone, st.override_mode = None, None
        for rider, subs in data.get("sibling_sustain", {}).items():
            entry: dict[str, tuple[float, int]] = {}
            for sib, value in subs.items():
                try:
                    entry[str(sib)] = (float(value[0]), int(value[1]))
                except (TypeError, ValueError, IndexError):
                    continue
            if entry:
                st.sibling_sustain[str(rider)] = entry
        # Local import: head_depth depends on this module.
        from .head_depth import canonicalize_depths

        canonicalize_depths(st)
        return st


@dataclass(frozen=True)
class DirectionStatus:
    """Requested, elected and observed direction, reported separately (A2, §7)."""

    requested: str  # hub HVAC mode
    elected: str  # direction the controller acts in this sample
    source: str  # forced | model | fallback | override | dwell | manual
    observed_action: str | None  # every head's action; None = unknown/contradictory
    conflicts: tuple[str, ...] = ()  # zones with a head selected against ``elected``
    phase: Handoff | str = "clear"  # binding start interlock this sample
    blockers: tuple[str, ...] = ()  # heads holding a start back
    release_ts: float | None = None  # earliest release of the binding wait


class PlanReview(Protocol):
    """The planner's record of one decision (``planning.PlanReview``).

    Records stay independent of the planner: consumers that need the plan
    itself (advice) import ``planning``; everything else sees diagnostics.
    """

    def diagnostics(self) -> dict: ...


@dataclass
class Decision:
    """Controller output for one tick."""

    commands: list[Command]
    state: ControllerState
    diag: dict
    # Zones where opening a window would beat mechanical cooling right now.
    window_suggestions: list[str] = field(default_factory=list)
    direction: DirectionStatus | None = None
    # Zone → binding guard of a wanted transition that is being held.
    blocked: dict[str, GuardResult] = field(default_factory=dict)
    planning_review: PlanReview | None = None
