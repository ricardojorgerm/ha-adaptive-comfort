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

NIGHT_NORMAL = "normal"
NIGHT_QUIETER = "quieter"
NIGHT_SILENT = "silent"
NIGHT_OPTIONS = (NIGHT_NORMAL, NIGHT_QUIETER, NIGHT_SILENT)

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
    band_k: float = 0.6
    # The edge the outdoor mean excuses (cooler when cold, warmer when hot) reaches this far out.
    weather_band_k: float = 0.7
    min_on_min: float = 20.0
    min_off_min: float = 10.0
    contracted_kva: float = 3.45
    power_factor: float = 1.0
    shed_start_pct: float = 0.88
    shed_restore_pct: float = 0.75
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
    # Opt-in: run on at the lowest output instead of stopping a satisfied head,
    # so the compressor restarts as rarely as the load allows.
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
    # Per zone, 22:00-08:00: "normal" (absent), "quieter" or "silent" (``night``).
    zone_night_noise: dict[str, str] = field(default_factory=dict)
    # How far (K) an empty room may run past its band when that saves a restart.
    vacant_allowance_k: float = 1.0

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
    # now (index 0 = now).
    free_float: tuple[float, ...] = ()
    # The scorer's skill gate passed for this zone's passive forecast
    # (``planning.passive_gate``). The only forecast-trust input.
    free_float_trusted: bool = False
    draw_w: float | None = None  # learned total electrical draw of the zone
    enabled: bool = True
    # Physical conditioning direction of the head right now (MODE_COOL /
    # MODE_HEAT / None), independent of the house's dominant mode. Lets the
    # controller keep tracking a zone that is running out its minimum
    # runtime after the house has gone idle.
    head_mode: str | None = None
    # One observation per physical head (mirrors included). Device-frame
    # translation stays in the adapter; core reads selected direction,
    # availability, and the per-head re-anchor / saturation flags.
    heads: tuple[HeadObservation, ...] = ()
    # What each positive depth was seen to deliver: bin -> [ext_w, duty, n].
    park_margin_bins: dict[str, list[float]] = field(default_factory=dict)
    # Estimated standing heat load of the *zone* at current conditions
    # (W, >=0, sensed-room inflow x n_rooms).
    standing_load_w: float | None = None
    # Signed house-mixing heat flow into the sensed room at current
    # conditions: c_eff * k_mix * (T_house_other - T_zone), sensed-room /
    # per-head frame (W). Positive = heat flowing from the house into this
    # zone: whether a neighbour already covers this room.
    mixing_gain_w: float | None = None
    # Raw mixing coupling strength c_eff * k_mix (W/K).
    mixing_coupling_w_per_k: float | None = None
    # Distinct-report room evidence (spike screening, crossing confirmation,
    # trend). ``temp`` is its spike-free level; None means no history (tests,
    # restarts): readings then count as confirmed and trends are unknown.
    evidence: EvidenceView | None = None
    # Refrigerant-side coil temperature (°C) when a fresh sensor reports it.
    coil_c: float | None = None


@dataclass(frozen=True)
class ModeInputs:
    """Inputs that depend on the conditioning direction (plan M6).

    The adapter fills one record per direction before arbitration; the
    controller resolves the elected direction's record after selection, so
    a reversal never reuses the previous season's ledgers or loads. Missing
    keys mean "no evidence for this direction" (priors apply).
    """

    cop_by_band: Mapping[str, float] = field(default_factory=dict)
    # Zone id → zone-total standing load (W) in this direction.
    standing_load_w: Mapping[str, float] = field(default_factory=dict)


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
    # Recent qualified mean AC draw (W) in the elected direction
    # (power.DrawAverage); None until the window is covered.
    ac_draw_mean_w: float | None = None
    # Cautious draw (W) of a compressor start, learned from real starts.
    start_draw_w: float | None = None
    # Today's learned strategy (``strategy``); None follows ``prefer_continuous``.
    run_on: bool | None = None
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
    # Signed head depth (K): cool SP = internal + head_depth_k, heat
    # SP = internal - head_depth_k. Negative = chase track; 0 = zero-hold;
    # positive = frozen hold (HA/COP call it "park"). A chase whose internal
    # reading is unusable falls back to the drift translation of ``setpoint``.
    head_depth_k: float | None = None
    # Positive holds only: total distance (K) the frozen setpoint is asked to
    # sit from its anchor, when that differs from the depth
    # (``HeadSetting.offset_k``).
    hold_offset_k: float | None = None
    # Take a fresh reference for a positive hold from each head's reading.
    anchor: bool = False


@dataclass(frozen=True, slots=True)
class HeadSetting:
    """How far a room's heads are set from their own readings: the one setpoint value.

    ``depth_k`` is the signed depth (negative chases, positive holds) that
    learning, limits and entities use. ``trim_k`` shifts a positive hold
    further toward less output without changing its depth, so the hold can
    follow a head's falling reading. The two always change together; heads
    act only on their sum, ``offset_k``.
    """

    depth_k: float
    trim_k: float = 0.0

    @property
    def offset_k(self) -> float:
        return self.depth_k + self.trim_k


@dataclass(slots=True)
class ZoneState:
    """Controller memory of one room. ``None`` means never set or dropped.

    ``setting`` is written only through ``head_depth.HeadDepth`` and
    ``head_depth.release_hold``. Fields in ``_STORED`` survive a restart.
    """

    on: bool | None = None
    since: float | None = None  # last on/off transition
    last_cmd: float | None = None
    last_setpoint: float | None = None
    # Recent start / direction-change timestamps (plant start budget).
    mode_changes: list[float] | None = None
    last_heat: float | None = None  # warm-coil / residual clock
    last_cool: float | None = None  # coil-wet lockout
    # Last commanded mode, so direction and hub-Off reconciliation re-assert
    # on intent change, not on a stale pre-restart assumption.
    last_cmd_mode: str | None = None

    # Fan-only session (``fan_sharing``): start, (level, speed) it began from,
    # and when a run without measurable effect was abandoned.
    fan_since: float | None = None
    fan_ref: tuple[float, float] | None = None
    fan_backoff: float | None = None

    window_since: float | None = None
    # Last time the zone left the window-suggest pool; the grace clock is kept
    # across brief disqualification until this ages past WINDOW_GRACE_S.
    window_out_since: float | None = None

    setting: HeadSetting | None = None
    # When the setting last changed by an issued command, and the room reading
    # then. The tracker waits a response time after it and judges only evidence
    # that arrived since; after a restart it is adopted at the first tick.
    depth_changed_ts: float | None = None
    ref_temp: float | None = None
    # The last step to less output as (when, reading-to-setpoint gap it asked
    # for), and where one last stopped the compressor as (mode, when, gap).
    last_less: tuple[float, float] | None = None
    cutoff: tuple[str, float, float] | None = None
    flat_steps: int = 0  # steps to more output the reading never answered
    # Depth the running start was opened with, until the compressor answers, and
    # per mode the depth to open with next and when one last started nothing.
    start_trial: float | None = None
    start_depths: dict[str, tuple[float, float | None]] = field(default_factory=dict)
    # A start's frozen setpoint rests on a reading its own fan has yet to correct.
    opening: bool = False

    # Last (mode, when, level, speed) of the run, and per mode the hours of that
    # speed the room still moved after recent stops.
    pace: tuple[str, float, float, float] | None = None
    coast_h: dict[str, list[float]] = field(default_factory=dict)
    # (mode, level, K/h) the room was on when its heads started, until it leaves
    # that course, and per mode the seconds recent starts took to reach its sensor.
    start_course: tuple[str, float, float] | None = None
    delay_s: dict[str, list[float]] = field(default_factory=dict)

    covered_since: float | None = None  # a neighbour was given until a deadline
    paused_ts: float | None = None  # when a power limit, not a decision, turned it off

    @property
    def head_depth_k(self) -> float | None:
        return None if self.setting is None else self.setting.depth_k

    @property
    def park_margin(self) -> float | None:
        """The depth while it is positive (a hold), else None."""
        depth = self.head_depth_k
        return depth if depth is not None and depth > 0.0 else None

    def clamp_future(self, now: float) -> None:
        for name in _ZONE_CLOCKS:
            stamp = getattr(self, name)
            if stamp is not None and stamp > now:
                setattr(self, name, now)
        if self.mode_changes is not None:
            self.mode_changes = [min(t, now) for t in self.mode_changes]


# Timestamps guarded against a backward clock jump (``clamp_future``).
_ZONE_CLOCKS = (
    "since",
    "last_cmd",
    "last_cool",
    "last_heat",
    "fan_since",
    "fan_backoff",
    "covered_since",
    "paused_ts",
    "window_since",
    "window_out_since",
    "depth_changed_ts",
)


def _raw(value):
    return value


# Stored key -> (field, restore). The store keeps one map per field, as every
# released version reads and writes it; ``setting`` is restored separately.
_STORED = {
    "zone_on": ("on", _raw),
    "zone_since": ("since", _raw),
    "zone_park_ref": ("ref_temp", float),
    "zone_fan_since": ("fan_since", float),
    "zone_fan_start": ("fan_ref", lambda v: (float(v[0]), float(v[1]))),
    "zone_fan_backoff": ("fan_backoff", float),
    "zone_cutoff": ("cutoff", lambda v: (str(v[0]), float(v[1]), float(v[2]))),
    "zone_start_depths": (
        "start_depths",
        lambda v: {
            str(m): (float(d), None if ts is None else float(ts)) for m, (d, ts) in v.items()
        },
    ),
    "zone_coast_h": (
        "coast_h",
        lambda v: {str(m): [float(h) for h in hours] for m, hours in v.items()},
    ),
    "zone_delay_s": ("delay_s", lambda v: {str(m): [float(s) for s in d] for m, d in v.items()}),
    "zone_paused_ts": ("paused_ts", float),
    "zone_last_cool": ("last_cool", float),
    "zone_last_heat": ("last_heat", float),
    "zone_mode_changes": ("mode_changes", lambda v: [float(t) for t in v]),
    "window_suggest_since": ("window_since", float),
    "window_suggest_out_since": ("window_out_since", float),
}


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
    # One record per room. Read through ``zone``, which creates it.
    zones: dict[str, ZoneState] = field(default_factory=dict)
    regime: str = "cycling"  # 'ventilate' | 'continuous' | 'cycling'
    regime_since: float = 0.0
    regime_mode: str | None = None  # direction the regime dwell belongs to
    shed: dict[str, float] = field(default_factory=dict)  # zone_id -> shed ts
    last_shed_action: float = 0.0
    # Direction whose last run proved too strong at its lowest output (``house``).
    cycling: str | None = None
    # Recent compressor pauses (h) and the running one: how soon restarts follow.
    quiet_h: list[float] = field(default_factory=list)
    quiet_since: float = 0.0
    # Plant compression run clock (epoch s). Set on rising edge of
    # p_ac >= compression_floor; cleared after START_DEBOUNCE_S below the
    # floor (brief inverter dips do not reset min_on). Enforced against
    # this clock, not per-zone zone_since.
    plant_compress_since: float = 0.0
    plant_below_since: float = 0.0  # first sub-floor sample while run live
    plant_idle_since: float = 0.0  # heads on, proven no compression
    plant_resumed_ts: float = 0.0  # transient: when it last compressed again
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
    _TS_SCALARS = (
        "mode_since",
        "last_auto_since",
        "override_since",
        "regime_since",
        "quiet_since",
        "plant_idle_since",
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
        for zone in self.zones.values():
            zone.clamp_future(now)
        self.shed = {zid: min(ts, now) for zid, ts in self.shed.items()}
        for name in self._TS_SCALARS:
            if getattr(self, name) > now:
                setattr(self, name, now)

    def zone(self, zone_id: str) -> ZoneState:
        """This room's record, created empty on first use."""
        zone = self.zones.get(zone_id)
        if zone is None:
            zone = self.zones[zone_id] = ZoneState()
        return zone

    def zone_values(self, name: str) -> dict:
        """One field across rooms, only where it is set."""
        return {
            zid: value
            for zid, zone in self.zones.items()
            if (value := getattr(zone, name)) is not None
        }

    def to_dict(self) -> dict:
        return {
            "mode": self.mode,
            "mode_since": self.mode_since,
            "mode_source": self.mode_source,
            "last_auto_mode": self.last_auto_mode,
            "last_auto_since": self.last_auto_since,
            **{key: self.zone_values(name) for key, (name, _) in _STORED.items()},
            "zone_head_depth_k": self.zone_values("head_depth_k"),
            "zone_park_margin": self.zone_values("park_margin"),
            "regime": self.regime,
            "regime_since": self.regime_since,
            "regime_mode": self.regime_mode,
            "cycling": self.cycling,
            "quiet_h": list(self.quiet_h),
            "quiet_since": self.quiet_since,
            "plant_compress_since": self.plant_compress_since,
            "plant_below_since": self.plant_below_since,
            "cop_widen_k": self.cop_widen_k,
            "cop_timing": self.cop_timing,
            "cop_widen_mode": self.cop_widen_mode,
            "override_mode": self.override_mode,
            "override_since": self.override_since,
            "override_zone": self.override_zone,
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
        for key, (name, restore) in _STORED.items():
            for zid, value in data.get(key, {}).items():
                setattr(st.zone(str(zid)), name, restore(value))
        st.regime = str(data.get("regime", "cycling"))
        st.regime_since = float(data.get("regime_since", 0.0))
        rmode = data.get("regime_mode")
        st.regime_mode = str(rmode) if rmode in (MODE_HEAT, MODE_COOL) else None
        cycling = data.get("cycling")
        st.cycling = cycling if cycling in (MODE_HEAT, MODE_COOL) else None
        st.quiet_h = [h for h in map(finite_float, data.get("quiet_h", [])) if h is not None]
        st.quiet_since = float(data.get("quiet_since", 0.0))
        st.plant_compress_since = float(data.get("plant_compress_since", 0.0))
        st.plant_below_since = float(data.get("plant_below_since", 0.0))
        st.cop_widen_k = max(0.0, float(data.get("cop_widen_k", 0.0)))
        timing = str(data.get("cop_timing", "none"))
        st.cop_timing = timing if timing in ("advance", "defer", "none") else "none"
        wmode = data.get("cop_widen_mode")
        st.cop_widen_mode = str(wmode) if wmode in (MODE_HEAT, MODE_COOL) else None
        if st.cop_widen_k <= 0.0 or st.cop_timing == "none":
            st.cop_widen_mode = None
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
        st._restore_settings(data)
        return st

    def _restore_settings(self, data: dict) -> None:
        """Each room's depth. Older saves held a margin alone inside a hold session."""
        # Local import: head_depth depends on this module.
        from .head_depth import set_depth

        held = data.get("zone_parked_since", {})
        margins = {z: m for z, m in data.get("zone_park_margin", {}).items() if z in held}
        for zid, depth in (margins | data.get("zone_head_depth_k", {})).items():
            room = self.zone(str(zid))
            set_depth(room, HeadSetting(float(depth)), None, room.ref_temp)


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
