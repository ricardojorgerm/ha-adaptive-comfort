"""Closed-loop harness: the real ``controller.tick`` against ``OracleHouse``.

The harness is an adapter, not a model. It builds snapshots from what the
oracle's sensors and heads report (one ``HeadObservation`` per physical
head), executes each ``Command`` per head through the runtime's own
``head_frame.translate`` / ``annotate`` with that head's device limits, and
scores the oracle's *true* room air against the contemporaneous band.

Forecasts are pluggable. ``cold_start`` gives no trajectory (fallback
arbitration). ``OracleForecast`` is a labelled perfect-knowledge passive
forecast from a fork of the oracle, with an optional deterministic error.

``appliance_w`` puts another load on the contract, so shedding can be exercised.

``metered`` adds what the runtime derives from its meter and room sensors:
qualified compression evidence, the mean AC draw and room-report evidence.
The baseline is the house's true base load (a perfectly learned slot).
"""

from __future__ import annotations

import itertools
from bisect import bisect_right
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field

from custom_components.adaptive_comfort.core import controller
from custom_components.adaptive_comfort.core.heads import HeadObservation, HeadTarget
from custom_components.adaptive_comfort.core.power import (
    DrawAverage,
    ElectricalTracker,
    PowerSample,
)
from custom_components.adaptive_comfort.core.room_evidence import RoomEvidence
from custom_components.adaptive_comfort.core.simulator import (
    COOL,
    FAN_ONLY,
    HEAT,
    OFF,
    HeadCommand,
    HeadReading,
    HeadSpec,
    OracleHouse,
    Sample,
)
from custom_components.adaptive_comfort.core.source import Observation, Quality, Quantity
from custom_components.adaptive_comfort.core.types import (
    STATE_COOLING,
    STATE_FAN_ONLY,
    STATE_HEATING,
    STATE_STANDBY,
    Command,
    ControllerState,
    Decision,
    HouseSnapshot,
    Settings,
    ZoneSnapshot,
)
from custom_components.adaptive_comfort.head_frame import DeviceLimits, annotate, translate

EPOCH = 1_000_000.0
CONDITIONING = (HEAT, COOL)
POST_STOP_WINDOW_S = 1200.0
SIM_MODES = frozenset({OFF, HEAT, COOL, FAN_ONLY})
# Zone head state from its heads, in the runtime's precedence.
STATE_PRIORITY = (STATE_COOLING, STATE_HEATING, STATE_FAN_ONLY)

Band = tuple[float, float]


@dataclass(frozen=True)
class SimZone:
    """Integration zone: mirrored heads; ``rooms[0]`` carries the sensor."""

    zone_id: str
    heads: tuple[str, ...]
    rooms: tuple[str, ...]

    @property
    def sensed_room(self) -> str:
        return self.rooms[0]


# ----------------------------------------------------------------- forecasts

ZoneForecast = tuple[tuple[float, ...], bool]  # (hourly free float, trusted)
Forecaster = Callable[[OracleHouse, Sequence[SimZone]], dict[str, ZoneForecast]]


def cold_start(house: OracleHouse, zones: Sequence[SimZone]) -> dict[str, ZoneForecast]:
    """No fitted model: empty, untrusted trajectory."""
    return {zone.zone_id: ((), False) for zone in zones}


@dataclass
class OracleForecast:
    """Passive 24 h forecast of each sensed room from a fork of the truth.

    Perfect knowledge by construction (an upper bound for any learner).
    ``error_k_per_h`` adds a deterministic drift error for perturbation
    tests. Refreshed every ``period_s`` like the runtime's thermal cadence.
    """

    period_s: float = 600.0
    step_s: float = 900.0
    hours: int = 24
    error_k_per_h: float = 0.0
    trusted: bool = True
    _cache: tuple[OracleHouse, float, dict[str, ZoneForecast]] | None = field(
        default=None, repr=False
    )

    def __call__(self, house: OracleHouse, zones: Sequence[SimZone]) -> dict[str, ZoneForecast]:
        if self._cache is not None:
            cached_house, issued_s, cached = self._cache
            if cached_house is house and 0.0 <= house.t_s - issued_s < self.period_s:
                return cached
        free = house.passive_fork(max_substep_s=self.step_s)
        paths = {z.zone_id: [free.room_sensor_level(z.sensed_room)] for z in zones}
        for hour in range(1, self.hours):
            free.advance(3600.0)
            for zone in zones:
                level = free.room_sensor_level(zone.sensed_room)
                paths[zone.zone_id].append(level + self.error_k_per_h * hour)
        result = {zid: (tuple(path), self.trusted) for zid, path in paths.items()}
        self._cache = (house, house.t_s, result)
        return result


# ------------------------------------------------------------ command adapter


def device_limits(spec: HeadSpec) -> DeviceLimits:
    """What a simulated head accepts, as the runtime reads it from HA attributes."""
    return DeviceLimits(
        spec.setpoint_min_c, spec.setpoint_max_c, spec.setpoint_step_k, modes=SIM_MODES
    )


@dataclass
class CommandAdapter:
    """The runtime actuator's frame handling for oracle heads.

    Every target is delivered at once, so a hold's frozen reference is the
    last positive-depth target sent to that head (any other target drops it).
    """

    static_offset_k: Mapping[str, float] = field(default_factory=dict)  # drift fallback by mode
    limits: Mapping[str, DeviceLimits] = field(default_factory=dict)  # absent: HA defaults
    observations: dict[str, HeadObservation] = field(default_factory=dict)
    _targets: dict[str, HeadTarget] = field(default_factory=dict)
    _frozen: dict[str, HeadTarget] = field(default_factory=dict)

    def limits_for(self, head: str) -> DeviceLimits:
        return self.limits.get(head) or DeviceLimits(modes=SIM_MODES)

    def observe(self, head: str, reading: HeadReading, now_ts: float) -> HeadObservation:
        """Annotated observation of one head report (``state_since`` held while unchanged)."""
        previous = self.observations.get(head)
        unchanged = previous is not None and (previous.selected_mode, previous.reported_action) == (
            reading.mode,
            reading.action,
        )
        raw = HeadObservation(
            entity_id=head,
            available=True,
            selected_mode=reading.mode,
            reported_action=reading.action,
            observed_ts=now_ts,
            state_since=previous.state_since if unchanged else now_ts,
            internal_c=reading.internal_c,
            device_sp_c=reading.setpoint_c,
        )
        obs = annotate(raw, self._targets.get(head), self.limits_for(head))
        self.observations[head] = obs
        return obs

    def command(self, cmd: Command, obs: HeadObservation) -> HeadCommand | None:
        """Device command for one observed head; None when it cannot express ``cmd``."""
        head = obs.entity_id
        room_sp = cmd.setpoint if cmd.setpoint is not None else obs.internal_c
        fallback = room_sp + self.static_offset_k.get(cmd.hvac_mode, 0.0)
        target = translate(cmd, obs, self._frozen.get(head), self.limits_for(head), fallback)
        if target is None:
            return None
        self._targets[head] = target
        if target.frozen:
            self._frozen[head] = target
        else:
            self._frozen.pop(head, None)
        return HeadCommand(target.mode, setpoint_c=target.device_sp_c)

    def translate(self, cmd: Command, head: str, internal_c: float) -> HeadCommand | None:
        """``command`` for callers that hold only the head's internal reading."""
        return self.command(cmd, HeadObservation(head, True, None, None, 0.0, 0.0, internal_c))


# ---------------------------------------------------------------- closed loop


@dataclass(frozen=True)
class ZoneEdge:
    t_s: float
    mode: str  # commanded hvac_mode after this edge


class ClosedLoop:
    """Drive ``controller.tick`` against an oracle house."""

    def __init__(
        self,
        house: OracleHouse,
        zones: Sequence[SimZone],
        settings: Settings,
        *,
        t_rm: float,
        forecaster: Forecaster = cold_start,
        tick_s: float = 60.0,
        compression_floor_w: float = 75.0,
        adapter: CommandAdapter | None = None,
        metered: bool = False,
        appliance_w: Callable[[float], float] | None = None,
    ) -> None:
        self.appliance_w = appliance_w  # other load on the contract, by elapsed seconds
        self.house = house
        self.initial = house.fork()
        self.zones = {zone.zone_id: zone for zone in zones}
        self.settings = settings
        self.t_rm = t_rm
        self.forecaster = forecaster
        self.tick_s = tick_s
        self.compression_floor_w = compression_floor_w
        self.adapter = adapter or CommandAdapter(
            limits={name: device_limits(head.spec) for name, head in house.heads.items()}
        )
        self.metered = metered
        self.electrical = ElectricalTracker()
        self.draw = DrawAverage()
        self.evidence = {zid: RoomEvidence() for zid in self.zones}
        self.state = ControllerState()
        self.bands: list[tuple[float, dict[str, Band]]] = []
        self.edges: dict[str, list[ZoneEdge]] = {zid: [] for zid in self.zones}
        self.decisions: list[Decision] = []

    def snapshot(self) -> HouseSnapshot:
        house = self.house
        forecasts = self.forecaster(house, list(self.zones.values()))
        zones = [self._zone_snapshot(z, forecasts[z.zone_id]) for z in self.zones.values()]
        appliance = 0.0 if self.appliance_w is None else self.appliance_w(house.t_s)
        demand = house.base_load_w + house.electrical_w + appliance
        return HouseSnapshot(
            now_ts=EPOCH + house.t_s,
            local_hour=house.hour % 24.0,
            settings=self.settings,
            zones=zones,
            t_out=house.outdoor_reading(),
            t_rm=self.t_rm,
            p_grid=demand,
            shed_urgent=self.settings.shedding_enabled and demand > self.settings.limit_w,
            p_ac=house.electrical_w,
            compression_floor_w=self.compression_floor_w,
            forecast_hours=tuple(house.ambient_c(house.hour + h) for h in range(24)),
            **(self._meter(zones) if self.metered else {}),
        )

    def _meter(self, zones: Sequence[ZoneSnapshot]) -> dict:
        house, now = self.house, EPOCH + self.house.t_s
        watts = house.base_load_w + house.electrical_w
        evidence = self.electrical.observe(
            PowerSample(
                ts=now,
                grid=Observation("grid", Quantity.POWER, Quality.OK, now, watts, observed_ts=now),
                baseline_w=house.base_load_w,
                floor_w=self.compression_floor_w,
                conditioning=any(z.is_on for z in zones),
                head_modes=tuple(
                    (h.selected_mode, h.reported_action) for z in zones for h in z.heads
                ),
            )
        )
        self.draw.observe(now, self.state.mode, evidence.p_ac_w)
        return {
            "electrical": evidence,
            "compression_active": evidence.compressing,
            "ac_draw_mean_w": self.draw.mean_w(self.state.mode),
        }

    def _zone_snapshot(self, zone: SimZone, forecast: ZoneForecast) -> ZoneSnapshot:
        now_ts = EPOCH + self.house.t_s
        heads = tuple(
            self.adapter.observe(head, self.house.head_reading(head), now_ts) for head in zone.heads
        )
        states = {obs.operating_state for obs in heads}
        head_state = next((s for s in STATE_PRIORITY if s in states), STATE_STANDBY)
        head_mode = {STATE_COOLING: COOL, STATE_HEATING: HEAT}.get(head_state)
        free_float, free_float_trusted = forecast
        temp, view = self.house.room_reading(zone.sensed_room), None
        if self.metered:
            tracker = self.evidence[zone.zone_id]
            tracker.observe("room", now_ts, temp, 0.1, now_ts)
            view = tracker.view()
        return ZoneSnapshot(
            zone_id=zone.zone_id,
            name=zone.zone_id,
            n_rooms=len(zone.rooms),
            temp=temp,
            evidence=view,
            is_on=head_mode is not None,
            head_state=head_state,
            head_mode=head_mode,
            heads=heads,
            free_float=free_float,
            free_float_trusted=free_float_trusted,
        )

    def tick(self) -> Decision:
        decision = controller.tick(self.snapshot(), self.state)
        self.decisions.append(decision)
        self.bands.append((self.house.t_s, dict(decision.diag["bands"])))
        for cmd in decision.commands:
            zone = self.zones[cmd.zone_id]
            for head in zone.heads:
                head_cmd = self.adapter.command(cmd, self.adapter.observations[head])
                if head_cmd is not None:
                    self.house.command(head, head_cmd)
            edges = self.edges[cmd.zone_id]
            if not edges or edges[-1].mode != cmd.hvac_mode:
                edges.append(ZoneEdge(self.house.t_s, cmd.hvac_mode))
        return decision

    def run(self, duration_s: float, intervals: Iterable[float] | None = None) -> None:
        """Tick then advance; ``intervals`` overrides the regular tick spacing."""
        end = self.house.t_s + duration_s
        spacing = iter(intervals) if intervals is not None else None
        while end - self.house.t_s > 1e-9:
            self.tick()
            step = next(spacing) if spacing is not None else self.tick_s
            self.house.advance(min(step, end - self.house.t_s))

    def passive_baseline(self) -> OracleHouse:
        """Same initial state and duration with every head left off."""
        baseline = self.initial.passive_fork()
        baseline.advance(self.house.t_s - self.initial.t_s)
        return baseline

    def score(self, house: OracleHouse | None = None) -> HouseScore:
        house = house or self.house
        edges = self.edges if house is self.house else {}
        return score_house(house, self.zones.values(), self.bands, self.settings.target, edges)


# -------------------------------------------------------------------- metrics


@dataclass(frozen=True)
class RoomScore:
    room: str
    minutes_outside: float
    kh_cold: float
    kh_hot: float
    peak_below_k: float
    peak_above_k: float
    target_mae_k: float  # mean |T - user target|, independent of band policy
    mean_c: float

    @property
    def kh_outside(self) -> float:
        return self.kh_cold + self.kh_hot

    @property
    def peak_k(self) -> float:
        return max(self.peak_below_k, self.peak_above_k)


@dataclass(frozen=True)
class ZoneScore:
    zone_id: str
    rooms: tuple[RoomScore, ...]
    starts: int  # commanded off/fan -> heat/cool edges
    reversals: int  # commanded heat <-> cool changes
    delivered_wh: float  # signed true coil heat into the zone's rooms
    post_stop_excursion_k: float  # worst continued rise (heat) / fall (cool) after a stop

    @property
    def worst_room(self) -> RoomScore:
        return max(self.rooms, key=lambda r: (r.kh_outside, r.peak_k))


@dataclass(frozen=True)
class HouseScore:
    zones: dict[str, ZoneScore]
    hours: float
    energy_wh: float
    compressor_starts: int
    plant_reversals: int
    defrosts: int
    conflict_minutes: float
    delivered_cop: float | None  # true |delivered| / electrical (oracle only)

    @property
    def starts_per_hour(self) -> float:
        return self.compressor_starts / self.hours

    @property
    def kh_outside(self) -> float:
        return sum(r.kh_outside for z in self.zones.values() for r in z.rooms)

    @property
    def worst_room(self) -> RoomScore:
        return max(
            (z.worst_room for z in self.zones.values()), key=lambda r: (r.kh_outside, r.peak_k)
        )

    def effectiveness(self, baseline: HouseScore) -> float | None:
        """K·h outside the band avoided per kWh, against the passive baseline."""
        if self.energy_wh <= 0.0:
            return None
        return (baseline.kh_outside - self.kh_outside) / (self.energy_wh / 1000.0)


def band_at(timeline: Sequence[tuple[float, dict[str, Band]]], t_s: float, zone_id: str) -> Band:
    index = max(bisect_right([t for t, _ in timeline], t_s) - 1, 0)
    return timeline[index][1][zone_id]


def _positive_part(first: float, second: float, dt_s: float) -> tuple[float, float]:
    """Time (s) and integral (K·s) of max(0, x) for x linear across one step."""
    if first >= 0.0 and second >= 0.0:
        return (dt_s if first > 0.0 or second > 0.0 else 0.0), (first + second) / 2.0 * dt_s
    if first <= 0.0 and second <= 0.0:
        return 0.0, 0.0
    positive = max(first, second)
    fraction = positive / abs(second - first)
    return fraction * dt_s, positive * fraction * dt_s / 2.0


def score_room(
    history: Sequence[Sample], room: str, band_at: Callable[[float], Band], target: float
) -> RoomScore:
    """Exact integrals of the linearly interpolated true air against the band.

    The band in force at the start of each step applies to the whole step;
    the oracle records every integration substep, so steps are short.
    """
    outside_s = cold = hot = abs_err = total = 0.0
    peak_lo = peak_hi = 0.0
    for first, second in itertools.pairwise(history):
        dt_s = second.t_s - first.t_s
        lo, hi = band_at(first.t_s)
        t0, t1 = first.air[room], second.air[room]
        below_s, below = _positive_part(lo - t0, lo - t1, dt_s)
        above_s, above = _positive_part(t0 - hi, t1 - hi, dt_s)
        _, over = _positive_part(t0 - target, t1 - target, dt_s)
        _, under = _positive_part(target - t0, target - t1, dt_s)
        outside_s += below_s + above_s
        cold += below / 3600.0
        hot += above / 3600.0
        abs_err += over + under
        total += (t0 + t1) / 2.0 * dt_s
        peak_lo = max(peak_lo, lo - t0, lo - t1)
        peak_hi = max(peak_hi, t0 - hi, t1 - hi)
    span_s = history[-1].t_s - history[0].t_s
    return RoomScore(
        room, outside_s / 60.0, cold, hot, peak_lo, peak_hi, abs_err / span_s, total / span_s
    )


def post_stop_excursion(history: Sequence[Sample], room: str, edges: Sequence[ZoneEdge]) -> float:
    """Worst continued rise (after a heat stop) or fall (after a cool stop), K.

    Measured on true air over ``POST_STOP_WINDOW_S`` from the commanded stop,
    so command latency, coil and mass tails all count.
    """
    times = [s.t_s for s in history]
    worst = 0.0
    for before, after in itertools.pairwise(edges):
        if before.mode not in CONDITIONING or after.mode in CONDITIONING:
            continue
        start = bisect_right(times, after.t_s) - 1
        stop = bisect_right(times, after.t_s + POST_STOP_WINDOW_S)
        window = [s.air[room] for s in history[start:stop]]
        sign = 1.0 if before.mode == HEAT else -1.0
        worst = max(worst, max(sign * (t - window[0]) for t in window))
    return worst


def score_house(
    house: OracleHouse,
    zones: Iterable[SimZone],
    bands: Sequence[tuple[float, dict[str, Band]]],
    target: float,
    edges: Mapping[str, Sequence[ZoneEdge]],
) -> HouseScore:
    history = house.history
    scores: dict[str, ZoneScore] = {}
    for zone in zones:
        zone_edges = list(edges.get(zone.zone_id, ()))
        modes = [e.mode for e in zone_edges]
        directions = [m for m in modes if m in CONDITIONING]

        def zone_band(t_s: float, zone_id: str = zone.zone_id) -> Band:
            return band_at(bands, t_s, zone_id)

        scores[zone.zone_id] = ZoneScore(
            zone_id=zone.zone_id,
            rooms=tuple(score_room(history, room, zone_band, target) for room in zone.rooms),
            starts=sum(
                m in CONDITIONING and (i == 0 or modes[i - 1] not in CONDITIONING)
                for i, m in enumerate(modes)
            ),
            reversals=sum(a != b for a, b in itertools.pairwise(directions)),
            delivered_wh=sum(house.delivered_wh[room] for room in zone.rooms),
            post_stop_excursion_k=post_stop_excursion(history, zone.sensed_room, zone_edges),
        )
    hours = (history[-1].t_s - history[0].t_s) / 3600.0
    delivered = sum(abs(wh) for wh in house.delivered_wh.values())
    return HouseScore(
        zones=scores,
        hours=hours,
        energy_wh=house.energy_wh,
        compressor_starts=house.compressor_starts,
        plant_reversals=house.reversals,
        defrosts=house.defrosts,
        conflict_minutes=house.conflict_s / 60.0,
        delivered_cop=delivered / house.energy_wh if house.energy_wh > 0.0 else None,
    )
