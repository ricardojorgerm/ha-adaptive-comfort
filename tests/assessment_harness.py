"""Independent test oracle for the passive assessment.

Nothing here imports the assessment's measurement code or the core thermal
model: rooms are integrated with their own 1R1C physics, the passive
forecast is this oracle's closed-form free path, and compression evidence
comes from the real shared ``power.ElectricalTracker`` fed a simulated meter.
"""

from __future__ import annotations

import math
import random
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, fields, replace

from custom_components.adaptive_comfort.core.ambient import (
    AmbientEstimate,
    AmbientSource,
    ProbePhase,
)
from custom_components.adaptive_comfort.core.assessment_types import (
    AssessmentObservation,
    AssessmentTopology,
    Corroboration,
    CorroborationKind,
    EndReason,
    EnergyLedger,
    OperatingContext,
    PassiveForecast,
    PhaseDurations,
    RunEpisode,
    ZoneCovariates,
    ZoneObservation,
    ZoneOutcome,
    ZoneTopology,
)
from custom_components.adaptive_comfort.core.power import ElectricalTracker, PowerSample
from custom_components.adaptive_comfort.core.response import Direction
from custom_components.adaptive_comfort.core.source import Observation, Quality, Quantity

T0 = 1_750_000_000.0 - (1_750_000_000.0 % 86400.0)  # a UTC midnight
DAY = 86400.0
FORECAST_OFFSETS = tuple(float(s) for s in range(0, 4 * 3600 + 1, 900))


def ambient(ts: float, value: float, *, trusted: bool = True) -> AmbientEstimate:
    """A trusted measured estimate; only the fields the shared record declares."""
    values = {
        "value_c": value,
        "sigma_k": 0.3,
        "source": AmbientSource.WEATHER,
        "phase": ProbePhase.QUIET,
        "trusted": trusted,
        "synthetic": False,
        "new_evidence": True,
        "evidence_ts": ts,
        "slope_k_h": None,
        "probe_bias_k": 0.0,
        "ts": ts,
    }
    return AmbientEstimate(**{f.name: values.get(f.name) for f in fields(AmbientEstimate)})


def topology(
    rooms: Mapping[str, Sequence[str]],
    *,
    coil: bool = True,
    compressor: bool = False,
    model_version: str = "v1",
    electrical: str = "grid-composed",
    shared_coil: bool = False,
    served_rooms: Mapping[str, int] | None = None,
) -> AssessmentTopology:
    heads = [h for hs in rooms.values() for h in hs]
    coil_sources = {}
    if coil:
        coil_sources = {h: ("coil:shared" if shared_coil else f"coil:{h}") for h in heads}
    return AssessmentTopology(
        electrical_source=electrical,
        zones={
            z: ZoneTopology(
                sensor_source=f"sensor:{z}",
                heads=tuple(hs),
                volume_m3=40.0,
                served_rooms=(served_rooms or {}).get(z, 1),
                model_version=model_version,
            )
            for z, hs in rooms.items()
        },
        coil_sources=coil_sources,
        compressor_sources=(
            {CorroborationKind.COMPRESSOR_FREQUENCY: "odu:freq"} if compressor else {}
        ),
    )


def power_sample(ts: float, grid_w: float, baseline_w: float, conditioning: bool) -> PowerSample:
    return PowerSample(
        ts=ts,
        grid=Observation(
            source_id="grid",
            quantity=Quantity.POWER,
            quality=Quality.OK,
            received_ts=ts,
            value=grid_w,
        ),
        baseline_w=baseline_w,
        conditioning=conditioning,
    )


def free_path(
    temp_c: float,
    outdoor: Callable[[float], float],
    gain_w: Callable[[float], float],
    capacity_wh_k: float,
    ua_w_k: float,
    issued_ts: float,
) -> tuple[float, ...]:
    """Oracle free float (drive off) sampled at FORECAST_OFFSETS, midpoint steps."""
    out = []
    t = temp_c
    step = 450.0
    elapsed = 0.0
    for target in FORECAST_OFFSETS:
        while elapsed < target - 1e-9:
            mid = issued_ts + elapsed + step / 2.0
            t += step / 3600.0 * (ua_w_k * (outdoor(mid) - t) + gain_w(mid)) / capacity_wh_k
            elapsed += step
        out.append(t)
    return tuple(out)


# --------------------------------------------------------------------------- season oracle


@dataclass(frozen=True)
class Room:
    zone_id: str
    head: str
    capacity_wh_k: float = 2600.0
    ua_w_k: float = 60.0
    q_w: float = 2400.0  # delivered heat at full drive
    latency_s: float = 180.0
    solar_w: float = 300.0
    lift_k: float = 18.0  # coil minus room at full delivery
    sensor_sigma_k: float = 0.02


ROOMS = (
    Room("west", "w1"),
    Room("east", "e1", capacity_wh_k=2200.0, ua_w_k=50.0, q_w=2100.0, solar_w=150.0),
    Room("office", "o1", capacity_wh_k=1800.0, ua_w_k=45.0, q_w=1800.0, solar_w=400.0),
)


def healthy(_day: int, _zone: str) -> float:
    return 1.0


def no_load(_day: int) -> float:
    return 0.0


@dataclass(frozen=True)
class Season:
    """One synthetic season; every knob is an injected fact the oracle knows."""

    days: int = 40
    direction: Direction = Direction.HEAT
    rooms: tuple[Room, ...] = ROOMS
    outdoor_c: float = 6.0
    diurnal_k: float = 4.0
    drift_k_per_day: float = 0.0
    weather_sigma_k: float = 1.2
    setpoint_c: float = 21.0
    start_k: float = 0.5
    stop_k: float = 0.3
    min_on_s: float = 900.0
    min_off_s: float = 1800.0
    max_on_s: float = 7200.0
    baseline_w: float = 280.0
    baseline_error_w: float = 12.0
    meter_noise_w: float = 15.0
    fan_w: float = 25.0
    health: Callable[[int, str], float] = healthy  # delivery factor per day and room
    coil_health: Callable[[int, str], float] | None = None  # defaults to ``health``
    contamination_w: Callable[[int], float] = no_load  # unmetered load while running
    coil: bool = True
    compressor: bool = False
    counter: bool = False
    forecast_ua_error: float = 0.04
    gain_noise_w: float = 100.0  # unmodelled internal gains, new level every 4 h per room
    nuisance_w: Callable[[int, str], float] = lambda _day, _zone: 0.0  # e.g. a week of guests
    gap_days: tuple[int, ...] = ()
    seed: int = 11

    def cop(self, outdoor_c: float) -> float:
        if self.direction is Direction.HEAT:
            return max(1.8, 3.0 + 0.06 * (outdoor_c - 5.0))
        return max(1.8, 3.6 - 0.08 * (outdoor_c - 30.0))


@dataclass
class _RoomState:
    temp: float
    drive: float = 0.0  # lagged delivery fraction


@dataclass
class SeasonTruth:
    """What the oracle knows that the assessment must infer."""

    delivered_wh: dict[int, float] = field(default_factory=dict)  # day -> Wh
    electrical_wh: dict[int, float] = field(default_factory=dict)
    starts: int = 0


def simulate(season: Season, truth: SeasonTruth | None = None) -> Iterator[AssessmentObservation]:
    """Minute-by-minute observations of one synthetic season."""
    rng = random.Random(season.seed)
    sign = season.direction.sign
    rooms = season.rooms
    top = topology(
        {r.zone_id: (r.head,) for r in rooms}, coil=season.coil, compressor=season.compressor
    )
    weather = [0.0]
    for _ in range(season.days + 1):
        weather.append(0.7 * weather[-1] + rng.gauss(0.0, season.weather_sigma_k))
    clearness = [rng.uniform(0.15, 1.0) for _ in range(season.days + 1)]
    baseline_err = [rng.gauss(0.0, season.baseline_error_w) for _ in range(season.days + 1)]
    forecast_err = {r.zone_id: 1.0 + rng.uniform(-1, 1) * season.forecast_ua_error for r in rooms}
    blocks = (season.days + 1) * 6
    occupancy = {
        r.zone_id: [rng.gauss(0.0, season.gain_noise_w) for _ in range(blocks)] for r in rooms
    }

    def outdoor(ts: float) -> float:
        x = (ts - T0) / DAY
        d = min(int(x), season.days)
        w = weather[d] + (x - d) * (weather[d + 1] - weather[d])
        hour = (x % 1.0) * 24.0
        return (
            season.outdoor_c
            + season.drift_k_per_day * x
            + w
            + season.diurnal_k * math.sin(2 * math.pi * (hour - 9.0) / 24.0)
        )

    def solar(room: Room) -> Callable[[float], float]:
        def gain(ts: float) -> float:
            x = (ts - T0) / DAY
            hour = (x % 1.0) * 24.0
            if not 7.0 <= hour <= 19.0:
                return 0.0
            return (
                room.solar_w
                * clearness[min(int(x), season.days)]
                * math.sin(math.pi * (hour - 7.0) / 12.0)
            )

        return gain

    gains = {r.zone_id: solar(r) for r in rooms}
    state = {r.zone_id: _RoomState(season.setpoint_c + rng.uniform(-0.3, 0.3)) for r in rooms}
    tracker = ElectricalTracker()
    on = False
    since = T0 - season.min_off_s
    counter_wh = 0.0
    first = True
    for i in range(season.days * 1440):
        ts = T0 + 60.0 * i
        day = i // 1440
        hour = (i % 1440) / 60.0
        t_out = outdoor(ts)
        # thermostat of the oracle house (never the system under test)
        temps = {z: s.temp for z, s in state.items()}
        below = [sign * (season.setpoint_c - t) > season.start_k for t in temps.values()]
        satisfied = all(sign * (t - season.setpoint_c) > season.stop_k for t in temps.values())
        if not on and ts - since >= season.min_off_s and any(below):
            on, since = True, ts
            if truth:
                truth.starts += 1
        elif on and ts - since >= season.min_on_s and (satisfied or ts - since >= season.max_on_s):
            on, since = False, ts
        p_ac = 0.0
        delivered = 0.0
        for r in rooms:
            s = state[r.zone_id]
            s.drive += (float(on) - s.drive) * (1.0 - math.exp(-60.0 / r.latency_s))
            q = sign * season.health(day, r.zone_id) * r.q_w * s.drive
            delivered += abs(q) / 60.0
            p_ac += r.q_w * s.drive / season.cop(t_out) + (season.fan_w if on else 0.0)
            unmodelled = occupancy[r.zone_id][i // 240] + season.nuisance_w(day, r.zone_id)
            s.temp += (r.ua_w_k * (t_out - s.temp) + q + gains[r.zone_id](ts) + unmodelled) / (
                r.capacity_wh_k * 60.0
            )
        if truth is not None:
            truth.delivered_wh[day] = truth.delivered_wh.get(day, 0.0) + delivered
            truth.electrical_wh[day] = truth.electrical_wh.get(day, 0.0) + p_ac / 60.0
        counter_wh += p_ac / 60.0
        if day in season.gap_days:
            first = True
            continue
        extra = season.contamination_w(day) if on else 0.0
        grid = season.baseline_w + p_ac + extra + rng.gauss(0.0, season.meter_noise_w)
        evidence = tracker.observe(
            power_sample(ts, grid, season.baseline_w + baseline_err[day], on)
        )
        zones = {}
        for r in rooms:
            s = state[r.zone_id]
            measured = round((s.temp + rng.gauss(0.0, r.sensor_sigma_k)) / 0.05) * 0.05
            passive = None
            if not on and s.drive < 0.02:
                passive = PassiveForecast(
                    issued_ts=ts,
                    model_version="v1",
                    offsets_s=FORECAST_OFFSETS,
                    temps_c=free_path(
                        measured,
                        outdoor,
                        gains[r.zone_id],
                        r.capacity_wh_k,
                        r.ua_w_k * forecast_err[r.zone_id],
                        ts,
                    ),
                    sigma_k=tuple(0.04 + 0.06 * o / 3600.0 for o in FORECAST_OFFSETS),
                    trusted=True,
                    skill_mae_k=0.1,
                    delivery_latency_s=r.latency_s,
                    capacity_wh_per_k=r.capacity_wh_k,
                    loss_w_per_k=r.ua_w_k * forecast_err[r.zone_id],
                    scale_anchored=True,
                )
            zones[r.zone_id] = ZoneObservation(
                zone_id=r.zone_id,
                temp_c=measured,
                temp_valid=True,
                temp_source=f"sensor:{r.zone_id}",
                temp_sigma_k=r.sensor_sigma_k,
                passive=passive,
                latent_w=0.0 if season.direction is Direction.COOL else None,
                latent_verified=season.direction is Direction.COOL,
            )
        corroboration = []
        if season.coil:
            for r in rooms:
                health = (season.coil_health or season.health)(day, r.zone_id)
                s = state[r.zone_id]
                corroboration.append(
                    Corroboration(
                        CorroborationKind.COIL_TEMP,
                        f"coil:{r.head}",
                        s.temp + sign * r.lift_k * health * s.drive + rng.gauss(0.0, 0.2),
                        head_id=r.head,
                    )
                )
        if season.compressor:
            drive = sum(state[r.zone_id].drive for r in rooms) / len(rooms)
            corroboration.append(
                Corroboration(
                    CorroborationKind.COMPRESSOR_FREQUENCY,
                    "odu:freq",
                    (30.0 + 40.0 * drive) if on else 0.0,
                )
            )
        heads = frozenset(r.head for r in rooms) if on else frozenset()
        yield AssessmentObservation(
            ts=ts,
            local_day=day,
            local_hour=hour,
            topology=top,
            electrical=evidence,
            context=OperatingContext(direction=season.direction, active_heads=heads),
            zones=zones,
            ambient=ambient(ts, t_out + rng.gauss(0.0, 0.2)),
            solar_clearness=clearness[day],
            corroboration=tuple(corroboration),
            counter_wh=math.floor(counter_wh / 100.0) * 100.0 if season.counter else None,
            p_sigma_w=season.baseline_error_w,
            restarted=first,
        )
        first = False


# --------------------------------------------------------------------------- scripted streams


@dataclass(frozen=True)
class Phase:
    """A scripted stretch: power, heads and room behaviour held for ``minutes``."""

    minutes: int
    p_ac_w: float = 0.0
    heads: frozenset[str] = frozenset()
    lift_k_per_h: float = 0.0  # delivered rate beyond the passive path (after latency)
    fan_only: frozenset[str] = frozenset()
    window_open: bool = False
    forecast: bool = True
    restarted: bool = False
    direction: Direction | None = None
    coil_lift_k: float | None = None  # coil minus room while compressing
    defrost: bool = False
    counter_reset: bool = False
    extra: Mapping[str, object] = field(default_factory=dict)


class Script:
    """Deterministic stream with closed-form temperatures and real debounce.

    Passive drift is ``-passive_k_per_h`` (heat) per room; while heads run
    the room additionally gains ``lift_k_per_h`` after ``latency_s``. The
    passive forecast is the exact free path, so the expected excess at a
    horizon is known in closed form.
    """

    def __init__(
        self,
        rooms: Mapping[str, Sequence[str]] | None = None,
        *,
        direction: Direction = Direction.HEAT,
        passive_k_per_h: float = 0.6,
        latency_s: float = 120.0,
        baseline_w: float = 250.0,
        start_ts: float = T0 + 8 * 3600.0,
        top: AssessmentTopology | None = None,
        residual_noise: Callable[[int], float] | None = None,
    ) -> None:
        self.rooms = dict(rooms or {"west": ("w1",), "east": ("e1",)})
        self.direction = direction
        self.passive = passive_k_per_h
        self.latency = latency_s
        self.baseline = baseline_w
        self.ts = start_ts
        self.top = top or topology(self.rooms)
        self.tracker = ElectricalTracker()
        self.temps = dict.fromkeys(self.rooms, 21.0)
        self.on_since: float | None = None
        self.counter = 0.0
        self.noise = residual_noise or (lambda _i: 0.0)
        self.n = 0
        self.direction_override: Direction | None = None

    def run(self, *phases: Phase) -> list[AssessmentObservation]:
        out = []
        for phase in phases:
            for _ in range(phase.minutes):
                out.append(self.step(phase))
        return out

    def step(self, phase: Phase) -> AssessmentObservation:
        sign = self.direction.sign
        ts = self.ts
        compressing = phase.p_ac_w > 0 and bool(phase.heads)
        if compressing and self.on_since is None:
            self.on_since = ts
        elif not compressing:
            self.on_since = None
        delivering = self.on_since is not None and ts - self.on_since >= self.latency
        evidence = self.tracker.observe(
            power_sample(
                ts,
                self.baseline + phase.p_ac_w + self.noise(self.n),
                self.baseline,
                bool(phase.heads),
            )
        )
        self.counter += phase.p_ac_w / 60.0
        zones = {}
        corroboration = []
        for z, heads in self.rooms.items():
            temp = self.temps[z]
            passive = None
            if phase.forecast:
                passive = PassiveForecast(
                    issued_ts=ts,
                    model_version=self.top.zones[z].model_version,
                    offsets_s=FORECAST_OFFSETS,
                    temps_c=tuple(
                        temp - sign * self.passive * o / 3600.0 for o in FORECAST_OFFSETS
                    ),
                    sigma_k=tuple(0.03 + 0.05 * o / 3600.0 for o in FORECAST_OFFSETS),
                    trusted=True,
                    skill_mae_k=0.08,
                    delivery_latency_s=self.latency,
                    capacity_wh_per_k=2000.0,
                    loss_w_per_k=50.0,
                    scale_anchored=True,
                )
            zones[z] = ZoneObservation(
                zone_id=z,
                temp_c=temp,
                temp_valid=True,
                temp_source=f"sensor:{z}",
                window_open=phase.window_open,
                passive=passive,
                **phase.extra.get(z, {}),
            )
            for h in heads:
                if h in self.top.coil_sources:
                    lift = (phase.coil_lift_k or 15.0) if compressing and h in phase.heads else 0.0
                    corroboration.append(
                        Corroboration(
                            CorroborationKind.COIL_TEMP,
                            self.top.coil_sources[h],
                            temp + sign * lift,
                            head_id=h,
                        )
                    )
            rate = -sign * self.passive + (sign * phase.lift_k_per_h if delivering else 0.0)
            if any(h in phase.heads for h in heads) or not phase.heads:
                self.temps[z] = temp + rate / 60.0
            else:
                self.temps[z] = temp - sign * self.passive / 60.0
        for kind, source in self.top.compressor_sources.items():
            corroboration.append(Corroboration(kind, source, 50.0 if compressing else 0.0))
        direction = phase.direction if phase.direction is not None else self.direction
        obs = AssessmentObservation(
            ts=ts,
            local_day=int((ts - T0) // DAY),
            local_hour=((ts - T0) % DAY) / 3600.0,
            topology=self.top,
            electrical=evidence,
            context=OperatingContext(
                direction=direction,
                active_heads=phase.heads,
                fan_only_heads=phase.fan_only,
                defrost_suspected=phase.defrost,
            ),
            zones=zones,
            ambient=ambient(ts, 5.0),
            solar_clearness=0.5,
            corroboration=tuple(corroboration),
            counter_wh=self.counter,
            counter_reset_unresolved=phase.counter_reset,
            p_sigma_w=10.0,
            restarted=phase.restarted,
        )
        self.ts += 60.0
        self.n += 1
        return obs


def quiet(minutes: int, **kw) -> Phase:
    return Phase(minutes, **kw)


def running(minutes: int, heads: Sequence[str] = ("w1", "e1"), **kw) -> Phase:
    kw.setdefault("p_ac_w", 1200.0)
    kw.setdefault("lift_k_per_h", 1.8)
    return Phase(minutes, heads=frozenset(heads), **kw)


def with_evidence(obs: AssessmentObservation, **changes) -> AssessmentObservation:
    """Same sample with altered electrical evidence fields."""
    return replace(obs, electrical=replace(obs.electrical, **changes))


# --------------------------------------------------------------------------- synthetic episodes


def make_episode(
    episode_id: int,
    day: int,
    *,
    hour: float = 8.0,
    ambient_c: float = 5.0,
    excess: Mapping[str, float] | None = None,
    coil: Mapping[str, float] | None = None,
    energy_wh: float = 640.0,
    load: float = 0.6,
    room_c: float = 20.6,
    direction: Direction = Direction.HEAT,
    heads: tuple[str, ...] = ("e1", "w1"),
    compressor_hz: float | None = None,
    zone_marks: Mapping[str, frozenset] | None = None,
    marks: frozenset = frozenset(),
    model_delivery_wh: float | None = None,
) -> RunEpisode:
    """A closed episode with chosen outcomes (cohort and tracker tests)."""
    excess = excess if excess is not None else {"west": 0.9, "east": 0.9}
    coil = coil if coil is not None else dict.fromkeys(excess, 15.0)
    start = T0 + day * DAY + hour * 3600.0
    zones = {
        z: ZoneOutcome(
            zone_id=z,
            covariates=ZoneCovariates(
                room_c=room_c,
                start_load_k_per_h=load,
                depth_k=None,
                door_open=True,
                humidity_ratio=None,
            ),
            marks=(zone_marks or {}).get(z, frozenset()),
            excess_k={15: e / 2.0, 30: e},
            excess_sigma_k={15: 0.04, 30: 0.05},
            curve_k=(0.0, e / 3.0, 2 * e / 3.0, e),
            time_to_useful_s=360.0,
            peak_k=e * 2,
            peak_s=3600.0,
            area_k_h=e,
            model_delivery_wh=model_delivery_wh,
            coil_lift_k=coil.get(z),
            coil_delay_s=60.0,
            scale_anchored=model_delivery_wh is not None,
            model_version="v1",
        )
        for z, e in excess.items()
    }
    return RunEpisode(
        episode_id=episode_id,
        start_ts=start,
        stop_ts=start + 3600.0,
        end_ts=start + 5400.0,
        end_reason=EndReason.TAIL_COMPLETE,
        local_day=day,
        local_hour=hour,
        direction=direction,
        heads=heads,
        fans=(),
        fan_only=(),
        unmapped_heads=(),
        shed=False,
        manual=False,
        ambient_c=ambient_c,
        solar_clearness=0.5,
        latency_s=120.0,
        marks=marks,
        marked_s={},
        marked_wh={},
        phases=PhaseDurations(
            pre_quiet_s=2400.0,
            startup_s=360.0,
            on_s=3600.0,
            cycling_off_s=0.0,
            cycles=0,
            tail_s=1800.0,
            gap_s=0.0,
        ),
        energy=EnergyLedger(
            qualified=True,
            on_wh=energy_wh * 2,
            tail_wh=0.0,
            at_horizon_wh={15: energy_wh / 2, 30: energy_wh},
            sigma_wh={15: 3.0, 30: 5.0},
            pre_load_w=0.0,
            min_residual_w=0.0,
        ),
        zones=zones,
        compressor_hz=compressor_hz,
    )


class EpisodeFeed:
    """Days of synthetic episodes with day-level noise and chosen health."""

    def __init__(self, seed: int = 5, zones: Sequence[str] = ("west", "east")) -> None:
        self.rng = random.Random(seed)
        self.zones = tuple(zones)
        self.next_id = 1

    def day(
        self,
        day: int,
        *,
        n: int = 4,
        health: Mapping[str, float] | None = None,
        coil_health: Mapping[str, float] | None = None,
        energy_factor: float = 1.0,
        hz: float | None = None,
        **kw,
    ) -> list[RunEpisode]:
        out = []
        base_ambient = kw.pop("ambient_c", 5.0)
        day_shift = self.rng.gauss(0.0, 0.04)
        for k in range(n):
            hour = 6.0 + k * (12.0 / max(1, n - 1))
            noise = {z: self.rng.gauss(0.0, 0.05) for z in self.zones}
            health_ = health or {}
            coil_ = coil_health or {}
            out.append(
                make_episode(
                    self.next_id,
                    day,
                    hour=hour,
                    ambient_c=base_ambient + self.rng.uniform(-1.0, 1.0),
                    excess={
                        z: 0.9 * health_.get(z, 1.0) * (1.0 + day_shift + noise[z])
                        for z in self.zones
                    },
                    coil={z: 15.0 * coil_.get(z, 1.0) + self.rng.gauss(0, 0.3) for z in self.zones},
                    energy_wh=640.0 * energy_factor * (1.0 + self.rng.gauss(0.0, 0.03)),
                    load=0.6 + self.rng.uniform(-0.2, 0.2),
                    compressor_hz=None if hz is None else hz + self.rng.gauss(0.0, 1.0),
                    **kw,
                )
            )
            self.next_id += 1
        return out
