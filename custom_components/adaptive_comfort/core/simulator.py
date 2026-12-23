"""Synthetic houses used by the test suite.

``SimRoom`` / ``SimHouse``
    Legacy 1R1C ground truth. Rooms follow the same physics the estimator
    assumes, so estimator tests can check that known parameters are
    recovered.

``OracleHouse``
    Independent stateful oracle for closed-loop and planning tests. It is a
    generic lumped conductance network (room air, optional slow mass, one
    refrigerant-coil node per head) advanced implicitly, driven by inverter
    heads with their own hysteretic thermostat on a coil-contaminated
    internal sensor, a shared plant with start delay, ramp, capacity
    saturation, anti-short-cycle, single-direction arbitration and
    defrost-like interruptions, and room/outdoor sensors with placement
    bias, lag, resolution and seeded noise. Delivery delay, post-run tails
    and head sensor bias emerge from coil storage rather than from fitted
    offsets.

    It deliberately imports nothing from the integration. Tests compare the
    production model and controller against it, never against themselves.
    It is a test boundary only: production modules must not import it.

Units: temperatures °C, differences K, power W, energy Wh, capacity Wh/K,
conductance W/K, clocks in s. Positive heat enters a node.
"""

from __future__ import annotations

import copy
import math
import random
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field


def sinusoidal_outdoor(hour: float, mean: float = 18.0, amplitude: float = 6.0) -> float:
    """Diurnal outdoor temperature peaking mid-afternoon (15h)."""
    return mean + amplitude * math.cos(2.0 * math.pi * (hour - 15.0) / 24.0)


@dataclass
class SimRoom:
    """Ground truth for one room.

    ``OracleHouse`` reuses a room as its envelope description: air capacity
    ``c_eff_wh_per_k``, outdoor conductance ``ua_out_w_per_k``, gains
    ``gain_w`` and the optional slow ``mass_*`` node. ``temp`` is then only
    the initial air and mass temperature; the legacy head fields (``cop``,
    ``draw_w``, ``duty``, ``hvac_*``) apply to ``SimHouse`` alone.
    """

    name: str
    k: float = 0.3  # air-exchange coupling [1/h]
    volume_m3: float = 30.0
    furniture_factor: float = 4.0
    solar_amplitude: float = 0.4  # K/h peak of diurnal gain
    solar_peak_hour: float = 14.0
    internal_gain: float = 0.05  # K/h constant gain (electronics, heat soak)
    cop: float = 3.2
    draw_w: float = 700.0  # electrical draw of this room's head at full duty
    temp: float = 22.0
    hvac_on: bool = False
    hvac_mode: str = "cool"
    duty: float = 1.0  # inverter modulation 0..1
    mass_wh_per_k: float = 0.0  # slow fabric node; 0 keeps a single air node
    mass_ua_w_per_k: float = 0.0  # air <-> mass conductance

    @property
    def c_eff_wh_per_k(self) -> float:
        return 0.34 * self.volume_m3 * self.furniture_factor

    @property
    def ua_out_w_per_k(self) -> float:
        return self.k * self.c_eff_wh_per_k

    def q_disturbance(self, hour: float) -> float:
        solar = self.solar_amplitude * max(
            0.0, math.cos(2.0 * math.pi * (hour - self.solar_peak_hour) / 24.0)
        )
        return self.internal_gain + solar

    def gain_w(self, hour: float) -> float:
        return self.q_disturbance(hour) * self.c_eff_wh_per_k

    def set_thermostat(self, setpoint: float) -> None:
        """Emulate the head's internal proportional (inverter) thermostat."""
        if self.hvac_mode == "cool":
            error = self.temp - setpoint
        else:
            error = setpoint - self.temp
        self.duty = min(max(error / 1.0 + 0.2, 0.0), 1.0)
        self.hvac_on = self.duty > 0.02

    def step(self, t_out: float, hour: float, dt_h: float) -> float:
        """Advance one step; returns electrical power drawn [W]."""
        q_hvac_w = 0.0
        p_elec = 0.0
        if self.hvac_on:
            sign = 1.0 if self.hvac_mode == "heat" else -1.0
            q_hvac_w = sign * self.cop * self.draw_w * self.duty
            p_elec = self.draw_w * self.duty
        dtdt = (
            self.k * (t_out - self.temp) + self.q_disturbance(hour) + q_hvac_w / self.c_eff_wh_per_k
        )
        self.temp += dtdt * dt_h
        return p_elec


@dataclass
class SimHouse:
    rooms: list[SimRoom]
    outdoor_mean: float = 18.0
    outdoor_amplitude: float = 6.0
    base_load_w: float = 250.0
    noise_k: float = 0.0  # stddev of temperature sensor noise
    seed: int = 42
    hour: float = 0.0
    rng: random.Random = field(init=False)

    def __post_init__(self) -> None:
        self.rng = random.Random(self.seed)

    def t_out(self, hour: float | None = None) -> float:
        return sinusoidal_outdoor(
            self.hour if hour is None else hour, self.outdoor_mean, self.outdoor_amplitude
        )

    def base_load(self) -> float:
        # Simple morning/evening bumps on top of a constant floor.
        h = self.hour % 24.0
        bump = 150.0 if 7.0 <= h <= 9.0 or 19.0 <= h <= 22.0 else 0.0
        return self.base_load_w + bump

    def step(self, dt_h: float) -> dict:
        """Advance the whole house; returns observations for this instant."""
        t_out = self.t_out()
        p_ac = sum(room.step(t_out, self.hour, dt_h) for room in self.rooms)
        self.hour += dt_h
        p_grid = self.base_load() + p_ac
        return {
            "hour": self.hour % 24.0,
            "t_out": t_out,
            "p_grid": p_grid,
            "p_ac": p_ac,
            "temps": {
                room.name: room.temp + self.rng.gauss(0.0, self.noise_k) for room in self.rooms
            },
        }


# --------------------------------------------------------------------------- oracle

OFF = "off"
HEAT = "heat"
COOL = "cool"
FAN_ONLY = "fan_only"
OUTDOOR = "outdoor"  # boundary node name

Link = tuple[str, str, float]  # (node, node or boundary, conductance W/K)


def _relax(value: float, target: float, dt_s: float, tau_s: float) -> float:
    """Exact first-order response over ``dt_s`` (sampling-interval invariant)."""
    if tau_s <= 0.0:
        return target
    return target + (value - target) * math.exp(-dt_s / tau_s)


def _quantize(value: float, step: float) -> float:
    return round(value / step) * step if step > 0.0 else value


def _solve(a: list[list[float]], b: list[float]) -> list[float]:
    """Gaussian elimination; network matrices are symmetric diagonally dominant."""
    n = len(b)
    for k in range(n):
        pivot = a[k][k]
        row_k = a[k]
        for r in range(k + 1, n):
            factor = a[r][k] / pivot
            if factor == 0.0:
                continue
            row_r = a[r]
            for c in range(k, n):
                row_r[c] -= factor * row_k[c]
            b[r] -= factor * b[k]
    x = [0.0] * n
    for k in range(n - 1, -1, -1):
        x[k] = (b[k] - sum(a[k][c] * x[c] for c in range(k + 1, n))) / a[k][k]
    return x


class ThermalNetwork:
    """Lumped RC network advanced with backward Euler.

    Unconditionally stable. Every link enters both endpoint rows with the
    same post-step temperatures, so the stored energy of a closed
    sub-network is conserved exactly and link flows computed afterwards
    close the energy balance. Boundary nodes have prescribed temperatures.
    """

    def __init__(self) -> None:
        self.capacity: dict[str, float] = {}
        self.temp: dict[str, float] = {}

    def add_node(self, name: str, capacity_wh_per_k: float, temp: float) -> None:
        if capacity_wh_per_k <= 0.0:
            raise ValueError(f"{name}: capacity must be positive")
        self.capacity[name] = capacity_wh_per_k
        self.temp[name] = temp

    def stored_wh(self, reference_c: float = 0.0) -> float:
        return sum(c * (self.temp[n] - reference_c) for n, c in self.capacity.items())

    def flow_w(self, into: str, other: str, conductance: float, boundary: Mapping) -> float:
        """Heat flow into ``into`` across one link at the current temperatures."""
        far = self.temp[other] if other in self.temp else boundary[other]
        return conductance * (far - self.temp[into])

    def step(
        self,
        dt_h: float,
        links: Iterable[Link],
        boundary: Mapping[str, float],
        sources_w: Mapping[str, float],
    ) -> None:
        index = {name: i for i, name in enumerate(self.capacity)}
        size = len(index)
        a = [[0.0] * size for _ in range(size)]
        b = [0.0] * size
        for name, i in index.items():
            c_dt = self.capacity[name] / dt_h
            a[i][i] = c_dt
            b[i] = c_dt * self.temp[name] + sources_w.get(name, 0.0)
        for first, second, conductance in links:
            ends = (
                (index.get(first), index.get(second), second),
                (index.get(second), index.get(first), first),
            )
            for row, col, far in ends:
                if row is None:
                    continue
                a[row][row] += conductance
                if col is None:
                    b[row] += conductance * boundary[far]
                else:
                    a[row][col] -= conductance
        for name, value in zip(index, _solve(a, b), strict=True):
            self.temp[name] = value


@dataclass(frozen=True)
class SensorSpec:
    """Room thermometer: placement offset, first-order lag, resolution, noise."""

    offset_k: float = 0.0
    tau_s: float = 120.0
    resolution_k: float = 0.1
    noise_k: float = 0.0


@dataclass(frozen=True)
class HeadSpec:
    """One indoor head with its own inverter thermostat.

    The thermostat regulates on the head's internal sensor, which reads room
    air plus a placement offset plus a share of the coil-to-air difference
    (large with the fan running). It calls for compression when the error
    reaches ``start_error_k`` and stops at ``-stop_error_k``; while calling,
    modulation rises from ``min_modulation`` by ``modulation_per_k``. Loads
    below the minimum modulation therefore cycle (hysteretic duty).
    """

    name: str
    room: str
    capacity_w: float = 2500.0  # thermal output at full modulation
    min_modulation: float = 0.3
    modulation_per_k: float = 0.5
    start_error_k: float = 0.5
    stop_error_k: float = 1.0
    coil_wh_per_k: float = 2.0  # metal + refrigerant charge (~7 kJ/K)
    coil_ua_fan_w_per_k: float = 110.0  # full output ~23 K coil-to-air lift
    coil_ua_still_w_per_k: float = 3.0
    sensor_coil_weight_fan: float = 0.15
    sensor_coil_weight_still: float = 0.03
    sensor_offset_k: float = 0.0
    sensor_tau_s: float = 60.0
    fan_w: float = 20.0
    post_run_s: float = 120.0  # fan keeps running after Off, draining the coil
    command_delay_s: float = 0.0  # request -> head acknowledgement
    setpoint_step_k: float = 0.5
    setpoint_min_c: float = 16.0
    setpoint_max_c: float = 30.0
    # Heat (W) refrigerant carries into this head's coil while the head is off
    # and the plant heats for others: the expansion valve of a switched-off
    # head stays part open. Taken from the served heads' share.
    off_leak_w: float = 0.0
    # The same with the head set to fan only, which blows the heat into the room.
    fan_leak_w: float = 0.0
    # Some heads stop their fan when their thermostat is satisfied or they are switched off.
    fan_stops_idle: bool = False


@dataclass(frozen=True)
class PlantSpec:
    """Shared outdoor unit: one direction, one capacity, one electrical draw."""

    rated_output_w: float = 4500.0
    lift_nominal_k: float = 10.0
    derate_per_k: float = 0.015  # capacity lost per K of lift beyond nominal
    start_delay_s: float = 120.0  # compressor spin-up before any coil transfer
    ramp_up_tau_s: float = 180.0
    ramp_down_tau_s: float = 60.0
    min_off_s: float = 180.0  # anti-short-cycle
    standby_w: float = 5.0
    starting_w: float = 120.0
    # Start-up run: for ``start_boost_s`` after spin-up the inverter delivers at
    # least ``start_boost_w`` however little the heads ask for.
    start_boost_w: float = 0.0
    start_boost_s: float = 0.0
    carnot_fraction: float = 0.4
    defrost_below_c: float = 4.0
    defrost_interval_s: float = 2700.0  # heating runtime between defrosts
    defrost_s: float = 300.0
    defrost_extract_w: float = 400.0  # heat pulled back out of the indoor coils
    defrost_w: float = 500.0
    probe_offset_k: float = 0.0
    probe_resolution_k: float = 0.5
    probe_bias_heat_k: float = -2.5  # at full load; outdoor coil chills the probe
    probe_bias_cool_k: float = 1.5
    probe_bias_defrost_k: float = 3.0
    probe_tau_s: float = 240.0

    def capacity_w(self, mode: str, t_out: float, indoor_c: float) -> float:
        lift = indoor_c - t_out if mode == HEAT else t_out - indoor_c
        derate = 1.0 - self.derate_per_k * max(0.0, lift - self.lift_nominal_k)
        return self.rated_output_w * min(max(derate, 0.3), 1.0)

    def cop(self, mode: str, t_out: float, indoor_c: float, load: float) -> float:
        """Carnot fraction with load-dependent approach temperatures."""
        if mode == HEAT:
            hot, cold = indoor_c + 10.0 + 10.0 * load, t_out - 4.0 - 6.0 * load
            useful = hot
        else:
            hot, cold = t_out + 6.0 + 8.0 * load, indoor_c - 8.0 - 8.0 * load
            useful = cold
        return min(max(self.carnot_fraction * (useful + 273.15) / (hot - cold), 1.0), 8.0)


@dataclass(frozen=True)
class HeadCommand:
    """What a head is told: a device-frame setpoint, or an open-loop drive.

    ``drive`` bypasses the head thermostat with a fixed modulation request
    (clamped to the inverter range; 0 means fan only). It exists for
    open-loop experiments; closed-loop adapters send ``setpoint_c``.
    """

    mode: str
    setpoint_c: float | None = None
    drive: float | None = None


@dataclass(frozen=True)
class HeadReading:
    """What a head reports: selection, action, internal sensor, device SP."""

    mode: str
    action: str  # off | fan | idle | heating | cooling
    internal_c: float
    setpoint_c: float | None


@dataclass(frozen=True)
class Sample:
    t_s: float
    air: Mapping[str, float]
    electrical_w: float


@dataclass
class _Request:
    name: str
    mode: str
    watts: float
    calling_since: float


@dataclass
class _Head:
    spec: HeadSpec
    internal_c: float
    mode: str = OFF
    setpoint_c: float | None = None
    drive: float | None = None
    calling: bool = False
    calling_since: float = 0.0
    fan_until_s: float = -math.inf
    thermo_starts: int = 0
    pending: list[tuple[float, int, HeadCommand]] = field(default_factory=list)

    @property
    def coil(self) -> str:
        return f"{self.spec.name}.coil"

    def apply(self, cmd: HeadCommand, now: float) -> None:
        spec = self.spec
        if cmd.mode == OFF and self.mode != OFF:
            self.fan_until_s = now + spec.post_run_s
        self.mode = cmd.mode
        self.setpoint_c = (
            None
            if cmd.setpoint_c is None
            else min(
                max(_quantize(cmd.setpoint_c, spec.setpoint_step_k), spec.setpoint_min_c),
                spec.setpoint_max_c,
            )
        )
        self.drive = None if cmd.drive is None else min(max(cmd.drive, 0.0), 1.0)
        if self.mode not in (HEAT, COOL):
            self.calling = False

    def fan_running(self, now: float, defrosting: bool) -> bool:
        if self.mode == HEAT and defrosting:
            return False
        if self.spec.fan_stops_idle and self.mode in (OFF, HEAT, COOL):
            return self.calling
        return self.mode != OFF or now < self.fan_until_s

    def leak_w(self) -> float:
        """Heat this head's coil takes from a plant that is heating other rooms."""
        if self.mode == OFF:
            return self.spec.off_leak_w
        return self.spec.fan_leak_w if self.mode == FAN_ONLY else 0.0

    def error_k(self) -> float:
        if self.setpoint_c is None:
            return 0.0
        if self.mode == HEAT:
            return self.setpoint_c - self.internal_c
        return self.internal_c - self.setpoint_c

    def request(self, now: float) -> _Request | None:
        """Thermostat (or open-loop drive) decision for this instant."""
        if self.mode not in (HEAT, COOL):
            return None
        spec = self.spec
        error = self.error_k()
        if self.drive is not None:
            wants = self.drive > 0.0
        elif self.calling:
            wants = error > -spec.stop_error_k
        else:
            wants = error >= spec.start_error_k
        if wants and not self.calling:
            self.calling_since = now
            self.thermo_starts += 1
        self.calling = wants
        if not wants:
            return None
        if self.drive is not None:
            level = self.drive
        else:
            level = spec.min_modulation + spec.modulation_per_k * (error + spec.stop_error_k)
        level = min(max(level, spec.min_modulation), 1.0)
        return _Request(spec.name, self.mode, level * spec.capacity_w, self.calling_since)


@dataclass
class _Plant:
    spec: PlantSpec
    phase: str = "idle"  # idle | starting | running | defrost
    mode: str | None = None
    last_mode: str | None = None
    phase_since: float = -math.inf
    off_since: float = -math.inf
    level_w: float = 0.0
    boost_until: float = -math.inf
    heating_runtime_s: float = 0.0
    probe_bias_k: float = 0.0
    starts: int = 0
    reversals: int = 0
    defrosts: int = 0

    def _enter(self, phase: str, now: float) -> None:
        self.phase, self.phase_since = phase, now

    def _start(self, requests: Sequence[_Request], now: float) -> None:
        first = min(requests, key=lambda r: (r.calling_since, r.name))
        self.mode = first.mode
        if self.last_mode is not None and self.mode != self.last_mode:
            self.reversals += 1
        self.last_mode = self.mode
        self.starts += 1
        self._enter("starting", now)

    def _stop(self, now: float) -> None:
        self.mode, self.level_w, self.off_since = None, 0.0, now
        self._enter("idle", now)

    def step(
        self, now: float, dt_s: float, requests: Sequence[_Request], t_out: float, indoor_c: float
    ) -> tuple[dict[str, float], float]:
        """Advance the plant; returns coil heat injection per head and compressor W."""
        spec = self.spec
        if self.phase == "idle" and requests and now - self.off_since >= spec.min_off_s:
            self._start(requests, now)
        served = [r for r in requests if r.mode == self.mode]
        if self.phase != "idle" and not served:
            self._stop(now)
        if self.phase == "starting" and now - self.phase_since >= spec.start_delay_s:
            self._enter("running", now)
            self.boost_until = now + spec.start_boost_s
        if self.phase == "defrost" and now - self.phase_since >= spec.defrost_s:
            self._enter("running", now)
        if self.phase == "running" and self.mode == HEAT and t_out < spec.defrost_below_c:
            self.heating_runtime_s += dt_s
            if self.heating_runtime_s >= spec.defrost_interval_s:
                self.heating_runtime_s = 0.0
                self.level_w = 0.0
                self.defrosts += 1
                self._enter("defrost", now)

        injected: dict[str, float] = {}
        electrical = spec.standby_w
        requested = sum(r.watts for r in served)
        if self.phase == "running":
            if now < self.boost_until:
                asked = max(requested, spec.start_boost_w)
            else:
                asked = requested
            target = min(asked, spec.capacity_w(self.mode, t_out, indoor_c))
            tau = spec.ramp_up_tau_s if target > self.level_w else spec.ramp_down_tau_s
            self.level_w = _relax(self.level_w, target, dt_s, tau)
            sign = 1.0 if self.mode == HEAT else -1.0
            injected = {r.name: sign * self.level_w * r.watts / requested for r in served}
            load = self.level_w / spec.rated_output_w
            electrical += self.level_w / spec.cop(self.mode, t_out, indoor_c, load)
        elif self.phase == "defrost":
            injected = {r.name: -spec.defrost_extract_w * r.watts / requested for r in served}
            electrical += spec.defrost_w
        elif self.phase == "starting":
            electrical += spec.starting_w
        self._relax_probe(dt_s)
        return injected, electrical

    def _relax_probe(self, dt_s: float) -> None:
        spec = self.spec
        load = self.level_w / spec.rated_output_w
        target = {
            ("running", HEAT): spec.probe_bias_heat_k * load,
            ("running", COOL): spec.probe_bias_cool_k * load,
            ("defrost", HEAT): spec.probe_bias_defrost_k,
        }.get((self.phase, self.mode), 0.0)
        self.probe_bias_k = _relax(self.probe_bias_k, target, dt_s, spec.probe_tau_s)


@dataclass
class _Sensor:
    spec: SensorSpec
    level: float  # lagged true value plus offset, before resolution and noise

    def relax(self, true_c: float, dt_s: float) -> None:
        self.level = _relax(self.level, true_c + self.spec.offset_k, dt_s, self.spec.tau_s)

    def read(self, rng: random.Random) -> float:
        noise = rng.gauss(0.0, self.spec.noise_k) if self.spec.noise_k > 0.0 else 0.0
        return _quantize(self.level + noise, self.spec.resolution_k)


class OracleHouse:
    """Independent multi-room house with heads, a shared plant and sensors.

    ``rooms`` supply envelopes (see ``SimRoom``); ``links`` couple room air
    nodes as ``(room_a, room_b, W/K)``; ``ambient(hour)`` gives the true
    outdoor temperature for the absolute hour ``start_hour + t_s / 3600``.
    Commands reach a head after its ``command_delay_s``. ``advance`` accepts
    any positive interval: it splits at command arrivals and at
    ``max_substep_s`` so caller sampling does not change the physics beyond
    integration error.
    """

    def __init__(
        self,
        rooms: Sequence[SimRoom],
        heads: Sequence[HeadSpec] = (),
        plant: PlantSpec | None = None,
        *,
        links: Sequence[tuple[str, str, float]] = (),
        sensors: Mapping[str, SensorSpec] | None = None,
        ambient: Callable[[float], float] = sinusoidal_outdoor,
        start_hour: float = 0.0,
        base_load_w: float = 250.0,
        seed: int = 0,
        max_substep_s: float = 10.0,
    ) -> None:
        self.rooms = {room.name: room for room in rooms}
        if len(self.rooms) != len(rooms):
            raise ValueError("room names must be unique")
        for first, second, _g in links:
            if first not in self.rooms or second not in self.rooms:
                raise ValueError(f"link {first}-{second} names an unknown room")
        self.ambient = ambient
        self.start_hour = start_hour
        self.base_load_w = base_load_w
        self.max_substep_s = max_substep_s
        self.rng = random.Random(seed)
        self.t_s = 0.0
        self.net = ThermalNetwork()
        for room in rooms:
            self.net.add_node(f"{room.name}.air", room.c_eff_wh_per_k, room.temp)
            if room.mass_wh_per_k > 0.0:
                self.net.add_node(f"{room.name}.mass", room.mass_wh_per_k, room.temp)
        self.heads: dict[str, _Head] = {}
        for spec in heads:
            if spec.room not in self.rooms or spec.name in self.heads:
                raise ValueError(f"head {spec.name}: unknown room or duplicate name")
            air = self.rooms[spec.room].temp
            self.heads[spec.name] = _Head(spec, internal_c=air + spec.sensor_offset_k)
            self.net.add_node(f"{spec.name}.coil", spec.coil_wh_per_k, air)
        self.plant = _Plant(plant or PlantSpec())
        self.room_links = [(f"{a}.air", f"{b}.air", g) for a, b, g in links]
        specs = {name: (sensors or {}).get(name, SensorSpec()) for name in self.rooms}
        self.sensors = {
            name: _Sensor(spec, self.rooms[name].temp + spec.offset_k)
            for name, spec in specs.items()
        }
        self.electrical_w = self.plant.spec.standby_w
        self.energy_wh = 0.0
        self.plant_thermal_wh = 0.0  # signed heat the plant put into coils
        self.delivered_wh = dict.fromkeys(self.rooms, 0.0)  # signed coil -> room air
        self.conflict_s = 0.0  # time an opposite-direction call was left unserved
        self.history: list[Sample] = [self._sample()]
        self._sequence = 0

    # -- time and boundaries -------------------------------------------------

    @property
    def hour(self) -> float:
        return self.start_hour + self.t_s / 3600.0

    def ambient_c(self, hour: float | None = None) -> float:
        return self.ambient(self.hour if hour is None else hour)

    # -- observations --------------------------------------------------------

    def air_c(self, room: str) -> float:
        return self.net.temp[f"{room}.air"]

    def mass_c(self, room: str) -> float | None:
        return self.net.temp.get(f"{room}.mass")

    def coil_c(self, head: str) -> float:
        return self.net.temp[self.heads[head].coil]

    def room_reading(self, room: str) -> float:
        """Reported room thermometer value (lag, offset, resolution, noise)."""
        return self.sensors[room].read(self.rng)

    def room_sensor_level(self, room: str) -> float:
        """Noise-free, unquantized sensor state (what a perfect forecast targets)."""
        return self.sensors[room].level

    def outdoor_reading(self) -> float:
        spec = self.plant.spec
        value = self.ambient_c() + spec.probe_offset_k + self.plant.probe_bias_k
        return _quantize(value, spec.probe_resolution_k)

    def head_reading(self, name: str) -> HeadReading:
        head = self.heads[name]
        if head.mode == OFF:
            action = "off"
        elif head.mode == FAN_ONLY:
            action = "fan"
        elif self.plant.mode not in (None, head.mode):
            action = "idle"  # opposite direction owns the shared plant
        else:
            action = "heating" if head.mode == HEAT else "cooling"
        return HeadReading(head.mode, action, round(head.internal_c, 1), head.setpoint_c)

    def thermo_starts(self, name: str) -> int:
        return self.heads[name].thermo_starts

    @property
    def compressor_starts(self) -> int:
        return self.plant.starts

    @property
    def reversals(self) -> int:
        return self.plant.reversals

    @property
    def defrosts(self) -> int:
        return self.plant.defrosts

    @property
    def plant_phase(self) -> str:
        return self.plant.phase

    @property
    def plant_mode(self) -> str | None:
        return self.plant.mode

    # -- actuation -----------------------------------------------------------

    def command(self, head: str, cmd: HeadCommand) -> None:
        """Queue a command; it reaches the head after its command delay."""
        spec = self.heads[head].spec
        self._sequence += 1
        self.heads[head].pending.append((self.t_s + spec.command_delay_s, self._sequence, cmd))
        self.heads[head].pending.sort()

    # -- integration ---------------------------------------------------------

    def advance(self, dt_s: float) -> None:
        if dt_s <= 0.0:
            raise ValueError("advance needs a positive interval")
        end = self.t_s + dt_s
        while end - self.t_s > 1e-9:
            self._apply_due_commands()
            arrivals = [h.pending[0][0] for h in self.heads.values() if h.pending]
            step_end = min([end, self.t_s + self.max_substep_s, *arrivals])
            self._substep(step_end - self.t_s)

    def _apply_due_commands(self) -> None:
        for head in self.heads.values():
            while head.pending and head.pending[0][0] <= self.t_s + 1e-9:
                head.apply(head.pending.pop(0)[2], self.t_s)

    def _substep(self, dt_s: float) -> None:
        now = self.t_s
        dt_h = dt_s / 3600.0
        t_out = self.ambient_c()
        requests = [r for h in self.heads.values() if (r := h.request(now)) is not None]
        indoor = sum(self.air_c(r) for r in self.rooms) / len(self.rooms)
        injected, compressor_w = self.plant.step(now, dt_s, requests, t_out, indoor)
        if self.plant.mode is not None and any(r.mode != self.plant.mode for r in requests):
            self.conflict_s += dt_s
        defrosting = self.plant.phase == "defrost"
        self._leak_into_off_heads(injected)
        fans = {name: h.fan_running(now, defrosting) for name, h in self.heads.items()}
        coil_links = [
            (
                h.coil,
                f"{h.spec.room}.air",
                h.spec.coil_ua_fan_w_per_k if fans[name] else h.spec.coil_ua_still_w_per_k,
            )
            for name, h in self.heads.items()
        ]
        links = [*self._envelope_links(), *self.room_links, *coil_links]
        sources = {f"{name}.air": room.gain_w(self.hour) for name, room in self.rooms.items()}
        sources.update({self.heads[name].coil: watts for name, watts in injected.items()})
        boundary = {OUTDOOR: t_out}
        self.net.step(dt_h, links, boundary, sources)

        for coil, air, conductance in coil_links:
            room = air.removesuffix(".air")
            self.delivered_wh[room] += self.net.flow_w(air, coil, conductance, boundary) * dt_h
        self.plant_thermal_wh += sum(injected.values()) * dt_h
        self.electrical_w = compressor_w + sum(
            h.spec.fan_w for name, h in self.heads.items() if fans[name]
        )
        self.energy_wh += self.electrical_w * dt_h
        for name, head in self.heads.items():
            air = self.air_c(head.spec.room)
            weight = (
                head.spec.sensor_coil_weight_fan
                if fans[name]
                else head.spec.sensor_coil_weight_still
            )
            target = air + head.spec.sensor_offset_k + weight * (self.net.temp[head.coil] - air)
            head.internal_c = _relax(head.internal_c, target, dt_s, head.spec.sensor_tau_s)
        for name, sensor in self.sensors.items():
            sensor.relax(self.air_c(name), dt_s)
        self.t_s = now + dt_s
        self.history.append(self._sample())

    def _leak_into_off_heads(self, injected: dict[str, float]) -> None:
        """Move part of a heating plant's output into the coils of switched-off heads."""
        served_w = sum(injected.values())
        if self.plant.mode != HEAT or self.plant.phase != "running" or served_w <= 0.0:
            return
        leaks = {name: watts for name, head in self.heads.items() if (watts := head.leak_w()) > 0.0}
        share = min(sum(leaks.values()) / served_w, 0.5)
        if share <= 0.0:
            return
        moved = share * served_w / sum(leaks.values())
        for name in injected:
            injected[name] *= 1.0 - share
        injected.update({name: watts * moved for name, watts in leaks.items()})

    def _envelope_links(self) -> list[Link]:
        links: list[Link] = []
        for name, room in self.rooms.items():
            links.append((f"{name}.air", OUTDOOR, room.ua_out_w_per_k))
            if room.mass_wh_per_k > 0.0:
                links.append((f"{name}.air", f"{name}.mass", room.mass_ua_w_per_k))
        return links

    def _sample(self) -> Sample:
        return Sample(self.t_s, {r: self.air_c(r) for r in self.rooms}, self.electrical_w)

    # -- counterfactuals -----------------------------------------------------

    def fork(self) -> OracleHouse:
        """Independent copy of the full state, without the recorded history."""
        history, self.history = self.history, []
        try:
            clone = copy.deepcopy(self)
        finally:
            self.history = history
        clone.history = [clone._sample()]
        return clone

    def passive_fork(self, max_substep_s: float | None = None) -> OracleHouse:
        """Copy with every head switched off now.

        Pending commands are dropped; coil, mass and sensor states, post-run
        fans and plant clocks carry over, so the result is the free response
        including the remaining delivery tail.
        """
        clone = self.fork()
        for head in clone.heads.values():
            head.pending.clear()
            head.apply(HeadCommand(OFF), clone.t_s)
        if max_substep_s is not None:
            clone.max_substep_s = max_substep_s
        return clone
