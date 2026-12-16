"""Synthetic synchronized ticks from a known 1R1C truth, for thermal tests.

The truth integrates the same rate law the model assumes (plus optional AC
heat and a moisture balance) with fine RK4 sub-steps, so a qualified fit
must recover its parameters; perturbations (input bias, sensor noise,
sampling jitter, gaps) are applied to what the model *observes*, never to
the truth.
"""

from __future__ import annotations

import math
import random
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, replace

from custom_components.adaptive_comfort.core.psychro import AIR_DENSITY_KG_M3
from custom_components.adaptive_comfort.core.thermal import ThermalModel, ThermalObservation
from custom_components.adaptive_comfort.core.thermal_intervals import (
    IntervalKind,
    ThermalTick,
    ZoneActivity,
    ZoneIntervalBuilder,
)
from custom_components.adaptive_comfort.core.types import MODE_HEAT

TS0 = 1_700_000_000.0  # local midnight in these fixtures (local_hour = elapsed hours)
OMEGA = 2.0 * math.pi / 24.0
VOLUME_M3 = 27.0

State = tuple[float, float]  # (room temperature, indoor humidity ratio)


@dataclass(frozen=True)
class Truth:
    """Passive 1R1C ground truth (1/h, K/h)."""

    k_out: float = 0.12
    k_mix: float = 0.25
    a0: float = 0.7
    harmonics: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)

    def rate(self, t_in: float, t_out: float, t_house: float, hour: float, solar: float) -> float:
        a1, b1, a2, b2 = self.harmonics
        wt = OMEGA * hour
        q = self.a0 + solar * (
            a1 * math.cos(wt) + b1 * math.sin(wt) + a2 * math.cos(2 * wt) + b2 * math.sin(2 * wt)
        )
        return self.k_out * (t_out - t_in) + self.k_mix * (t_house - t_in) + q


TRUTH = Truth()


@dataclass(frozen=True)
class Moisture:
    """Humidity truth: rho*V*dw/dt = rho*k_out*V*(w_out - w) + source - coil removal."""

    source_kg_h: float = 0.04
    w_out: float = 0.007
    w0: float = 0.008


@dataclass(frozen=True)
class Run:
    """One AC run of the fixture zone over elapsed fixture hours [start_h, end_h).

    For ``lag_h`` the direction is selected but no head reports compression
    (no heat, no draw); afterwards the room receives ``heat_k_per_h`` (signed,
    heat in > 0), the coil removes ``removal_kg_h`` and the plant draws
    ``p_ac_w``.
    """

    start_h: float
    end_h: float
    mode: str
    heat_k_per_h: float
    p_ac_w: float
    lag_h: float = 0.0
    removal_kg_h: float = 0.0

    def compressing(self, hour: float) -> bool:
        return self.start_h + self.lag_h <= hour < self.end_h

    def activity(self, hour: float) -> ZoneActivity:
        heat = self.mode == MODE_HEAT
        if self.compressing(hour):
            return ZoneActivity.HEAT if heat else ZoneActivity.COOL
        return ZoneActivity.HEAT_IDLE if heat else ZoneActivity.COOL_IDLE


def _run_at(runs: Sequence[Run], hour: float) -> Run | None:
    return next((r for r in runs if r.start_h <= hour < r.end_h), None)


def plan_outdoor(hour: float) -> float:
    """Plan 13.4 outdoor: diurnal swing plus an incommensurate weather wave."""
    return 13 + 4 * math.sin(2 * math.pi * hour / 24) + 2 * math.cos(2 * math.pi * hour / 41)


def plan_house(hour: float) -> float:
    return 22 + math.sin(2 * math.pi * hour / 11)


def tick(ts: float, t_in: float | None, **overrides) -> ThermalTick:
    """A quiet, trusted, sole tick at ``ts`` (local hour from TS0)."""
    values = {
        "ts": ts,
        "local_hour": ((ts - TS0) / 3600.0) % 24.0,
        "t_in": t_in,
        "temp_source": "external",
        "temp_trusted": True,
        "t_out": 12.0,
        "ambient_trusted": True,
        "activity": ZoneActivity.OFF,
        "plant_quiet": True,
        "sole_active": True,
        "t_house": 22.0,
        "house_key": "other",
    }
    values.update(overrides)
    return ThermalTick(**values)


@dataclass(frozen=True)
class _Environment:
    truth: Truth
    outdoor: Callable[[float], float]
    house: Callable[[float], float]
    solar: Callable[[float], float]
    runs: Sequence[Run]
    moisture: Moisture | None
    volume_m3: float

    def derivative(self, state: State, hour: float) -> State:
        temp, w = state
        run = _run_at(self.runs, hour)
        on = run is not None and run.compressing(hour)
        inputs = (self.outdoor(hour), self.house(hour), hour % 24.0, self.solar(hour))
        d_temp = self.truth.rate(temp, *inputs) + (run.heat_k_per_h if on else 0.0)
        if self.moisture is None:
            return d_temp, 0.0
        net_kg_h = self.moisture.source_kg_h - (run.removal_kg_h if on else 0.0)
        exchange = self.truth.k_out * (self.moisture.w_out - w)
        return d_temp, exchange + net_kg_h / (AIR_DENSITY_KG_M3 * self.volume_m3)

    def rk4(self, state: State, hour: float, dt_h: float, substeps: int = 6) -> State:
        h = dt_h / substeps
        for _ in range(substeps):
            k1 = self.derivative(state, hour)
            k2 = self.derivative(_step(state, 0.5 * h, k1), hour + 0.5 * h)
            k3 = self.derivative(_step(state, 0.5 * h, k2), hour + 0.5 * h)
            k4 = self.derivative(_step(state, h, k3), hour + h)
            slope = tuple(
                (a + 2 * b + 2 * c + d) / 6.0 for a, b, c, d in zip(k1, k2, k3, k4, strict=True)
            )
            state = _step(state, h, slope)
            hour += h
        return state


def _step(state: State, h: float, slope: Sequence[float]) -> State:
    return (state[0] + h * slope[0], state[1] + h * slope[1])


def zone_ticks(
    truth: Truth,
    *,
    hours: float,
    start_ts: float = TS0,
    t0: float = 22.0,
    step_s: float = 60.0,
    outdoor: Callable[[float], float] = plan_outdoor,
    house: Callable[[float], float] = plan_house,
    solar: Callable[[float], float] = lambda hour: 1.0,
    observed_outdoor: Callable[[float, float], float] = lambda true_out, hour: true_out,
    runs: Sequence[Run] = (),
    moisture: Moisture | None = None,
    volume_m3: float = VOLUME_M3,
    noise_k: float = 0.0,
    jitter_s: float = 0.0,
    gap_probability: float = 0.0,
    seed: int = 1,
    **tick_overrides,
) -> Iterator[ThermalTick]:
    """Ticks of the truth with this zone the only one that ever runs (``runs``).

    Outside runs the plant is quiet; perturbations touch observations only.
    """
    rng = random.Random(seed)
    env = _Environment(truth, outdoor, house, solar, tuple(runs), moisture, volume_m3)
    state: State = (t0, moisture.w0 if moisture else 0.0)
    ts = start_ts
    end = start_ts + hours * 3600.0
    while ts < end:
        hour = (ts - TS0) / 3600.0
        run = _run_at(runs, hour)
        values = {
            "t_out": observed_outdoor(outdoor(hour), hour),
            "t_house": house(hour),
            "solar_scale": solar(hour),
            "activity": ZoneActivity.OFF if run is None else run.activity(hour),
            "plant_quiet": run is None,
            "p_ac_w": run.p_ac_w if run is not None and run.compressing(hour) else 0.0,
        }
        if moisture is not None:
            values |= {"w_in": state[1], "w_out": moisture.w_out}
        values.update(tick_overrides)
        yield tick(ts, state[0] + (rng.gauss(0.0, noise_k) if noise_k else 0.0), **values)
        dt_s = step_s + (rng.uniform(-jitter_s, jitter_s) if jitter_s else 0.0)
        if gap_probability and rng.random() < gap_probability:
            dt_s += 600.0
        state = env.rk4(state, hour, dt_s / 3600.0)
        ts += dt_s


def feed(
    model: ThermalModel,
    ticks,
    builder: ZoneIntervalBuilder | None = None,
    *,
    n_rooms: int = 1,
) -> list[ThermalObservation]:
    """Run ticks through a builder into the model; return every observation."""
    builder = builder or ZoneIntervalBuilder()
    observations = []
    for item in ticks:
        result = builder.add(item)
        if not result.passive_observable:
            model.forget_q_transient(result.elapsed_h)
        if result.closed is not None:
            observations.append(model.observe(result.closed, n_rooms=n_rooms))
    return observations


def trained_model(
    truth: Truth = TRUTH, *, days: float = 6.0, volume_m3: float = VOLUME_M3, **kw
) -> ThermalModel:
    """A model that learned ``truth`` from ``days`` of settled quiet (door open)."""
    model = ThermalModel(volume_m3)
    feed(model, zone_ticks(truth, hours=24.0 * days, volume_m3=volume_m3, **kw))
    return model


def with_activity(item: ThermalTick, activity: ZoneActivity, **overrides) -> ThermalTick:
    """The same tick with this zone doing ``activity`` (plant quiet only when all off)."""
    values = {"activity": activity, "plant_quiet": activity is ZoneActivity.OFF}
    values.update(overrides)
    return replace(item, **values)


def passive_intervals(truth: Truth = TRUTH, *, hours: float, **kw) -> list:
    """Qualified passive intervals of ``truth`` (no settle: the plant never ran)."""
    builder = ZoneIntervalBuilder(settle_s=0.0)
    out = []
    for item in zone_ticks(truth, hours=hours, **kw):
        result = builder.add(item)
        if result.closed is not None and result.closed.kind is IntervalKind.PASSIVE:
            out.append(result.closed.interval)
    return out
