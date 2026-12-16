"""Helpers for coupled-model tests: fixtures and an independent RK4 oracle.

The oracle integrates the plan's two-node equations with explicit Euler-free
RK4 at a 1 s step from parameters written out here, sharing no code with
``core.rc_network`` or ``core.response`` beyond reading parameter values.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field

from custom_components.adaptive_comfort.core import model as M
from custom_components.adaptive_comfort.core.response import DeliveryParams
from custom_components.adaptive_comfort.core.thermal import ThermalModel
from custom_components.adaptive_comfort.core.types import (
    RoomConfig,
    UnconditionedRoom,
    ZoneConfig,
)

T0 = 1_700_000_000.0  # arbitrary epoch; local hour derived below
HOUR0 = 3.0  # local hour at T0 (night: no solar harmonics are configured anyway)


def rates(volume_m3: float, k: float = 0.2, kmix: float = 0.15, a0: float = 0.0) -> M.PassiveRates:
    tm = ThermalModel(volume_m3, prior=(k, kmix, a0, 0.0, 0.0, 0.0, 0.0))
    return M.PassiveRates.from_thermal(tm)


def zone(zone_id: str, *areas: float, sensor: str = "sensor") -> ZoneConfig:
    rooms = tuple(RoomConfig(a) for a in areas)
    heads = tuple(f"climate.{zone_id}{k}" for k in range(len(rooms)))
    return ZoneConfig(zone_id, zone_id, heads, rooms, temp_sensor=f"{sensor}.{zone_id}")


def topology(
    zones: Sequence[ZoneConfig],
    aux: Sequence[UnconditionedRoom] = (),
    policy: M.MirrorPolicy = M.MirrorPolicy.AGGREGATE,
) -> M.Topology:
    return M.Topology.from_config(zones, aux, policy)


def passive_for(topo: M.Topology, **overrides: M.PassiveRates) -> dict[str, M.PassiveRates]:
    out = {z: rates(topo.zone_volume(z)) for z in topo.zone_ids}
    out.update(overrides)
    return out


@dataclass
class Feed:
    """Builds coherent observation samples on a fixed cadence."""

    topo: M.Topology
    passive: Mapping[str, M.PassiveRates]
    ts: float = T0
    k: int = 0
    outdoor_c: float = 10.0
    outdoor_rh: float | None = None
    sources: dict[str, str] = field(default_factory=dict)

    def sample(
        self,
        temps: Mapping[str, float],
        zones: Sequence[M.ZoneObservation] = (),
        *,
        aux: Sequence[M.AuxReading] = (),
        plant: M.PlantObservation | None = None,
        outdoor_c: float | None = None,
        sample_id: int | None = None,
    ) -> M.Observations:
        return M.Observations(
            ts=self.ts,
            local_hour=(HOUR0 + (self.ts - T0) / 3600.0) % 24.0,
            sample_id=self.k if sample_id is None else sample_id,
            outdoor_c=self.outdoor_c if outdoor_c is None else outdoor_c,
            outdoor_sigma_k=0.3,
            outdoor_rh_pct=self.outdoor_rh,
            readings=tuple(
                M.NodeReading(node, t, 0.1, self.sources.get(node, f"src.{node}"))
                for node, t in temps.items()
            ),
            zones=tuple(zones),
            aux=tuple(aux),
            plant=plant or M.PlantObservation(),
            passive=self.passive,
        )

    def step(self, model: M.HouseModel, temps, zones=(), dt_s: float = 60.0, **kw) -> M.ModelUpdate:
        first = model.state.filter is None
        if not first:
            self.ts += dt_s
            self.k += 1
        update = M.observe(model, self.sample(temps, zones, **kw), 0.0 if first else dt_s)
        return update


def started(
    topo: M.Topology,
    temps: Mapping[str, float],
    zones: Sequence[M.ZoneObservation] = (),
    passive: Mapping[str, M.PassiveRates] | None = None,
    **kw,
) -> tuple[M.HouseModel, Feed]:
    feed = Feed(topo, passive or passive_for(topo), **kw)
    update = feed.step(M.HouseModel.create(topo), temps, zones)
    assert update.accepted, update.reasons
    return update.model, feed


def inputs(snapshot: M.ModelSnapshot, outdoor: float | M.Profile = 10.0, **kw) -> M.FutureInputs:
    profile = outdoor if isinstance(outdoor, M.Profile) else M.Profile.constant(outdoor, 0.3)
    assert snapshot.state.inputs is not None
    return M.FutureInputs(local_hour=snapshot.state.inputs.local_hour, outdoor_c=profile, **kw)


def heat(
    depth: float = -1.0, compressing: bool | None = True, zone_id: str = "a"
) -> M.ZoneObservation:
    return M.ZoneObservation(zone_id, M.ZoneMode.CONDITION, M.Direction.HEAT, depth, compressing)


def off(zone_id: str = "a") -> M.ZoneObservation:
    return M.ZoneObservation(zone_id, M.ZoneMode.OFF)


# -- independent oracle ------------------------------------------------------------------------


Fan = bool | Callable[[float], bool]


@dataclass(frozen=True)
class OracleRoom:
    capacity_wh_k: float  # total (air + storage)
    air_fraction: float
    tau_storage_h: float
    k_out_h: float
    gain_k_h: float = 0.0


def oracle(
    rooms: Sequence[OracleRoom],
    links: Sequence[tuple[int, int, float]],  # air-air W/K
    outdoor: Callable[[float], float],  # t seconds -> C
    x0: Sequence[float],  # [air..., storage...]
    horizon_s: float,
    *,
    delivery: Mapping[int, tuple[DeliveryParams, Callable[[float], float], Fan]] | None = None,
    aux: Sequence[tuple[int, float, Callable[[float], float]]] = (),  # (room, W/K, temp(t))
    dt_s: float = 1.0,
    sample_every_s: float = 60.0,
) -> dict[float, list[float]]:
    """RK4 of the plan's equations. ``delivery[i] = (params, target(t) K/h, fan)``
    where ``fan`` is a constant or a function of time (head fan running).

    Delivery: drive p relaxes toward the (already delayed) target with the
    ramp constant when |target| > |p| (same sign) else the drop constant;
    coil e' = p - e/tau_coil; the room receives e/tau_coil (K/h of capacity).
    """
    n = len(rooms)
    ca = [r.capacity_wh_k * r.air_fraction for r in rooms]
    cm = [r.capacity_wh_k - a for r, a in zip(rooms, ca, strict=True)]
    gm = [
        a * b / (r.capacity_wh_k * r.tau_storage_h) for r, a, b in zip(rooms, ca, cm, strict=True)
    ]
    go = [r.k_out_h * r.capacity_wh_k for r in rooms]
    delivery = delivery or {}
    keys = sorted(delivery)

    def fan_at(k: int, t_s: float) -> bool:
        fan = delivery[keys[k]][2]
        return fan(t_s) if callable(fan) else fan

    def deriv(
        t_s: float, y: list[float], targets: Sequence[float], fans: Sequence[bool]
    ) -> list[float]:
        air, mass = y[:n], y[n : 2 * n]
        dy = [0.0] * len(y)
        o = outdoor(t_s)
        q = [go[i] * (o - air[i]) + rooms[i].capacity_wh_k * rooms[i].gain_k_h for i in range(n)]
        for i, j, g in links:
            q[i] += g * (air[j] - air[i])
            q[j] += g * (air[i] - air[j])
        for i, g, temp in aux:
            q[i] += g * (temp(t_s) - air[i])
        for k, i in enumerate(keys):
            params, fan = delivery[i][0], fans[k]
            p, e = y[2 * n + 2 * k], y[2 * n + 2 * k + 1]
            u = targets[k]
            rising = u * p >= 0.0 and abs(u) > abs(p)
            tau_p = (params.ramp_s if rising else params.drop_s) / 3600.0
            tau_c = params.coil_s * (1.0 if fan else params.coil_off_factor) / 3600.0
            dy[2 * n + 2 * k] = (u - p) / tau_p
            dy[2 * n + 2 * k + 1] = p - e / tau_c
            q[i] += rooms[i].capacity_wh_k * e / tau_c
        for i in range(n):
            exchange = gm[i] * (mass[i] - air[i])
            dy[i] = (q[i] + exchange) / ca[i]
            dy[n + i] = -exchange / cm[i]
        return [v / 3600.0 for v in dy]  # per hour -> per second

    y = [*x0, *([0.0] * (2 * len(keys)))]
    out = {0.0: list(y[: 2 * n])}
    steps = round(horizon_s / dt_s)
    every = round(sample_every_s / dt_s)
    t = 0.0
    for s in range(1, steps + 1):
        # Targets are piecewise constant: hold the value at the step start so
        # a switch on a step boundary is not smeared into the previous step.
        u = [delivery[i][1](t) for i in keys]
        f = [fan_at(k, t) for k in range(len(keys))]
        k1 = deriv(t, y, u, f)
        k2 = deriv(t + dt_s / 2, [a + dt_s / 2 * b for a, b in zip(y, k1, strict=True)], u, f)
        k3 = deriv(t + dt_s / 2, [a + dt_s / 2 * b for a, b in zip(y, k2, strict=True)], u, f)
        k4 = deriv(t + dt_s, [a + dt_s * b for a, b in zip(y, k3, strict=True)], u, f)
        y = [
            a + dt_s / 6 * (b + 2 * c + 2 * d + e)
            for a, b, c, d, e in zip(y, k1, k2, k3, k4, strict=True)
        ]
        t = s * dt_s
        if s % every == 0:
            out[round(t, 6)] = list(y[: 2 * n])
    return out


def step_target(at_s: float, value: float, before: float = 0.0) -> Callable[[float], float]:
    return lambda t: value if t >= at_s - 1e-9 else before


def close(a: float, b: float, tol: float) -> bool:
    return math.isfinite(a) and abs(a - b) <= tol
