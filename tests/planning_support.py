"""Shared fixtures for planner tests: a kinematic test model and context builders.

The kinematic model answers are easy to reason about (constant passive drift
plus a depth-dependent rate while running), so search, authority and
reversal tests can state their expectations exactly. Physical cases run on
the independent oracle (``planning_oracle``) or the real model.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from itertools import pairwise

from custom_components.adaptive_comfort.core import planning, plant
from custom_components.adaptive_comfort.core.model import ZoneAction
from custom_components.adaptive_comfort.core.planning import (
    Band,
    BandSchedule,
    PlanningContext,
    Stage,
    ZoneContext,
)
from custom_components.adaptive_comfort.core.types import MODE_HEAT

NOW = 1_000_000.0
LIMITS = plant.GuardLimits(min_on_s=900.0, min_off_s=1800.0)
OFF = ZoneAction.off()
FAN = ZoneAction.fan()
BAND = Band(21.7, 22.9)
RAILS = Band(18.8, 26.2)
HORIZON_S = 4 * 3600.0
ALL_STAGES = frozenset(Stage)


def run(depth: float) -> ZoneAction:
    return ZoneAction.condition(depth)


def mirror(temp: float, band: Band = BAND) -> float:
    return 2.0 * band.center - temp


def run_rate(depth: float) -> float:
    """K/h toward the conditioning side: chase > zero hold > positive hold."""
    return 2.0 * max(0.1, 1.0 - 0.6 * depth)


def run_watts(depth: float) -> float:
    return max(100.0, 600.0 - 200.0 * depth)


@dataclass
class Kinematic:
    """Rooms with constant passive drift plus a rate while running.

    ``scale`` multiplies the running rate per scenario (delivery
    uncertainty). ``spill`` is the fraction of each running zone's rate that
    reaches every other room (shared air). Each step runs in the candidate's
    direction at that time, so reversal handoffs are honoured.
    ``on_rollout`` lets a test observe or perturb calls (e.g. a fake clock).
    """

    start: Mapping[str, float]
    drift_k_h: Mapping[str, float]
    scale: Mapping[str, float] = field(
        default_factory=lambda: {"nominal": 1.0, "weak": 0.7, "strong": 1.3}
    )
    rate: Callable[[float], float] = run_rate
    spill: float = 0.0
    calls: list[tuple[str, str, tuple[float, ...]]] = field(default_factory=list)
    on_rollout: Callable[[planning.Candidate, str], None] | None = None

    @property
    def scenarios(self) -> tuple[str, ...]:
        return tuple(self.scale)

    def rollout(
        self, candidate: planning.Candidate, grid_s: tuple[float, ...], scenario: str
    ) -> planning.Rollout:
        self.calls.append((candidate.candidate_id, scenario, grid_s))
        if self.on_rollout is not None:
            self.on_rollout(candidate, scenario)
        temps = {zid: [t] for zid, t in self.start.items()}
        energy = 0.0
        for t0, t1 in pairwise(grid_s):
            sign = 1.0 if candidate.direction_at(t0) == MODE_HEAT else -1.0
            push = {}
            for zid in self.start:
                action = candidate.action_at(zid, t0)
                push[zid] = 0.0
                if action.running:
                    push[zid] = sign * self.scale[scenario] * self.rate(action.depth_k)
                    energy += run_watts(action.depth_k) * (t1 - t0) / 3600.0
            for zid, series in temps.items():
                shared = sum(p for other, p in push.items() if other != zid)
                slope = self.drift_k_h[zid] + push[zid] + self.spill * shared
                series.append(series[-1] + slope * (t1 - t0) / 3600.0)
        paths = {zid: planning.RoomPath(grid_s, tuple(series)) for zid, series in temps.items()}
        return planning.Rollout(paths=paths, energy_wh=energy)


def zone(
    zid="a",
    temp=22.3,
    *,
    band=BAND,
    current=OFF,
    baseline=None,
    demand=False,
    clock=None,
    chase=-0.5,
    holds=(),
    restrictions=(),
    stages=ALL_STAGES,
    occupied=True,
    equilibrium=None,
    coil_wet_until_s=0.0,
):
    return ZoneContext(
        zone_id=zid,
        n_rooms=1,
        temp_c=temp,
        bands=BandSchedule.constant(band),
        occupied=occupied,
        demand=demand,
        current=current,
        baseline=current if baseline is None else baseline,
        clock=clock or plant.ZoneClock(on=current.running, since=NOW - 7200.0),
        chase_floor_k=chase,
        hold_depths_k=tuple(holds),
        restrictions=frozenset(restrictions),
        stages=frozenset(stages),
        equilibrium_depth_k=equilibrium,
        coil_wet_until_s=coil_wet_until_s,
    )


def context(zones, *, direction=MODE_HEAT, plant_clock=None, energy_trusted=True, **kw):
    return PlanningContext(
        now_ts=NOW,
        direction=direction,
        zones=tuple(zones),
        rails=RAILS,
        limits=LIMITS,
        plant_clock=plant_clock or plant.PlantClock(),
        coil_dry_s=1800.0,
        horizon_s=HORIZON_S,
        energy_trusted=energy_trusted,
        **kw,
    )


class FakeClock:
    def __init__(self) -> None:
        self.t = 0.0

    def __call__(self) -> float:
        return self.t
