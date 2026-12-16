"""Planner test model: candidate rollouts on a fork of the independent oracle.

``OracleForecaster`` satisfies ``planning.Forecaster`` without sharing any
physics with production code: every candidate is executed on a private fork
of one ``OracleHouse`` through the documented ``Command`` contract
(``tests.oracle_harness.CommandAdapter``), so the planner is tested against a
house it did not model. Scenarios are deterministic joint perturbations of
that same fork (common across candidates by construction).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from itertools import pairwise

from custom_components.adaptive_comfort.core import planning
from custom_components.adaptive_comfort.core.model import ZoneAction
from custom_components.adaptive_comfort.core.response import ZoneMode
from custom_components.adaptive_comfort.core.simulator import OracleHouse
from custom_components.adaptive_comfort.core.types import MODE_FAN, MODE_OFF, Command
from tests.oracle_harness import CommandAdapter, SimZone

Perturbation = Callable[[OracleHouse], None]


def nominal(_house: OracleHouse) -> None:
    """Leave the fork as observed."""


def ambient_shift(offset_k: float) -> Perturbation:
    def apply(house: OracleHouse) -> None:
        base = house.ambient
        house.ambient = lambda hour: base(hour) + offset_k

    return apply


def command_delay(delay_s: float) -> Perturbation:
    def apply(house: OracleHouse) -> None:
        for head in house.heads.values():
            head.spec = replace(head.spec, command_delay_s=delay_s)

    return apply


def joint(*perturbations: Perturbation) -> Perturbation:
    def apply(house: OracleHouse) -> None:
        for perturbation in perturbations:
            perturbation(house)

    return apply


def command_for(zone_id: str, direction: str, action: ZoneAction) -> Command:
    if action.mode is ZoneMode.OFF:
        return Command(zone_id, MODE_OFF)
    if action.mode is ZoneMode.FAN:
        return Command(zone_id, MODE_FAN)
    return Command(zone_id, direction, head_depth_k=action.depth_k)


@dataclass
class OracleForecaster:
    """Roll candidates on forks of ``house``; never touches ``house`` itself."""

    house: OracleHouse
    zones: Sequence[SimZone]
    variants: Mapping[str, Perturbation]
    substep_s: float = 60.0
    calls: list[tuple[str, str, tuple[float, ...]]] | None = None

    @property
    def scenarios(self) -> tuple[str, ...]:
        return tuple(self.variants)

    def rollout(
        self, candidate: planning.Candidate, grid_s: tuple[float, ...], scenario: str
    ) -> planning.Rollout:
        if self.calls is not None:
            self.calls.append((candidate.candidate_id, scenario, grid_s))
        house = self.house.fork()
        house.max_substep_s = self.substep_s
        self.variants[scenario](house)
        adapter = CommandAdapter()
        start_wh = house.energy_wh
        temps = {z.zone_id: [house.room_sensor_level(z.sensed_room)] for z in self.zones}
        for t0, t1 in pairwise(grid_s):
            for zone in self.zones:
                cmd = command_for(
                    zone.zone_id, candidate.direction_at(t0), candidate.action_at(zone.zone_id, t0)
                )
                for head in zone.heads:
                    internal = house.head_reading(head).internal_c
                    house.command(head, adapter.translate(cmd, head, internal))
            house.advance(t1 - t0)
            for zone in self.zones:
                temps[zone.zone_id].append(house.room_sensor_level(zone.sensed_room))
        return planning.Rollout(
            paths={zid: planning.RoomPath(grid_s, tuple(path)) for zid, path in temps.items()},
            energy_wh=house.energy_wh - start_wh,
        )
