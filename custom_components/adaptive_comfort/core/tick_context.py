"""What one tick settles before deciding, and the collector of its commands."""

from __future__ import annotations

from dataclasses import dataclass, field

from . import comfort
from .plant import GuardLimits, GuardResult
from .types import (
    MODE_COOL,
    MODE_HEAT,
    Command,
    ControllerState,
    HouseSnapshot,
    Settings,
    ZoneSnapshot,
)

COMMAND_SPACING_S = 180.0
# Running a fan over a wet coil puts the condensate back into the room, so a
# coil that cooled must dry before its fan may run alone.
COIL_DRY_S = 30.0 * 60.0


@dataclass(frozen=True)
class Bands:
    """This tick's comfort bands.

    ``base`` is the tight comfort band (planner scoring, daily score);
    ``active`` adds the COP efficiency widen and night slack and drives every
    control decision.
    """

    centers: dict[str, float]
    base: dict[str, tuple[float, float]]
    active: dict[str, tuple[float, float]]
    widen_k: float = 0.0
    timing: str = "none"


@dataclass(frozen=True)
class Context:
    """Everything a tick decides from, settled once before the house decides."""

    snap: HouseSnapshot
    zones: list[ZoneSnapshot]
    preset: str
    previous_mode: str
    election: comfort.ModeDecision
    bands: Bands
    limits: GuardLimits
    plant_min_on: bool

    @property
    def settings(self) -> Settings:
        return self.snap.settings

    @property
    def now(self) -> float:
        return self.snap.now_ts

    @property
    def mode(self) -> str:
        return self.election.mode

    @property
    def conditioning(self) -> bool:
        return self.election.mode in (MODE_HEAT, MODE_COOL)


@dataclass
class Dispatch:
    """This tick's outgoing commands, held transitions and per-zone notes."""

    state: ControllerState
    now: float
    diag: dict
    commands: list[Command] = field(default_factory=list)
    blocked: dict[str, GuardResult] = field(default_factory=dict)
    starting_w: float = 0.0  # draw of this tick's starts, not on the meter yet

    def send(self, command: Command) -> None:
        self.commands.append(command)
        room = self.state.zone(command.zone_id)
        room.last_cmd = self.now
        room.last_cmd_mode = command.hvac_mode


def enabled_zones(snap: HouseSnapshot) -> list[ZoneSnapshot]:
    """Zones under adaptive control this tick."""
    s = snap.settings
    return [z for z in snap.zones if z.enabled and s.zone_enabled.get(z.zone_id, True)]


def spacing_elapsed(state: ControllerState, zid: str, now: float) -> bool:
    return now - (state.zone(zid).last_cmd or 0.0) >= COMMAND_SPACING_S
