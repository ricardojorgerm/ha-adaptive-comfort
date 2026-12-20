"""Records one tick passes between its phases, and the command collector.

``_Context`` holds the settled bands and direction, ``_Selection`` who should
run, ``_Plan`` both plus the regime. ``_Dispatch`` collects the commands and
decides when an unchanged setting is due again.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Collection, Iterable, Mapping
from dataclasses import dataclass, field

from . import comfort, direction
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
HOLD_RETRY_MAX_S = 1800.0  # longest wait between retries of a failed hold send
# Earliest re-send of a chase whose heads flag ``reanchor_due`` (the adapter
# owns the device-frame epsilon). Positive park depth never re-anchors: a
# re-issued SP = internal + margin on a falling supply-air reading is a
# descending ladder (West 22.9→21.0).
HEAD_REANCHOR_MIN_S = 60.0


# Fan assist: a multi-split head cannot run opposite to the shared mode, but
# fan-only mixing can nudge an out-of-band room using house air. Running the
# fan over a wet coil re-evaporates condensate accumulated while cooling
# (latent-heat inefficiency: the moisture must be removed again later), so
# fan assist waits for the coil to dry after the last cooling run.
COIL_DRY_S = 30.0 * 60.0


def _command_with_depth(
    zid: str,
    mode: str,
    setpoint: float | None,
    reason: str,
    depth_k: float,
) -> Command:
    """Build a Command from signed head depth (cool: SP = internal + depth)."""
    d = float(depth_k)
    if d > 0.0:
        return Command(zid, mode, setpoint, reason, head_depth_k=d)
    if d < 0.0:
        return Command(
            zid,
            mode,
            setpoint,
            reason,
            track_delta=-d,
            head_depth_k=d,
        )
    return Command(zid, mode, setpoint, reason, head_depth_k=0.0)


def _reanchor_due(zone: ZoneSnapshot) -> bool:
    """Some available head's device setpoint left its commanded depth.

    The adapter's translator sets ``reanchor_due`` per physical head, so
    opposite errors on mirrored heads never cancel.
    """
    return any(h.available and h.reanchor_due for h in zone.heads)


def _retry_spacing_s(attempts: int) -> float:
    """Double the wait after each failed send, so a deaf head is not polled forever."""
    doublings = min(max(attempts - 1, 0), 10)
    return min(COMMAND_SPACING_S * 2.0**doublings, HOLD_RETRY_MAX_S)


def _depth_command_due(
    state: ControllerState,
    zid: str,
    now: float,
    zone: ZoneSnapshot,
    depth_k: float | None,
    mode: str,
    *,
    force: bool = False,
) -> bool:
    """Emit a depth command on spacing (chase only), forced change, or chase drift.

    Positive park depth is a frozen hold: the adapter keeps each head's
    device setpoint, so it is re-requested only after a head's send timed
    out, was rejected or contradicted, on spacing that doubles per failed
    send (the same frozen target is retried; confirmed heads get no second
    write). Depth steps emit via
    ``force`` (margin escalate, coil-wet walk). Chase drift comes from the
    per-head ``reanchor_due`` flags.
    """
    if force:
        return True
    last = state.zone(zid).last_cmd or 0.0
    elapsed = now - last
    if depth_k is not None and depth_k > 0.0:
        failed = [h.delivery_attempts for h in zone.heads if h.delivery_failed]
        return bool(failed) and elapsed >= _retry_spacing_s(min(failed))
    if elapsed >= COMMAND_SPACING_S:
        return True
    return (
        depth_k is not None
        and depth_k < 0.0
        and mode in (MODE_HEAT, MODE_COOL)
        and elapsed >= HEAD_REANCHOR_MIN_S
        and _reanchor_due(zone)
    )


@dataclass(frozen=True)
class _Bands:
    """This tick's comfort bands.

    ``base`` is the tight comfort band (planner scoring, overshoot);
    ``active`` adds the COP efficiency widen and quiet-night sleeper slack
    and drives every control decision.
    """

    centers: dict[str, float]
    base: dict[str, tuple[float, float]]
    active: dict[str, tuple[float, float]]
    widen_k: float = 0.0
    timing: str = "none"


@dataclass(frozen=True)
class _Context:
    """Everything a tick decides from, settled once before selection.

    ``snap`` carries the elected direction's inputs. ``overshoot`` marks
    zones past the unwidened far edge for no banked reason: their hold
    depth walks up instead of chasing.
    """

    snap: HouseSnapshot
    zones: list[ZoneSnapshot]
    preset: str
    previous_mode: str
    election: comfort.ModeDecision
    bands: _Bands
    limits: GuardLimits
    plant_min_on: bool
    overshoot: dict[str, bool]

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


@dataclass(frozen=True)
class _Selection:
    """Who conditions this tick and in which role (lists keep zone order)."""

    demand: list[ZoneSnapshot]
    helpers: list[ZoneSnapshot]
    free_riders: frozenset[str]
    pack_ids: frozenset[str]
    tevap_ids: frozenset[str]
    quiet_deferred: list[str]
    quiet_cover: str | None
    spread_prior: bool

    @property
    def demand_ids(self) -> frozenset[str]:
        return frozenset(z.zone_id for z in self.demand)

    @property
    def helper_ids(self) -> frozenset[str]:
        return frozenset(z.zone_id for z in self.helpers)

    def without(self, ids: Collection[str]) -> _Selection:
        """This selection with ``ids`` withdrawn from every role that runs a head."""
        return dataclasses.replace(
            self,
            demand=[z for z in self.demand if z.zone_id not in ids],
            helpers=[z for z in self.helpers if z.zone_id not in ids],
            pack_ids=self.pack_ids - frozenset(ids),
            tevap_ids=self.tevap_ids - frozenset(ids),
        )


@dataclass(frozen=True)
class _Plan:
    """The settled wants the per-zone emission turns into commands."""

    ctx: _Context
    selection: _Selection
    want_on: Mapping[str, bool]
    regime: str
    fan_zones: frozenset[str]
    reconciliation: direction.Reconciliation | None


@dataclass
class _Dispatch:
    """This tick's outgoing commands, held transitions and per-zone notes."""

    state: ControllerState
    now: float
    diag: dict
    commands: list[Command] = field(default_factory=list)
    blocked: dict[str, GuardResult] = field(default_factory=dict)

    def send(self, command: Command) -> None:
        self.commands.append(command)
        self.state.zone(command.zone_id).last_cmd = self.now

    def send_depth_if_due(
        self, zone: ZoneSnapshot, mode: str, reason: str, depth_k: float, *, force: bool = False
    ) -> bool:
        """Send a depth command when ``_depth_command_due``; True when sent."""
        if not _depth_command_due(
            self.state, zone.zone_id, self.now, zone, depth_k, mode, force=force
        ):
            return False
        self.send(_command_with_depth(zone.zone_id, mode, None, reason, depth_k))
        return True

    def note(self, key: str, zid: str) -> None:
        self.diag.setdefault(key, []).append(zid)


def _heads(zones: Iterable[ZoneSnapshot]) -> int:
    return sum(z.n_rooms for z in zones)


def _enabled_zones(snap: HouseSnapshot) -> list[ZoneSnapshot]:
    """Zones under adaptive control this tick."""
    s = snap.settings
    return [z for z in snap.zones if z.enabled and s.zone_enabled.get(z.zone_id, True)]


def _spacing_elapsed(state: ControllerState, zid: str, now: float) -> bool:
    return now - (state.zone(zid).last_cmd or 0.0) >= COMMAND_SPACING_S


def _sibling_wanted(plan: _Plan, zid: str) -> bool:
    return any(plan.want_on.get(z.zone_id) and z.zone_id != zid for z in plan.ctx.zones)


def _covering_siblings(plan: _Plan, zid: str) -> list[str]:
    """Other zones conditioning (or about to) whose mixing may cover ``zid``."""
    return [
        z.zone_id
        for z in plan.ctx.zones
        if z.zone_id != zid and (plan.want_on.get(z.zone_id) or z.is_on)
    ]
