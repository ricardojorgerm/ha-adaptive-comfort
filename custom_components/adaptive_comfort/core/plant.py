"""Equipment guards: plant compression clock and per-zone start/stop legality.

This module is the single authority for every timing guard the controller
enforces. The live controller and any planner or diagnostic simulation call
the same functions: simulations roll an immutable :class:`ZoneClock` /
:class:`PlantClock` copy forward with :func:`after_transition` and
:func:`observe_compression` instead of re-implementing the formulas.

Policy (plan A8):

* A **start** (including a direction change, which is a start in the other
  direction) needs ``min_off`` since the last transition and a free slot in
  the rolling start budget (``MAX_STARTS_PER_H``). ``min_off`` spaces stops
  the controller chose; a power limit only pauses a run, which may go on once
  the compressor has rested.
* An ordinary **stop** needs only the short anti-chatter dwell. Stops are not
  rate limited: bounding starts already bounds cycles, and refusing a stop
  traps a room in overshoot.
* The plant ``min_on`` keys off electrical compression evidence, not zone
  clocks. It is a plant-scope constraint the caller composes with zone stops.

Every check returns a :class:`GuardResult` naming the binding guard and its
earliest release so callers can explain a wait and planners can project it.
"""

from __future__ import annotations

from dataclasses import dataclass

from . import power
from .types import ControllerState, GuardResult, HouseSnapshot, Settings

# Rolling budget for starts and direction changes per zone.
MAX_STARTS_PER_H = 3
START_BUDGET_WINDOW_S = 3600.0
# Per-zone anti-chatter dwell (s) after any transition before a stop.
ZONE_CHATTER_S = 180.0
# Rest the compressor gets before a paused run goes on.
PAUSE_REST_S = 300.0
# Start timestamps kept per zone (enough to evaluate the budget window).
_STARTS_KEPT = 10

# Backwards-compatible name: the budget counts starts and direction changes.
MAX_MODE_CHANGES_PER_H = MAX_STARTS_PER_H

GUARD_MIN_OFF = "min_off"
GUARD_START_BUDGET = "start_budget"
GUARD_CHATTER = "chatter"
GUARD_PLANT_MIN_ON = "plant_min_on"


@dataclass(frozen=True)
class GuardLimits:
    """Timer configuration in seconds."""

    min_on_s: float
    min_off_s: float
    chatter_s: float = ZONE_CHATTER_S
    max_starts_per_h: int = MAX_STARTS_PER_H

    @classmethod
    def from_settings(cls, settings: Settings) -> GuardLimits:
        return cls(min_on_s=settings.min_on_min * 60.0, min_off_s=settings.min_off_min * 60.0)


@dataclass(frozen=True)
class ZoneClock:
    """One zone's transition history: on/off since ``since``; recent ``starts``."""

    on: bool = False
    since: float = 0.0
    starts: tuple[float, ...] = ()
    paused: bool = False  # off by a power limit, not by choice


@dataclass(frozen=True)
class PlantClock:
    """Shared compression run clock (epoch s; 0 = idle)."""

    compress_since: float = 0.0
    below_since: float = 0.0


def _blocked(*candidates: tuple[str, float]) -> GuardResult:
    """The binding guard is the one releasing last."""
    guard, release = max(candidates, key=lambda c: c[1])
    return GuardResult(False, guard, release)


def check_start(clock: ZoneClock, limits: GuardLimits, now: float) -> GuardResult:
    """May this zone start (or change direction) at ``now``?"""
    pending: list[tuple[str, float]] = []
    min_off_s = min(PAUSE_REST_S, limits.min_off_s) if clock.paused else limits.min_off_s
    min_off_release = clock.since + min_off_s
    if clock.since > 0.0 and now < min_off_release:
        pending.append((GUARD_MIN_OFF, min_off_release))
    recent = sorted(t for t in clock.starts if now - t < START_BUDGET_WINDOW_S)
    if len(recent) >= limits.max_starts_per_h:
        # A slot frees when the oldest start that keeps the budget full ages out.
        oldest = recent[len(recent) - limits.max_starts_per_h]
        pending.append((GUARD_START_BUDGET, oldest + START_BUDGET_WINDOW_S))
    return _blocked(*pending) if pending else GuardResult.ok()


def check_stop(clock: ZoneClock, limits: GuardLimits, now: float) -> GuardResult:
    """May this zone stop at ``now``? Only the anti-chatter dwell applies."""
    release = clock.since + limits.chatter_s
    if clock.since > 0.0 and now < release:
        return GuardResult(False, GUARD_CHATTER, release)
    return GuardResult.ok()


def check_transition(clock: ZoneClock, limits: GuardLimits, now: float, on: bool) -> GuardResult:
    return check_start(clock, limits, now) if on else check_stop(clock, limits, now)


def after_transition(clock: ZoneClock, now: float, on: bool) -> ZoneClock:
    """Pure roll-forward used by the live commit and by simulations."""
    starts = clock.starts
    if on:
        starts = (*starts, now)[-_STARTS_KEPT:]
    return ZoneClock(on=on, since=now, starts=starts)


def zone_clock(state: ControllerState, zid: str, *, on: bool | None = None) -> ZoneClock:
    """Read-only view of one zone's guard clocks from live state."""
    return ZoneClock(
        on=bool(state.zone(zid).on) if on is None else on,
        since=(state.zone(zid).since or 0.0),
        starts=tuple(state.zone(zid).mode_changes or ()),
        paused=state.zone(zid).paused_ts is not None,
    )


def record_transition(
    state: ControllerState, zid: str, now: float, on: bool, *, paused: bool = False
) -> None:
    """Commit one transition to live state (the only writer of zone clocks)."""
    clock = after_transition(zone_clock(state, zid), now, on)
    state.zone(zid).on = clock.on
    state.zone(zid).since = clock.since
    state.zone(zid).mode_changes = list(clock.starts)
    state.zone(zid).paused_ts = now if paused else None


def transition_allowed(
    state: ControllerState, zid: str, now: float, on: bool, settings: Settings
) -> GuardResult:
    return check_transition(zone_clock(state, zid), GuardLimits.from_settings(settings), now, on)


# -- plant compression -------------------------------------------------------


def compression_evidence(snap: HouseSnapshot) -> bool | None:
    """Authoritative compression flag, else the shared electrical threshold.

    ``None`` means no evidence this sample (no qualified flag and no p_ac).
    """
    if snap.electrical is not None:
        return snap.electrical.compressing
    if snap.compression_active is not None:
        return snap.compression_active
    if snap.p_ac is None:
        return None
    return power.above_compression_floor(snap.p_ac, snap.compression_floor_w)


def observe_compression(clock: PlantClock, now: float, compressing: bool | None) -> PlantClock:
    """Debounced run clock. Missing evidence holds the clock unchanged.

    Brief sub-floor dips (inverter modulation, baseline noise) must not clear
    the run clock: compression ends only after ``START_DEBOUNCE_S`` below
    the floor, the same debounce the start counter uses.
    """
    if compressing is None:
        return clock
    if compressing:
        return PlantClock(clock.compress_since or now, 0.0)
    if clock.compress_since <= 0.0:
        return PlantClock()
    if clock.below_since <= 0.0:
        return PlantClock(clock.compress_since, now)
    if now - clock.below_since >= power.START_DEBOUNCE_S:
        return PlantClock()
    return clock


def plant_clock(state: ControllerState) -> PlantClock:
    return PlantClock(state.plant_compress_since, state.plant_below_since)


def update_plant_clock(state: ControllerState, snap: HouseSnapshot) -> PlantClock:
    """Advance the live plant clock from this sample's compression evidence."""
    clock = plant_clock(state)
    evidence = snap.electrical
    if evidence is None:
        clock = observe_compression(clock, snap.now_ts, compression_evidence(snap))
    elif evidence.compressing is False:
        clock = PlantClock()
    elif evidence.compressing:
        clock = PlantClock(evidence.run_since or clock.compress_since or snap.now_ts)
    # Unknown holds any enforceable clock without inventing a start.
    state.plant_compress_since = clock.compress_since
    state.plant_below_since = clock.below_since
    return clock


def plant_min_on(clock: PlantClock, limits: GuardLimits, now: float) -> GuardResult:
    """Blocked while a live compression run has not reached ``min_on``."""
    if clock.compress_since <= 0.0:
        return GuardResult.ok()
    release = clock.compress_since + limits.min_on_s
    if now < release:
        return GuardResult(False, GUARD_PLANT_MIN_ON, release, scope="plant")
    return GuardResult.ok()
