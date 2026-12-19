"""Closed-loop driver for signed-depth modulation tests.

Feeds room reports through the real ``RoomEvidence`` (distinct report
times), builds snapshots the way the runtime does (``temp`` = evidence
level, raw kept in the evidence), runs ``controller.tick`` and records what
was *issued*. ``check_issued`` enforces the core invariant: the controller's
recorded depth always equals the last depth it actually commanded.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

from custom_components.adaptive_comfort.core import controller
from custom_components.adaptive_comfort.core.head_depth import HeadDepth
from custom_components.adaptive_comfort.core.room_evidence import RoomEvidence
from custom_components.adaptive_comfort.core.types import (
    MODE_COOL,
    MODE_HEAT,
    MODE_OFF,
    STATE_COOLING,
    STATE_HEATING,
    STATE_STANDBY,
    ControllerState,
    Decision,
    HouseSnapshot,
    Settings,
    ZoneSnapshot,
)

NOW = 1_800_000_000.0
MINUTE = 60.0
SENSOR_SIGMA_K = 0.2


def settings(mode: str, **kw) -> Settings:
    """The reported house: target 22.5 ±0.7 K, no adaptive blend, Prefer continuous."""
    base = dict(
        hvac_mode=mode,
        target=22.5,
        band_k=0.7,
        adaptive_blend=0.0,
        prefer_continuous=True,
    )
    base.update(kw)
    return Settings(**base)


def zone(zid: str, temp: float, mode: str, *, on: bool = True, **kw) -> ZoneSnapshot:
    running = STATE_COOLING if mode == MODE_COOL else STATE_HEATING
    defaults = dict(
        zone_id=zid,
        name=zid,
        n_rooms=1,
        temp=temp,
        is_on=on,
        head_state=running if on else STATE_STANDBY,
        head_mode=mode if on else None,
        free_float=(temp,) * 24,
        free_float_trusted=False,
    )
    defaults.update(kw)
    return ZoneSnapshot(**defaults)


def held_state(
    zid: str, depth: float, mode: str, now: float = NOW, *, anchor: bool = True
) -> ControllerState:
    """A head running for an hour in a kept-loaded session at ``depth``."""
    st = ControllerState()
    st.mode = mode
    st.mode_since = now - 86400.0
    st.zone_on[zid] = True
    st.zone_since[zid] = now - 7200.0
    st.zone_parked_since[zid] = now - 3600.0
    HeadDepth(st, zid).sync(depth, now)
    st.zone_depth_changed_ts[zid] = now - 3600.0
    st.zone_park_preferred[zid] = max(depth, 0.5)
    st.zone_last_cmd[zid] = now - 3600.0
    if anchor:
        st.anchor_zone = zid
        st.anchor_since = now - 3600.0
    return st


@dataclass
class Loop:
    """Per-minute closed loop over one or more zones."""

    settings: Settings
    state: ControllerState
    templates: dict[str, ZoneSnapshot]
    now: float = NOW
    evidence: dict[str, RoomEvidence] = field(default_factory=dict)
    issued: dict[str, float | None] = field(default_factory=dict)
    on: dict[str, bool] = field(default_factory=dict)
    log: list[tuple[float, Decision]] = field(default_factory=list)
    initial: dict[str, float | None] = field(default_factory=dict)
    last_report: dict[str, tuple[float, float]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for zid, z in self.templates.items():
            self.evidence.setdefault(zid, RoomEvidence())
            self.on.setdefault(zid, z.is_on)
            depth = self.state.zone_head_depth_k.get(zid)
            self.issued.setdefault(zid, depth)
            self.initial[zid] = depth

    def seed(self, zid: str, readings, *, start: float, period: float = MINUTE) -> None:
        """History before the test window (one report per ``period``)."""
        for i, value in enumerate(readings):
            ts = start + i * period
            self.evidence[zid].observe("external", ts, value, SENSOR_SIGMA_K, ts)
            self.last_report[zid] = (ts, value)

    def report(self, zid: str, value: float | None, ts: float | None = None) -> None:
        ev = self.evidence[zid]
        if value is None:
            ev.missing()
            return
        ts = self.now if ts is None else ts
        ev.observe("external", ts, value, SENSOR_SIGMA_K, self.now)
        self.last_report[zid] = (ts, value)

    def snapshot(self, **kw) -> HouseSnapshot:
        zones = []
        for zid, tmpl in self.templates.items():
            view = self.evidence[zid].view()
            temp = None if view is None else view.level
            mode = tmpl.head_mode or self.state.mode
            running = self.on[zid]
            zones.append(
                replace(
                    tmpl,
                    temp=temp,
                    evidence=view,
                    is_on=running,
                    head_state=(STATE_COOLING if mode == MODE_COOL else STATE_HEATING)
                    if running
                    else STATE_STANDBY,
                    head_mode=mode if running else None,
                    free_float=(temp,) * 24 if temp is not None else (),
                )
            )
        return HouseSnapshot(
            now_ts=self.now, local_hour=14.0, settings=self.settings, zones=zones, **kw
        )

    def tick(self, readings: dict[str, float | None] | None = None, **kw) -> Decision:
        readings = readings or {}
        for zid, value in readings.items():
            self.report(zid, value)
        for zid, (ts, value) in self.last_report.items():
            if zid not in readings:  # polled again: the same report, no new evidence
                self.evidence[zid].observe("external", ts, value, SENSOR_SIGMA_K, self.now)
        decision = controller.tick(self.snapshot(**kw), self.state)
        self.log.append((self.now, decision))
        for cmd in decision.commands:
            if cmd.hvac_mode == MODE_OFF:
                self.on[cmd.zone_id] = False
                self.issued[cmd.zone_id] = None
            elif cmd.hvac_mode in (MODE_HEAT, MODE_COOL):
                self.on[cmd.zone_id] = True
                if cmd.head_depth_k is not None:
                    self.issued[cmd.zone_id] = cmd.head_depth_k
                elif cmd.track_delta is not None:
                    self.issued[cmd.zone_id] = -cmd.track_delta
        check_issued(self)
        self.now += MINUTE
        return decision

    def depth(self, zid: str) -> float | None:
        return self.state.zone_head_depth_k.get(zid)

    def commands(self, zid: str) -> list[tuple[float, object]]:
        return [(ts, c) for ts, d in self.log for c in d.commands if c.zone_id == zid]

    def depth_changes(self, zid: str) -> list[tuple[float, float]]:
        out = []
        last = self.initial.get(zid)
        for ts, cmd in self.commands(zid):
            depth = cmd.head_depth_k
            if depth is None or cmd.hvac_mode == MODE_OFF:
                continue
            if last is None or abs(depth - last) > 1e-9:
                out.append((ts, depth))
                last = depth
        return out

    def offs(self, zid: str) -> list[float]:
        return [ts for ts, c in self.commands(zid) if c.hvac_mode == MODE_OFF]


def check_issued(loop: Loop) -> None:
    """State never reports a depth the heads were not asked for."""
    for zid, depth in loop.state.zone_head_depth_k.items():
        issued = loop.issued.get(zid)
        assert issued is not None and abs(depth - issued) < 1e-9, (
            f"{zid}: state depth {depth} but last issued {issued}"
        )
