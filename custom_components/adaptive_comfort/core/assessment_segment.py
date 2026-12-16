"""Streaming natural-episode segmentation and frozen pre-event measurement.

Plan §8 steps 3 and 5. Episodes are cut from the shared electrical evidence
only: a start is the one debounce's backdated ``run_since``; a stop is the
first sample after the last ``power.above_compression_floor`` reading of the
run the same tracker just ended. Nothing here detects compression on its own.

An episode runs from that start through ordinary cycling (a restart within
the quiet window under an unchanged context) to its stop and a recovery tail.
Head-set, fan, direction, shed and Manual changes segment it. Each closed
window is measured by :func:`measure_episode`, a pure function of the frozen
pre-event samples and the samples inside the window:

* the passive path is the common model's free forecast issued *before* the
  start (later forecasts are never consulted);
* the room response is ``sign * ((T_obs - T_passive) - pre-event offset)``
  at horizons counted from start + learned latency;
* energy is the qualified signed residual integrated with the shared
  ``power.IntervalEnergy`` step-hold convention, never clamped.
"""

from __future__ import annotations

import math
from collections import defaultdict, deque
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from itertools import pairwise
from statistics import median

from .assessment_integrity import (
    designated_reading,
    qualified_residual_w,
    telemetry_contradicts,
    telemetry_values,
)
from .assessment_types import (
    AssessmentConfig,
    AssessmentObservation,
    CorroborationKind,
    EndReason,
    EnergyLedger,
    Mark,
    PassiveForecast,
    PhaseDurations,
    RunEpisode,
    ZoneCovariates,
    ZoneOutcome,
    ambient_usable,
)
from .numeric import is_finite
from .power import IntervalEnergy, above_compression_floor
from .response import Direction
from .series import TimeSeries

Obs = AssessmentObservation


@dataclass(slots=True)
class OpenEpisode:
    """Mutable builder for the episode in progress (segmenter internal)."""

    episode_id: int
    start_ts: float
    start: Obs  # sample that confirmed the start: context and topology freeze here
    pre: tuple[Obs, ...]  # observed quiet samples before the start
    samples: list[Obs]  # samples at or after the start
    edges: list[tuple[float, bool]]  # (ts, compressing) beginning with (start, True)
    run_signature: tuple
    pre_quiet_s: float
    marks: set[Mark] = field(default_factory=set)
    tail_signature: tuple | None = None

    @property
    def running(self) -> bool:
        return self.edges[-1][1]

    @property
    def stop_ts(self) -> float | None:
        return None if self.running else self.edges[-1][0]


class EpisodeSegmenter:
    """Turns the finalized sample stream into closed :class:`RunEpisode` records."""

    def __init__(self, config: AssessmentConfig) -> None:
        self._cfg = config
        self._buffer: deque[Obs] = deque()
        self._retain_s = config.min_quiet_s + config.censor_gap_s
        self._last_ts: float | None = None
        self._observed_from: float | None = None
        self._quiet_since: float | None = None
        self._open: OpenEpisode | None = None
        self.next_episode_id = 1

    @property
    def open_episode(self) -> OpenEpisode | None:
        return self._open

    @property
    def last_ts(self) -> float | None:
        return self._last_ts

    def push(self, obs: Obs) -> list[RunEpisode]:
        """Consume one sample; returns the episodes it closed (oldest first)."""
        closed: list[RunEpisode] = []
        if not is_finite(obs.ts):
            return closed
        last = self._last_ts
        if last is not None:
            if obs.ts == last:
                return closed  # a repeated poll adds no evidence
            if obs.ts < last:
                closed += self.abort(EndReason.CLOCK)
            elif obs.ts - last > self._cfg.censor_gap_s:
                closed += self.abort(EndReason.GAP)
            if obs.restarted:
                closed += self.abort(EndReason.RESTART)
        self._last_ts = obs.ts
        if self._observed_from is None:
            self._observed_from = obs.ts
        self._buffer.append(obs)
        while self._buffer and self._buffer[0].ts < obs.ts - self._retain_s:
            self._buffer.popleft()
        closed += self._advance(obs)
        return closed

    def abort(self, reason: EndReason) -> list[RunEpisode]:
        """Close any open episode at its last sample and forget the phase."""
        closed: list[RunEpisode] = []
        if self._open is not None:
            win = self._open
            closed.append(self._close(win.samples[-1].ts if win.samples else win.start_ts, reason))
        self._buffer.clear()
        self._quiet_since = None
        self._observed_from = None
        return closed

    # ------------------------------------------------------------------ internals

    def _advance(self, obs: Obs) -> list[RunEpisode]:
        compressing = obs.electrical.compressing
        win = self._open
        if win is None:
            if compressing:
                self._begin(obs, self._run_edge(obs, None))
            elif compressing is False:
                if self._quiet_since is None:
                    self._quiet_since = self._observed_from
            else:
                self._quiet_since, self._observed_from = None, obs.ts
            return []
        if compressing is None:  # phase hidden: what follows is unobserved
            end = win.samples[-1].ts if win.samples else win.start_ts
            episode = self._close(end, EndReason.GAP)
            self._quiet_since, self._observed_from = None, obs.ts
            return [episode]
        win.samples.append(obs)
        if compressing and win.running:
            run_since = obs.electrical.run_since
            if is_finite(run_since) and run_since > win.edges[-1][0]:
                win.edges.append((run_since, False))  # the tracker ended and restarted a run
        if compressing and not win.running:
            edge = self._run_edge(obs, win.edges[-1][0])
            stop = win.edges[-1][0]
            if edge - stop < self._cfg.min_quiet_s and (
                obs.context.run_signature() == win.run_signature
            ):
                win.edges.append((edge, True))  # ordinary cycling within one episode
                win.tail_signature = None
            else:
                closed = [self._close(edge, EndReason.NEXT_START)]
                self._quiet_since = stop
                self._begin(obs, edge)
                return closed
        elif not compressing and win.running:
            win.edges.append((_stop_edge(win, obs), False))
            win.tail_signature = obs.context.tail_signature()
        return self._check_boundaries(win, obs)

    def _check_boundaries(self, win: OpenEpisode, obs: Obs) -> list[RunEpisode]:
        cfg = self._cfg
        ctx = obs.context
        if win.running:
            # Heads releasing at the end of a run precede the debounced stop: wait for it.
            same_operation = ctx.tail_signature() == win.start.context.tail_signature()
            changed_heads = bool(ctx.active_heads) and ctx.run_signature() != win.run_signature
            if not same_operation or changed_heads:
                closed = [self._close(obs.ts, EndReason.CONTEXT_CHANGE)]
                self._begin(obs, obs.ts, mid_run=True)
                return closed
        else:
            stop = win.stop_ts
            assert stop is not None
            if win.tail_signature is not None and ctx.tail_signature() != win.tail_signature:
                closed = [self._close(obs.ts, EndReason.CONTEXT_CHANGE)]
                self._quiet_since = stop
                return closed
            if obs.ts - stop >= cfg.tail_s:
                closed = [self._close(stop + cfg.tail_s, EndReason.TAIL_COMPLETE)]
                self._quiet_since = stop
                return closed
        if len(win.samples) >= cfg.max_episode_samples:
            running, stop = win.running, win.stop_ts
            closed = [self._close(obs.ts, EndReason.MAX_LENGTH)]
            if running:
                self._begin(obs, obs.ts, mid_run=True)
            else:
                self._quiet_since = stop
            return closed
        return []

    def _run_edge(self, obs: Obs, floor_ts: float | None) -> float:
        """Backdated start of the current run from the shared debounce."""
        run_since = obs.electrical.run_since
        edge = run_since if is_finite(run_since) and run_since <= obs.ts else obs.ts
        edge = max(edge, obs.ts - self._cfg.censor_gap_s)
        return edge if floor_ts is None else max(edge, floor_ts)

    def _begin(self, obs: Obs, start: float, *, mid_run: bool = False) -> None:
        cfg = self._cfg
        if self._observed_from is not None:
            start = max(start, self._observed_from)
        quiet_since = self._quiet_since
        settled = quiet_since is not None and quiet_since <= start
        pre_quiet = start - quiet_since if settled else 0.0
        lo = max(start - cfg.min_quiet_s, quiet_since if settled else start)
        marks: set[Mark] = set()
        if mid_run:
            marks.add(Mark.MID_RUN_START)
        elif pre_quiet < cfg.min_quiet_s or not obs.electrical.start_observed:
            marks.add(Mark.SHORT_QUIET)
        self._open = OpenEpisode(
            episode_id=self.next_episode_id,
            start_ts=start,
            start=obs,
            pre=tuple(o for o in self._buffer if lo <= o.ts < start),
            samples=[o for o in self._buffer if o.ts >= start],
            edges=[(start, True)],
            run_signature=obs.context.run_signature(),
            pre_quiet_s=pre_quiet,
            marks=marks,
        )
        self.next_episode_id += 1
        self._quiet_since = None

    def _close(self, end_ts: float, reason: EndReason) -> RunEpisode:
        win = self._open
        assert win is not None
        self._open = None
        return measure_episode(win, end_ts, reason, self._cfg)


def _stop_edge(win: OpenEpisode, obs: Obs) -> float:
    """First sample after the run's last reading on the shared compression edge."""
    last_on = win.edges[-1][0]
    stop = obs.ts
    for o in reversed(win.samples):
        if o.ts <= last_on:
            break
        ev = o.electrical
        if ev.p_ac_w is not None and above_compression_floor(ev.p_ac_w, ev.floor_w):
            break
        stop = o.ts
    return max(stop, last_on)


# --------------------------------------------------------------------------- measurement


def integrate_wh(
    samples: Sequence[Obs], start: float, end: float, watts: Callable[[Obs], float | None]
) -> float | None:
    """Wh over [start, end] with the shared ``IntervalEnergy`` step hold.

    Each sample's value holds over (previous sample, ts]; a sample beyond
    ``end`` holds back to ``end``. Any unknown value or over-long gap voids the
    window rather than reading as a lower draw.
    """
    if end <= start:
        return 0.0 if end == start else None
    acc = IntervalEnergy()
    acc.restart(start)
    reached = start
    for o in samples:
        if o.ts <= start:
            continue
        at = min(o.ts, end)
        acc.add(at, watts(o))
        reached = at
        if o.ts >= end:
            break
    mean = acc.mean_w()
    if mean is None or reached < end:
        return None
    return mean * (end - start) / 3600.0


def _on_intervals(edges: Sequence[tuple[float, bool]], end: float) -> list[tuple[float, float]]:
    intervals: list[tuple[float, float]] = []
    on_since: float | None = None
    for ts, on in edges:
        if ts > end:
            break
        if on and on_since is None:
            on_since = ts
        elif not on and on_since is not None:
            intervals.append((on_since, ts))
            on_since = None
    if on_since is not None:
        intervals.append((on_since, end))
    return intervals


def _within(ts: float, intervals: Iterable[tuple[float, float]]) -> bool:
    return any(lo <= ts < hi for lo, hi in intervals)


def _frozen_forecast(
    pre: Sequence[Obs], zone_id: str, start: float, cfg: AssessmentConfig
) -> PassiveForecast | None:
    """The latest free forecast issued before the start; nothing later counts."""
    for o in reversed(pre):
        zone = o.zones.get(zone_id)
        forecast = zone.passive if zone else None
        if (
            forecast is not None
            and forecast.well_formed()
            and forecast.issued_ts <= o.ts
            and start - forecast.issued_ts <= cfg.forecast_max_age_s
        ):
            return forecast
    return None


@dataclass(slots=True)
class _Context:
    """Shared, already-clipped inputs for measuring one episode."""

    win: OpenEpisode
    start: float
    end: float
    reason: EndReason
    window: list[Obs]  # samples in [start, end]
    holdable: list[Obs]  # last pre sample + every window sample (+ one after end)
    on: list[tuple[float, float]]
    run_end: float  # end of the last compressing interval: horizons must lie inside
    stop: float | None
    direction: Direction | None
    sign: float
    latency_s: float
    cfg: AssessmentConfig


def measure_episode(
    win: OpenEpisode, end_ts: float, reason: EndReason, cfg: AssessmentConfig
) -> RunEpisode:
    """Pure measurement of one closed window from frozen pre-event inputs."""
    start = win.start_ts
    end = max(end_ts, start)
    ctx0 = win.start.context
    topology = win.start.topology
    on = _on_intervals(win.edges, end)
    off_edges = [ts for ts, is_on in win.edges if not is_on and ts <= end]
    stop = off_edges[-1] if off_edges and not _within(end - 1e-6, on) else None
    # Keep the boundary reading for electrical integration. Its thermal and
    # operating context belongs to the new segment.
    before_boundary = reason is EndReason.CONTEXT_CHANGE
    window = [o for o in win.samples if start <= o.ts < end]
    after = [o for o in win.samples if o.ts >= end]
    if after and after[0].ts == end and not before_boundary:
        window.append(after.pop(0))
    after = after[:1]
    holdable = [*win.pre[-1:], *window, *after]
    served = sorted({z for h in ctx0.active_heads if (z := topology.zone_of_head(h))})
    forecasts = {z: _frozen_forecast(win.pre, z, start, cfg) for z in served}
    latencies = [f.delivery_latency_s for f in forecasts.values() if f is not None]
    direction = ctx0.direction
    c = _Context(
        win=win,
        start=start,
        end=end,
        reason=reason,
        window=window,
        holdable=holdable,
        on=on,
        run_end=on[-1][1] if on else start,
        stop=stop,
        direction=direction,
        sign=direction.sign if direction else 1.0,
        latency_s=median(latencies) if latencies else 0.0,
        cfg=cfg,
    )
    marks = set(win.marks)
    if reason.interrupting:
        marks.add(Mark.INTERRUPTED)
    if direction is None:
        marks.add(Mark.AMBIGUOUS_DIRECTION)
    ambient = next((o.ambient for o in reversed(win.pre) if ambient_usable(o.ambient)), None)
    if ambient is None:
        marks.add(Mark.AMBIENT_UNAVAILABLE)
    energy, gap_s = _energy(c)
    if not energy.qualified:
        marks.add(Mark.ELECTRICAL_UNQUALIFIED)
    if gap_s > 0.0:
        marks.add(Mark.GAP)
    if energy.pre_load_w is not None and abs(energy.pre_load_w) > cfg.pre_load_max_w:
        marks.add(Mark.PRE_LOAD_OFFSET)
    coil_by_zone = _coil_sources(c, served)
    defrost = _defrost_samples(c, coil_by_zone)
    compressor_hz, telemetry_bad = _telemetry(c)
    if telemetry_bad:
        marks.add(Mark.TELEMETRY_INCONSISTENT)
    ambiguous = _ambiguous_samples(c)
    marked: dict[Mark, set[int]] = {}
    if ambiguous:
        marks.add(Mark.AMBIGUOUS_DIRECTION)
        marked[Mark.AMBIGUOUS_DIRECTION] = ambiguous
    if defrost:
        marks.add(Mark.DEFROST_SUSPECTED)
        marked[Mark.DEFROST_SUSPECTED] = defrost
    zones = {
        z: _measure_zone(c, z, forecasts[z], coil_by_zone.get(z, ()))
        for z in served
        if z in topology.zones
    }
    useful = [zo.time_to_useful_s for zo in zones.values() if zo.time_to_useful_s is not None]
    on_s = sum(hi - lo for lo, hi in on)
    pre_obs = win.pre[-1] if win.pre else win.start
    return RunEpisode(
        episode_id=win.episode_id,
        start_ts=start,
        stop_ts=stop,
        end_ts=end,
        end_reason=reason,
        local_day=pre_obs.local_day,
        local_hour=pre_obs.local_hour,
        direction=direction,
        heads=tuple(sorted(ctx0.active_heads)),
        fans=tuple(sorted((h, f) for h, f in ctx0.fan_by_head.items() if h in ctx0.active_heads)),
        fan_only=tuple(sorted(ctx0.fan_only_heads)),
        unmapped_heads=tuple(sorted(h for h in ctx0.active_heads if not topology.zone_of_head(h))),
        shed=ctx0.shed,
        manual=ctx0.manual,
        ambient_c=ambient.value_c if ambient else None,
        solar_clearness=next(
            (o.solar_clearness for o in reversed(win.pre) if is_finite(o.solar_clearness)), None
        ),
        latency_s=c.latency_s,
        marks=frozenset(marks),
        marked_s={m: _held_seconds(c, idx) for m, idx in marked.items()},
        marked_wh={m: _held_wh(c, idx) for m, idx in marked.items()},
        phases=PhaseDurations(
            pre_quiet_s=win.pre_quiet_s,
            startup_s=min(useful) if useful else None,
            on_s=on_s,
            cycling_off_s=(on[-1][1] - on[0][0] - on_s) if on else 0.0,
            cycles=max(0, len(on) - 1),
            tail_s=end - stop if stop is not None else 0.0,
            gap_s=gap_s,
        ),
        energy=energy,
        zones=zones,
        compressor_hz=compressor_hz,
    )


def _energy(c: _Context) -> tuple[EnergyLedger, float]:
    cfg = c.cfg
    split = c.stop if c.stop is not None else c.end
    on_wh = integrate_wh(c.holdable, c.start, split, qualified_residual_w)
    tail_wh = integrate_wh(c.holdable, split, c.end, qualified_residual_w)
    sigmas = [o.p_sigma_w for o in c.window if is_finite(o.p_sigma_w)]
    sigma_w = sum(sigmas) / len(sigmas) if len(sigmas) == len(c.window) and sigmas else None
    at_h: dict[int, float] = {}
    sig_h: dict[int, float] = {}
    for h in cfg.horizons_min:
        t_h = c.start + c.latency_s + 60.0 * h
        if t_h > c.run_end:
            continue
        wh = integrate_wh(c.holdable, c.start, t_h, qualified_residual_w)
        if wh is not None:
            at_h[h] = wh
            if sigma_w is not None:
                sig_h[h] = sigma_w * (t_h - c.start) / 3600.0  # systematic: fully correlated
    ts = [o.ts for o in c.holdable if o.ts <= c.end]
    gap_s = (
        sum(
            min(b, c.end) - max(a, c.start)
            for a, b in pairwise(ts)
            if b - a > cfg.max_sample_gap_s and min(b, c.end) > max(a, c.start)
        )
        + 0.0
    )
    pre = [
        w
        for o in c.win.pre
        if o.ts >= c.start - cfg.min_quiet_s and (w := qualified_residual_w(o)) is not None
    ]
    residuals = [w for o in c.window if (w := qualified_residual_w(o)) is not None]
    qualified = (
        on_wh is not None and tail_wh is not None and all(o.electrical.qualified for o in c.window)
    )
    return (
        EnergyLedger(
            qualified=qualified,
            on_wh=on_wh,
            tail_wh=tail_wh,
            at_horizon_wh=at_h if qualified else {},
            sigma_wh=sig_h if qualified else {},
            pre_load_w=sum(pre) / len(pre) if pre else None,
            min_residual_w=min(residuals) if residuals else None,
        ),
        gap_s,
    )


def _held_seconds(c: _Context, indices: set[int]) -> float:
    """Seconds held by flagged samples (each holds over (previous, ts])."""
    total = 0.0
    for i in indices:
        prev = c.holdable[i - 1].ts if i > 0 else c.start
        total += max(0.0, min(c.holdable[i].ts, c.end) - max(prev, c.start))
    return total


def _held_wh(c: _Context, indices: set[int]) -> float:
    total = 0.0
    for i in indices:
        prev = c.holdable[i - 1].ts if i > 0 else c.start
        wh = integrate_wh(
            c.holdable, max(prev, c.start), min(c.holdable[i].ts, c.end), qualified_residual_w
        )
        total += wh or 0.0
    return total


def _ambiguous_samples(c: _Context) -> set[int]:
    """Compressing under a conflicting, unknown or switched direction.

    Heads releasing at a stop precede the debounced edge; only an empty head
    set that persists past the shared debounce while still compressing counts.
    """
    flagged: set[int] = set()
    empty_since: float | None = None
    for i, o in enumerate(c.holdable):
        if not (c.start <= o.ts <= c.end) or not _within(o.ts, c.on):
            empty_since = None
            continue
        ctx = o.context
        if ctx.direction_conflict or (
            ctx.active_heads and (ctx.direction is None or ctx.direction != c.direction)
        ):
            flagged.add(i)
        if ctx.active_heads:
            empty_since = None
        else:
            empty_since = o.ts if empty_since is None else empty_since
            if o.ts - empty_since > c.cfg.tail_s:
                flagged.add(i)
    return flagged


def _coil_sources(c: _Context, served: Sequence[str]) -> dict[str, tuple[str, ...]]:
    """Physical coil probes per zone; a probe shared across zones is omitted."""
    topology = c.win.start.topology
    zones_of: dict[str, set[str]] = defaultdict(set)
    for head in c.win.start.context.active_heads:
        source = topology.coil_sources.get(head)
        zone = topology.zone_of_head(head)
        if source and zone:
            zones_of[source].add(zone)
    return {
        z: tuple(sorted(s for s, zs in zones_of.items() if zs == {z}))
        for z in served
        if any(zs == {z} for zs in zones_of.values())
    }


def _room(o: Obs, zone_id: str) -> float | None:
    zone = o.zones.get(zone_id)
    return zone.temp_c if zone and zone.temp_valid and is_finite(zone.temp_c) else None


def _defrost_samples(c: _Context, coil_by_zone: dict[str, tuple[str, ...]]) -> set[int]:
    """Heating coil falling below room after it had lifted: suspected defrost."""
    flagged: set[int] = set()
    if c.direction is not Direction.HEAT:
        return flagged
    for zone_id, sources in coil_by_zone.items():
        for source in sources:
            lifted = False
            for i, o in enumerate(c.holdable):
                if not (c.start <= o.ts <= c.end) or not _within(o.ts, c.on):
                    continue
                coil = designated_reading(o, CorroborationKind.COIL_TEMP, source)
                room = _room(o, zone_id)
                if coil is None or room is None:
                    continue
                if coil - room >= c.cfg.coil_response_k:
                    lifted = True
                elif lifted and coil < room:
                    flagged.add(i)
    for i, o in enumerate(c.holdable):
        if c.start <= o.ts <= c.end and _within(o.ts, c.on) and o.context.defrost_suspected:
            flagged.add(i)
    return flagged


def _telemetry(c: _Context) -> tuple[float | None, bool]:
    """Designated compressor drive and whether it contradicts the meter."""
    cfg = c.cfg
    sources = c.win.start.topology.compressor_sources
    freq_source = sources.get(CorroborationKind.COMPRESSOR_FREQUENCY)
    edges = [ts for ts, _ in c.win.edges if ts <= c.end]
    drive: list[float] = []
    checked = bad = 0
    for o in c.window:
        on = _within(o.ts, c.on)
        hz = designated_reading(o, CorroborationKind.COMPRESSOR_FREQUENCY, freq_source)
        if on and hz is not None and o.ts - c.start >= cfg.telemetry_edge_grace_s:
            drive.append(hz)
        if any(abs(o.ts - e) < cfg.telemetry_edge_grace_s for e in (*edges, c.end)):
            continue
        values = telemetry_values(o)
        if not values:
            continue
        checked += 1
        bad += int(telemetry_contradicts(on, values))
    inconsistent = checked >= 5 and bad / checked > cfg.telemetry_inconsistent_fraction
    if inconsistent or not drive:
        return None, inconsistent
    return median(drive), inconsistent


def _measure_zone(
    c: _Context, zone_id: str, forecast: PassiveForecast | None, coil_sources: Sequence[str]
) -> ZoneOutcome:
    cfg = c.cfg
    win = c.win
    topology = win.start.topology.zones[zone_id]
    marks: set[Mark] = set()
    temps = TimeSeries()
    for o in (*win.pre, *c.window):
        if (t := _room(o, zone_id)) is not None:
            temps.append(o.ts, t)
    zone_pre = [z for o in win.pre if (z := o.zones.get(zone_id)) is not None]
    zone_win = [z for o in c.window if (z := o.zones.get(zone_id)) is not None]
    valid = sum(1 for o in c.window if _room(o, zone_id) is not None)
    if not c.window or valid / len(c.window) < cfg.min_temp_coverage:
        marks.add(Mark.TEMP_COVERAGE)
    sources = {z.temp_source for z in (*zone_pre[-3:], *zone_win)}
    if len(sources) > 1:
        marks.add(Mark.SOURCE_CHANGE)
    if any(z.window_open for z in (*zone_pre[-1:], *zone_win)):
        marks.add(Mark.WINDOW_OPEN)
    innovations = [
        z.innovation_k_per_h
        for o in win.pre
        if o.ts >= c.start - cfg.min_quiet_s
        and (z := o.zones.get(zone_id)) is not None
        and is_finite(z.innovation_k_per_h)
    ]
    if innovations and abs(median(innovations)) > cfg.disturbance_k_per_h:
        marks.add(Mark.DISTURBANCE)
    if forecast is None:
        marks.add(Mark.NO_FORECAST)
    else:
        primary = forecast.at(c.start + c.latency_s + 60.0 * cfg.primary_horizon_min)
        if (
            not forecast.trusted
            or forecast.model_version != topology.model_version
            or (is_finite(forecast.skill_mae_k) and forecast.skill_mae_k > cfg.max_passive_mae_k)
            or primary is None
            or primary[1] > cfg.max_passive_sigma_k
        ):
            marks.add(Mark.PASSIVE_SKILL)
    room_c = temps.value_at(c.start, cfg.max_sample_gap_s)
    sigma_sensor = median([z.temp_sigma_k for z in (*zone_pre[-3:], *zone_win[:1])] or [0.05])
    excess = _excess_fn(c, temps, forecast, sigma_sensor)
    start_load = None
    if forecast is not None:
        p0, p15 = forecast.at(c.start), forecast.at(c.start + 900.0)
        if p0 is not None and p15 is not None:
            start_load = -c.sign * (p15[0] - p0[0]) / 0.25
    depth = next(
        (z.depth_k for z in (*zone_win[:1], *reversed(zone_pre)) if is_finite(z.depth_k)), None
    )
    last_pre = zone_pre[-1] if zone_pre else None
    covariates = ZoneCovariates(
        room_c=room_c,
        start_load_k_per_h=start_load,
        depth_k=depth,
        door_open=last_pre.door_open is not False if last_pre else True,
        humidity_ratio=next(
            (z.humidity_ratio for z in reversed(zone_pre) if is_finite(z.humidity_ratio)), None
        ),
    )
    response = _response(c, excess)
    lifts, delays = _coil_metrics(c, zone_id, coil_sources)
    integrals = _zone_integrals(c, zone_win, zone_id)
    model_wh = None
    if (
        forecast is not None
        and response["area"] is not None
        and is_finite(forecast.capacity_wh_per_k)
        and is_finite(forecast.loss_w_per_k)
        and (e_end := excess(c.end)) is not None
    ):
        model_wh = forecast.capacity_wh_per_k * e_end[0] + forecast.loss_w_per_k * response["area"]
    return ZoneOutcome(
        zone_id=zone_id,
        covariates=covariates,
        marks=frozenset(marks),
        excess_k=response["excess"],
        excess_sigma_k=response["sigma"],
        curve_k=response["curve"],
        time_to_useful_s=response["useful"],
        peak_k=response["peak"],
        peak_s=response["peak_s"],
        area_k_h=response["area"],
        model_delivery_wh=model_wh,
        latent_wh=integrals[0],
        independent_delivery_wh=integrals[1],
        coil_lift_k=sum(lifts) / len(lifts) if lifts else None,
        coil_delay_s=sum(delays) / len(delays) if delays else None,
        proxy=topology.proxy,
        scale_anchored=bool(forecast and forecast.scale_anchored),
        model_version=forecast.model_version if forecast else topology.model_version,
    )


def _excess_fn(
    c: _Context, temps: TimeSeries, forecast: PassiveForecast | None, sigma_sensor: float
) -> Callable[[float], tuple[float, float] | None]:
    """sign * ((T_obs - T_passive) - pre-event offset), with its 1-sigma."""
    if forecast is None:
        return lambda ts: None
    cfg = c.cfg
    offsets = []
    for o in c.win.pre:
        if o.ts < c.start - cfg.t0_window_s:
            continue
        p = forecast.at(o.ts)
        t = temps.value_at(o.ts, cfg.max_sample_gap_s)
        if p is not None and t is not None:
            offsets.append(t - p[0])
    if not offsets:
        p = forecast.at(c.start)
        t = temps.value_at(c.start, cfg.max_sample_gap_s)
        if p is None or t is None:
            return lambda ts: None
        offsets.append(t - p[0])
    d0 = sum(offsets) / len(offsets)
    base_var = sigma_sensor**2 * (1.0 + 1.0 / len(offsets))

    def excess(ts: float) -> tuple[float, float] | None:
        p = forecast.at(ts)
        t = temps.value_at(ts, cfg.max_sample_gap_s)
        if p is None or t is None:
            return None
        return c.sign * ((t - p[0]) - d0), math.sqrt(p[1] ** 2 + base_var)

    return excess


def _response(c: _Context, excess: Callable[[float], tuple[float, float] | None]) -> dict:
    cfg = c.cfg
    t0 = c.start + c.latency_s
    out_e: dict[int, float] = {}
    out_s: dict[int, float] = {}
    for h in cfg.horizons_min:
        t_h = t0 + 60.0 * h
        if t_h <= c.run_end and (e := excess(t_h)) is not None:
            out_e[h], out_s[h] = e
    curve: list[float | None] = []
    for k in range(cfg.curve_span_min // cfg.curve_step_min + 1):
        t_k = t0 + 60.0 * cfg.curve_step_min * k
        if t_k > c.end:
            break
        e = excess(t_k)
        curve.append(e[0] if e else None)
    while curve and curve[-1] is None:
        curve.pop()
    series = [(o.ts, e[0]) for o in c.window if (e := excess(o.ts)) is not None]
    useful = next(
        (
            a[0] - c.start
            for a, b in pairwise(series)
            if a[1] >= cfg.useful_response_k and b[1] >= cfg.useful_response_k
        ),
        None,
    )
    peak = max(series, key=lambda p: p[1]) if series else None
    area = None
    if c.reason is EndReason.TAIL_COMPLETE and series:
        held = TimeSeries()
        for ts, value in series:
            held.append(ts, value)
        mean = held.interval_mean(c.start, c.end, cfg.max_sample_gap_s)
        if mean is not None and mean.coverage >= 0.999 and excess(c.end) is not None:
            area = mean.value * (c.end - c.start) / 3600.0
    return {
        "excess": out_e,
        "sigma": out_s,
        "curve": tuple(curve),
        "useful": useful,
        "peak": peak[1] if peak else None,
        "peak_s": peak[0] - c.start if peak else None,
        "area": area,
    }


def _coil_metrics(
    c: _Context, zone_id: str, sources: Sequence[str]
) -> tuple[list[float], list[float]]:
    """Stable-phase lift and time to coil response, one entry per physical probe."""
    cfg = c.cfg
    lifts: list[float] = []
    delays: list[float] = []
    for source in sources:
        pre = next(
            (
                v
                for o in reversed(c.win.pre)
                if (v := designated_reading(o, CorroborationKind.COIL_TEMP, source)) is not None
            ),
            None,
        )
        stable: list[float] = []
        delay: float | None = None
        for o in c.window:
            coil = designated_reading(o, CorroborationKind.COIL_TEMP, source)
            if coil is None:
                continue
            if delay is None and pre is not None and c.sign * (coil - pre) >= cfg.coil_response_k:
                delay = o.ts - c.start
            room = _room(o, zone_id)
            if room is not None and _within(o.ts, c.on) and o.ts - c.start >= cfg.coil_settle_s:
                stable.append(c.sign * (coil - room))
        if stable:
            lifts.append(median(stable))
        if delay is not None:
            delays.append(delay)
    return lifts, delays


def _zone_integrals(
    c: _Context, zone_win: Sequence, zone_id: str
) -> tuple[float | None, float | None]:
    """Verified cooling latent Wh and independent energy in the useful direction."""

    def watts(attr: str, verified: bool) -> Callable[[Obs], float | None]:
        def read(o: Obs) -> float | None:
            zone = o.zones.get(zone_id)
            if zone is None or (verified and not zone.latent_verified):
                return None
            value = getattr(zone, attr)
            return value if is_finite(value) else None

        return read

    latent = None
    if c.direction is Direction.COOL and zone_win:
        latent = integrate_wh(c.holdable, c.start, c.end, watts("latent_w", True))
    independent = (
        integrate_wh(c.holdable, c.start, c.end, watts("independent_delivery_w", False))
        if zone_win and c.direction is not None
        else None
    )
    return latent, c.sign * independent if independent is not None else None
