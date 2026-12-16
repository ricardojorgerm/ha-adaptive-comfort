"""Covariate matching and day-block statistics for the passive assessment.

Plan §8 steps 4 and 6 and the detection rule. Pure functions over closed
:class:`RunEpisode` records:

* a recent episode is compared only with reference episodes of the same
  stratum (direction, head set, fans, fan-only heads, shed, Manual) whose
  *pre-event* covariates all fall inside the calipers, with the same door
  regime; unsupported extrapolation is counted as unmatched, never scored.
  Run length is not a covariate: it is an outcome a degraded unit stretches,
  so outcomes are only recorded at horizons the run itself covered;
* each matched episode yields one relative change against the median of its
  nearest reference neighbours, so covariate effects cancel pairwise;
* the cohort effect is the median change, its interval a deterministic
  day-block bootstrap, and normal variability the same statistic over the
  reference compared with itself leave-one-day-out.
"""

from __future__ import annotations

import math
from bisect import insort
from collections import defaultdict
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from random import Random
from statistics import median

from .assessment_types import (
    AssessmentConfig,
    Channel,
    ChannelChange,
    RunEpisode,
    Verdict,
)

BOOTSTRAP_SEED = 1729
# +1: higher is better. -1: lower is better. 0: a shift in either direction is adverse.
ORIENTATION = {
    Channel.THERMAL: 1,
    Channel.DELIVERY_AT_DRIVE: 1,
    Channel.RESPONSE: 1,
    Channel.COIL: 1,
    Channel.COIL_DELAY: -1,
    Channel.ELECTRICAL: 0,
    Channel.COMPRESSOR: 0,
}
_THERMAL_FAMILY = (Channel.THERMAL, Channel.DELIVERY_AT_DRIVE, Channel.RESPONSE)

Scope = tuple[str, ...]
EXOGENOUS: Scope = ()  # weather and time of day only: what the plant cannot shape


def usable_energy_wh(ep: RunEpisode, cfg: AssessmentConfig) -> float | None:
    """Qualified Wh to the primary horizon, or None when too small or uncertain."""
    energy = ep.energy
    if not energy.qualified:
        return None
    wh = energy.at_horizon_wh.get(cfg.primary_horizon_min)
    if wh is None or wh < cfg.min_energy_wh:
        return None
    sigma = energy.sigma_wh.get(cfg.primary_horizon_min)
    if sigma is not None and sigma / wh > cfg.max_energy_rel_sigma:
        return None
    return wh


def channel_value(
    ep: RunEpisode, zone_id: str | None, channel: Channel, cfg: AssessmentConfig
) -> float | None:
    """One episode's value for a channel; None when that evidence is unusable."""
    if not channel.zone_scoped:
        if ep.unmapped_heads or not ep.zones:
            return None
        if channel is Channel.ELECTRICAL:
            return usable_energy_wh(ep, cfg)
        return ep.compressor_hz
    outcome = ep.zones.get(zone_id) if zone_id is not None else None
    if outcome is None or not outcome.eligible:
        return None
    if channel is Channel.COIL:
        return outcome.coil_lift_k
    if channel is Channel.COIL_DELAY:
        return outcome.coil_delay_s
    excess = outcome.excess_k.get(cfg.primary_horizon_min)
    if excess is None or channel is not Channel.RESPONSE:
        return excess
    wh = usable_energy_wh(ep, cfg)
    return None if wh is None else excess / (wh / 1000.0)


def house_scope(ep: RunEpisode) -> Scope:
    """Every served zone: an equivalent call needs equivalent demand everywhere."""
    return tuple(sorted(ep.zones))


def scope_for(ep: RunEpisode, zone_id: str | None) -> Scope:
    return (zone_id,) if zone_id is not None else house_scope(ep)


# --------------------------------------------------------------------------- distance

_REQUIRED, _OPTIONAL, _EXACT, _CYCLIC = range(4)
Vector = tuple[tuple[int, float | None], ...]


def covariate_vector(ep: RunEpisode, scope: Scope) -> Vector | None:
    """Pre-event covariates frozen at the start; None when a scoped zone is absent."""
    dims: list[tuple[int, float | None]] = [
        (_REQUIRED, ep.ambient_c),
        (_CYCLIC, ep.local_hour),
        (_OPTIONAL, ep.solar_clearness),
    ]
    for z in scope:
        outcome = ep.zones.get(z)
        if outcome is None:
            return None
        cov = outcome.covariates
        dims += [
            (_EXACT, 1.0 if cov.door_open else 0.0),
            (_REQUIRED, cov.room_c),
            (_REQUIRED, cov.start_load_k_per_h),
            (_OPTIONAL, cov.depth_k),
            (_OPTIONAL, cov.humidity_ratio),
        ]
    return tuple(dims)


def _scales(cfg: AssessmentConfig, n_zones: int) -> tuple[float, ...]:
    cal = cfg.calipers
    zone = (1.0, cal.room_k, cal.load_k_per_h, cal.depth_k, cal.humidity_ratio)
    return (cal.ambient_k, cal.hour_h, cal.solar, *(zone * n_zones))


def covariate_distance(a: Vector, b: Vector, scales: Sequence[float]) -> float | None:
    """RMS caliper-normalized distance, or None when any caliper or category fails."""
    total = 0.0
    n = 0
    for (kind, x), (_, y), scale in zip(a, b, scales, strict=True):
        if x is None or y is None:
            if kind == _OPTIONAL:
                continue
            return None
        if kind == _EXACT:
            if x != y:
                return None
            continue
        diff = abs(x - y)
        if kind == _CYCLIC:
            diff = min(diff % 24.0, 24.0 - diff % 24.0)
        u = diff / scale
        if u > 1.0:
            return None
        total += u * u
        n += 1
    return math.sqrt(total / n) if n else 0.0


@dataclass(slots=True)
class MatchResult:
    """Matched relative changes (by local day) plus support and rejections."""

    ratios: list[tuple[int, float]] = field(default_factory=list)
    support: dict[int, int] = field(default_factory=dict)  # reference id -> local day
    unmatched: int = 0
    not_informative: int = 0

    def merge(self, other: MatchResult) -> None:
        self.ratios += other.ratios
        self.support.update(other.support)
        self.unmatched += other.unmatched
        self.not_informative += other.not_informative

    def by_day(self) -> dict[int, list[float]]:
        out: dict[int, list[float]] = defaultdict(list)
        for day, ratio in self.ratios:
            out[day].append(ratio)
        return dict(out)


class ReferenceIndex:
    """One stratum's frozen reference with incrementally kept neighbour lists.

    For every (target, scope) asked about, the within-caliper reference
    neighbours are kept sorted; adding or removing a reference episode
    updates those lists in place, so each evaluation only reads them.
    Episodes are immutable: content changes (invalidation) need a new index.
    """

    def __init__(self, config: AssessmentConfig) -> None:
        self._cfg = config
        self.reference: dict[int, RunEpisode] = {}
        self._targets: dict[int, RunEpisode] = {}
        self._near: dict[tuple[int, Scope], list[tuple[float, int]]] = {}
        self._vectors: dict[tuple[int, Scope], Vector | None] = {}

    def __len__(self) -> int:
        return len(self.reference)

    def add(self, ep: RunEpisode) -> None:
        self.reference[ep.episode_id] = ep
        for (tid, scope), near in self._near.items():
            if (
                tid != ep.episode_id
                and (d := self._dist(self._targets[tid], ep, scope)) is not None
            ):
                insort(near, (d, ep.episode_id))

    def remove(self, episode_id: int) -> None:
        self.reference.pop(episode_id, None)
        for near in self._near.values():
            near[:] = [item for item in near if item[1] != episode_id]
        self.forget(episode_id)

    def forget(self, episode_id: int) -> None:
        """Drop cached lists of a target that left the cohorts."""
        if episode_id in self.reference:
            return
        self._targets.pop(episode_id, None)
        for key in [k for k in self._near if k[0] == episode_id]:
            del self._near[key]
        for key in [k for k in self._vectors if k[0] == episode_id]:
            del self._vectors[key]

    def neighbours(self, target: RunEpisode, scope: Scope) -> list[tuple[float, int]]:
        """Within-caliper reference episodes, nearest first (ties by id)."""
        key = (target.episode_id, scope)
        near = self._near.get(key)
        if near is None:
            self._targets[target.episode_id] = target
            near = sorted(
                (d, rid)
                for rid, ref in self.reference.items()
                if rid != target.episode_id and (d := self._dist(target, ref, scope)) is not None
            )
            self._near[key] = near
        return near

    def redundancy(self, episode_id: int) -> int:
        """How many reference neighbours share this reference episode's region."""
        ep = self.reference[episode_id]
        scopes = [(z,) for z in ep.zones] + [house_scope(ep)]
        return sum(len(self.neighbours(ep, scope)) for scope in scopes)

    def _vector(self, ep: RunEpisode, scope: Scope) -> Vector | None:
        key = (ep.episode_id, scope)
        if key not in self._vectors:
            self._vectors[key] = covariate_vector(ep, scope)
        return self._vectors[key]

    def _dist(self, a: RunEpisode, b: RunEpisode, scope: Scope) -> float | None:
        va, vb = self._vector(a, scope), self._vector(b, scope)
        if va is None or vb is None:
            return None
        return covariate_distance(va, vb, _scales(self._cfg, len(scope)))

    def _with_drive(self, a: RunEpisode, b: RunEpisode, d: float, scope: Scope) -> float | None:
        """Add the drive dimension (delivery at similar input)."""
        ea, eb = usable_energy_wh(a, self._cfg), usable_energy_wh(b, self._cfg)
        if ea is None or eb is None:
            return None
        u = abs(math.log(ea / eb)) / self._cfg.calipers.drive_log
        if u > 1.0:
            return None
        dims = len(_scales(self._cfg, len(scope)))
        return math.sqrt((d * d * dims + u * u) / (dims + 1))

    def compare(
        self,
        targets: Iterable[RunEpisode],
        zone_id: str | None,
        channel: Channel,
        *,
        leave_day_out: bool = False,
    ) -> MatchResult:
        """Relative change of each target against its matched reference neighbours."""
        cfg = self._cfg
        out = MatchResult()
        drive = channel is Channel.DELIVERY_AT_DRIVE
        for target in targets:
            x = channel_value(target, zone_id, channel, cfg)
            if x is None:
                continue
            scope = scope_for(target, zone_id)
            candidates: list[tuple[float, int, float]] = []
            for d, rid in self.neighbours(target, scope):
                ref = self.reference[rid]
                if leave_day_out and ref.local_day == target.local_day:
                    continue
                if not leave_day_out and ref.end_ts > target.start_ts:
                    continue
                value = channel_value(ref, zone_id, channel, cfg)
                if value is None:
                    continue
                if drive and (d := self._with_drive(target, ref, d, scope)) is None:
                    continue
                candidates.append((d, rid, value))
            if len(candidates) < cfg.min_neighbors:
                out.unmatched += 1
                continue
            if drive:
                candidates.sort()
            near = candidates[: cfg.max_neighbors]
            ref_value = median(item[2] for item in near)
            refs = [self.reference[item[1]] for item in near]
            if not _informative(channel, zone_id, refs, ref_value, cfg):
                out.not_informative += 1
                continue
            out.support.update((ep.episode_id, ep.local_day) for ep in refs)
            out.ratios.append((target.local_day, (x - ref_value) / abs(ref_value)))
        return out


def _informative(
    channel: Channel,
    zone_id: str | None,
    near: Sequence[RunEpisode],
    ref_value: float,
    cfg: AssessmentConfig,
) -> bool:
    """A reference response below its own noise cannot anchor a relative change."""
    if channel in _THERMAL_FAMILY:
        h = cfg.primary_horizon_min
        outcomes = [ep.zones[zone_id] for ep in near if zone_id in ep.zones]
        excess = [o.excess_k[h] for o in outcomes if h in o.excess_k]
        sigma = [o.excess_sigma_k[h] for o in outcomes if h in o.excess_sigma_k]
        if not excess:
            return False
        floor = max(cfg.min_informative_k, 2.0 * median(sigma) if sigma else 0.0)
        return median(excess) >= floor
    if channel is Channel.COIL:
        return ref_value >= cfg.min_coil_lift_k
    if channel is Channel.COIL_DELAY:
        return ref_value >= cfg.min_coil_delay_s
    if channel is Channel.ELECTRICAL:
        return ref_value >= cfg.min_energy_wh
    return ref_value >= cfg.min_compressor_hz


# --------------------------------------------------------------------------- statistics


def _quantile(sorted_values: Sequence[float], q: float) -> float:
    pos = q * (len(sorted_values) - 1)
    lo = math.floor(pos)
    hi = min(lo + 1, len(sorted_values) - 1)
    return sorted_values[lo] + (pos - lo) * (sorted_values[hi] - sorted_values[lo])


def day_block_interval(
    days: Sequence[int],
    statistic: Callable[[Sequence[int]], float | None],
    n_days: int,
    level: float,
    draws: int,
    seed: int,
) -> tuple[float, float] | None:
    """Central ``level`` interval of ``statistic`` over ``n_days`` resampled days.

    Whole days are the resampling unit, so within-day clustering (repeated
    cycles under one weather pattern) cannot shrink the interval.
    """
    if not days or n_days < 1:
        return None
    rng = Random(seed)
    pool = sorted(days)
    stats = sorted(
        value
        for _ in range(draws)
        if (value := statistic([rng.choice(pool) for _ in range(n_days)])) is not None
    )
    if not stats:
        return None
    tail = (1.0 - level) / 2.0
    return _quantile(stats, tail), _quantile(stats, 1.0 - tail)


def pooled_median(by_day: dict[int, list[float]]) -> Callable[[Sequence[int]], float]:
    return lambda days: median(v for d in days for v in by_day[d])


def channel_change(
    channel: Channel,
    zone_id: str | None,
    recent: MatchResult,
    null: Callable[[], MatchResult],
    cfg: AssessmentConfig,
    *,
    held: bool,
) -> ChannelChange:
    """Verdict for one channel: support gates, practical effect, then intervals.

    ``held`` means this channel currently sustains a finding: it stays
    adverse until the effect recovers inside the smaller exit threshold.
    Intervals are computed lazily, only when the point effect could change
    the verdict.
    """
    by_day = recent.by_day()
    ref_days = set(recent.support.values())
    base = {
        "channel": channel,
        "zone_id": zone_id,
        "recent_runs": len(recent.ratios),
        "recent_days": len(by_day),
        "reference_runs": len(recent.support),
        "reference_days": len(ref_days),
        "unmatched": recent.unmatched,
    }
    gaps = [
        f"{label} {have}/{need}"
        for label, have, need in (
            ("recent runs", len(recent.ratios), cfg.recent_runs),
            ("recent days", len(by_day), cfg.recent_days),
            ("matched reference runs", len(recent.support), cfg.reference_runs),
            ("matched reference days", len(ref_days), cfg.reference_days),
        )
        if have < need
    ]
    if gaps:
        verdict = Verdict.INSUFFICIENT
        if recent.not_informative and not recent.ratios:
            verdict = Verdict.NOT_INFORMATIVE
            gaps.append("reference response below its own noise")
        return ChannelChange(verdict=verdict, reasons=tuple(gaps), **base)
    effect = median(r for _, r in recent.ratios)
    day_effects = tuple((d, median(v)) for d, v in sorted(by_day.items()))
    base.update(effect=effect, day_effects=day_effects)
    adverse_side = effect * ORIENTATION[channel] <= 0.0
    if held:
        still = abs(effect) >= cfg.exit_threshold and adverse_side
        return ChannelChange(
            verdict=Verdict.ADVERSE if still else Verdict.UNCHANGED,
            threshold=cfg.exit_threshold,
            reasons=("held finding: exit threshold",),
            **base,
        )
    if abs(effect) < cfg.effect_threshold:
        return ChannelChange(
            verdict=Verdict.UNCHANGED,
            threshold=cfg.effect_threshold,
            reasons=("within practical threshold",),
            **base,
        )
    null_days = null().by_day()
    if len(null_days) < cfg.null_min_days:
        return ChannelChange(
            verdict=Verdict.INSUFFICIENT,
            reasons=(f"normal variability uncalibrated {len(null_days)}/{cfg.null_min_days} days",),
            **base,
        )
    n = len(by_day)
    draws, level = cfg.bootstrap_draws, cfg.interval_level
    band = day_block_interval(
        list(null_days), pooled_median(null_days), n, level, draws, BOOTSTRAP_SEED
    )
    interval = day_block_interval(
        list(by_day), pooled_median(by_day), n, level, draws, BOOTSTRAP_SEED + 1
    )
    assert band is not None and interval is not None
    if effect < 0.0:
        threshold = max(cfg.effect_threshold, -band[0])
        shifted = effect <= -threshold and interval[1] < band[0]
    else:
        threshold = max(cfg.effect_threshold, band[1])
        shifted = effect >= threshold and interval[0] > band[1]
    verdict = Verdict.UNCHANGED
    if shifted:
        verdict = Verdict.ADVERSE if adverse_side else Verdict.IMPROVED
    return ChannelChange(
        verdict=verdict,
        interval=interval,
        normal_band=band,
        threshold=threshold,
        reasons=() if shifted else ("interval overlaps normal variability",),
        **base,
    )
