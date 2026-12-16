"""Offline chronological as-of replay of zone forecasts (plan §12, development only).

Walks recorded Home Assistant history forward in time. At every sample each
zone's observation is built *as of* that instant (last report at or before it;
``unknown``/``unavailable`` stay unknown, stale readings count as missing),
open forecasts are scored with the production :class:`PredictorScorer`
first, sources learn second, and new forecasts are issued last. A source sees
history only through :class:`AsOf`, which cannot read a later row.

Sources: :class:`RecordedSource` replays the deployed controller's own
recorded forecasts (the historical baseline); any object with ``name``,
``learn`` and ``forecasts`` (a development model) can be compared with it on
identical windows. Every score also carries persistence on the same window.

The report splits whole local days chronologically (earlier days train or
warm up, later days are held out), gives day-block bootstrap intervals and
effective sample counts per zone / phase / direction / horizon, applies the
planner's authority gate to held-out evidence, and lists coverage and every
exclusion. Only factual outcomes are scored; nothing here simulates
counterfactual comfort or savings, issues a service call or trains a
production estimator.

Usage (repository root, project virtualenv; keep data and config out of git)::

    PYTHONPATH=. .venv/bin/python scripts/replay.py history.csv [more.csv ...] \\
        --config zones.json [--start 2026-12-05T00:00:00+00:00] [--end ...] \\
        [--out report.json]

``zones.json``::

    {"timezone": "Europe/Lisbon", "half_band_k": 0.6,
     "plant": "sensor.ac_power", "plant_on_above": 150,
     "zones": [{"id": "West", "temperature": "sensor.bedroom_temperature",
                "heads": ["climate.bedroom_aircon", "climate.office_aircon"],
                "recorded": {"60": "sensor.adaptive_comfort_west_predicted_60m"},
                "band": [21.72, 22.92]}]}
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import sys
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from collections.abc import Callable, Hashable, Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field, fields
from datetime import UTC, date, datetime
from pathlib import Path
from statistics import quantiles
from typing import Any, Protocol
from zoneinfo import ZoneInfo

from custom_components.adaptive_comfort.core.planning import (
    skill_gate,
)
from custom_components.adaptive_comfort.core.predictor import (
    HORIZONS_MIN,
    OFF,
    Action,
    EndpointScore,
    EndpointStats,
    ErrorTally,
    EventKey,
    Forecast,
    Observation,
    PredictorScorer,
    StratumKey,
    ZonePlan,
    classify_phase,
)
from custom_components.adaptive_comfort.core.response import Direction, ZoneMode

UNKNOWN_STATES = frozenset({"", "unknown", "unavailable", "none", "null"})
HEAD_ACTIONS: Mapping[str, Action] = {
    "off": OFF,
    "fan_only": Action(ZoneMode.FAN),
    "heat": Action(ZoneMode.CONDITION, Direction.HEAT),
    "cool": Action(ZoneMode.CONDITION, Direction.COOL),
}
RECORDED_MAX_AGE_S = 120.0  # a recorded forecast older than this was not issued now
CI_DRAWS = 1000


def parse_ts(text: str) -> float:
    moment = datetime.fromisoformat(text.strip())
    return (moment if moment.tzinfo else moment.replace(tzinfo=UTC)).timestamp()


# -- history ---------------------------------------------------------------------------


class History:
    """State history sorted stably per entity (file order breaks timestamp ties)."""

    def __init__(self, rows: Mapping[str, Sequence[tuple[float, str]]]) -> None:
        ordered = {entity: sorted(r, key=lambda row: row[0]) for entity, r in rows.items()}
        self._times = {entity: [ts for ts, _ in r] for entity, r in ordered.items()}
        self._states = {entity: [state for _, state in r] for entity, r in ordered.items()}
        self._since = {
            entity: _run_starts(self._times[entity], states)
            for entity, states in self._states.items()
        }

    @classmethod
    def from_csv(cls, paths: Iterable[str | Path]) -> History:
        """Load ``entity_id,state,last_changed`` exports; overlapping rows count once."""
        rows: dict[str, list[tuple[float, str]]] = defaultdict(list)
        seen: set[tuple[str, float, str]] = set()
        for path in paths:
            with open(path, newline="", encoding="utf-8-sig") as handle:
                for record in csv.DictReader(handle):
                    row = (record["entity_id"], parse_ts(record["last_changed"]), record["state"])
                    if row not in seen:
                        seen.add(row)
                        rows[row[0]].append(row[1:])
        return cls(rows)

    def _index(self, entity: str, ts: float) -> int:
        return bisect_right(self._times.get(entity, ()), ts) - 1

    def row(self, entity: str, ts: float) -> tuple[float, str] | None:
        """Last report at or before ``ts``."""
        i = self._index(entity, ts)
        return (self._times[entity][i], self._states[entity][i]) if i >= 0 else None

    def since(self, entity: str, ts: float) -> float | None:
        """When the state reported at ``ts`` began (repeated identical rows do not restart it)."""
        i = self._index(entity, ts)
        return self._since[entity][i] if i >= 0 else None

    def times(self, entity: str, start: float, end: float) -> list[float]:
        """Report times in [start, end)."""
        times = self._times.get(entity, [])
        return times[bisect_left(times, start) : bisect_left(times, end)]

    def span(self, entities: Iterable[str]) -> tuple[float, float]:
        series = [self._times[e] for e in entities if self._times.get(e)]
        if not series:
            raise ValueError("no rows for any zone temperature entity")
        return min(s[0] for s in series), max(s[-1] for s in series)


def _run_starts(times: Sequence[float], states: Sequence[str]) -> list[float]:
    starts: list[float] = []
    for i, ts in enumerate(times):
        starts.append(starts[-1] if i and states[i] == states[i - 1] else ts)
    return starts


@dataclass(frozen=True, slots=True)
class AsOf:
    """History as known at ``ts``: later rows are invisible (no future leakage)."""

    _history: History
    ts: float

    def back(self, seconds: float) -> AsOf:
        """The view ``seconds`` earlier (never later)."""
        return AsOf(self._history, self.ts - max(0.0, seconds))

    def since(self, entity: str) -> float | None:
        return self._history.since(entity, self.ts)

    def state(self, entity: str) -> str | None:
        row = self._history.row(entity, self.ts)
        if row is None or row[1].strip().lower() in UNKNOWN_STATES:
            return None
        return row[1].strip()

    def number(self, entity: str, max_age_s: float = math.inf) -> float | None:
        """Finite numeric value reported within ``max_age_s``, else None."""
        row = self._history.row(entity, self.ts)
        if row is None or self.ts - row[0] > max_age_s:
            return None
        try:
            value = float(row[1])
        except ValueError:
            return None
        return value if math.isfinite(value) else None


# -- configuration and sources ---------------------------------------------------------


@dataclass(frozen=True)
class ZoneSpec:
    zone_id: str
    temperature: str  # room-frame reference sensor
    heads: tuple[str, ...]  # climate entities acting as one zone (mirrors)
    recorded: Mapping[int, str] = field(default_factory=dict)  # horizon_min -> forecast entity
    band: tuple[float, float] | None = None  # enables band-crossing events

    def __post_init__(self) -> None:
        if not set(self.recorded) <= set(HORIZONS_MIN):
            raise ValueError(f"recorded horizons must be among {HORIZONS_MIN} min")


@dataclass(frozen=True)
class ReplaySpec:
    zones: tuple[ZoneSpec, ...]
    timezone: str = "UTC"  # local days for the split and day blocks
    plant: str | None = None  # compressor activity entity (on/off or numeric); else head modes
    plant_on_above: float = 0.0  # numeric plant readings above this run (e.g. W over fan draw)
    half_band_k: float = 0.6
    step_s: float = 60.0
    issue_every_s: float = 300.0
    max_age_s: float = 1800.0  # an older room reading counts as missing
    train_fraction: float = 0.5

    @classmethod
    def from_json(cls, data: Mapping[str, Any]) -> ReplaySpec:
        zones = tuple(
            ZoneSpec(
                zone_id=str(z["id"]),
                temperature=str(z["temperature"]),
                heads=tuple(z["heads"]),
                recorded={int(h): str(e) for h, e in (z.get("recorded") or {}).items()},
                band=(float(z["band"][0]), float(z["band"][1])) if z.get("band") else None,
            )
            for z in data["zones"]
        )
        options = {f.name for f in fields(cls)} - {"zones"}
        return cls(zones, **{name: data[name] for name in options if name in data})

    def day_of(self, ts: float) -> int:
        return datetime.fromtimestamp(ts, ZoneInfo(self.timezone)).date().toordinal()


@dataclass(frozen=True)
class IssueContext:
    """What a source may condition a forecast on at one issue time."""

    zone: ZoneSpec
    ts: float
    initial_c: float
    current: Action | None
    since_s: float | None  # how long ``current`` has held
    plant_on: bool | None
    season: Direction | None  # last conditioning direction seen for the zone

    def forecast(
        self,
        path: Iterable[tuple[float, float]],
        plan: ZonePlan | None = None,
        horizons: tuple[int, ...] | None = None,
    ) -> Forecast:
        """A forecast stamped with this context (default plan: the zone stays off)."""
        plan = plan or ZonePlan.stay_off(plant_quiet=self.plant_on is False)
        return Forecast(
            self.zone.zone_id,
            self.ts,
            self.initial_c,
            tuple(path),
            plan,
            classify_phase(plan, self.current, self.since_s, self.plant_on),
            plan.first.direction or self.season,
            self.zone.band,
            horizons,
        )


class ForecastSource(Protocol):
    name: str

    def learn(self, view: AsOf) -> None:
        """Called once per sample, after that sample's scores."""

    def forecasts(self, view: AsOf, ctx: IssueContext) -> Iterable[Forecast]: ...


@dataclass(frozen=True)
class RecordedSource:
    """The deployed controller's forecasts as recorded at the time.

    The recorded sensor is the free-float trajectory, so its plan is "the zone
    stays off"; it is scored only where that is what happened, and only at
    the horizons that were actually published at the issue time.
    """

    name: str = "recorded"
    max_age_s: float = RECORDED_MAX_AGE_S

    def learn(self, view: AsOf) -> None:
        return None

    def forecasts(self, view: AsOf, ctx: IssueContext) -> Iterable[Forecast]:
        published = {
            horizon: value
            for horizon, entity in sorted(ctx.zone.recorded.items())
            if (value := view.number(entity, self.max_age_s)) is not None
        }
        if not published:
            return ()
        path = [(horizon * 60.0, value) for horizon, value in published.items()]
        return (ctx.forecast(path, horizons=tuple(published)),)


# -- replay ----------------------------------------------------------------------------


@dataclass(frozen=True)
class ReplayResult:
    start: float
    end: float
    scores: Mapping[str, list[EndpointScore]]
    scorers: Mapping[str, PredictorScorer]
    coverage: Mapping[str, Counter[str]]  # zone -> sample and issue exclusions


def zone_action(view: AsOf, heads: Sequence[str]) -> Action | None:
    """The mirrored heads' common selection; unknown or conflicting is None."""
    actions = {HEAD_ACTIONS.get(view.state(head) or "") for head in heads}
    return actions.pop() if len(actions) == 1 else None


def plant_on(view: AsOf, spec: ReplaySpec) -> bool | None:
    """Plant activity from its entity, else from every head's selection.

    A selected heat/cool mode is not compression (parked heads idle in mode),
    so the head fallback can only over-report activity: quiet stays strict.
    """
    if spec.plant is not None:
        state = view.state(spec.plant)
        if state in ("on", "off"):
            return state == "on"
        value = view.number(spec.plant)
        return None if value is None else value > spec.plant_on_above
    actions = [HEAD_ACTIONS.get(view.state(h) or "") for z in spec.zones for h in z.heads]
    if any(a is not None and a.mode is ZoneMode.CONDITION for a in actions):
        return True
    return None if None in actions else False


def _held_s(view: AsOf, heads: Sequence[str], action: Action | None) -> float | None:
    if action is None:
        return None
    starts = [view.since(head) for head in heads]
    return view.ts - max(t for t in starts if t is not None)


def _grid(start: float, end: float, step_s: float) -> list[float]:
    first = math.ceil(start / step_s) * step_s
    return [first + i * step_s for i in range(max(0, math.ceil((end - first) / step_s)))]


def _issue_schedule(
    history: History, spec: ReplaySpec, grid: Sequence[float], end: float
) -> dict[float, list[ZoneSpec]]:
    """Issue at recorded report times when a zone has them (exact time), else on the grid."""
    schedule: dict[float, list[ZoneSpec]] = defaultdict(list)
    for zone in spec.zones:
        candidates = grid
        if zone.recorded and grid:
            times = (history.times(e, grid[0], end) for e in zone.recorded.values())
            candidates = sorted({t for series in times for t in series})
        last = -math.inf
        for ts in candidates:
            if ts - last >= spec.issue_every_s:
                schedule[ts].append(zone)
                last = ts
    return schedule


def replay(
    history: History,
    spec: ReplaySpec,
    sources: Sequence[ForecastSource],
    *,
    start: float | None = None,
    end: float | None = None,
) -> ReplayResult:
    """Score every source over [start, end) in time order: score, learn, issue."""
    first, last = history.span(z.temperature for z in spec.zones)
    start = first if start is None else start
    end = last + spec.step_s if end is None else end
    grid = _grid(start, end, spec.step_s)
    on_grid = set(grid)
    schedule = _issue_schedule(history, spec, grid, end)
    scorers = {s.name: PredictorScorer(day_of=spec.day_of) for s in sources}
    scores: dict[str, list[EndpointScore]] = {s.name: [] for s in sources}
    coverage = {z.zone_id: Counter[str]() for z in spec.zones}
    season: dict[str, Direction | None] = {z.zone_id: None for z in spec.zones}
    for ts in sorted(on_grid | schedule.keys()):
        view = AsOf(history, ts)
        plant = plant_on(view, spec)
        observations = {
            z.zone_id: Observation(
                view.number(z.temperature, spec.max_age_s), zone_action(view, z.heads), plant
            )
            for z in spec.zones
        }
        if ts in on_grid:
            for zone_id, obs in observations.items():
                coverage[zone_id].update(_sample_gaps(obs))
        for source in sources:
            scores[source.name] += scorers[source.name].observe(ts, observations)
        for source in sources:
            source.learn(view)
        for zone_id, obs in observations.items():
            if obs.action is not None and obs.action.direction is not None:
                season[zone_id] = obs.action.direction
        for zone in schedule.get(ts, ()):
            obs = observations[zone.zone_id]
            if obs.temp_c is None:
                coverage[zone.zone_id]["issue_without_temp"] += 1
                continue
            ctx = IssueContext(
                zone,
                ts,
                obs.temp_c,
                obs.action,
                _held_s(view, zone.heads, obs.action),
                plant,
                season[zone.zone_id],
            )
            for source in sources:
                for forecast in source.forecasts(view, ctx):
                    scorers[source.name].register(forecast)
    return ReplayResult(start, end, scores, scorers, coverage)


def _sample_gaps(obs: Observation) -> Iterable[str]:
    yield "ticks"
    if obs.temp_c is None:
        yield "temp_missing"
    if obs.action is None:
        yield "action_unknown"
    if obs.plant_on is None:
        yield "plant_unknown"


# -- report ----------------------------------------------------------------------------


def day_block_ci(
    days: Sequence[tuple[ErrorTally, ...]],
    statistic: Callable[..., float | None],
    *,
    draws: int = CI_DRAWS,
    seed: int = 0,
) -> tuple[float, float] | None:
    """90 % interval of ``statistic`` with whole days resampled (deterministic).

    Each day contributes a tuple of tallies (e.g. model, baseline on the same
    windows); a draw merges each column over the resampled days.
    """
    if len(days) < 2:
        return None
    rng = random.Random(seed)
    values = []
    for _ in range(draws):
        picked = rng.choices(days, k=len(days))
        value = statistic(*(ErrorTally.merged(column) for column in zip(*picked, strict=True)))
        if value is not None:
            values.append(value)
    if len(values) < 2:
        return None
    ventiles = quantiles(values, n=20, method="inclusive")
    return ventiles[0], ventiles[-1]


def _group[K: Hashable, T](items: Iterable[T], key: Callable[[T], K]) -> dict[K, list[T]]:
    groups: dict[K, list[T]] = defaultdict(list)
    for item in items:
        groups[key(item)].append(item)
    return dict(groups)


def _stats(scores: Sequence[EndpointScore], spec: ReplaySpec) -> EndpointStats | None:
    days = {spec.day_of(s.issued_ts) for s in scores if s.independent}
    return EndpointStats.of(ErrorTally.of(scores), days=len(days))


def _metrics(scores: Sequence[EndpointScore], spec: ReplaySpec) -> dict[str, Any] | None:
    stats = _stats(scores, spec)
    if stats is None:
        return None
    by_day = _group(scores, lambda s: spec.day_of(s.issued_ts))
    per_day = [(ErrorTally.of(day),) for day in by_day.values()]
    return {
        "n": stats.n,
        "effective_events": stats.events,
        "days": stats.days,
        "bias_k": stats.bias_k,
        "mae_k": stats.mae_k,
        "persistence_mae_k": stats.reference_mae_k,
        "skill": stats.skill,
        "coverage": stats.coverage,
        "peak_error_k": stats.peak_error_k,
        "persistence_peak_error_k": stats.reference_peak_error_k,
        "ci90": {
            "bias_k": day_block_ci(per_day, lambda t: t.bias_k),
            "mae_k": day_block_ci(per_day, lambda t: t.mae_k),
            "skill": day_block_ci(per_day, lambda t: t.skill),
        },
    }


def _key_fields(key: StratumKey | EventKey) -> dict[str, Any]:
    last = {"horizon_min": key.horizon_min} if isinstance(key, StratumKey) else {"kind": key.kind}
    direction = None if key.direction is None else str(key.direction)
    return {"zone": key.zone_id, "phase": str(key.phase), "direction": direction, **last}


def _source_report(
    result: ReplayResult, name: str, spec: ReplaySpec, held_out: Callable[[EndpointScore], bool]
) -> dict[str, Any]:
    scorer = result.scorers[name]
    by_key = _group(result.scores[name], lambda s: s.key)
    strata = []
    for key in scorer.strata():
        scores = by_key.get(key, [])
        test = [s for s in scores if held_out(s)]
        gate = skill_gate(_stats(test, spec), half_band_k=spec.half_band_k)
        strata.append(
            {
                **_key_fields(key),
                "outcomes": {str(o): n for o, n in sorted(scorer.outcomes(key).items())},
                "train": _metrics([s for s in scores if not held_out(s)], spec),
                "test": _metrics(test, spec),
                "trust": {"trusted": gate.passed, "reasons": [str(r) for r in gate.reasons]},
            }
        )
    events = [
        {**_key_fields(key), **asdict(stats)}
        for key in scorer.event_strata()
        if (stats := scorer.event_stats(key)) is not None
    ]
    open_at_end = {z.zone_id: scorer.open_count(z.zone_id) for z in spec.zones}
    return {"strata": strata, "events": events, "open_at_end": open_at_end}


def _comparisons(
    result: ReplayResult,
    spec: ReplaySpec,
    baseline: str,
    held_out: Callable[[EndpointScore], bool],
) -> list[dict[str, Any]]:
    """Each source against ``baseline`` on identical held-out windows."""
    if baseline not in result.scores:
        return []
    base = {(s.key, s.issued_ts): s for s in result.scores[baseline] if held_out(s)}
    rows = []
    for name, scores in result.scores.items():
        if name == baseline:
            continue
        pairs = [(s, base[s.key, s.issued_ts]) for s in scores if (s.key, s.issued_ts) in base]
        for key, key_pairs in _group(pairs, lambda p: p[0].key).items():
            per_day = [
                (ErrorTally.of(a for a, _ in day), ErrorTally.of(b for _, b in day))
                for day in _group(key_pairs, lambda p: spec.day_of(p[0].issued_ts)).values()
            ]
            model, ref = (ErrorTally.merged(column) for column in zip(*per_day, strict=True))
            rows.append(
                {
                    "source": name,
                    "baseline": baseline,
                    **_key_fields(key),
                    "n": model.n,
                    "mae_k": model.mae_k,
                    "baseline_mae_k": ref.mae_k,
                    "delta_mae_k": _delta_mae(model, ref),
                    "delta_mae_ci90_k": day_block_ci(per_day, _delta_mae),
                    "peak_error_k": model.max_abs,
                    "baseline_peak_error_k": ref.max_abs,
                }
            )
    return rows


def _delta_mae(model: ErrorTally, baseline: ErrorTally) -> float | None:
    if model.mae_k is None or baseline.mae_k is None:
        return None
    return model.mae_k - baseline.mae_k


def build_report(
    result: ReplayResult, spec: ReplaySpec, *, baseline: str = "recorded"
) -> dict[str, Any]:
    """JSON-ready report: window and split, coverage, per-source strata, comparisons."""
    days = list(range(spec.day_of(result.start), spec.day_of(result.end - 1e-6) + 1))
    train = set(days[: int(len(days) * spec.train_fraction)])

    def held_out(score: EndpointScore) -> bool:
        return spec.day_of(score.issued_ts) not in train

    return _rounded(
        {
            "window": {
                "start": datetime.fromtimestamp(result.start, UTC).isoformat(),
                "end": datetime.fromtimestamp(result.end, UTC).isoformat(),
                "train_days": [date.fromordinal(d).isoformat() for d in days if d in train],
                "test_days": [date.fromordinal(d).isoformat() for d in days if d not in train],
            },
            "coverage": {zone: dict(sorted(c.items())) for zone, c in result.coverage.items()},
            "sources": {
                name: _source_report(result, name, spec, held_out) for name in result.scorers
            },
            "comparisons": _comparisons(result, spec, baseline, held_out),
        }
    )


def _rounded(value: Any) -> Any:
    if isinstance(value, float):
        return round(value, 4)
    if isinstance(value, Mapping):
        return {str(k): _rounded(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_rounded(v) for v in value]
    return value


def _fmt(value: float | None, ci: Sequence[float] | None = None) -> str:
    text = "-" if value is None else f"{value:.3f}"
    return text if ci is None else f"{text} [{ci[0]:.3f}, {ci[1]:.3f}]"


def _label(row: Mapping[str, Any]) -> str:
    return f"{row['zone']} {row['phase']}/{row['direction'] or '-'} {row['horizon_min']}m"


def render(report: Mapping[str, Any]) -> str:
    """Compact text summary of the held-out (test) split."""
    window = report["window"]
    lines = [
        f"window {window['start']} .. {window['end']}: "
        f"{len(window['train_days'])} train days, {len(window['test_days'])} test days"
    ]
    for zone, gaps in report["coverage"].items():
        lines.append(f"coverage {zone}: " + ", ".join(f"{k} {v}" for k, v in gaps.items()))
    for name, source in report["sources"].items():
        for row in source["strata"]:
            label = f"{name} {_label(row)}"
            m = row["test"]
            if m is None:
                lines.append(f"{label}: no held-out scores; outcomes {row['outcomes']}")
                continue
            trust = row["trust"]
            verdict = "trusted" if trust["trusted"] else "withheld: " + ", ".join(trust["reasons"])
            lines.append(
                f"{label}: n {m['n']} (effective {m['effective_events']}, {m['days']} days) "
                f"MAE {_fmt(m['mae_k'], m['ci90']['mae_k'])} persistence "
                f"{_fmt(m['persistence_mae_k'])} skill {_fmt(m['skill'])} bias "
                f"{_fmt(m['bias_k'])} - {verdict}"
            )
    for row in report["comparisons"]:
        lines.append(
            f"{row['source']} vs {row['baseline']} {_label(row)}: n {row['n']} dMAE "
            f"{_fmt(row['delta_mae_k'], row['delta_mae_ci90_k'])}"
        )
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("history", nargs="+", type=Path, help="HA history CSV export(s)")
    parser.add_argument("--config", required=True, type=Path, help="zones JSON")
    parser.add_argument("--start", type=parse_ts, help="ISO start (default: first reading)")
    parser.add_argument("--end", type=parse_ts, help="ISO end, exclusive")
    parser.add_argument("--out", type=Path, help="write the JSON report here")
    args = parser.parse_args(argv)
    spec = ReplaySpec.from_json(json.loads(args.config.read_text(encoding="utf-8")))
    result = replay(
        History.from_csv(args.history), spec, [RecordedSource()], start=args.start, end=args.end
    )
    report = build_report(result, spec)
    if args.out is not None:
        args.out.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print(render(report))
    return 0


if __name__ == "__main__":
    sys.exit(main())
