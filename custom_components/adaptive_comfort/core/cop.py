"""House COP: aligned ratio-of-sums windows filed into mode-split ledgers.

A window is one interval over which every participating zone's delivery
intervals and the qualified electrical evidence cover the same time. Its
value is delivered thermal Wh / electrical Wh — a ratio of sums, never a
ratio of instantaneous snapshots. A window is discarded, with a reason,
instead of published when the plant direction is idle, conflicting or
unsettled; a fan-only, parked-idle or just-stopped zone may deliver heat no
interval sees; the zone gate (``delivery.delivery_status``) calls an interval
lagging, wrong-direction or unobservable; cooling latent is undefended;
electrical evidence is unqualified or gapped; or a zone's intervals lag.

Zone heat flows scale with the fitted capacitance prior, so every value here
is a scale-dependent model estimate, never a measured COP.

Ledgers are mode-split (``cool|…`` / ``heat|…``) and keep discounted sums of
thermal and electrical Wh, so their value stays a ratio of sums. A window
files at most once per key (replay-safe by end time). Pre-qualification
tables (schema <= 4) are kept read-only for audit and never feed decisions.
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from enum import StrEnum

from .delivery import DeliveryObservation, ResponseStatus, along
from .numeric import finite_float
from .power import MAX_SAMPLE_GAP_S, OUTDOOR_BANDS, HeadActivity
from .types import MODE_COOL, MODE_HEAT, STATE_COOLING, STATE_FAN_ONLY, STATE_HEATING

COP_SCHEMA = 5  # qualified ledgers ("qualified_cop")
LEGACY_COP_SCHEMA = 4  # frozen pre-qualification tables (audit only)
WINDOW_MIN_S = 600.0
WINDOW_MAX_S = 1800.0  # also the publication age limit
SETTLE_S = 300.0  # after a context change, before a window may start
TAIL_S = 300.0  # a stopped head keeps delivering its coil tail this long
MIN_MEAN_POWER_W = 250.0  # cycle edges divide small heat by small power
COP_RANGE = (0.3, 8.0)
LEDGER_DECAY = 0.05  # per filed window
HINT_MIN_WINDOWS = 20
RECENT_WINDOWS = 6
LEGACY_TABLES = {
    "heads": "cop_table",
    "banded": "cop_table_banded",
    "state": "cop_table_state",
    "depth": "cop_table_depth",
}
ACCUMULATING = "accumulating"


class Rejection(StrEnum):
    IDLE = "idle"  # no head conditioning in the elected direction
    CONFLICT = "conflict"  # heating and cooling heads at once
    INCOMPLETE = "incomplete"  # a zone may deliver heat no fit observes
    SEGMENT = "segment"  # direction, head set, Manual or shed changed
    ELECTRICAL = "electrical"  # unqualified electrical evidence
    GAP = "gap"  # electrical samples too far apart
    THERMAL_LAG = "thermal_lag"  # a zone's delivery is still in start-up lag, late or holed
    WRONG_DIRECTION = "wrong_direction"  # the zone gate saw delivery against the mode
    NO_BASIS = "no_passive_basis"  # the zone fit cannot separate AC from passive drift
    LATENT_UNKNOWN = "latent_unknown"  # cooling without a defensible latent term
    LOW_POWER = "low_power"
    IMPLAUSIBLE = "implausible"


# -- keys ---------------------------------------------------------------------------


def cop_heads_key(mode: str, n_heads: int) -> str:
    """'{cool|heat}|{n}'."""
    return f"{mode}|{int(n_heads)}"


def cop_banded_key(mode: str, n_heads: int, band: str) -> str:
    """'{cool|heat}|{n}|{mild|warm|hot}'."""
    return f"{mode}|{int(n_heads)}|{band}"


def cop_state_key(mode: str, state: str) -> str:
    """'{cool|heat}|{conditioning|park|mixed}'."""
    return f"{mode}|{state}"


def cop_depth_key(mode: str, depth_k: float) -> str:
    """'{cool|heat}|{±0.5 grid}'."""
    stepped = round(float(depth_k) * 2.0) / 2.0
    return f"{mode}|{stepped:+.1f}"


def control_state_key(any_conditioning: bool, any_parked: bool) -> str | None:
    """House control state: chase/zero-hold heads, positive holds, or both."""
    if any_conditioning and any_parked:
        return "mixed"
    if any_conditioning:
        return "conditioning"
    if any_parked:
        return "park"
    return None


def activity_state(activities: Iterable[HeadActivity]) -> str | None:
    """Control state of the running heads; positive depth (else a park session) holds."""
    holding = [
        a.depth_k > 0.0 if a.depth_k is not None else a.parked for a in activities if a.conditioning
    ]
    return control_state_key(not all(holding), any(holding))


def cop_sample_mode(controller_mode: str, *, any_heating: bool, any_cooling: bool) -> str | None:
    """Ledger mode, or None when the controller and plant do not agree on one.

    Heating and cooling heads at once cannot share one compressor direction,
    and a lagged ``hvac_action`` after a mode change must not file one
    season's physics under the other: both skip.
    """
    if any_heating and any_cooling:
        return None
    if controller_mode == MODE_HEAT and any_heating:
        return MODE_HEAT
    if controller_mode == MODE_COOL and any_cooling:
        return MODE_COOL
    return None


# -- window context -------------------------------------------------------------------


@dataclass(frozen=True)
class WindowContext:
    """What must hold across one window; any change segments it."""

    mode: str
    zones: frozenset[str]
    n_heads: int
    manual: bool = False
    shed: bool = False


@dataclass(frozen=True)
class WindowLabels:
    """Ledger labels; one that changes inside a window is dropped (None)."""

    band: str | None = None
    state: str | None = None
    depth: str | None = None

    def agree(self, other: WindowLabels) -> WindowLabels:
        return WindowLabels(
            self.band if self.band == other.band else None,
            self.state if self.state == other.state else None,
            self.depth if self.depth == other.depth else None,
        )


def _uncovered(activity: HeadActivity) -> bool:
    """May move heat that no thermal fit observes (fan over a coil, idle hold, tail)."""
    if activity.conditioning:
        return False
    if activity.action == STATE_FAN_ONLY or activity.parked:
        return True
    return activity.off_for_s is None or activity.off_for_s < TAIL_S


def window_context(
    controller_mode: str, activities: Iterable[HeadActivity], *, manual: bool, shed: bool
) -> WindowContext | Rejection:
    """The window this tick may extend, or why no window can be open."""
    activities = list(activities)
    heating = any(a.action == STATE_HEATING for a in activities)
    cooling = any(a.action == STATE_COOLING for a in activities)
    if heating and cooling:
        return Rejection.CONFLICT
    mode = cop_sample_mode(controller_mode, any_heating=heating, any_cooling=cooling)
    if mode is None:
        return Rejection.IDLE
    if any(_uncovered(a) for a in activities):
        return Rejection.INCOMPLETE
    running = [a for a in activities if a.conditioning]
    return WindowContext(
        mode=mode,
        zones=frozenset(a.zone_id for a in running),
        n_heads=sum(a.n_heads for a in running),
        manual=manual,
        shed=shed,
    )


def window_labels(
    mode: str, activities: Iterable[HeadActivity], band: str | None, *, manual: bool
) -> WindowLabels:
    """Band, control-state and depth labels; Manual heads do not run our depth."""
    if manual:
        return WindowLabels(band=band)
    running = [a for a in activities if a.conditioning]
    state = activity_state(running)
    depth = None
    if running and all(a.depth_k is not None for a in running):
        bins = sorted({cop_depth_key(mode, a.depth_k) for a in running if a.depth_k is not None})
        # Mixed depths keep an explicit composite key, never one zone's bin.
        depth = (
            bins[0] if len(bins) == 1 else f"{mode}|" + "/".join(b[len(mode) + 1 :] for b in bins)
        )
    return WindowLabels(band, None if state is None else cop_state_key(mode, state), depth)


# -- alignment -------------------------------------------------------------------------


# The zone gate's verdicts that keep an interval out of a house window.
_ZONE_REJECTIONS = {
    ResponseStatus.LAG: Rejection.THERMAL_LAG,
    ResponseStatus.WRONG_DIRECTION: Rejection.WRONG_DIRECTION,
    ResponseStatus.UNAVAILABLE: Rejection.NO_BASIS,
}


@dataclass(frozen=True)
class ThermalInterval:
    """One zone delivery interval: zone-total signed sensible / latent W over [start, end].

    ``status`` is the zone gate's verdict, so the house window applies the
    same sign check (lag vs wrong direction) rather than a threshold of its own.
    """

    zone_id: str
    start_ts: float
    end_ts: float
    status: ResponseStatus
    sensible_w: float = 0.0
    latent_w: float | None = 0.0  # cooling moisture removal (>= 0); None = undefended

    @classmethod
    def from_delivery(
        cls, zone_id: str, observation: DeliveryObservation, n_heads: int
    ) -> ThermalInterval:
        """Scale a sensed-room observation to the zone's mirrored heads."""
        scale = max(1, n_heads)
        latent = observation.latent_w
        return cls(
            zone_id,
            observation.start_ts,
            observation.end_ts,
            observation.status,
            (observation.sensible_w or 0.0) * scale,
            None if latent is None else max(0.0, latent) * scale,
        )

    def delivered_w(self, mode: str) -> float:
        """Heat moved in the mode's direction; cooling counts latent removal once."""
        latent = (self.latent_w or 0.0) if mode == MODE_COOL else 0.0
        return along(mode, self.sensible_w) + latent


@dataclass(frozen=True)
class CopWindow:
    mode: str
    start_ts: float
    end_ts: float
    thermal_wh: float
    electrical_wh: float
    n_heads: int
    labels: WindowLabels = field(default_factory=WindowLabels)

    @property
    def cop(self) -> float:
        return self.thermal_wh / self.electrical_wh


def _overlap_wh(start: float, end: float, watts: float, lo: float, hi: float) -> float:
    return watts * max(0.0, min(end, hi) - max(start, lo)) / 3600.0


class CopAccumulator:
    """Aligns one window at a time. Transient: a restart simply opens a new window."""

    def __init__(self) -> None:
        self._context: WindowContext | None = None
        self._labels = WindowLabels()
        self._floor_ts = 0.0  # earliest admissible window start
        self._last_ts: float | None = None
        self._last_p_ac: float | None = None
        self._electrical: list[tuple[float, float, float]] = []  # (start, end, mean W)
        self._thermal: dict[str, list[ThermalInterval]] = {}
        self.status: str = Rejection.IDLE
        self.rejections: dict[str, int] = {}
        self.recent: deque[CopWindow] = deque(maxlen=RECENT_WINDOWS)
        self.last: CopWindow | None = None  # historical once ``recent`` empties

    def observe(
        self,
        ts: float,
        context: WindowContext | Rejection,
        labels: WindowLabels,
        p_ac_w: float | None,
        intervals: Iterable[ThermalInterval] = (),
    ) -> CopWindow | None:
        """Advance by one control sample; returns a window when one closes."""
        previous, previous_w = self._last_ts, self._last_p_ac
        if previous is not None and ts <= previous:
            return None
        self._last_ts, self._last_p_ac = ts, p_ac_w
        if isinstance(context, Rejection):
            self._discard(context)
            self._context = None
            return None
        if context != self._context:
            self._discard(Rejection.SEGMENT)
            self._context, self._labels, self._floor_ts = context, labels, ts + SETTLE_S
            self.status = ACCUMULATING
            return None
        if p_ac_w is None or previous is None or ts - previous > MAX_SAMPLE_GAP_S:
            self._restart(Rejection.ELECTRICAL if p_ac_w is None else Rejection.GAP, ts, labels)
            return None
        self._labels = self._labels.agree(labels)
        if previous_w is not None and previous >= self._floor_ts:
            # Trapezoid over the segment, as zone interval energy integrates.
            self._electrical.append((previous, ts, 0.5 * (previous_w + p_ac_w)))
        for interval in intervals:
            reason = self._admit(context, interval)
            if reason is not None:
                self._restart(reason, ts, labels)
                return None
        return self._close(context, ts, labels)

    def current_cop(self, now: float) -> float | None:
        """Ratio of sums over the latest valid windows; None once invalid or old."""
        if not self.recent or now - self.recent[-1].end_ts > WINDOW_MAX_S:
            return None
        return sum(w.thermal_wh for w in self.recent) / sum(w.electrical_wh for w in self.recent)

    def publication(self, now: float) -> dict:
        """Status beside the live value; the last window only ever as history."""
        last = self.last
        live = self.current_cop(now) is not None
        return {
            "status": self.status,
            "estimate": "model_scale_dependent",
            "observation_age_s": None if last is None else round(now - last.end_ts),
            "historical_cop": None if last is None or live else round(last.cop, 2),
            "rejections": dict(self.rejections),
        }

    def _admit(self, context: WindowContext, interval: ThermalInterval) -> Rejection | None:
        if interval.zone_id not in context.zones or interval.start_ts < self._floor_ts:
            return None
        chain = self._thermal.setdefault(interval.zone_id, [])
        if chain and interval.end_ts <= chain[-1].end_ts:
            return None  # a replayed fit
        if chain and interval.start_ts > chain[-1].end_ts:
            return Rejection.THERMAL_LAG  # a hole no energy can be integrated over
        reason = _ZONE_REJECTIONS.get(interval.status)
        if reason is not None:
            return reason
        if context.mode == MODE_COOL and interval.latent_w is None:
            return Rejection.LATENT_UNKNOWN
        chain.append(interval)
        return None

    def _close(self, context: WindowContext, ts: float, labels: WindowLabels) -> CopWindow | None:
        chains = [self._thermal.get(zid, []) for zid in sorted(context.zones)]
        if not (self._electrical and all(chains)):
            return self._wait(ts, labels)
        start = max(self._electrical[0][0], *(chain[0].start_ts for chain in chains))
        end = min(chain[-1].end_ts for chain in chains)
        if end - start < WINDOW_MIN_S:
            return self._wait(ts, labels)
        thermal_wh = sum(
            _overlap_wh(i.start_ts, i.end_ts, i.delivered_w(context.mode), start, end)
            for chain in chains
            for i in chain
        )
        electrical_wh = sum(_overlap_wh(a, b, w, start, end) for a, b, w in self._electrical)
        window = CopWindow(
            context.mode, start, end, thermal_wh, electrical_wh, context.n_heads, self._labels
        )
        self._floor_ts, self._labels = end, labels
        self._electrical = [e for e in self._electrical if e[1] > end]
        self._thermal = {z: [i for i in c if i.end_ts > end] for z, c in self._thermal.items()}
        if electrical_wh * 3600.0 / (end - start) < MIN_MEAN_POWER_W:
            return self._invalidate(Rejection.LOW_POWER)
        if not COP_RANGE[0] <= window.cop <= COP_RANGE[1]:
            return self._invalidate(Rejection.IMPLAUSIBLE)
        self.status = ACCUMULATING
        self.recent.append(window)
        self.last = window
        return window

    def _wait(self, ts: float, labels: WindowLabels) -> None:
        """No window yet; a zone that cannot catch up within the limit is lagging."""
        if ts - self._floor_ts > WINDOW_MAX_S:
            self._restart(Rejection.THERMAL_LAG, ts, labels)

    def _count(self, reason: Rejection) -> None:
        self.rejections[reason] = self.rejections.get(reason, 0) + 1

    def _invalidate(self, reason: Rejection) -> None:
        self._count(reason)
        self.status = reason
        self.recent.clear()

    def _discard(self, reason: Rejection) -> None:
        if self._electrical or any(self._thermal.values()):
            self._count(reason)
        self._electrical, self._thermal = [], {}
        self.status = reason
        self.recent.clear()

    def _restart(self, reason: Rejection, ts: float, labels: WindowLabels) -> None:
        """Drop the open window but keep its (still valid) context."""
        self._discard(reason)
        self._floor_ts, self._labels = ts, labels


# -- ledgers ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LedgerEntry:
    """Discounted thermal and electrical Wh sums for one key (value = ratio of sums)."""

    thermal_wh: float
    electrical_wh: float
    windows: int
    last_ts: float

    @property
    def cop(self) -> float:
        return self.thermal_wh / self.electrical_wh

    def add(self, window: CopWindow) -> LedgerEntry:
        keep = 1.0 - LEDGER_DECAY
        return LedgerEntry(
            self.thermal_wh * keep + window.thermal_wh,
            self.electrical_wh * keep + window.electrical_wh,
            self.windows + 1,
            window.end_ts,
        )

    def to_list(self) -> list[float]:
        return [self.thermal_wh, self.electrical_wh, self.windows, self.last_ts]

    @classmethod
    def from_list(cls, raw: object) -> LedgerEntry | None:
        if not isinstance(raw, (list, tuple)) or len(raw) != 4:
            return None
        thermal, electrical, windows, last = (finite_float(v) for v in raw)
        if None in (thermal, electrical, windows, last) or not electrical > 0.0:
            return None
        if thermal < 0.0 or windows < 1 or windows != int(windows):
            return None
        return cls(thermal, electrical, int(windows), last)


@dataclass(frozen=True)
class CopHints:
    """Decision-grade COP maps for one mode, from qualified ledgers only."""

    mode: str
    by_head_count: dict[int, float] = field(default_factory=dict)
    by_head_count_banded: dict[int, float] = field(default_factory=dict)  # live band
    by_band: dict[str, float] = field(default_factory=dict)  # ratio of sums over N
    by_depth: dict[float, float] = field(default_factory=dict)


def _window_keys(window: CopWindow) -> dict[str, str | None]:
    labels = window.labels
    return {
        "heads": cop_heads_key(window.mode, window.n_heads),
        "banded": (
            None
            if labels.band is None
            else cop_banded_key(window.mode, window.n_heads, labels.band)
        ),
        "state": labels.state,
        "depth": labels.depth,
    }


def _legacy_table(raw: object) -> dict[str, tuple[float, int]]:
    out: dict[str, tuple[float, int]] = {}
    if not isinstance(raw, Mapping):
        return out
    for key, value in raw.items():
        if isinstance(value, (list, tuple)) and len(value) == 2:
            cop, count = finite_float(value[0]), finite_float(value[1])
            if cop is not None and count is not None:
                out[str(key)] = (cop, int(count))
    return out


def migrate_cop_table_keys(table: object, *, kind: str) -> dict[str, tuple[float, int]]:
    """Rewrite schema-2 (unprefixed) keys into mode-prefixed form.

    Pre-split field data is cooling-dominated; unprefixed keys land under
    ``cool|…``. Already-prefixed keys pass through. ``kind`` is
    ``heads`` | ``banded`` | ``state``.
    """
    out: dict[str, tuple[float, int]] = {}
    for key, value in _legacy_table(table).items():
        if key.startswith((f"{MODE_COOL}|", f"{MODE_HEAT}|")):
            out[key] = value
        elif kind == "state":
            out[cop_state_key(MODE_COOL, key)] = value
        elif kind == "heads" and key.isdigit():
            out[cop_heads_key(MODE_COOL, int(key))] = value
        elif kind == "banded" and (parts := key.split("|"))[0].isdigit() and len(parts) == 2:
            out[cop_banded_key(MODE_COOL, int(parts[0]), parts[1])] = value
    return out


class CopLedgers:
    """Qualified mode-split ledgers plus frozen legacy tables for audit."""

    def __init__(self) -> None:
        self.tables: dict[str, dict[str, LedgerEntry]] = {name: {} for name in LEGACY_TABLES}
        self.legacy: dict[str, dict[str, tuple[float, int]]] = {n: {} for n in LEGACY_TABLES}
        self.legacy_schema = LEGACY_COP_SCHEMA

    def file(self, window: CopWindow) -> None:
        """One independent observation per key; a replayed window is ignored."""
        for table, key in _window_keys(window).items():
            if key is None:
                continue
            entry = self.tables[table].get(key)
            if entry is None:
                entry = LedgerEntry(0.0, 0.0, 0, window.start_ts)
            elif window.end_ts <= entry.last_ts:
                continue
            self.tables[table][key] = entry.add(window)

    def _mode_rows(self, table: str, mode: str) -> Iterable[tuple[list[str], LedgerEntry]]:
        for key, entry in self.tables[table].items():
            parts = key.split("|")
            if parts[0] == mode:
                yield parts[1:], entry

    def hints(self, mode: str, band: str | None, min_windows: int = HINT_MIN_WINDOWS) -> CopHints:
        """Sample-gated maps for one mode; composite (mixed-depth) keys never decide."""
        by_n = {
            int(rest[0]): e.cop
            for rest, e in self._mode_rows("heads", mode)
            if e.windows >= min_windows
        }
        by_n_banded = {
            int(rest[0]): e.cop
            for rest, e in self._mode_rows("banded", mode)
            if rest[1] == band and e.windows >= min_windows
        }
        by_depth = {
            float(rest[0]): e.cop
            for rest, e in self._mode_rows("depth", mode)
            if "/" not in rest[0] and e.windows >= min_windows
        }
        band_sums: dict[str, tuple[float, float, int]] = {}
        for rest, e in self._mode_rows("banded", mode):
            th, el, n = band_sums.get(rest[1], (0.0, 0.0, 0))
            band_sums[rest[1]] = (th + e.thermal_wh, el + e.electrical_wh, n + e.windows)
        by_band = {b: th / el for b, (th, el, n) in band_sums.items() if n >= min_windows}
        return CopHints(mode, by_n, by_n_banded, by_band, by_depth)

    def summary(self, now: float) -> dict:
        """Qualified ledgers with age, beside legacy tables labelled audit-only."""
        return {
            "qualified": {
                name: {
                    key: {
                        "cop": round(e.cop, 3),
                        "windows": e.windows,
                        "age_s": round(now - e.last_ts),
                    }
                    for key, e in table.items()
                }
                for name, table in self.tables.items()
            },
            "legacy_audit_only": {
                "schema": self.legacy_schema,
                **{LEGACY_TABLES[name]: dict(table) for name, table in self.legacy.items()},
            },
        }

    def to_persisted(self) -> dict:
        """Top-level store keys: qualified ledgers plus the untouched legacy tables."""
        legacy = {
            LEGACY_TABLES[n]: {k: list(v) for k, v in t.items()} for n, t in self.legacy.items()
        }
        return {
            "qualified_cop": {
                "schema": COP_SCHEMA,
                "tables": {
                    name: {key: entry.to_list() for key, entry in table.items()}
                    for name, table in self.tables.items()
                },
            },
            "cop_schema": LEGACY_COP_SCHEMA,
            **legacy,
        }

    @classmethod
    def from_persisted(cls, data: Mapping) -> CopLedgers:
        """Read both generations; legacy migrations are unchanged (schema 2 → cool)."""
        ledgers = cls()
        schema = data.get("cop_schema")
        ledgers.legacy_schema = schema if isinstance(schema, int) else 0
        if ledgers.legacy_schema >= 3:
            for name, key in LEGACY_TABLES.items():
                if name != "depth" or ledgers.legacy_schema >= 4:
                    ledgers.legacy[name] = _legacy_table(data.get(key))
        elif ledgers.legacy_schema == 2:
            for name in ("heads", "banded", "state"):
                ledgers.legacy[name] = migrate_cop_table_keys(
                    data.get(LEGACY_TABLES[name]), kind=name
                )
        qualified = data.get("qualified_cop")
        if isinstance(qualified, Mapping) and qualified.get("schema") == COP_SCHEMA:
            tables = qualified.get("tables")
            for name in LEGACY_TABLES:
                raw = tables.get(name) if isinstance(tables, Mapping) else None
                for key, value in (raw if isinstance(raw, Mapping) else {}).items():
                    entry = LedgerEntry.from_list(value)
                    if entry is not None and _well_formed(name, str(key)):
                        ledgers.tables[name][str(key)] = entry
        return ledgers


def _well_formed(table: str, key: str) -> bool:
    """Keys exactly as ``_window_keys`` writes them, so lookups never misparse."""
    mode, *rest = key.split("|")
    if mode not in (MODE_COOL, MODE_HEAT):
        return False
    if table == "heads":
        return len(rest) == 1 and rest[0].isdigit()
    if table == "banded":
        return len(rest) == 2 and rest[0].isdigit() and rest[1] in OUTDOOR_BANDS
    if table == "depth":
        bins = rest[0].split("/") if len(rest) == 1 else []
        return bool(bins) and all(_is_number(b) for b in bins)
    return len(rest) == 1 and rest[0] in ("conditioning", "park", "mixed")


def _is_number(text: str) -> bool:
    try:
        return math.isfinite(float(text))
    except ValueError:
        return False
