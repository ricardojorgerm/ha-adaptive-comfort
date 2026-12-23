"""Which way of running costs less here: keep going at low output, or cycle.

Recording never stops: every observed stretch adds its electricity and its
room-hours inside the band, filed by weather and by the strategy in control.
The choice only fills gaps. A strategy with too little evidence for the
present weather gets a day; then the cheaper one runs, and the other is tried
again once in a while. Both keep every room inside its band.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass, field

from .numeric import finite_float
from .types import MODE_COOL, MODE_HEAT

CONTINUOUS, CYCLING = STRATEGIES = ("continuous", "cycling")
WEATHER_BIN_C = 3.0  # days within this much outdoor temperature are comparable
OUTDOOR_MEAN_H = 24.0  # the day's weather, not the hour's
ENOUGH_H = 72.0
MEMORY_H = 240.0  # older evidence fades beyond this much
CLEAR_SAVING = 0.05  # smaller differences are weather and habits
COMFORT_SLACK = 0.03  # a strategy may not win by leaving rooms outside their band
RETRY_S = 21 * 86400.0


@dataclass
class Tally:
    """Observed hours of one strategy in one kind of weather."""

    hours: float = 0.0
    wh: float = 0.0
    inside_h: float = 0.0  # room-hours inside the band
    observed_h: float = 0.0
    last_ts: float = 0.0

    def add(self, ts: float, hours: float, wh: float, inside_h: float, observed_h: float) -> None:
        keep = min(1.0, MEMORY_H / (self.hours + hours))
        self.hours = keep * (self.hours + hours)
        self.wh = keep * (self.wh + wh)
        self.inside_h = keep * (self.inside_h + inside_h)
        self.observed_h = keep * (self.observed_h + observed_h)
        self.last_ts = ts

    @property
    def wh_per_comfort_h(self) -> float | None:
        return self.wh / self.inside_h if self.inside_h > 0.0 else None

    @property
    def comfort(self) -> float:
        return self.inside_h / self.observed_h if self.observed_h else 0.0


@dataclass
class StrategyLedger:
    outdoor_c: float | None = None  # slow mean
    mode: str | None = None  # last conditioning direction; idle hours belong to it
    chosen: str | None = None
    chosen_day: str | None = None
    tallies: dict[str, Tally] = field(default_factory=dict)

    def _tally(self, strategy: str) -> Tally:
        weather = round((self.outdoor_c or 0.0) / WEATHER_BIN_C)
        return self.tallies.setdefault(f"{self.mode}|{weather}|{strategy}", Tally())

    def observe_weather(self, hours: float, outdoor_c: float | None, mode: str) -> None:
        if mode in (MODE_HEAT, MODE_COOL):
            self.mode = mode
        if outdoor_c is not None:
            mean = outdoor_c if self.outdoor_c is None else self.outdoor_c
            self.outdoor_c = mean + min(1.0, hours / OUTDOOR_MEAN_H) * (outdoor_c - mean)

    def file(self, ts: float, hours: float, wh: float, inside_h: float, observed_h: float) -> None:
        """Add one stretch the chosen strategy controlled."""
        if self.chosen and self.mode and self.outdoor_c is not None and observed_h > 0.0:
            self._tally(self.chosen).add(ts, hours, wh, inside_h, observed_h)

    def choose(self, day: str, ts: float, preferred: str) -> str:
        """Today's strategy; it changes only with the day."""
        if self.chosen is None or self.chosen_day != day:
            self.chosen, self.chosen_day = self._pick(ts, preferred), day
        return self.chosen

    def _pick(self, ts: float, preferred: str) -> str:
        if self.mode is None or self.outdoor_c is None:
            return preferred
        other = CYCLING if preferred == CONTINUOUS else CONTINUOUS
        mine, its = self._tally(preferred), self._tally(other)
        if min(mine.hours, its.hours) < ENOUGH_H:
            return preferred if mine.hours <= its.hours else other
        cheaper = its.wh_per_comfort_h < (1.0 - CLEAR_SAVING) * mine.wh_per_comfort_h
        best, rest = (
            (other, mine)
            if cheaper and its.comfort >= mine.comfort - COMFORT_SLACK
            else (preferred, its)
        )
        if ts - rest.last_ts > RETRY_S:  # the house or the season may have changed
            return preferred if best == other else other
        return best

    def summary(self) -> dict:
        return {
            "today": self.chosen,
            "outdoor_mean_c": None if self.outdoor_c is None else round(self.outdoor_c, 1),
            "evidence": {
                key: {
                    "hours": round(t.hours, 1),
                    "wh_per_comfort_room_hour": round(t.wh_per_comfort_h or 0.0, 1),
                    "in_band_pct": round(100.0 * t.comfort, 1),
                }
                for key, t in sorted(self.tallies.items())
                if t.hours
            },
        }

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: Mapping) -> StrategyLedger:
        chosen, mode, day = raw.get("chosen"), raw.get("mode"), raw.get("chosen_day")
        ledger = cls(
            finite_float(raw.get("outdoor_c"), -60.0, 60.0),
            mode if mode in (MODE_HEAT, MODE_COOL) else None,
            chosen if chosen in STRATEGIES else None,
            day if isinstance(day, str) else None,
        )
        for key, values in raw["tallies"].items():
            tally = Tally(**values)
            if any(finite_float(v, 0.0) is None for v in values.values()):
                raise ValueError("Invalid strategy tally")
            ledger.tallies[str(key)] = tally
        return ledger
