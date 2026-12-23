"""Read-only comfort and AC energy totals over observed local-day intervals."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import date

from .comfort import path_excursion
from .numeric import finite_float
from .power import MAX_SAMPLE_GAP_S

ENERGY_COVERAGE = 0.9  # energy must cover this much of the observed comfort


@dataclass
class ComfortTotals:
    observed_h: float = 0.0
    outside_h: float = 0.0
    peak_warm_k: float = 0.0
    peak_cold_k: float = 0.0

    def add(self, hours: float, start_c: float, end_c: float, band: tuple[float, float]) -> None:
        excursion = path_excursion([0, hours], [start_c, end_c], *band)
        self.observed_h += hours
        self.outside_h += excursion.warm_h + excursion.cold_h
        self.peak_warm_k = max(self.peak_warm_k, excursion.peak_warm_k)
        self.peak_cold_k = max(self.peak_cold_k, excursion.peak_cold_k)

    @property
    def score(self) -> float | None:
        if not self.observed_h:
            return None
        return round(100 * max(0, 1 - self.outside_h / self.observed_h), 1)

    def attributes(self) -> dict:
        return {
            "observed_minutes": round(self.observed_h * 60, 1),
            "outside_minutes": round(self.outside_h * 60, 1),
            "peak_above_k": round(self.peak_warm_k, 2) if self.observed_h else None,
            "peak_below_k": round(self.peak_cold_k, 2) if self.observed_h else None,
        }


@dataclass(frozen=True)
class Sample:
    ts: float
    # Values are trusted temperatures and the base band in force from this sample.
    rooms: dict[str, tuple[float, tuple[float, float]]]
    counter_wh: float | None = None


@dataclass(frozen=True)
class Stretch:
    """One observed interval: its hours, electricity and room-hours."""

    hours: float
    wh: float
    inside_h: float
    observed_h: float


@dataclass
class DailyComfort:
    day: date | None = None
    zones: dict[str, ComfortTotals] = field(default_factory=dict)
    energy_wh: float = 0.0
    energy_h: float = 0.0
    _previous: Sample | None = None

    def observe(
        self, sample: Sample, midnight: float, day: date, *, estimated_w: float | None
    ) -> Stretch | None:
        """Integrate adjacent samples only. Never count downtime as comfort.

        Returns what this sample added, once its energy is known too.
        """
        previous = self._previous
        if previous and sample.ts <= previous.ts:
            return None
        if self.day != day:
            self.day = day
            self.zones.clear()
            self.energy_wh = self.energy_h = 0.0
        self._previous = sample
        if not previous or sample.ts - previous.ts > MAX_SAMPLE_GAP_S:
            return None

        seconds = sample.ts - max(previous.ts, midnight)
        if seconds <= 0:
            return None
        before = self.total
        fraction = seconds / (sample.ts - previous.ts)
        hours = seconds / 3600
        for zid in previous.rooms.keys() & sample.rooms.keys():
            start, band = previous.rooms[zid]
            end, _ = sample.rooms[zid]
            at_start = end + (start - end) * fraction
            self.zones.setdefault(zid, ComfortTotals()).add(hours, at_start, end, band)

        # The merged counter is cumulative. A reset, dropout or missing first
        # reading breaks the pair. Qualified residual watts use step-hold.
        if estimated_w is not None:
            wh = estimated_w * hours
        elif sample.counter_wh is not None and previous.counter_wh is not None:
            wh = max(0, sample.counter_wh - previous.counter_wh) * fraction
        else:
            return None
        self.energy_wh += wh
        self.energy_h += hours
        observed = self.total.observed_h - before.observed_h
        outside = self.total.outside_h - before.outside_h
        return Stretch(hours, wh, observed - outside, observed)

    @property
    def total(self) -> ComfortTotals:
        zones = self.zones.values()
        return ComfortTotals(
            sum(z.observed_h for z in zones),
            sum(z.outside_h for z in zones),
            max((z.peak_warm_k for z in zones), default=0),
            max((z.peak_cold_k for z in zones), default=0),
        )

    @property
    def wh_per_comfort_h(self) -> float | None:
        """Electricity per room-hour spent inside the band; None on a patchy record."""
        observed = max((z.observed_h for z in self.zones.values()), default=0.0)
        inside = self.total.observed_h - self.total.outside_h
        if inside < 1.0 or self.energy_h < ENERGY_COVERAGE * observed:
            return None
        return round(self.energy_wh / inside, 1)

    def attributes(self) -> dict:
        return {
            "date": self.day.isoformat() if self.day else None,
            **self.total.attributes(),
            "ac_energy_kwh": round(self.energy_wh / 1000, 4) if self.energy_h else None,
            "energy_observed_minutes": round(self.energy_h * 60, 1),
            "wh_per_comfort_room_hour": self.wh_per_comfort_h,
            "zones": {zid: {"score": z.score, **z.attributes()} for zid, z in self.zones.items()},
        }

    def to_dict(self) -> dict:
        return {
            "schema": 1,
            "day": self.day.isoformat() if self.day else None,
            "zones": {zid: asdict(z) for zid, z in self.zones.items()},
            "energy_wh": self.energy_wh,
            "energy_h": self.energy_h,
        }

    @classmethod
    def restore(cls, data: dict, today: date) -> DailyComfort:
        """Restore totals only, never interpolate across a restart."""
        if data.get("schema") != 1 or data.get("day") != today.isoformat():
            return cls()
        result = cls(today, energy_wh=data["energy_wh"], energy_h=data["energy_h"])
        if (
            finite_float(result.energy_wh, 0) is None
            or finite_float(result.energy_h, 0, 25) is None
        ):
            raise ValueError("Invalid daily energy")
        for zid, raw in data["zones"].items():
            zone = ComfortTotals(**raw)
            if any(finite_float(v, 0) is None for v in raw.values()):
                raise ValueError("Invalid comfort totals")
            if zone.outside_h > zone.observed_h + 1e-8 or zone.observed_h > 25:
                raise ValueError("Invalid daily duration")
            result.zones[zid] = zone
        return result
