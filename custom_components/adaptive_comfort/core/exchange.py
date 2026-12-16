"""Observations of an off zone while a single other zone conditions.

Temperature contrast is a potential driver of exchange. The observed change
also includes outdoor losses, gains and stored heat. Keep chronological rows
for later validation, never interpret the change as measured heat transfer.
"""

from __future__ import annotations

from collections import Counter, deque
from dataclasses import asdict, dataclass

from .numeric import finite_float
from .persisted import decode
from .types import MODE_COOL, MODE_HEAT, THERMAL_INTERVAL_S

MAX_WINDOWS = 288  # about 24 hours of qualifying five-minute intervals per zone


@dataclass(frozen=True, slots=True)
class SiblingReading:
    zone_id: str
    direction: str
    door_open: bool
    temp_c: float
    observed_ts: float


@dataclass(frozen=True, slots=True)
class ExchangeWindow:
    start_ts: float
    end_ts: float
    sibling_id: str
    direction: str
    door_open: bool
    sibling_door_open: bool
    local_hour: float
    room_c: float
    sibling_c: float
    outdoor_c: float
    house_other_c: float
    room_change_k: float
    sibling_change_k: float
    solar_scale: float
    rain_sink_k_per_h: float

    @property
    def contrast_k(self) -> float:
        return self.sibling_c - self.room_c

    def valid(self) -> bool:
        if not isinstance(self.sibling_id, str) or not self.sibling_id:
            return False
        if self.direction not in (MODE_HEAT, MODE_COOL):
            return False
        if not isinstance(self.door_open, bool) or not isinstance(self.sibling_door_open, bool):
            return False
        temperatures = self.room_c, self.sibling_c, self.outdoor_c, self.house_other_c
        changes = self.room_change_k, self.sibling_change_k, self.rain_sink_k_per_h
        return (
            finite_float(self.start_ts, 0) is not None
            and finite_float(self.end_ts, 0) is not None
            and THERMAL_INTERVAL_S <= self.end_ts - self.start_ts <= 2 * THERMAL_INTERVAL_S
            and finite_float(self.local_hour, 0, 24) is not None
            and finite_float(self.solar_scale, 0, 1) is not None
            and all(finite_float(t, -100, 100) is not None for t in temperatures)
            and all(finite_float(v, -20, 20) is not None for v in changes)
        )


class ExchangeHistory:
    """Bounded, ordered evidence. Only closed intervals survive restarts."""

    def __init__(self) -> None:
        self.windows: deque[ExchangeWindow] = deque(maxlen=MAX_WINDOWS)

    def add(self, window: ExchangeWindow) -> bool:
        if not window.valid():
            return False
        if self.windows and window.start_ts < self.windows[-1].end_ts:
            return False
        self.windows.append(window)
        return True

    def summary(self) -> dict:
        if not self.windows:
            return {"samples": 0}
        last = self.windows[-1]
        return {
            "samples": len(self.windows),
            "by_sibling": dict(Counter(w.sibling_id for w in self.windows)),
            "last_end_ts": last.end_ts,
            "last_sibling": last.sibling_id,
            "last_mode": last.direction,
            "last_sibling_minus_room_k": round(last.contrast_k, 3),
            "last_room_change_k": round(last.room_change_k, 3),
            "last_sibling_change_k": round(last.sibling_change_k, 3),
        }

    def to_dict(self) -> dict:
        return {"schema": 1, "windows": [asdict(w) for w in self.windows]}

    @classmethod
    def from_dict(cls, data: dict, now: float) -> ExchangeHistory:
        history = cls()
        rows = data.get("windows")
        if data.get("schema") != 1 or not isinstance(rows, list):
            return history
        for row in rows[-MAX_WINDOWS:]:
            window = decode(lambda fields: ExchangeWindow(**fields), row)
            if window is not None and finite_float(window.end_ts, 0, now) is not None:
                history.add(window)
        return history
