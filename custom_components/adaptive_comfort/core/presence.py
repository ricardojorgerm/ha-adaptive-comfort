"""Room debounce and whole-house presence arbitration."""

from __future__ import annotations

from dataclasses import dataclass

from .numeric import finite_float

# Sticky occupied / vacancy dwell so mmWave flicker cannot buy a min_on helper.
OCCUPIED_STICKY_S = 120.0
VACANCY_DWELL_S = 180.0
# Two adjacent minute samples from the same room can contradict a tracker.
MAX_CONFIRM_GAP_S = 90.0


class OccupancyDebounce:
    """Debounce raw presence into sticky occupied / delayed vacant.

    - Rising edge (vacant→occupied) is immediate.
    - Vacancy waits for sticky + dwell after occupancy, or dwell at startup.
    - None (unknown) does not change the effective state.
    """

    def __init__(
        self,
        sticky_s: float = OCCUPIED_STICKY_S,
        vacancy_s: float = VACANCY_DWELL_S,
    ) -> None:
        self.sticky_s = sticky_s
        self.vacancy_s = vacancy_s
        self._available = False
        self._candidate_ts: float | None = None
        self._confirmed = False
        self._effective: bool | None = None
        self._last_true_ts: float | None = None
        self._false_since: float | None = None

    @property
    def effective(self) -> bool | None:
        return self._effective

    def update(self, raw: bool | None, now: float) -> bool | None:
        candidate = self._candidate_ts
        self._candidate_ts = now if raw is True else None
        self._available = raw is not None
        if self._last_true_ts is not None:
            age = now - self._last_true_ts
            if age < 0 or age >= self.sticky_s + self.vacancy_s:
                self._confirmed = False
        if raw is True:
            if candidate is not None and 0 < now - candidate <= MAX_CONFIRM_GAP_S:
                self._confirmed = True
            self._last_true_ts = now
            self._false_since = None
            self._effective = True
        elif raw is False:
            if self._false_since is None:
                self._false_since = now
            if self._effective is True and self._last_true_ts is not None:
                vacant_at = self._last_true_ts + self.sticky_s + self.vacancy_s
            else:
                vacant_at = self._false_since + self.vacancy_s
            if now >= vacant_at:
                self._effective = False
        else:
            self._false_since = None
        return self._effective

    @property
    def fallback(self) -> bool | None:
        """Unavailable rooms cannot prove that the entire house is vacant."""
        return self.effective if self._available else None

    @property
    def confirmed(self) -> bool:
        """A consistent room detection, retained through the vacancy delay."""
        return self._confirmed and self._effective is True

    def to_dict(self) -> dict:
        return {
            "effective": self._effective,
            "confirmed": self.confirmed,
            "last_true_ts": self._last_true_ts,
            "false_since": self._false_since,
        }

    @classmethod
    def from_dict(cls, data: dict | None) -> OccupancyDebounce:
        d = cls()
        if not data:
            return d
        eff = data.get("effective")
        d._effective = eff if isinstance(eff, bool) else None
        d._last_true_ts = finite_float(data.get("last_true_ts"))
        d._false_since = finite_float(data.get("false_since"))
        d._confirmed = data.get("confirmed") is True and d._last_true_ts is not None
        return d


@dataclass(frozen=True)
class HousePresence:
    occupied: bool | None
    source: str


def house_presence(primary: bool | None, rooms: list[OccupancyDebounce]) -> HousePresence:
    """A positive house report wins. Only sustained room activity overrides Away."""
    if primary is True:
        return HousePresence(True, "house")
    if any(room.confirmed for room in rooms):
        return HousePresence(True, "confirmed_room")
    if primary is False:
        return HousePresence(False, "house")
    if any(room.fallback is True for room in rooms):
        return HousePresence(True, "rooms")
    if rooms and all(room.fallback is False for room in rooms):
        return HousePresence(False, "rooms")
    return HousePresence(None, "unknown")
