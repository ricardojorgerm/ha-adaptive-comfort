"""Night noise: how far one room's heads stay quiet between 22:00 and 08:00.

* ``quieter`` keeps this room's heads off as long as possible: it may be
  conditioned further for two hours before, and its band is slightly wider
  during quiet hours. Outside that band its heads still run.
* ``silent`` never runs this room's heads during quiet hours, whatever its
  temperature. Its need is shown but starts nothing and elects no direction.
"""

from __future__ import annotations

from . import comfort
from .regime import NIGHT_START_H, is_night
from .types import (
    NIGHT_QUIETER,
    NIGHT_SILENT,
    PRESET_AWAY,
    PRESET_BOOST,
    PRESET_ECO,
    HouseSnapshot,
    Settings,
)

BANK_H = 2.0  # before quiet hours
QUIETER_WIDEN_K = 0.5  # extra half band during quiet hours, center fixed


def _option(s: Settings, zid: str) -> str | None:
    """This room's option; the energy and Boost presets override ``quieter``."""
    option = s.zone_night_noise.get(zid)
    if option == NIGHT_QUIETER and s.preset in (PRESET_ECO, PRESET_AWAY, PRESET_BOOST):
        return None
    return option


def silent(s: Settings, zid: str, local_hour: float) -> bool:
    return is_night(local_hour) and _option(s, zid) == NIGHT_SILENT


def quieter(s: Settings, zid: str, local_hour: float) -> bool:
    return is_night(local_hour) and _option(s, zid) == NIGHT_QUIETER


def quiet_hours(s: Settings, zid: str, local_hour: float) -> bool:
    """This room asked for less noise now, in either way."""
    return silent(s, zid, local_hour) or quieter(s, zid, local_hour)


def banking(s: Settings, zid: str, local_hour: float) -> bool:
    """The hours before quiet time in which a quieter room stores heat or cold."""
    return NIGHT_START_H - BANK_H <= local_hour < NIGHT_START_H and _option(s, zid) == NIGHT_QUIETER


def bands(
    active: dict[str, tuple[float, float]], snap: HouseSnapshot
) -> dict[str, tuple[float, float]]:
    """``active`` with the band of quieter rooms widened during quiet hours."""
    s = snap.settings
    return {
        zid: comfort.clamp_to_envelope(lo - QUIETER_WIDEN_K, hi + QUIETER_WIDEN_K, s)
        if quieter(s, zid, snap.local_hour)
        else (lo, hi)
        for zid, (lo, hi) in active.items()
    }
