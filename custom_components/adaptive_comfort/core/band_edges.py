"""Where a room stands against its comfort band: pure predicates shared by every phase."""

from __future__ import annotations

from . import comfort
from .room_evidence import LARGE_EXCURSION_K
from .types import (
    MODE_COOL,
    MODE_HEAT,
    Settings,
    ZoneSnapshot,
)

# Zones normally exit demand at the band floor, so a freshly parked room sits
# AT lo by construction. The overcorrection release must therefore sit a
# buffer BELOW the floor - otherwise every park dies on its first tick (as
# observed in the field: samples stayed 0 and probes burned their budget).
PARK_OVERCOOL_BUFFER_K = 0.4


def _same_mode_override(zone: ZoneSnapshot, lo: float, hi: float, mode: str) -> bool:
    """True when the room is past OVERRIDE_DELTA_K on the demand side."""
    if zone.temp is None:
        return False
    if mode == MODE_COOL:
        return zone.temp > hi + comfort.OVERRIDE_DELTA_K
    if mode == MODE_HEAT:
        return zone.temp < lo - comfort.OVERRIDE_DELTA_K
    return False


def _extended_cover_band(
    s: Settings,
    zone: ZoneSnapshot,
    lo: float,
    hi: float,
    mode: str,
) -> tuple[float, float]:
    """Cover far-edge: vacant-widen slack on the conditioning side if occupied."""
    ext_lo, ext_hi = lo, hi
    if comfort.effective_zone_occupied(s, zone.occupied) is not False:
        if mode == MODE_COOL:
            ext_lo -= comfort.UNOCCUPIED_WIDEN_K
        elif mode == MODE_HEAT:
            ext_hi += comfort.UNOCCUPIED_WIDEN_K
    return comfort.clamp_to_envelope(ext_lo, ext_hi, s)


def _far_edge_slack_k(zone: ZoneSnapshot, lo: float, hi: float, mode: str) -> float | None:
    if zone.temp is None:
        return None
    if mode == MODE_COOL:
        return zone.temp - lo
    if mode == MODE_HEAT:
        return hi - zone.temp
    return None


def _comfort_error(zone: ZoneSnapshot, center: float, mode: str) -> float:
    """How much the zone needs conditioning in the mode direction (K, >=0)."""
    if zone.temp is None:
        return 0.0
    if mode == MODE_COOL:
        return max(0.0, zone.temp - center)
    if mode == MODE_HEAT:
        return max(0.0, center - zone.temp)
    return 0.0


def _reached_far_edge(zone: ZoneSnapshot, lo: float, hi: float, mode: str) -> bool:
    """True when further conditioning would push the zone out the other side."""
    if zone.temp is None:
        return True
    if mode == MODE_COOL:
        return zone.temp <= lo
    if mode == MODE_HEAT:
        return zone.temp >= hi
    return True


def _park_ok_now(zone: ZoneSnapshot, lo: float, hi: float, pmode: str | None) -> bool:
    """Park is keep-temperature only: never while the room still needs pull-down."""
    if zone.temp is None or pmode not in (MODE_HEAT, MODE_COOL):
        return False
    return zone.temp <= hi if pmode == MODE_COOL else zone.temp >= lo


def _unintentional_overshoot(
    zone: ZoneSnapshot,
    mode: str,
    base_lo: float,
    base_hi: float,
    *,
    timing: str,
    widen_k: float,
) -> bool:
    """True when the room is past the unwidened far edge for no banked reason.

    COP-advance sitting between the tight and widened edge is intentional.
    Below the tight floor (cool) / above the tight ceiling (heat) by the
    overcool buffer is not.
    """
    if zone.temp is None or mode not in (MODE_HEAT, MODE_COOL):
        return False
    if mode == MODE_COOL:
        if zone.temp > base_lo - PARK_OVERCOOL_BUFFER_K:
            return False
        banked = timing == "advance" and widen_k > 0.0 and zone.temp >= base_lo - widen_k
        return not banked
    if zone.temp < base_hi + PARK_OVERCOOL_BUFFER_K:
        return False
    banked = timing == "advance" and widen_k > 0.0 and zone.temp <= base_hi + widen_k
    return not banked


def _sign(mode: str) -> float:
    """Normalize so that larger means "needs more conditioning" (cool: warmer)."""
    return 1.0 if mode == MODE_COOL else -1.0


def _opposite_deviation(zone: ZoneSnapshot, lo: float, hi: float, mode: str) -> float:
    """How far the zone is out of band *against* the dominant mode (K, >=0)."""
    if zone.temp is None:
        return 0.0
    if mode == MODE_COOL:
        return max(0.0, lo - zone.temp)
    if mode == MODE_HEAT:
        return max(0.0, zone.temp - hi)
    return 0.0


def _known(value, default):
    """``value`` unless it was never set."""
    return default if value is None else value


def _recent(last: float | None, now: float, window_s: float) -> bool:
    return last is not None and now - last < window_s


def _overcorrected(zone: ZoneSnapshot, lo: float, hi: float, mode: str | None) -> bool:
    """Pushed through the far comfort edge by the overcool buffer."""
    if zone.temp is None or mode is None:
        return False
    if mode == MODE_COOL:
        return zone.temp <= lo - PARK_OVERCOOL_BUFFER_K
    return zone.temp >= hi + PARK_OVERCOOL_BUFFER_K


def _under_breached(zone: ZoneSnapshot, lo: float, hi: float, mode: str | None) -> bool:
    """Past the conditioning-side edge by the same buffer (load beat the hold)."""
    if zone.temp is None or mode is None:
        return False
    if mode == MODE_COOL:
        return zone.temp >= hi + PARK_OVERCOOL_BUFFER_K
    return zone.temp <= lo - PARK_OVERCOOL_BUFFER_K


def _out_of_band(zone: ZoneSnapshot, lo: float, hi: float, mode: str | None) -> bool:
    """Outside the band on the side ``mode`` conditions away from."""
    if zone.temp is None or mode is None:
        return False
    return zone.temp > hi if mode == MODE_COOL else zone.temp < lo


def _large_breach(zone: ZoneSnapshot, lo: float, hi: float, mode: str) -> bool:
    """The (already confirmed) reading is past the band edge by a credible large margin."""
    if zone.temp is None or mode not in (MODE_HEAT, MODE_COOL):
        return False
    past = zone.temp - hi if mode == MODE_COOL else lo - zone.temp
    large = zone.evidence.large_k() if zone.evidence is not None else LARGE_EXCURSION_K
    return past >= large
