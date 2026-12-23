"""Where a room stands against its band, and whether it wants a run.

One coordinate serves heating and cooling: ``level`` grows as the room is
conditioned further (heat: warmer, cool: colder). ``under`` is the edge a room
crosses when it gets too little, ``over`` the edge it crosses when it gets too
much, and ``aim`` lies between them.
"""

from __future__ import annotations

from dataclasses import dataclass

from . import comfort
from .room_evidence import LARGE_EXCURSION_K
from .types import MODE_COOL, MODE_HEAT, ZoneSnapshot

PREDICT_MARGIN_K = 0.1
COP_ADVANCE_HORIZON_H = 4.0  # predictive entry may look this far when advancing
COP_DEFER_HORIZON_H = 1.0  # defer: only near breaches fire predictively


def sign(mode: str) -> float:
    """Direction in which conditioning moves the room temperature."""
    return -1.0 if mode == MODE_COOL else 1.0


def recent(last: float | None, now: float, window_s: float) -> bool:
    return last is not None and now - last < window_s


def running(on: bool | None, zone: ZoneSnapshot) -> bool:
    """Our own record of the head; its report until we have one."""
    return zone.is_on if on is None else on


@dataclass(frozen=True)
class Need:
    """One measured room against its band in ``mode``."""

    mode: str
    level: float
    under: float
    over: float
    aim: float
    large_k: float = LARGE_EXCURSION_K

    @classmethod
    def of(
        cls, zone: ZoneSnapshot, band: tuple[float, float], aim_c: float, mode: str
    ) -> Need | None:
        if zone.temp is None or mode not in (MODE_HEAT, MODE_COOL):
            return None
        s = sign(mode)
        under, over = sorted((s * band[0], s * band[1]))
        large = LARGE_EXCURSION_K if zone.evidence is None else zone.evidence.large_k()
        return cls(mode, s * zone.temp, under, over, min(max(s * aim_c, under), over), large)

    @property
    def short_k(self) -> float:
        """How far the room is under-conditioned past its edge (negative inside)."""
        return self.under - self.level

    @property
    def excess_k(self) -> float:
        """How far the room is over-conditioned past its edge (negative inside)."""
        return self.level - self.over


def prediction_horizon_h(min_on_min: float, cop_timing: str = "none") -> float:
    """How far inaction is scored (h). COP advance/defer stretch this only."""
    min_on_h = max(min_on_min / 60.0, 1.0 / 60.0)
    horizon = max(1.0, 2.0 * min_on_h)
    if cop_timing == "advance":
        horizon = max(horizon, COP_ADVANCE_HORIZON_H)
    elif cop_timing == "defer":
        horizon = min(horizon, max(min_on_h, COP_DEFER_HORIZON_H))
    return horizon


def forecast_shortfall(
    zone: ZoneSnapshot, band: tuple[float, float], mode: str, horizon_h: float
) -> tuple[float, float | None]:
    """Worst shortfall (K) a trusted all-off forecast shows, and when it starts (h)."""
    if not comfort.forecast_trusted(zone):
        return 0.0, None
    lo, hi = band
    # Only the side this mode conditions away from may justify a run.
    ends = (-1e3, hi) if mode == MODE_COOL else (lo, 1e3)
    path = comfort.band_excursion(zone.free_float, *ends, horizon_h)
    return max(path.peak_warm_k, path.peak_cold_k), path.first_breach_h


def wants_run(
    zone: ZoneSnapshot,
    need: Need,
    band: tuple[float, float],
    min_on_min: float,
    lead_h: float,
    cop_timing: str = "none",
) -> str | None:
    """Why this room wants a run now: observed ``need`` or a trusted ``forecast``.

    A present shortfall is demand; whether a minimum run is worth it is the
    planner's start-timing decision. Inside the band a trusted forecast may
    start a run only when the breach is meaningful and begins within one
    response wait; a deliberate COP advance keeps its longer horizon.
    """
    if need.excess_k >= 0.0:
        return None
    if need.short_k > 0.0:
        return "need"
    horizon = prediction_horizon_h(min_on_min, cop_timing)
    peak, first_h = forecast_shortfall(zone, band, need.mode, horizon)
    if peak < PREDICT_MARGIN_K or first_h is None:
        return None
    return "forecast" if cop_timing == "advance" or first_h <= lead_h else None
