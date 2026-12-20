"""Does a room want conditioning, now or by a trusted forecast?"""

from __future__ import annotations

from . import comfort
from .modulation import _response_wait_s
from .types import (
    MODE_COOL,
    MODE_HEAT,
    ZoneSnapshot,
)

PREDICT_MARGIN_K = 0.1
COP_ADVANCE_HORIZON_H = 4.0  # predictive entry may look this far when advancing
COP_DEFER_HORIZON_H = 1.0  # defer: only near breaches fire predictively


def _prediction_horizon_h(min_on_min: float, cop_timing: str = "none") -> float:
    """How far inaction is scored (h). COP advance/defer stretch this only."""
    min_on_h = max(min_on_min / 60.0, 1.0 / 60.0)
    horizon = max(1.0, 2.0 * min_on_h)
    if cop_timing == "advance":
        horizon = max(horizon, COP_ADVANCE_HORIZON_H)
    elif cop_timing == "defer":
        horizon = min(horizon, max(min_on_h, COP_DEFER_HORIZON_H))
    return horizon


def _predicted_excursion(
    zone: ZoneSnapshot, lo: float, hi: float, horizon_h: float
) -> comfort.Excursion:
    """Trusted free-float excursion over ``[0, horizon_h]`` (one integrator, M1/M4)."""
    if not comfort.forecast_trusted(zone):
        return comfort.Excursion()
    return comfort.band_excursion(zone.free_float, lo, hi, horizon_h)


def _prediction_justifies_run(
    zone: ZoneSnapshot,
    lo: float,
    hi: float,
    mode: str,
    min_on_min: float,
    cop_timing: str = "none",
) -> bool:
    """True when the trusted free-float breaches by ``PREDICT_MARGIN_K`` within the horizon.

    Breach and peak are judged over the same bounded horizon (M1): a remote
    peak cannot justify a start beside a tiny near-term nick. COP timing
    stretches (advance) or shortens (defer) that horizon.
    """
    excursion = _predicted_excursion(zone, lo, hi, _prediction_horizon_h(min_on_min, cop_timing))
    peak = excursion.peak_warm_k if mode == MODE_COOL else excursion.peak_cold_k
    if peak < PREDICT_MARGIN_K:
        return False
    if zone.is_on or cop_timing == "advance":
        return True
    # An ordinary start needs both a meaningful excursion and a crossing
    # within one response wait. Use the same all-off path in both tests.
    imminent = _predicted_excursion(zone, lo, hi, _response_wait_s(zone) / 3600.0)
    return (imminent.warm_h if mode == MODE_COOL else imminent.cold_h) > 0.0


def _wants_conditioning(
    zone: ZoneSnapshot,
    lo: float,
    hi: float,
    mode: str,
    min_on_min: float = 20.0,
    cop_timing: str = "none",
) -> bool:
    """Observed demand outside the band; trusted prediction inside it.

    Far-edge (cool temp≤lo / heat temp≥hi) is already overshoot — do not keep
    digging. A present breach is demand: whether a minimum run is worth it
    is the planner's start-timing decision, not a constant-rate overlay.
    In-band, a trusted forecast may start early (COP advance).
    """
    if zone.temp is None:
        return False
    if mode == MODE_COOL:
        if zone.temp <= lo:
            return False
        present_oob = zone.temp > hi
    elif mode == MODE_HEAT:
        if zone.temp >= hi:
            return False
        present_oob = zone.temp < lo
    else:
        return False
    return present_oob or _prediction_justifies_run(zone, lo, hi, mode, min_on_min, cop_timing)


def _predicted_oob_s(
    zone: ZoneSnapshot, lo: float, hi: float, mode: str, horizon_h: float
) -> float:
    """Seconds the trusted free-float spends past ``mode``'s edge within the horizon."""
    excursion = _predicted_excursion(zone, lo, hi, horizon_h)
    return 3600.0 * (excursion.warm_h if mode == MODE_COOL else excursion.cold_h)
