"""Zone moisture balance: indoor generation learned on qualified passive intervals.

Signed balance over one synchronized interval (kg/h of water removed):

    removal = rho * V_dot_out * (w_out - w_in) + sources - rho * V * dw_in/dt

``V_dot_out`` is the outdoor air exchange only (k_out * V); house mixing
moves indoor air and never couples to outdoor humidity. With the coil off,
dry and the plant settled, removal is zero, so ``sources`` is identified as
``-balance(sources=0)``. The estimate is an unclipped EWMA: clipping each
sample at zero (the old learner) biased it upward. The physical floor of
zero applies where it is used.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from . import psychro
from .thermal_intervals import ZoneInterval

MOISTURE_ALPHA = 0.05
MOISTURE_MIN_SAMPLES = 24  # two hours of qualified quiet before latent is defended
MOISTURE_SOURCE_ADMIT_KG_H = 2.0
MAX_COIL_REMOVAL_KG_H = 3.0
REMOVAL_NOISE_KG_H = 0.02


def moisture_balance_kg_h(
    interval: ZoneInterval, volume_m3: float, outdoor_flow_m3h: float, sources_kg_h: float
) -> float | None:
    """Signed removal over the interval, or None without paired humidity endpoints."""
    if interval.w_start is None or interval.w_end is None or interval.w_out_mean is None:
        return None
    w_in = interval.w_in_mean
    if w_in is None:
        w_in = 0.5 * (interval.w_start + interval.w_end)
    if not all(
        0.0 <= w <= 0.1 for w in (interval.w_start, interval.w_end, w_in, interval.w_out_mean)
    ):
        return None
    if not (math.isfinite(interval.dt_h) and interval.dt_h > 0.0):
        return None
    if not (
        math.isfinite(volume_m3)
        and volume_m3 > 0
        and math.isfinite(outdoor_flow_m3h)
        and outdoor_flow_m3h >= 0.0
    ):
        return None
    dw_dt = (interval.w_end - interval.w_start) / interval.dt_h
    value = psychro.moisture_balance_kg_h(
        volume_m3, outdoor_flow_m3h, w_in, interval.w_out_mean, dw_dt, sources_kg_h
    )
    return value if math.isfinite(value) else None


@dataclass
class MoistureBaseline:
    """Indoor moisture generation (kg/h) and the latent removal it lets us defend."""

    sources_kg_h: float = 0.0
    samples: int = 0

    def observe_passive(
        self, interval: ZoneInterval, volume_m3: float, outdoor_flow_m3h: float
    ) -> bool:
        balance = moisture_balance_kg_h(interval, volume_m3, outdoor_flow_m3h, 0.0)
        if balance is None or abs(balance) > MOISTURE_SOURCE_ADMIT_KG_H:
            return False
        estimate = -balance
        if self.samples == 0:
            self.sources_kg_h = estimate
        else:
            self.sources_kg_h += MOISTURE_ALPHA * (estimate - self.sources_kg_h)
        self.samples += 1
        return True

    @property
    def supported(self) -> bool:
        return self.samples >= MOISTURE_MIN_SAMPLES

    def removal_kg_h(
        self, interval: ZoneInterval, volume_m3: float, outdoor_flow_m3h: float
    ) -> float | None:
        """Coil removal over a conditioning interval; None when it cannot be defended."""
        if not self.supported:
            return None
        sources = max(0.0, self.sources_kg_h)
        removal = moisture_balance_kg_h(interval, volume_m3, outdoor_flow_m3h, sources)
        if removal is None or not -REMOVAL_NOISE_KG_H <= removal <= MAX_COIL_REMOVAL_KG_H:
            return None
        return max(0.0, removal)

    def to_dict(self) -> dict:
        return {"sources_kg_h": self.sources_kg_h, "samples": self.samples}

    @classmethod
    def from_dict(cls, data: dict) -> MoistureBaseline:
        out = cls(float(data["sources_kg_h"]), int(data["samples"]))
        if not math.isfinite(out.sources_kg_h) or out.samples < 0:
            raise ValueError("invalid moisture baseline")
        if abs(out.sources_kg_h) > MOISTURE_SOURCE_ADMIT_KG_H:
            raise ValueError("implausible moisture baseline")
        return out
