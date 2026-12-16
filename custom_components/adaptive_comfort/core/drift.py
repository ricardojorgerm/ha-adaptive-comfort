"""Per-head internal-sensor offset, by operating state and phase.

Observation model (plan §5)::

    head reading = room air + placement offset + phase bias + noise
    b(age)       = target + (b_entry - target) * exp(-age / tau_state)

AC internal sensors read differently depending on what the unit is doing
(stratification and self-heating in standby, supply-air contamination while
conditioning), and they *relax* between those levels after every state
change rather than jumping. Each head keeps its own state clock; each state
has a settled target, a residual variance and a relaxation time constant.

Training needs a valid paired room reference (the caller qualifies it).
Settled samples train the target; transitional samples train the time
constant. A state that was never observed borrows nothing from other
states: it is the neutral prior 0 ± ``PRIOR_SIGMA_K``.

Offsets serve two consumers: room-temperature *measurement* when no
external sensor is usable (``head_room_reading`` / ``fuse_room_readings``,
with honest uncertainty) and the coordinator's static setpoint-translation
fallback (``offset``).
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

from .types import HEAD_STATES, STATE_COOLING, STATE_HEATING, STATE_STANDBY, HeadObservation

DRIFT_SCHEMA = 2
PRIOR_SIGMA_K = 3.0  # an unobserved state: no offset knowledge at all
HEAD_NOISE_K = 0.3  # internal-sensor resolution and turbulence
SATURATED_EXTRA_K = 0.5  # head at a device limit regulates against its own error
OFFSET_MAX_K = 15.0
RESID_VAR_PRIOR = 0.5**2
RESID_VAR_FLOOR = 0.05**2
# Conditioning sensors sit in the supply stream and respond in minutes;
# standby stratification builds up much more slowly.
TAU_PRIOR_S = {STATE_HEATING: 300.0, STATE_COOLING: 300.0}
TAU_PRIOR_IDLE_S = 900.0
TAU_MIN_S, TAU_MAX_S = 60.0, 7200.0
TAU_ALPHA = 0.1
TAU_LOG_SIGMA = 0.5  # 1-sigma uncertainty of ln(tau) for transition variance
SETTLE_TAUS = 3.0
MIN_TRANSITION_K = 1.0  # entry-to-target gap that makes a sample informative on tau
ENTRY_FROM_OBS_S = 300.0  # a paired sample this close before entry defines b_entry
UNKNOWN_ENTRY_K = 2.0  # transition uncertainty when the entry bias is unknown
LEGACY_MAX_COUNT = 3
LEGACY_VAR = 1.0


def _tau_prior(state: str) -> float:
    return TAU_PRIOR_S.get(state, TAU_PRIOR_IDLE_S)


@dataclass(frozen=True)
class OffsetEstimate:
    state: str
    offset_k: float
    sigma_k: float
    support: int  # settled paired samples behind the target
    settled: bool


class DriftEstimator:
    """One physical head's offsets (internal - room) by operating state."""

    def __init__(self, alpha: float = 0.05) -> None:
        self.alpha = alpha
        self.offsets: dict[str, float] = {}  # settled targets
        self.counts: dict[str, int] = {}
        self.variances: dict[str, float] = {}  # residual variance around the target
        self.tau_s: dict[str, float] = {}
        self.state: str | None = None
        self.state_since: float | None = None
        self.entry: tuple[float, float] | None = None  # (bias, variance) at state entry
        self._last_obs: tuple[float, float] | None = None  # (ts, bias) last paired sample

    # -- phase clock ---------------------------------------------------------------

    def observe_state(self, state: str, since_ts: float) -> None:
        """Track this head's own state clock (not the zone aggregate)."""
        if state not in HEAD_STATES:
            state = STATE_STANDBY
        if state == self.state:
            return
        entry: tuple[float, float] | None = None
        if self._last_obs is not None and 0.0 <= since_ts - self._last_obs[0] <= ENTRY_FROM_OBS_S:
            entry = (self._last_obs[1], HEAD_NOISE_K**2)
        elif self.state is not None:
            prev = self.estimate(self.state, since_ts)
            if prev.support:
                entry = (prev.offset_k, prev.sigma_k**2)
        self.state = state
        self.state_since = since_ts
        self.entry = entry

    def tau(self, state: str) -> float:
        return self.tau_s.get(state, _tau_prior(state))

    def _age(self, state: str, now_ts: float | None) -> float | None:
        if now_ts is None or state != self.state or self.state_since is None:
            return None
        return max(0.0, now_ts - self.state_since)

    # -- estimation --------------------------------------------------------------------

    def estimate(self, state: str, now_ts: float | None = None) -> OffsetEstimate:
        """Offset now for ``state``; phase-aware when it is this head's current state."""
        if state not in HEAD_STATES:
            state = STATE_STANDBY
        if state not in self.offsets:
            return OffsetEstimate(state, 0.0, PRIOR_SIGMA_K, 0, False)
        target = self.offsets[state]
        n = self.counts.get(state, 0)
        resid = self.variances.get(state, RESID_VAR_PRIOR)
        mean_var = resid / max(n, 1)
        age = self._age(state, now_ts)
        if age is None:
            return OffsetEstimate(state, target, math.sqrt(resid + mean_var), n, True)
        tau = self.tau(state)
        decay = math.exp(-age / tau)
        settled = age >= SETTLE_TAUS * tau
        if self.entry is None:
            var = resid + mean_var + (UNKNOWN_ENTRY_K * decay) ** 2
            return OffsetEstimate(state, target, math.sqrt(var), n, settled)
        entry_bias, entry_var = self.entry
        delta = entry_bias - target
        offset = target + delta * decay
        var = (
            resid
            + mean_var * (1.0 - decay) ** 2
            + entry_var * decay**2
            + (TAU_LOG_SIGMA * delta * (age / tau) * decay) ** 2
        )
        return OffsetEstimate(state, offset, math.sqrt(var), n, settled)

    def offset(self, state: str) -> float:
        """Settled target for setpoint translation; 0 for a never-observed state."""
        return self.offsets.get(state, 0.0)

    # -- learning ----------------------------------------------------------------------

    def update(
        self, state: str, t_internal: float, t_ref: float, now_ts: float | None = None
    ) -> None:
        """Feed one paired sample (internal vs a qualified room reference).

        With ``now_ts`` the head's phase decides whether the sample trains the
        settled target or the relaxation time; repeated timestamps add nothing.
        Without it the caller asserts a settled sample.
        """
        if state not in HEAD_STATES:
            state = STATE_STANDBY
        bias = t_internal - t_ref
        if not math.isfinite(bias) or abs(bias) > OFFSET_MAX_K:
            return
        if now_ts is not None:
            if self._last_obs is not None and now_ts <= self._last_obs[0]:
                return
            self._last_obs = (now_ts, bias)
        age = self._age(state, now_ts)
        if age is not None:
            tau = self.tau(state)
            if self.state_since is not None and age < SETTLE_TAUS * tau:
                self._learn_tau(state, bias, age)
                return
        n = self.counts.get(state, 0) + 1
        if state not in self.offsets:
            self.offsets[state] = bias
            self.variances[state] = RESID_VAR_PRIOR
        else:
            gain = max(1.0 / n, self.alpha)
            resid = bias - self.offsets[state]
            self.offsets[state] += gain * resid
            self.variances[state] = max(
                RESID_VAR_FLOOR,
                self.variances[state] + gain * (resid * resid - self.variances[state]),
            )
        self.counts[state] = n

    def _learn_tau(self, state: str, bias: float, age: float) -> None:
        if self.entry is None or state not in self.offsets or age <= 0.0:
            return
        target = self.offsets[state]
        delta = self.entry[0] - target
        if abs(delta) < MIN_TRANSITION_K:
            return
        remaining = (bias - target) / delta
        if not 0.05 < remaining < 0.95:
            return
        sample = min(TAU_MAX_S, max(TAU_MIN_S, -age / math.log(remaining)))
        log_tau = math.log(self.tau(state))
        self.tau_s[state] = math.exp(log_tau + TAU_ALPHA * (math.log(sample) - log_tau))

    # -- persistence ---------------------------------------------------------------------

    def to_dict(self) -> dict:
        return {
            "schema": DRIFT_SCHEMA,
            "offsets": dict(self.offsets),
            "counts": dict(self.counts),
            "variances": dict(self.variances),
            "tau_s": dict(self.tau_s),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> DriftEstimator:
        """Validated restore. Legacy (schema 1) offsets were learned on an
        aggregate stability clock through transitions: keep them as weak
        targets so fresh paired evidence replaces them quickly."""
        est = cls()
        legacy = data.get("schema") != DRIFT_SCHEMA
        counts = data.get("counts") or {}
        variances = data.get("variances") or {}
        for state, raw in (data.get("offsets") or {}).items():
            value = _bounded(raw, -OFFSET_MAX_K, OFFSET_MAX_K)
            count = counts.get(state)
            if state not in HEAD_STATES or value is None or not isinstance(count, int) or count < 1:
                continue
            est.offsets[state] = value
            if legacy:
                est.counts[state] = min(count, LEGACY_MAX_COUNT)
                est.variances[state] = LEGACY_VAR
            else:
                est.counts[state] = count
                est.variances[state] = (
                    _bounded(variances.get(state), RESID_VAR_FLOOR, 25.0) or RESID_VAR_PRIOR
                )
        if not legacy:
            for state, raw in (data.get("tau_s") or {}).items():
                value = _bounded(raw, TAU_MIN_S, TAU_MAX_S)
                if state in HEAD_STATES and value is not None:
                    est.tau_s[state] = value
        return est


def _bounded(value: Any, low: float, high: float) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    return number if math.isfinite(number) and low <= number <= high else None


# -- indoor measurement through heads ------------------------------------------------

ROOM_SENSOR_SIGMA_K = 0.2  # dedicated room sensor: resolution + placement
TRUST_SIGMA_K = 0.75  # a room reading this good may train models (same bar as ambient)


class TempSource(StrEnum):
    """Where a zone's room temperature comes from this tick."""

    EXTERNAL = "external"  # dedicated room sensor
    HEADS = "heads"  # drift-corrected head internals (proxy, wider uncertainty)
    NONE = "none"


@dataclass(frozen=True)
class RoomReading:
    """A room-temperature measurement with its 1-sigma uncertainty."""

    value_c: float
    sigma_k: float
    observed_ts: float | None


def head_room_reading(
    head: HeadObservation, drift: DriftEstimator, now_ts: float, max_age_s: float
) -> RoomReading | None:
    """Room temperature implied by one head through its observation equation."""
    if not head.available or head.internal_c is None or now_ts - head.observed_ts > max_age_s:
        return None
    est = drift.estimate(head.operating_state, now_ts)
    var = est.sigma_k**2 + HEAD_NOISE_K**2 + (SATURATED_EXTRA_K**2 if head.saturated else 0.0)
    return RoomReading(head.internal_c - est.offset_k, math.sqrt(var), head.observed_ts)


def fuse_room_readings(readings: Iterable[RoomReading]) -> RoomReading | None:
    """Inverse-variance mean of head proxies.

    Mirrors in other rooms are not independent views of the sensed room, so
    the fused uncertainty is the best single proxy's, never smaller.
    """
    items = list(readings)
    if not items:
        return None
    weights = [1.0 / max(r.sigma_k, 1e-3) ** 2 for r in items]
    value = math.fsum(w * r.value_c for w, r in zip(weights, items, strict=True)) / math.fsum(
        weights
    )
    stamps = [r.observed_ts for r in items if r.observed_ts is not None]
    return RoomReading(value, min(r.sigma_k for r in items), max(stamps) if stamps else None)
