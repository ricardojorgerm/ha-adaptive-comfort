"""Read-only advisories on the finalized 60 s sample (plan §8, §9).

``PassiveAssessment`` (equipment health) and ``TimerAdvisor`` (minimum-time
advice) consume what control already observed and decided. Neither can reach
the actuator or the controller state: their only outputs are their own
evidence, entity views and diagnostics. A failure here is logged and never
interrupts a sample.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from functools import partial
from typing import TYPE_CHECKING, Any

from homeassistant.util import dt as dt_util

from . import checkpoint, telemetry
from .core import advice, model, planning, psychro, source
from .core.assessment import PassiveAssessment
from .core.assessment_types import (
    AssessmentObservation,
    AssessmentTopology,
    Corroboration,
    CorroborationKind,
    OperatingContext,
    PassiveForecast,
    ZoneObservation,
    ZoneTopology,
    passive_forecast,
)
from .core.drift import ROOM_SENSOR_SIGMA_K, TempSource
from .core.response import Direction
from .core.types import STATE_COOLING, STATE_FAN_ONLY, STATE_HEATING, Decision
from .prediction import local_day
from .readings import read_state

if TYPE_CHECKING:
    from .coordinator import AdaptiveComfortRuntime, ZoneRuntime

_LOGGER = logging.getLogger(__name__)

_DIRECTION = {STATE_HEATING: Direction.HEAT, STATE_COOLING: Direction.COOL}
# Drive-off path long enough for a start, its latency, response curve and tail.
PASSIVE_GRID_S = model.planning_grid(3 * 3600.0, fine_s=300.0)
NO_ADVICE = "none"
ADVICE_STATES = (NO_ADVICE, *advice.Finding)


class AdvisoryRuntime:
    """Feeds the assessment and the timer advisor; never actuates."""

    def __init__(self, rt: AdaptiveComfortRuntime) -> None:
        self.assessment = PassiveAssessment()
        self.advisor = advice.TimerAdvisor()
        self.room_status: dict[str, dict] = {}
        channels = telemetry.registered_channels(
            rt.hass, (h for z in rt.zones.values() for h in z.config.heads)
        )
        self._coils = channels.coil_by_head
        self._compressor = telemetry.compressor_sources(channels)
        self._topology = AssessmentTopology(
            electrical_source=checkpoint.meter_fingerprint(rt.entry.data),
            zones={
                zid: ZoneTopology(
                    sensor_source=zone.config.temp_sensor or TempSource.HEADS.value,
                    heads=zone.config.heads,
                    volume_m3=zone.config.total_volume_m3,
                    served_rooms=zone.config.n_rooms,
                    model_version=model.ESTIMATOR_VERSION,
                )
                for zid, zone in rt.zones.items()
            },
            coil_sources=dict(channels.coil_by_head),
            compressor_sources=dict(self._compressor),
            ambiguous_channels=channels.ambiguous,
        )
        self._restarted = True

    # -- 60 s sample -----------------------------------------------------------

    async def observe(self, rt: AdaptiveComfortRuntime, now_ts: float, local_hour: float) -> None:
        """File this sample, before the model learns from it (frozen pre-event forecast).

        The drive-off rollout runs in the executor like inference; the loop only
        assembles the observation.
        """
        try:
            latest = rt.prediction.latest
            path = None
            if latest is not None:
                path = await rt._bounded_job(
                    "assessment_forecast",
                    partial(
                        model.passive_drift,
                        latest.snapshot,
                        latest.inputs,
                        PASSIVE_GRID_S,
                        uncertainty=True,
                    ),
                )
            with rt.operations.measure("assessment"):
                self.assessment.observe(self._observation(rt, now_ts, local_hour, path))
            self._restarted = False
        except Exception:
            _LOGGER.exception("Passive assessment skipped this sample")

    async def review(self, rt: AdaptiveComfortRuntime, decision: Decision, now_ts: float) -> None:
        """Relax one user timer at a time on this sample's plan; nothing is issued.

        Advice is diagnostic: a failure skips this sample's advice, keeps the
        ledger and earlier findings, and never interrupts the control tick.
        """
        try:
            await self._review(rt, decision, now_ts)
        except Exception:
            _LOGGER.exception("Timer advice skipped this sample")

    async def _review(self, rt: AdaptiveComfortRuntime, decision: Decision, now_ts: float) -> None:
        review = decision.planning_review
        if not isinstance(review, planning.PlanReview):
            return
        ctx = review.context
        facts = {z.zone_id: _facts(rt, rt.zones[z.zone_id], now_ts) for z in ctx.zones}
        tick = await rt._bounded_job(
            "advice",
            partial(
                advice.evaluate_tick_advice,
                ctx,
                review.forecaster,
                review.result,
                day=local_day(now_ts),
                step_s=rt._step_s,
                evidence=review.gates,
                runtime=facts,
            ),
        )
        if tick is None:
            return
        for observation in tick.timer_observations:
            self.advisor.observe(observation)
        self.advisor.prune(now_ts)
        self.room_status = {zid: s.as_dict() for zid, s in tick.zone_statuses.items()}

    # -- persistence -----------------------------------------------------------

    def to_persisted(self) -> dict:
        return {"assessment": self.assessment.to_dict(), "advice": self.advisor.to_dict()}

    def restore(self, data: Mapping) -> None:
        """Each section resets alone; the open episode is never restored."""
        self.assessment = checkpoint.section(
            data, "assessment", PassiveAssessment.from_dict, self.assessment
        )
        self.advisor = checkpoint.section(
            data, "advice", advice.TimerAdvisor.from_dict, self.advisor
        )

    # -- views -----------------------------------------------------------------

    def assessment_attributes(self, rt: AdaptiveComfortRuntime, now_ts: float) -> dict[str, Any]:
        """Sanitized: room names, never entity or zone identifiers or free text."""
        report = self.assessment.report(now_ts)
        status = report.status
        return {
            "rooms": [rt.zones[z].config.name for z in status.zones],
            "channels": [c.value for c in status.channels],
            "stale": status.stale,
            "since": status.since_ts,
            "evidence_days": len(status.evidence_days),
            "reference_version": status.reference_version,
            "data_age_s": status.data_age_s,
            "episodes": report.episodes_total,
            "eligible_episodes": report.episodes_eligible,
        }

    def advice_state(self, now_ts: float) -> str:
        """Most actionable finding (``Finding`` declares them in that order)."""
        findings = {f.finding for f in self.advisor.findings(now_ts)}
        return next((f.value for f in advice.Finding if f in findings), NO_ADVICE)

    def advice_attributes(self, rt: AdaptiveComfortRuntime, now_ts: float) -> dict[str, Any]:
        return {"findings": [_finding_view(rt, f) for f in self.advisor.findings(now_ts)]}

    # -- observation -------------------------------------------------------------

    def _observation(
        self,
        rt: AdaptiveComfortRuntime,
        now_ts: float,
        local_hour: float,
        path: model.Trajectory | None,
    ) -> AssessmentObservation:
        passive = self._passive_forecasts(rt, path)
        solar, _ = rt._forecast_q_hours(now_ts)
        return AssessmentObservation(
            ts=now_ts,
            local_day=local_day(now_ts),
            local_hour=local_hour,
            topology=self._topology,
            electrical=rt.electrical_at(now_ts),
            context=_context(rt),
            zones={zid: _zone(rt, zone, passive.get(zid)) for zid, zone in rt.zones.items()},
            ambient=rt.ambient_estimate,
            solar_clearness=solar[0],
            corroboration=(
                *self._coil_readings(rt, now_ts),
                *self._compressor_readings(rt, now_ts),
            ),
            counter_wh=rt.energy.house_wh if rt.energy.last_wh else None,
            counter_reset_unresolved=rt.energy.unresolved_reset,
            restarted=self._restarted,
        )

    def _passive_forecasts(
        self, rt: AdaptiveComfortRuntime, path: model.Trajectory | None
    ) -> dict[str, PassiveForecast | None]:
        """Drive-off paths from the posterior issued before this sample was learned."""
        if path is None or not path.valid:
            return {}
        snapshot = rt.prediction.latest.snapshot
        horizon = self.assessment.config.primary_horizon_min
        forecasts: dict[str, PassiveForecast | None] = {}
        for zid, zone in rt.zones.items():
            passive = snapshot.passive[zid]
            capacity = passive.capacity_wh_k(zone.config.total_volume_m3)
            forecasts[zid] = passive_forecast(
                path,
                zid,
                model_version=model.ESTIMATOR_VERSION,
                trusted=snapshot.passive_trusted(zid),
                skill_mae_k=rt.predictor_stats(zid).get(horizon, {}).get("mae_k"),
                capacity_wh_per_k=capacity,
                loss_w_per_k=capacity * passive.k_out(zone.door_open),
            )
        return forecasts

    def _coil_readings(self, rt: AdaptiveComfortRuntime, now_ts: float) -> tuple:
        readings = (
            (
                head,
                rt.sources.admit(
                    read_state(rt.hass, entity, source.Quantity.TEMPERATURE, now_ts),
                    source.POLICY_HEAD,
                ),
            )
            for head, entity in self._coils.items()
        )
        return tuple(
            Corroboration(CorroborationKind.COIL_TEMP, obs.source_id, obs.value, head_id=head)
            for head, obs in readings
            if obs.ok
        )

    def _compressor_readings(self, rt: AdaptiveComfortRuntime, now_ts: float) -> tuple:
        """Designated outdoor-unit telemetry; stale or unit-less reports stay unknown."""
        return tuple(
            Corroboration(kind, entity, value)
            for kind, entity in self._compressor.items()
            if (value := telemetry.read_compressor(rt.hass, kind, entity, now_ts)) is not None
        )


def _zone(
    rt: AdaptiveComfortRuntime, zone: ZoneRuntime, passive: PassiveForecast | None
) -> ZoneObservation:
    observed = rt.prediction.observed.get(zone.config.zone_id)
    return ZoneObservation(
        zone_id=zone.config.zone_id,
        temp_c=zone.temp,
        temp_valid=zone.temp_trusted,
        temp_source=zone.temp_source.value,
        temp_sigma_k=zone.temp_sigma_k or ROOM_SENSOR_SIGMA_K,
        door_open=zone.door_open,
        humidity_ratio=(
            psychro.humidity_ratio(zone.temp, zone.rh)
            if zone.temp is not None and zone.rh is not None
            else None
        ),
        depth_k=observed.action.depth_k if observed and observed.action else None,
        passive=passive,
    )


def _context(rt: AdaptiveComfortRuntime) -> OperatingContext:
    heads = [h for zone in rt.zones.values() for h in zone.heads]
    active = {
        h.entity_id: _DIRECTION[h.operating_state] for h in heads if h.operating_state in _DIRECTION
    }
    directions = set(active.values())
    return OperatingContext(
        direction=next(iter(directions)) if len(directions) == 1 else None,
        active_heads=frozenset(active),
        fan_only_heads=frozenset(h.entity_id for h in heads if h.operating_state == STATE_FAN_ONLY),
        fan_by_head={h.entity_id: h.fan_setting for h in heads if h.fan_setting},
        shed=bool(rt.controller_state.shed),
        manual=rt.manual_control,
        direction_conflict=len(directions) > 1,
    )


def _facts(rt: AdaptiveComfortRuntime, zone: ZoneRuntime, now_ts: float) -> advice.RuntimeFacts:
    pending = rt.actuator.pending()
    evidence = rt.electrical_at(now_ts)
    observed_ts = zone.temp_observed_ts
    return advice.RuntimeFacts(
        sensor_source=zone.temp_source.value,
        sensor_age_s=None if observed_ts is None else max(0.0, now_ts - observed_ts),
        sensor_stale=not zone.temp_trusted,
        awaiting_ack=any(head in pending for head in zone.config.heads),
        observed_fan=zone.head_state == STATE_FAN_ONLY,
        observed_compression=(zone.is_on and evidence.compressing) if evidence.qualified else None,
    )


def _finding_view(rt: AdaptiveComfortRuntime, finding: advice.TimerFinding) -> dict[str, Any]:
    room = rt.zones[finding.zone_id].config.name
    return {
        "room": room,
        "timer": finding.timer.value,
        "finding": finding.finding.value,
        "direction": finding.direction,
        "configured_min": finding.configured_min,
        "episodes": finding.episodes,
        "days": finding.days,
        "constrained_min": round(finding.constrained_min, 1),
        "avoidable_kh": round(finding.avoidable_kh_median, 3),
        "next_eligible": finding.next_eligible_ts,
        "reasons": [r.value for r in finding.reasons],
        "message": advice.render(finding, room_name=room, clock=_clock),
    }


def _clock(ts: float) -> str:
    return dt_util.as_local(dt_util.utc_from_timestamp(ts)).strftime("%H:%M")
