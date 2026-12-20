"""One timestamped HA sample into the coupled model and its factual score stream."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING

from homeassistant.util import dt as dt_util

from .core import model, planning, predictor, source
from .core.drift import TempSource
from .core.response import (
    SETTLE_MIN_EPISODES,
    TIMING_FIELDS,
    Direction,
    ZoneLimits,
    ZoneMode,
    depth_bin,
)
from .core.thermal_intervals import ZoneActivity, zone_activity
from .core.types import MODE_COOL, MODE_HEAT
from .head_frame import attainable_depth

if TYPE_CHECKING:
    from .coordinator import AdaptiveComfortRuntime, ZoneRuntime


def local_day(ts: float) -> int:
    return dt_util.as_local(dt_util.utc_from_timestamp(ts)).date().toordinal()


def clock_shifts(ts: float, hours: int) -> tuple[tuple[float, float], ...]:
    """Resolve local clock jumps at their actual epoch, including half-hour zones."""

    def offset(at: float) -> float:
        return dt_util.as_local(dt_util.utc_from_timestamp(at)).utcoffset().total_seconds()

    previous = offset(ts)
    changes = []
    for hour in range(1, hours + 1):
        right = ts + hour * 3600
        current = offset(right)
        if current == previous:
            continue
        left = right - 3600
        while right - left > 0.1:
            mid = (right + left) / 2
            if offset(mid) == previous:
                left = mid
            else:
                right = mid
        changes.append((right - ts, (current - previous) / 3600))
        previous = current
    return tuple(changes)


def _current_temperature(zone: ZoneRuntime, now: float) -> bool:
    # Admission already applies this sensor's learned age limit. Also enforce
    # the absolute bound when reusing an admitted value between reports.
    stamp = zone.temp_observed_ts
    policy = source.POLICY_HEAD if zone.temp_source == TempSource.HEADS else source.POLICY_ROOM
    return zone.temp is not None and stamp is not None and 0 <= now - stamp <= policy.max_stale_s


def observed_action(zone: ZoneRuntime, now: float) -> predictor.Action | None:
    activity = zone_activity(zone.heads, at_ts=now, max_age_s=source.POLICY_HEAD.max_stale_s)
    if len({h.selected_mode for h in zone.heads}) != 1:
        return None
    if activity is ZoneActivity.OFF:
        return predictor.OFF
    if activity is ZoneActivity.FAN:
        return predictor.Action(ZoneMode.FAN)
    if not activity.direction:
        return None
    # A mirrored zone has one identifiable response only at a common depth.
    direction = Direction(activity.direction)
    depths = {
        depth_bin(h.achieved_depth_k, direction)
        if h.achieved_depth_k is not None and math.isfinite(h.achieved_depth_k)
        else None
        for h in zone.heads
    }
    if len(depths) != 1 or None in depths:
        return None
    return predictor.Action(ZoneMode.CONDITION, direction, depths.pop())


def _limits(
    rt: AdaptiveComfortRuntime, zone: ZoneRuntime, direction: Direction | None
) -> ZoneLimits:
    bounds = [
        attainable_depth(h, rt.actuator.links[h.entity_id].limits, direction) for h in zone.heads
    ]
    return ZoneLimits(min(b.max_chase_k for b in bounds), min(b.max_hold_k for b in bounds))


def _latency(rt: AdaptiveComfortRuntime, zone: ZoneRuntime, now: float) -> float | None:
    delays = []
    for head in zone.heads:
        delivery = rt.actuator.links[head.entity_id].delivery
        if (
            delivery
            and delivery.confirmed_ts
            and delivery.issued_ts
            and delivery.confirmed_ts > now - 60
        ):
            delays.append(delivery.confirmed_ts - delivery.issued_ts)
    return max(delays, default=None)


@dataclass(frozen=True)
class Prediction:
    snapshot: model.ModelSnapshot
    inputs: model.FutureInputs
    stopped: model.Trajectory
    continued: model.Trajectory | None  # no factual continuation without verified actions
    reasons: tuple[str, ...]


def infer(
    previous: model.HouseModel, obs: model.Observations, inputs: model.FutureInputs
) -> tuple[model.ModelUpdate, Prediction | None]:
    """CPU-bound work on detached inputs. No writes to the live controller."""
    last = previous.state.filter
    update = model.observe(previous, obs, obs.ts - last.ts if last else 0)
    if not update.accepted or update.model.last_sample_id != obs.sample_id:
        return update, None
    snapshot = update.model.snapshot()
    stopped = model.forecast(
        snapshot, inputs, model.ActionPlan.all_off(), model.planning_grid(), uncertainty=False
    )
    continued = stopped
    if obs.unverified_zones:
        continued = None
    elif any(z.mode != ZoneMode.OFF for z in obs.zones):
        continued = model.forecast(
            snapshot, inputs, snapshot.current_plan(), model.planning_grid(7200), uncertainty=False
        )
    if not stopped.valid or (continued is not None and not continued.valid):
        return update, None
    reasons = list(update.reasons)
    if any(not item.accepted for item in update.innovations):
        reasons.append("innovation_rejected")
    return update, Prediction(snapshot, inputs, stopped, continued, tuple(reasons))


class PredictionRuntime:
    """HA mapping, asynchronous inference and registration have distinct boundaries."""

    def __init__(self, rt: AdaptiveComfortRuntime):
        self.house = None
        self.scorer = predictor.PredictorScorer(day_of=local_day)
        self.latest: Prediction | None = None
        self.observed: dict[str, predictor.Observation] = {}
        self.status: dict = {}
        if rt.zones:
            try:
                topology = model.Topology.from_config(
                    [zone.config for zone in rt.zones.values()], rt.rooms
                )
                self.house = model.HouseModel.create(topology)
            except ValueError:
                self.status["reason"] = "unsupported_topology"

    def restore(self, data: dict) -> None:
        if self.house:
            self.house = model.HouseModel.from_dict(
                data, self.house.topology, dt_util.utcnow().timestamp()
            )

    def score(self, rt: AdaptiveComfortRuntime, now: float) -> None:
        plant = rt.electrical_at(now).thermal_compression
        self.observed = {}
        for zid, zone in rt.zones.items():
            # A change-only sensor still describes the room while its report
            # stands. Score the value at this tick, without advancing its
            # report clock or presenting it to the filter a second time.
            temp = zone.temp if zone.temp_trusted and _current_temperature(zone, now) else None
            self.observed[zid] = predictor.Observation(temp, observed_action(zone, now), plant)
        self.scorer.observe(now, self.observed)

    def inputs(
        self, rt: AdaptiveComfortRuntime, now: float, hour: float
    ) -> tuple[model.Observations, model.FutureInputs] | None:
        self.latest = None
        if self.house is None:
            return None
        actions = {zid: o.action for zid, o in self.observed.items()}
        directions = {a.direction for a in actions.values() if a and a.direction}
        # No joint action is identifiable across conflicting directions.
        # Keep each raw room report and any independent, verified head.
        unverified = tuple(
            zid
            for zid in rt.zones
            if (a := actions.get(zid)) is None or (a.direction and len(directions) > 1)
        )
        direction = next(iter(directions), None) if not unverified else None
        active = sum(a.mode == ZoneMode.CONDITION for a in actions.values() if a is not None)
        evidence = rt.electrical_at(now)
        plant = evidence.thermal_compression
        readings, zones = [], []
        for zid, z in rt.zones.items():
            if getattr(z, "temp_new_report", True) and _current_temperature(z, now):
                readings.append(
                    model.NodeReading(
                        zid, z.temp, z.temp_sigma_k or 1.0, z.temp_source.value, z.temp_observed_ts
                    )
                )
            if zid in unverified:
                continue
            action = actions[zid]
            zones.append(
                model.ZoneObservation(
                    zid,
                    action.mode,
                    action.direction,
                    action.depth_k or 0.0,
                    # A held plant phase isn't a fresh measurement of head duty.
                    compressing=plant
                    if not unverified and evidence.qualified and active == 1 and action.direction
                    else None,
                    rh_pct=z.rh,
                    command_latency_s=_latency(rt, z, now),
                    door_open=z.door_open,
                    indoor_fans_on=z.indoor_fans_on,
                    outdoor_exhaust_on=z.outdoor_exhaust_on,
                    moisture_source_kg_h=max(0, z.model.moisture.sources_kg_h),
                )
            )
        solar, rain = rt._forecast_q_hours(now)
        weather = rt._effective_forecast(now)
        sigma = rt.ambient_estimate.sigma_k
        humidity = rt._outdoor_humidity_ratio()
        boundaries = rt.aux_estimates.values()
        obs = model.Observations(
            now,
            hour,
            rt.sample_id,
            rt.t_out,
            sigma,
            solar_scale=solar[0],
            rain_sink_k_h=rain[0],
            readings=tuple(readings),
            zones=tuple(zones),
            aux=tuple(
                model.AuxReading(b.name, b.temp_c, b.observed_ts)
                for b in boundaries
                if b.observed and not b.disturbed
            ),
            plant=model.PlantObservation(
                plant, direction, None if unverified else evidence.p_ac_w, evidence.phase_held
            ),
            unverified_zones=unverified,
            passive={k: model.PassiveRates.from_thermal(z.model) for k, z in rt.zones.items()},
        )
        inputs = model.FutureInputs(
            hour,
            model.Profile.hourly(
                weather, [math.hypot(sigma, 0.7 * math.sqrt(i)) for i in range(len(weather))]
            ),
            outdoor_w=model.Profile.constant(humidity) if humidity is not None else None,
            solar_scale=model.Profile.hourly(solar),
            rain_sink_k_h=model.Profile.hourly(rain),
            aux_c={b.name: model.Profile.constant(b.temp_c, b.sigma_k) for b in boundaries},
            limits={
                k: ZoneLimits(0, 0) if k in unverified else _limits(rt, z, direction)
                for k, z in rt.zones.items()
            },
            clock_shifts=clock_shifts(now, len(weather)),
        )
        return obs, inputs

    def accept(
        self, rt: AdaptiveComfortRuntime, update: model.ModelUpdate, result: Prediction | None
    ) -> None:
        self.house = update.model
        self.latest = result
        self.status = {
            "valid": result is not None,
            "reasons": result.reasons if result else update.reasons,
            "innovations": [asdict(i) for i in update.innovations],
        }
        if result is None:
            return
        for zid, z in rt.zones.items():
            z.free_float = tuple(
                t
                for sec, t in zip(
                    result.stopped.grid_s, result.stopped.zones[zid].temp_c, strict=True
                )
                if sec % 3600 == 0
            )
            z.pred_60m = z.free_float[1]

    def register(self, rt: AdaptiveComfortRuntime, now: float) -> None:
        result = self.latest
        if result is None or result.continued is None or result.snapshot.ts != now:
            return
        observed = self.observed
        direction = next(
            (o.action.direction for o in observed.values() if o.action.direction), None
        )
        mode = rt.controller_state.mode
        if direction is None and mode in (MODE_COOL, MODE_HEAT):
            direction = Direction(mode)
        for zid, o in observed.items():
            if o.temp_c is None or not result.snapshot.passive_trusted(zid):
                continue
            since = now - max(h.state_since for h in rt.zones[zid].heads)
            plan = predictor.ZonePlan.hold(o.action)
            phase = predictor.classify_phase(plan, o.action, since, o.plant_on)
            if phase in (predictor.Phase.QUIET, predictor.Phase.SIBLING_ONLY):
                if o.plant_on is None:
                    continue
                plan = predictor.ZonePlan.hold(o.action, plant_on=o.plant_on)
            trajectory = result.continued
            path = tuple(
                (s, t)
                for s, t in zip(trajectory.grid_s, trajectory.zones[zid].temp_c, strict=True)
                if 0 < s <= 7200
            )
            band = rt.last_diag.get("bands", {}).get(zid)
            self.scorer.register(
                predictor.Forecast(
                    zid,
                    now,
                    o.temp_c,
                    path,
                    plan,
                    phase,
                    direction,
                    band=tuple(band[:2]) if band else None,
                    siblings=tuple((k, v.action) for k, v in observed.items() if k != zid),
                )
            )

    def settle_s(self, zid: str) -> float | None:
        """This room's learned coil settle for passive learning, once runs have taught it."""
        return None if self.house is None else self.house.delivery.settle_s(zid)

    def response_delay_s(self, zid: str, mode: str) -> float | None:
        """Learned plant-output-to-room delay plus ramp (s), once runs have taught it.

        None until the delivery path has enough episodes in this direction:
        the controller then uses its bounded conservative fallback.
        """
        if self.house is None or mode not in (MODE_COOL, MODE_HEAT):
            return None
        post = self.house.delivery.effective_timing(zid, Direction(mode))
        if post.episodes < SETTLE_MIN_EPISODES:
            return None
        room_delay = math.exp(post.mean[TIMING_FIELDS.index("room_delay_s")])
        ramp = math.exp(post.mean[TIMING_FIELDS.index("ramp_s")])
        delay = room_delay + ramp
        return delay if math.isfinite(delay) else None

    def passive_trusted(self, zid: str, mode: str, *, half_band_k: float, now: float) -> bool:
        """The zone's all-off forecast has passed the scorer's skill gate."""
        if self.latest is None or self.latest.continued is None:
            return False
        gate = planning.passive_gate(self.scorer, zid, mode, half_band_k=half_band_k, now_ts=now)
        return gate.passed

    def stats(self, zid: str) -> dict[int, dict]:
        """Display the most recently scored stratum, never pool gate evidence."""
        rows = {}
        for key in self.scorer.strata():
            if key.zone_id != zid:
                continue
            stats = self.scorer.stats(key)
            if stats and (stats.last_ts or 0) > rows.get(key.horizon_min, {}).get("last_ts", 0):
                rows[key.horizon_min] = {
                    **asdict(stats),
                    "phase": key.phase,
                    "direction": key.direction,
                }
        return rows
