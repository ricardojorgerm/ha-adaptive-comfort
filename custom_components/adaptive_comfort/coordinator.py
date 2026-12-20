"""Runtime for Adaptive Comfort: sampling, estimation, control loop.

All math lives in core/; this module adapts Home Assistant state and
services to the pure snapshot/command interface.
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Callable, Mapping, Sequence
from copy import deepcopy
from dataclasses import asdict
from datetime import timedelta
from functools import partial
from typing import Any

from homeassistant.config_entries import ConfigEntry
from homeassistant.const import (
    STATE_OFF,
)
from homeassistant.core import HomeAssistant, callback
from homeassistant.exceptions import HomeAssistantError
from homeassistant.helpers.debounce import Debouncer
from homeassistant.helpers.dispatcher import async_dispatcher_send
from homeassistant.helpers.event import async_track_state_change_event, async_track_time_interval
from homeassistant.util import dt as dt_util

from . import checkpoint
from .actuation import Actuator, Authority, authority_for
from .advisory import AdvisoryRuntime
from .const import (
    CONF_AREA,
    CONF_AREAS,
    CONF_BATTERY_POSITIVE_DISCHARGING,
    CONF_BATTERY_POWER,
    CONF_CONSUMPTION,
    CONF_CONTRACTED_KVA,
    CONF_DEFAULT_TARGET,
    CONF_DOOR_SENSOR,
    CONF_ENERGY_MERGE,
    CONF_GRID_POWER,
    CONF_HEADS,
    CONF_HEIGHT,
    CONF_HUMIDITY_SENSOR,
    CONF_INDOOR_FANS,
    CONF_KNOWN_LOADS,
    CONF_MULTISPLIT,
    CONF_OUTDOOR_EXHAUST_FANS,
    CONF_OUTDOOR_TEMP,
    CONF_POWER_FACTOR,
    CONF_PRESENCE,
    CONF_PRESENCE_SENSOR,
    CONF_ROOM_TYPE,
    CONF_TEMP_SENSOR,
    CONF_WEATHER,
    DEFAULT_CEILING_HEIGHT_M,
    DEFAULT_CONTRACTED_KVA,
    DEFAULT_TARGET_C,
    SIGNAL_UPDATE,
    SUBENTRY_ROOM,
    SUBENTRY_ZONE,
)
from .core import comfort, controller, cop, daily, park, planning, power, psychro, source
from .core import shedding as shedding_module
from .core.ambient import (
    AmbientEstimate,
    AmbientEstimator,
    AuxBoundary,
    BoundaryEstimate,
    HourCoverage,
    PlantActivity,
    WeatherForecast,
    ambient_path,
    forecast_prior,
    parse_forecast,
)
from .core.delivery import DeliveryObservation
from .core.drift import (
    ROOM_SENSOR_SIGMA_K,
    TRUST_SIGMA_K,
    DriftEstimator,
    RoomReading,
    TempSource,
    fuse_room_readings,
    head_room_reading,
)
from .core.exchange import ExchangeHistory, SiblingReading
from .core.head_depth import release_hold
from .core.learning import LearningMonitor
from .core.mixing import STALE_S, MixingEstimate, derive_mixing
from .core.planning import Stage
from .core.power import BaselineModel, DrawEstimator, EnergyMerge
from .core.predictor import PredictorScorer
from .core.presence import OccupancyDebounce, house_presence
from .core.room_evidence import RoomEvidence
from .core.series import TimeSeries
from .core.shutdown_fit import ShutdownFit
from .core.shutdown_fit import estimate as estimate_shutdowns
from .core.thermal import (
    DiurnalModel,
    MixingSpace,
    ThermalModel,
    clearness_index,
    house_other_temperature,
    rain_sink_k_per_h,
)
from .core.thermal_intervals import (
    INTERVAL_S,
    IntervalKind,
    ThermalTick,
    ZoneActivity,
    ZoneIntervalBuilder,
    zone_activity,
)
from .core.types import (
    MODE_COOL,
    MODE_HEAT,
    MODE_OFF,
    PRESET_MANUAL,
    PRESET_NONE,
    ROOM_TYPE_REGULAR,
    ROOM_TYPE_WET,
    STATE_COOLING,
    STATE_FAN_ONLY,
    STATE_HEATING,
    STATE_STANDBY,
    Command,
    ControllerState,
    Decision,
    DirectionStatus,
    HeadObservation,
    HouseSnapshot,
    ModeInputs,
    PredictiveMode,
    RoomConfig,
    Settings,
    UnconditionedRoom,
    ZoneConfig,
    ZoneSnapshot,
    conditioning_mode,
)
from .fans import fan_entities_on
from .intent import IntentQueue, Received, UserIntent
from .operations import Operations
from .prediction import PredictionRuntime, infer, local_day
from .presence import presence_state
from .readings import attribute_source_id, read_attribute, read_state
from .storage import AdaptiveComfortStore

_LOGGER = logging.getLogger(__name__)

SAMPLE_INTERVAL = timedelta(seconds=60)
# Meter and head-report bursts coalesce: the first event runs at once, the
# rest of a burst once more when the cooldown ends (never dropped).
POWER_REACT_DEBOUNCE_S = 2.0
HEAD_REACT_DEBOUNCE_S = 1.0
SAVE_INTERVAL = timedelta(minutes=15)
FORECAST_INTERVAL = timedelta(minutes=30)
FIT_STEP_S = INTERVAL_S  # one synchronized thermal interval (zone fits close at this cadence)
BASELINE_OFF_S = 600.0
EVENT_SETTLE_S = 240.0
PARK_OBS_DELAY_S = 120.0  # parked observations start after this settle time
FORECAST_HOURS = 24
# A zone temperature source must show this long and this many new reports
# before it is trusted after a switch (no derivative straddles a switch).
TEMP_SETTLE_S = 600.0
TEMP_SETTLE_REPORTS = 2
# Running-mean step cap: a long untrusted gap is not imputed at full weight.
RUNNING_MEAN_MAX_STEP_S = 3600.0


class ZoneRuntime:
    """Live state for one zone."""

    def __init__(self, config: ZoneConfig) -> None:
        self.config = config
        self.model = ThermalModel(config.sensed_room.volume_m3)
        self.drift: dict[str, DriftEstimator] = {head: DriftEstimator() for head in config.heads}
        self.temp_series = TimeSeries()
        self.w_series = TimeSeries(horizon_s=4 * 3600.0)
        self.head_state = STATE_STANDBY
        self.head_state_since = 0.0
        self.all_off_since: float | None = None
        # Qualifies each tick's synchronized inputs into passive / delivery intervals.
        self.intervals = ZoneIntervalBuilder()
        # Explains passive learning to the owner; never feeds learning or control.
        self.learning = LearningMonitor()
        self.mixing: MixingEstimate | None = None
        self.mixing_key: tuple | None = None
        # Sign-checked delivery of the last usable interval (sensed room, prior-scaled).
        self.sensible_w = 0.0  # signed: heat in > 0
        self.sensible_start_ts: float | None = None
        self.sensible_ts: float | None = None  # end of the interval sensible_w describes
        self.last_on_sensible_w: float | None = None  # last non-park conditioning (signed)
        self.latent_w = 0.0  # defended coil moisture removal; 0 when undefended
        # Zone-total free-float heat that must be rejected/supplied to hold T (W).
        self.standing_load_w: float | None = None
        self.parks = park.ModeParks()
        self.temp: float | None = None
        # Provenance of ``temp`` (fit and drift gates read these, never ``temp`` alone).
        self.temp_source = TempSource.NONE
        self.temp_observed_ts: float | None = None  # the source's report time
        self.temp_sigma_k: float | None = None
        self.temp_trusted = False  # settled since the last source switch, sigma <= trust
        self.temp_continuity = source.SourceContinuity()
        # Distinct-report evidence the controller decides on (spike screen,
        # crossing confirmation, trend). ``temp`` stays the raw reading for
        # learning and diagnostics.
        self.evidence = RoomEvidence()
        # Park learning: the last thermal interval already attributed to a
        # hold depth (each interval teaches once) and why the latest parked
        # tick was or was not a sample.
        self.park_sensible_used_ts: float | None = None
        self.park_sample = "none"
        self.rh: float | None = None
        self.door_open = True  # no door sensor → assume open (inter-room mixing)
        self.indoor_fans_on = False
        self.outdoor_exhaust_on = False
        self.occupied: bool | None = None
        self.occupancy = OccupancyDebounce()
        self.free_float: tuple[float, ...] = ()
        self.pred_60m: float | None = None
        self.allocated_w = 0.0
        # Latest delivery interval from the zone gate (house COP input).
        self.delivery: DeliveryObservation | None = None
        # Live head-frame readings (for tracking/park diagnostics).
        self.head_internal_temp: float | None = None
        # One observation per physical head (selection, action, frame error).
        self.heads: tuple[HeadObservation, ...] = ()
        # Last controller command reason for this zone (demand/helper/park/…).
        self.last_control_reason: str | None = None

    @property
    def is_on(self) -> bool:
        return self.head_state in (STATE_COOLING, STATE_HEATING)

    @property
    def park(self) -> park.ParkEstimator:
        """Park evidence of the active conditioning direction."""
        return self.parks.active

    def to_dict(self) -> dict:
        return {
            "park": self.parks.to_dict(),
            "thermal": self.model.to_dict(),
            "drift": {h: d.to_dict() for h, d in self.drift.items()},
            "occupancy": self.occupancy.to_dict(),
        }

    def restore(self, data: dict) -> None:
        if "park" in data:
            self.parks = checkpoint.section(data, "park", park.ModeParks.from_dict, self.parks)
        if "thermal" in data:
            self.model = checkpoint.section(
                data,
                "thermal",
                lambda raw: ThermalModel.from_dict(raw, self.config.sensed_room.volume_m3),
                self.model,
            )
            # No door sensor: history was learned under default-closed; move it
            # to open so mixing-aware reads do not start from a blank regime.
            if not self.config.door_sensor:
                self.model.migrate_default_closed_to_open()
        for head, drift_data in checkpoint.mapping(data.get("drift")).items():
            if head in self.drift:
                self.drift[head] = checkpoint.section(
                    {"drift": drift_data}, "drift", DriftEstimator.from_dict, self.drift[head]
                )
        if "occupancy" in data:
            self.occupancy = checkpoint.section(
                data, "occupancy", OccupancyDebounce.from_dict, self.occupancy
            )


def _draw_mode(*zones: ZoneRuntime | None) -> str:
    """Direction whose learned draw applies: heat while any zone heats, else cool."""
    return (
        MODE_HEAT
        if any(z is not None and z.head_state == STATE_HEATING for z in zones)
        else MODE_COOL
    )


class AdaptiveComfortRuntime:
    """Owns sampling, estimation and the 60 s control loop for one entry."""

    def __init__(self, hass: HomeAssistant, entry: ConfigEntry) -> None:
        self.hass = hass
        self.entry = entry
        self.operations = Operations()
        self.store = AdaptiveComfortStore(hass, entry.entry_id)
        # HA updates the entry before unloading us. Keep the configuration
        # that produced our settings and evidence through the final save.
        self._configured_settings = {
            "target": entry.data.get(CONF_DEFAULT_TARGET, DEFAULT_TARGET_C),
            "contracted_kva": entry.data.get(CONF_CONTRACTED_KVA, DEFAULT_CONTRACTED_KVA),
            "power_factor": entry.data.get(CONF_POWER_FACTOR, 1.0),
        }
        self.settings = Settings(**self._configured_settings)
        self.multisplit: bool = entry.data.get(CONF_MULTISPLIT, True)
        self.settings.coordination = self.multisplit
        self.settings.multisplit = self.multisplit
        self.zones: dict[str, ZoneRuntime] = {}
        self.rooms: list[UnconditionedRoom] = []
        self._build_zones()
        self._fingerprints = checkpoint.fingerprints(entry, self.zones, self.rooms)
        self.actuator = Actuator(
            hass,
            {head: zid for zid, zone in self.zones.items() for head in zone.config.heads},
            self.operations,
        )
        self.intents = IntentQueue()
        # 60 s sample counter: once-per-sample learning and adaptation key on
        # it, never on the intent revision (user edits and meter reactions
        # re-evaluate the same sample).
        self.sample_id = 0
        self._adapted_sample = 0
        self.direction: DirectionStatus | None = None
        self._closed = False
        self._power_react: Debouncer | None = None
        self._head_react: Debouncer | None = None
        self.outdoor_source: str = "none"

        self.baseline = BaselineModel()
        self.energy = EnergyMerge(
            mode=str(entry.data.get(CONF_ENERGY_MERGE, power.ENERGY_MERGE_MAX))
        )
        self.draws = DrawEstimator()
        self.outdoor_diurnal = DiurnalModel()
        self.controller_state = ControllerState()
        self.t_rm: float | None = None
        self.t_out: float | None = None
        self.house_occupied: bool | None = None
        self.presence_source = "unknown"
        self._prev_house_occupied: bool | None = None
        self._preset_before_manual: str = PRESET_NONE
        self.p_grid: float | None = None
        self.p_load: float | None = None
        self.p_ac: float | None = None
        self.p_demand: float | None = None
        self.p_discharge: float = 0.0
        self.known_load_total: float = 0.0
        self.shed_urgent: bool = False
        self._prev_known_total: float | None = None
        self._demand_spike_until: float = 0.0
        self.p_grid_series = TimeSeries(horizon_s=2 * 3600.0)
        self.p_load_series = TimeSeries(horizon_s=2 * 3600.0)
        self.grid_over_since: float | None = None
        # Outdoor ambient: qualified sources through one filter (probe bias apart).
        self.sources = source.SourceRegistry()
        self.ambient = AmbientEstimator()
        self.ambient_estimate: AmbientEstimate | None = None
        self.ambient_trusted = False
        self.weather_forecast: WeatherForecast | None = None
        self.weather_temperature: source.Observation | None = None
        self.weather_humidity: source.Observation | None = None  # same report as temperature
        self._forecast_ts = 0.0
        self._t_rm_ts: float | None = None
        self._t_out_synthetic: bool = False
        # Unconditioned rooms with a sensor: boundary nodes keyed by that sensor.
        self.aux_boundaries: dict[str, AuxBoundary] = {
            room.temp_sensor: AuxBoundary(room.name, room.volume_m3)
            for room in self.rooms
            if room.temp_sensor
        }
        self.aux_estimates: dict[str, BoundaryEstimate] = {}
        # Local hours with trusted ambient evidence: gate on the learned diurnal shape.
        self.diurnal_coverage = HourCoverage()
        self._event_seq: int = 0
        self._control_lock = asyncio.Lock()
        self._prev_zone_enabled: dict[str, bool] = {}
        # One qualified, debounced electrical record per sample (plant, park, starts).
        self.electrical = power.ElectricalTracker()
        self._tick_electrical: power.ElectricalEvidence | None = None
        self.starts = power.StartCounter()
        self.draw = power.DrawAverage()
        # House COP: aligned ratio-of-sums windows filed into mode-split ledgers.
        self.cop = cop.CopLedgers()
        self.cop_window = cop.CopAccumulator()
        self._power_sample: power.PowerSample | None = None
        # Mean predicted-vs-band deviation across zones (K); NOT a prediction
        # error metric -- see `_update_free_float_deviation`. Real
        # predicted-vs-actual error lives in `predictor_scorer` below.
        self.free_float_deviation: float | None = None
        self.prediction = PredictionRuntime(self)
        self.readiness: dict = {}
        self.daily = daily.DailyComfort()
        self.advisory = AdvisoryRuntime(self)
        self._interrupt = asyncio.Event()
        self._last_sample_ts = None
        self._step_s = 0.0
        self.warm_excess_kh: float | None = None
        self.cold_deficit_kh: float | None = None
        self.window_suggestions: list[str] = []
        self.mode_source: str = "off"
        self.last_diag: dict = {}
        self._pending_events: list[dict] = []
        # (ts, zone_id, event_id) — isolation compares by id, not equal timestamps.
        self._all_events: list[tuple[float, str, int]] = []
        self._all_off_since: float | None = None
        self._unsub: list = []

    # -- config parsing -------------------------------------------------------

    def _build_zones(self) -> None:
        self.zones.clear()
        self.rooms = []
        for subentry_id, subentry in self.entry.subentries.items():
            if subentry.subentry_type == SUBENTRY_ROOM:
                self.rooms.append(
                    UnconditionedRoom(
                        name=subentry.title,
                        area_m2=float(subentry.data.get(CONF_AREA, 6.0)),
                        room_type=subentry.data.get(CONF_ROOM_TYPE, ROOM_TYPE_REGULAR),
                        height_m=subentry.data.get(CONF_HEIGHT, DEFAULT_CEILING_HEIGHT_M),
                        temp_sensor=subentry.data.get(CONF_TEMP_SENSOR),
                    )
                )
                continue
            if subentry.subentry_type != SUBENTRY_ZONE:
                continue
            data = subentry.data
            heads = tuple(data.get(CONF_HEADS, []))
            areas = list(data.get(CONF_AREAS, []))
            if not heads or not areas:
                continue
            if len(areas) != len(heads):
                _LOGGER.warning(
                    "Zone %s: %d heads but %d areas; aligning to head count",
                    subentry.title,
                    len(heads),
                    len(areas),
                )
                if len(areas) < len(heads):
                    areas = areas + [areas[-1]] * (len(heads) - len(areas))
                else:
                    areas = areas[: len(heads)]
            height = data.get(CONF_HEIGHT, DEFAULT_CEILING_HEIGHT_M)
            rooms = tuple(RoomConfig(area_m2=float(a), height_m=height) for a in areas)
            config = ZoneConfig(
                zone_id=subentry_id,
                name=subentry.title,
                heads=heads,
                rooms=rooms,
                temp_sensor=data.get(CONF_TEMP_SENSOR),
                humidity_sensor=data.get(CONF_HUMIDITY_SENSOR),
                door_sensor=data.get(CONF_DOOR_SENSOR),
                presence_sensor=data.get(CONF_PRESENCE_SENSOR),
                indoor_fan_entities=tuple(data.get(CONF_INDOOR_FANS, ())),
                outdoor_exhaust_fan_entities=tuple(data.get(CONF_OUTDOOR_EXHAUST_FANS, ())),
            )
            self.zones[subentry_id] = ZoneRuntime(config)

    # -- lifecycle ------------------------------------------------------------

    async def async_setup(self) -> None:
        data = await self.store.async_load()
        self._restore(data)
        self._unsub.append(async_track_time_interval(self.hass, self._async_tick, SAMPLE_INTERVAL))
        self._unsub.append(async_track_time_interval(self.hass, self._async_save, SAVE_INTERVAL))
        self._power_react = Debouncer(
            self.hass,
            _LOGGER,
            cooldown=POWER_REACT_DEBOUNCE_S,
            immediate=True,
            function=self._async_power_react,
        )
        self._head_react = Debouncer(
            self.hass,
            _LOGGER,
            cooldown=HEAD_REACT_DEBOUNCE_S,
            immediate=True,
            function=self._async_head_react,
        )
        watch = self._power_watch_entities()
        if watch:
            self._unsub.append(
                async_track_state_change_event(self.hass, watch, self._on_power_entity_change)
            )
        if self.actuator.links:
            self._unsub.append(
                async_track_state_change_event(
                    self.hass, list(self.actuator.links), self._on_head_change
                )
            )
        self._sample_head_states(time.time())

    @callback
    def _on_power_entity_change(self, event) -> None:
        """React quickly when grid or a known load changes (oven, etc.)."""
        if self._power_react is not None:
            self._power_react.async_schedule_call()

    @callback
    def _on_head_change(self, event) -> None:
        """A head reported: confirm deliveries without waiting for the tick."""
        if self._head_react is not None:
            self._head_react.async_schedule_call()

    async def _async_power_react(self) -> None:
        """Fast meter path: fresh heads+power, shed only on engage/release.

        Must not run estimator EWMAs or full controller.tick on every meter
        update — tracking-delta / park-margin adapt per tick and would saturate.
        """
        if self._closed:
            return
        self._sample_lean(time.time(), self._local_hour())
        if self.settings.shedding_enabled and self._react_should_run_control():
            # Queue behind a running evaluation and decide again once it
            # clears: the tick may already have shed, or demand moved on.
            self._interrupt.set()
            await self._async_react_control(self._react_should_run_control)
        # Always publish: ac_power_estimate / starts sensors should track the
        # meter at event rate, not wait for the 60 s control tick.
        self.notify()

    async def _async_head_react(self) -> None:
        """Head reports: advance deliveries and release held sends; no decision."""
        if self._closed:
            return
        self._sample_head_states(time.time())
        if self.actuator.has_unsent:
            async with self._control_lock:
                if not self._closed:
                    await self.actuator.async_flush(time.time())
        self.notify()

    def _shed_needed_now(self) -> bool:
        over_s = time.time() - self.grid_over_since if self.grid_over_since is not None else None
        return power.shed_needed(
            self.p_demand,
            self.settings.limit_w,
            self.settings.shed_start_pct,
            over_s,
            urgent=self.shed_urgent,
        )

    def _shed_has_open_candidates(self) -> bool:
        """True when an on zone is not yet in the shed set (another victim possible)."""
        shed = self.controller_state.shed
        return any(z.is_on and z.config.zone_id not in shed for z in self.zones.values())

    def _shed_any_restore_possible(self) -> bool:
        """True when at least one shed zone would pass restore_allowed at current demand."""
        p_demand = self.p_demand
        if p_demand is None:
            return False
        s = self.settings
        for zid in self.controller_state.shed:
            zone = self.zones.get(zid)
            draw = self.draws.draw_w(zid, _draw_mode(zone))
            if power.restore_allowed(p_demand, s.limit_w, s.shed_restore_pct, draw):
                return True
        return False

    def _react_should_run_control(self) -> bool:
        """Whether power-react should enter controller.tick for shedding.

        Must not compare shed_needed to bool(state.shed): start (0.88) and restore
        (0.75) differ, so the hysteresis band would re-enter tick every meter event
        with no state change.
        """
        needed = self._shed_needed_now()
        shedding = bool(self.controller_state.shed)
        now_ts = time.time()
        if needed:
            if not shedding:
                return True
            spacing = (
                shedding_module.SHED_URGENT_SPACING_S
                if self.shed_urgent
                else shedding_module.SHED_ACTION_SPACING_S
            )
            if now_ts - self.controller_state.last_shed_action < spacing:
                return False
            return self._shed_has_open_candidates()
        # Below start threshold: only run when a restore can actually proceed.
        return shedding and self._shed_any_restore_possible()

    def _power_watch_entities(self) -> list[str]:
        data = self.entry.data
        meters = [data.get(CONF_GRID_POWER), data.get(CONF_BATTERY_POWER)]
        return [eid for eid in meters if eid] + self._known_load_entities()

    def _known_load_entities(self) -> list[str]:
        """Configured known loads, once each; grid and battery are never known loads."""
        data = self.entry.data
        meters = {data.get(CONF_GRID_POWER), data.get(CONF_BATTERY_POWER)}
        return list(dict.fromkeys(e for e in data.get(CONF_KNOWN_LOADS, []) if e not in meters))

    def _known_load_readings(self) -> list[float]:
        """Readable known-load watts from the latest power sample."""
        sample = self._power_sample
        if sample is None:
            return []
        return [obs.value for obs in sample.known if obs.value is not None]

    def _shed_ac_w(self) -> float:
        """AC term of contracted demand: residual p_ac, conservative while the meter is lost."""
        active = [z for z in self.zones.values() if z.is_on]
        if not active:
            return 0.0
        if self.p_ac is not None:
            return self.p_ac  # residual only — not max(learned, p_ac)
        if self.p_load is not None:
            return 0.0  # grid present, no baseline: the grid term already holds the AC
        mode = _draw_mode(*active)
        return power.estimated_active_ac_draw_w(
            [self.draws.draw_w(z.config.zone_id, mode) for z in active]
        )

    def _finalize_demand(self, now_ts: float) -> None:
        """Contracted demand: max(p_grid, 120s peak, known + p_ac - discharge)."""
        known = self._known_load_readings()
        self.known_load_total = sum(known)
        ac_w = self._shed_ac_w()
        peak = self.p_grid_series.max_window(now_ts - power.SHED_PEAK_WINDOW_S, now_ts)
        self.p_demand = power.contracted_demand_w(self.p_grid, known, ac_w, peak, self.p_discharge)

        if (
            self._prev_known_total is not None
            and self.known_load_total - self._prev_known_total >= power.KNOWN_LOAD_SPIKE_W
        ):
            self._demand_spike_until = now_ts + 90.0
        self._prev_known_total = self.known_load_total

        threshold = self.settings.shed_start_pct * self.settings.limit_w
        if self.p_demand is not None and self.p_demand > threshold:
            if self.grid_over_since is None:
                self.grid_over_since = now_ts
        elif self.p_demand is None or self.p_demand <= threshold:
            peak_demand = power.contracted_demand_w(None, known, ac_w, peak, self.p_discharge)
            if peak_demand is None or peak_demand <= threshold:
                self.grid_over_since = None

        critical = power.SHED_CRITICAL_PCT * self.settings.limit_w
        self.shed_urgent = now_ts < self._demand_spike_until or (
            self.p_demand is not None and self.p_demand >= critical
        )

    async def async_unload(self) -> None:
        """Stop every callback; nothing is dispatched once this begins."""
        self._closed = True
        self._interrupt.set()
        for debouncer in (self._power_react, self._head_react):
            if debouncer is not None:
                debouncer.async_shutdown()
        for unsub in self._unsub:
            unsub()
        self._unsub.clear()
        # An evaluation already running finishes its sends first.
        async with self._control_lock:
            await self.store.async_save(self._persist())

    def _restore(self, data: dict) -> None:
        if not data:
            return
        data = checkpoint.compatible(data, self._fingerprints)
        checkpoint.restore_settings(
            self.settings, data.get("settings"), data.get("configured_settings")
        )
        # Seed so the first tick does not Off-spam zones already disabled.
        self._prev_zone_enabled = {
            zid: bool(self.settings.zone_enabled.get(zid, True)) for zid in self.zones
        }
        if "preset_before_manual" in data:
            self._preset_before_manual = str(data["preset_before_manual"] or PRESET_NONE)
        if "prev_house_occupied" in data:
            prev = data["prev_house_occupied"]
            self._prev_house_occupied = None if prev is None else bool(prev)
        self.t_rm = checkpoint.bounded(data.get("t_rm"), -60, 60)
        self.baseline = checkpoint.section(data, "baseline", BaselineModel.from_dict, self.baseline)
        self.energy = checkpoint.section(
            data,
            "energy",
            lambda raw: EnergyMerge.from_dict(
                raw, mode=str(self.entry.data.get(CONF_ENERGY_MERGE, power.ENERGY_MERGE_MAX))
            ),
            self.energy,
        )
        self.daily = checkpoint.section(
            data,
            "daily",
            lambda raw: daily.DailyComfort.restore(raw, dt_util.now().date()),
            self.daily,
        )
        self.draws = checkpoint.section(data, "draws", DrawEstimator.from_dict, self.draws)
        self.outdoor_diurnal = checkpoint.section(
            data, "outdoor_diurnal", DiurnalModel.from_dict, self.outdoor_diurnal
        )
        self._restore_ambient(checkpoint.mapping(data.get("ambient")))
        self.sources.restore(checkpoint.mapping(data.get("sources")), self._source_policies())
        now = time.time()
        self.controller_state = checkpoint.controller_state(data.get("controller"), now)
        for zone_id, zone_data in checkpoint.mapping(data.get("zones")).items():
            if zone_id in self.zones and isinstance(zone_data, dict):
                self.zones[zone_id].restore(zone_data)
        shutdowns = checkpoint.mapping(data.get("shutdowns"))
        exchange = checkpoint.mapping(data.get("exchange"))
        for zid, zone in self.zones.items():
            histories = checkpoint.mapping(shutdowns.get(zid))
            for door, name in ((True, "open"), (False, "closed")):
                zone.model.shutdowns[door] = checkpoint.section(
                    histories, name, ShutdownFit.from_dict, zone.model.shutdowns[door]
                )
            zone.intervals.exchange = checkpoint.section(
                exchange,
                zid,
                lambda raw: ExchangeHistory.from_dict(raw, now),
                zone.intervals.exchange,
            )
        # Prefer the higher of controller-working and zone-persisted park depth
        # so a restart cannot forget a learned margin.
        for zid, zone in self.zones.items():
            persisted = zone.park.preferred_margin_k
            working = self.controller_state.zone(zid).park_preferred
            best = max(persisted, working) if working is not None else persisted
            self.controller_state.zone(zid).park_preferred = best
            zone.park.preferred_margin_k = best
        # Qualified ledgers restore; legacy tables stay readable for audit only.
        # (Zone COP history is versioned by the thermal model's own schema.)
        self.cop = cop.CopLedgers.from_persisted(data)
        self.starts = checkpoint.section(data, "starts", power.StartCounter.from_dict, self.starts)
        self.electrical = checkpoint.section(
            data, "electrical", power.ElectricalTracker.from_dict, self.electrical
        )
        if "predictor_scorer" in data:
            self.prediction.scorer = checkpoint.section(
                data,
                "predictor_scorer",
                lambda d: PredictorScorer.from_dict(d, day_of=local_day),
                self.predictor_scorer,
            )
        checkpoint.section(data, "model", self.prediction.restore, None)
        self.advisory.restore(data)
        # Per-head frozen hold references only; deliveries are never replayed.
        checkpoint.section(data, "actuation", self.actuator.restore, self.actuator)

    def _persist(self) -> dict:
        shutdowns = {
            zid: {
                name: zone.model.shutdowns[door].to_dict()
                for door, name in ((True, "open"), (False, "closed"))
                if zone.model.shutdowns[door].curves
            }
            for zid, zone in self.zones.items()
            if any(h.curves for h in zone.model.shutdowns.values())
        }
        return {
            **({"shutdowns": shutdowns} if shutdowns else {}),
            "settings": checkpoint.settings_dict(self.settings),
            "configured_settings": self._configured_settings.copy(),
            "fingerprints": self._fingerprints.copy(),
            "preset_before_manual": self._preset_before_manual,
            "prev_house_occupied": self._prev_house_occupied,
            "t_rm": self.t_rm,
            "baseline": self.baseline.to_dict(),
            "energy": self.energy.to_dict(),
            "daily": self.daily.to_dict(),
            "draws": self.draws.to_dict(),
            "outdoor_diurnal": self.outdoor_diurnal.to_dict(),
            "ambient": {
                "estimator": self.ambient.to_dict(),
                "aux": {key: b.to_dict() for key, b in self.aux_boundaries.items()},
                "diurnal_coverage": self.diurnal_coverage.to_dict(),
            },
            "sources": self.sources.to_dict(),
            "controller": self.controller_state.to_dict(),
            "zones": {zid: zone.to_dict() for zid, zone in self.zones.items()},
            "exchange": {
                zid: zone.intervals.exchange.to_dict()
                for zid, zone in self.zones.items()
                if zone.intervals.exchange.windows
            },
            **self.cop.to_persisted(),
            "starts": self.starts.to_dict(),
            "electrical": self.electrical.to_dict(),
            "predictor_scorer": self.predictor_scorer.to_dict(),
            "model": self.prediction.house.to_dict() if self.prediction.house else {},
            **self.advisory.to_persisted(),
            "actuation": self.actuator.to_dict(),
        }

    async def _async_save(self, _now=None) -> None:
        await self.store.async_save(self._persist())

    def request_save(self) -> None:
        self.store.async_delay_save(self._persist(), 60.0)

    def notify(self) -> None:
        async_dispatcher_send(self.hass, f"{SIGNAL_UPDATE}_{self.entry.entry_id}")

    # -- helpers ---------------------------------------------------------------

    def _local_hour(self) -> float:
        now = dt_util.now()
        return now.hour + now.minute / 60.0 + now.second / 3600.0

    def _outdoor_configured(self) -> bool:
        data = self.entry.data
        return bool(data.get(CONF_OUTDOOR_TEMP) or data.get(CONF_WEATHER))

    def _read_outdoor_probe(self, now_ts: float) -> source.Observation | None:
        """The configured outdoor sensor (usually the AC outdoor unit's own probe)."""
        probe_id = self.entry.data.get(CONF_OUTDOOR_TEMP)
        if not probe_id:
            return None
        return self.sources.admit(
            read_state(self.hass, probe_id, source.Quantity.TEMPERATURE, now_ts),
            source.POLICY_OUTDOOR_PROBE,
        )

    def _read_weather(
        self, now_ts: float
    ) -> tuple[source.Observation | None, source.Observation | None]:
        """Weather temperature and the humidity reported with it (one entity report)."""
        weather_id = self.entry.data.get(CONF_WEATHER)
        if not weather_id:
            return None, None
        temperature = read_attribute(
            self.hass,
            weather_id,
            "temperature",
            source.Quantity.TEMPERATURE,
            now_ts,
            unit_attribute="temperature_unit",
        )
        humidity = read_attribute(
            self.hass, weather_id, "humidity", source.Quantity.HUMIDITY, now_ts, unit="%"
        )
        return (
            self.sources.admit(temperature, source.POLICY_WEATHER),
            self.sources.admit(humidity, source.POLICY_WEATHER),
        )

    def _plant_activity(self) -> PlantActivity:
        """Outdoor-unit activity for the probe: reported directions + metered run state."""
        directions: set[str] = set()
        defrosting = False
        for zone in self.zones.values():
            for head in zone.heads:
                if not head.available:
                    continue
                defrosting |= head.reported_action == "defrosting"
                if (direction := conditioning_mode(head.operating_state)) is not None:
                    directions.add(direction)
        evidence = self.electrical.latest
        return PlantActivity(
            frozenset(directions), evidence.compressing, evidence.p_ac_w, defrosting
        )

    def _source_policies(self) -> dict[str, source.AgePolicy]:
        """Every configured non-meter source this runtime admits, with its age policy."""
        data = self.entry.data
        policies: dict[str, source.AgePolicy] = {}
        if probe_id := data.get(CONF_OUTDOOR_TEMP):
            policies[probe_id] = source.POLICY_OUTDOOR_PROBE
        if weather_id := data.get(CONF_WEATHER):
            for attribute in ("temperature", "humidity"):
                policies[attribute_source_id(weather_id, attribute)] = source.POLICY_WEATHER
        rooms = [(z.config.temp_sensor, z.config.humidity_sensor) for z in self.zones.values()]
        for sensor in [*(s for pair in rooms for s in pair), *self.aux_boundaries]:
            if sensor:
                policies[sensor] = source.POLICY_ROOM
        policies.update(dict.fromkeys(self._power_watch_entities(), source.POLICY_POWER))
        return policies

    def _restore_ambient(self, data: Mapping) -> None:
        """Ambient filter, probe-bias models and aux boundaries (each isolated)."""
        self.ambient = checkpoint.section(
            data, "estimator", AmbientEstimator.from_dict, self.ambient
        )
        self.diurnal_coverage = checkpoint.section(
            data, "diurnal_coverage", HourCoverage.from_dict, self.diurnal_coverage
        )
        aux = checkpoint.mapping(data.get("aux"))
        for key, boundary in self.aux_boundaries.items():
            self.aux_boundaries[key] = checkpoint.section(
                aux,
                key,
                lambda raw, b=boundary: AuxBoundary.from_dict(b.name, b.volume_m3, raw),
                boundary,
            )

    def _volume_readings(self) -> dict[str, tuple[float, float]]:
        """Zone_id -> (temperature, volume m3) for all zones with a reading."""
        readings: dict[str, tuple[float, float]] = {}
        for zone in self.zones.values():
            if zone.temp is None:
                continue
            readings[zone.config.zone_id] = (zone.temp, zone.config.total_volume_m3)
        return readings

    def _mixing_spaces(self, zone_id: str) -> list[MixingSpace]:
        """Unconditioned rooms in this zone's house mix, at the coupled model's links.

        Observed when fresh, else predicted with uncertainty: a room seen once
        never drops out of the mix, so the other rooms' weights never jump.
        Each link is the multiplier the coupled model integrates (1.0 until the
        link learner identifies a split), so control sees the boundary the
        forecasts use.
        """
        house = self.prediction.house
        return [
            MixingSpace(b.temp_c, b.volume_m3, house.aux_link(zone_id, b.name) if house else 1.0)
            for b in self.aux_estimates.values()
        ]

    def _standing_inflow_w(
        self, zone, solar_scale: float = 1.0, rain_sink_k_per_h: float = 0.0
    ) -> float | None:
        """Estimated heat inflow the zone must reject to hold temperature (W).

        The free-float side of sensible_power_w (dT/dt = 0, no AC term) at
        current conditions: what a parked/off zone gains per second. Used to
        judge whether learned residual output can carry a satisfied zone.
        """
        if zone.temp is None or self.t_out is None:
            return None
        local_hour = self._local_hour()
        t_house = self._house_other_temp(zone)
        # sensible_power_w returns heat *added by the AC*; with dtdt=0 its
        # negation is the standing inflow the AC must remove to hold temp.
        inflow = -zone.model.sensible_power_w(
            zone.temp,
            self.t_out,
            0.0,
            local_hour,
            zone.door_open,
            t_house,
            indoor_fans_on=zone.indoor_fans_on,
            outdoor_exhaust_on=zone.outdoor_exhaust_on,
            solar_scale=solar_scale,
            rain_sink_k_per_h=rain_sink_k_per_h,
        )
        return inflow * zone.config.n_rooms

    def _house_other_temp(self, zone: ZoneRuntime) -> float | None:
        """The boundary this zone's mixing acts on (standing load, mixing gain, diagnostics)."""
        if zone.temp is None:
            return None
        zid = zone.config.zone_id
        return house_other_temperature(
            zid, self._volume_readings(), self._mixing_spaces(zid), zone.temp
        )

    def _zone_temp(
        self, zone: ZoneRuntime, now_ts: float
    ) -> tuple[TempSource, RoomReading | None, bool]:
        """This tick's room reading and whether it is a new report.

        A usable dedicated sensor wins; otherwise each head's internal goes
        through its own phase-aware drift (no cross-state borrowing) and the
        fused proxy keeps its uncertainty (mirrors never shrink it).
        """
        cfg = zone.config
        if cfg.temp_sensor:
            obs = self.sources.admit(
                read_state(self.hass, cfg.temp_sensor, source.Quantity.TEMPERATURE, now_ts),
                source.POLICY_ROOM,
            )
            if obs.ok and obs.value is not None:
                reading = RoomReading(obs.value, ROOM_SENSOR_SIGMA_K, obs.observed_ts)
                return TempSource.EXTERNAL, reading, obs.new_report
        max_age = source.POLICY_HEAD.max_stale_s
        proxies = [
            reading
            for head in zone.heads
            if (drift := zone.drift.get(head.entity_id)) is not None
            and (reading := head_room_reading(head, drift, now_ts, max_age)) is not None
        ]
        fused = fuse_room_readings(proxies)
        if fused is None:
            return TempSource.NONE, None, False
        return TempSource.HEADS, fused, fused.observed_ts != zone.temp_observed_ts

    async def _async_refresh_forecast(self, now_ts: float) -> None:
        """Hourly rows keyed by their own times; a failed fetch keeps the last issue."""
        if now_ts - self._forecast_ts < FORECAST_INTERVAL.total_seconds():
            return
        self._forecast_ts = now_ts
        weather = self.entry.data.get(CONF_WEATHER)
        if not weather:
            return
        try:
            response = await self.hass.services.async_call(
                "weather",
                "get_forecasts",
                {"entity_id": weather, "type": "hourly"},
                blocking=True,
                return_response=True,
            )
        except Exception:
            _LOGGER.debug("Hourly forecast unavailable from %s", weather, exc_info=True)
            return
        payload = response.get(weather) if isinstance(response, dict) else None
        items = payload.get("forecast") if isinstance(payload, dict) else None
        state = self.hass.states.get(weather)
        attrs = state.attributes if state is not None else {}
        forecast = parse_forecast(
            items if isinstance(items, list) else [],
            fetched_ts=now_ts,
            temperature_unit=attrs.get("temperature_unit"),
            precipitation_unit=attrs.get("precipitation_unit"),
        )
        if forecast.rows:
            self.weather_forecast = forecast

    def _ambient_fallback(self, now_ts: float) -> Callable[[float], float]:
        """Ambient where no forecast row applies, at each time's local wall clock.

        The learned diurnal profile once every local hour carries recent
        trusted evidence; climatology until then.
        """
        learned = self.diurnal_coverage.complete(now_ts)

        def at(ts: float) -> float:
            local = dt_util.as_local(dt_util.utc_from_timestamp(ts))
            hour = local.hour + local.minute / 60.0 + local.second / 3600.0
            value = self.outdoor_diurnal.predict(hour) if learned else None
            return value if value is not None else comfort.climatology_temp(local.month, hour)

        return at

    @staticmethod
    def _horizon_times(now_ts: float) -> list[float]:
        return [now_ts + h * 3600.0 for h in range(FORECAST_HOURS)]

    def _effective_forecast(self, now_ts: float) -> list[float]:
        """Hourly ambient from now, anchored on the live estimate.

        Shaped by the forecast (moved from the weather frame into ambient) at
        each row's own time; uncovered hours follow the learned diurnal or
        climatology. No equipment-driven trend and no extra rain term: the
        forecast temperature already reflects rain.
        """
        if self.t_out is None:
            return []
        return ambient_path(
            now_ts,
            self._horizon_times(now_ts),
            self.t_out,
            self.weather_forecast,
            self.ambient.weather_offset_k,
            self._ambient_fallback(now_ts),
        )

    def _forecast_q_hours(self, now_ts: float) -> tuple[list[float], list[float]]:
        """Hourly solar scale and rain sink, aligned by timestamp with the ambient path."""
        forecast = self.weather_forecast
        if forecast is not None and not forecast.usable(now_ts):
            forecast = None
        scales: list[float] = []
        sinks: list[float] = []
        for ts in self._horizon_times(now_ts):
            row = forecast.row_at(ts) if forecast is not None else None
            cloud = forecast.cloud_at(ts) if forecast is not None else None
            if row is None:
                scales.append(clearness_index(cloud, None))
                sinks.append(rain_sink_k_per_h(None, None))
                continue
            scales.append(clearness_index(cloud, row.condition))
            sinks.append(rain_sink_k_per_h(row.precipitation_mm, row.precipitation_pct))
        return scales, sinks

    # -- main loop --------------------------------------------------------------

    async def _async_tick(self, _now=None) -> None:
        if self._closed:
            return
        await self._async_refresh_forecast(time.time())
        async with self._control_lock:
            if self._closed:
                return
            self._interrupt.clear()
            now_ts = time.time()
            local_hour = self._local_hour()
            self.sample_id += 1
            self._step_s = min(90.0, max(0.0, now_ts - (self._last_sample_ts or now_ts)))
            self._last_sample_ts = now_ts
            with self.operations.measure("sampling"):
                self._sample_head_states(now_ts)
                self._sample_power(now_ts, local_hour)
                self._tick_electrical = self.electrical.latest
                # Confirmed all-off minutes count as 0 W even without a meter sample.
                self.draw.observe(
                    now_ts,
                    self.controller_state.mode,
                    0.0 if self._all_off_since is not None else self._tick_electrical.p_ac_w,
                )
                counter_wh = self._sample_energy()
                self._sample_house(now_ts, local_hour)
                self._sample_zone_environment(now_ts, local_hour)
                self._process_power_events(now_ts)
                self.prediction.score(self, now_ts)
                await self._async_refresh_mixing(now_ts)
                self._update_estimators(now_ts, local_hour)
                await self._async_refresh_shutdowns(now_ts)
                self._finalize_demand(now_ts)
            await self.advisory.observe(self, now_ts, local_hour)
            await self._async_infer(now_ts, local_hour)
            if self._closed:
                return
            decision = await self._async_control_locked(now_ts, local_hour, sample=True)
            self.prediction.register(self, now_ts)
            if decision is not None:
                self._record_comfort(decision, now_ts, counter_wh)
                await self.advisory.review(self, decision, now_ts)
        self.notify()

    async def _bounded_job(self, name, job, *args):
        """Urgent work wakes the lock holder. A discarded worker owns no live state."""
        with self.operations.measure(name):
            future = self.hass.async_add_executor_job(job, *args)
            interrupted = asyncio.create_task(self._interrupt.wait())
            try:
                done, _ = await asyncio.wait(
                    (future, interrupted), timeout=2.5, return_when=asyncio.FIRST_COMPLETED
                )
                if future in done:
                    return future.result()
                self.prediction.status["rollback_reason"] = (
                    "superseded" if interrupted in done else name + "_timeout"
                )
            except Exception:
                _LOGGER.exception("Discarding failed %s", name)
                self.prediction.status["rollback_reason"] = name + "_failed"
            finally:
                interrupted.cancel()
                future.cancel()
        return None

    async def _async_refresh_mixing(self, now_ts: float) -> None:
        """Review completed exchange intervals before learning this sample.

        Cache only for the same observations and door-specific quiet reference.
        A discarded executor result cannot keep an old proposal in use.
        """
        for zone in self.zones.values():
            windows = zone.intervals.exchange.windows
            if not windows:
                zone.mixing = zone.mixing_key = None
                continue
            door = zone.door_open
            theta = zone.model.passive_parameters(door)
            recent = tuple(w for w in windows if 0 <= now_ts - w.end_ts <= STALE_S)
            key = (door, theta, recent, windows[-1].end_ts)
            if zone.mixing_key == key:
                continue
            zone.mixing = zone.mixing_key = None
            if self._interrupt.is_set():
                continue
            job = partial(
                derive_mixing, tuple(windows), door_open=door, now=now_ts, prior_theta=theta
            )
            estimate = await self._bounded_job("mixing", job)
            if estimate is not None:
                zone.mixing, zone.mixing_key = estimate, key

    async def _async_refresh_shutdowns(self, now_ts: float) -> None:
        """Only immutable inputs reach the executor. Retry interrupted fits next tick."""
        for zone in self.zones.values():
            for door, history in zone.model.shutdowns.items():
                if history.refresh(now_ts) and not self._interrupt.is_set():
                    history.result = await self._bounded_job(
                        "shutdown_fit",
                        estimate_shutdowns,
                        history.curves,
                        zone.model.fits[door].prior_mean,
                    )
            door = zone.door_open
            zone.learning.review(now_ts, zone.model.fits[door], zone.model.shutdowns[door])

    async def _async_infer(self, now_ts, local_hour):
        for zone in self.zones.values():
            zone.pred_60m, zone.free_float = None, ()
        self.prediction.status = {}
        try:
            inputs = self.prediction.inputs(self, now_ts, local_hour)
            if inputs is None:
                return
            outcome = await self._bounded_job("inference", infer, self.prediction.house, *inputs)
            if outcome:
                self.prediction.accept(self, *outcome)
        except (ValueError, ArithmeticError):
            self.prediction.latest = None
            self.prediction.status["reason"] = "invalid_inputs"
            _LOGGER.exception("Rejected predictive inputs")

    def electrical_at(self, now_ts: float) -> power.ElectricalEvidence:
        """Keep learners on the same sample across awaits and meter callbacks."""
        latest = self.electrical.latest
        if latest.ts == now_ts:
            return latest
        tick = self._tick_electrical
        return tick if tick and tick.ts == now_ts else power.ElectricalEvidence(now_ts)

    def _sample_power(self, now_ts: float, local_hour: float) -> None:
        """Meter acquisition → one qualified, debounced electrical record. React-safe.

        ``p_grid`` / ``p_load`` / ``p_ac`` stay best-effort (stale readings,
        cross-slot median baseline) for display and conservative shedding.
        Plant, park, starts and COP read only ``self.electrical.latest``.
        """
        data = self.entry.data
        grid_id = data.get(CONF_GRID_POWER)
        battery_id = data.get(CONF_BATTERY_POWER)
        activities = self._head_activities(now_ts)
        sample = power.PowerSample(
            ts=now_ts,
            grid=(
                self._power_observation(grid_id, now_ts)
                if grid_id
                else source.absent("grid", source.Quantity.POWER, now_ts)
            ),
            battery=self._power_observation(battery_id, now_ts) if battery_id else None,
            battery_positive_discharging=bool(data.get(CONF_BATTERY_POSITIVE_DISCHARGING, True)),
            known=tuple(self._power_observation(e, now_ts) for e in self._known_load_entities()),
            baseline_w=self.baseline.value(local_hour, fallback=False),
            floor_w=self._compression_floor_w(activities),
            conditioning=any(a.conditioning for a in activities),
            head_modes=tuple(
                (h.selected_mode, h.reported_action) if h.available else (None, None)
                for zone in self.zones.values()
                for h in zone.heads
            ),
        )
        self._power_sample = sample
        evidence = self.electrical.observe(sample)
        self.starts.record(evidence, cop.activity_state(activities))
        self.p_grid = sample.grid.value
        self.p_discharge = sample.discharge_w or 0.0
        self.p_load = None if sample.load_w is None else max(0.0, sample.load_w)
        if self.p_grid is not None:
            self.p_grid_series.append(now_ts, self.p_grid)
        if evidence.load_w is not None:
            self.p_load_series.append(now_ts, evidence.load_w)
        self.p_ac = (
            None
            if self.p_load is None
            else power.estimate_ac_power(self.p_load, self.baseline.value(local_hour))
        )

    def _power_observation(self, entity_id: str, now_ts: float) -> source.Observation:
        """A power reading, STALE once older than the meter's learned report cadence."""
        return self.sources.admit(
            read_state(self.hass, entity_id, source.Quantity.POWER, now_ts),
            source.POLICY_POWER,
        )

    def _energy_reading_wh(self, entity_id: str) -> float | None:
        """A consumption counter in Wh (unit-normalized). Never a 60 s wattage."""
        return read_state(self.hass, entity_id, source.Quantity.ENERGY, time.time()).value

    def _sample_energy(self) -> float | None:
        """Return the merged counter only for complete, settled readings."""
        raw = self.entry.data.get(CONF_CONSUMPTION) or []
        entities = [raw] if isinstance(raw, str) else list(raw)
        if not entities:
            return None
        readings = {eid: self._energy_reading_wh(eid) for eid in entities}
        self.energy.update(readings)
        if self.energy.unresolved_reset or any(v is None or v < 0 for v in readings.values()):
            return None
        return self.energy.house_wh

    def _record_comfort(self, decision: Decision, now: float, counter_wh: float | None) -> None:
        local = dt_util.as_local(dt_util.utc_from_timestamp(now))
        rooms = {
            zid: (zone.temp, band)
            for zid, band in decision.diag.get("base_bands", {}).items()
            if (zone := self.zones[zid]).temp_trusted and zone.temp is not None
        }
        watts = None if self.entry.data.get(CONF_CONSUMPTION) else self.electrical_at(now).p_ac_w
        self.daily.observe(
            daily.Sample(now, rooms, counter_wh),
            dt_util.start_of_local_day(local).timestamp(),
            local.date(),
            estimated_w=watts,
        )

    def daily_attributes(self) -> dict:
        return {
            **self.daily.attributes(),
            "energy_source": "counter" if self.entry.data.get(CONF_CONSUMPTION) else "estimate",
        }

    def _head_activities(self, now_ts: float) -> list[power.HeadActivity]:
        """This sample's head activity per zone, shared by evidence, starts and COP."""
        return [
            power.HeadActivity(
                zone_id=zid,
                n_heads=zone.config.n_rooms,
                action=zone.head_state,
                off_for_s=None if zone.all_off_since is None else now_ts - zone.all_off_since,
                depth_k=self._zone_head_depth_k(zid),
                parked=self.controller_state.zone(zid).parked_since is not None,
            )
            for zid, zone in self.zones.items()
        ]

    def _sample_house(self, now_ts: float, local_hour: float) -> None:
        """Tick-only, after power sampling: outdoor ambient, t_rm, diurnal, presence."""
        data = self.entry.data
        self._sample_ambient(now_ts, local_hour)
        rooms = []
        for zone in self.zones.values():
            sensor = zone.config.presence_sensor
            if not sensor:
                zone.occupied = None
                continue
            raw = presence_state(self.hass, sensor)
            zone.occupied = zone.occupancy.update(raw, now_ts)
            rooms.append(zone.occupancy)
        result = house_presence(presence_state(self.hass, data.get(CONF_PRESENCE)), rooms)
        self.presence_source = result.source
        occupied = result.occupied
        if (
            self.settings.presence_adaptation
            and self._prev_house_occupied is False
            and occupied is True
        ):
            self.reset_track_deltas()
        self._prev_house_occupied = occupied
        self.house_occupied = occupied

    def _sample_ambient(self, now_ts: float, local_hour: float) -> None:
        """One filtered ambient from the probe, weather and a time-aligned prior.

        Equipment transitions move the probe-bias state, never ambient. The
        running mean and learned diurnal shape take only trusted new evidence.
        """
        probe = self._read_outdoor_probe(now_ts)
        self.weather_temperature, self.weather_humidity = self._read_weather(now_ts)
        month = dt_util.now().month
        prior = forecast_prior(
            self.weather_forecast, now_ts, comfort.climatology_temp(month, local_hour)
        )
        estimate = self.ambient.update(
            now_ts,
            probe=probe,
            weather=self.weather_temperature,
            activity=self._plant_activity(),
            prior=prior,
        )
        self.ambient_estimate = estimate
        self.ambient_trusted = estimate.trusted
        self.t_out = estimate.value_c
        self.outdoor_source = estimate.source.value
        # Virgin installs (no outdoor entity) may run on climatology; a configured
        # source without trusted evidence is synthetic for discretionary actuation.
        self._t_out_synthetic = self._outdoor_configured() and not estimate.trusted
        if self.t_rm is None:
            # Seed from climatology rather than one instantaneous reading.
            self.t_rm = comfort.climatology_mean(month)
        if estimate.trusted and estimate.new_evidence:
            if self._t_rm_ts is not None:
                step_s = min(max(now_ts - self._t_rm_ts, 0.0), RUNNING_MEAN_MAX_STEP_S)
                self.t_rm = comfort.update_running_mean(
                    self.t_rm, estimate.value_c, step_s / 3600.0
                )
            self._t_rm_ts = now_ts
            self.outdoor_diurnal.update(local_hour, estimate.value_c)
            self.diurnal_coverage.mark(local_hour, now_ts)

    def _sample_head_states(self, now_ts: float) -> None:
        """Cheap head-state scan + draw-event stamps. Every event path and tick.

        Each head report also advances its delivery (confirmation, timeout).
        """
        all_off = bool(self.zones)
        for zone in self.zones.values():
            cfg = zone.config
            zone.heads = tuple(
                self.actuator.observe(head, self.hass.states.get(head), now_ts)
                for head in cfg.heads
            )
            states = [obs.operating_state for obs in zone.heads]
            priority = [STATE_COOLING, STATE_HEATING, STATE_FAN_ONLY, STATE_STANDBY]
            new_state = next((p for p in priority if p in states), STATE_STANDBY)
            if new_state != zone.head_state:
                if (new_state in (STATE_COOLING, STATE_HEATING)) != zone.is_on:
                    edge_state = zone.head_state if zone.is_on else new_state
                    mode = conditioning_mode(edge_state) or MODE_COOL
                    self._event_seq += 1
                    eid = self._event_seq
                    self._pending_events.append(
                        {"ts": now_ts, "zone": cfg.zone_id, "mode": mode, "event_id": eid}
                    )
                    self._all_events.append((now_ts, cfg.zone_id, eid))
                zone.head_state = new_state
                zone.head_state_since = now_ts
            # Standby also covers missing heads and idle holds. Neither
            # establishes the all-off period required for baseline learning.
            if (
                zone_activity(zone.heads, at_ts=now_ts, max_age_s=source.POLICY_HEAD.max_stale_s)
                is not ZoneActivity.OFF
            ):
                zone.all_off_since = None
                all_off = False
            elif zone.all_off_since is None:
                zone.all_off_since = now_ts
        if not all_off:
            self._all_off_since = None
        elif self._all_off_since is None:
            self._all_off_since = now_ts

    def _sample_zone_environment(self, now_ts: float, local_hour: float) -> None:
        """Tick-only: temps, series, doors/fans, drift, aux, baseline learn."""
        for zone in self.zones.values():
            cfg = zone.config
            for head in zone.heads:
                drift = zone.drift.get(head.entity_id)
                if drift is not None and head.available:
                    drift.observe_state(head.operating_state, head.state_since)
            self._sample_zone_temp(zone, now_ts)
            self._sample_zone_humidity(zone, now_ts)
            # Unknown door (no sensor, or it is unavailable): assume open so
            # k_mix / house coupling is the default regime.
            door = self.hass.states.get(cfg.door_sensor) if cfg.door_sensor else None
            zone.door_open = door is None or door.state != STATE_OFF
            zone.indoor_fans_on = fan_entities_on(self.hass, cfg.indoor_fan_entities)
            zone.outdoor_exhaust_on = fan_entities_on(self.hass, cfg.outdoor_exhaust_fan_entities)

            internals = [
                h.internal_c for h in zone.heads if h.available and h.internal_c is not None
            ]
            zone.head_internal_temp = sum(internals) / len(internals) if internals else None

            self._train_drift(zone)

        self._sample_aux_boundaries(now_ts)

        self._learn_baseline(now_ts, local_hour)

    def _learn_baseline(self, now_ts: float, local_hour: float) -> None:
        """Learn from the signed meter balance, independently of the old baseline."""
        sample = self._power_sample
        if sample is None or sample.ts != now_ts or self._all_off_since is None:
            return
        report = sample.grid.observed_ts
        if report is None or report - self._all_off_since < BASELINE_OFF_S:
            return
        # Don't seed a new half hour with the previous slot's reading.
        slot_age_s = (local_hour % 0.5) * 3600
        if not 0 <= now_ts - report <= min(power.MAX_SAMPLE_GAP_S, slot_age_s):
            return
        evidence = self.electrical_at(now_ts)
        if evidence.load_w is None or evidence.compressing is True:
            return
        # Reject a negative balance instead of teaching the clamped display zero.
        if (load := sample.load_w) is not None:
            self.baseline.update(local_hour, load, report_ts=report)

    def _sample_zone_temp(self, zone: ZoneRuntime, now_ts: float) -> None:
        """Room temperature with provenance; a source switch flushes derivative history."""
        kind, reading, new_report = self._zone_temp(zone, now_ts)
        if zone.temp_continuity.observe(kind, now_ts, new_report):
            # No mean, derivative or humidity pairing may straddle a switch.
            zone.temp_series.clear()
            zone.w_series.clear()
        zone.temp_source = kind
        if reading is None:
            zone.temp = zone.temp_sigma_k = zone.temp_observed_ts = None
            zone.temp_trusted = False
            zone.evidence.missing()
            return
        zone.evidence.observe(
            kind.value,
            reading.observed_ts,
            reading.value_c,
            reading.sigma_k,
            now_ts,
            new_report=new_report,
        )
        zone.temp = reading.value_c
        zone.temp_sigma_k = reading.sigma_k
        if new_report:
            ts = reading.observed_ts if reading.observed_ts is not None else now_ts
            zone.temp_series.append(ts, reading.value_c)
            zone.temp_observed_ts = reading.observed_ts
        zone.temp_trusted = reading.sigma_k <= TRUST_SIGMA_K and zone.temp_continuity.settled(
            now_ts, TEMP_SETTLE_S, TEMP_SETTLE_REPORTS
        )

    def _sample_zone_humidity(self, zone: ZoneRuntime, now_ts: float) -> None:
        """Room RH; its humidity ratio pairs with the room sensor's own temperature."""
        sensor = zone.config.humidity_sensor
        if not sensor:
            zone.rh = None
            return
        obs = self.sources.admit(
            read_state(self.hass, sensor, source.Quantity.HUMIDITY, now_ts), source.POLICY_ROOM
        )
        zone.rh = obs.value if obs.ok else None
        if zone.rh is None or not obs.new_report or zone.temp_source is not TempSource.EXTERNAL:
            return
        ts = obs.observed_ts if obs.observed_ts is not None else now_ts
        temp = zone.temp_series.value_at(ts, max_age_s=source.POLICY_ROOM.max_stale_s)
        if temp is not None:
            zone.w_series.append(ts, psychro.humidity_ratio(temp, zone.rh))

    def _train_drift(self, zone: ZoneRuntime) -> None:
        """Pair each head report with the room sensor's value at that report time."""
        if zone.temp_source is not TempSource.EXTERNAL or not zone.temp_trusted:
            return
        max_age = source.POLICY_ROOM.max_stale_s
        for head in zone.heads:
            drift = zone.drift.get(head.entity_id)
            if drift is None or not head.available or head.internal_c is None:
                continue
            reference = zone.temp_series.value_at(head.observed_ts, max_age_s=max_age)
            if reference is not None:
                drift.update(head.operating_state, head.internal_c, reference, head.observed_ts)

    def _sample_aux_boundaries(self, now_ts: float) -> None:
        """Unconditioned rooms: observed when fresh, else predicted against the house."""
        readings = list(self._volume_readings().values())
        volume = sum(v for _, v in readings)
        house = sum(t * v for t, v in readings) / volume if volume > 0 else None
        for sensor, boundary in self.aux_boundaries.items():
            obs = self.sources.admit(
                read_state(self.hass, sensor, source.Quantity.TEMPERATURE, now_ts),
                source.POLICY_ROOM,
            )
            estimate = boundary.update(obs, house, self.ambient_estimate, now_ts)
            if estimate is None:
                self.aux_estimates.pop(sensor, None)
            else:
                self.aux_estimates[sensor] = estimate

    def _process_power_events(self, now_ts: float) -> None:
        remaining: list[dict] = []
        for event in self._pending_events:
            age = now_ts - event["ts"]
            if age < EVENT_SETTLE_S:
                remaining.append(event)
                continue
            eid = event.get("event_id")
            # Reject events with a neighbour within EVENT_SETTLE_S (by id).
            isolated = all(
                other_id == eid or abs(other_ts - event["ts"]) > EVENT_SETTLE_S
                for other_ts, _zid, other_id in self._all_events
            )
            if isolated:
                pre = self.p_load_series.window(event["ts"] - 240.0, event["ts"] - 15.0)
                post = self.p_load_series.window(event["ts"] + 60.0, event["ts"] + 240.0)
                delta = power.measure_step(pre, post)
                if delta is not None:
                    self.draws.add_event(event["zone"], event["mode"], delta)
        self._pending_events = remaining
        self._all_events = [
            (ts, zid, eid) for ts, zid, eid in self._all_events if now_ts - ts < 2 * EVENT_SETTLE_S
        ]

    def _compression_floor_w(self, activities: list[power.HeadActivity]) -> float:
        """Fan floor for every drawing head (running, fan-only and parked)."""
        return park.fan_floor_w(
            max(1, power.drawing_heads(activities)),
            per_head_w=self.settings.fan_floor_per_head_w,
        )

    def _update_estimators(self, now_ts: float, local_hour: float) -> None:
        """Power allocation, zone fits, park learners, then the aligned house COP."""
        # Evidence and starts were refreshed by _sample_power on this tick.
        p_ac_w = self.electrical_at(now_ts).p_ac_w
        self._allocate_power(p_ac_w)
        scales, sinks = self._forecast_q_hours(now_ts)
        solar_scale = scales[0] if scales else 1.0
        rain_sink = sinks[0] if sinks else 0.0
        for zone in self.zones.values():
            self._update_zone_estimators(
                zone, now_ts, local_hour, solar_scale=solar_scale, rain_sink_k_per_h=rain_sink
            )
        # Park duty/extraction on the 60 s tick, not gated behind the 5 min fit.
        self._update_park_learners(now_ts)
        self._update_house_cop(now_ts, p_ac_w)

    def _allocate_power(self, p_ac_w: float | None) -> None:
        """Split this sample's qualified AC power over running zones (0 when unknown)."""
        active = [z for z in self.zones.values() if z.is_on]
        shares: dict[str, float] = {}
        if p_ac_w is not None and active:
            mode = _draw_mode(*active)
            center = comfort.band_center(self.settings, self.t_rm)
            shares = power.allocate_power(
                p_ac_w,
                [
                    (
                        z.config.zone_id,
                        self.draws.draw_w(z.config.zone_id, mode) or 500.0,
                        abs((z.temp or 0.0) - center),
                    )
                    for z in active
                ],
            )
        for zid, zone in self.zones.items():
            zone.allocated_w = shares.get(zid, 0.0)

    def _update_house_cop(self, now_ts: float, p_ac_w: float | None) -> None:
        """Extend the aligned COP window; file it into the ledgers when it closes."""
        activities = self._head_activities(now_ts)
        context = cop.window_context(
            self.controller_state.mode,
            activities,
            manual=self.manual_control,
            shed=bool(self.controller_state.shed),
        )
        labels = cop.WindowLabels()
        if isinstance(context, cop.WindowContext):
            measured = self.t_out if self.ambient_trusted else None
            labels = cop.window_labels(
                context.mode, activities, power.outdoor_band(measured), manual=self.manual_control
            )
        # The accumulator ignores an observation it has already seen.
        intervals = [
            cop.ThermalInterval.from_delivery(zid, zone.delivery, zone.config.n_rooms)
            for zid, zone in self.zones.items()
            if zone.delivery is not None
        ]
        window = self.cop_window.observe(now_ts, context, labels, p_ac_w, intervals)
        if window is not None:
            self.cop.file(window)

    def _zone_head_depth_k(self, zid: str) -> float | None:
        """Live signed head depth, else the remembered chase floor."""
        room = self.controller_state.zone(zid)
        if room.setting is not None:
            return room.setting.depth_k
        return None if room.track_delta is None else -room.track_delta

    def _update_zone_estimators(
        self,
        zone: ZoneRuntime,
        now_ts: float,
        local_hour: float,
        *,
        solar_scale: float = 1.0,
        rain_sink_k_per_h: float = 0.0,
    ) -> None:
        """One synchronized thermal tick; learn from the interval it closes, if any.

        Raw settled intervals validate the fit. Corrected intervals inform
        proposals only. Delivery is sign-checked against the selected direction
        before any magnitude is published (``zone.delivery``, ``sensible_w``).
        """
        tick = self._thermal_tick(zone, now_ts, local_hour, solar_scale, rain_sink_k_per_h)
        zone.intervals.learned_settle_s = self.prediction.settle_s(zone.config.zone_id)
        result = zone.intervals.add(tick)
        if result.trajectory:
            zone.model.shutdowns[result.trajectory[0].door_open].observe(result.trajectory)
        if not result.passive_observable:
            zone.model.forget_q_transient(result.elapsed_h)
        if result.discarded is not None:
            # A normal transition cuts off a partial interval. Discontinuities
            # within the observation stream also censor the enclosing episode.
            if result.discarded != "segment_change":
                zone.model.interrupt_delivery()
            zone.delivery = None
            zone.sensible_w = zone.latent_w = 0.0
            zone.sensible_start_ts = zone.sensible_ts = None
        estimate = zone.mixing
        prior = estimate.k_mix_h if estimate and estimate.supplies_prior(now_ts) else None
        updates = [
            zone.model.observe_settling(sample, mixing_prior=prior) for sample in result.settling
        ]
        observation = None
        if result.closed is not None:
            observation = zone.model.observe(
                result.closed, n_rooms=zone.config.n_rooms, mixing_prior=prior
            )
            if observation.passive is not None:
                updates.append(observation.passive)
        zone.learning.observe(
            tick,
            result,
            self.electrical_at(now_ts),
            zone.model.fits[tick.door_open],
            updates,
            joint=zone.model.shutdowns[tick.door_open],
        )
        if observation is None:
            return
        delivery = observation.delivery
        if delivery is None:
            if tick.activity is ZoneActivity.OFF:
                # Selected off: this zone's own AC delivered nothing.
                zone.sensible_w = zone.latent_w = 0.0
                zone.sensible_start_ts = None
                zone.sensible_ts = now_ts
            return
        zone.delivery = delivery
        if not delivery.usable or delivery.sensible_w is None:
            zone.sensible_w = zone.latent_w = 0.0
            zone.sensible_start_ts = zone.sensible_ts = None
            return
        zone.sensible_w = delivery.sensible_w
        zone.latent_w = delivery.latent_w or 0.0  # undefended latent is published as none
        zone.sensible_start_ts = result.closed.start_ts
        zone.sensible_ts = result.closed.end_ts
        parked = self.controller_state.zone(zone.config.zone_id).parked_since is not None
        if observation.outcome.kind is IntervalKind.DELIVERY and not parked:
            zone.last_on_sensible_w = delivery.sensible_w

    def _thermal_tick(
        self,
        zone: ZoneRuntime,
        now_ts: float,
        local_hour: float,
        solar_scale: float,
        rain_sink_k_per_h: float,
    ) -> ThermalTick:
        """This tick's synchronized inputs for one zone's interval builder.

        The plant is quiet only when every head in the house is available and
        selected off and no compression is evidenced; unknown is never off.
        """
        zid = zone.config.zone_id
        activities = {
            key: zone_activity(z.heads, at_ts=now_ts, max_age_s=source.POLICY_HEAD.max_stale_s)
            for key, z in self.zones.items()
        }
        unverified = tuple(
            key
            for key, a in activities.items()
            if a in (ZoneActivity.UNKNOWN, ZoneActivity.CONFLICT)
        )
        activity = activities.pop(zid)
        non_off = {k: a for k, a in activities.items() if a is not ZoneActivity.OFF}
        sole_active = not non_off
        evidence = self.electrical_at(now_ts)
        compression_active = evidence.thermal_compression
        plant_quiet = sole_active and activity is ZoneActivity.OFF and compression_active is False
        readings = {
            other_id: (other.temp, other.config.total_volume_m3)
            for other_id, other in self.zones.items()
            if other_id != zid and other.temp is not None and other.temp_trusted
        }
        aux = {
            key: boundary
            for key, boundary in self.aux_estimates.items()
            if boundary.observed and not boundary.disturbed
        }
        return ThermalTick(
            ts=now_ts,
            local_hour=local_hour,
            t_in=zone.temp,
            temp_source=zone.temp_source.value,
            temp_trusted=zone.temp_trusted and zone.temp_observed_ts is not None,
            temp_observed_ts=zone.temp_observed_ts,
            t_out=self.t_out,
            ambient_trusted=self.ambient_trusted,
            activity=activity,
            plant_quiet=plant_quiet,
            compression_active=compression_active,
            sole_active=sole_active,
            # Learning stays on the passive fit's own volume convention (links at
            # 1): the coupled model's link learner corrects on top of that fit.
            t_house=house_other_temperature(
                zid, readings, [MixingSpace(item.temp_c, item.volume_m3) for item in aux.values()]
            ),
            house_key=",".join(
                sorted(
                    [f"zone:{other}:{self.zones[other].temp_source.value}" for other in readings]
                    + [f"aux:{key}" for key in aux]
                )
            ),
            door_open=zone.door_open,
            indoor_fans_on=zone.indoor_fans_on,
            outdoor_exhaust_on=zone.outdoor_exhaust_on,
            solar_scale=solar_scale,
            rain_sink_k_per_h=rain_sink_k_per_h,
            w_in=zone.w_series.value_at(now_ts, max_age_s=source.POLICY_ROOM.max_stale_s),
            w_out=self._outdoor_humidity_ratio(),
            p_ac_w=evidence.p_ac_w,
            phase_held=evidence.phase_held,
            unverified_zones=unverified,
            sibling=self._sibling_reading(zone, non_off, evidence)
            if activity is ZoneActivity.OFF
            else None,
        )

    def _sibling_reading(
        self,
        zone: ZoneRuntime,
        non_off: dict[str, ZoneActivity],
        evidence: power.ElectricalEvidence,
    ) -> SiblingReading | None:
        """Pair one identifiable conditioning zone with a dedicated room sensor."""
        if len(non_off) != 1 or not evidence.thermal_compression:
            return None
        if not (evidence.settled_above or evidence.phase_held):
            return None
        zid, activity = next(iter(non_off.items()))
        peer = self.zones[zid]
        if not peer.config.temp_sensor or peer.config.temp_sensor == zone.config.temp_sensor:
            return None
        if not activity.reported_active or peer.temp_source is not TempSource.EXTERNAL:
            return None
        if not peer.temp_trusted or peer.temp is None or peer.temp_observed_ts is None:
            return None
        if peer.indoor_fans_on or peer.outdoor_exhaust_on:
            return None
        return SiblingReading(
            zid, activity.direction, peer.door_open, peer.temp, peer.temp_observed_ts
        )

    def _update_park_learners(self, now_ts: float) -> None:
        """Feed held-zone learners once per control tick from the shared evidence.

        Evidence files under the elected direction's estimator; a direction
        change reseeds the controller's working depth from that estimator.
        Only a positive depth the heads confirmed, held unchanged long enough,
        is attributable: a pending, rejected or just-stepped hold teaches
        nothing. A solo hold is judged by the settled side of the one
        compression debounce (duty on every genuine 60 s sample); thermal
        extraction needs a fresh fit whose whole interval ran at this depth,
        and each interval is attributed once.
        """
        if self.manual_control:
            return  # not commanding: user setpoints are not park evidence
        for zone in self.zones.values():
            zone.parks.expire_idle(now_ts)
        st = self.controller_state
        if st.mode in (MODE_COOL, MODE_HEAT):
            for zid, zone in self.zones.items():
                if zone.parks.select(st.mode):
                    st.zone(zid).park_preferred = zone.park.preferred_margin_k
        settled = self.electrical_at(now_ts).settled_above
        holding = {
            zid for zid, z in self.zones.items() if z.is_on or st.zone(zid).parked_since is not None
        }
        for zid, zone in self.zones.items():
            applied = self._applied_hold(zid)
            if applied is None:
                zone.park_sample = (
                    "no_confirmed_hold" if st.zone(zid).park_margin is not None else "none"
                )
                continue
            margin, since = applied
            if now_ts - since < PARK_OBS_DELAY_S:
                zone.park_sample = "settling"
                continue
            mode = zone.parks.active_mode
            if conditioning_mode(zone.head_state) not in (None, mode):
                zone.park_sample = "other_direction"
                continue  # the head runs the other direction: not this ledger's evidence
            fresh = (
                zone.sensible_ts is not None
                and zone.sensible_start_ts is not None
                and zone.sensible_start_ts >= since
                and 0 <= now_ts - zone.sensible_ts <= FIT_STEP_S
                and (
                    zone.park_sensible_used_ts is None
                    or zone.sensible_ts > zone.park_sensible_used_ts
                )
            )
            observation = park.park_observation(
                solo=not (holding - {zid}),
                settled_compressing=settled,
                extraction_w=park.extraction_w(zone.sensible_w, mode) if fresh else None,
                interval_compressing=(
                    self.electrical.interval_compression(zone.sensible_start_ts, zone.sensible_ts)
                    if fresh
                    else None
                ),
            )
            if observation is None:
                zone.park_sample = "no_attributable_evidence"
                continue
            if observation.extraction_w is not None and fresh:
                zone.park_sensible_used_ts = zone.sensible_ts
            zone.park.observe(observation, margin, now_ts)
            zone.park_sample = "duty_only" if observation.extraction_w is None else "accepted"

    def _applied_hold(self, zid: str) -> tuple[float, float] | None:
        """Positive depth this zone's heads hold, and since when it was applied.

        The clock is the later of the controller's issued change and the
        heads' confirmation; any head still pending, rejected or mismatched
        (or a hold with no delivery record) makes the depth unattributable.
        """
        st = self.controller_state
        margin = st.zone(zid).park_margin
        if margin is None or margin <= 0.0:
            return None
        since = st.zone(zid).depth_changed_ts
        if since is None:
            since = st.zone(zid).parked_since
        if since is None:
            return None
        actuator = getattr(self, "actuator", None)
        if actuator is not None:
            confirmed = actuator.confirmed_since(zid, margin)
            if confirmed is None:
                return None
            since = max(since, confirmed)
        return float(margin), float(since)

    def _outdoor_humidity_ratio(self) -> float | None:
        """Outdoor humidity ratio: weather RH with the weather's *own* temperature.

        Never the AC-biased probe or filtered ambient (a different report);
        a stale or unavailable weather report gives None.
        """
        temp, rh = self.weather_temperature, self.weather_humidity
        if temp is None or rh is None or temp.value is None or rh.value is None:
            return None
        if not (temp.ok and rh.ok):
            return None
        return psychro.humidity_ratio(temp.value, rh.value)

    # -- control -----------------------------------------------------------------

    def _build_snapshot(self, now_ts: float, local_hour: float) -> HouseSnapshot:
        zone_snaps: list[ZoneSnapshot] = []
        forecast = self._effective_forecast(now_ts)
        solar_scale, rain_sink = self._forecast_q_hours(now_ts)
        inflows = {}
        for zid, zone in self.zones.items():
            t_house = self._house_other_temp(zone)
            inflow = self._standing_inflow_w(zone, solar_scale[0], rain_sink[0])
            if inflow is not None:
                inflows[zid] = inflow
            mixing_gain_w = None
            mixing_coupling = None
            if zone.temp is not None and t_house is not None:
                mixing_coupling = zone.model.ua_mix_scaled_w_per_k(
                    zone.door_open,
                    indoor_fans_on=zone.indoor_fans_on,
                    outdoor_exhaust_on=zone.outdoor_exhaust_on,
                )
                mixing_gain_w = mixing_coupling * (t_house - zone.temp)
            zone_snaps.append(
                ZoneSnapshot(
                    zone_id=zone.config.zone_id,
                    name=zone.config.name,
                    n_rooms=zone.config.n_rooms,
                    temp=self._control_temp(zone),
                    evidence=zone.evidence.view() if zone.temp is not None else None,
                    rh=zone.rh,
                    door_open=zone.door_open,
                    occupied=zone.occupied,
                    is_on=zone.is_on,
                    head_state=zone.head_state,
                    draw_w=self.draws.draw_w(zone.config.zone_id, _draw_mode(zone)),
                    enabled=self.settings.zone_enabled.get(zone.config.zone_id, True),
                    park_residuals=zone.park.residuals,
                    park_extraction_w=zone.park.extraction_w,
                    park_preferred_margin_k=zone.park.preferred_margin_k,
                    park_fan_type_min_margin_k=zone.park.fan_type_min_margin_k(),
                    park_residual_max_margin_k=zone.park.residual_max_margin_k(),
                    park_residual_edge_k=zone.park.residual_edge_k(),
                    park_current_is_fan_type=zone.park.current_is_fan_type(
                        self.controller_state.zone(zone.config.zone_id).park_margin
                    ),
                    park_margin_bins={k: list(v) for k, v in zone.park.margin_bins.items()},
                    park_samples=zone.park.samples,
                    head_mode=conditioning_mode(zone.head_state),
                    heads=zone.heads,
                    standing_load_w=zone.standing_load_w,
                    mixing_gain_w=mixing_gain_w,
                    mixing_coupling_w_per_k=mixing_coupling,
                    pred_60m=zone.pred_60m,
                    free_float=zone.free_float,
                    free_float_trusted=self.prediction.passive_trusted(
                        zid,
                        self.controller_state.mode,
                        half_band_k=self.settings.band_k,
                        now=now_ts,
                    ),
                )
            )
        band = power.outdoor_band(self.t_out if self.ambient_trusted else None)
        mode_inputs = {}
        for mode, sign in ((MODE_COOL, 1), (MODE_HEAT, -1)):
            hints = self.cop.hints(mode, band)
            mode_inputs[mode] = ModeInputs(
                cop_by_head_count=hints.by_head_count,
                cop_by_head_count_banded=hints.by_head_count_banded,
                cop_by_depth=hints.by_depth,
                cop_by_band=hints.by_band,
                standing_load_w={zid: max(0.0, sign * load) for zid, load in inflows.items()},
                response_delay_s={
                    zid: delay
                    for zid in self.zones
                    if (delay := self.prediction.response_delay_s(zid, mode)) is not None
                },
            )
        aux_indoor = []
        for room in self.rooms:
            boundary = self.aux_estimates.get(room.temp_sensor)
            if boundary is not None and not boundary.disturbed:
                weight = comfort.aux_indoor_weight(
                    room.room_type == ROOM_TYPE_WET, boundary.sigma_k
                )
                aux_indoor.append((boundary.temp_c, weight))
        return HouseSnapshot(
            now_ts=now_ts,
            local_hour=local_hour,
            settings=self.settings,
            zones=zone_snaps,
            t_out=self.t_out,
            t_out_synthetic=self._t_out_synthetic,
            t_rm=self.t_rm,
            house_occupied=self.house_occupied,
            p_grid=self.p_grid,
            p_demand=self.p_demand,
            p_grid_over_since=(
                now_ts - self.grid_over_since if self.grid_over_since is not None else None
            ),
            shed_urgent=self.shed_urgent,
            forecast_hours=tuple(forecast),
            mode_inputs=mode_inputs,
            adapt=False,
            electrical=self.electrical.latest,
            aux_indoor=tuple(aux_indoor),
            p_ac=self.p_ac,
            compression_floor_w=self.electrical.latest.floor_w,
            compression_active=self.electrical.latest.compressing,
            starts_per_hour=self.starts.per_hour(now_ts),
            ac_draw_mean_w=self.draw.mean_w(self.controller_state.mode),
        )

    @staticmethod
    def _control_temp(zone: ZoneRuntime) -> float | None:
        """The spike-screened level comfort decisions read (raw stays for learning)."""
        if zone.temp is None:
            return None
        view = zone.evidence.view()
        level = view.level if view is not None else None
        return zone.temp if level is None else level

    @property
    def predictor_scorer(self) -> PredictorScorer:
        return self.prediction.scorer

    def predictor_stats(self, zone_id: str) -> dict[int, dict]:
        return self.prediction.stats(zone_id)

    @property
    def approved_stages(self) -> frozenset[Stage]:
        if self.settings.predictive_control == PredictiveMode.AUTOMATIC:
            return frozenset(Stage)
        return frozenset()

    async def async_set_predictive_control(self, option: str) -> None:
        mode = PredictiveMode(option)

        def apply(settings: Settings) -> None:
            settings.predictive_control = mode

        await self.async_apply_intent(UserIntent(edit=apply))

    def reset_track_deltas(self) -> None:
        """Clear sticky tracking depth (Manual enter / house vacant→occupied)."""
        for room in self.controller_state.zones.values():
            room.track_delta = None

    # -- user intent (plan A1, section 4) --------------------------------------

    async def async_apply_intent(self, intent: UserIntent) -> int:
        """Apply one hub edit atomically and evaluate it before returning.

        Receipt is immediate: the edit gets the next revision, and an Off or
        Manual takeover stops unsent adaptive targets before anything else
        runs. Application and evaluation are serialized with every other
        decision; an edit a later evaluation already applied returns without
        a second one. Returns the revision issued for this edit.
        """
        if self._closed:
            raise HomeAssistantError("Adaptive Comfort is unloading")
        received = self.intents.receive(intent, time.time())
        self._interrupt.set()
        takeover = authority_for(
            intent.hvac_mode or self.settings.hvac_mode, intent.preset or self.settings.preset
        )
        if takeover is not Authority.ADAPTIVE:
            self.actuator.authorize(takeover)
        async with self._control_lock:
            if not self._closed and not self.intents.covered(received.revision):
                now_ts = time.time()
                local_hour = self._local_hour()
                self._sample_lean(now_ts, local_hour)
                await self._async_control_locked(now_ts, local_hour)
        self.notify()
        return received.revision

    def _apply_intents(self, now_ts: float) -> list[Received]:
        """Apply received edits in order, stopping after an Off (barrier)."""
        batch = self.intents.take()
        for item in batch:
            self._apply_intent(item.intent, now_ts)
        if batch:
            self.request_save()
        return batch

    def _apply_intent(self, intent: UserIntent, now_ts: float) -> None:
        settings = self.settings
        preset = intent.preset
        if intent.leave_manual and settings.preset == PRESET_MANUAL:
            resumed = self._preset_before_manual or PRESET_NONE
            preset = PRESET_NONE if resumed == PRESET_MANUAL else resumed
        if preset is not None and preset != settings.preset:
            if preset == PRESET_MANUAL:
                self._preset_before_manual = settings.preset
                controller.enter_manual(self.controller_state, now_ts)
            settings.preset = preset
        if intent.hvac_mode is not None:
            settings.hvac_mode = intent.hvac_mode
        if intent.target is not None:
            settings.target = intent.target
        if intent.edit is not None:
            intent.edit(settings)

    @property
    def manual_control(self) -> bool:
        return self.settings.preset == PRESET_MANUAL

    @property
    def effective_preset(self) -> str:
        return comfort.effective_preset(self.settings, self.house_occupied)

    def zone_want(self, zone: ZoneRuntime) -> str:
        """Controller desire for this zone (demand/helper/off) from last tick."""
        return (self.last_diag.get("want") or {}).get(zone.config.zone_id, "off")

    def _zone_disable_edges(
        self, now_ts: float, state: ControllerState
    ) -> tuple[list[Command], dict[str, bool]]:
        """Zone switched off: end its hold and stop its heads once (edge only).

        Works on the decision's private ``state``; the caller commits the
        returned enabled map only with an accepted decision, so a superseded
        decision cannot consume the edge. The stop goes through the actuator
        like any command, so under Manual it is refused unless the hub is Off.
        """
        stops: list[Command] = []
        enabled_now: dict[str, bool] = {}
        for zid in self.zones:
            enabled = self.settings.zone_enabled.get(zid, True)
            if self._prev_zone_enabled.get(zid, True) and not enabled:
                controller.disable_zone(state, zid, now_ts)
                stops.append(Command(zone_id=zid, hvac_mode=MODE_OFF, reason="disabled"))
            enabled_now[zid] = enabled
        return stops, enabled_now

    def _sample_lean(self, now_ts: float, local_hour: float) -> None:
        """Head and power evidence for a same-sample decision (intent, meter)."""
        self._sample_head_states(now_ts)
        self._sample_power(now_ts, local_hour)
        self._finalize_demand(now_ts)

    async def _async_react_control(self, still_needed: Callable[[], bool]) -> None:
        """Meter-event decision, re-checked once any running decision clears."""
        async with self._control_lock:
            if self._closed or not still_needed():
                return
            await self._async_control_locked(time.time(), self._local_hour())

    def _planning_faults(self, snapshot: HouseSnapshot) -> tuple[str, ...]:
        """Faults that make this sample's evidence unsafe for any predictive stage."""
        result = self.prediction.latest
        faults = {
            "ambient_untrusted": not self.ambient_trusted,
            "electrical_unqualified": not snapshot.electrical.qualified,
            "forecast_rejected": result is None or bool(result.reasons),
            "delivery_pending": bool(self.actuator.pending()),
            "room_untrusted": any(not z.temp_trusted for z in self.zones.values())
            or any(z.evidence and z.evidence.suspect for z in snapshot.zones),
            "shedding": self._shed_needed_now(),
        }
        return tuple(name for name, fault in faults.items() if fault)

    def _planning_inputs(self, snapshot: HouseSnapshot) -> planning.PlanningInputs | None:
        """Planner inputs for a fresh 60 s sample under adaptive authority.

        Faults withhold every stage; the plan is still made and recorded, as
        in shadow.
        """
        result = self.prediction.latest
        authority = authority_for(self.settings.hvac_mode, self.settings.preset)
        if result is None or not snapshot.adapt or authority is not Authority.ADAPTIVE:
            return None
        return planning.PlanningInputs.from_model(
            result.snapshot,
            result.inputs,
            self.predictor_scorer,
            self.approved_stages,
            withheld=self._planning_faults(snapshot),
        )

    async def _async_decide(self, snapshot: HouseSnapshot, state: ControllerState):
        """Decide on ``state``, a private copy the caller commits only if accepted."""
        planner = self._planning_inputs(snapshot)
        if planner is None or self._interrupt.is_set():
            return controller.tick(snapshot, state)
        # Planning runs on a worker under a bounded wait and can be abandoned
        # while its thread still runs, so it must decide on a private copy of
        # the controller state; only a completed, current result replaces the
        # live one (clocks and probe budgets included). The snapshot is
        # read-only to tick and is shared.
        decision = await self._bounded_job(
            "planning", controller.tick, snapshot, deepcopy(state), planner
        )
        if decision and not self._interrupt.is_set():
            return decision
        return controller.tick(snapshot, state)

    async def _async_control_locked(
        self, now_ts: float, local_hour: float, *, sample: bool = False
    ) -> Decision | None:
        """The one control entry point: apply received intents, decide, deliver.

        Returns the delivered decision (None when superseded or unloading).
        """
        applied = self._apply_intents(now_ts)
        revision = self.intents.applied
        self.actuator.authorize(
            authority_for(self.settings.hvac_mode, self.settings.preset), revision
        )
        self.actuator.supersede_unsent()
        # Every path decides on a private copy. State, zone-disable edges and
        # the consumed-sample marker are committed together, and only for a
        # decision that is still current, so a superseded one changes nothing
        # (its stops and sheds are simply decided again).
        state = deepcopy(self.controller_state)
        stops, enabled_now = self._zone_disable_edges(now_ts, state)
        with self.operations.measure("decision"):
            snapshot = self._build_snapshot(now_ts, local_hour)
            snapshot.adapt = sample and self.sample_id > self._adapted_sample
            decision = await self._async_decide(snapshot, state)
        if self._closed or (
            self.intents.received > revision and self.settings.hvac_mode != MODE_OFF
        ):
            return
        self.controller_state = decision.state
        self._prev_zone_enabled.update(enabled_now)
        if snapshot.adapt:
            self._adapted_sample = self.sample_id
        for zid, zone in self.zones.items():
            zone.standing_load_w = snapshot.inputs_for(decision.state.mode).standing_load_w.get(zid)
        self.last_diag = decision.diag
        self.direction = decision.direction
        self.mode_source = decision.diag.get("mode_source", "off")
        self.warm_excess_kh = decision.diag.get("warm_excess_kh")
        self.cold_deficit_kh = decision.diag.get("cold_deficit_kh")
        self.window_suggestions = decision.window_suggestions
        # Persist learned park depth onto each zone's ParkEstimator (survives restart).
        for zid, preferred in decision.state.zone_values("park_preferred").items():
            zone = self.zones.get(zid)
            if zone is not None:
                zone.park.preferred_margin_k = preferred
        self._update_free_float_deviation(snapshot)
        dispatch_ts = time.time()
        sent = await self._async_execute([*stops, *decision.commands], revision, now_ts)
        self.readiness = self._readiness(decision)
        for item in applied:
            self.operations.duration("intent_to_decision", dispatch_ts - item.received_ts)
            if sent:
                self.operations.duration("intent_to_dispatch", dispatch_ts - item.received_ts)
        self.operations.record(
            now_ts,
            {
                "intent_revision": revision,
                "requested_mode": self.settings.hvac_mode,
                "effective_preset": self.effective_preset,
                "mode": decision.diag.get("mode"),
                "plan_id": decision.diag.get("plan_id"),
                "predictive_status": self.settings.predictive_control,
                "rollback_reason": self.prediction.status.get("rollback_reason"),
                "compression_evidence": self.electrical.latest.compressing,
                "mode_source": self.mode_source,
                "want": decision.diag.get("want"),
                "commanded_action": {c.zone_id: c.hvac_mode for c in decision.commands},
                "pending_reason": self.actuator.pending(),
                "release_ts": {zid: g.release_ts for zid, g in decision.blocked.items()},
                "shed": sorted(self.controller_state.shed),
            },
        )
        return decision

    def _readiness(self, decision: Decision) -> dict:
        if decision.planning_review is not None:
            return decision.planning_review.readiness()
        if self.settings.hvac_mode == MODE_OFF:
            reason = "off"
        elif self.manual_control:
            reason = "manual"
        else:
            status = self.prediction.status
            reason = (
                decision.diag.get("planning", {}).get("skipped")
                or status.get("rollback_reason")
                or status.get("reason")
                or "awaiting_review"
            )
        return {"state": "paused", "reason": reason}

    def zone_control_state(self, zone: ZoneRuntime) -> str:
        """Coarse per-zone action for history charts (what we commanded/held)."""
        if self.manual_control and self.settings.hvac_mode != MODE_OFF:
            return "manual"
        zid = zone.config.zone_id
        st = self.controller_state
        if zid in st.shed:
            return "shed"
        if st.zone(zid).parked_since is not None:
            return "park"
        if st.zone(zid).fan:
            return "fan_assist"
        if zone.last_control_reason == "runout":
            return "runout"
        demand = set(self.last_diag.get("demand") or [])
        helpers = set(self.last_diag.get("helpers") or [])
        if zid in demand:
            return "demand"
        if zid in helpers:
            return "helper"
        if st.zone(zid).on or zone.is_on:
            return "conditioning"
        return "off"

    def zone_control_attrs(self, zone: ZoneRuntime) -> dict:
        """Detail for the control_state sensor — replaces separate reason/parked entities."""
        zid = zone.config.zone_id
        st = self.controller_state
        parked = st.zone(zid).parked_since is not None
        head_depth = self._zone_head_depth_k(zid)
        track = st.zone(zid).track_delta
        attrs: dict = {
            "last_reason": zone.last_control_reason or "none",
            "parked": parked,
            "track_delta_k": track,
            "head_depth_k": head_depth,
        }
        # Why the depth did (not) move, what the room evidence says, and
        # whether the heads confirmed what was issued.
        modulation = (self.last_diag.get("modulation") or {}).get(zid)
        if modulation:
            attrs["depth_action"] = modulation.get("action")
            attrs["depth_reason"] = modulation.get("reason")
            attrs["depth_evidence"] = modulation.get("evidence")
            if "next_s" in modulation:
                attrs["depth_next_s"] = modulation["next_s"]
        room = (self.last_diag.get("room_evidence") or {}).get(zid)
        if room:
            attrs["room_level_c"] = room.get("level")
            attrs["room_raw_c"] = room.get("raw")
            attrs["room_crossing"] = room.get("crossing")
            attrs["room_suspect"] = room.get("suspect")
        if zid in (self.last_diag.get("breach_pending") or {}):
            attrs["breach_pending"] = self.last_diag["breach_pending"][zid]
        actuator = getattr(self, "actuator", None)
        if actuator is not None:
            attrs["delivery"] = actuator.zone_delivery(zid)
        attrs["park_sample"] = zone.park_sample
        if parked:
            attrs["park_margin_k"] = st.zone(zid).park_margin
            attrs["park_preferred_margin_k"] = (
                zone.park.preferred_margin_k
                if st.zone(zid).park_preferred is None
                else st.zone(zid).park_preferred
            )
            attrs["park_classification"] = zone.park.classification
            attrs["park_extraction_w"] = (
                None if zone.park.extraction_w is None else round(zone.park.extraction_w, 0)
            )
            attrs["park_active_ratio"] = (
                None if zone.park.active_ratio is None else round(zone.park.active_ratio, 3)
            )
            attrs["park_fan_only_ratio"] = (
                None if zone.park.fan_only_ratio is None else round(zone.park.fan_only_ratio, 3)
            )
            attrs["park_fan_type_min_margin_k"] = zone.park.fan_type_min_margin_k()
            attrs["park_residual_max_margin_k"] = zone.park.residual_max_margin_k()
            attrs["park_residual_edge_k"] = zone.park.residual_edge_k()
            attrs["park_current_is_fan_type"] = zone.park.current_is_fan_type(
                st.zone(zid).park_margin
            )
        return attrs

    def _update_free_float_deviation(self, snapshot: HouseSnapshot) -> None:
        """Mean (predicted no-AC trajectory - band centre) across zones, K.

        This is a *demand* indicator (how far the house wants to drift from
        target if left alone) -- distance-to-setpoint, not prediction error.
        It must never be read as model accuracy; for real predicted-vs-actual
        error see `predictor_scorer` / `predictor_stats()`.
        """
        deviations = []
        center = comfort.band_center(self.settings, self.t_rm)
        for zone in snapshot.zones:
            free_float = self.zones[zone.zone_id].free_float
            if free_float:
                mean_traj = sum(free_float) / len(free_float)
                deviations.append(mean_traj - center)
        self.free_float_deviation = sum(deviations) / len(deviations) if deviations else None

    async def _async_execute(
        self, commands: Sequence[Command], revision: int, now_ts: float
    ) -> int:
        """Deliver one decision's commands; returns the number of heads sent to.

        Translation to each head's frame happens only in :mod:`head_frame`
        (signed depth, per-head frozen holds, drift fallback); sending,
        ordering and confirmation only in :class:`Actuator`.
        """
        for command in commands:
            zone = self.zones.get(command.zone_id)
            if zone is None:
                continue
            active = STATE_HEATING if command.hvac_mode == MODE_HEAT else STATE_COOLING
            room_sp = command.setpoint if command.setpoint is not None else self.settings.target
            fallback = {
                head: room_sp + zone.drift[head].offset(active) for head in zone.config.heads
            }
            expressed = self.actuator.submit(command, revision, now_ts, fallback)
            if expressed is None:
                continue  # Manual, hub Off (non-stop) or superseded by a newer intent
            zone.last_control_reason = command.reason
            if command.hvac_mode == MODE_OFF:
                zone.last_on_sensible_w = None
            elif (command.head_depth_k or 0.0) > 0.0 and not expressed:
                # No head can express the hold: end the session so the learner
                # does not attribute observations to a park that never ran.
                release_hold(self.controller_state, command.zone_id, now_ts)
        return await self.actuator.async_flush(now_ts)

    # -- entity-facing helpers ------------------------------------------------------

    @property
    def power_headroom_w(self) -> float | None:
        demand = self.p_demand if self.p_demand is not None else self.p_grid
        if demand is None:
            return None
        return self.settings.limit_w - demand

    @property
    def shedding_active(self) -> bool:
        return bool(self.controller_state.shed)

    @property
    def house_cop(self) -> float | None:
        """Live aligned-window COP (ratio of sums); None once invalid or old."""
        return self.cop_window.current_cop(time.time())

    def house_cop_attributes(self) -> dict[str, Any]:
        """Status, age and history of the live value, plus qualified ledger COPs."""
        ledgers = {"heads": "by_mode_heads", "banded": "by_mode_band", "state": "by_mode_state"}
        return self.cop_window.publication(time.time()) | {
            attr: {key: round(entry.cop, 2) for key, entry in self.cop.tables[name].items()}
            for name, attr in ledgers.items()
        }

    @property
    def total_sensible_w(self) -> float:
        return sum(abs(z.sensible_w) * z.config.n_rooms for z in self.zones.values() if z.is_on)

    @property
    def total_latent_w(self) -> float:
        return sum(z.latent_w * z.config.n_rooms for z in self.zones.values() if z.is_on)

    @property
    def model_confidence(self) -> float:
        if not self.zones:
            return 0.0
        return sum(z.model.confidence(z.door_open) for z in self.zones.values()) / len(self.zones)

    def _ambient_diag(self, now_ts: float) -> dict[str, Any]:
        forecast = self.weather_forecast
        estimate = self.ambient_estimate
        return {
            "estimate": None if estimate is None else asdict(estimate),
            "synthetic": self._t_out_synthetic,
            "weather_offset_k": self.ambient.weather_offset_k,
            "weather_pairs": self.ambient.weather_pairs,
            "weather_aliased": self.ambient.weather_aliased,
            "last_episode": self.ambient.last_episode,
            "bias_models": {d: m.to_dict() for d, m in self.ambient.models.items()},
            "forecast_rows": 0 if forecast is None else len(forecast.rows),
            "forecast_age_s": None if forecast is None else forecast.age_s(now_ts),
            "aux": {key: asdict(b) for key, b in self.aux_estimates.items()},
        }

    def diagnostics(self) -> dict[str, Any]:
        return {
            "settings": checkpoint.settings_dict(self.settings),
            "t_out": self.t_out,
            "t_rm": self.t_rm,
            "p_grid": self.p_grid,
            "p_demand": self.p_demand,
            "known_load_total": self.known_load_total,
            "shed_urgent": self.shed_urgent,
            "p_load": self.p_load,
            "p_ac": self.p_ac,
            "electrical_evidence": asdict(self.electrical.latest),
            "house_wh": self.energy.house_wh,
            "energy_unresolved_reset": self.energy.unresolved_reset,
            "baseline_coverage": self.baseline.coverage(),
            "forecast": self._effective_forecast(time.time()),
            "ambient": self._ambient_diag(time.time()),
            "house_cop": self.cop_window.publication(time.time()),
            "cop_ledgers": self.cop.summary(time.time()),
            "compressor_starts_per_hour_24h": round(self.starts.per_hour(time.time()), 2),
            "ac_draw_mean_w": None
            if (draw := self.draw.mean_w(self.controller_state.mode)) is None
            else round(draw, 1),
            "compressor_starts_by_state_24h": self.starts.by_state(time.time()),
            "controller_diag": self.last_diag,
            "predictive": self.prediction.status,
            "predictive_readiness": self.readiness,
            "daily_comfort": self.daily_attributes(),
            "room_status": self.advisory.room_status,
            "timer_advice": [asdict(f) for f in self.advisory.advisor.findings(time.time())],
            "assessment": self.advisory.assessment.diagnostics(time.time(), anonymize=False),
            "operations": self.operations.diagnostics(),
            "actuation": {
                **self.actuator.status(),
                "intent_revision": self.intents.received,
                "applied_revision": self.intents.applied,
                "sample_id": self.sample_id,
            },
            "zones": {
                zid: {
                    "name": z.config.name,
                    "temp": z.temp,
                    "temp_source": z.temp_source.value,
                    "temp_sigma_k": z.temp_sigma_k,
                    "temp_trusted": z.temp_trusted,
                    "room_evidence": z.evidence.diagnostics(time.time()),
                    "park_sample": z.park_sample,
                    "head_state": z.head_state,
                    "door_open": z.door_open,
                    "indoor_fans_on": z.indoor_fans_on,
                    "outdoor_exhaust_on": z.outdoor_exhaust_on,
                    "coupling": self._coupling_diag(z),
                    "c_eff_wh_per_k": z.model.c_eff_wh_per_k,
                    "furniture_factor": z.model.furniture_factor,
                    "cop": z.model.cop,
                    "thermal": z.model.diagnostics(z.door_open),
                    "thermal_intervals": z.intervals.diagnostics(),
                    "learning": z.learning.diagnostics(z.model.fits[z.door_open]),
                    "delivery": None if z.delivery is None else z.delivery.diagnostics(),
                    "park": z.park.to_dict()
                    | {
                        "classification": z.park.classification,
                        "park_fan_type_min_margin_k": z.park.fan_type_min_margin_k(),
                        "park_residual_max_margin_k": z.park.residual_max_margin_k(),
                        "park_residual_edge_k": z.park.residual_edge_k(),
                        "park_current_is_fan_type": z.park.current_is_fan_type(
                            self.controller_state.zone(zid).park_margin
                        ),
                    },
                    "confidence": z.model.confidence(z.door_open),
                    "drift": {h: d.to_dict() for h, d in z.drift.items()},
                    "sensible_w": z.sensible_w,
                    "latent_w": z.latent_w,
                    "allocated_w": z.allocated_w,
                    "standing_load_w": (
                        None if z.standing_load_w is None else round(z.standing_load_w, 1)
                    ),
                    "disturbance": z.model.disturbance_diag(self._local_hour(), z.door_open),
                    "predictor": {
                        "stats_by_horizon_min": self.predictor_stats(zid),
                        "pending": self.predictor_scorer.open_count(zid),
                    },
                }
                for zid, z in self.zones.items()
            },
        }

    def _coupling_diag(self, zone: ZoneRuntime) -> dict[str, Any]:
        """Thermal couplings split by destination (outdoor vs house) and door regime.

        k values are in h⁻¹ (equivalent ACH for that leg); UA values in W/K.
        t_house_other is the volume-weighted mean of the *other* zones plus
        unconditioned-room sensors — the temperature the mixing leg pulls toward.
        """
        model = zone.model
        per_regime = {}
        for regime, label in ((False, "door_closed"), (True, "door_open")):
            per_regime[label] = {
                "k_out_h": round(model.k(regime), 4),
                "k_mix_h": round(model.k_mix(regime), 4),
                "fit_samples": model.fit_samples(regime),
                "fit_stage": model.fit_stage(regime),
                "fallback": model.fit_is_fallback(regime),
            }
        active = zone.door_open
        return {
            "outdoor": {
                "k_out_h": round(model.k(active), 4),
                "ua_w_per_k": round(
                    model.ua_out_w_per_k(
                        active,
                        indoor_fans_on=zone.indoor_fans_on,
                        outdoor_exhaust_on=zone.outdoor_exhaust_on,
                    ),
                    2,
                ),
                "description": "envelope exchange with outside air",
            },
            "house_mixing": {
                "k_mix_h": round(model.k_mix(active), 4),
                "exchange_estimate": zone.mixing.diagnostics() if zone.mixing else None,
                "ua_mix_w_per_k": round(
                    model.ua_mix_scaled_w_per_k(
                        active,
                        indoor_fans_on=zone.indoor_fans_on,
                        outdoor_exhaust_on=zone.outdoor_exhaust_on,
                    ),
                    2,
                ),
                "t_house_other": self._house_other_temp(zone),
                "description": "air mixing with other zones and unconditioned rooms",
            },
            "ach_total": round(model.ach, 4),
            "active_regime": "door_open" if active else "door_closed",
            "regimes": per_regime,
        }
