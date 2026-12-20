"""Runtime ingestion of ambient, rooms, forecasts and aux boundaries (plan S1-S4, S6, S9).

Real Home Assistant states: report times come from ``last_reported`` and the
frozen clock, so repeated polls and stale sources behave as in production.
"""

from __future__ import annotations

import time
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest
from homeassistant.core import SupportsResponse

from custom_components.adaptive_comfort.coordinator import AdaptiveComfortRuntime
from custom_components.adaptive_comfort.core import comfort, psychro
from custom_components.adaptive_comfort.core.ambient import AmbientSource, ambient_path
from custom_components.adaptive_comfort.core.drift import TempSource
from custom_components.adaptive_comfort.core.power import ElectricalEvidence
from custom_components.adaptive_comfort.core.thermal import MixingSpace, ThermalModel
from custom_components.adaptive_comfort.core.types import STATE_COOLING, HeadObservation

PROBE, WEATHER = "sensor.outdoor_unit", "weather.home"
ROOM_T, ROOM_RH, DOOR, BATH = "sensor.room_t", "sensor.room_rh", "binary_sensor.door", "sensor.bath"
HEAD = "climate.head"
START = datetime(2026, 1, 15, 6, 0, tzinfo=UTC)
CELSIUS = {"unit_of_measurement": "°C"}


def _runtime(hass, *, probe=PROBE, weather=None, room=True, bath=True):
    zone_data = {"climate_entities": [HEAD], "room_areas": [12.0]}
    if room:
        zone_data.update(temp_sensor=ROOM_T, humidity_sensor=ROOM_RH, door_sensor=DOOR)
    subentries = {"room": SimpleNamespace(title="Room", subentry_type="zone", data=zone_data)}
    if bath:
        subentries["bath"] = SimpleNamespace(
            title="Bath",
            subentry_type="unconditioned_room",
            data={"area_m2": 3.0, "temp_sensor": BATH},
        )
    data = {}
    if probe:
        data["outdoor_temp_entity"] = probe
    if weather:
        data["weather_entity"] = weather
    entry = SimpleNamespace(entry_id="house", data=data, subentries=subentries)
    return AdaptiveComfortRuntime(hass, entry)


def _head(now, internal, action="idle", mode="cool"):
    return HeadObservation(HEAD, True, mode, action, now, now - 7200, internal_c=internal)


def _plant(rt, now, *, compressing, heating=False):
    rt.electrical.latest = ElectricalEvidence(
        ts=now, compressing=compressing, p_ac_w=900.0 if compressing else 0.0
    )
    action = "heating" if heating else "idle"
    rt.zones["room"].heads = (_head(now, 20.0, action, "heat" if heating else "cool"),)


def _sample(rt, now):
    rt._sample_house(now, rt._local_hour())


async def _minutes(hass, freezer, rt, minutes, *, probe=None, heating=False, compressing=False):
    for _ in range(minutes):
        freezer.tick(timedelta(minutes=1))
        now = time.time()
        if probe is not None:
            hass.states.async_set(PROBE, probe(now) if callable(probe) else probe, CELSIUS)
        _plant(rt, now, compressing=compressing, heating=heating)
        _sample(rt, now)


# -- S1: an equipment step is not a weather trend -------------------------------------------


async def test_heating_run_does_not_drag_outdoor_or_its_forecast(hass, freezer):
    freezer.move_to(START)
    rt = _runtime(hass)
    await _minutes(hass, freezer, rt, 60, probe=10.0)
    assert rt.t_out == pytest.approx(10.0, abs=0.1) and rt.ambient_trusted
    # The probe sits on the outdoor unit: heating chills it by ~2 K.
    await _minutes(hass, freezer, rt, 60, probe=8.0, heating=True, compressing=True)
    # No learned heating bias: the probe trains only the bias, and ambient is
    # carried along its prior shape with honestly growing uncertainty.
    estimate = rt.ambient.estimate
    assert estimate.probe_bias_k == pytest.approx(-2.0, abs=0.3)
    assert rt.t_out >= 9.0  # the raw probe (and the old t_out) read 8.0
    assert abs(rt.t_out - 10.0) <= 2.0 * estimate.sigma_k
    assert rt.outdoor_source == AmbientSource.CARRIED
    now = time.time()
    path = rt._effective_forecast(now)
    times = [now + h * 3600.0 for h in range(len(path))]
    truth = ambient_path(now, times, 10.0, None, 0.0, rt._ambient_fallback(now))
    # The horizon is the true-ambient path: no equipment step, no extrapolated trend.
    assert max(abs(a - b) for a, b in zip(path, truth, strict=True)) <= 0.8


async def test_repeated_polls_add_no_running_mean_or_diurnal_evidence(hass, freezer):
    freezer.move_to(START)
    rt = _runtime(hass)
    await _minutes(hass, freezer, rt, 30, probe=10.0)
    t_rm, samples = rt.t_rm, rt.outdoor_diurnal.fit.samples
    for _ in range(10):  # the integration stopped writing: same report every poll
        freezer.tick(timedelta(minutes=1))
        _plant(rt, time.time(), compressing=False)
        _sample(rt, time.time())
        assert not rt.ambient_estimate.new_evidence
    assert rt.t_rm == t_rm
    assert rt.outdoor_diurnal.fit.samples == samples


async def test_learned_diurnal_shape_waits_for_full_day_coverage(hass, freezer):
    freezer.move_to(START)
    rt = _runtime(hass)
    await _minutes(hass, freezer, rt, 60, probe=10.0)
    now = time.time()
    fallback = rt._ambient_fallback(now)
    later = now + 6 * 3600.0
    month = datetime.fromtimestamp(later, UTC).month
    # One flat hour fitted a harmonic profile; it must not extrapolate yet.
    local = rt._local_hour()
    assert fallback(later) == pytest.approx(comfort.climatology_temp(month, (local + 6) % 24))
    await _minutes(hass, freezer, rt, 24 * 60, probe=10.0)
    assert rt.diurnal_coverage.complete(time.time())
    assert rt._ambient_fallback(time.time())(time.time() + 6 * 3600.0) == pytest.approx(
        10.0, abs=0.2
    )


async def test_configured_outdoor_dropout_becomes_synthetic(hass, freezer):
    freezer.move_to(START)
    rt = _runtime(hass)
    await _minutes(hass, freezer, rt, 30, probe=10.0)
    assert not rt._t_out_synthetic
    await _minutes(hass, freezer, rt, 120, probe="unavailable")
    assert not rt.ambient_trusted
    assert rt._t_out_synthetic  # discretionary actuation (ventilate, windows) is blocked


async def test_virgin_install_runs_on_climatology_without_synthetic_flag(hass, freezer):
    freezer.move_to(START)
    rt = _runtime(hass, probe=None)
    await _minutes(hass, freezer, rt, 5)
    assert rt.outdoor_source == AmbientSource.CLIMATOLOGY
    assert not rt._t_out_synthetic and not rt.ambient_trusted
    local = rt._local_hour()
    assert rt.t_out == pytest.approx(comfort.climatology_temp(START.month, local), abs=0.05)


# -- S6: weather humidity and forecasts ---------------------------------------------------------


def _weather_state(hass, temperature, humidity=80):
    hass.states.async_set(
        WEATHER,
        "cloudy",
        {
            "temperature": temperature,
            "humidity": humidity,
            "temperature_unit": "°C",
            "precipitation_unit": "mm",
        },
    )


async def test_outdoor_humidity_pairs_with_the_weathers_own_temperature(hass, freezer):
    freezer.move_to(START)
    rt = _runtime(hass, weather=WEATHER)
    _weather_state(hass, 10.0, 80)
    hass.states.async_set(PROBE, 13.0, CELSIUS)  # biased probe, a different report
    _plant(rt, time.time(), compressing=False)
    _sample(rt, time.time())
    assert rt._outdoor_humidity_ratio() == pytest.approx(psychro.humidity_ratio(10.0, 80))
    freezer.tick(timedelta(hours=4))  # weather silent past its age policy
    _sample(rt, time.time())
    assert rt._outdoor_humidity_ratio() is None


async def test_fahrenheit_weather_is_normalized(hass, freezer):
    freezer.move_to(START)
    rt = _runtime(hass, probe=None, weather=WEATHER)
    hass.states.async_set(WEATHER, "sunny", {"temperature": 50.0, "temperature_unit": "°F"})
    _plant(rt, time.time(), compressing=False)
    _sample(rt, time.time())
    assert rt.weather_temperature.value == pytest.approx(10.0)


def _register_forecast(hass, rows_or_error):
    async def handler(call):
        if isinstance(rows_or_error, Exception):
            raise rows_or_error
        return {WEATHER: {"forecast": rows_or_error}}

    hass.services.async_register(
        "weather", "get_forecasts", handler, supports_response=SupportsResponse.ONLY
    )


def _hourly(start, temps, **extra):
    return [
        {
            "datetime": (start + timedelta(hours=h)).isoformat(),
            "temperature": t,
            **{k: v[h] for k, v in extra.items()},
        }
        for h, t in enumerate(temps)
    ]


async def test_forecast_is_aligned_by_row_time_with_gaps_kept(hass, freezer):
    freezer.move_to(START)
    rt = _runtime(hass, weather=WEATHER)
    _weather_state(hass, 10.0)
    temps = [10.0, None, 12.0, 13.0] + [14.0] * 20
    _register_forecast(hass, _hourly(START, temps))
    await rt._async_refresh_forecast(time.time())
    assert len(rt.weather_forecast.rows) == 24  # the missing hour is a gap, not compacted
    freezer.tick(timedelta(minutes=90))  # a delayed tick: rows keep their own times
    now = time.time()
    assert rt.weather_forecast.temperature_at(now) == pytest.approx(11.5)
    rt.t_out = 11.5
    path = rt._effective_forecast(now)
    assert path[0] == pytest.approx(11.5)
    assert path[1] == pytest.approx(12.5, abs=0.01)  # 2.5 h after the first row


async def test_failed_fetch_keeps_the_previous_issue(hass, freezer):
    freezer.move_to(START)
    rt = _runtime(hass, weather=WEATHER)
    _register_forecast(hass, _hourly(START, [10.0] * 24))
    await rt._async_refresh_forecast(time.time())
    issue = rt.weather_forecast
    hass.services.async_remove("weather", "get_forecasts")
    _register_forecast(hass, RuntimeError("provider down"))
    freezer.tick(timedelta(hours=1))
    await rt._async_refresh_forecast(time.time())
    assert rt.weather_forecast is issue


async def test_rain_enters_once_as_a_gain_term(hass, freezer):
    freezer.move_to(START)
    rt = _runtime(hass, weather=WEATHER)
    rows = _hourly(
        START,
        [12.0, 9.0] + [9.0] * 22,
        precipitation=[0.0] + [6.0] * 23,
        precipitation_probability=[0] + [100] * 23,
    )
    _register_forecast(hass, rows)
    await rt._async_refresh_forecast(time.time())
    rt.t_out = 12.0
    now = time.time()
    path = rt._effective_forecast(now)
    assert path[1] == pytest.approx(9.0, abs=0.01)  # forecast already carries rain cooling
    _scales, sinks = rt._forecast_q_hours(now)
    assert sinks[0] == 0.0 and sinks[1] < 0.0  # the wet-envelope term, aligned by time


async def test_fallback_uses_local_wall_time_across_dst(hass):
    await hass.config.async_set_time_zone("Europe/Lisbon")
    rt = _runtime(hass)
    before = datetime(2026, 3, 29, 0, 30, tzinfo=UTC).timestamp()  # 00:30 WET
    after = datetime(2026, 3, 29, 1, 30, tzinfo=UTC).timestamp()  # 02:30 WEST
    fallback = rt._ambient_fallback(before)
    assert fallback(before) == pytest.approx(comfort.climatology_temp(3, 0.5))
    assert fallback(after) == pytest.approx(comfort.climatology_temp(3, 2.5))


# -- S2/S4: room temperature provenance, drift pairing ------------------------------------------


async def _room_minutes(hass, freezer, rt, minutes, *, room=None, internal=None, rh=None):
    zone = rt.zones["room"]
    for _ in range(minutes):
        freezer.tick(timedelta(minutes=1))
        now = time.time()
        if room is not None:
            hass.states.async_set(ROOM_T, room, CELSIUS)
        if rh is not None:
            hass.states.async_set(ROOM_RH, rh, {"unit_of_measurement": "%"})
        if internal is not None:
            zone.heads = (_head(now, internal),)
        rt._sample_zone_environment(now, rt._local_hour())


async def test_room_source_switch_flushes_history_and_withholds_trust(hass, freezer):
    freezer.move_to(START)
    rt = _runtime(hass, probe=None)
    zone = rt.zones["room"]
    await _room_minutes(hass, freezer, rt, 40, room=22.0, internal=23.0, rh=50)
    assert zone.temp_source is TempSource.EXTERNAL and zone.temp_trusted
    assert zone.drift[HEAD].offset("standby") == pytest.approx(1.0, abs=0.05)
    assert len(zone.w_series) > 0
    epoch = zone.temp_continuity.epoch
    hass.states.async_set(ROOM_T, "unavailable")
    await _room_minutes(hass, freezer, rt, 1, internal=23.0)
    assert zone.temp_source is TempSource.HEADS
    assert zone.temp == pytest.approx(22.0, abs=0.1)  # paired drift, own state
    assert not zone.temp_trusted
    assert zone.temp_continuity.epoch == epoch + 1  # interval builders see the break
    assert len(zone.temp_series) == 1  # no derivative straddles the switch
    assert len(zone.w_series) == 0  # RH pairs only with its own room sensor
    await _room_minutes(hass, freezer, rt, 15, internal=23.0, rh=50)
    assert zone.temp_trusted  # settled proxy with a learned, settled offset
    assert len(zone.w_series) == 0


async def test_head_in_an_unlearned_state_is_an_untrusted_proxy(hass, freezer):
    freezer.move_to(START)
    rt = _runtime(hass, probe=None, room=False)
    zone = rt.zones["room"]
    for k in range(20):
        now = START.timestamp() + 60 * k
        zone.drift[HEAD].update(STATE_COOLING, 14.0, 22.0, now)  # cooling history only
    freezer.tick(timedelta(hours=2))
    now = time.time()
    zone.heads = (HeadObservation(HEAD, True, "heat", "heating", now, now - 3600, internal_c=19.0),)
    rt._sample_zone_environment(now, rt._local_hour())
    assert zone.temp == pytest.approx(19.0)  # not 27 °C from a borrowed cooling offset
    assert not zone.temp_trusted


async def test_unavailable_door_defaults_to_open(hass, freezer):
    freezer.move_to(START)
    rt = _runtime(hass, probe=None)
    zone = rt.zones["room"]
    hass.states.async_set(DOOR, "off")
    await _room_minutes(hass, freezer, rt, 1, room=22.0)
    assert not zone.door_open
    hass.states.async_set(DOOR, "unavailable")
    await _room_minutes(hass, freezer, rt, 1, room=22.0)
    assert zone.door_open  # same default as no door sensor


# -- S9: auxiliary boundaries -------------------------------------------------------------------


async def test_bathroom_stays_in_the_house_mix_when_its_sensor_drops(hass, freezer):
    freezer.move_to(START)
    rt = _runtime(hass, probe=None)
    hass.states.async_set(BATH, 19.0, CELSIUS)
    await _room_minutes(hass, freezer, rt, 5, room=22.0)
    assert rt._mixing_spaces("room") == [MixingSpace(19.0, pytest.approx(7.8), 1.0)]
    hass.states.async_set(BATH, "unavailable")
    await _room_minutes(hass, freezer, rt, 5, room=22.0)
    ((temp, volume, _),) = rt._mixing_spaces("room")  # still weighted, never vanishes
    assert temp == pytest.approx(19.0, abs=0.05) and volume == pytest.approx(7.8)
    assert not rt.aux_estimates[BATH].observed


@pytest.mark.parametrize(("k_mix", "coupled"), [(0.15, True), (0.0, False)])
async def test_colder_neighbour_matters_only_when_coupled(hass, k_mix, coupled):
    rt = _runtime(hass, probe=None)
    zone = rt.zones["room"]
    zone.model = ThermalModel(zone.config.sensed_room.volume_m3, prior=(0.2, k_mix, 0, 0, 0, 0, 0))
    zone.temp = 22.0
    rates = {}
    for bath in (22.0, 19.0):
        hass.states.async_set(BATH, bath, CELSIUS)
        rt._sample_aux_boundaries(time.time())
        rates[bath] = zone.model.free_float_rate(22.0, 8.0, 12.0, True, rt._house_other_temp(zone))
    if coupled:
        assert rates[19.0] < rates[22.0]  # more heating needed next to a colder room
    else:
        assert rates[19.0] == rates[22.0]


@pytest.mark.parametrize(("link", "pulls"), [(1.0, True), (0.0, False)])
async def test_winter_bathroom_pulls_only_through_its_learned_link(hass, link, pulls):
    """S9: a cold wet room drags the house mix only as far as the coupled model's
    learned link says, never through a fixed volume weight."""
    rt = _runtime(hass, probe=None)
    zone = rt.zones["room"]
    zone.model = ThermalModel(zone.config.sensed_room.volume_m3, prior=(0.2, 0.15, 0, 0, 0, 0, 0))
    zone.temp = 22.0
    rt.t_out = 8.0
    rt.prediction.house.links.multipliers[("room", "Bath")] = link
    other, load = {}, {}
    for bath in (22.0, 15.0):
        hass.states.async_set(BATH, bath, CELSIUS)
        rt._sample_aux_boundaries(time.time())
        other[bath] = rt._house_other_temp(zone)
        load[bath] = rt._standing_inflow_w(zone)
    assert other[22.0] == pytest.approx(22.0)
    if pulls:
        assert other[15.0] == pytest.approx(15.0)  # the only other space, full share
        assert load[15.0] < load[22.0]  # heat lost to the colder neighbour
    else:
        assert other[15.0] == pytest.approx(22.0)  # decoupled: no contrast
        assert load[15.0] == pytest.approx(load[22.0])


# -- persistence --------------------------------------------------------------------------------


async def test_ambient_and_boundaries_survive_a_restart(hass, freezer):
    freezer.move_to(START)
    rt = _runtime(hass)
    hass.states.async_set(BATH, 19.0, CELSIUS)
    await _minutes(hass, freezer, rt, 30, probe=10.0)
    await _room_minutes(hass, freezer, rt, 3, room=22.0)
    state = rt._persist()
    again = _runtime(hass)
    again._restore(state)
    assert again.ambient.x == rt.ambient.x
    assert again.aux_boundaries[BATH].last_obs == rt.aux_boundaries[BATH].last_obs
    # The report seen before the restart is not evidence again.
    _plant(again, time.time(), compressing=False)
    _sample(again, time.time())
    assert not again.ambient_estimate.new_evidence
    moved = _runtime(hass, probe="sensor.other_probe")
    moved._restore(state)
    assert moved.ambient.ts is None  # replaced outdoor source: ambient history dropped
