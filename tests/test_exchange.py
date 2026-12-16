"""Inter-room evidence is observable independently of the quiet passive fit."""

import json
from dataclasses import replace
from types import SimpleNamespace

import pytest

from custom_components.adaptive_comfort.const import DOMAIN
from custom_components.adaptive_comfort.core.drift import TempSource
from custom_components.adaptive_comfort.core.exchange import (
    MAX_WINDOWS,
    ExchangeHistory,
    SiblingReading,
)
from custom_components.adaptive_comfort.core.power import ElectricalEvidence
from custom_components.adaptive_comfort.core.thermal_intervals import (
    INTERVAL_S,
    PASSIVE_SETTLE_S,
    IntervalKind,
    ZoneActivity,
    ZoneIntervalBuilder,
)
from custom_components.adaptive_comfort.core.types import HeadObservation
from custom_components.adaptive_comfort.diagnostics import async_get_config_entry_diagnostics
from custom_components.adaptive_comfort.sensor import ZONE_SENSORS
from tests.test_runtime_intent import multi_zone
from tests.thermal_fixtures import TS0, tick

HEADS = {"west": ("climate.bed", "climate.office"), "east": ("climate.living",)}


def sibling_tick(minute):
    ts = TS0 + 60 * minute
    return tick(
        ts,
        23.4 - 0.01 * minute,
        temp_observed_ts=ts,
        plant_quiet=False,
        sole_active=False,
        p_ac_w=935,
        t_house=21.26,
        sibling=SiblingReading("east", "heat", True, 21.66 + 0.02 * minute, ts),
    )


def test_only_local_settle_is_required_and_no_passive_time_accrues():
    builder = ZoneIntervalBuilder()
    for minute in range(71):
        result = builder.add(sibling_tick(minute))
        assert not result.passive_observable
    assert builder.plant_quiet_since is None
    assert builder.counts == {"unsupported:plant_active": 9, "sibling_only": 5}
    first = builder.exchange.windows[0]
    assert first.start_ts == TS0 + PASSIVE_SETTLE_S
    assert first.contrast_k == pytest.approx((21.66 + 0.02 * 47.5) - (23.4 - 0.01 * 47.5))
    assert first.room_change_k == pytest.approx(-0.05)
    assert first.sibling_change_k == pytest.approx(0.1)
    assert first.house_other_c == pytest.approx(21.26)
    for minute in range(71, 116):
        assert not builder.add(tick(TS0 + minute * 60, 22)).passive_observable
    for minute in range(116, 126):
        result = builder.add(tick(TS0 + minute * 60, 22))
        assert result.passive_observable
    assert result.closed.kind is IntervalKind.PASSIVE
    assert builder.counts["passive"] == 1
    assert len(builder.exchange.windows) == 5


@pytest.mark.parametrize(
    "fault",
    [
        "direction",
        "identity",
        "door",
        "missing_peer",
        "power",
        "stale_peer",
        "stale_local",
        "backwards_peer",
        "backwards_local",
        "late_peer",
        "fan",
        "ambient",
        "proxy",
        "gap",
    ],
)
def test_invalid_or_mixed_intervals_do_not_collect(fault):
    builder = ZoneIntervalBuilder(settle_s=0)
    for minute in range(6):
        t = sibling_tick(minute)
        peer = t.sibling
        if fault == "stale_peer":
            t = replace(t, sibling=replace(peer, observed_ts=TS0))
        elif fault == "stale_local":
            t = replace(t, temp_observed_ts=TS0)
        elif fault == "late_peer":
            t = replace(t, sibling=replace(peer, observed_ts=t.ts - 300))
        elif fault == "fan":
            t = replace(t, indoor_fans_on=True)
        elif fault == "proxy":
            t = replace(t, temp_source="heads")
        elif minute == 2:
            t = {
                "backwards_peer": replace(t, sibling=replace(peer, observed_ts=TS0)),
                "backwards_local": replace(t, temp_observed_ts=TS0),
                "direction": replace(t, sibling=replace(peer, direction="cool")),
                "identity": replace(t, sibling=replace(peer, zone_id="third")),
                "door": replace(t, sibling=replace(peer, door_open=False)),
                "missing_peer": replace(t, sibling=None),
                "power": replace(t, p_ac_w=None),
                "ambient": replace(t, ambient_trusted=False),
                "gap": replace(t, ts=t.ts + 300),
            }[fault]
        builder.add(t)
    assert not builder.exchange.windows


def test_local_activity_and_clock_gaps_restart_local_settle():
    builder = ZoneIntervalBuilder()
    for minute in range(45):
        builder.add(sibling_tick(minute))
    builder.add(replace(sibling_tick(45), activity=ZoneActivity.HEAT_IDLE))
    for minute in range(46, 86):
        builder.add(sibling_tick(minute))
    for minute in range(91, 137):
        builder.add(sibling_tick(minute))
    assert not builder.exchange.windows
    assert builder.off_since == TS0 + 91 * 60


def test_exchange_history_is_bounded_and_replay_safe():
    builder = ZoneIntervalBuilder(settle_s=0)
    for minute in range(6):
        builder.add(sibling_tick(minute))
    history = builder.exchange
    first = history.windows[0]
    assert not history.add(first)
    for n in range(1, MAX_WINDOWS + 2):
        assert history.add(
            replace(
                first,
                start_ts=first.start_ts + n * INTERVAL_S,
                end_ts=first.end_ts + n * INTERVAL_S,
            )
        )
    assert len(history.windows) == MAX_WINDOWS
    assert history.windows[0].start_ts == first.start_ts + 2 * INTERVAL_S


def test_exchange_restore_skips_invalid_and_future_rows():
    builder = ZoneIntervalBuilder(settle_s=0)
    for minute in range(11):
        builder.add(sibling_tick(minute))
    data = builder.exchange.to_dict()
    data["windows"].insert(0, {"invalid": True})
    data["windows"].insert(0, dict(data["windows"][1], start_ts="corrupt"))
    history = ExchangeHistory.from_dict(data, TS0 + INTERVAL_S)
    assert list(history.windows) == [builder.exchange.windows[0]]
    assert history.add(builder.exchange.windows[1])


def house(hass, zones=HEADS):
    rt = multi_zone(hass, zones)
    for zid, z in rt.zones.items():
        z.config = replace(z.config, temp_sensor=f"sensor.{zid}")
    return rt


def observe(rt, minute, mode, *, qualified=True):
    now = TS0 + minute * 60
    rt.t_out, rt.ambient_trusted = 14.75, True
    rt.electrical.latest = ElectricalEvidence(
        now, p_ac_w=935 if qualified else None, compressing=True, settled_above=True
    )
    for zid, z in rt.zones.items():
        z.temp_source = TempSource.EXTERNAL
        z.temp_trusted, z.temp_observed_ts = True, now
        z.temp = 23.4 - minute * 0.01 if zid == "west" else 21.66 + minute * 0.02
        selected = "off" if zid == "west" else mode
        action = {"heat": "heating", "cool": "cooling", "off": "off"}[selected]
        z.heads = tuple(
            HeadObservation(h, True, selected, action, now, TS0) for h in z.config.heads
        )
    rt._update_zone_estimators(rt.zones["west"], now, 10.0)


@pytest.mark.parametrize("mode", ["heat", "cool"])
async def test_live_cold_start_preserves_observations_without_promoting_exchange(hass, mode):
    rt = house(hass)
    west = rt.zones["west"]
    for minute in range(61):
        observe(rt, minute, mode, qualified=minute != 52)
    assert west.intervals.counts["sibling_only"] == 2
    assert west.intervals.counts.get(IntervalKind.PASSIVE, 0) == 0
    assert not west.model.fits[True].pending.stats.count
    assert west.model.moisture.samples == 0
    assert west.delivery is None and west.sensible_w == west.latent_w == 0
    assert west.model.cop is None
    desc = next(d for d in ZONE_SENSORS if d.key == "k_mix")
    view = desc.attr_fn(west, rt)["exchange_evidence"]
    assert view["last_sibling"] == "east" and view["last_mode"] == mode
    assert view["last_sibling_minus_room_k"] < 0
    assert view["samples"] == 2
    data = json.loads(json.dumps(rt._persist(), allow_nan=False))
    again = house(hass)
    again._restore(data)
    assert again._persist()["exchange"] == data["exchange"]
    assert again.zones["west"].intervals.off_since is None
    data["fingerprints"]["east"] = "changed"
    fresh = house(hass)
    fresh._restore(data)
    assert not fresh.zones["west"].intervals.exchange.windows
    export = await async_get_config_entry_diagnostics(
        SimpleNamespace(data={DOMAIN: {"house": rt}}), rt.entry
    )
    summary = export["runtime"]["zones"]["room_1"]["thermal_intervals"]["exchange"]
    assert summary["last_sibling"] == "room_2"
    assert summary["by_sibling"] == {"room_2": 2}
    assert summary["windows"][0]["sibling_id"] == "room_2"
    assert "windows" not in view


@pytest.mark.parametrize("fault", ["shared_sensor", "multiple_active", "fan"])
async def test_live_exchange_needs_an_independent_undisturbed_pair(hass, fault):
    zones = HEADS | {"third": ("climate.third",)} if fault == "multiple_active" else HEADS
    rt = house(hass, zones)
    east = rt.zones["east"]
    if fault == "shared_sensor":
        east.config = replace(east.config, temp_sensor=rt.zones["west"].config.temp_sensor)
    elif fault == "fan":
        east.indoor_fans_on = True
    for minute in range(56):
        observe(rt, minute, "heat")
    assert not rt.zones["west"].intervals.exchange.windows
