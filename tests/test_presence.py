"""One room sample feeds both zone comfort and house Away arbitration."""

from dataclasses import replace

import pytest

from custom_components.adaptive_comfort.binary_sensor import HouseOccupiedSensor
from custom_components.adaptive_comfort.core.presence import OccupancyDebounce, house_presence
from custom_components.adaptive_comfort.presence import presence_state
from tests.test_checkpoint import runtime


@pytest.mark.parametrize(
    ("entity", "value", "expected"),
    [
        ("person.resident", "home", True),
        ("person.resident", "not_home", False),
        ("person.resident", "Work", False),
        ("device_tracker.phone", "Gym", False),
        ("person.resident", "unknown", None),
        ("device_tracker.phone", "unavailable", None),
        ("group.family", "Work", None),
        ("binary_sensor.room", "on", True),
        ("binary_sensor.room", "off", False),
        ("zone.home", "2", True),
        ("zone.home", "0", False),
        ("zone.home", "unknown", None),
    ],
)
async def test_read_presence(hass, entity, value, expected):
    hass.states.async_set(entity, value)
    assert presence_state(hass, entity) is expected


def test_primary_home_and_unavailable_fallback():
    a, b = OccupancyDebounce(), OccupancyDebounce()
    assert house_presence(None, []).occupied is None
    a.update(False, 0)
    b.update(False, 0)
    assert house_presence(None, [a, b]).occupied is None
    a.update(False, 180)
    b.update(False, 180)
    assert house_presence(True, [a, b]).occupied is True
    assert house_presence(None, [a, b]).occupied is False
    b.update(None, 240)
    assert house_presence(None, [a, b]).occupied is None
    a.update(True, 240)
    assert house_presence(None, [a, b]).occupied is True


def test_away_needs_consecutive_hits_in_the_same_room():
    a, b = OccupancyDebounce(), OccupancyDebounce()
    for ts, first, second in [
        (0, True, False),
        (60, False, True),
        (120, True, None),
        (180, None, True),
        (360, False, True),
    ]:
        a.update(first, ts)
        b.update(second, ts)
        assert house_presence(False, [a, b]).occupied is False
    b.update(True, 420)
    assert house_presence(False, [a, b]).occupied is True
    b = OccupancyDebounce.from_dict(b.to_dict())
    b.update(None, 480)
    assert house_presence(False, [a, b]).occupied is True
    b.update(None, 720)
    assert house_presence(False, [a, b]).occupied is False


async def test_room_confirmation_changes_auto_away_once_without_changing_user_preset(hass):
    rt = runtime(hass)
    rt.entry.data["presence_entity"] = "person.resident"
    zone = rt.zones["room"]
    zone.config = replace(zone.config, presence_sensor="binary_sensor.room")
    hass.states.async_set("person.resident", "not_home")
    hass.states.async_set("binary_sensor.room", "on")
    rt.settings.preset = "eco"
    rt.controller_state.zone("room").track_delta = 1.0
    rt._sample_house(1000, 12)
    assert zone.occupied and rt.effective_preset == "away"
    assert rt.controller_state.zone_values("track_delta")
    rt._sample_house(1060, 12)
    assert rt.effective_preset == "eco"
    assert not rt.controller_state.zone_values("track_delta")
    occupied = HouseOccupiedSensor(rt)
    assert occupied.is_on
    assert occupied.extra_state_attributes["source"] == "confirmed_room"
    rt.controller_state.zone("room").track_delta = 1.0
    hass.states.async_set("binary_sensor.room", "off")
    rt._sample_house(1300, 12)
    assert rt.controller_state.zone_values("track_delta") and rt.house_occupied
    rt._sample_house(1360, 12)
    assert not rt.house_occupied and rt.effective_preset == "away"
    hass.states.async_set("person.resident", "home")
    rt._sample_house(1420, 12)
    assert rt.house_occupied and rt.effective_preset == "eco"
    assert occupied.extra_state_attributes["source"] == "house"
    rt.settings.preset = "manual"
    assert rt.effective_preset == "manual"
