"""Exports preserve relationships without leaking the installation."""

import json
from types import SimpleNamespace

from custom_components.adaptive_comfort.const import DOMAIN
from custom_components.adaptive_comfort.diagnostics import async_get_config_entry_diagnostics


async def test_anonymous_joins_across_config_runtime_and_nested_trace():
    zone, head = "private-subentry", "climate.private_ac"
    sub = SimpleNamespace(
        title="Private room",
        subentry_type="zone",
        data={
            "name": "Private room",
            "presence_sensor": "binary_sensor.private_motion",
            "climate_entities": [head],
            "room_areas": [12],
            "nested": {"longitude": 123.456, "installation": "private identifier"},
        },
    )
    entry = SimpleNamespace(
        entry_id="private-hub",
        data={"latitude": 123.456, "presence_entity": "person.private_owner"},
        subentries={zone: sub},
    )
    details = {
        "zones": {zone: {"name": sub.title, "drift": {head: {"cooling": -2}}}},
        "trace": [
            {
                "heads": (head, "climate.private_other"),
                "reason": f"pending|{zone}|{head}",
                "metadata": {"device_id": "private identifier", "latitude": 123.456},
                "occupancy_history": [{"who": "Private person"}],
            }
        ],
    }
    runtime = SimpleNamespace(diagnostics=lambda: details)
    hass = SimpleNamespace(data={DOMAIN: {entry.entry_id: runtime}})
    result = await async_get_config_entry_diagnostics(hass, entry)
    encoded = json.dumps(result).lower()
    assert "private" not in encoded
    assert "123.456" not in encoded
    (alias,) = result["subentries"]
    config = result["subentries"][alias]["data"]
    assert config["room_areas"] == [12]
    (unit,) = config["climate_entities"]
    assert result["runtime"]["zones"][alias]["drift"][unit]["cooling"] == -2
    trace = result["runtime"]["trace"][0]
    assert trace["heads"][0] == unit != trace["heads"][1]
    assert trace["reason"] == f"pending|{alias}|{unit}"
    assert zone in details["zones"]
    assert sub.data["climate_entities"] == [head]
