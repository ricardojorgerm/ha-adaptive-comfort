"""Sensor associations are physical, never inferred from entity/display names."""

from types import SimpleNamespace

from custom_components.adaptive_comfort.telemetry import discover_channels


class Registry:
    def __init__(self):
        self.items = {}

    def add(self, entity_id, device, key=None, *, disabled=False):
        self.items[entity_id] = SimpleNamespace(
            entity_id=entity_id,
            device_id=device,
            translation_key=key,
            disabled=disabled,
            domain=entity_id.partition(".")[0],
        )

    def async_get(self, key):
        return self.items.get(key)

    def entries(self, device):
        return [entry for entry in self.items.values() if entry.device_id == device]


def test_cross_named_mirrors_and_ambiguous_probes():
    reg = Registry()
    reg.add("climate.left", "A")
    reg.add("climate.right", "B")
    reg.add("sensor.right_coil", "A", "indoor_coil_temperature")
    reg.add("sensor.left_coil", "B", "indoor_coil_temperature")
    reg.add("sensor.duplicate", "B", "indoor_coil_temperature")
    reg.add("sensor.left_compressor_frequency", "A")
    reg.add("sensor.disabled", "A", "compressor_frequency", disabled=True)
    reg.add("sensor.other", "C", "compressor_frequency")
    heads = ("climate.left", "climate.right")
    result = discover_channels(heads, reg.async_get, reg.entries)
    assert result.coil_by_head == {"climate.left": "sensor.right_coil"}
    assert result.compressor == {}
    assert result.ambiguous == ("indoor_coil_temperature",)
    assert result == discover_channels(reversed(heads), reg.async_get, reg.entries)


def test_one_shared_compressor_measurement_and_no_ambiguous_coils():
    reg = Registry()
    reg.add("climate.a", "AB")
    reg.add("climate.b", "AB")
    reg.add("sensor.coil", "AB", "indoor_coil_temperature")
    reg.add("sensor.frequency", "AB", "compressor_frequency")
    reg.add("sensor.current", "AB", "compressor_current")
    heads = ("climate.a", "climate.b")
    found = discover_channels(heads, reg.async_get, reg.entries)
    assert not found.coil_by_head
    assert found.compressor == {
        "compressor_frequency": "sensor.frequency",
        "compressor_current": "sensor.current",
    }
    reg.add("sensor.frequency_copy", "AB", "compressor_frequency")
    found = discover_channels(heads, reg.async_get, reg.entries)
    assert "compressor_frequency" not in found.compressor
    assert "compressor_frequency" in found.ambiguous
