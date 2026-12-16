"""House-other temperature helper for inter-zone mixing."""

import pytest

from custom_components.adaptive_comfort.core.thermal import MixingSpace, house_other_temperature


def test_house_other_excludes_self():
    readings = {
        "a": (22.0, 30.0),
        "b": (20.0, 40.0),
    }
    assert house_other_temperature("a", readings) == 20.0
    assert house_other_temperature("b", readings) == 22.0


def test_house_other_includes_aux():
    readings = {"a": (24.0, 30.0)}
    aux = [MixingSpace(21.0, 10.0)]
    # b excluded: only aux contributes -> 21
    assert house_other_temperature("a", readings, aux) == 21.0


def test_house_other_none_when_solo():
    assert house_other_temperature("only", {"only": (22.0, 30.0)}) is None


def test_learned_aux_link_scales_only_that_rooms_pull():
    """S9: a cold wet room's share follows the coupled model's link, not its volume."""
    readings = {"a": (22.0, 30.0), "b": (21.0, 30.0)}
    cold_bath = MixingSpace(14.0, 10.0)
    volume_mean = (30.0 * 21.0 + 10.0 * 14.0) / 40.0
    assert house_other_temperature("a", readings, [cold_bath], 22.0) == pytest.approx(volume_mean)
    decoupled = cold_bath._replace(link=0.0)
    # No pull: the bath's share carries the zone's own temperature.
    expected = (30.0 * 21.0 + 10.0 * 22.0) / 40.0
    assert house_other_temperature("a", readings, [decoupled], 22.0) == pytest.approx(expected)
    weak = cold_bath._replace(link=0.5)
    between = house_other_temperature("a", readings, [weak], 22.0)
    assert expected > between > volume_mean


def test_learned_aux_link_needs_the_zone_temperature():
    with pytest.raises(ValueError):
        house_other_temperature("a", {}, [MixingSpace(14.0, 10.0, 0.5)])
