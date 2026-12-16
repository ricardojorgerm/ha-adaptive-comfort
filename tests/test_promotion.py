"""Automatic authorizes evidence-gated capabilities. Shadow authorizes none."""

import json

import pytest

from custom_components.adaptive_comfort.core.planning import Stage
from custom_components.adaptive_comfort.select import PredictiveControl
from tests.test_checkpoint import runtime


async def test_two_modes_default_to_automatic_and_survive_reload(hass):
    rt = runtime(hass)
    rt._restore({})
    entity = PredictiveControl(rt)
    assert entity.options == ["automatic", "shadow"]
    assert entity.current_option == "automatic"
    assert rt.approved_stages == frozenset(Stage)
    for option in ("shadow", "automatic"):
        await entity.async_select_option(option)
        restored = runtime(hass)
        restored._restore(json.loads(json.dumps(rt._persist())))
        assert PredictiveControl(restored).current_option == entity.current_option == option
        expected = frozenset(Stage) if option == "automatic" else frozenset()
        assert restored.approved_stages == rt.approved_stages == expected
    await rt.async_unload()


@pytest.mark.parametrize("option", [*Stage, "unknown"])
async def test_invalid_or_retired_selection_cannot_change_mode(hass, option):
    rt = runtime(hass)
    entity = PredictiveControl(rt)
    await entity.async_select_option("shadow")
    with pytest.raises(ValueError):
        await entity.async_select_option(option)
    assert entity.current_option == "shadow"
    assert not rt.approved_stages
    await rt.async_unload()


@pytest.mark.parametrize(
    "settings", [{}, None, {"predictive_control": "future-stage"}, {"predictive_control": []}]
)
async def test_missing_or_corrupt_saved_mode_stays_in_shadow(hass, settings):
    rt = runtime(hass)
    rt._restore({"settings": settings})
    assert PredictiveControl(rt).current_option == "shadow"
    assert not rt.approved_stages
