"""Approval is a ceiling. It cannot grant unsupported control authority."""

import pytest

from custom_components.adaptive_comfort.core.planning import Stage
from custom_components.adaptive_comfort.select import PredictiveControl
from tests.test_checkpoint import runtime


async def test_default_shadow_and_explicit_limit_survive_reload(hass):
    rt = runtime(hass)
    entity = PredictiveControl(rt)
    assert entity.current_option == "shadow"
    assert not rt.approved_stages
    await entity.async_select_option("start_timing")
    assert rt.approved_stages == {Stage.STOP_HOLD, Stage.START_TIMING}
    saved = rt._persist()
    restored = runtime(hass)
    restored._restore(saved)
    assert restored.approved_stages == rt.approved_stages
    await entity.async_select_option("shadow")
    assert not rt.approved_stages
    with pytest.raises(ValueError):
        await entity.async_select_option("unknown")
    assert entity.current_option == "shadow"
    await rt.async_unload()


async def test_unknown_approval_stays_in_shadow(hass):
    rt = runtime(hass)
    rt._restore({"settings": {"predictive_control": "future-stage"}})
    assert not rt.approved_stages
