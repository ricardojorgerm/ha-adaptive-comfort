"""HA configuration numbers keep a usable shedding hysteresis."""

from custom_components.adaptive_comfort.number import HOUSE_NUMBERS, HouseNumber
from tests.test_checkpoint import runtime


async def test_shedding_edits_keep_restore_below_start(hass):
    rt = runtime(hass)
    numbers = {d.key: HouseNumber(rt, d) for d in HOUSE_NUMBERS}
    start, restore = numbers["shed_start"], numbers["shed_restore"]
    assert restore.native_max_value == 87
    await start.async_set_native_value(60)
    assert (start.native_value, restore.native_value, restore.native_max_value) == (60, 59, 59)
    # A queued edit may have been accepted against the previous maximum.
    await restore.async_set_native_value(80)
    assert restore.native_value == 59
    await start.async_set_native_value(100)
    assert restore.native_max_value == 95
    await restore.async_set_native_value(80)
    assert restore.native_value == 80
