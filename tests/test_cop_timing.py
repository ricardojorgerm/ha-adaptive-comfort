"""A deferred start has no bank to protect once better COP is no longer ahead."""

import pytest

from custom_components.adaptive_comfort.core import cop_timing
from custom_components.adaptive_comfort.core.types import MODE_COOL, MODE_HEAT, ControllerState
from tests.test_cop_widen import snap


@pytest.mark.parametrize(
    ("mode", "temp", "outdoor", "ahead", "now_band", "later_band"),
    [
        (MODE_COOL, 24.0, 31.0, 24.0, "hot", "mild"),
        (MODE_HEAT, 22.0, 24.0, 31.0, "mild", "hot"),
    ],
)
def test_defer_releases_outside_base_band_when_advantage_ends(
    mode, temp, outdoor, ahead, now_band, later_band
):
    state = ControllerState()

    def update(ratio):
        sample = snap(outdoor, [ahead], {now_band: 1.0, later_band: ratio}, temp=temp, mode=mode)
        return cop_timing._update_cop_widen(state, sample, mode, {"z1": 23.0}, sample.zones)

    assert update(1.4) == (cop_timing.COP_WIDEN_MAX_K, "defer")
    assert update(1.2) == (cop_timing.COP_WIDEN_MAX_K, "defer")
    assert update(1.1) == (0.0, "none")
    assert state.cop_widen_mode is None
