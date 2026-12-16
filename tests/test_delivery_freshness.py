"""Observations used as acknowledgements must establish causality."""

import pytest

from custom_components.adaptive_comfort.core.heads import (
    Delivery,
    DeliveryStatus,
    HeadObservation,
    HeadTarget,
    direction_interlock,
)


def test_late_old_stop_report_cannot_clear_a_newer_request():
    request = Delivery(HeadTarget("off"), "direction_stop", 7, 101).sent(103)
    old = HeadObservation("head", True, "off", "off", 102, 95)
    assert request.observed(old, 104, 0.1).status == DeliveryStatus.PENDING
    fresh = HeadObservation("head", True, "off", "off", 105, 105)
    assert request.observed(fresh, 106, 0.1).latency_s == 2


@pytest.mark.parametrize("retained", ["off", "fan_only", "heat", "cool", None])
def test_unavailable_mirror_does_not_authorize_reversal(retained):
    stale = HeadObservation("head", False, retained, None, 100, 95)
    assert not direction_interlock("heat", "heat", [stale], {}).clear
