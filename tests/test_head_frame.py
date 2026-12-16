"""The one room→device translation (plan A9, S5): per-head frozen holds."""

import pytest

from custom_components.adaptive_comfort.core.heads import HeadObservation, HeadTarget
from custom_components.adaptive_comfort.core.types import (
    MODE_COOL,
    MODE_FAN,
    MODE_HEAT,
    MODE_OFF,
    Command,
)
from custom_components.adaptive_comfort.head_frame import (
    REANCHOR_EPS_K,
    DeviceLimits,
    annotate,
    translate,
)

LIMITS = DeviceLimits(modes=frozenset({"off", "cool", "heat", "fan_only"}))


def obs(internal, selected="cool", sp=None, eid="climate.a"):
    return HeadObservation(eid, True, selected, None, 0.0, 0.0, internal, sp)


def hold(mode, depth):
    return Command("z", mode, 23.0, "park", head_depth_k=depth)


def test_entry_freezes_each_head_at_its_own_internal():
    """Two heads at 20 and 24 °C entering +1 K cool hold → 21 and 25 °C."""
    command = hold(MODE_COOL, 1.0)
    targets = [translate(command, obs(t), None, LIMITS, 23.0) for t in (20.0, 24.0)]
    assert [t.device_sp_c for t in targets] == [21.0, 25.0]
    assert all(t.frozen and t.depth_k == 1.0 for t in targets)


@pytest.mark.parametrize(("mode", "sign"), [(MODE_COOL, 1.0), (MODE_HEAT, -1.0)])
def test_unchanged_depth_ignores_a_moving_internal(mode, sign):
    first = translate(hold(mode, 1.5), obs(20.0, mode), None, LIMITS, 23.0)
    again = translate(
        hold(mode, 1.5), obs(18.0 if mode == MODE_COOL else 22.0, mode), first, LIMITS, 23.0
    )
    assert first.device_sp_c == 20.0 + sign * 1.5
    assert again.device_sp_c == first.device_sp_c


@pytest.mark.parametrize(("mode", "step"), [(MODE_COOL, 0.5), (MODE_HEAT, -0.5)])
def test_depth_step_moves_each_frozen_reference_by_delta(mode, step):
    refs = [HeadTarget(mode, 21.0, 1.0), HeadTarget(mode, 25.0, 1.0)]
    moved = [translate(hold(mode, 1.5), obs(10.0, mode), ref, LIMITS, 23.0) for ref in refs]
    assert [t.device_sp_c for t in moved] == [21.0 + step, 25.0 + step]
    back = [translate(hold(mode, 0.5), obs(10.0, mode), ref, LIMITS, 23.0) for ref in refs]
    assert [t.device_sp_c for t in back] == [21.0 - step, 25.0 - step]


def test_opposite_mode_reference_is_not_reused():
    cool_ref = HeadTarget(MODE_COOL, 21.0, 1.0)
    target = translate(hold(MODE_HEAT, 1.0), obs(20.0, "heat"), cool_ref, LIMITS, 23.0)
    assert target.device_sp_c == 19.0


def test_hold_without_internal_or_reference_never_uses_drift_fallback():
    assert translate(hold(MODE_COOL, 1.0), obs(None), None, LIMITS, 23.0) is None
    ref = HeadTarget(MODE_COOL, 21.0, 1.0)
    assert translate(hold(MODE_COOL, 1.0), obs(None), ref, LIMITS, 23.0).device_sp_c == 21.0


@pytest.mark.parametrize(("mode", "expected"), [(MODE_COOL, 19.5), (MODE_HEAT, 20.5)])
def test_chase_reanchors_on_the_live_internal(mode, expected):
    command = Command("z", mode, 23.0, "demand", track_delta=0.5)
    assert translate(command, obs(20.0, mode), None, LIMITS, 23.0).device_sp_c == expected
    signed = Command("z", mode, 23.0, "demand", head_depth_k=-0.5)
    assert translate(signed, obs(20.0, mode), None, LIMITS, 23.0).device_sp_c == expected


def test_depthless_or_internal_less_chase_uses_the_drift_fallback():
    plain = Command("z", MODE_COOL, 23.0, "demand")
    assert translate(plain, obs(20.0), None, LIMITS, 20.5).device_sp_c == 20.5
    chase = Command("z", MODE_COOL, 23.0, "demand", head_depth_k=-0.5)
    fallback = translate(chase, obs(None), None, LIMITS, 20.5)
    assert fallback.device_sp_c == 20.5 and fallback.depth_k is None


def test_off_and_fan_targets():
    assert translate(Command("z", MODE_OFF, None, "off"), obs(20.0), None, LIMITS, 0.0) == (
        HeadTarget(MODE_OFF)
    )
    fan = Command("z", MODE_FAN, None, "fan_assist")
    assert translate(fan, obs(20.0), None, LIMITS, 0.0) == HeadTarget(MODE_FAN)
    assert translate(fan, obs(20.0), None, DeviceLimits(modes=frozenset({"cool"})), 0.0) is None


def test_saturation_is_flagged_per_head():
    deep = Command("z", MODE_COOL, 23.0, "demand", head_depth_k=-2.5)
    low = translate(deep, obs(17.0), None, LIMITS, 23.0)
    assert low.device_sp_c == LIMITS.min_c and low.saturated
    assert not translate(deep, obs(24.0), None, LIMITS, 23.0).saturated


def test_opposite_device_errors_each_flag_reanchor():
    """+2 and -2 K errors average to zero; each head is due on its own."""
    target = HeadTarget(MODE_COOL, 19.5, -0.5)
    high = annotate(obs(20.0, sp=21.5), target, LIMITS)
    low = annotate(obs(20.0, sp=17.5), target, LIMITS)
    assert (high.achieved_depth_k, low.achieved_depth_k) == (1.5, -2.5)
    assert high.reanchor_due and low.reanchor_due
    near = annotate(obs(20.0, sp=19.5 + REANCHOR_EPS_K - 0.25), target, LIMITS)
    assert not near.reanchor_due


def test_frozen_hold_is_never_flagged_for_reanchor():
    frozen = HeadTarget(MODE_COOL, 21.5, 1.5)
    assert not annotate(obs(18.0, sp=21.5), frozen, LIMITS).reanchor_due


def test_heat_achieved_depth_sign():
    assert annotate(obs(21.0, "heat", sp=22.0), None, LIMITS).achieved_depth_k == -1.0
