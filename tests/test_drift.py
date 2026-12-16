import math

import pytest

from custom_components.adaptive_comfort.core.drift import (
    HEAD_NOISE_K,
    LEGACY_MAX_COUNT,
    PRIOR_SIGMA_K,
    DriftEstimator,
    RoomReading,
    fuse_room_readings,
    head_room_reading,
)
from custom_components.adaptive_comfort.core.types import (
    STATE_COOLING,
    STATE_HEATING,
    STATE_STANDBY,
    HeadObservation,
)


def test_learns_per_state_offsets():
    est = DriftEstimator(alpha=0.2)
    # Idle head reads 1.5 K high (electronics), running head reads true.
    for _ in range(50):
        est.update(STATE_STANDBY, 23.5, 22.0)
        est.update(STATE_COOLING, 22.05, 22.0)
    assert abs(est.offset(STATE_STANDBY) - 1.5) < 0.1
    assert abs(est.offset(STATE_COOLING) - 0.05) < 0.1


def test_unobserved_state_borrows_nothing():
    """Plan S4: a heating head with only cooling history read 19 °C as 11 °C."""
    est = DriftEstimator()
    for _ in range(20):
        est.update(STATE_COOLING, 14.0, 22.0)  # supply air: internal 8 K low
    assert est.offset(STATE_HEATING) == 0.0
    heating = est.estimate(STATE_HEATING)
    assert heating.offset_k == 0.0 and heating.support == 0
    assert heating.sigma_k == PRIOR_SIGMA_K  # honest: no knowledge


def test_no_data_returns_zero_offset():
    est = DriftEstimator()
    assert est.offset(STATE_STANDBY) == 0.0


def test_roundtrip_persistence():
    est = DriftEstimator()
    est.update(STATE_STANDBY, 23.0, 22.0)
    restored = DriftEstimator.from_dict(est.to_dict())
    assert restored.offsets == est.offsets


# -- phase relaxation and paired training (plan S4) ---------------------------------

T0 = 1_750_000_000.0
ROOM = 22.0


def _settled(est, state, bias, since, n=20, step=60.0, tau=None):
    """Feed settled paired samples after the relaxation is over."""
    start = since + 3.0 * (tau or est.tau(state)) + step
    for k in range(n):
        est.update(state, ROOM + bias, ROOM, start + k * step)
    return start + n * step


def _relax(entry, target, age, tau):
    return target + (entry - target) * math.exp(-age / tau)


def test_transition_relaxes_from_entry_toward_target():
    est = DriftEstimator()
    est.observe_state(STATE_STANDBY, T0)
    t = _settled(est, STATE_STANDBY, 1.0, T0)
    est.observe_state(STATE_COOLING, t)
    t = _settled(est, STATE_COOLING, -3.0, t)
    est.observe_state(STATE_STANDBY, t)  # stop: entry is the last cooling sample
    tau = est.tau(STATE_STANDBY)
    early = est.estimate(STATE_STANDBY, t + 60.0)
    assert early.offset_k == pytest.approx(_relax(-3.0, 1.0, 60.0, tau), abs=1e-6)
    assert not early.settled
    late = est.estimate(STATE_STANDBY, t + 4.0 * tau)
    assert late.settled and late.offset_k == pytest.approx(1.0, abs=0.1)
    assert early.sigma_k > late.sigma_k  # transitional readings are less certain


def test_transitional_samples_train_tau_not_target():
    true_tau = 1800.0
    est = DriftEstimator()
    est.observe_state(STATE_STANDBY, T0)
    t = _settled(est, STATE_STANDBY, 1.0, T0)
    for _ in range(12):  # cooling runs, each followed by a slow standby relaxation
        est.observe_state(STATE_COOLING, t)
        t = _settled(est, STATE_COOLING, -3.0, t, n=5)
        est.observe_state(STATE_STANDBY, t)
        for k in range(1, 25):
            age = 120.0 * k
            est.update(STATE_STANDBY, ROOM + _relax(-3.0, 1.0, age, true_tau), ROOM, t + age)
        t += 3.0 * est.tau(STATE_STANDBY) + 3000.0
        t = _settled(est, STATE_STANDBY, 1.0, t - 3.0 * est.tau(STATE_STANDBY), n=3)
    assert est.offset(STATE_STANDBY) == pytest.approx(1.0, abs=0.05)
    assert est.tau(STATE_STANDBY) == pytest.approx(true_tau, rel=0.35)


def test_repeated_report_time_adds_nothing():
    est = DriftEstimator()
    est.update(STATE_STANDBY, 23.0, 22.0, T0)
    est.update(STATE_STANDBY, 27.0, 22.0, T0)  # same report re-polled
    est.update(STATE_STANDBY, 27.0, 22.0, T0 - 60.0)
    assert est.counts[STATE_STANDBY] == 1
    assert est.offset(STATE_STANDBY) == 1.0


def test_opposite_drift_per_head_is_kept_apart():
    """Two heads drifting opposite ways never average into one offset."""
    a, b = DriftEstimator(), DriftEstimator()
    for k in range(30):
        a.update(STATE_STANDBY, 23.0, 22.0, T0 + 60 * k)
        b.update(STATE_STANDBY, 21.0, 22.0, T0 + 60 * k)
    assert a.offset(STATE_STANDBY) == pytest.approx(1.0)
    assert b.offset(STATE_STANDBY) == pytest.approx(-1.0)


def test_prolonged_standby_stays_settled():
    est = DriftEstimator()
    est.observe_state(STATE_STANDBY, T0)
    _settled(est, STATE_STANDBY, 1.2, T0)
    week = est.estimate(STATE_STANDBY, T0 + 7 * 86400.0)
    assert week.settled and week.offset_k == pytest.approx(1.2, abs=0.05)


def test_legacy_offsets_restore_as_weak_targets():
    legacy = {"offsets": {STATE_COOLING: -3.0, "bogus": 1.0}, "counts": {STATE_COOLING: 500}}
    est = DriftEstimator.from_dict(legacy)
    assert est.offsets == {STATE_COOLING: -3.0}
    assert est.counts[STATE_COOLING] == LEGACY_MAX_COUNT
    est.update(STATE_COOLING, ROOM - 1.0, ROOM)  # fresh paired evidence moves it fast
    assert est.offset(STATE_COOLING) > -2.6


def test_invalid_persisted_values_are_dropped():
    data = {
        "schema": 2,
        "offsets": {STATE_STANDBY: float("nan"), STATE_COOLING: -2.0},
        "counts": {STATE_STANDBY: 3, STATE_COOLING: 4},
        "variances": {STATE_COOLING: -1.0},
        "tau_s": {STATE_COOLING: 1e9},
    }
    est = DriftEstimator.from_dict(data)
    assert set(est.offsets) == {STATE_COOLING}
    assert est.variances[STATE_COOLING] > 0.0
    assert STATE_COOLING not in est.tau_s


def test_full_roundtrip_keeps_tau_and_variance():
    est = DriftEstimator()
    for k in range(10):
        est.update(STATE_STANDBY, 23.0 + (0.2 if k % 2 else -0.2), 22.0, T0 + 60 * k)
    est.tau_s[STATE_STANDBY] = 1234.0
    restored = DriftEstimator.from_dict(est.to_dict())
    assert restored.tau_s == est.tau_s
    assert restored.variances == pytest.approx(est.variances)
    assert restored.counts == est.counts


# -- head proxies for room temperature ----------------------------------------------


def _head(entity_id, internal, action="cooling", mode="cool", observed=T0, since=T0 - 7200, **kw):
    return HeadObservation(
        entity_id, True, mode, action, observed, since, internal_c=internal, **kw
    )


def _trained(bias, state=STATE_COOLING):
    est = DriftEstimator()
    est.observe_state(state, T0 - 7200)
    for k in range(20):
        est.update(state, ROOM + bias, ROOM, T0 - 3600 + 60 * k)
    return est


def test_proxy_applies_its_own_state_offset_with_uncertainty():
    reading = head_room_reading(_head("a", 19.0), _trained(-3.0), T0, 1800.0)
    assert reading is not None
    assert reading.value_c == pytest.approx(22.0, abs=0.05)
    assert reading.sigma_k > HEAD_NOISE_K


def test_proxy_for_unobserved_state_is_uncertain_not_wrong():
    head = _head("a", 19.0, action="heating", mode="heat")
    reading = head_room_reading(head, _trained(-8.0), T0, 1800.0)
    assert reading is not None
    assert reading.value_c == 19.0  # no borrowed cooling offset (would be 27 °C)
    assert reading.sigma_k >= PRIOR_SIGMA_K


def test_missing_or_stale_head_gives_no_proxy():
    est = _trained(-3.0)
    gone = HeadObservation("a", False, "cool", None, T0, T0 - 7200)
    assert head_room_reading(gone, est, T0, 1800.0) is None
    assert head_room_reading(_head("a", 19.0, observed=T0 - 3600), est, T0, 1800.0) is None


def test_saturated_head_is_less_certain():
    est = _trained(-3.0)
    free = head_room_reading(_head("a", 19.0), est, T0, 1800.0)
    stuck = head_room_reading(_head("a", 19.0, saturated=True), est, T0, 1800.0)
    assert stuck.sigma_k > free.sigma_k


def test_mirrors_never_shrink_proxy_uncertainty():
    readings = [
        RoomReading(22.0, 0.5, T0),
        RoomReading(23.0, 0.5, T0 + 30),
        RoomReading(21.0, 1.0, T0),
    ]
    fused = fuse_room_readings(readings)
    assert fused.sigma_k == 0.5
    assert 21.9 < fused.value_c < 22.6
    assert fused.observed_ts == T0 + 30
    assert fuse_room_readings([]) is None


def test_swapped_heads_learn_each_others_offsets_independently():
    """Entity ids swapped vs rooms: each physical head keeps its own drift."""
    hot_room, cool_room = 24.0, 20.0
    a, b = DriftEstimator(), DriftEstimator()
    for k in range(30):  # head a physically sits in the warm room
        a.update(STATE_STANDBY, hot_room + 0.5, cool_room, T0 + 60 * k)
        b.update(STATE_STANDBY, cool_room + 0.5, cool_room, T0 + 60 * k)
    assert a.offset(STATE_STANDBY) == pytest.approx(4.5)
    assert b.offset(STATE_STANDBY) == pytest.approx(0.5)
    # Proxies disagree by the room difference: the fused value keeps the best sigma.
    fused = fuse_room_readings(
        [
            head_room_reading(_head("a", 24.5, "idle", observed=T0 + 1800), a, T0 + 1800, 1800.0),
            head_room_reading(_head("b", 20.5, "idle", observed=T0 + 1800), b, T0 + 1800, 1800.0),
        ]
    )
    assert fused.value_c == pytest.approx(20.0, abs=0.05)
