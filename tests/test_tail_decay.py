"""Residual decay verdicts against independent synthetic truths.

Truth: drift plus residual modes with time constants off the fit grid,
seen through a sensor with its own resolution and noise. The residual rate
still in the reading at instant t is ``Σ A/τ · exp(-t/τ)``; a settled
verdict must not hide more than the tolerance (bar rare noise).
"""

import math
import random

import pytest

from custom_components.adaptive_comfort.core.tail_decay import (
    FIT_SKIP_S,
    MIN_DWELL_S,
    RATE_TOL_K_H,
    TailDecay,
    TailReason,
)

FINE = (0.0027, 0.002)  # resolution K, noise K (a precise room sensor)
FINE_NOISY = (0.0027, 0.005)
COARSE = (0.1, 0.01)  # a common 0.1 K sensor
QUIET_MIN = 26  # 30 min off, minus ~3 min of compression run-on
INTERVAL_MIN = 5


def residual_k_per_h(modes, t_s: float) -> float:
    return abs(sum(a * 3600.0 / tau * math.exp(-t_s / tau) for a, tau in modes))


def reading(modes, drift_k_h, t_s, sensor, rng):
    resolution, noise = sensor
    true = 21.0 + drift_k_h * t_s / 3600.0 + sum(a * math.exp(-t_s / tau) for a, tau in modes)
    return round((true + rng.gauss(0.0, noise)) / resolution) * resolution


def quiet_period(modes, drift_k_h, sensor, *, minutes=QUIET_MIN, seed=0, offset_min=3):
    """One quiet period: 1 min reports, intervals judged at their close.

    Interval starts sit on the zone's own 5 min grid, ``offset_min`` before
    the plant fell silent (the compression run-on after the heads stopped).
    """
    rng = random.Random(seed)
    tail = TailDecay(0.0)
    starts = [60.0 * (INTERVAL_MIN * i - offset_min) for i in range(1, 12)]
    for k in range(1, minutes + 1):
        t = 60.0 * k
        tail.observe(t, reading(modes, drift_k_h, t, sensor, rng))
        tail.evaluate(t)
        for start in starts:
            if start + 60.0 * INTERVAL_MIN == t:
                tail.evaluate(start)
    passive = [s for s in starts if tail.settled_at(s) and s + 300.0 <= minutes * 60.0]
    return tail, passive


# Residual tails of both signs for both directions: decaying delivery after
# heating (B < 0) or cooling (B > 0), overheated / overcooled air relaxing,
# a sibling's residual arriving by mixing, and two overlapping modes.
FAST_TAILS = {
    "none": ((), -0.8),
    "heat_delivery": (((-0.1, 400.0),), -0.8),
    "cool_delivery": (((0.1, 400.0),), 0.6),
    "heat_air_relax": (((0.4, 240.0),), -0.8),
    "cool_air_relax": (((-0.4, 240.0),), 0.6),
    "sibling_mixing": (((-0.05, 840.0),), -0.5),
    "two_modes": (((-0.15, 180.0), (0.3, 420.0)), -0.6),
}


@pytest.mark.parametrize("name", FAST_TAILS)
@pytest.mark.parametrize("sensor", [FINE, FINE_NOISY, COARSE], ids=["fine", "noisy", "coarse"])
@pytest.mark.parametrize("minutes", [QUIET_MIN, 44])
def test_settled_intervals_hide_at_most_the_tolerance(name, sensor, minutes):
    modes, drift = FAST_TAILS[name]
    worst = []
    for seed in range(20):
        _, passive = quiet_period(modes, drift, sensor, minutes=minutes, seed=seed)
        worst.append(max((residual_k_per_h(modes, s) for s in passive), default=0.0))
    # A 2-sigma bound with repeated looks: rare (<= 10 %), small excesses only.
    assert sum(w > RATE_TOL_K_H for w in worst) <= 2
    assert max(worst) <= 1.6 * RATE_TOL_K_H


def test_a_precise_sensor_qualifies_short_cycles_without_a_residual():
    """The motivating case: ~26 quiet minutes per 30 min winter cycle."""
    yielded = [bool(quiet_period((), -0.8, FINE, seed=seed)[1]) for seed in range(30)]
    assert sum(yielded) >= 20
    sibling = [bool(quiet_period(((-0.05, 840.0),), -0.5, FINE, seed=s)[1]) for s in range(30)]
    assert any(sibling)


def test_a_coarse_sensor_keeps_the_fixed_settle_inside_a_short_cycle():
    for seed in range(10):
        tail, passive = quiet_period((), -0.8, COARSE, seed=seed)
        # A staircase cannot rule out a fast tail, nor tell a slow one from drift.
        assert not passive and tail.last.reason in (TailReason.RESIDUAL, TailReason.SLOW_TAIL)


@pytest.mark.parametrize("amplitude", [0.3, 0.6, -0.6])
def test_a_visible_lingering_tail_is_refused(amplitude):
    for seed in range(6):
        tail, passive = quiet_period(((amplitude, 1800.0),), -0.5, FINE, minutes=44, seed=seed)
        assert not passive
        assert tail.last.reason is TailReason.SLOW_TAIL


@pytest.mark.parametrize("amplitude,seed", [(0.3, 110), (0.6, 244)])
def test_noise_that_initially_resembles_a_fast_decay_cannot_latch(amplitude, seed):
    # These traces initially favour a two-minute decay even though the
    # simulated half-hour transient is still delivering over 0.4 K/h.
    _, passive = quiet_period(((amplitude, 1800.0),), -0.5, FINE, minutes=44, seed=seed)
    assert not passive


def test_a_large_fast_tail_waits_until_it_has_decayed():
    modes = ((2.0, 600.0),)  # 12 K/h at the stop: still above 0.1 K/h for 48 minutes
    for seed in range(6):
        tail, passive = quiet_period(modes, -0.5, FINE, minutes=44, seed=seed)
        assert not passive
        for minute in (20, 30, 40):
            verdict = tail.evaluate(60.0 * minute)
            assert verdict.reason is TailReason.RESIDUAL
            assert verdict.residual_k_per_h >= residual_k_per_h(modes, 60.0 * minute)


def test_recording_continues_after_settling_and_stays_latched_without_a_slow_tail():
    tail, _ = quiet_period((), -0.8, FINE, minutes=40)
    count, settled = tail.reports, tail.settled_ts
    tail.observe(41 * 60.0, tail._temps[-1] - 0.0135)
    assert settled is not None and tail.reports == count + 1
    assert tail.evaluate(41 * 60.0).settled and tail.settled_ts == settled


def test_a_slow_tail_a_longer_record_reveals_withdraws_the_settle():
    """Fabric under the coil: early on it looks like drift; later it does not."""
    rng = random.Random(4)
    modes = ((-0.6, 300.0), (-0.5, 2400.0))
    tail = TailDecay(0.0)
    withdrawn_at = None
    for k in range(1, 151):
        t = 60.0 * k
        tail.observe(t, reading(modes, -0.3, t, FINE, rng))
        tail.evaluate(t)
        if tail.withdrawn and withdrawn_at is None:
            withdrawn_at = t
    assert withdrawn_at is not None
    assert tail.settled_ts is None or tail.settled_ts > withdrawn_at


def test_flat_sensor_is_no_evidence():
    tail = TailDecay(0.0)
    for k in range(1, 30):
        tail.observe(60.0 * k, 21.4)
    assert tail.evaluate(29 * 60.0).reason is TailReason.FLAT
    assert tail.settled_ts is None


def test_sparse_reports_are_no_evidence():
    tail = TailDecay(0.0)
    for k in range(1, 8):
        tail.observe(240.0 * k, 21.0 - 0.01 * k)
    assert tail.evaluate(30 * 60.0).reason is TailReason.FEW_REPORTS


def test_dwell_is_a_floor_whatever_the_data():
    tail = TailDecay(0.0)
    for k in range(1, 30):
        tail.observe(20.0 * k, 21.0 - 0.0027 * k)
    assert tail.evaluate(MIN_DWELL_S - 1.0).reason is TailReason.DWELL


def test_repeated_stale_and_nonfinite_reports_are_skipped():
    tail = TailDecay(1000.0)
    tail.observe(1000.0 + FIT_SKIP_S - 1.0, 25.0)  # before the turn-over skip / pre-stop
    tail.observe(1000.0 + FIT_SKIP_S + 60.0, 21.0)
    tail.observe(1000.0 + FIT_SKIP_S + 60.0, 21.5)  # same report time
    tail.observe(1000.0 + FIT_SKIP_S + 30.0, 21.5)  # out of order
    tail.observe(1000.0 + FIT_SKIP_S + 120.0, math.nan)
    tail.observe(math.inf, 21.0)
    assert tail.reports == 1


def test_the_earliest_settled_instant_latches():
    _, passive = quiet_period((), -0.8, FINE, minutes=40)
    tail, _ = quiet_period((), -0.8, FINE, minutes=40)
    first = tail.settled_ts
    assert first is not None and passive and min(passive) >= first
    assert tail.evaluate(first + 600.0).settled and tail.settled_ts == first
    assert not tail.settled_at(first - 1.0)
    diag = tail.diagnostics()
    assert diag["settled_ts"] == first and diag["reason"] == "decayed"
