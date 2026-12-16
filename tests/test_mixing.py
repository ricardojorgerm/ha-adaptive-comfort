"""Inter-room mixing is learned only when it predicts later episodes out of sample."""

import math
import random
import time
from collections.abc import Callable
from dataclasses import dataclass, replace

import pytest

from custom_components.adaptive_comfort.core.exchange import MAX_WINDOWS, ExchangeWindow
from custom_components.adaptive_comfort.core.mixing import (
    STALE_S,
    MixingStatus,
    derive_mixing,
)
from custom_components.adaptive_comfort.core.passive_fit import DEFAULT_PRIOR
from custom_components.adaptive_comfort.core.types import MODE_COOL, MODE_HEAT

TS0 = 1_767_225_600.0  # local midnight (tests use UTC local hour)
WINDOW_MIN = 5
SENSOR_STEP_K = 0.1


def no_leak(_minute: float) -> float:
    return 0.0


@dataclass(frozen=True)
class House:
    """Three rooms: the observed off room, a conditioning sibling, an unconditioned one.

    Ground truth is a coupled 1R1C network integrated per minute; the
    observer sees only 0.1 K quantized sensors, like the field.
    """

    direction: str = MODE_HEAT
    k_mix: float = 0.4  # observed room, 1/h on its volume-weighted house-other
    k_out: float = 0.12
    gain_k_h: float = 0.05
    solar_k_h: float = 0.15  # midday bump, a diurnal confounder of in-episode ramps
    sibling_rate_k_h: float = 3.0  # what the running head adds to the sibling
    room_c: float = 20.0
    sibling_c: float = 18.0
    third_c: float = 19.0
    outdoor_mean_c: float = 6.0
    outdoor_swing_k: float = 4.0
    # Equipment effect on the observed room while the sibling runs (K/h, by run minute).
    leak: Callable[[float], float] = no_leak
    k_mix_after: float | None = None  # the house changes half-way (e.g. a door taken off)
    alternate: bool = False  # shoulder season: the sibling alternates heat and cool

    def outdoor(self, hour: float) -> float:
        return self.outdoor_mean_c + self.outdoor_swing_k * math.sin(2 * math.pi * (hour - 9) / 24)


V_SIB, V_THIRD = 40.0, 40.0


def simulate(house: House, episodes: int = 24, seed: int = 1) -> list[ExchangeWindow]:
    rng = random.Random(seed)
    room, sib, third = house.room_c, house.sibling_c, house.third_c
    windows: list[ExchangeWindow] = []
    minute = 0
    quant = lambda t: round((t + rng.gauss(0.0, 0.02)) / SENSOR_STEP_K) * SENSOR_STEP_K  # noqa: E731

    def step(running: bool, run_minute: float, k_mix: float, sign: float) -> None:
        nonlocal room, sib, third
        hour = (minute / 60.0) % 24
        out = house.outdoor(minute / 60)
        solar = house.solar_k_h * max(0.0, math.sin(math.pi * (hour - 7) / 12))
        house_other = (V_SIB * sib + V_THIRD * third) / (V_SIB + V_THIRD)
        d_room = (
            house.k_out * (out - room)
            + k_mix * (house_other - room)
            + house.gain_k_h
            + solar
            + (sign * house.leak(run_minute) if running else 0.0)
        )
        d_sib = 0.15 * (out - sib) + 0.3 * ((room + third) / 2 - sib)
        d_sib += sign * house.sibling_rate_k_h * running
        d_third = 0.15 * (out - third) + 0.3 * ((room + sib) / 2 - third)
        room += d_room / 60
        sib += d_sib / 60
        third += d_third / 60

    for episode in range(episodes):
        direction = house.direction
        if house.alternate and episode % 2:
            direction = MODE_COOL if direction == MODE_HEAT else MODE_HEAT
        sign = 1.0 if direction == MODE_HEAT else -1.0
        k_mix = house.k_mix
        if house.k_mix_after is not None and episode >= episodes // 2:
            k_mix = house.k_mix_after
        for _ in range(rng.randint(90, 200)):  # sibling idle: unrecorded
            step(False, 0.0, k_mix, 0.0)
            minute += 1
        run = rng.randint(12, 24) * WINDOW_MIN
        run_start = minute
        # One reading per minute; adjacent windows share their boundary reading.
        readings = []
        for run_minute in range(run + 1):
            readings.append((quant(room), quant(sib), quant(third), house.outdoor(minute / 60)))
            if run_minute < run:
                step(True, run_minute, k_mix, sign)
                minute += 1
        for start in range(WINDOW_MIN, run, WINDOW_MIN):  # the first window is local settle
            window = readings[start : start + WINDOW_MIN + 1]
            mean = [sum(r[i] for r in window) / len(window) for i in range(4)]
            end_ts = TS0 + (run_start + start + WINDOW_MIN) * 60
            hour = (run_start + start + WINDOW_MIN / 2) / 60
            windows.append(
                ExchangeWindow(
                    start_ts=end_ts - WINDOW_MIN * 60,
                    end_ts=end_ts,
                    sibling_id="east",
                    direction=direction,
                    door_open=True,
                    sibling_door_open=True,
                    local_hour=hour % 24,
                    room_c=mean[0],
                    sibling_c=mean[1],
                    outdoor_c=mean[3],
                    house_other_c=(V_SIB * mean[1] + V_THIRD * mean[2]) / (V_SIB + V_THIRD),
                    room_change_k=window[-1][0] - window[0][0],
                    sibling_change_k=window[-1][1] - window[0][1],
                    solar_scale=1.0,
                    rain_sink_k_per_h=0.0,
                )
            )
    return windows[-MAX_WINDOWS:]


def derive(windows, **kwargs):
    kwargs.setdefault("now", windows[-1].end_ts + 60)
    return derive_mixing(windows, door_open=True, **kwargs)


WINTER = House()
SUMMER = House(
    direction=MODE_COOL,
    k_mix=0.35,
    k_out=0.1,
    gain_k_h=0.1,
    room_c=26.5,
    sibling_c=28.0,
    third_c=27.0,
    outdoor_mean_c=29.0,
    outdoor_swing_k=5.0,
)
# Shoulder season: the sibling heats in the morning and cools in the afternoon.
SHOULDER = House(alternate=True, outdoor_mean_c=16.0, room_c=21.0, sibling_c=21.0, third_c=21.0)
SEEDS = (1, 2, 3)


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("house", [WINTER, SUMMER, SHOULDER], ids=["heat", "cool", "both"])
def test_cold_start_recovers_true_mixing_from_default_prior(house, seed):
    """True k_mix differs from the default prior (0.15) and from quiet-fit k_out."""
    windows = simulate(house, seed=seed)
    assert all(w.valid() for w in windows)
    result = derive(windows)
    assert result.status is MixingStatus.IMPROVES, result.diagnostics()
    assert result.reasons == ()
    assert result.k_mix_h == pytest.approx(house.k_mix, abs=0.06)
    assert result.k_mix_sd_h < 0.05
    assert result.skill_vs_null > 0.3
    assert result.wins_vs_null > result.test_episodes / 2
    assert result.supplies_prior(windows[-1].end_ts)
    assert not result.supplies_prior(windows[-1].end_ts - 1)
    assert not result.supplies_prior(windows[-1].end_ts + STALE_S + 1)


def test_current_value_already_right_is_consistent_not_an_improvement():
    windows = simulate(WINTER)
    prior = list(DEFAULT_PRIOR)
    prior[1] = WINTER.k_mix
    result = derive(windows, prior_theta=prior)
    assert result.status is MixingStatus.CONSISTENT, result.diagnostics()
    assert result.validated
    assert not result.supplies_prior(windows[-1].end_ts)
    assert result.k_mix_h == pytest.approx(WINTER.k_mix, abs=0.06)


@pytest.mark.parametrize("seed", SEEDS)
def test_warmer_room_warming_while_sibling_heats_is_not_mixing(seed):
    """Field case: West warmed in most windows although warmer than East (heating).

    The heat reaches West from East's equipment (a duct, a shared wall), not
    by air exchange along the contrast. The episode drift absorbs it; the
    weak contrast swing that remains cannot carry a k_mix.
    """
    house = replace(
        WINTER,
        k_mix=0.03,
        room_c=22.5,
        sibling_c=17.0,
        third_c=19.5,
        sibling_rate_k_h=1.2,
        leak=lambda _minute: 0.8,
    )
    result = derive(simulate(house, seed=seed))
    assert result.opposing_windows > 5 * result.supporting_windows
    assert not result.validated, result.diagnostics()
    assert not result.supplies_prior(math.inf)


@pytest.mark.parametrize("seed", SEEDS)
def test_equipment_effect_toward_the_mode_is_confounded_across_directions(seed):
    """With both directions, rooms drifting toward the sibling's mode whatever
    the contrast are named, not fitted."""
    result = derive(simulate(replace(SHOULDER, leak=lambda _minute: 0.8), seed=seed))
    assert result.status is MixingStatus.CONFOUNDED, result.diagnostics()
    assert "direction_driven" in result.reasons
    assert result.directional_excess_k_h == pytest.approx(0.8, abs=0.15)


@pytest.mark.parametrize("seed", SEEDS)
def test_leak_ramping_with_the_run_is_not_mistaken_for_mixing(seed):
    """An equipment effect that grows with run time bends each trajectory like
    a rising house-other temperature; the episode levels contradict it."""
    house = replace(WINTER, k_mix=0.0, leak=lambda minute: min(minute / 60.0, 1.0))
    result = derive(simulate(house, seed=seed))
    assert result.k_mix_h > 1.0  # the within fit alone would be fooled
    assert result.status is MixingStatus.CONFOUNDED, result.diagnostics()
    assert "levels_disagree" in result.reasons


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("house", [WINTER, SUMMER], ids=["heat", "cool"])
def test_no_true_mixing_fails_holdout(house, seed):
    result = derive(simulate(replace(house, k_mix=0.0), seed=seed))
    assert result.status is MixingStatus.FAILED_HOLDOUT, result.diagnostics()
    assert result.k_mix_h < 0.05
    assert "no_skill_vs_null" in result.reasons


@pytest.mark.parametrize("seed", SEEDS)
def test_mixing_that_stops_holding_fails_forward_validation(seed):
    """Early episodes mix strongly, later ones not at all: a fit trained on the
    past must beat no mixing in most later episodes, and does not."""
    house = replace(WINTER, k_mix=0.8, k_mix_after=0.0)
    result = derive(simulate(house, seed=seed))
    assert result.status is MixingStatus.FAILED_HOLDOUT, result.diagnostics()
    assert result.wins_vs_null <= result.test_episodes / 2


def test_contrast_that_does_not_move_is_unidentified():
    house = replace(WINTER, sibling_rate_k_h=0.0)
    result = derive(simulate(house))
    assert result.status is MixingStatus.UNIDENTIFIED, result.diagnostics()
    assert "weak_excitation" in result.reasons


def test_expired_rows_cannot_be_refreshed_by_a_few_recent_ones():
    windows = simulate(WINTER)
    later = windows[-1].end_ts + STALE_S
    recent = [
        replace(w, start_ts=w.start_ts + STALE_S, end_ts=w.end_ts + STALE_S) for w in windows[-6:]
    ]
    result = derive(windows[:-6] + recent, now=later + 60)
    assert result.status is MixingStatus.STALE, result.diagnostics()
    assert result.stale_windows == len(windows) - 6
    assert result.windows <= 6
    assert result.k_mix_h is not None  # the prior, reported but never validated
    expired = derive(windows, now=windows[-1].end_ts + STALE_S + 1)
    assert expired.status is MixingStatus.STALE
    assert expired.last_end_ts is None


def test_insufficient_evidence_and_only_admissible_windows_count():
    windows = simulate(WINTER)
    few = derive(windows[:20])
    assert few.status is MixingStatus.INSUFFICIENT
    assert "few_windows" in few.reasons
    empty = derive_mixing([], door_open=True, now=TS0)
    assert empty.status is MixingStatus.INSUFFICIENT
    assert empty.windows == empty.episodes == 0
    assert empty.k_mix_h is None
    # Out-of-range rates break episodes and are not counted.
    broken = [replace(w, room_change_k=2.0) if i % 3 == 0 else w for i, w in enumerate(windows)]
    result = derive(broken)
    assert result.windows < len(windows) * 2 / 3
    assert result.episodes == 0
    assert result.status is MixingStatus.INSUFFICIENT


def test_future_windows_and_other_door_regime_are_ignored():
    windows = simulate(WINTER)
    cut = windows[len(windows) // 2].end_ts
    past = derive(windows, now=cut)
    assert past.last_end_ts <= cut
    assert past == derive([w for w in windows if w.end_ts <= cut], now=cut)
    closed = derive_mixing(windows, door_open=False, now=windows[-1].end_ts)
    assert closed.status is MixingStatus.INSUFFICIENT
    assert closed.windows == 0


def test_input_order_does_not_matter():
    windows = simulate(SUMMER)
    shuffled = list(windows)
    random.Random(3).shuffle(shuffled)
    assert derive(shuffled, now=windows[-1].end_ts + 60) == derive(windows)


def test_full_history_cost_is_bounded():
    windows = simulate(WINTER, episodes=40)
    assert len(windows) == MAX_WINDOWS
    started = time.perf_counter()
    derive(windows)
    assert time.perf_counter() - started < 1.0


def test_prior_must_be_in_theta_convention():
    windows = simulate(WINTER, episodes=2)
    with pytest.raises(ValueError):
        derive(windows, prior_theta=(0.2, 0.1))
    with pytest.raises(ValueError):
        derive(windows, prior_std=(0.0,) * 7)


def test_diagnostics_are_plain_rounded_data():
    diag = derive(simulate(WINTER)).diagnostics()
    assert diag["status"] == "improves"
    assert diag["reasons"] == []
    assert diag["episodes"] >= diag["test_episodes"] >= 3
    assert all(not isinstance(v, float) or v == round(v, 4) for v in diag.values())
