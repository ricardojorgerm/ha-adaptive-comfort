"""Whole winter and summer days in a house shaped like a real one.

The bounds are the results of the earlier rule-based controller in the same
house, weather and seeds. A change may not trade comfort for fewer starts, nor
energy for comfort, without someone deciding so.
"""

import pytest

from custom_components.adaptive_comfort.core.simulator import COOL, HEAT
from tests.field_days import field_house, field_loop

DAY_S = 86400.0
TARGET = {HEAT: 22.5, COOL: 24.0}


def day(season, outdoor, seed):
    start = {HEAT: 22.2, COOL: 24.2}[season]
    loop = field_loop(
        field_house(outdoor=outdoor, start_c=start, seed=seed),
        t_rm={HEAT: 14.4, COOL: 26.0}[season],
        hvac_mode=season,
        target=TARGET[season],
        min_cool_draw_w=230.0,
    )
    loop.run(DAY_S)
    target = TARGET[season]
    loop.bands = [(0.0, {z: (target - 0.6, target + 0.6) for z in loop.zones})]
    return loop.score()


@pytest.mark.parametrize(
    ("season", "outdoor", "kwh", "kh_outside"),
    [(HEAT, 13.5, 10.19, 3.33), (HEAT, 3.0, 30.97, 2.68), (COOL, 31.0, 9.31, 8.98)],
)
def test_a_day_costs_no_more_and_is_no_less_comfortable(season, outdoor, kwh, kh_outside):
    scores = [day(season, outdoor, seed) for seed in range(3)]
    energy = sum(s.energy_wh for s in scores) / 3000.0
    outside = sum(s.kh_outside for s in scores) / 3.0
    assert energy <= kwh * 1.02
    assert outside <= kh_outside
