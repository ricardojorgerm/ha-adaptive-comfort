"""Learning which way of running costs less: always recording, trying only to fill gaps."""

import pytest

from custom_components.adaptive_comfort.core.strategy import (
    CONTINUOUS,
    CYCLING,
    RETRY_S,
    StrategyLedger,
)

DAY = 86400.0


def live(ledger, days, cost, *, outdoor=12.0, start=0, preferred=CONTINUOUS, comfort=None):
    """Whole days: ``cost`` is Wh per hour of each strategy, ``comfort`` its share in band."""
    picked = []
    for day in range(start, start + days):
        ts = day * DAY
        chosen = ledger.choose(str(day), ts, preferred)
        picked.append(chosen)
        inside = (comfort or {}).get(chosen, 1.0)
        for hour in range(24):
            ledger.observe_weather(1.0, outdoor, "heat")
            ledger.file(ts + hour * 3600.0, 1.0, cost[chosen], 2.0 * inside, 2.0)
    return picked


@pytest.mark.parametrize("cheap", [CONTINUOUS, CYCLING])
@pytest.mark.parametrize("preferred", [CONTINUOUS, CYCLING])
def test_both_are_tried_then_the_cheaper_one_runs(cheap, preferred):
    cost = {CONTINUOUS: 400.0, CYCLING: 400.0} | {cheap: 300.0}
    picked = live(StrategyLedger(), 14, cost, preferred=preferred)
    assert picked[0] == preferred
    assert set(picked[:7]) == {CONTINUOUS, CYCLING}
    assert set(picked[8:]) == {cheap}


def test_a_small_difference_leaves_the_owners_preference():
    picked = live(StrategyLedger(), 14, {CONTINUOUS: 400.0, CYCLING: 390.0})
    assert set(picked[8:]) == {CONTINUOUS}


def test_savings_that_leave_rooms_outside_their_band_do_not_count():
    comfort = {CONTINUOUS: 1.0, CYCLING: 0.9}
    picked = live(StrategyLedger(), 14, {CONTINUOUS: 400.0, CYCLING: 300.0}, comfort=comfort)
    assert set(picked[8:]) == {CONTINUOUS}


def test_a_verdict_belongs_to_its_weather_and_is_rechecked():
    ledger = StrategyLedger()
    live(ledger, 14, {CONTINUOUS: 400.0, CYCLING: 300.0})
    assert ledger.choose("20", 20 * DAY, CONTINUOUS) == CYCLING
    late = RETRY_S / DAY + 20
    assert ledger.choose("late", late * DAY, CONTINUOUS) == CONTINUOUS  # tried once more
    ledger.outdoor_c = 0.0  # never seen: nothing is assumed from milder days
    assert ledger.choose("cold", late * DAY, CONTINUOUS) == CONTINUOUS


def test_the_choice_only_changes_with_the_day_and_survives_a_restart():
    ledger = StrategyLedger()
    live(ledger, 5, {CONTINUOUS: 400.0, CYCLING: 300.0})
    restored = StrategyLedger.from_dict(ledger.to_dict())
    assert restored == ledger
    for preferred in (CONTINUOUS, CYCLING):
        assert restored.choose(ledger.chosen_day, 0.0, preferred) == ledger.chosen
    with pytest.raises(ValueError):
        StrategyLedger.from_dict({"tallies": {"k": {"hours": float("nan")}}})


def test_without_outdoor_temperature_nothing_is_filed_or_chosen():
    ledger = StrategyLedger()
    assert set(live(ledger, 10, {CONTINUOUS: 4.0, CYCLING: 3.0}, outdoor=None)) == {CONTINUOUS}
    assert ledger.tallies == {}
