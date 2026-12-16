"""Coupled forecast outcomes require matching sibling actions throughout."""

from dataclasses import replace

import pytest

from custom_components.adaptive_comfort.core.predictor import (
    OFF,
    Action,
    EventKey,
    EventKind,
    Forecast,
    Observation,
    Outcome,
    Phase,
    PredictorScorer,
    StratumKey,
    ZonePlan,
)
from custom_components.adaptive_comfort.core.response import Direction, ZoneMode

HEAT = Action(ZoneMode.CONDITION, Direction.HEAT, -1.0)
RUN = ZonePlan.hold(HEAT, plant_on=True)


def _forecast(*siblings: tuple[str, Action]) -> Forecast:
    return Forecast(
        "bed",
        0.0,
        20.0,
        ((300.0, 21.0), (900.0, 22.0)),
        RUN,
        Phase.RUN,
        Direction.HEAT,
        siblings=siblings,
    )


def _key(horizon: int) -> StratumKey:
    return StratumKey("bed", Phase.RUN, Direction.HEAT, horizon)


def test_joint_plan_scores_with_action_evidence_even_without_sibling_temperature():
    scorer = PredictorScorer()
    assert scorer.register(_forecast(("hall", OFF), ("office", HEAT)))
    scores = []
    for offset in range(60, 901, 60):
        scores.extend(
            scorer.observe(
                offset,
                {
                    "bed": Observation(20.0 + offset / 450.0, HEAT, True),
                    "hall": Observation(None, OFF),
                    "office": Observation(None, HEAT),
                },
            )
        )
    assert [score.key.horizon_min for score in scores] == [5, 15]
    assert scorer.event_stats(EventKey("bed", Phase.RUN, Direction.HEAT, EventKind.RESPONSE))


@pytest.mark.parametrize(
    ("sibling", "outcome"),
    [
        (None, Outcome.UNVERIFIED),
        (Observation(None, None), Outcome.UNVERIFIED),
        (Observation(None, replace(HEAT, depth_k=None)), Outcome.UNVERIFIED),
        (Observation(None, OFF), Outcome.INTERRUPTED),
        (Observation(None, replace(HEAT, depth_k=-0.5)), Outcome.INTERRUPTED),
        (Observation(None, replace(HEAT, direction=Direction.COOL)), Outcome.INTERRUPTED),
    ],
)
def test_one_missing_or_incompatible_sibling_sample_resolves_only_open_horizons(
    sibling: Observation | None, outcome: Outcome
):
    scorer = PredictorScorer()
    assert scorer.register(_forecast(("office", HEAT)))
    first = {"bed": Observation(20.5, HEAT, True), "office": Observation(None, HEAT)}
    for offset in range(60, 301, 60):
        scorer.observe(offset, first)
    later = {"bed": Observation(20.6, HEAT, True)}
    if sibling is not None:
        later["office"] = sibling
    assert scorer.observe(360.0, later) == []
    assert scorer.outcomes(_key(5)) == {Outcome.SCORED: 1}
    assert scorer.outcomes(_key(15)) == {outcome: 1}
    assert scorer.open_count() == 0
    assert (
        scorer.event_stats(EventKey("bed", Phase.RUN, Direction.HEAT, EventKind.RESPONSE)) is None
    )


def test_conditions_apply_during_target_zone_settling():
    scorer = PredictorScorer()
    assert scorer.register(_forecast(("office", OFF)))
    scorer.observe(60.0, {"bed": Observation(20.0, HEAT, True), "office": Observation(None, HEAT)})
    assert scorer.outcomes(_key(5)) == {Outcome.INTERRUPTED: 1}


def test_deduplication_includes_sibling_conditions_independent_of_order():
    scorer = PredictorScorer()
    assert scorer.register(_forecast(("hall", OFF), ("office", HEAT)))
    assert not scorer.register(_forecast(("office", HEAT), ("hall", OFF)))
    assert scorer.register(_forecast(("hall", OFF), ("office", OFF)))


def test_omitting_conditions_keeps_target_only_scoring():
    scorer = PredictorScorer()
    assert scorer.register(_forecast())
    for offset in range(60, 301, 60):
        scorer.observe(offset, {"bed": Observation(20.5, HEAT, True)})
    assert scorer.outcomes(_key(5)) == {Outcome.SCORED: 1}
