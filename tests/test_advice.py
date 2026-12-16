"""Minimum-time advice aggregation and persistence (plan §9, §10).

The advisor only consumes diagnostic timer observations (relaxed-guard
simulations produced by ``advice.evaluate_timers``) and publishes findings.
It has no path to a command or a setting.
"""

from __future__ import annotations

import ast
from dataclasses import replace
from pathlib import Path

import pytest

from custom_components.adaptive_comfort.core import advice
from custom_components.adaptive_comfort.core.advice import (
    Finding,
    Suppression,
    TimerAdvisor,
    TimerObservation,
    UserTimer,
)
from custom_components.adaptive_comfort.core.types import MODE_COOL, MODE_HEAT

DAY = 86_400.0
T0 = 1_765_000_000.0


def obs(
    ts,
    *,
    zone="west",
    timer=UserTimer.MIN_ON,
    benefit=(0.2, 0.25, 0.3),
    solved=False,
    suppressed=(),
    direction=MODE_HEAT,
    day=None,
    step_s=60.0,
):
    return TimerObservation(
        zone_id=zone,
        ts=ts,
        day=int(ts // DAY) if day is None else day,
        timer=timer,
        direction=direction,
        configured_min=15.0 if timer is UserTimer.MIN_ON else 30.0,
        step_s=step_s,
        avoidable_kh=tuple(benefit),
        avoidable_wh=12.0,
        extra_starts=1,
        legal_alternative_solves=solved,
        next_eligible_ts=ts + 600.0,
        suppressed=frozenset(suppressed),
    )


def feed_episodes(advisor, n_days, per_day=2, ticks=5, first_day=0, **kw):
    for d in range(first_day, first_day + n_days):
        for e in range(per_day):
            start = T0 + d * DAY + e * 4 * 3600.0
            for i in range(ticks):
                advisor.observe(obs(start + 60.0 * i, **kw))


def test_one_episode_counts_once_however_many_ticks():
    advisor = TimerAdvisor()
    for i in range(30):
        advisor.observe(obs(T0 + 60.0 * i))
    (episode,) = advisor.episodes("west", UserTimer.MIN_ON)
    assert episode.constrained_s == pytest.approx(30 * 60.0)
    # Overlapping per-tick counterfactuals are not summed: the episode keeps
    # the largest benefit that held in every scenario.
    assert episode.robust_benefit_kh == pytest.approx(0.2)


def test_repeated_or_out_of_order_evaluations_are_ignored():
    advisor = TimerAdvisor()
    advisor.observe(obs(T0 + 120.0))
    advisor.observe(obs(T0 + 120.0))
    advisor.observe(obs(T0 + 60.0))
    (episode,) = advisor.episodes("west", UserTimer.MIN_ON)
    assert episode.constrained_s == pytest.approx(60.0)


def test_gap_starts_a_new_independent_episode():
    advisor = TimerAdvisor()
    advisor.observe(obs(T0))
    advisor.observe(obs(T0 + 60.0))
    advisor.observe(obs(T0 + advice.EPISODE_GAP_S + 120.0))
    assert len(advisor.episodes("west", UserTimer.MIN_ON)) == 2


def test_min_on_costly_needs_repeated_days_and_stable_benefit():
    advisor = TimerAdvisor()
    feed_episodes(advisor, n_days=2)
    (pending,) = advisor.findings(T0 + 3 * DAY)
    assert pending.finding is Finding.UNCERTAIN
    feed_episodes(advisor, n_days=3, first_day=2)
    (found,) = advisor.findings(T0 + 5 * DAY)
    assert found.finding is Finding.MIN_ON_COSTLY
    assert found.episodes >= advice.MIN_EPISODES
    assert found.days >= advice.MIN_DAYS
    # Actual constrained time is reported separately from simulated benefit.
    assert found.constrained_min == pytest.approx(found.episodes * 5.0)
    assert found.avoidable_kh_median == pytest.approx(0.2)
    assert found.extra_starts == found.episodes


def test_scenario_unstable_benefit_stays_uncertain():
    advisor = TimerAdvisor()
    # One scenario says relaxing the timer would not help: not robust.
    feed_episodes(advisor, n_days=6, benefit=(0.4, 0.3, -0.05))
    (found,) = advisor.findings(T0 + 6 * DAY)
    assert found.finding is Finding.UNCERTAIN
    assert advice.UncertainReason.UNSTABLE_BENEFIT in found.reasons


def test_legal_alternative_wins_over_timer_blame():
    advisor = TimerAdvisor()
    feed_episodes(advisor, n_days=6, solved=True)
    (found,) = advisor.findings(T0 + 6 * DAY)
    assert found.finding is Finding.LOW_OUTPUT_SUFFICIENT


def test_min_off_costly_is_independent_of_min_on():
    advisor = TimerAdvisor()
    feed_episodes(advisor, n_days=6, zone="east", timer=UserTimer.MIN_OFF)
    findings = {(f.zone_id, f.timer): f for f in advisor.findings(T0 + 6 * DAY)}
    assert findings[("east", UserTimer.MIN_OFF)].finding is Finding.MIN_OFF_COSTLY
    assert ("east", UserTimer.MIN_ON) not in findings


@pytest.mark.parametrize("reason", list(Suppression))
def test_suppressed_observations_add_no_evidence(reason):
    advisor = TimerAdvisor()
    feed_episodes(advisor, n_days=6, suppressed=(reason,))
    (found,) = advisor.findings(T0 + 6 * DAY)
    assert found.finding is Finding.UNCERTAIN
    assert found.episodes == 0
    assert advice.UncertainReason.SUPPRESSED in found.reasons


def test_latest_suppression_withholds_established_timer_advice():
    advisor = TimerAdvisor()
    feed_episodes(advisor, n_days=3)
    now = T0 + 2.5 * DAY
    assert advisor.publish(now).active[0].finding is Finding.MIN_ON_COSTLY

    advisor.observe(obs(now, suppressed=(Suppression.UNCONFIRMED_COMMAND,)))
    (suppressed,) = advisor.publish(now).active
    assert suppressed.finding is Finding.UNCERTAIN
    assert suppressed.reasons == (advice.UncertainReason.SUPPRESSED,)

    advisor.observe(obs(now + 60.0))
    assert advisor.publish(now + 60.0).active[0].finding is Finding.MIN_ON_COSTLY


def test_recovery_clears_the_finding():
    advisor = TimerAdvisor()
    feed_episodes(advisor, n_days=6)
    assert advisor.findings(T0 + 6 * DAY)[0].finding is Finding.MIN_ON_COSTLY
    # Later episodes where relaxing would not help any more.
    for d in range(6, 6 + advice.RECOVERY_EPISODES):
        for i in range(5):
            advisor.observe(obs(T0 + d * DAY + 60.0 * i, benefit=(0.0, 0.0, 0.01)))
    assert advisor.findings(T0 + 10 * DAY) == []


def test_quiet_period_clears_and_window_bounds_memory():
    advisor = TimerAdvisor()
    feed_episodes(advisor, n_days=6)
    assert advisor.findings(T0 + 6 * DAY)
    assert advisor.findings(T0 + 6 * DAY + advice.RECOVERY_QUIET_S + DAY) == []
    advisor.prune(T0 + 6 * DAY + advice.WINDOW_S + DAY)
    assert advisor.episodes("west", UserTimer.MIN_ON) == ()


def test_changes_are_deduplicated_for_notification():
    advisor = TimerAdvisor()
    feed_episodes(advisor, n_days=6)
    first = advisor.publish(T0 + 6 * DAY)
    assert [f.finding for f in first.changed] == [Finding.MIN_ON_COSTLY]
    again = advisor.publish(T0 + 6 * DAY + 60.0)
    assert again.changed == ()
    assert [f.finding for f in again.active] == [Finding.MIN_ON_COSTLY]


def test_wording_matches_plan_examples():
    advisor = TimerAdvisor()
    feed_episodes(advisor, n_days=6)
    (found,) = advisor.findings(T0 + 6 * DAY)
    text = advice.render(found, room_name="West", clock=lambda ts: "09:53")
    assert text == (
        "West often exceeds its upper band before the 15-minute minimum ends. "
        "The lowest proven output still delivers too much heat."
    )
    cool = advice.render(replace(found, direction=MODE_COOL), room_name="West", clock=str)
    assert "lower band" in cool and "too much cooling" in cool
    advisor = TimerAdvisor()
    feed_episodes(advisor, n_days=6, zone="east", timer=UserTimer.MIN_OFF)
    (off,) = advisor.findings(T0 + 6 * DAY)
    text = advice.render(off, room_name="East", clock=lambda ts: "09:53")
    assert text == (
        "East was below its band while restart was blocked. The next eligible start is at 09:53."
    )


def test_round_trip_and_rejects_corrupt_or_future_sections():
    advisor = TimerAdvisor()
    feed_episodes(advisor, n_days=6)
    data = advisor.to_dict()
    restored = TimerAdvisor.from_dict(data)
    assert restored.findings(T0 + 6 * DAY) == advisor.findings(T0 + 6 * DAY)
    corrupt = {
        "schema": advice.SCHEMA,
        "episodes": {"west|min_on": [{"start_ts": "x"}, *data["episodes"]["west|min_on"]]},
    }
    assert len(TimerAdvisor.from_dict(corrupt).episodes("west", UserTimer.MIN_ON)) == len(
        advisor.episodes("west", UserTimer.MIN_ON)
    )
    future = {**data, "schema": advice.SCHEMA + 1}
    assert TimerAdvisor.from_dict(future).findings(T0 + 6 * DAY) == []
    assert TimerAdvisor.from_dict({"episodes": "garbage"}).findings(T0) == []


def test_advice_module_has_no_actuation_path():
    source = Path(advice.__file__).read_text()
    tree = ast.parse(source)
    names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
    names |= {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    assert not names & {"Command", "Decision", "tick", "ControllerState"}
