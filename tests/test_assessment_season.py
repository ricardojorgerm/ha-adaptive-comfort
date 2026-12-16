"""Synthetic seasons through the full passive assessment (plan §12 hardware advisory).

Each scenario streams an independent oracle house (``assessment_harness``)
minute by minute through the shared electrical debounce into
``PassiveAssessment`` and scores it on the §12 metrics:

* false alarms per 100 eligible days (notifications in a healthy season),
* detection delay in days after an injected change,
* inconclusive fraction (eligible days ending ``insufficient_evidence``),
* family-wide false alerts (any channel adverse on a day, before the
  persistence rules) and how those alerts cluster in time.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field, replace

import pytest

from custom_components.adaptive_comfort.core.assessment import PassiveAssessment
from custom_components.adaptive_comfort.core.assessment_types import (
    AssessmentConfig,
    AssessmentState,
    Verdict,
)
from custom_components.adaptive_comfort.core.response import Direction

from .assessment_harness import DAY, T0, Season, SeasonTruth, simulate

State = AssessmentState
CFG = AssessmentConfig()


@dataclass
class SeasonRun:
    assessment: PassiveAssessment
    state: dict[int, State] = field(default_factory=dict)  # end-of-day state
    eligible: set[int] = field(default_factory=set)  # days with a filed steady episode
    alerts: set[int] = field(default_factory=set)  # days with any adverse channel
    notifications: list[tuple[int, State]] = field(default_factory=list)
    unmatched: int = 0

    def observe(self, obs) -> None:
        update = self.assessment.observe(obs)
        self.state[obs.local_day] = update.status.state
        if update.notify:
            self.notifications.append((obs.local_day, update.status.state))
        if any(ep.steady for ep in update.completed):
            self.eligible.add(obs.local_day)
            changes = self.assessment.report().changes
            if any(c.verdict is Verdict.ADVERSE for c in changes):
                self.alerts.add(obs.local_day)
            self.unmatched = max(self.unmatched, max((c.unmatched for c in changes), default=0))

    # §12 metrics -----------------------------------------------------------------

    @property
    def alarms_per_100_days(self) -> float:
        """Notifications per 100 eligible days (all false in a healthy season)."""
        return 100.0 * len(self.notifications) / max(1, len(self.eligible))

    @property
    def inconclusive_fraction(self) -> float:
        days = sorted(self.eligible)
        bad = sum(1 for d in days if self.state[d] is State.INSUFFICIENT_EVIDENCE)
        return bad / max(1, len(days))

    @property
    def family_alert_fraction(self) -> float:
        return len(self.alerts) / max(1, len(self.eligible))

    @property
    def alert_clusters(self) -> list[int]:
        """Lengths of runs of consecutive alert days."""
        runs: list[int] = []
        last = None
        for day in sorted(self.alerts):
            if last is not None and day == last + 1:
                runs[-1] += 1
            else:
                runs.append(1)
            last = day
        return runs

    def detection_delay(self, injected_day: int, at_least: State) -> int | None:
        for day, state in self.notifications:
            if day >= injected_day and state.severity >= at_least.severity:
                return day - injected_day
        return None

    def summary(self, label: str) -> str:
        return (
            f"{label}: eligible days {len(self.eligible)}, alarms/100 eligible days "
            f"{self.alarms_per_100_days:.1f}, inconclusive {self.inconclusive_fraction:.2f}, "
            f"family alerts {self.family_alert_fraction:.2f}, clusters {self.alert_clusters}, "
            f"notifications {[(d, s.value) for d, s in self.notifications]}"
        )


def run_season(season: Season, configs: Sequence[AssessmentConfig] = (CFG,)) -> list[SeasonRun]:
    runs = [SeasonRun(PassiveAssessment(c)) for c in configs]
    for obs in simulate(season):
        for run in runs:
            run.observe(obs)
    return runs


def loss_from(day: int, factor: float, zones: Sequence[str] | None = None):
    def health(d: int, zone: str) -> float:
        return factor if d >= day and (zones is None or zone in zones) else 1.0

    return health


# --------------------------------------------------------------------------- healthy seasons


def test_healthy_heating_season_has_no_false_alarms(capsys):
    (run,) = run_season(Season(days=60, seed=11))
    with capsys.disabled():
        print("\n" + run.summary("healthy heat"))
    assert run.alarms_per_100_days == 0.0
    assert not any(s.is_finding for s in run.state.values())
    assert run.family_alert_fraction == 0.0
    assert run.inconclusive_fraction <= 0.3
    assert len(run.eligible) >= 55


def guests(day: int, _zone: str) -> float:
    """A week of visitors: large unmodelled internal gains the forecast cannot see."""
    return 500.0 if 30 <= day < 38 else 0.0


def test_threshold_sweep_family_alerts_and_clustering_in_a_nuisance_season(capsys):
    season = Season(
        days=60,
        direction=Direction.COOL,
        outdoor_c=31.0,
        diurnal_k=5.0,
        setpoint_c=24.0,
        nuisance_w=guests,
        seed=11,
    )
    thresholds = (0.1, 0.2, 0.3)
    configs = [replace(CFG, effect_threshold=t, exit_threshold=t / 2) for t in thresholds]
    runs = run_season(season, configs)
    with capsys.disabled():
        for t, run in zip(thresholds, runs, strict=True):
            print("\n" + run.summary(f"cool + guests week, threshold {t:.1f}"))
    default = runs[-1]
    assert default.alarms_per_100_days == 0.0  # the development criterion holds
    assert default.family_alert_fraction <= 0.05
    family = [r.family_alert_fraction for r in runs]
    assert family == sorted(family, reverse=True)  # lower thresholds only add alerts
    assert runs[0].notifications  # and do produce false findings here
    for run in runs:
        # a room-level nuisance never escalates to equipment review (coil unchanged)
        assert not any(s is State.SYSTEM_REVIEW for _, s in run.notifications)
        # false alerts cluster on the nuisance, they are not spread over the season
        assert all(28 <= d <= 46 for d in run.alerts)
    (heat, cool) = default.assessment.report().cop
    assert heat.estimate is None and cool.estimate is not None


def test_cop_estimate_matches_the_oracle_ratio_of_sums():
    truth = SeasonTruth()
    season = Season(days=20, seed=3)
    assessment = PassiveAssessment()
    for obs in simulate(season, truth):
        assessment.observe(obs)
    heat = assessment.report().cop[0]
    window = range(season.days - CFG.recent_window_days, season.days)
    oracle = sum(truth.delivered_wh[d] for d in window) / sum(
        truth.electrical_wh[d] for d in window
    )
    assert heat.estimate == pytest.approx(oracle, rel=0.08)
    lo, hi = heat.estimate_interval
    assert lo <= heat.estimate <= hi
    assert heat.measured is None and heat.scale_dependent and not heat.sensible_only


# --------------------------------------------------------------------------- injected changes


@pytest.mark.parametrize(
    "direction",
    [Direction.HEAT, Direction.COOL],
    ids=["heat", "cool"],
)
def test_global_delivery_loss_with_coil_evidence_reaches_system_review(direction, capsys):
    kw = {}
    if direction is Direction.COOL:
        kw = {"outdoor_c": 31.0, "diurnal_k": 5.0, "setpoint_c": 24.0}
    season = Season(days=36, direction=direction, health=loss_from(16, 0.6), seed=5, **kw)
    (run,) = run_season(season)
    with capsys.disabled():
        print("\n" + run.summary(f"global loss {direction.value}"))
    status = run.assessment.status()
    assert status.state is State.SYSTEM_REVIEW
    assert set(status.zones) == {"west", "east", "office"}
    delay = run.detection_delay(16, State.ROOM_RESPONSE_CHANGE)
    assert delay is not None and delay <= 7
    assert run.detection_delay(16, State.SYSTEM_REVIEW) <= 9
    assert status.onset_day is not None and 14 <= status.onset_day <= 19
    assert all(d >= 16 for d, _ in run.notifications)  # nothing before the change
    with capsys.disabled():
        print(f"detection delay {delay} d, onset day {status.onset_day}")


def test_global_loss_without_coil_telemetry_stays_a_room_change():
    (run,) = run_season(Season(days=36, health=loss_from(16, 0.6), coil=False, seed=5))
    status = run.assessment.status()
    assert status.state is State.ROOM_RESPONSE_CHANGE
    assert not any(s is State.SYSTEM_REVIEW for _, s in run.notifications)
    assert any("without a distinct equipment-side channel" in r for r in status.reasons)


def test_one_weak_room_with_healthy_coil_is_a_room_finding(capsys):
    season = Season(
        days=36, health=loss_from(16, 0.5, ["west"]), coil_health=lambda d, z: 1.0, seed=8
    )
    (run,) = run_season(season)
    with capsys.disabled():
        print("\n" + run.summary("one weak room"))
    status = run.assessment.status()
    assert status.state is State.ROOM_RESPONSE_CHANGE
    assert status.zones == ("west",)
    assert any("coil response unchanged" in r for r in status.reasons)
    assert run.detection_delay(16, State.ROOM_RESPONSE_CHANGE) <= 7
    # the healthy room now starts from conditions the reference never saw:
    # those comparisons are rejected and counted, never extrapolated
    assert run.unmatched > 0


def test_load_contamination_is_a_measurement_problem_not_a_room(capsys):
    season = Season(
        days=36, contamination_w=lambda d: 900.0 if d >= 16 else 0.0, counter=True, seed=9
    )
    (run,) = run_season(season)
    with capsys.disabled():
        print("\n" + run.summary("load contamination"))
    report = run.assessment.report()
    assert report.status.state is State.MEASUREMENT_SUSPECT
    assert "meter_counter_disagreement" in report.integrity_issues
    assert not run.notifications  # a meter problem is shown, never notified as equipment
    assert State.MEASUREMENT_SUSPECT in run.state.values()
    assert not any(s.severity >= 2 for s in run.state.values())


def test_seasonal_drift_extends_the_reference_without_alarms(capsys):
    season = Season(days=50, outdoor_c=0.0, drift_k_per_day=0.3, seed=13)
    (run,) = run_season(season)
    with capsys.disabled():
        print("\n" + run.summary("seasonal drift"))
    assert not run.notifications
    (ref,) = run.assessment.report().references
    assert ref.to_day is not None and ref.to_day >= 30  # coverage followed the season
    assert ref.days >= 20


def test_recovery_clears_after_fresh_days(capsys):
    def health(d: int, _zone: str) -> float:
        return 0.55 if 14 <= d < 26 else 1.0

    (run,) = run_season(Season(days=46, health=health, seed=17))
    with capsys.disabled():
        print("\n" + run.summary("recovery"))
    events = [h["event"] for h in run.assessment.report().history]
    assert "enter" in events and events[-1] == "recover"
    recovered_day = min(d for d in run.state if d > 26 and run.state[d] is State.NO_DETECTED_CHANGE)
    assert recovered_day - 26 >= CFG.recovery_days - 1
    assert run.assessment.status().state is State.NO_DETECTED_CHANGE


def test_permanently_weak_plant_is_not_detectable_from_its_own_reference():
    (run,) = run_season(Season(days=30, health=lambda d, z: 0.6, seed=19))
    assert not run.notifications
    assert run.assessment.status().state is State.NO_DETECTED_CHANGE
    assert not any(r.health_verified for r in run.assessment.report().references)


def test_low_support_season_is_inconclusive():
    (run,) = run_season(Season(days=5, seed=29))
    status = run.assessment.status()
    assert status.state is State.INSUFFICIENT_EVIDENCE and status.reasons
    assert run.inconclusive_fraction == 1.0


def test_stale_finding_keeps_its_state_and_cannot_recover():
    season = Season(days=34, health=loss_from(14, 0.55), gap_days=tuple(range(26, 34)), seed=31)
    (run,) = run_season(season)
    status = run.assessment.status(T0 + 34 * DAY)
    assert status.state.is_finding and status.stale
    assert "recover" not in [h["event"] for h in run.assessment.report().history]
