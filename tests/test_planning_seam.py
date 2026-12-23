"""The planner inside ``controller.tick``: shadow is inert, authority is earned per zone.

A small relaxing forecaster stands in for the house model so the planner's
choice is known: a hot room recovering on its own, which a minimum cooling
run would push through the far edge.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from itertools import pairwise

import pytest

from custom_components.adaptive_comfort.core import controller, planning
from custom_components.adaptive_comfort.core.planning import GateReason, Stage
from custom_components.adaptive_comfort.core.predictor import EndpointStats
from custom_components.adaptive_comfort.core.types import MODE_COOL, Settings
from tests.test_controller import make_snapshot, make_zone, warmed_state

START_TIMING = frozenset({Stage.STOP_HOLD, Stage.START_TIMING})


def skill(**kw) -> EndpointStats:
    base = {
        "events": 14,
        "days": 5,
        "bias_k": 0.05,
        "mae_k": 0.12,
        "reference_mae_k": 0.30,
        "coverage": 0.82,
        "nominal_coverage": 0.8,
        "peak_error_k": 0.20,
        "reference_peak_error_k": 0.45,
        "n": 40,
    }
    return EndpointStats(**{**base, **kw})


@dataclass
class Evidence:
    """Scorer stand-in: the same evidence for every stratum."""

    stats: EndpointStats | None

    def evidence(self, key, now_ts):
        return self.stats


@dataclass
class Relaxing:
    """Free float relaxes to ``rest_c`` (tau h); a run adds ``push_k_h`` (cooling < 0)."""

    start: dict[str, float]
    rest_c: float = 22.5
    tau_h: float = 0.5
    push_k_h: float = -6.0
    scenarios: tuple[str, ...] = ("nominal",)

    def rollout(self, candidate, grid_s, scenario):
        paths = {}
        energy = 0.0
        for zid, temp in self.start.items():
            temps = [temp]
            for t0, t1 in pairwise(grid_s):
                dt_h = (t1 - t0) / 3600.0
                push = self.push_k_h if candidate.action_at(zid, t0).running else 0.0
                energy += 800.0 * dt_h * (push != 0.0)
                rest = self.rest_c + push * self.tau_h
                temps.append(rest + (temps[-1] - rest) * math.exp(-dt_h / self.tau_h))
            paths[zid] = planning.RoomPath(tuple(grid_s), tuple(temps))
        return planning.Rollout(paths=paths, energy_wh=energy)


PASSING = skill()


def planner(approved, stats=PASSING, **kw) -> planning.PlanningInputs:
    return planning.PlanningInputs(Relaxing({"hot": 23.3}), Evidence(stats), approved, **kw)


def decide(plan_inputs):
    hot = make_zone("hot", 23.3)
    snap = make_snapshot([hot], Settings(hvac_mode=MODE_COOL, weather_band_k=0.0))
    return controller.tick(snap, warmed_state([hot]), plan_inputs)


def calls(decision):
    return [(c.zone_id, c.hvac_mode, c.setpoint, c.head_depth_k) for c in decision.commands]


def test_shadow_plans_and_records_without_changing_commands():
    baseline = decide(None)
    shadow = decide(planner(frozenset()))
    assert calls(baseline) == calls(shadow) and calls(baseline)  # the nick starts a run
    assert shadow.diag["want"] == baseline.diag["want"]
    assert shadow.planning_review is not None
    record = shadow.diag["planning"]
    assert record["committed"] == {} and record["shadow"] != record["baseline"]
    assert "planning" not in baseline.diag and baseline.planning_review is None


def test_authorized_stage_commits_the_planners_choice():
    decision = decide(planner(START_TIMING))
    assert decision.diag["planning"]["committed"] == {"hot": False}
    assert decision.commands == []
    assert decision.diag["plan_id"] == decision.planning_review.result.plan_id


@pytest.mark.parametrize(
    ("stats", "reason"),
    [(skill(events=3), GateReason.FEW_EVENTS), (None, GateReason.MISSING)],
)
def test_failing_evidence_withdraws_to_the_conservative_path(stats, reason):
    decision = decide(planner(START_TIMING, stats))
    assert calls(decision) == calls(decide(None))
    withdrawn = decision.diag["planning"]["withdrawn"]["hot"]
    assert reason.value in withdrawn[Stage.START_TIMING.value]
    assert decision.diag["planning"]["committed"] == {}


def test_adapter_faults_withhold_every_stage_with_their_reason():
    decision = decide(planner(START_TIMING, withheld=("delivery_pending",)))
    assert calls(decision) == calls(decide(None))
    assert decision.diag["planning"]["withdrawn"]["hot"] == {
        stage.value: ["delivery_pending"] for stage in sorted(START_TIMING)
    }


def test_reversal_tick_is_not_planned():
    hot = make_zone("hot", 23.3, head_mode="heat")
    snap = make_snapshot([hot], Settings(hvac_mode=MODE_COOL, weather_band_k=0.0))
    decision = controller.tick(snap, warmed_state([hot]), planner(START_TIMING))
    assert decision.diag["planning"] == {"skipped": "direction_handoff"}
    assert decision.planning_review is None
