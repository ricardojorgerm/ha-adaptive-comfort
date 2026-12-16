"""Model-independent planner contracts: time grid, comfort integration, ranking, gates.

These exercise the scoring and ranking layer on explicit temperature paths so
each tier of the receding-horizon ranking (plan §7 steps 3-4) is pinned by a
case where the tier alone decides. Rollouts through the real model live in
``test_planning_model.py``.
"""

from __future__ import annotations

import math
from itertools import pairwise

import pytest

from custom_components.adaptive_comfort.core import model as M
from custom_components.adaptive_comfort.core import planning
from custom_components.adaptive_comfort.core.planning import (
    Band,
    BandSchedule,
    PlanScore,
    RoomPath,
    Stage,
    Tier,
)
from custom_components.adaptive_comfort.core.predictor import EndpointStats, Phase, StratumKey
from custom_components.adaptive_comfort.core.response import Direction
from custom_components.adaptive_comfort.core.types import MODE_COOL, MODE_HEAT

BAND = Band(21.7, 22.9)
RAILS = Band(18.8, 26.2)


# --------------------------------------------------------------------------
# Time grid (plan §7: 1 min to 30 min, 5 min to max(2 h, commitment+tail+lock),
# coarse to the 8 h arbitration horizon, split at exact transitions).
# --------------------------------------------------------------------------


def test_grid_resolution_tiers_and_exact_endpoints():
    grid = planning.decision_grid(8 * 3600.0)
    assert grid[0] == 0.0
    assert grid[-1] == 8 * 3600.0
    assert all(b > a for a, b in pairwise(grid))
    steps = [b - a for a, b in pairwise(grid)]
    fine = [s for t, s in zip(grid, steps, strict=False) if t < 1800.0]
    rest = [s for t, s in zip(grid, steps, strict=False) if t >= 1800.0]
    assert set(fine) == {60.0}
    assert set(rest) == {300.0}
    assert len(grid) <= planning.GRID_MAX_POINTS


def test_grid_is_the_model_lattice():
    window = 3 * 3600.0
    assert planning.decision_grid(window) == M.planning_grid(window, mid_until_s=window)


def test_grid_splits_at_exact_transitions_and_clamps_outside():
    grid = planning.decision_grid(
        8 * 3600.0, boundaries_s=(90.0, 2000.0, 9000.0, -5.0, 99_999.0, math.nan)
    )
    for t in (90.0, 2000.0, 9000.0):
        assert t in grid
    assert grid[0] == 0.0 and grid[-1] == 8 * 3600.0
    assert -5.0 not in grid and 99_999.0 not in grid


def test_grid_short_horizon_never_exceeds_request():
    grid = planning.decision_grid(1200.0)
    assert grid[-1] == 1200.0
    assert set(b - a for a, b in pairwise(grid)) == {60.0}


# --------------------------------------------------------------------------
# Exact K·h integration on the piecewise-linear path (including the final
# interval and band crossings inside an interval).
# --------------------------------------------------------------------------


def test_ramp_crossing_integrates_exactly():
    # 22.5 → 23.5 linearly over one hour: above hi (22.9) for the last 0.6 h,
    # triangle area 0.5 * 0.6 h * 0.6 K = 0.18 K·h.
    path = RoomPath((0.0, 3600.0), (22.5, 23.5))
    out = planning.score_room_path(path, BandSchedule.constant(BAND), RAILS, terminal_s=0.0)
    assert out.above_kh == pytest.approx(0.18)
    assert out.below_kh == 0.0
    assert out.peak_above_k == pytest.approx(0.6)
    assert out.high_c == pytest.approx(23.5)
    assert out.high_s == 3600.0


def test_refining_a_linear_path_does_not_change_the_integral():
    coarse = RoomPath((0.0, 3600.0), (22.5, 23.5))
    times = tuple(float(t) for t in range(0, 3601, 60))
    fine = RoomPath(times, tuple(22.5 + t / 3600.0 for t in times))
    schedule = BandSchedule.constant(BAND)
    a = planning.score_room_path(coarse, schedule, RAILS, terminal_s=0.0)
    b = planning.score_room_path(fine, schedule, RAILS, terminal_s=0.0)
    assert a.above_kh == pytest.approx(b.above_kh, abs=1e-9)


def test_rail_time_is_counted_beyond_the_envelope_only():
    path = RoomPath((0.0, 3600.0), (26.2, 27.2))
    out = planning.score_room_path(path, BandSchedule.constant(BAND), RAILS, terminal_s=0.0)
    assert out.rail_kh == pytest.approx(0.5)
    assert out.above_kh == pytest.approx(0.5 * (3.3 + 4.3))


def test_band_schedule_uses_contemporaneous_edges():
    # The band tightens after 30 min: only the second half is outside.
    schedule = BandSchedule(((0.0, Band(21.0, 24.0)), (1800.0, BAND)))
    path = RoomPath((0.0, 1800.0, 3600.0), (23.2, 23.2, 23.2))
    out = planning.score_room_path(path, schedule, RAILS, terminal_s=0.0)
    assert out.above_kh == pytest.approx(0.3 * 0.5)


def test_terminal_risk_charges_a_violation_just_past_the_horizon():
    # Ends at the edge heading out at 1 K/h: a horizon ending here would look
    # perfect. The terminal window charges the foreseeable excursion.
    path = RoomPath((0.0, 1800.0, 3600.0), (21.9, 22.4, 22.9))
    out = planning.score_room_path(path, BandSchedule.constant(BAND), RAILS, terminal_s=1800.0)
    assert out.above_kh == pytest.approx(0.0)
    assert out.terminal_kh == pytest.approx(0.5 * 0.5 * 0.5)
    flat = RoomPath((0.0, 3600.0), (22.9, 22.9))
    assert (
        planning.score_room_path(
            flat, BandSchedule.constant(BAND), RAILS, terminal_s=1800.0
        ).terminal_kh
        == 0.0
    )


def test_room_scoring_is_heat_cool_symmetric():
    center = 0.5 * (BAND.lo + BAND.hi)
    times = (0.0, 600.0, 1800.0, 3600.0, 7200.0)
    warm = (22.6, 23.3, 23.0, 22.2, 21.3)
    cold = tuple(2 * center - t for t in warm)
    schedule = BandSchedule.constant(BAND)
    hot = planning.score_room_path(RoomPath(times, warm), schedule, RAILS, terminal_s=900.0)
    cool = planning.score_room_path(RoomPath(times, cold), schedule, RAILS, terminal_s=900.0)
    assert hot.above_kh == pytest.approx(cool.below_kh)
    assert hot.below_kh == pytest.approx(cool.above_kh)
    assert hot.peak_above_k == pytest.approx(cool.peak_below_k)
    assert hot.high_s == cool.low_s
    assert hot.terminal_kh == pytest.approx(cool.terminal_kh)
    # Direction-relative views mirror too.
    assert planning.unmet_kh(hot, MODE_COOL) == pytest.approx(planning.unmet_kh(cool, MODE_HEAT))
    assert planning.overshoot_kh(hot, MODE_COOL) == pytest.approx(
        planning.overshoot_kh(cool, MODE_HEAT)
    )


def test_non_finite_path_is_rejected():
    with pytest.raises(ValueError):
        RoomPath((0.0, 60.0), (22.0, math.nan))
    with pytest.raises(ValueError):
        RoomPath((0.0, 0.0), (22.0, 22.0))


# --------------------------------------------------------------------------
# Ranking tiers (plan §7 step 4).
# --------------------------------------------------------------------------


def _per_scenario(value, n):
    return tuple(value) if isinstance(value, tuple) else (value,) * n


def _score(*, severe=0.0, rooms=None, weights=None, energy=0.0, starts=0, noise=0.0):
    """A score from per-room K·h; tuples give one value per common scenario."""
    rooms = rooms or {"a": 0.0}
    weights = weights or dict.fromkeys(rooms, 1.0)
    n = max((len(v) for v in (severe, energy, *rooms.values()) if isinstance(v, tuple)), default=1)
    summaries = {}
    for zid, kh in rooms.items():
        per = _per_scenario(kh, n)
        summaries[zid] = planning.RoomSummary(
            zone_id=zid,
            discomfort_kh=sum(per) / n,
            worst_kh=max(per),
            scenario_kh=per,
            rail_kh=max(_per_scenario(severe, n)),
            peak_k=0.0,
            low_c=21.0,
            low_s=0.0,
            high_c=23.0,
            high_s=0.0,
            unmet_kh=sum(per) / n,
            overshoot_kh=0.0,
            weight=weights[zid],
            occupied=True,
        )
    return PlanScore.from_rooms(
        rooms=summaries,
        rails_kh=_per_scenario(severe, n),
        energy_wh=_per_scenario(energy, n),
        starts=starts,
        direction_changes=0,
        noise_min=noise,
        wet_coil_min=0.0,
    )


def _ev(cid, score, *, current=False, baseline=False, feasible=True):
    return planning.Evaluation(
        candidate_id=cid,
        score=score,
        feasible=feasible,
        is_current=current,
        is_baseline=baseline,
    )


def test_infeasible_never_wins_even_if_perfect():
    best = _ev("illegal", _score(energy=0.0), feasible=False)
    legal = _ev("legal", _score(rooms={"a": 0.5}, energy=100.0))
    ranked = planning.rank_evaluations((best, legal))
    assert ranked.chosen.candidate_id == "legal"
    assert ranked.rejection("illegal").tier is Tier.INFEASIBLE


def test_severe_rail_risk_dominates_total_discomfort():
    rails = _ev("rails", _score(severe=0.2, rooms={"a": 0.0, "b": 0.0}))
    discomfort = _ev("discomfort", _score(rooms={"a": 0.4, "b": 0.4}))
    ranked = planning.rank_evaluations((rails, discomfort))
    assert ranked.chosen.candidate_id == "discomfort"
    assert ranked.rejection("rails").tier is Tier.SEVERE


def test_small_room_cannot_disappear_in_the_weighted_sum():
    # 'big' is weighted 4x; 'small' carries a large unweighted harm.
    weights = {"big": 4.0, "small": 0.3}
    sacrifice = _ev("sacrifice", _score(rooms={"big": 0.0, "small": 0.9}, weights=weights))
    share = _ev("share", _score(rooms={"big": 0.1, "small": 0.1}, weights=weights))
    assert sacrifice.score.weighted_kh < share.score.weighted_kh
    ranked = planning.rank_evaluations((sacrifice, share))
    assert ranked.chosen.candidate_id == "share"
    assert ranked.rejection("sacrifice").tier is Tier.WORST_ROOM


def test_energy_decides_only_inside_the_comfort_tolerance():
    cheap = _ev("cheap", _score(rooms={"a": 0.01}, energy=50.0))
    comfy = _ev("comfy", _score(rooms={"a": 0.0}, energy=400.0))
    ranked = planning.rank_evaluations((cheap, comfy))
    assert ranked.chosen.candidate_id == "cheap"
    worse = _ev("worse", _score(rooms={"a": 0.3}, energy=0.0))
    ranked = planning.rank_evaluations((worse, comfy))
    assert ranked.chosen.candidate_id == "comfy"
    assert ranked.rejection("worse").tier is Tier.WORST_ROOM


def test_efficiency_never_rescued_by_sacrificing_one_room():
    # Equal house totals and equal worst room, but 'swap' moves harm from b
    # onto a to save energy. Relative to the reference (baseline) decision,
    # room a is sacrificed for Wh, so the per-room tolerance rejects it.
    base = _ev("base", _score(rooms={"a": 0.0, "b": 0.06}, energy=500.0), baseline=True)
    swap = _ev("swap", _score(rooms={"a": 0.06, "b": 0.0}, energy=100.0))
    ranked = planning.rank_evaluations((base, swap))
    assert ranked.chosen.candidate_id == "base"
    assert ranked.rejection("swap").tier is Tier.ROOM_SACRIFICE


def test_starts_and_noise_share_energy_units():
    one_start = _ev("one", _score(energy=100.0, starts=1))
    two_starts = _ev("two", _score(energy=100.0 - planning.START_EQUIVALENT_WH / 2, starts=2))
    ranked = planning.rank_evaluations((one_start, two_starts))
    assert ranked.chosen.candidate_id == "one"
    delta = ranked.rejection("two").deltas
    assert delta["starts"] == 1
    assert delta["energy_wh"] == pytest.approx(-planning.START_EQUIVALENT_WH / 2)


def test_current_action_wins_an_uncertainty_sized_tie():
    current = _ev("current", _score(energy=(130.0, 130.0)), current=True)
    other = _ev("other", _score(energy=(100.0, 100.0)))
    # Saving 30 Wh in every common scenario decides.
    assert planning.rank_evaluations((current, other)).chosen.candidate_id == "other"
    # A saving one scenario does not confirm is a tie: keep the current action.
    noisy = _ev("current", _score(energy=(130.0, 105.0)), current=True)
    ranked = planning.rank_evaluations((noisy, other))
    assert ranked.chosen.candidate_id == "current"
    assert ranked.kept_current


def test_current_action_keeps_a_comfort_tie_the_scenarios_do_not_resolve():
    # 'switch' is better on average but worse under the second scenario.
    current = _ev("current", _score(rooms={"a": (0.30, 0.10)}), current=True)
    switch = _ev("switch", _score(rooms={"a": (0.05, 0.15)}, energy=0.0))
    ranked = planning.rank_evaluations((current, switch))
    assert ranked.chosen.candidate_id == "current"


def test_wide_current_spread_cannot_hide_a_dominated_current_action():
    # Coasting has a huge weather spread, yet conditioning is far better under
    # every common scenario: the current action must not survive on its spread.
    coast = _ev("coast", _score(severe=(2.0, 14.0), rooms={"a": (6.0, 18.0)}), current=True)
    run = _ev("run", _score(severe=(0.0, 0.5), rooms={"a": (0.2, 1.0)}, energy=900.0))
    ranked = planning.rank_evaluations((coast, run))
    assert ranked.chosen.candidate_id == "run"
    assert ranked.rejection("coast").tier is Tier.SEVERE


def test_scores_need_one_value_per_scenario():
    with pytest.raises(ValueError):
        PlanScore.from_rooms(
            rooms={},
            rails_kh=(0.0, 0.0),
            energy_wh=(1.0,),
            starts=0,
            direction_changes=0,
            noise_min=0.0,
            wet_coil_min=0.0,
        )


def test_weighted_discomfort_charges_the_upper_scenario_tail():
    score = _score(rooms={"a": (0.0, 0.2, 0.4)})
    assert score.weighted_spread_kh == pytest.approx(0.4)
    assert score.weighted_kh == pytest.approx(0.2 + planning.TAIL_WEIGHT * 0.2)
    assert [s.weighted_kh for s in score.scenarios] == [0.0, 0.2, 0.4]


def test_without_efficiency_authority_baseline_wins_comfort_ties():
    baseline = _ev("baseline", _score(energy=600.0), baseline=True)
    lean = _ev("lean", _score(energy=100.0))
    ranked = planning.rank_evaluations((baseline, lean), efficiency_authority=False)
    assert ranked.chosen.candidate_id == "baseline"
    ranked = planning.rank_evaluations((baseline, lean), efficiency_authority=True)
    assert ranked.chosen.candidate_id == "lean"


def test_ranking_is_order_independent():
    evs = (
        _ev("a", _score(rooms={"a": 0.02}, energy=90.0)),
        _ev("b", _score(rooms={"a": 0.0}, energy=95.0)),
        _ev("c", _score(rooms={"a": 0.2}, energy=10.0)),
    )
    first = planning.rank_evaluations(evs).chosen.candidate_id
    assert planning.rank_evaluations(tuple(reversed(evs))).chosen.candidate_id == first


def test_no_feasible_candidate_is_an_explicit_error():
    with pytest.raises(planning.NoFeasiblePlan):
        planning.rank_evaluations((_ev("x", _score(), feasible=False),))


# --------------------------------------------------------------------------
# Evidence gates and staged authority (plan §6 trust, §11 stage 6).
# --------------------------------------------------------------------------


def _skill(**kw):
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
    base.update(kw)
    return EndpointStats(**base)


def test_skill_gate_passes_supported_calibrated_skill():
    gate = planning.skill_gate(_skill(), half_band_k=0.6)
    assert gate.passed and gate.reasons == ()


@pytest.mark.parametrize(
    ("override", "reason"),
    [
        ({"events": 11}, planning.GateReason.FEW_EVENTS),
        ({"days": 3}, planning.GateReason.FEW_DAYS),
        ({"bias_k": -0.16}, planning.GateReason.BIASED),
        ({"mae_k": 0.31}, planning.GateReason.NO_SKILL),
        ({"coverage": 0.55}, planning.GateReason.MISCALIBRATED),
        ({"coverage": None}, planning.GateReason.MISCALIBRATED),
        ({"peak_error_k": 0.50}, planning.GateReason.PEAK_WORSE),
        ({"mae_k": math.nan}, planning.GateReason.INVALID),
    ],
)
def test_skill_gate_withholds_with_explicit_reason(override, reason):
    gate = planning.skill_gate(_skill(**override), half_band_k=0.6)
    assert not gate.passed
    assert reason in gate.reasons


def test_missing_evidence_withholds_authority():
    gate = planning.skill_gate(None, half_band_k=0.6)
    assert not gate.passed and gate.reasons == (planning.GateReason.MISSING,)


def test_stages_require_approval_evidence_and_promotion_order():
    passing = {stage: planning.GateResult.ok() for stage in Stage}
    approved = frozenset(Stage)
    assert planning.enabled_stages(approved, passing) == frozenset(Stage)
    # Not approved → never enabled, whatever the evidence says.
    assert planning.enabled_stages(frozenset(), passing) == frozenset()
    # Stop/hold evidence failing blocks every later stage (promotion order).
    failing = dict(passing)
    failing[Stage.STOP_HOLD] = planning.GateResult.withheld(planning.GateReason.FEW_DAYS)
    assert planning.enabled_stages(approved, failing) == frozenset()
    # Efficiency timing needs both start timing and coordination.
    no_coord = dict(passing)
    no_coord[Stage.COORDINATION] = planning.GateResult.withheld(planning.GateReason.NO_SKILL)
    assert planning.enabled_stages(approved, no_coord) == frozenset(
        {Stage.STOP_HOLD, Stage.START_TIMING}
    )


class _Scorer:
    """Evidence by stratum, as ``predictor.PredictorScorer.evidence`` serves it."""

    def __init__(self, evidence, *, now_ts=1_000.0):
        self.evidence_by_key = evidence
        self.now_ts = now_ts
        self.asked: list[StratumKey] = []

    def evidence(self, key, now_ts):
        assert now_ts == self.now_ts
        self.asked.append(key)
        return self.evidence_by_key(key)


def _gates(scorer, direction=MODE_HEAT):
    return planning.zone_gates(scorer, "west", direction, half_band_k=0.6, now_ts=1_000.0)


def test_zone_gates_ask_each_stage_phase_on_decision_horizons():
    scorer = _Scorer(lambda key: _skill())
    gates = _gates(scorer, MODE_COOL)
    assert all(gate.passed for gate in gates.values())
    assert set(gates) == set(Stage)
    expected = {
        StratumKey("west", phase, Direction.COOL, horizon)
        for phases in planning.STAGE_EVIDENCE.values()
        for phase in phases
        for horizon in planning.DECISION_HORIZONS_MIN
    }
    assert set(scorer.asked) == expected
    assert len(scorer.asked) == len(expected)  # each stratum is read once


def test_withdrawn_stratum_withholds_only_the_stages_that_rely_on_it():
    # The scorer withdraws coasting evidence (None): stop/hold loses authority
    # and so do the stages promoted after it, start timing keeps its own gate.
    scorer = _Scorer(lambda key: None if key.phase is Phase.COAST else _skill())
    gates = _gates(scorer)
    assert gates[Stage.STOP_HOLD].reasons == (planning.GateReason.MISSING,)
    assert gates[Stage.START_TIMING].passed and gates[Stage.COORDINATION].passed
    assert planning.enabled_stages(frozenset(Stage), gates) == frozenset()


def test_one_unskilled_horizon_withholds_the_stage():
    def evidence(key):
        if key.phase is Phase.SIBLING_ONLY and key.horizon_min == 60:
            return _skill(mae_k=0.4)
        return _skill()

    gates = _gates(_Scorer(evidence))
    assert gates[Stage.COORDINATION].reasons == (planning.GateReason.NO_SKILL,)
    assert planning.enabled_stages(frozenset(Stage), gates) == frozenset(
        {Stage.STOP_HOLD, Stage.START_TIMING}
    )


def test_zone_gates_reject_an_undirected_context():
    with pytest.raises(ValueError):
        _gates(_Scorer(lambda key: _skill()), "off")
