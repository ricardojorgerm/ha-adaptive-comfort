"""PassiveFit: qualified passive learning, held-out gates, validation and restore (plan S7)."""

import copy
import math
from dataclasses import replace
from functools import cache

import pytest

from custom_components.adaptive_comfort.core.passive_fit import (
    DEFAULT_PRIOR,
    PRIOR_LEGACY,
    Envelope,
    PassiveFit,
    Withheld,
    passive_sample,
    validate_theta,
)
from custom_components.adaptive_comfort.core.rls import NormalEquations
from tests.thermal_fixtures import Truth, passive_intervals

TRUTH = Truth()
FAST = Truth(k_out=1.0, k_mix=0.0, a0=0.0)  # ~1 h outdoor time constant: implausible
SOLAR = Truth(harmonics=(-0.4, 0.6, 0.2, -0.1))


@cache
def _quiet(truth: Truth, hours: float, **kw) -> tuple:
    return tuple(passive_intervals(truth, hours=hours, **kw))


def _after(previous, truth: Truth, hours: float) -> list:
    """Intervals of ``truth`` continuing physically from the last interval."""
    last = previous[-1]
    return passive_intervals(truth, hours=hours, start_ts=last.end_ts, t0=last.t_end)


def _fit(intervals, fit: PassiveFit | None = None) -> PassiveFit:
    fit = fit or PassiveFit()
    for interval in intervals:
        fit.observe(interval)
    return fit


def _block(truth: Truth, previous=None, n: int = 12) -> list:
    """Exactly one checkpoint block of consecutive intervals."""
    if previous is None:
        return passive_intervals(truth, hours=n / 12 + 0.25)[:n]
    return _after(previous, truth, n / 12 + 0.25)[:n]


# -- learning ---------------------------------------------------------------------------


def test_prior_only_fit_has_no_authority():
    fit = PassiveFit()
    assert fit.theta == pytest.approx(DEFAULT_PRIOR)
    assert fit.samples == 0 and fit.stage == "prior"
    assert fit.confidence() == 0.0
    assert fit.delivery_basis_problem() == "passive_unlearned"


def test_recovers_passive_truth_and_earns_confidence():
    fit = _fit(_quiet(TRUTH, 24 * 6))
    k_out, k_mix, a0 = fit.theta[:3]
    assert k_out == pytest.approx(0.12, abs=0.005)
    assert k_mix == pytest.approx(0.25, abs=0.005)
    assert a0 == pytest.approx(0.7, abs=0.03)
    assert fit.stage == "fitted"
    assert fit.identification() > 0.95
    assert fit.confidence() > 0.9
    assert fit.delivery_basis_problem() is None
    assert fit.rejections == {}
    assert fit.diagnostics()["reliability"]["withheld"] is None


def test_recovers_solar_harmonics_under_varying_clearness():
    cloudy = _quiet(SOLAR, 24 * 8, solar=lambda h: 0.5 + 0.5 * math.sin(2 * math.pi * h / 67))
    fit = _fit(cloudy)
    assert list(fit.theta[3:]) == pytest.approx(SOLAR.harmonics, abs=0.02)
    assert fit.theta[2] == pytest.approx(SOLAR.a0, abs=0.03)


def test_confidence_waits_for_held_out_blocks():
    fit = _fit(_quiet(TRUTH, 3.0))  # two checkpoint blocks: one scored against a learned fit
    assert fit.samples > 0
    assert fit.reliability.assess() == (0.0, Withheld.UNVALIDATED)
    assert fit.confidence() == 0.0


def test_holdout_refuses_a_candidate_that_predicts_worse():
    bad = _block(Truth(k_out=0.3, k_mix=0.0, a0=-1.0))
    fit = _fit(bad)
    assert fit.samples == 0 and fit.candidate is not None  # staged, not committed
    good = _block(TRUTH, bad)
    _fit(good, fit)
    assert fit.rejections == {"holdout_worse": 1}
    assert fit.samples == 0 and fit.theta == pytest.approx(DEFAULT_PRIOR)
    _fit(_block(TRUTH, good), fit)  # the clean challenger is promoted on the next block
    assert fit.samples == 12


def test_committed_fit_is_always_physically_valid():
    fit = PassiveFit()
    for interval in _quiet(FAST, 48.0, t0=13.0):
        fit.observe(interval)
        assert validate_theta(fit.theta, fit.committed.envelope) is None
    assert fit.rejections.get("rate_implausible", 0) > 0
    # 8 K/h at a 10 K outdoor difference bounds any committed k_out.
    assert fit.theta[0] < 0.8


def test_weak_excitation_is_not_identified():
    flat = _fit(_quiet(TRUTH, 24 * 6, outdoor=lambda h: 12.0, house=lambda h: 22.0))
    excited = _fit(_quiet(TRUTH, 24 * 6))
    assert flat.identification() < 0.7 < excited.identification()
    assert flat.reliability.assess() == (0.0, Withheld.NO_SKILL)  # nothing to predict
    assert flat.confidence() == 0.0


@pytest.mark.parametrize(
    ("corrupt", "reason"),
    [
        (lambda i: replace(i, t_out_mean=math.nan), "nonfinite"),
        (lambda i: replace(i, local_hour_mid=math.inf), "nonfinite"),
        (lambda i: replace(i, end_ts=i.start_ts + 200.0), "duration"),
        (lambda i: replace(i, end_ts=i.start_ts), "duration"),
        (lambda i: replace(i, t_end=i.t_start + 1.0), "rate_limit"),  # 12 K/h
        (lambda i: replace(i, t_out_mean=i.t_in_mean - 50.0), "regressor_range"),
    ],
)
def test_inadmissible_interval_is_refused_without_side_effects(corrupt, reason):
    intervals = _quiet(TRUTH, 30.0)
    fit = _fit(intervals[:-1])
    before = copy.deepcopy(fit.to_dict())
    update = fit.observe(corrupt(intervals[-1]))
    assert not update.accepted and update.reason == reason
    after = fit.to_dict()
    assert after.pop("rejections") == {reason: 1}
    before.pop("rejections")
    assert after == before


# -- non-stationary gains -------------------------------------------------------------------


def test_gain_step_is_detected_then_lands_on_a0():
    base = _quiet(TRUTH, 24 * 6)
    fit = _fit(base)
    first = _after(base, Truth(a0=2.2), 3.0)
    _fit(first, fit)
    assert fit.confidence() == 0.0
    assert fit.delivery_basis_problem() == "passive_calibration"
    _fit(_after(first, Truth(a0=2.2), 12.0), fit)
    k_out, k_mix, a0 = fit.theta[:3]
    assert a0 == pytest.approx(2.2, abs=0.1)
    assert k_out == pytest.approx(0.12, abs=0.01)  # not bent to explain the step
    assert k_mix == pytest.approx(0.25, abs=0.01)
    assert fit.confidence() > 0.9
    assert fit.delivery_basis_problem() is None


def test_slow_gain_drift_is_tracked():
    previous = list(_quiet(TRUTH, 24 * 6))
    fit = _fit(previous)
    for day in range(1, 7):
        previous = _after(previous, Truth(a0=0.7 + 0.1 * day), 24.0)
        _fit(previous, fit)
    assert fit.theta[2] == pytest.approx(1.3, abs=0.1)
    assert fit.theta[0] == pytest.approx(0.12, abs=0.01)
    assert fit.confidence() > 0.9


def test_short_burst_is_down_weighted_and_forgotten():
    base = _quiet(TRUTH, 24 * 6)
    fit = _fit(base)
    before = fit.theta
    burst = _after(base, Truth(a0=3.0), 1.0)
    assert fit.observe(burst[0]).weight < 0.5  # Huber: an outlier, not a refusal
    _fit(burst[1:], fit)
    _fit(_after(burst, TRUTH, 20.0), fit)
    assert list(fit.theta[:3]) == pytest.approx(before[:3], abs=0.02)


# -- persistence --------------------------------------------------------------------------


def test_roundtrip_resumes_identically():
    intervals = _quiet(TRUTH, 30.0)
    fit = _fit(intervals[:-17])  # mid-block: pending statistics and holdout in flight
    restored = PassiveFit.from_dict(copy.deepcopy(fit.to_dict()))
    assert restored.theta == fit.theta
    assert restored.confidence() == fit.confidence()
    for interval in intervals[-17:]:
        assert restored.observe(interval) == fit.observe(interval)
    assert restored.to_dict() == fit.to_dict()


def test_roundtrip_preserves_the_solve_through_a_changing_noise_estimate():
    fit = _fit(_quiet(TRUTH, 3.75, noise_k=0.045))
    assert fit.samples > 0
    assert fit.solve_noise_var != fit.noise_var
    restored = PassiveFit.from_dict(fit.to_dict())
    assert restored.solution == fit.solution
    assert restored.candidate.solution == fit.candidate.solution
    assert restored.confidence() == fit.confidence()


def test_restore_quarantines_corrupt_statistics():
    data = _fit(_quiet(TRUTH, 30.0)).to_dict()
    data["committed"]["stats"]["info"][0][0] = math.nan
    fit = PassiveFit.from_dict(data)
    assert fit.stage == "quarantined"
    assert fit.quarantine.reason == "corrupt_statistics"
    assert fit.samples == 0 and fit.theta == pytest.approx(DEFAULT_PRIOR)


def test_restore_resolves_and_quarantines_implausible_statistics():
    """Stored parameters are never trusted: statistics are re-solved and re-validated."""
    stats = NormalEquations.zeros(7)
    envelope = Envelope()
    for interval in _quiet(FAST, 24.0, t0=13.0):
        phi, y = passive_sample(interval)
        stats.add(phi, y)
        envelope = envelope.including(phi)
    data = _fit(_quiet(TRUTH, 30.0)).to_dict()
    data["committed"]["stats"] = stats.to_dict()
    data["committed"]["envelope"] = [envelope.out_k, envelope.house_k]
    fit = PassiveFit.from_dict(data)
    assert fit.stage == "quarantined"
    assert fit.quarantine.reason == "rate_implausible"
    assert fit.quarantine.theta[0] > 0.8  # kept for audit
    assert fit.samples == 0 and fit.confidence() == 0.0


def test_restore_drops_an_invalid_candidate_but_keeps_the_fit():
    trained = _fit(_quiet(TRUTH, 30.0))
    data = trained.to_dict()
    assert data["candidate"] is not None
    data["candidate"]["noise_var"] = 1e9
    fit = PassiveFit.from_dict(data)
    assert fit.candidate is None
    assert fit.rejections == {"restore_candidate": 1}
    assert fit.theta == trained.theta


def test_restore_with_invalid_prior_is_quarantined():
    data = PassiveFit().to_dict()
    data["prior"] = [math.nan] * 7
    fit = PassiveFit.from_dict(data)
    assert fit.quarantine.reason == "prior_invalid"
    assert fit.theta == pytest.approx(DEFAULT_PRIOR)


# -- schema-1 migration ---------------------------------------------------------------------


def _legacy(theta, samples=300):
    return {"theta": theta, "p": [], "samples": samples, "lam": 0.998}


def test_legacy_west_fit_is_quarantined():
    """Field West: k_out 2.1975 predicts > 20 K/h at a 10 K outdoor difference."""
    fit = PassiveFit.from_legacy(_legacy([2.1975, 0.0, 0.3, 0.0, 0.0, 0.0, 0.0]))
    assert fit.stage == "quarantined"
    assert fit.quarantine.reason == "rate_implausible"
    assert fit.quarantine.source == "legacy"
    assert fit.theta == pytest.approx(DEFAULT_PRIOR)


def test_legacy_east_fit_centres_the_prior_without_confidence():
    theta = [0.0207, 0.5145, 0.1, 0.0, 0.0, 0.0, 0.0]
    fit = PassiveFit.from_legacy(_legacy(theta))
    assert fit.prior_source == PRIOR_LEGACY
    assert fit.prior_mean == pytest.approx(theta)
    assert fit.samples == 0 and fit.confidence() == 0.0
    assert fit.quarantine is None


def test_legacy_six_parameter_fit_expands_without_k_mix():
    fit = PassiveFit.from_legacy(_legacy([0.4, 0.1, 0.0, 0.0, 0.0, 0.0]))
    assert fit.prior_mean == pytest.approx((0.4, 0.0, 0.1, 0.0, 0.0, 0.0, 0.0))


@pytest.mark.parametrize(
    ("raw", "quarantine"),
    [
        ({"theta": ["x"], "samples": 3}, "legacy_malformed"),
        ({"theta": [0.3] * 7, "samples": "many"}, "legacy_malformed"),
        ([1, 2, 3], None),
        (_legacy([0.3, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0], samples=0), None),  # never learned
        (_legacy([0.3, 0.1]), None),  # wrong dimension
    ],
)
def test_unusable_legacy_input_starts_from_the_default_prior(raw, quarantine):
    fit = PassiveFit.from_legacy(raw)
    assert fit.prior_mean == pytest.approx(DEFAULT_PRIOR)
    assert (fit.quarantine and fit.quarantine.reason) == quarantine


def _mixing_holdout():
    # The first block has no temperature contrast. The house then warms
    # independently of the outdoor boundary on the unseen second block.
    return passive_intervals(
        Truth(k_out=0.2, k_mix=0.55, a0=0),
        hours=2.25,
        t0=22,
        outdoor=lambda h: 22,
        house=lambda h: 22 if h < 1.01 else 24,
    )[:24]


def test_mixing_proposal_needs_later_quiet_validation_across_restarts():
    rows = _mixing_holdout()
    fit = PassiveFit()
    for row in rows[:18]:
        fit.observe(row, mixing_prior=0.55)
    assert fit.mixing_candidate is not None
    assert fit.theta == DEFAULT_PRIOR
    assert fit.samples == 0
    restored = PassiveFit.from_dict(fit.to_dict())
    for row in rows[18:]:
        assert fit.observe(row, mixing_prior=0.55) == restored.observe(row, mixing_prior=0.55)
    assert restored.to_dict() == fit.to_dict()
    assert fit.committed_mixing_prior == 0.55
    assert fit.theta[1] == pytest.approx(0.55)
    assert fit.samples == 12
    assert fit.delivery_basis_problem() == "passive_unvalidated"
    assert PassiveFit.from_dict(fit.to_dict()).solution == fit.solution
    corrupt = fit.to_dict()
    corrupt["committed_mixing_prior"] = 20
    assert PassiveFit.from_dict(corrupt).stage == "quarantined"


@pytest.mark.parametrize("initial,later", [(1.2, 1.2), (0.55, None), (None, 0.55), (1.2, 0.55)])
def test_bad_withdrawn_or_late_mixing_evidence_cannot_beat_quiet_fit(initial, later):
    rows = _mixing_holdout()
    fit = PassiveFit()
    for i, row in enumerate(rows):
        fit.observe(row, mixing_prior=initial if i < 12 else later)
    assert fit.committed_mixing_prior is None
    assert fit.solution == _fit(rows).solution


def test_a_settling_residual_is_removed_and_down_weighted():
    from custom_components.adaptive_comfort.core.tail_decay import Residual

    interval = passive_intervals(hours=0.5)[0]
    plain = PassiveFit().observe(interval)
    corrected = PassiveFit().observe(interval, residual=Residual(1.0, 0.25**2, 0.0))
    assert corrected.accepted and corrected.weight < plain.weight
    assert corrected.innovation_k_per_h == pytest.approx(plain.innovation_k_per_h - 1.0)
    refused = PassiveFit().observe(interval, residual=Residual(0.0, float("nan"), 0.0))
    assert not refused.accepted and refused.reason == "nonfinite"


def test_settling_samples_offset_from_settled_ones_stop_training():
    """A slow tail the decay fit cannot see would bias settling samples: catch it, recover."""
    from custom_components.adaptive_comfort.core.tail_decay import Residual

    fit = PassiveFit()
    intervals = passive_intervals(hours=8.0)
    honest, biased = Residual(0.0, 0.01, 0.0), Residual(-0.6, 0.01, 0.0)  # leaves +0.6 K/h in y
    for i, interval in enumerate(intervals[:48]):
        fit.observe(interval, residual=honest if i % 2 else None)
    assert fit.settling_check.offset() is not None and not fit.settling_check.biased()
    updates = [
        fit.observe(interval, residual=biased if i % 2 else None)
        for i, interval in enumerate(intervals[48:])
    ]
    assert any(u.reason == "settling_biased" for u in updates)
    restored = PassiveFit.from_dict(fit.to_dict())
    assert restored.settling_check.offset() == pytest.approx(fit.settling_check.offset())


def test_one_measured_curve_cannot_validate_its_own_candidate():
    fit = PassiveFit()
    rows = passive_intervals(hours=3)
    for interval in rows:
        fit.observe(interval, quiet_ts=rows[0].start_ts - 2700)
    assert fit.candidate is not None
    assert fit.holdout.samples == fit.samples == fit.reliability.blocks == 0
    assert fit.pending.stats.count == len(rows) - 12
    restored = PassiveFit.from_dict(fit.to_dict())
    assert restored.to_dict() == fit.to_dict()


@pytest.mark.parametrize(
    "cycles,proposal,won", [(1, 0.55, False), (2, 0.55, True), (2, 0.05, False)]
)
def test_response_prior_must_win_on_later_raw_cycles(cycles, proposal, won):
    import json

    from custom_components.adaptive_comfort.core.tail_decay import Residual

    fit = PassiveFit()
    rows = _mixing_holdout()
    # Paired warm and cool houses identify mixing in the corrected history.
    for i in range(24):
        r = rows[0]
        contrast = 2 if (i // 6) % 2 else -2
        age = (i % 6 + 1) * 300
        start = r.start_ts - 86400 + (i // 6) * 7200 + age
        interval = replace(
            r,
            start_ts=start,
            end_ts=start + 300,
            t_house_mean=22 + contrast,
            t_end=22 + (contrast * proposal + 0.2) / 12,
        )
        update = fit.observe(interval, residual=Residual(0.2, 0.01, age))
        assert update.proposal_only
    assert fit.pending.stats.count == 0 and fit.last_accepted_ts is None
    assert fit.response.stats.weight <= 4
    for row in rows[:12]:
        fit.observe(row)
    assert fit.response_candidate is not None
    assert fit.response_candidate.block is fit.candidate.block
    for i, row in enumerate(rows[12:]):
        if i == 6:
            saved = fit.to_dict()
            fit = PassiveFit.from_dict(json.loads(json.dumps(saved)))
            assert fit.to_dict() == saved
        cycle = i // (12 // cycles)
        shift = (cycle + 1) * 7200
        fit.observe(
            replace(row, start_ts=row.start_ts + shift, end_ts=row.end_ts + shift),
            quiet_ts=rows[12].start_ts + shift - 3000,
        )
    assert (fit.committed_response_prior is not None) is won
    assert fit.samples == 12
    assert fit.reliability.blocks == 1
    assert PassiveFit.from_dict(fit.to_dict()).solution == fit.solution


@pytest.mark.parametrize("minutes", [15, 30, 60, 120])
def test_temporary_window_opening_does_not_redefine_outdoor_coupling(minutes):
    # A window changes outdoor exchange, not the underlying envelope. Test
    # across a checkpoint, when the first burst already raised holdout MSE.
    base = _quiet(TRUTH, 24 * 6)
    fit = _fit(base)
    opened = _after(base, replace(TRUTH, k_out=0.65), minutes / 60 + 0.01)
    assert len(opened) == minutes // 5
    _fit(opened, fit)
    _fit(_after(opened, TRUTH, 20.0), fit)
    assert fit.theta[0] == pytest.approx(TRUTH.k_out, abs=0.01)
    assert fit.theta[1] == pytest.approx(TRUTH.k_mix, abs=0.01)
    assert fit.theta[2] == pytest.approx(TRUTH.a0, abs=0.02)
    assert fit.delivery_basis_problem() is None


def test_k_out_floor_diagnostic_reports_what_the_data_wants():
    """At the floor, diagnostics say how far below it the data pulls k_out."""
    import math as _m

    from custom_components.adaptive_comfort.core.passive_fit import K_MIN

    fit = PassiveFit()
    assert fit.diagnostics()["k_out_unbounded_h"] is None
    # A room that cools much less than its outdoor contrast implies.
    for interval in passive_intervals(Truth(k_out=-0.04), hours=72):
        fit.observe(interval)
    diag = fit.diagnostics()
    assert diag["theta"]["k_out_h"] == pytest.approx(K_MIN)
    assert "k_out_h" in diag["at_bound"]
    assert diag["k_out_unbounded_h"] < K_MIN
    assert all(v is None or -1 <= v <= 1 for v in diag["k_out_correlation"].values())
    assert not _m.isnan(diag["k_out_unbounded_h"])
