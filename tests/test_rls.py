import copy
import math
import random

import pytest

from custom_components.adaptive_comfort.core.linalg import inverse_spd, mat_vec
from custom_components.adaptive_comfort.core.rls import RLS, NormalEquations, solve_box_ridge


def test_rls_recovers_linear_model():
    rng = random.Random(1)
    true_theta = [2.0, -3.0, 1.0]
    rls = RLS(3, lam=1.0)
    for _ in range(500):
        phi = [rng.uniform(-1, 1), rng.uniform(-1, 1), 1.0]
        y = sum(t * x for t, x in zip(true_theta, phi, strict=True)) + rng.gauss(0, 0.01)
        rls.update(phi, y)
    for est, true in zip(rls.theta, true_theta, strict=True):
        assert abs(est - true) < 0.05


def test_rls_forgetting_tracks_drift():
    rng = random.Random(2)
    rls = RLS(1, lam=0.98)
    for _ in range(300):
        rls.update([1.0], 5.0 + rng.gauss(0, 0.01))
    assert abs(rls.theta[0] - 5.0) < 0.1
    for _ in range(300):
        rls.update([1.0], 7.0 + rng.gauss(0, 0.01))
    assert abs(rls.theta[0] - 7.0) < 0.1


def test_rls_roundtrip_persistence():
    rls = RLS(2)
    rls.update([1.0, 0.5], 2.0)
    restored = RLS.from_dict(rls.to_dict(), 2)
    assert restored.theta == rls.theta
    assert restored.samples == rls.samples


# -- transactional RLS ------------------------------------------------------------------


@pytest.mark.parametrize(
    ("phi", "y"),
    [([math.nan, 1.0], 1.0), ([1.0, math.inf], 1.0), ([1.0, 0.5], math.nan), ([1.0], 1.0)],
)
def test_rls_refuses_invalid_update_without_side_effects(phi, y):
    rls = RLS(2)
    rls.update([1.0, 0.5], 2.0)
    before = copy.deepcopy(rls.to_dict())
    assert rls.update(phi, y) is None
    assert rls.to_dict() == before
    assert rls.rejected == 1


def test_rls_restore_rejects_nonfinite_state():
    data = RLS(2).to_dict()
    data["theta"] = [math.nan, 0.0]
    with pytest.raises(ValueError):
        RLS.from_dict(data, 2)


# -- normal equations ---------------------------------------------------------------------


def _samples(seed: int, count: int, n: int = 3) -> list[tuple[list[float], float]]:
    rng = random.Random(seed)
    return [([rng.uniform(-2, 2) for _ in range(n)], rng.uniform(-1, 1)) for _ in range(count)]


def _stats(samples, forget: float = 1.0) -> NormalEquations:
    stats = NormalEquations.zeros(len(samples[0][0]))
    for phi, y in samples:
        stats.add(phi, y, 1.0, forget)
    return stats


def _assert_stats_close(a: NormalEquations, b: NormalEquations, tol: float = 1e-9) -> None:
    for row_a, row_b in zip(a.info, b.info, strict=True):
        assert row_a == pytest.approx(row_b, abs=tol)
    assert a.score == pytest.approx(b.score, abs=tol)
    assert a.yy == pytest.approx(b.yy, abs=tol)
    assert a.weight == pytest.approx(b.weight, abs=tol)
    assert a.count == b.count


def test_merge_equals_sequential_forgetting():
    older, newer = _samples(1, 40), _samples(2, 25)
    sequential = _stats(older + newer, forget=0.97)
    merged = _stats(older, forget=0.97).merged(_stats(newer, forget=0.97), 0.97)
    _assert_stats_close(merged, sequential)


def test_normal_equations_roundtrip():
    stats = _stats(_samples(3, 10))
    _assert_stats_close(NormalEquations.from_dict(stats.to_dict(), 3), stats, tol=0.0)


@pytest.mark.parametrize(
    "corrupt",
    [
        lambda d: d["info"][0].__setitem__(1, d["info"][0][1] + 1.0),  # asymmetric
        lambda d: d["info"][1].__setitem__(1, -1.0),  # negative information
        lambda d: d["score"].__setitem__(0, math.inf),
        lambda d: d["score"].__setitem__(0, 1e4),  # impossible feature-target Gram matrix
        lambda d: d.__setitem__("yy", -1.0),
        lambda d: d.__setitem__("weight", math.nan),
        lambda d: d.__setitem__("score", [0.0, 0.0]),  # wrong dimension
        lambda d: d.pop("count"),
    ],
)
def test_normal_equations_restore_rejects_corruption(corrupt):
    data = _stats(_samples(4, 10)).to_dict()
    corrupt(data)
    with pytest.raises((ValueError, KeyError)):
        NormalEquations.from_dict(data, 3)


def test_diffusion_is_the_exact_random_walk_time_update():
    """A' = (A^-1 + q e e^T)^-1 with the estimate and residual sum unchanged."""
    stats = _stats(_samples(5, 30))
    q, index = 0.37, 2
    diffused = stats.diffused(index, q)
    cov = inverse_spd(stats.info)
    cov[index][index] += q
    expected = inverse_spd(cov)
    for got, want in zip(diffused.info, expected, strict=True):
        assert got == pytest.approx(want, rel=1e-9, abs=1e-9)
    theta = mat_vec(inverse_spd(stats.info), stats.score)
    assert mat_vec(inverse_spd(diffused.info), diffused.score) == pytest.approx(theta, abs=1e-9)
    assert diffused.rss(theta) == pytest.approx(stats.rss(theta), abs=1e-9)
    assert diffused.is_valid()
    assert diffused.weight == stats.weight and diffused.count == stats.count


def test_zero_diffusion_is_identity():
    stats = _stats(_samples(6, 10))
    _assert_stats_close(stats.diffused(1, 0.0), stats, tol=0.0)


# -- box-constrained ridge ------------------------------------------------------------------

WIDE = (-1e3, -1e3, -1e3)


def _objective(stats, theta, noise_var, mean, precision) -> float:
    return stats.rss(theta) / noise_var + sum(
        p * (t - m) ** 2 for t, m, p in zip(theta, mean, precision, strict=True)
    )


def test_box_ridge_interior_matches_closed_form():
    stats = _stats(_samples(7, 50))
    mean, precision, noise = (0.1, -0.2, 0.3), (2.0, 0.5, 1.0), 0.25
    sol = solve_box_ridge(
        stats,
        noise_var=noise,
        prior_mean=mean,
        prior_precision=precision,
        lower=WIDE,
        upper=tuple(-v for v in WIDE),
    )
    assert sol is not None
    hess = [
        [stats.info[i][j] / noise + (precision[i] if i == j else 0.0) for j in range(3)]
        for i in range(3)
    ]
    rhs = [stats.score[i] / noise + precision[i] * mean[i] for i in range(3)]
    cov = inverse_spd(hess)
    assert list(sol.theta) == pytest.approx(mat_vec(cov, rhs), abs=1e-9)
    for got, want in zip(sol.covariance, cov, strict=True):
        assert list(got) == pytest.approx(want, abs=1e-12)
    assert sol.at_bound == (False, False, False)


def test_box_ridge_active_bound_satisfies_kkt_and_beats_feasible_neighbours():
    truth = (2.0, -0.5, 0.25)
    rng = random.Random(8)
    stats = NormalEquations.zeros(3)
    for _ in range(80):
        phi = [rng.uniform(-1, 1), rng.uniform(-1, 1), 1.0]
        stats.add(phi, sum(t * x for t, x in zip(truth, phi, strict=True)))
    lower, upper = (0.0, -1.0, -1.0), (1.0, 1.0, 1.0)  # truth's first coordinate is outside
    mean, precision = (0.5, 0.0, 0.0), (1.0, 1.0, 1.0)
    sol = solve_box_ridge(
        stats,
        noise_var=0.01,
        prior_mean=mean,
        prior_precision=precision,
        lower=lower,
        upper=upper,
    )
    assert sol is not None
    assert sol.at_bound[0] and sol.theta[0] == 1.0
    assert not any(sol.at_bound[1:])
    best = _objective(stats, sol.theta, 0.01, mean, precision)
    for i in range(3):
        for step in (-1e-3, 1e-3):
            moved = list(sol.theta)
            moved[i] = min(max(moved[i] + step, lower[i]), upper[i])
            assert _objective(stats, moved, 0.01, mean, precision) >= best - 1e-9


def test_box_ridge_prior_only_returns_prior_and_prior_covariance():
    sol = solve_box_ridge(
        NormalEquations.zeros(3),
        noise_var=1.0,
        prior_mean=(0.2, 5.0, -1.0),
        prior_precision=(4.0, 1.0, 0.25),
        lower=(0.0, 0.0, -2.0),
        upper=(1.0, 3.0, 2.0),
    )
    assert sol is not None
    assert sol.theta == pytest.approx((0.2, 3.0, -1.0))  # the prior centre, held in the box
    assert [sol.covariance[i][i] for i in range(3)] == pytest.approx([0.25, 1.0, 4.0])


def test_box_ridge_collinear_regressors_stay_finite_and_split_by_prior():
    stats = NormalEquations.zeros(2)
    for x in (0.5, 1.0, 1.5, 2.0):
        stats.add([x, x], 2.0 * x)  # only the sum of the two parameters is identifiable
    sol = solve_box_ridge(
        stats,
        noise_var=1e-4,
        prior_mean=(0.0, 0.0),
        prior_precision=(1.0, 1.0),
        lower=(-10.0, -10.0),
        upper=(10.0, 10.0),
    )
    assert sol is not None
    assert sol.theta[0] == pytest.approx(sol.theta[1], abs=1e-9)
    assert sum(sol.theta) == pytest.approx(2.0, abs=1e-3)
    assert math.isfinite(sol.condition) and sol.condition > 1e4


@pytest.mark.parametrize("noise_var", [0.0, -1.0, math.nan, math.inf])
def test_box_ridge_refuses_invalid_noise(noise_var):
    assert (
        solve_box_ridge(
            NormalEquations.zeros(1),
            noise_var=noise_var,
            prior_mean=(0.0,),
            prior_precision=(1.0,),
            lower=(-1.0,),
            upper=(1.0,),
        )
        is None
    )
