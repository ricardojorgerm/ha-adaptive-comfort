"""Numerical kernels behind the coupled model: eigen, phi, exact RC steps, MAP.

Every check here is against a closed form or an invariant (equilibrium,
conservation, subdivision independence), never against the code's own
output from another run.
"""

from __future__ import annotations

import math
import random

import pytest

from custom_components.adaptive_comfort.core.linalg import (
    cholesky,
    exp_convolution,
    inverse_spd,
    jacobi_eigh,
    map_levenberg_marquardt,
    mat_mul,
    phi1,
    phi2,
    phi3,
    solve_spd,
    transpose,
)
from custom_components.adaptive_comfort.core.rc_network import (
    RCNetwork,
    StorageParams,
    two_node_network,
)
from custom_components.adaptive_comfort.core.stats import (
    DecayingMoments,
    RegressionMoments,
    half_life_factor,
)

# -- linear algebra --------------------------------------------------------------------


def _random_spd(n: int, rng: random.Random) -> list[list[float]]:
    a = [[rng.uniform(-1.0, 1.0) for _ in range(n)] for _ in range(n)]
    m = mat_mul(a, transpose(a))
    for i in range(n):
        m[i][i] += n
    return m


def test_jacobi_reconstructs_and_is_orthonormal():
    rng = random.Random(3)
    for n in (1, 2, 5, 9):
        a = _random_spd(n, rng)
        w, v = jacobi_eigh(a)
        recon = [
            [math.fsum(v[i][k] * w[k] * v[j][k] for k in range(n)) for j in range(n)]
            for i in range(n)
        ]
        for i in range(n):
            for j in range(n):
                assert recon[i][j] == pytest.approx(a[i][j], abs=1e-10)
                dot = math.fsum(v[k][i] * v[k][j] for k in range(n))
                assert dot == pytest.approx(1.0 if i == j else 0.0, abs=1e-10)


def test_jacobi_rejects_nonsymmetric_and_nonfinite():
    with pytest.raises(ValueError):
        jacobi_eigh([[1.0, 2.0], [0.0, 1.0]])
    with pytest.raises(ValueError):
        jacobi_eigh([[math.nan]])


@pytest.mark.parametrize("z", [-30.0, -2.0, -0.6, -0.5, -0.49, -1e-3, -1e-9, 0.0, 1e-6, 0.4])
def test_phi_functions_match_closed_forms(z):
    if abs(z) > 1e-3:
        assert phi1(z) == pytest.approx(math.expm1(z) / z, rel=1e-12)
        assert phi2(z) == pytest.approx((math.expm1(z) - z) / z**2, rel=1e-9)
        assert phi3(z) == pytest.approx((math.expm1(z) - z - z * z / 2) / z**3, rel=1e-6)
    else:
        assert phi1(z) == pytest.approx(1.0 + z / 2, abs=1e-6)
        assert phi2(z) == pytest.approx(0.5 + z / 6, abs=1e-6)
        assert phi3(z) == pytest.approx(1.0 / 6 + z / 24, abs=1e-6)


def test_phi_functions_are_continuous_at_the_series_switch():
    for f in (phi1, phi2, phi3):
        assert f(-0.5 + 1e-12) == pytest.approx(f(-0.5 - 1e-12), rel=1e-10)


@pytest.mark.parametrize(("mu", "nu"), [(2.0, 0.5), (0.5, 2.0), (1.0, 1.0), (1.0, 1.0 + 1e-9)])
def test_exp_convolution_matches_quadrature(mu, nu):
    h = 1.3
    n = 20000
    dt = h / n
    quad = math.fsum(
        math.exp(-mu * (h - (k + 0.5) * dt)) * math.exp(-nu * (k + 0.5) * dt) * dt for k in range(n)
    )
    assert exp_convolution(mu, nu, h) == pytest.approx(quad, rel=1e-7)


def test_cholesky_solve_inverse_and_condition():
    rng = random.Random(5)
    a = _random_spd(4, rng)
    b = [1.0, -2.0, 0.5, 3.0]
    x = solve_spd(a, b)
    assert x is not None
    for i in range(4):
        assert math.fsum(a[i][j] * x[j] for j in range(4)) == pytest.approx(b[i], abs=1e-10)
    inv = inverse_spd(a)
    assert inv is not None
    eye = mat_mul(a, inv)
    for i in range(4):
        for j in range(4):
            assert eye[i][j] == pytest.approx(1.0 if i == j else 0.0, abs=1e-10)
    assert cholesky([[1.0, 2.0], [2.0, 1.0]]) is None  # indefinite


# -- exact RC propagation ----------------------------------------------------------------


def test_single_node_linear_ramp_matches_analytic_solution():
    """C x' = -G x + q0 + (q1 - q0) t/h, exact end value and interval mean."""
    c, g, h = 50.0, 20.0, 1.7
    q0, q1 = 300.0, -100.0
    x0 = 18.0
    net = RCNetwork([c], [], [g])
    res = net.step([x0], [q0], [q1], h)
    a = g / c
    b0, b1 = q0 / c, (q1 - q0) / (c * h)
    # x(t) = p0 + p1 t + (x0 - p0) e^{-a t},  p1 = b1/a,  p0 = (b0 - p1)/a
    p1 = b1 / a
    p0 = (b0 - p1) / a

    def x(t: float) -> float:
        return p0 + p1 * t + (x0 - p0) * math.exp(-a * t)

    mean = p0 + p1 * h / 2 + (x0 - p0) * (-math.expm1(-a * h)) / (a * h)
    assert res.x_end[0] == pytest.approx(x(h), abs=1e-11)
    assert res.x_mean[0] == pytest.approx(mean, abs=1e-11)


def test_constant_equilibrium_stays_constant():
    caps = [40.0, 15.0, 90.0]
    links = [(0, 1, 5.0), (1, 2, 2.0)]
    boundary = [3.0, 0.0, 7.0]
    t_out = 11.0
    net = RCNetwork(caps, links, boundary)
    q = [g * t_out for g in boundary]
    res = net.step([t_out] * 3, q, q, 5.0)
    for v in (*res.x_end, *res.x_mean):
        assert v == pytest.approx(t_out, abs=1e-12)


def test_subdivision_independence_for_linear_inputs():
    rng = random.Random(11)
    caps = [rng.uniform(10, 100) for _ in range(4)]
    links = [(0, 1, 4.0), (1, 2, 1.5), (2, 3, 6.0), (0, 3, 0.7)]
    boundary = [2.0, 0.0, 1.0, 3.0]
    net = RCNetwork(caps, links, boundary)
    x0 = [20.0, 22.0, 19.0, 25.0]
    q0 = [100.0, -40.0, 10.0, 0.0]
    q1 = [-60.0, 30.0, 80.0, 20.0]
    h = 2.0
    whole = net.step(x0, q0, q1, h)
    qm = [(a + b) / 2 for a, b in zip(q0, q1, strict=True)]
    first = net.step(x0, q0, qm, h / 2)
    second = net.step(list(first.x_end), qm, q1, h / 2)
    for a, b in zip(whole.x_end, second.x_end, strict=True):
        assert a == pytest.approx(b, abs=1e-11)
    for a, m1, m2 in zip(whole.x_mean, first.x_mean, second.x_mean, strict=True):
        assert a == pytest.approx((m1 + m2) / 2, abs=1e-11)


def test_energy_balance_and_link_conservation():
    caps = [40.0, 15.0, 90.0]
    links = [(0, 1, 5.0), (1, 2, 2.0), (0, 2, 1.0)]
    net = RCNetwork(caps, links, [0.0, 0.0, 0.0])
    x0 = [30.0, 10.0, 20.0]
    res = net.step(x0, [0.0] * 3, [0.0] * 3, 3.0)
    assert net.stored_wh(res.x_end) == pytest.approx(net.stored_wh(x0), rel=1e-12)
    long = net.step(x0, [0.0] * 3, [0.0] * 3, 500.0)
    mean = net.stored_wh(x0) / sum(caps)
    for v in long.x_end:
        assert v == pytest.approx(mean, abs=1e-9)
    # With boundaries and inputs the audit residual is round-off.
    net_b = RCNetwork(caps, links, [2.0, 1.0, 0.5])
    res_b = net_b.step(x0, [50.0, 0.0, -20.0], [10.0, 5.0, 0.0], 1.5)
    assert (
        abs(net_b.balance_residual_wh(x0, res_b, [50.0, 0.0, -20.0], [10.0, 5.0, 0.0], 1.5)) < 1e-9
    )


def test_mirrored_inputs_give_mirrored_deviation():
    net = two_node_network(
        [40.0, 30.0], [StorageParams(), StorageParams(0.5, 2.0)], [2.0, 3.0], [(0, 1, 4.0)]
    )
    base = [20.0] * 4
    q_base = [2.0 * 20.0, 3.0 * 20.0, 0.0, 0.0]
    up = net.step(base, [q + d for q, d in zip(q_base, [80, 0, 0, 0], strict=True)], q_base, 1.0)
    down = net.step(base, [q - d for q, d in zip(q_base, [80, 0, 0, 0], strict=True)], q_base, 1.0)
    for a, b in zip(up.x_end, down.x_end, strict=True):
        assert a - 20.0 == pytest.approx(-(b - 20.0), abs=1e-12)


def test_colder_boundary_is_monotone():
    net = two_node_network([40.0, 30.0], [StorageParams()] * 2, [2.0, 0.5], [(0, 1, 4.0)])
    x0 = [21.0, 22.0, 21.0, 22.0]
    warm = net.step(x0, [2.0 * 10, 0.5 * 10, 0, 0], [2.0 * 10, 0.5 * 10, 0, 0], 3.0)
    cold = net.step(x0, [2.0 * 0, 0.5 * 0, 0, 0], [2.0 * 0, 0.5 * 0, 0, 0], 3.0)
    for w, c in zip(warm.x_end, cold.x_end, strict=True):
        assert c < w


def test_two_node_pair_behaves_as_lumped_capacity_when_slow():
    """In the slow limit air+storage act as the 1R1C capacity the passive fit learned."""
    c, g = 60.0, 6.0  # k = 0.1 /h
    net = two_node_network([c], [StorageParams(0.3, 0.1)], [g], [])
    lumped = RCNetwork([c], [], [g])
    res = net.step([25.0, 25.0], [0.0, 0.0], [0.0, 0.0], 10.0)
    ref = lumped.step([25.0], [0.0], [0.0], 10.0)
    assert res.x_end[0] == pytest.approx(ref.x_end[0], abs=0.05)


def test_network_rejects_invalid_parameters():
    with pytest.raises(ValueError):
        RCNetwork([0.0], [], [1.0])
    with pytest.raises(ValueError):
        RCNetwork([1.0, 1.0], [(0, 1, -1.0)], [0.0, 0.0])
    with pytest.raises(ValueError):
        RCNetwork([1.0], [], [math.inf])
    with pytest.raises(ValueError):
        StorageParams(air_fraction=0.99)


# -- bounded MAP estimation -----------------------------------------------------------------


def _decay_problem(tau_true: float, amp_true: float, noise: float, rng: random.Random):
    times = [0.1 * k for k in range(1, 40)]
    data = [amp_true * math.exp(-t / tau_true) + rng.gauss(0.0, noise) for t in times]

    def residuals(x):
        tau, amp = math.exp(x[0]), x[1]
        return [(d - amp * math.exp(-t / tau)) / noise for t, d in zip(times, data, strict=True)]

    return residuals


def test_map_recovers_well_excited_parameters():
    rng = random.Random(2)
    residuals = _decay_problem(1.2, 3.0, 0.01, rng)
    est = map_levenberg_marquardt(
        residuals, [math.log(0.5), 1.0], [1.0, 1.0], [-5.0, -10.0], [5.0, 10.0], max_iterations=40
    )
    assert est is not None
    assert all(est.identified)
    assert math.exp(est.x[0]) == pytest.approx(1.2, rel=0.03)
    assert est.x[1] == pytest.approx(3.0, rel=0.02)
    assert est.cost < est.prior_cost


def test_map_keeps_unexcited_parameter_at_prior():
    """A parameter the residuals do not depend on (constant regressor) is not identified."""
    rng = random.Random(4)
    base = _decay_problem(1.0, 2.0, 0.01, rng)

    def residuals(x):
        return base(x[:2])

    est = map_levenberg_marquardt(
        residuals,
        [0.0, 1.5, 0.7],
        [1.0, 1.0, 1.0],
        [-5.0, -10.0, -10.0],
        [5.0, 10.0, 10.0],
        max_iterations=30,
    )
    assert est is not None
    assert est.identified[:2] == (True, True)
    assert est.identified[2] is False
    assert est.x[2] == pytest.approx(0.7)


def test_map_collapses_degenerate_tie_to_effective_kernel():
    """Two parameters that only enter as a sum: the second is frozen at its prior."""
    times = [0.1 * k for k in range(1, 30)]
    data = [math.exp(-t / 1.0) for t in times]

    def residuals(x):
        tau = math.exp(x[0]) + math.exp(x[1])
        return [(d - math.exp(-t / tau)) / 0.01 for t, d in zip(times, data, strict=True)]

    est = map_levenberg_marquardt(
        residuals,
        [math.log(0.3), math.log(0.3)],
        [0.5, 0.5],
        [-5.0, -5.0],
        [3.0, 3.0],
        tie_groups=((0, 1),),
        max_iterations=30,
    )
    assert est is not None
    assert est.identified[1] is False
    assert est.x[1] == pytest.approx(math.log(0.3))
    assert math.exp(est.x[0]) + 0.3 == pytest.approx(1.0, rel=0.02)


def test_map_returns_none_when_prior_is_infeasible():
    est = map_levenberg_marquardt(lambda x: None, [0.0], [1.0], [-1.0], [1.0])
    assert est is None


# -- bounded statistics ----------------------------------------------------------------------


def test_decaying_moments_forget_and_ignore_nonfinite():
    m = DecayingMoments()
    m.decay_to(0.0, 100.0)
    for v in (1.0, 2.0, 3.0):
        m.add(v)
    assert m.mean == pytest.approx(2.0)
    assert not m.add(math.nan)
    m.decay_to(100.0, 100.0)
    assert m.weight == pytest.approx(1.5)
    assert half_life_factor(-5.0, 10.0) == 1.0
    restored = DecayingMoments.from_dict(m.to_dict())
    assert restored == m


def test_regression_detects_correlated_and_constant_regressors():
    reg = RegressionMoments(3)
    rng = random.Random(9)
    for k in range(50):
        a = rng.uniform(-1, 1)
        reg.add([a, 2.0 * a + 1e-9 * k, 1.0], 0.5 * a, day=k // 10)
    assert abs(reg.centered_correlation(0, 1, 2)) > 0.999
    const = RegressionMoments(2)
    for _ in range(10):
        const.add([3.0, 1.0], 1.0)
    assert const.centered_std(0, 1) == pytest.approx(0.0, abs=1e-9)
    solved = reg.solve([0.0, 0.0, 0.0], [1.0, 1.0, 1.0])
    assert solved is not None
    assert len(reg.days) == 5
    assert RegressionMoments.from_dict(reg.to_dict(), 3).xtx == reg.xtx
    corrupt = RegressionMoments.from_dict({"xtx": [[math.nan] * 3] * 3, "xty": [0, 0, 0]}, 3)
    assert corrupt.weight == 0.0
