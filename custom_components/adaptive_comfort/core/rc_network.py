"""Exact propagator for a symmetric thermal RC network.

    C dx/dt = -L x + q(t)                                    [W]

``C`` is a diagonal of positive capacities (Wh/K), ``L`` a symmetric
positive semi-definite conductance matrix (W/K): the graph Laplacian of
internal links plus boundary conductances on the diagonal. ``q`` collects
boundary flows (G_b · T_b), gains and delivered heat in W, and is linear in
time across one interval.

Because ``C⁻¹ L`` is similar to the symmetric ``S = C^{-1/2} L C^{-1/2}``,
the system decouples into real non-negative modal rates μ. Each interval is
solved exactly for linear inputs with the phi-functions, so the step is
unconditionally stable, a constant equilibrium stays constant, internal
links conserve energy, and the result does not depend on how an interval
with a linear input is subdivided. Time is in hours.

``StorageParams`` / ``two_node_network`` hold the one mapping from a lumped
room capacity to an air node plus a slower storage (fabric/furnishing)
node. In the slow limit the pair behaves as the single 1R1C capacity that
``ThermalModel`` fits, so learned passive rates keep their meaning.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache

from .linalg import Vector, jacobi_eigh, mat_vec, phi1, phi2, phi3

AIR_FRACTION_MIN, AIR_FRACTION_MAX = 0.05, 0.9
STORAGE_TAU_MIN_H, STORAGE_TAU_MAX_H = 0.05, 12.0


@dataclass(frozen=True)
class IntervalResult:
    x_end: tuple[float, ...]
    x_mean: tuple[float, ...]  # ∫x dt / h over the interval


@lru_cache(maxsize=256)
def _step_factors(a: float) -> tuple[float, float, float, float]:
    # The same modal rate and time step recur across forecast alternatives.
    # Cache only the scalar functions of their exact product.
    return math.exp(a), phi1(a), phi2(a), phi3(a)


class RCNetwork:
    """Modal form of one network; build once per parameter/regime set."""

    def __init__(
        self,
        capacities_wh_k: Sequence[float],
        couplings: Sequence[tuple[int, int, float]],
        boundary_w_k: Sequence[float],
    ) -> None:
        n = len(capacities_wh_k)
        if n == 0 or len(boundary_w_k) != n:
            raise ValueError("RCNetwork needs matching non-empty capacities and boundaries")
        caps = [float(c) for c in capacities_wh_k]
        if any(not math.isfinite(c) or c <= 0.0 for c in caps):
            raise ValueError("capacities must be finite and positive")
        lap = [[0.0] * n for _ in range(n)]
        for i, g in enumerate(boundary_w_k):
            if not math.isfinite(g) or g < 0.0:
                raise ValueError("boundary conductances must be finite and non-negative")
            lap[i][i] += float(g)
        for i, j, g in couplings:
            if i == j or not (0 <= i < n and 0 <= j < n):
                raise ValueError("couplings join two distinct nodes")
            if not math.isfinite(g) or g < 0.0:
                raise ValueError("coupling conductances must be finite and non-negative")
            lap[i][i] += g
            lap[j][j] += g
            lap[i][j] -= g
            lap[j][i] -= g
        self.n = n
        self.capacities = tuple(caps)
        self.boundary = tuple(float(g) for g in boundary_w_k)
        self.laplacian = tuple(tuple(row) for row in lap)
        root = [math.sqrt(c) for c in caps]
        sym = [[lap[i][j] / (root[i] * root[j]) for j in range(n)] for i in range(n)]
        sym = [[0.5 * (sym[i][j] + sym[j][i]) for j in range(n)] for i in range(n)]
        rates, vecs = jacobi_eigh(sym)
        self.rates = tuple(max(0.0, r) for r in rates)  # μ ≥ 0 [1/h]
        # z = Qᵀ C^{1/2} x ;  r = Qᵀ C^{-1/2} q ;  x = C^{-1/2} Q z
        self._x_to_z = [[vecs[i][k] * root[i] for i in range(n)] for k in range(n)]
        self._q_to_r = [[vecs[i][k] / root[i] for i in range(n)] for k in range(n)]
        self._z_to_x = [[vecs[i][k] / root[i] for k in range(n)] for i in range(n)]

    def step(
        self,
        x: Sequence[float],
        q0: Sequence[float],
        q1: Sequence[float],
        h: float,
    ) -> IntervalResult:
        """Advance ``h`` hours with heat input linear from ``q0`` to ``q1``."""
        if h < 0.0 or not math.isfinite(h):
            raise ValueError("interval length must be finite and non-negative")
        if h == 0.0:
            return IntervalResult(tuple(x), tuple(x))
        z0 = mat_vec(self._x_to_z, x)
        r0 = mat_vec(self._q_to_r, q0)
        r1 = mat_vec(self._q_to_r, q1)
        z_end: Vector = []
        z_mean: Vector = []
        for k, mu in enumerate(self.rates):
            a = -mu * h
            dr = r1[k] - r0[k]
            decay, p1, p2, p3 = _step_factors(a)
            z_end.append(decay * z0[k] + h * p1 * r0[k] + h * p2 * dr)
            z_mean.append(p1 * z0[k] + h * p2 * r0[k] + h * p3 * dr)
        return IntervalResult(
            tuple(mat_vec(self._z_to_x, z_end)),
            tuple(mat_vec(self._z_to_x, z_mean)),
        )

    def transition(self, h: float) -> list[list[float]]:
        """State transition Φ(h) = exp(-C⁻¹L h) as a dense matrix."""
        decay = [math.exp(-mu * h) for mu in self.rates]
        n = self.n
        return [
            [
                math.fsum(self._z_to_x[i][k] * decay[k] * self._x_to_z[k][j] for k in range(n))
                for j in range(n)
            ]
            for i in range(n)
        ]

    def stored_wh(self, x: Sequence[float]) -> float:
        """Σ C_i x_i — stored heat relative to 0 °C (Wh)."""
        return math.fsum(c * v for c, v in zip(self.capacities, x, strict=True))

    def balance_residual_wh(
        self,
        x0: Sequence[float],
        result: IntervalResult,
        q0: Sequence[float],
        q1: Sequence[float],
        h: float,
    ) -> float:
        """Stored-energy change minus net inflow over one interval (≈ 0).

        Internal links cancel exactly; boundary losses use the exact interval
        mean state, so this checks the step rather than a quadrature rule.
        """
        inflow = math.fsum(0.5 * (a + b) for a, b in zip(q0, q1, strict=True))
        loss = math.fsum(g * m for g, m in zip(self.boundary, result.x_mean, strict=True))
        return self.stored_wh(result.x_end) - self.stored_wh(x0) - h * (inflow - loss)


@dataclass(frozen=True)
class StorageParams:
    """Split of one lumped capacity into air and slower storage nodes.

    ``air_fraction`` of the capacity sits in the air node; ``tau_h`` is the
    relaxation time constant of the isolated air-storage pair.
    """

    air_fraction: float = 0.3
    tau_h: float = 0.75

    def __post_init__(self) -> None:
        if not (AIR_FRACTION_MIN <= self.air_fraction <= AIR_FRACTION_MAX):
            raise ValueError("air_fraction out of bounds")
        if not (STORAGE_TAU_MIN_H <= self.tau_h <= STORAGE_TAU_MAX_H):
            raise ValueError("storage tau out of bounds")

    def split(self, capacity_wh_k: float) -> tuple[float, float, float]:
        """(air capacity, storage capacity, air-storage conductance W/K)."""
        ca = capacity_wh_k * self.air_fraction
        cm = capacity_wh_k - ca
        return ca, cm, ca * cm / (capacity_wh_k * self.tau_h)


def two_node_network(
    capacity_wh_k: Sequence[float],
    storage: Sequence[StorageParams],
    boundary_w_k: Sequence[float],
    links: Sequence[tuple[int, int, float]],
) -> RCNetwork:
    """Air nodes ``0..n-1`` then storage nodes ``n..2n-1``.

    Boundary conductances (outdoor, fixed neighbours) and inter-room links
    attach to air nodes; each storage node couples only to its own air node.
    """
    n = len(capacity_wh_k)
    if len(storage) != n or len(boundary_w_k) != n:
        raise ValueError("two_node_network dimension mismatch")
    caps: list[float] = [0.0] * (2 * n)
    couplings: list[tuple[int, int, float]] = []
    for i, (c_total, sp) in enumerate(zip(capacity_wh_k, storage, strict=True)):
        ca, cm, gm = sp.split(c_total)
        caps[i], caps[n + i] = ca, cm
        couplings.append((i, n + i, gm))
    couplings.extend(links)
    return RCNetwork(caps, couplings, [*boundary_w_k, *([0.0] * n)])
