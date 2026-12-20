"""Coupled house model: one forward step, dynamic state, learning and uncertainty.

Physical structure (plan §5). Each identifiable space i has an air node A
and a slower storage node M; rooms couple through symmetric non-negative
conductances; outdoor and unconditioned rooms are boundaries; each zone has
a delivery path (``response.py``)::

    Ca dA/dt = Go (O - A) + Gm (M - A) + Σj Gij (Aj - A) + Σa Gia (Ta - A)
               + C (q + g) + D
    Cm dM/dt = Gm (A - M)

Passive coefficients come from the existing per-zone ``ThermalModel`` fits
(``k_out``, ``k_mix``, diurnal/solar/rain gains, capacity prior) through
``PassiveRates``; this module never re-fits them. It owns what the 1R1C
fit cannot express: symmetric multi-room links, auxiliary boundaries with
uncertainty (S9), air/storage split, delivery delay/ramp/coil, a bounded
state filter, uncertainty propagation and per-use trust.

Public contract (plan §4)::

    observe(model, observations, elapsed_s) -> ModelUpdate     # only learner
    forecast(snapshot, inputs, plan, grid_s) -> Trajectory      # pure
    passive_drift(snapshot, inputs, grid_s) -> Trajectory       # diagnostic

``grid_s`` is seconds relative to now, starting at 0. One forward step
(``_coupled_interval``) serves forecasts, filter propagation and episode
replay; intervals split at every plan, delay, weather and clock boundary
and are integrated exactly for linear inputs.
"""

from __future__ import annotations

import copy
import hashlib
import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from enum import StrEnum
from itertools import pairwise

from .linalg import (
    MapEstimate,
    Matrix,
    inverse_spd,
    map_levenberg_marquardt,
    matrix_finite,
    symmetrize,
)
from .numeric import all_finite, finite_or
from .psychro import (
    AIR_DENSITY_KG_M3,
    AIR_HEAT_WH_M3K,
    H_FG_WH_KG,
    P_ATM_PA,
    moisture_removal_kg_h,
    saturation_pressure_pa,
)
from .psychro import humidity_ratio as psychro_humidity_ratio
from .rc_network import (
    AIR_FRACTION_MAX,
    AIR_FRACTION_MIN,
    STORAGE_TAU_MAX_H,
    STORAGE_TAU_MIN_H,
    RCNetwork,
    StorageParams,
    two_node_network,
)
from .response import (
    DEPTH_BINS,
    EPISODE_FORGET,
    PRECISION_MAX,
    DeliveryBook,
    DeliveryParams,
    DeliveryState,
    DepthOption,
    Direction,
    Episode,
    EpisodeFrame,
    EpisodeKind,
    EpisodeSample,
    EpisodeTracker,
    Evidence,
    HoldoutGate,
    PlantDrive,
    ResponseModel,
    TimingPosterior,
    Transition,
    ZoneLimits,
    ZoneMode,
    advance,
    depth_bin,
    transition_between,
)
from .stats import DecayingMoments, RegressionMoments
from .thermal import (
    Q_TRANSIENT_MAX,
    ThermalModel,
)
from .types import UnconditionedRoom, ZoneConfig

__all__ = [
    "ActionPlan",
    "AuxSpec",
    "DepthOption",
    "Direction",
    "FutureInputs",
    "HouseModel",
    "MirrorPolicy",
    "ModelSnapshot",
    "ModelUpdate",
    "Observations",
    "PassiveRates",
    "Phase",
    "PlanSegment",
    "PlanStep",
    "Profile",
    "Topology",
    "Trajectory",
    "TrajectoryKind",
    "ZoneAction",
    "ZoneLimits",
    "ZoneMode",
    "ZoneTrajectory",
    "forecast",
    "observe",
    "passive_drift",
    "planning_grid",
    "required_delivery_k_h",
]

SCHEMA_VERSION = 1
ESTIMATOR_VERSION = "coupled-1"

# Runtime bounds (plan §10): every loop below is bounded by these.
MAX_NODES = 16
MAX_GRID_POINTS = 2000
MAX_HORIZON_S = 48 * 3600.0
MAX_PLAN_STEPS = 64
MAX_SUBSTEP_S = 900.0
DELIVERY_SUBSTEP_S = 120.0  # absolute lattice while delivery is live
MAX_PROFILE_KNOTS = 4096

# Time handling.
MAX_GAP_S = 2 * 3600.0  # longer gaps re-initialise dynamic state
LEARN_GAP_S = 600.0  # longer steps propagate but never train
ELAPSED_TOLERANCE_S = 5.0
SOURCE_SETTLE_S = 900.0

# Filter.
GAIN_TAU_H = 1.0
GAIN_MAX_K_H = Q_TRANSIENT_MAX
Q_AIR_K2_PER_H = 0.05
Q_MASS_K2_PER_H = 0.004
Q_GAIN_PER_H = 1.0  # stationary sigma_g = sqrt(Q·tau/2) ≈ 0.7 K/h
VAR_MIN, VAR_MAX = 1e-8, 25.0
INIT_MASS_VAR = 1.0
INIT_GAIN_VAR = 0.5
INIT_UNOBSERVED_VAR = 4.0
PROXY_SIGMA_K = 0.3
HUBER_N = 3.0
OUTLIER_N = 8.0
REANCHOR_REJECTS = 3
TEMP_MIN_C, TEMP_MAX_C = -40.0, 70.0

# Passive plausibility (S7 consumer): implausible fits lose authority.
PASSIVE_MAX_RATE_K_H = 8.0
PASSIVE_REF_DT_OUT_K = 12.0
PASSIVE_REF_DT_MIX_K = 3.0

# Moisture.
COIL_APPROACH_K = 12.0
FILM_MAX_KG_PER_HEAD = 0.2
EVAP_TAU_H = 1.0 / 3.0
LATENT_RATIO_PRIOR = 0.3
LATENT_RATIO_MAX = 1.5

# Uncertainty and trust.
Z90 = 1.645
RATE_SCENARIO_MAX_LOG = 1.0
AUDIT_TOLERANCE = 1e-6  # K-equivalent energy imbalance allowed per forecast
LATENT_HALF_LIFE_S = 21 * 86400.0

# Links (S9).
LINK_WINDOW_S = 1800.0
LINK_FORGET = 0.997
LINK_MIN_ROWS = 12
LINK_MIN_DAYS = 3
LINK_COLLINEAR = 0.9
LINK_MIN_SENSITIVITY_K = 0.01  # spread of d x_end / d multiplier across windows
LINK_PRIOR_PREC = 4.0  # (alpha - 1) ~ N(0, 0.5^2)
LINK_OUT_PREC = 25.0  # k_out scale error ~ N(0, 0.2^2): nuisance
LINK_GAIN_PREC = 4.0  # window offset from unmodelled gain ~ N(0, 0.5^2) K: nuisance
LINK_MODEL_FLOOR_K = 0.05
LINK_HOLDOUT_ROWS = 4
LINK_HOLDOUT_TOL = 0.05
LINK_MULT_MAX = 3.0
LINK_REASONS = (
    "identified",
    "insufficient_support",
    "weak_excitation",
    "collinear_with_outdoor",
    "worse_on_holdout",
)
WET_DISTURBANCE_K_H = 2.0
WET_DISTURBANCE_WEIGHT = 0.2

# Episode fit.
FIT_MODEL_FLOOR_K = 0.05
RATE_ATTRIBUTION_SHARE = 0.7
STORAGE_PRIOR_SIGMA_LOGIT = 0.8
STORAGE_PRIOR_SIGMA_LOG_TAU = 1.0


def _logit(p: float) -> float:
    return math.log(p / (1.0 - p))


def _expit(z: float) -> float:
    return 1.0 / (1.0 + math.exp(-z))


class Phase(StrEnum):
    PASSIVE = "passive"  # no drive, delivery tail decayed
    ACTIVE = "active"  # conditioning
    COAST = "coast"  # stopped, delivery tail still material
    FAN = "fan"  # fan only


class TrajectoryKind(StrEnum):
    FORECAST = "forecast"  # actions as planned; pending energy and tails retained
    PASSIVE_DIAGNOSTIC = "passive_diagnostic"  # delivery explicitly zeroed


class MirrorPolicy(StrEnum):
    AGGREGATE = "aggregate"  # one node per zone; unobserved mirrors flagged as proxy
    TIED = "tied"  # one node per room; extra rooms tied to the zone's coefficients


# =============================================================================
# Topology
# =============================================================================


@dataclass(frozen=True)
class NodeSpec:
    node_id: str
    zone_id: str
    volume_m3: float
    rooms: int  # physical rooms this node represents
    sensed: bool  # carries the zone's comfort-reference sensor

    @property
    def proxy(self) -> bool:
        """Represents rooms whose air is not observed directly."""
        return self.rooms > 1


@dataclass(frozen=True)
class ZoneSpec:
    zone_id: str
    heads: int
    node_ids: tuple[str, ...]
    sensed_node: str


@dataclass(frozen=True)
class AuxSpec:
    """Unconditioned room treated as an observed boundary with uncertainty."""

    aux_id: str
    volume_m3: float
    wet: bool = False


@dataclass(frozen=True)
class Topology:
    zones: tuple[ZoneSpec, ...]
    nodes: tuple[NodeSpec, ...]
    aux: tuple[AuxSpec, ...] = ()
    policy: MirrorPolicy = MirrorPolicy.AGGREGATE
    # Opaque (node_id, sensor mapping) pairs; only hashed into fingerprints.
    source_ids: tuple[tuple[str, str], ...] = ()

    def __post_init__(self) -> None:
        if not self.nodes or len(self.nodes) > MAX_NODES:
            raise ValueError(f"topology needs 1..{MAX_NODES} conditioned nodes")
        ids = [n.node_id for n in self.nodes] + [a.aux_id for a in self.aux]
        if len(set(ids)) != len(ids):
            raise ValueError("node and aux ids must be unique")
        zone_ids = [z.zone_id for z in self.zones]
        if len(set(zone_ids)) != len(zone_ids):
            raise ValueError("zone ids must be unique")
        for n in self.nodes:
            if not math.isfinite(n.volume_m3) or n.volume_m3 <= 0.0 or n.rooms < 1:
                raise ValueError(f"node {n.node_id} needs a positive volume and room count")
        for a in self.aux:
            if not math.isfinite(a.volume_m3) or a.volume_m3 <= 0.0:
                raise ValueError(f"aux {a.aux_id} needs a positive volume")
        for z in self.zones:
            members = [n for n in self.nodes if n.zone_id == z.zone_id]
            if [n.node_id for n in members] != list(z.node_ids):
                raise ValueError(f"zone {z.zone_id} node list does not match its nodes")
            if [n.node_id for n in members if n.sensed] != [z.sensed_node] or z.heads < 1:
                raise ValueError(f"zone {z.zone_id} needs one sensed node and ≥1 head")
        if {n.zone_id for n in self.nodes} != set(zone_ids):
            raise ValueError("every node must belong to a declared zone")

    @classmethod
    def from_config(
        cls,
        zones: Sequence[ZoneConfig],
        unconditioned: Sequence[UnconditionedRoom] = (),
        policy: MirrorPolicy = MirrorPolicy.AGGREGATE,
    ) -> Topology:
        """Build from integration config.

        Aggregate: one node per zone with every mirrored room's volume
        counted once (proxy when >1 room). Tied: one node per room, the
        first carrying the zone sensor. Only unconditioned rooms with a
        temperature sensor become boundaries, matching the rooms the
        passive fit's house-mixing average was trained on.
        """
        nodes: list[NodeSpec] = []
        zone_specs: list[ZoneSpec] = []
        sources: list[tuple[str, str]] = []
        for zc in zones:
            if policy is MirrorPolicy.AGGREGATE or zc.n_rooms == 1:
                node = NodeSpec(zc.zone_id, zc.zone_id, zc.total_volume_m3, zc.n_rooms, True)
                members = [node]
            else:
                members = [
                    NodeSpec(f"{zc.zone_id}#{k}", zc.zone_id, room.volume_m3, 1, k == 0)
                    for k, room in enumerate(zc.rooms)
                ]
            nodes.extend(members)
            zone_specs.append(
                ZoneSpec(
                    zc.zone_id,
                    max(1, len(zc.heads)),
                    tuple(n.node_id for n in members),
                    members[0].node_id,
                )
            )
            sources.append((members[0].node_id, zc.temp_sensor or "-"))
        aux = tuple(
            AuxSpec(r.name, r.volume_m3, r.room_type == "wet")
            for r in unconditioned
            if r.temp_sensor
        )
        sources.extend((r.name, r.temp_sensor or "-") for r in unconditioned if r.temp_sensor)
        return cls(tuple(zone_specs), tuple(nodes), aux, policy, tuple(sources))

    def zone(self, zone_id: str) -> ZoneSpec:
        for z in self.zones:
            if z.zone_id == zone_id:
                return z
        raise KeyError(zone_id)

    def node_index(self, node_id: str) -> int:
        for i, n in enumerate(self.nodes):
            if n.node_id == node_id:
                return i
        raise KeyError(node_id)

    def zone_node_indices(self, zone_id: str) -> tuple[int, ...]:
        return tuple(i for i, n in enumerate(self.nodes) if n.zone_id == zone_id)

    def sensed_index(self, zone_id: str) -> int:
        return self.node_index(self.zone(zone_id).sensed_node)

    def zone_volume(self, zone_id: str) -> float:
        return math.fsum(n.volume_m3 for n in self.nodes if n.zone_id == zone_id)

    @property
    def zone_ids(self) -> tuple[str, ...]:
        return tuple(z.zone_id for z in self.zones)

    def zone_fingerprint(self, zone_id: str) -> str:
        z = self.zone(zone_id)
        parts = [ESTIMATOR_VERSION, str(self.policy), zone_id, f"heads={z.heads}"]
        for i in self.zone_node_indices(zone_id):
            n = self.nodes[i]
            parts.append(f"{n.node_id}:{n.volume_m3:.3f}:{n.rooms}:{int(n.sensed)}")
        parts.extend(f"{a}={b}" for a, b in self.source_ids if a in z.node_ids)
        return hashlib.sha1("|".join(parts).encode()).hexdigest()[:16]

    def fingerprint(self) -> str:
        parts = [self.zone_fingerprint(z.zone_id) for z in self.zones]
        parts.extend(f"aux:{a.aux_id}:{a.volume_m3:.3f}:{int(a.wet)}" for a in self.aux)
        parts.extend(f"{a}={b}" for a, b in self.source_ids)
        return hashlib.sha1("|".join(parts).encode()).hexdigest()[:16]


# =============================================================================
# Passive coefficients (read from the per-zone ThermalModel)
# =============================================================================


def _passive_problem(tm: ThermalModel) -> str | None:
    """Why a passive fit must not carry predictive authority, if at all.

    Uses only the public coefficient surface: the estimator owns its fit
    internals and its own quarantine; this checks what prediction consumes.
    """
    c = tm.c_eff_wh_per_k
    if not math.isfinite(c) or c <= 0.0:
        return "nonfinite_capacity"
    for door in (False, True):
        if tm.fit_stage(door) == "quarantined":
            return "estimator_quarantined"
        k, km = tm.k(door), tm.k_mix(door)
        q_max = max(abs(tm.q_eff(h, door, include_transient=False)) for h in range(0, 24, 2))
        if not all(math.isfinite(v) for v in (k, km, q_max)) or k < 0.0 or km < 0.0:
            return "nonfinite_rate"
        if k * PASSIVE_REF_DT_OUT_K + km * PASSIVE_REF_DT_MIX_K + q_max > PASSIVE_MAX_RATE_K_H:
            return "implausible_rate"
    return None


@dataclass(frozen=True, eq=False)
class PassiveRates:
    """Read-only view of one zone's passive fit.

    Holds a private frozen copy of the zone's ``ThermalModel`` and delegates
    every coefficient to it (door regime, fan multipliers, solar and rain
    modifiers, fallback semantics), so there is one implementation of the
    passive equations. A fit that fails plausibility is replaced by priors
    and carries ``quarantine`` so trust is withheld.
    """

    _source: ThermalModel
    quarantine: str | None = None

    @classmethod
    def from_thermal(cls, model: ThermalModel) -> PassiveRates:
        """Freeze a private copy of the zone estimator's current fit."""
        frozen = copy.deepcopy(model)
        problem = _passive_problem(frozen)
        if problem is None:
            return cls(frozen)
        prior = ThermalModel(model.volume_m3)
        ff = frozen.furniture_factor
        if math.isfinite(ff) and 1.0 <= ff <= 12.0:
            prior.furniture_factor = ff
        return cls(prior, problem)

    @classmethod
    def prior(cls, volume_m3: float) -> PassiveRates:
        return cls(ThermalModel(volume_m3), "no_fit")

    def k_out(self, door_open: bool, exhaust_on: bool = False) -> float:
        c = self._source.c_eff_wh_per_k
        return self._source.ua_out_w_per_k(door_open, outdoor_exhaust_on=exhaust_on) / c

    def k_mix(self, door_open: bool, fans_on: bool = False) -> float:
        c = self._source.c_eff_wh_per_k
        return self._source.ua_mix_scaled_w_per_k(door_open, indoor_fans_on=fans_on) / c

    def gain_k_h(
        self, local_hour: float, door_open: bool, solar_scale: float, rain_sink: float
    ) -> float:
        return self._source.q_eff(
            local_hour % 24.0,
            door_open,
            solar_scale=solar_scale,
            rain_sink_k_per_h=rain_sink,
            include_transient=False,
        )

    def capacity_wh_k(self, volume_m3: float) -> float:
        """Capacity prior for a node of this zone (scale is prior-dependent)."""
        return AIR_HEAT_WH_M3K * volume_m3 * self._source.furniture_factor

    @property
    def furniture_factor(self) -> float:
        return self._source.furniture_factor

    def confidence(self, door_open: bool) -> float:
        # Conditional shutdown validation does not narrow forecast scenarios
        # or increase this room's weight in the coupling reconciliation.
        if self.quarantine is not None or self._source.fit_stage(door_open) == "joint":
            return 0.0
        return self._source.confidence(door_open)

    def borrowed(self, door_open: bool) -> bool:
        return self._source.fit_is_fallback(door_open)

    def relative_sigma(self, door_open: bool) -> float:
        """Relative 1-sigma on passive exchange used for uncertainty scenarios."""
        if self.quarantine is not None:
            return 0.8
        sigma = 0.15 + 0.6 * (1.0 - self.confidence(door_open))
        return min(0.8, sigma + (0.2 if self.borrowed(door_open) else 0.0))

    def gain_sigma_k_h(self, door_open: bool) -> float:
        if self.quarantine is not None:
            return 0.5
        return 0.1 + 0.3 * (1.0 - self.confidence(door_open))


@dataclass(frozen=True)
class ZoneRegime:
    door_open: bool = True  # no door sensor → open (mixing by default)
    fans_on: bool = False
    exhaust_on: bool = False


# =============================================================================
# Network assembly
# =============================================================================


@dataclass(frozen=True)
class NetworkSpec:
    """Capacities and conductances of the conditioned nodes under one regime."""

    capacity_wh_k: tuple[float, ...]
    outdoor_w_k: tuple[float, ...]
    aux_w_k: tuple[tuple[float, ...], ...]  # [node][aux]
    links: tuple[tuple[int, int, float], ...]  # air-air, symmetric
    share: tuple[float, ...]  # delivery share of each node inside its zone
    zone_capacity_wh_k: Mapping[str, float]
    storage: tuple[StorageParams, ...]

    def boundary_total(self) -> list[float]:
        return [o + math.fsum(a) for o, a in zip(self.outdoor_w_k, self.aux_w_k, strict=True)]

    def network(self) -> RCNetwork:
        return two_node_network(self.capacity_wh_k, self.storage, self.boundary_total(), self.links)


def _build_spec(
    topology: Topology,
    passive: Mapping[str, PassiveRates],
    storage: Mapping[str, StorageParams],
    regimes: Mapping[str, ZoneRegime],
    link_multipliers: Mapping[tuple[str, str], float],
    passive_scale: float = 1.0,
) -> NetworkSpec:
    """One builder for every network the model integrates.

    Mixing follows the passive fit's own convention: zone A's ``k_mix`` acts
    on the volume-weighted mean of all *other* spaces, so the implied
    conductance to node j is C_i·k_mix_A·V_j/V_others(A). Each link is made
    symmetric by a support-weighted mean of the two one-sided estimates;
    links within a tied zone use the zone's own coefficient as a fixed prior.
    """
    nodes = topology.nodes
    n = len(nodes)
    caps: list[float] = []
    k_out: list[float] = []
    k_mix: list[float] = []
    support: list[float] = []
    for node in nodes:
        rates = passive[node.zone_id]
        reg = regimes.get(node.zone_id, ZoneRegime())
        caps.append(rates.capacity_wh_k(node.volume_m3))
        k_out.append(rates.k_out(reg.door_open, reg.exhaust_on) * passive_scale)
        k_mix.append(rates.k_mix(reg.door_open, reg.fans_on) * passive_scale)
        support.append(max(rates.confidence(reg.door_open), 0.05))
    total_volume = math.fsum(x.volume_m3 for x in nodes) + math.fsum(
        a.volume_m3 for a in topology.aux
    )
    others = {z.zone_id: total_volume - topology.zone_volume(z.zone_id) for z in topology.zones}
    links: list[tuple[int, int, float]] = []
    for i in range(n):
        for j in range(i + 1, n):
            zi, zj = nodes[i].zone_id, nodes[j].zone_id
            if zi == zj:
                w = nodes[j].volume_m3 / (others[zi] + nodes[j].volume_m3)
                g = caps[i] * k_mix[i] * w
            else:
                g_ij = caps[i] * k_mix[i] * nodes[j].volume_m3 / max(others[zi], 1e-9)
                g_ji = caps[j] * k_mix[j] * nodes[i].volume_m3 / max(others[zj], 1e-9)
                g = (support[i] * g_ij + support[j] * g_ji) / (support[i] + support[j])
            if g > 0.0:
                links.append((i, j, g))
    aux_g = tuple(
        tuple(
            caps[i]
            * k_mix[i]
            * a.volume_m3
            / max(others[nodes[i].zone_id], 1e-9)
            * link_multipliers.get((nodes[i].node_id, a.aux_id), 1.0)
            for a in topology.aux
        )
        for i in range(n)
    )
    zone_cap = {
        z.zone_id: math.fsum(caps[i] for i in topology.zone_node_indices(z.zone_id))
        for z in topology.zones
    }
    share = tuple(
        caps[i] / zone_cap[nodes[i].zone_id] if zone_cap[nodes[i].zone_id] > 0 else 0.0
        for i in range(n)
    )
    return NetworkSpec(
        capacity_wh_k=tuple(caps),
        outdoor_w_k=tuple(caps[i] * k_out[i] for i in range(n)),
        aux_w_k=aux_g,
        links=tuple(links),
        share=share,
        zone_capacity_wh_k=zone_cap,
        storage=tuple(storage[node.zone_id] for node in nodes),
    )


# =============================================================================
# The one forward step
# =============================================================================


def _delivery_direction(state: DeliveryState) -> Direction | None:
    """Direction of the effective target or remaining delivery after a stop."""
    signed = state.target_k_h or state.drive_k_h or state.coil_k
    if signed == 0.0:
        return None
    return Direction.HEAT if signed > 0 else Direction.COOL


@dataclass
class DeliverySlot:
    """One zone's delivery path inside a coupled interval."""

    state: DeliveryState
    heat_params: DeliveryParams
    cool_params: DeliveryParams
    zone_capacity_wh_k: float
    shares: tuple[tuple[int, float], ...]  # (air node index, share)
    delivered_k: float = 0.0  # accumulated over the call

    @property
    def params(self) -> DeliveryParams:
        return (
            self.cool_params
            if _delivery_direction(self.state) is Direction.COOL
            else self.heat_params
        )


@dataclass(frozen=True)
class CoupledResult:
    x: tuple[float, ...]
    x_mean: tuple[float, ...]
    audit_wh: float  # |stored change - net inflow|, summed over sub-intervals


def _coupled_interval(
    net: RCNetwork,
    x: Sequence[float],
    q0: Sequence[float],
    q1: Sequence[float],
    slots: Sequence[DeliverySlot],
    t0: float,
    t1: float,
) -> CoupledResult:
    """Advance thermal network and delivery from t0 to t1 (seconds, same clock
    as the slots' pending queues). Passive heat input is linear between q0 and
    q1 (exact); delivery is exact per sub-interval and enters the network as a
    linear input carrying its exact interval mean and end-to-end trend, so
    delivered energy is conserved exactly and only the curvature of delivery
    inside a sub-interval is approximated (third order). Splits
    at every pending due time and, while any delivery is live, on a fixed
    absolute lattice of ``DELIVERY_SUBSTEP_S`` so the partition (and therefore
    the result) does not depend on the caller's output grid.
    """
    span = t1 - t0
    if span < 0.0:
        raise ValueError("coupled interval runs backwards")
    xs = list(x)
    mean_acc = [0.0] * len(xs)
    audit = 0.0
    t = t0
    while True:
        for slot in slots:
            slot.state = slot.state.due(t)
        if t >= t1 - 1e-9:
            break
        nxt = t1
        for slot in slots:
            due = slot.state.next_due_ts()
            if due is not None and t < due < nxt:
                nxt = due
        if any(sl.state.drive_k_h or sl.state.coil_k or sl.state.target_k_h for sl in slots):
            lattice = (math.floor(t / DELIVERY_SUBSTEP_S + 1e-9) + 1.0) * DELIVERY_SUBSTEP_S
            nxt = min(nxt, lattice)
        h_s = nxt - t
        extra_a = [0.0] * len(xs)
        extra_b = [0.0] * len(xs)
        for slot in slots:
            params = slot.params
            d_start = slot.state.delivery_k_h(params)
            step = advance(slot.state, params, h_s)
            slot.state = step.state
            slot.delivered_k += step.delivered_k
            # Linear input with the exact interval mean (energy exact) and the
            # exact end-to-end trend: third-order accurate in the sub-step.
            mean = step.delivered_k / (h_s / 3600.0)
            half_trend = 0.5 * (step.state.delivery_k_h(params) - d_start)
            for idx, share in slot.shares:
                scale = slot.zone_capacity_wh_k * share
                extra_a[idx] += (mean - half_trend) * scale
                extra_b[idx] += (mean + half_trend) * scale
        fa = (t - t0) / span if span > 0 else 0.0
        fb = (nxt - t0) / span if span > 0 else 1.0
        qa = [a + (b - a) * fa + e for a, b, e in zip(q0, q1, extra_a, strict=True)]
        qb = [a + (b - a) * fb + e for a, b, e in zip(q0, q1, extra_b, strict=True)]
        res = net.step(xs, qa, qb, h_s / 3600.0)
        audit += abs(net.balance_residual_wh(xs, res, qa, qb, h_s / 3600.0))
        weight = h_s / span if span > 0 else 1.0
        for k, v in enumerate(res.x_mean):
            mean_acc[k] += v * weight
        xs = list(res.x_end)
        t = nxt
    if span <= 0.0:
        mean_acc = list(xs)
    return CoupledResult(tuple(xs), tuple(mean_acc), audit)


def _response_direction(
    direction: Direction | None, mode: ZoneMode, plant: PlantDrive, state: DeliveryState
) -> Direction:
    if mode is ZoneMode.CONDITION and direction is not None:
        return direction
    if mode is ZoneMode.FAN and plant.direction is not None and plant.probability > 0.0:
        return plant.direction
    active = _delivery_direction(state)
    if active is not None:
        return active
    return Direction.COOL if state.final_target[0] < 0.0 else Direction.HEAT


def _schedule_activity(
    state: DeliveryState,
    response: ResponseModel,
    prev: tuple[ZoneMode, float, Direction | None],
    new: tuple[ZoneMode, float, Direction | None],
    target: tuple[float, bool],
    at_ts: float,
    evidence: Evidence,
) -> DeliveryState:
    """Queue the delivery consequence of an action or evidence change.

    One rule for live filtering, episode replay and forecasts: a change takes
    effect after the delay its transition and evidence imply; restating the
    target that is already scheduled is a no-op (an existing run owes only
    its remaining commitment, never a fresh start delay).
    """
    transition = transition_between(prev[0], prev[1], new[0], new[1])
    if new[0] is ZoneMode.CONDITION and prev[0] is ZoneMode.CONDITION and prev[2] != new[2]:
        transition = Transition.START
    if transition is None:
        if target == state.final_target:
            return state
        transition = Transition.MODULATE if new[0] is ZoneMode.CONDITION else Transition.STOP
    return state.scheduled(at_ts + response.params.delay_s(transition, evidence), *target)


# =============================================================================
# Inputs, plans and outputs
# =============================================================================


@dataclass(frozen=True)
class Profile:
    """Piecewise-linear signal over seconds relative to now (constant beyond)."""

    times_s: tuple[float, ...]
    values: tuple[float, ...]
    sigmas: tuple[float, ...] = ()

    def __post_init__(self) -> None:
        n = len(self.times_s)
        if n == 0 or n != len(self.values) or n > MAX_PROFILE_KNOTS:
            raise ValueError("profile needs 1..MAX_PROFILE_KNOTS matching knots")
        if self.sigmas and len(self.sigmas) != n:
            raise ValueError("profile sigmas must match knots")
        if not all_finite(self.times_s) or not all_finite(self.values):
            raise ValueError("profile knots must be finite")
        if any(b <= a for a, b in zip(self.times_s, self.times_s[1:], strict=False)):
            raise ValueError("profile times must increase strictly")
        if self.sigmas and (not all_finite(self.sigmas) or min(self.sigmas) < 0.0):
            raise ValueError("profile sigmas must be finite and non-negative")

    @classmethod
    def constant(cls, value: float, sigma: float = 0.0) -> Profile:
        return cls((0.0,), (float(value),), (float(sigma),))

    @classmethod
    def hourly(cls, values: Sequence[float], sigmas: Sequence[float] | None = None) -> Profile:
        """Hourly knots with index 0 at now (not one hour ahead)."""
        times = tuple(3600.0 * i for i in range(len(values)))
        return cls(times, tuple(float(v) for v in values), tuple(sigmas) if sigmas else ())

    def _interp(self, series: Sequence[float], t: float) -> float:
        times = self.times_s
        if t <= times[0]:
            return series[0]
        if t >= times[-1]:
            return series[-1]
        lo, hi = 0, len(times) - 1
        while hi - lo > 1:
            mid = (lo + hi) // 2
            if times[mid] <= t:
                lo = mid
            else:
                hi = mid
        f = (t - times[lo]) / (times[hi] - times[lo])
        return series[lo] + (series[hi] - series[lo]) * f

    def at(self, t: float) -> float:
        return self._interp(self.values, t)

    def sigma_at(self, t: float) -> float:
        return self._interp(self.sigmas, t) if self.sigmas else 0.0


@dataclass(frozen=True, eq=False)
class FutureInputs:
    """Exogenous inputs over the horizon (adapter-validated, time-aligned)."""

    local_hour: float  # local clock hour at now; gains use local time
    outdoor_c: Profile  # ambient (not the raw AC probe), with sigma per knot
    outdoor_w: Profile | None = None  # humidity ratio paired with its own temperature
    solar_scale: Profile = field(default_factory=lambda: Profile.constant(1.0))
    rain_sink_k_h: Profile = field(default_factory=lambda: Profile.constant(0.0))
    aux_c: Mapping[str, Profile] = field(default_factory=dict)
    door_open: Mapping[str, bool] = field(default_factory=dict)
    indoor_fans_on: Mapping[str, bool] = field(default_factory=dict)
    outdoor_exhaust_on: Mapping[str, bool] = field(default_factory=dict)
    moisture_source_kg_h: Mapping[str, float] = field(default_factory=dict)
    limits: Mapping[str, ZoneLimits] = field(default_factory=dict)
    clock_shifts: tuple[tuple[float, float], ...] = ()  # (t_s, Δh) e.g. DST

    def __post_init__(self) -> None:
        if not math.isfinite(self.local_hour):
            raise ValueError("local_hour must be finite")
        for t, d in self.clock_shifts:
            if not (math.isfinite(t) and math.isfinite(d)):
                raise ValueError("clock shifts must be finite")

    def local_hour_at(self, t_s: float) -> float:
        shift = math.fsum(d for t, d in self.clock_shifts if t <= t_s)
        return (self.local_hour + t_s / 3600.0 + shift) % 24.0

    def knots(self) -> list[float]:
        times: list[float] = []
        for p in (self.outdoor_c, self.outdoor_w, self.solar_scale, self.rain_sink_k_h):
            if p is not None:
                times.extend(p.times_s)
        for p in self.aux_c.values():
            times.extend(p.times_s)
        times.extend(t for t, _ in self.clock_shifts)
        return times


def planning_grid(
    horizon_s: float = 8 * 3600.0,
    *,
    fine_s: float = 60.0,
    fine_until_s: float = 1800.0,
    mid_s: float = 300.0,
    mid_until_s: float = 7200.0,
    coarse_s: float = 900.0,
) -> tuple[float, ...]:
    """Seconds from now: 1 min to 30 min, 5 min to 2 h, then 15 min; exact end."""
    if not (0.0 < horizon_s <= MAX_HORIZON_S):
        raise ValueError("horizon out of bounds")
    grid = [0.0]
    t = 0.0
    while t < horizon_s - 1e-9:
        step = fine_s if t < fine_until_s - 1e-9 else mid_s if t < mid_until_s - 1e-9 else coarse_s
        t = min(t + step, horizon_s)
        grid.append(t)
    return tuple(grid)


def _validate_grid(grid_s: Sequence[float]) -> tuple[float, ...]:
    grid = tuple(float(t) for t in grid_s)
    if not grid or grid[0] != 0.0:
        raise ValueError("grid_s must start at 0 (now)")
    if len(grid) > MAX_GRID_POINTS:
        raise ValueError("grid_s exceeds MAX_GRID_POINTS")
    if not all_finite(grid) or any(b <= a for a, b in pairwise(grid)):
        raise ValueError("grid_s must be finite and strictly increasing")
    if grid[-1] > MAX_HORIZON_S:
        raise ValueError("grid_s exceeds MAX_HORIZON_S")
    return grid


@dataclass(frozen=True)
class ZoneAction:
    """One zone's action: off, condition at a signed depth, or fan only.

    Depth follows the signed continuum (negative chase, 0 zero-hold, positive
    hysteresis hold) snapped to the 0.5 K grid. A positive hold is not assumed
    to deliver nothing; the model owns its response.
    """

    mode: ZoneMode = ZoneMode.OFF
    depth_k: float = 0.0

    def __post_init__(self) -> None:
        depth = depth_bin(self.depth_k) if self.mode is ZoneMode.CONDITION else 0.0
        object.__setattr__(self, "depth_k", depth)

    @classmethod
    def condition(cls, depth_k: float = -0.5) -> ZoneAction:
        return cls(ZoneMode.CONDITION, depth_k)

    @classmethod
    def fan(cls) -> ZoneAction:
        return cls(ZoneMode.FAN)

    @classmethod
    def off(cls) -> ZoneAction:
        return cls(ZoneMode.OFF)

    @property
    def running(self) -> bool:
        """Conditioning in the plant direction (compression demanded)."""
        return self.mode is ZoneMode.CONDITION

    @property
    def key(self) -> tuple[ZoneMode, float]:
        return (self.mode, self.depth_k)

    def as_dict(self) -> dict[str, object]:
        """Diagnostics row; depth is meaningful only while conditioning."""
        return {"mode": self.mode.value, "depth_k": self.depth_k if self.running else None}


class _Keep:
    """Sentinel: a plan step leaves the plant direction unchanged."""

    def __repr__(self) -> str:
        return "KEEP"


KEEP = _Keep()


@dataclass(frozen=True)
class PlanStep:
    at_s: float
    actions: tuple[tuple[str, ZoneAction], ...] = ()
    direction: Direction | None | _Keep = KEEP


@dataclass(frozen=True)
class PlanSegment:
    start_s: float
    end_s: float
    direction: Direction | None
    actions: Mapping[str, ZoneAction]

    @property
    def active_set(self) -> frozenset[str]:
        return frozenset(z for z, a in self.actions.items() if a.mode is ZoneMode.CONDITION)

    @property
    def fan_set(self) -> frozenset[str]:
        return frozenset(z for z, a in self.actions.items() if a.mode is not ZoneMode.OFF)


@dataclass(frozen=True)
class ActionPlan:
    """Timed changes of plant direction and per-zone actions.

    A step overrides only the zones it lists (others keep their action;
    unlisted at t=0 means OFF) and may change the shared direction. A
    CONDITION action is only legal while a direction is set, so a plan can
    never ask the shared compressor for two directions at once.
    """

    steps: tuple[PlanStep, ...]
    label: str = ""

    @classmethod
    def start(
        cls,
        direction: Direction | None,
        actions: Mapping[str, ZoneAction] | None = None,
        label: str = "",
    ) -> ActionPlan:
        return cls((PlanStep(0.0, tuple(sorted((actions or {}).items())), direction),), label)

    @classmethod
    def all_off(cls, label: str = "all_off") -> ActionPlan:
        return cls.start(None, {}, label)

    def then(
        self,
        at_s: float,
        actions: Mapping[str, ZoneAction] | None = None,
        *,
        direction: Direction | None | _Keep = KEEP,
    ) -> ActionPlan:
        step = PlanStep(float(at_s), tuple(sorted((actions or {}).items())), direction)
        return replace(self, steps=(*self.steps, step))

    @property
    def signature(self) -> tuple:
        return tuple(
            (s.at_s, s.actions, s.direction if not isinstance(s.direction, _Keep) else "keep")
            for s in self.steps
        )

    def segments(self, zone_ids: Iterable[str], horizon_s: float) -> tuple[PlanSegment, ...]:
        zones = tuple(zone_ids)
        known = set(zones)
        steps = self.steps
        if not steps or steps[0].at_s != 0.0:
            raise ValueError("plan must start at t=0")
        if len(steps) > MAX_PLAN_STEPS:
            raise ValueError("plan has too many steps")
        if any(not math.isfinite(s.at_s) for s in steps) or any(
            b.at_s <= a.at_s for a, b in pairwise(steps)
        ):
            raise ValueError("plan step times must be finite and strictly increasing")
        current = dict.fromkeys(zones, ZoneAction())
        direction: Direction | None = None
        out: list[PlanSegment] = []
        for k, step in enumerate(steps):
            unknown = {z for z, _ in step.actions} - known
            if unknown:
                raise ValueError(f"plan names unknown zones {sorted(unknown)}")
            if not isinstance(step.direction, _Keep):
                direction = step.direction
            current.update(dict(step.actions))
            if direction is None and any(a.mode is ZoneMode.CONDITION for a in current.values()):
                raise ValueError("CONDITION requires a plant direction")
            end = steps[k + 1].at_s if k + 1 < len(steps) else max(horizon_s, step.at_s)
            if step.at_s >= horizon_s and out:
                break
            out.append(PlanSegment(step.at_s, min(end, horizon_s), direction, dict(current)))
        return tuple(out)


@dataclass(frozen=True)
class ZoneTrajectory:
    zone_id: str
    temp_c: tuple[float, ...]  # sensed (comfort-reference) air node
    temp_low_c: tuple[float, ...]
    temp_high_c: tuple[float, ...]
    sigma_k: tuple[float, ...]
    mass_c: tuple[float, ...]
    delivered_w: tuple[float, ...]  # signed sensible delivery (prior capacity scale)
    delivered_wh: tuple[float, ...]  # cumulative, signed
    phase: tuple[Phase, ...]
    humidity_ratio: tuple[float, ...] | None
    rh_pct: tuple[float, ...] | None
    latent_w: tuple[float, ...]
    condensate_kg: tuple[float, ...]
    residual_wh: float  # delivery still in coil/drive at the horizon end
    saturated: bool  # some requested depth was clipped to the attainable range
    proxy: bool  # the zone node stands for unobserved mirrored rooms


@dataclass(frozen=True)
class Trajectory:
    kind: TrajectoryKind
    issued_ts: float
    grid_s: tuple[float, ...]
    zones: Mapping[str, ZoneTrajectory]
    nodes: Mapping[str, tuple[float, ...]]  # every conditioned air node
    electrical_w: tuple[float, ...]  # expected plant input at each grid point
    electrical_wh: tuple[float, ...]  # cumulative expected energy
    electrical_sigma_w: tuple[float, ...]
    plan: ActionPlan
    energy_audit_wh: float  # max |stored change - net inflow| over intervals
    scenario: str = "nominal"
    # False when values are non-finite / non-physical or energy does not
    # balance: such a forecast must not authorize any speculative action.
    valid: bool = True
    # Thermal watts and Wh are K/h-identified responses times a capacity
    # *prior*; only their ratios and the temperatures are scale-free.
    power_scale: str = "capacity_prior"
    reasons: tuple[str, ...] = ()

    def value_at(self, zone_id: str, t_s: float) -> float:
        series = self.zones[zone_id].temp_c
        return Profile(self.grid_s, series).at(t_s)


# =============================================================================
# Dynamic state
# =============================================================================


@dataclass(frozen=True)
class FilterState:
    """Posterior over [air..., storage..., transient gain...] (K, K, K/h)."""

    ts: float
    mean: tuple[float, ...]
    cov: tuple[tuple[float, ...], ...]
    sources: tuple[str | None, ...]
    last_obs_ts: tuple[float | None, ...]
    rejects: tuple[int, ...]
    learn_after_ts: tuple[float, ...]

    def to_dict(self) -> dict:
        return {
            "ts": self.ts,
            "mean": list(self.mean),
            "cov": [list(r) for r in self.cov],
            "sources": list(self.sources),
            "last_obs": list(self.last_obs_ts),
            "rejects": list(self.rejects),
            "learn_after": list(self.learn_after_ts),
        }

    @classmethod
    def from_dict(cls, data: dict, n_nodes: int) -> FilterState:
        mean = tuple(float(v) for v in data["mean"])
        cov = tuple(tuple(float(v) for v in r) for r in data["cov"])
        size = 3 * n_nodes
        if len(mean) != size or len(cov) != size or any(len(r) != size for r in cov):
            raise ValueError("filter dimensions do not match topology")
        if not all_finite(mean) or not matrix_finite(cov):
            raise ValueError("filter state not finite")
        for i in range(size):
            if not (VAR_MIN * 0.5 <= cov[i][i] <= VAR_MAX * 4.0):
                raise ValueError("filter variance out of bounds")
            for j in range(i + 1, size):
                if abs(cov[i][j] - cov[j][i]) > 1e-6 * (1.0 + abs(cov[i][j])):
                    raise ValueError("filter covariance not symmetric")
        sources = tuple(None if s is None else str(s) for s in data["sources"])
        last = tuple(None if v is None else float(v) for v in data["last_obs"])
        rejects = tuple(int(v) for v in data["rejects"])
        learn = tuple(float(v) for v in data["learn_after"])
        if not (len(sources) == len(last) == len(rejects) == len(learn) == n_nodes):
            raise ValueError("filter bookkeeping does not match topology")
        return cls(float(data["ts"]), mean, cov, sources, last, rejects, learn)


@dataclass(frozen=True)
class ZoneRuntime:
    """Observed (acknowledged) action and delivery state of one zone."""

    mode: ZoneMode = ZoneMode.OFF
    depth_k: float = 0.0
    direction: Direction | None = None
    compressing: bool | None = None
    since_ts: float = 0.0
    awaiting_activation_ts: float | None = None
    session_counted: bool = False
    delivery: DeliveryState = field(default_factory=DeliveryState)
    regime: ZoneRegime = field(default_factory=ZoneRegime)
    moisture_source_kg_h: float = 0.0

    @property
    def activity(self) -> tuple[ZoneMode, float, Direction | None]:
        return (self.mode, self.depth_k, self.direction)

    @property
    def action(self) -> ZoneAction:
        return ZoneAction(self.mode, self.depth_k)

    def to_dict(self) -> dict:
        return {
            "mode": str(self.mode),
            "depth": self.depth_k,
            "dir": None if self.direction is None else str(self.direction),
            "comp": self.compressing,
            "since": self.since_ts,
            "delivery": self.delivery.to_dict(),
            "door": self.regime.door_open,
            "fans": self.regime.fans_on,
            "exhaust": self.regime.exhaust_on,
            "src": self.moisture_source_kg_h,
        }

    @classmethod
    def from_dict(cls, data: dict) -> ZoneRuntime:
        direction = data.get("dir")
        comp = data.get("comp")
        return cls(
            mode=ZoneMode(data.get("mode", "off")),
            depth_k=depth_bin(finite_or(data.get("depth")), direction),
            direction=None if direction is None else Direction(direction),
            compressing=None if comp is None else bool(comp),
            since_ts=finite_or(data.get("since")),
            delivery=DeliveryState.from_dict(data.get("delivery") or {}),
            regime=ZoneRegime(
                bool(data.get("door", True)),
                bool(data.get("fans", False)),
                bool(data.get("exhaust", False)),
            ),
            moisture_source_kg_h=max(0.0, finite_or(data.get("src"))),
        )


@dataclass(frozen=True)
class AuxBoundary:
    """Unconditioned-room boundary: last reading plus a learned contrast.

    While telemetry is missing the boundary is the conditioned mean plus the
    learned contrast, with sigma growing with age, so a cold bathroom stays cold
    without anyone supplying a seasonal offset, and other rooms' weights do
    not change when a reading disappears.
    """

    value_c: float | None = None
    last_ts: float | None = None
    contrast: DecayingMoments = field(default_factory=DecayingMoments)
    rate_k_h: float = 0.0  # last observed rate (wet-room disturbance detection)

    GROWTH_K2_PER_H = 0.25
    CONTRAST_HALF_LIFE_S = 3 * 86400.0
    SIGMA_MAX_K = 4.0

    def estimate(self, now_ts: float, house_mean_c: float) -> tuple[float, float]:
        var_c = self.contrast.variance
        contrast_sigma2 = 4.0 if var_c is None or self.contrast.count < 3 else var_c + 0.04
        if self.value_c is None or self.last_ts is None:
            mean = house_mean_c + (self.contrast.mean if self.contrast.count else 0.0)
            return mean, min(math.sqrt(contrast_sigma2), self.SIGMA_MAX_K)
        age_h = max(0.0, now_ts - self.last_ts) / 3600.0
        if age_h <= 0.25:
            return self.value_c, 0.2
        w = math.exp(-age_h / 2.0)
        mean = w * self.value_c + (1.0 - w) * (house_mean_c + self.contrast.mean)
        sigma = math.sqrt(min(0.04 + self.GROWTH_K2_PER_H * age_h, contrast_sigma2 + 0.04))
        return mean, min(sigma, self.SIGMA_MAX_K)

    def observed(self, value_c: float, ts: float, house_mean_c: float) -> AuxBoundary:
        rate = 0.0
        if self.value_c is not None and self.last_ts is not None and ts > self.last_ts:
            rate = (value_c - self.value_c) / ((ts - self.last_ts) / 3600.0)
        contrast = DecayingMoments(**vars(self.contrast))
        if abs(rate) < WET_DISTURBANCE_K_H:
            contrast.decay_to(ts, self.CONTRAST_HALF_LIFE_S)
            contrast.add(value_c - house_mean_c)
        return AuxBoundary(value_c, ts, contrast, rate)

    def to_dict(self) -> dict:
        return {
            "v": self.value_c,
            "ts": self.last_ts,
            "c": self.contrast.to_dict(),
            "r": self.rate_k_h,
        }

    @classmethod
    def from_dict(cls, data: dict) -> AuxBoundary:
        v, ts = data.get("v"), data.get("ts")
        return cls(
            None if v is None else finite_or(v),
            None if ts is None else finite_or(ts),
            DecayingMoments.from_dict(data.get("c") or {}),
            finite_or(data.get("r")),
        )


@dataclass(frozen=True)
class MoistureState:
    w: float | None = None  # humidity ratio kg/kg
    film_kg: float = 0.0  # condensate on the coil(s)
    last_ts: float | None = None
    # Transient, never persisted: delivery accumulated since ``last_ts`` and
    # the propagated time it covers. Latent learning needs the whole
    # humidity interval, not only the tick that carried the new report.
    delivered_k: float = 0.0
    covered_s: float = 0.0


@dataclass(frozen=True)
class InputsAtTime:
    """The exogenous inputs used at one observation instant."""

    ts: float
    local_hour: float
    outdoor_c: float
    outdoor_sigma_k: float
    outdoor_w: float | None
    solar_scale: float
    rain_sink_k_h: float
    aux_c: tuple[float, ...]
    aux_sigma_k: tuple[float, ...]


@dataclass(frozen=True)
class DynamicState:
    filter: FilterState | None = None
    zones: Mapping[str, ZoneRuntime] = field(default_factory=dict)
    aux: Mapping[str, AuxBoundary] = field(default_factory=dict)
    moisture: Mapping[str, MoistureState] = field(default_factory=dict)
    inputs: InputsAtTime | None = None


# =============================================================================
# Storage, links and moisture learning
# =============================================================================


@dataclass
class StoragePosterior:
    """Diagonal Gaussian over (logit air fraction, log τ_storage)."""

    mean: list[float]
    precision: list[float]
    episodes: int = 0

    @classmethod
    def prior(cls, furniture_factor: float) -> StoragePosterior:
        f0 = min(max(1.5 / max(furniture_factor, 1.0), 0.1), 0.6)
        return cls(
            [_logit(f0), math.log(0.75)],
            [1.0 / STORAGE_PRIOR_SIGMA_LOGIT**2, 1.0 / STORAGE_PRIOR_SIGMA_LOG_TAU**2],
        )

    def params(self) -> StorageParams:
        f = min(max(_expit(self.mean[0]), AIR_FRACTION_MIN), AIR_FRACTION_MAX)
        tau = min(max(math.exp(self.mean[1]), STORAGE_TAU_MIN_H), STORAGE_TAU_MAX_H)
        return StorageParams(f, tau)

    def copy(self) -> StoragePosterior:
        return StoragePosterior(list(self.mean), list(self.precision), self.episodes)


@dataclass(frozen=True)
class LinkReport:
    """Learned multiplier on one auxiliary link (S9)."""

    node_id: str
    aux_id: str
    multiplier: float
    sigma: float | None
    identified: bool
    reason: str  # one of LINK_REASONS
    combined_sigma_w_k: float | None  # 1-sigma of the combined aux + outdoor conductance

    def to_row(self) -> list:
        return [
            self.node_id,
            self.aux_id,
            self.multiplier,
            self.sigma,
            self.identified,
            self.reason,
            self.combined_sigma_w_k,
        ]

    @classmethod
    def from_row(cls, row: Sequence) -> LinkReport | None:
        """Validated restore; ``None`` for a malformed or inconsistent row."""
        try:
            node, aux, mult, reason = str(row[0]), str(row[1]), float(row[2]), str(row[5])
            sigma = None if row[3] is None else float(row[3])
            combined = None if row[6] is None else float(row[6])
            identified = row[4] is True
        except (TypeError, ValueError, IndexError):
            return None
        finite = all(v is None or (math.isfinite(v) and v >= 0.0) for v in (sigma, combined))
        if (
            reason not in LINK_REASONS
            or identified != (reason == "identified")
            or not finite
            or not 0.0 <= mult <= LINK_MULT_MAX
        ):
            return None
        return cls(node, aux, mult, sigma, identified, reason, combined)


@dataclass
class LinkWindow:
    """One quiet window: nominal open-loop path plus tangent sensitivities.

    Transient (never persisted). ``signature`` pins the regimes and the
    multipliers the window linearises around; any change aborts it.
    """

    start_ts: float
    signature: tuple
    spec: NetworkSpec
    net: RCNetwork
    x_nom: list[float]  # open-loop air/storage, no transient gain, no delivery
    tangents: dict[int, list[list[float]]]  # node -> column -> d state / d parameter
    weight: dict[int, float]
    eligible: set[int]


@dataclass
class LinkRow:
    x: list[float]
    y: float
    weight: float
    day: int


@dataclass
class LinkLearner:
    """Aux-link split from independently varying temperature differences (S9).

    Over whole-plant-quiet windows the observed end temperature of each
    sensed node is compared with an open-loop path of the *same* forward
    step at the current multipliers. Regressors are tangent sensitivities of
    that step: d x_end / d multiplier for each aux link and d x_end / d k_out
    scale (nuisance), plus a window intercept for unmodelled mean gain
    (nuisance). Rows are linearised to
    absolute form, so the aux coefficient is (multiplier - 1) whatever the
    linearisation point. Rows pass through a short chronological holdout
    before entering the statistics; a new solution is adopted only when it
    does not worsen the held-out rows. Collinear or unexcited columns are
    refused and the combined aux+outdoor loss uncertainty is reported.
    """

    stats: dict[str, RegressionMoments] = field(default_factory=dict)  # node_id
    holdout: dict[str, list[LinkRow]] = field(default_factory=dict)
    beta: dict[str, list[float]] = field(default_factory=dict)  # last adopted solution
    multipliers: dict[tuple[str, str], float] = field(default_factory=dict)
    reports: dict[tuple[str, str], LinkReport] = field(default_factory=dict)
    window: LinkWindow | None = None

    def copy(self) -> LinkLearner:
        win = None
        if self.window is not None:
            w = self.window
            win = LinkWindow(
                w.start_ts,
                w.signature,
                w.spec,
                w.net,
                list(w.x_nom),
                {k: [list(c) for c in v] for k, v in w.tangents.items()},
                dict(w.weight),
                set(w.eligible),
            )
        return LinkLearner(
            {
                k: RegressionMoments.from_dict(v.to_dict(), v.n_features)
                for k, v in self.stats.items()
            },
            {
                k: [LinkRow(list(r.x), r.y, r.weight, r.day) for r in v]
                for k, v in self.holdout.items()
            },
            {k: list(v) for k, v in self.beta.items()},
            dict(self.multipliers),
            dict(self.reports),
            win,
        )

    def add_row(
        self, topology: Topology, node_index: int, row: LinkRow, scales_w_k: Sequence[float]
    ) -> None:
        """``scales_w_k``: base aux conductances then outdoor (W/K) for this node."""
        node_id = topology.nodes[node_index].node_id
        m = len(topology.aux)
        queue = self.holdout.setdefault(node_id, [])
        queue.append(row)
        if len(queue) <= LINK_HOLDOUT_ROWS:
            return
        oldest = queue.pop(0)
        stats = self.stats.setdefault(node_id, RegressionMoments(m + 2))
        stats.decay(LINK_FORGET)
        stats.add(oldest.x, oldest.y, oldest.weight, oldest.day)
        self._solve(topology, node_index, scales_w_k)

    @staticmethod
    def _mse(rows: Sequence[LinkRow], beta: Sequence[float]) -> float:
        total = math.fsum(r.weight for r in rows)
        err = math.fsum(
            r.weight * (r.y - math.fsum(b * x for b, x in zip(beta, r.x, strict=True))) ** 2
            for r in rows
        )
        return err / total if total > 0.0 else 0.0

    def _solve(self, topology: Topology, node_index: int, scales_w_k: Sequence[float]) -> None:
        node = topology.nodes[node_index]
        stats = self.stats[node.node_id]
        m = len(topology.aux)
        out_i, gain_i = m, m + 1
        prior_prec = [LINK_PRIOR_PREC] * m + [LINK_OUT_PREC, LINK_GAIN_PREC]
        solved = stats.solve([0.0] * (m + 2), prior_prec)
        if solved is None:
            return
        beta, prec = solved
        cov = inverse_spd(prec)
        current = self.beta.get(
            node.node_id,
            [self.multipliers.get((node.node_id, a.aux_id), 1.0) - 1.0 for a in topology.aux]
            + [0.0, 0.0],
        )
        rows = self.holdout.get(node.node_id, [])
        held_ok = (
            self._mse(rows, beta) <= self._mse(rows, current) * (1.0 + LINK_HOLDOUT_TOL) + 1e-6
        )
        for a, aux in enumerate(topology.aux):
            key = (node.node_id, aux.aux_id)
            sigma = combined = None
            if cov is not None:
                sigma = math.sqrt(max(cov[a][a], 0.0))
                ga, go = scales_w_k[a], scales_w_k[out_i]
                var = (
                    ga * ga * cov[a][a] + go * go * cov[out_i][out_i] + 2 * ga * go * cov[a][out_i]
                )
                combined = math.sqrt(max(0.0, var))
            if stats.rows < LINK_MIN_ROWS or len(stats.days) < LINK_MIN_DAYS:
                reason = "insufficient_support"
            elif stats.centered_std(a, gain_i) < LINK_MIN_SENSITIVITY_K:
                reason = "weak_excitation"
            elif abs(stats.centered_correlation(a, out_i, gain_i)) > LINK_COLLINEAR:
                reason = "collinear_with_outdoor"
            elif not held_ok:
                reason = "worse_on_holdout"
            else:
                reason = "identified"
            identified = reason == "identified"
            value = self.multipliers.get(key, 1.0)
            if identified:
                value = min(max(1.0 + beta[a], 0.0), LINK_MULT_MAX)
                self.multipliers[key] = value
            self.reports[key] = LinkReport(
                node.node_id, aux.aux_id, value, sigma, identified, reason, combined
            )
        if held_ok:
            self.beta[node.node_id] = list(beta)

    def to_dict(self) -> dict:
        return {
            "stats": {k: v.to_dict() for k, v in self.stats.items()},
            "holdout": {
                k: [[r.x, r.y, r.weight, r.day] for r in v] for k, v in self.holdout.items()
            },
            "beta": {k: list(v) for k, v in self.beta.items()},
            "mult": [[n, a, v] for (n, a), v in self.multipliers.items()],
            "reports": [r.to_row() for r in self.reports.values()],
        }

    @classmethod
    def from_dict(cls, data: dict, topology: Topology) -> LinkLearner:
        learner = cls()
        m = len(topology.aux) + 2
        nodes = {n.node_id for n in topology.nodes}
        aux = {a.aux_id for a in topology.aux}
        for k, v in (data.get("stats") or {}).items():
            if k in nodes and isinstance(v, dict) and v.get("n") == m:
                learner.stats[k] = RegressionMoments.from_dict(v, m)
        for k, rows in (data.get("holdout") or {}).items():
            if k not in nodes:
                continue
            kept = []
            for r in rows[-LINK_HOLDOUT_ROWS:]:
                x = [float(v) for v in r[0]]
                if len(x) == m and all_finite([*x, float(r[1]), float(r[2])]) and float(r[2]) > 0:
                    kept.append(LinkRow(x, float(r[1]), float(r[2]), int(r[3])))
            learner.holdout[k] = kept
        for k, v in (data.get("beta") or {}).items():
            if k in nodes and isinstance(v, list) and len(v) == m and all_finite(v):
                learner.beta[k] = [float(x) for x in v]
        for row in data.get("mult") or []:
            try:
                n, a, v = str(row[0]), str(row[1]), float(row[2])
            except (TypeError, ValueError, IndexError):
                continue
            if n in nodes and a in aux and math.isfinite(v) and 0.0 <= v <= LINK_MULT_MAX:
                learner.multipliers[(n, a)] = v
        for row in data.get("reports") or []:
            report = LinkReport.from_row(row) if isinstance(row, list) else None
            if report is not None and report.node_id in nodes and report.aux_id in aux:
                learner.reports[(report.node_id, report.aux_id)] = report
        return learner


# =============================================================================
# Snapshot
# =============================================================================


@dataclass(frozen=True, eq=False)
class ModelSnapshot:
    """Read-only parameters plus a private copy of dynamic state.

    Forecasts consume a snapshot; nothing they do can train, consume probe
    budget, reset clocks or alter the live model.
    """

    ts: float
    topology: Topology
    passive: Mapping[str, PassiveRates]
    storage: Mapping[str, StorageParams]
    link_multipliers: Mapping[tuple[str, str], float]
    link_reports: Mapping[tuple[str, str], LinkReport]
    delivery: DeliveryBook  # private copy
    latent_ratio: Mapping[str, float]
    state: DynamicState
    reasons: tuple[str, ...] = ()
    _cache: dict = field(default_factory=dict, repr=False)

    @property
    def zone_ids(self) -> tuple[str, ...]:
        return self.topology.zone_ids

    def response(self, zone_id: str, direction: Direction) -> ResponseModel:
        key = ("response", zone_id, direction)
        if key not in self._cache:
            self._cache[key] = self.delivery.response(zone_id, direction)
        return self._cache[key]

    def runtime(self, zone_id: str) -> ZoneRuntime:
        return self.state.zones.get(zone_id, ZoneRuntime())

    def current_plan(self, label: str = "current") -> ActionPlan:
        """The observed actions continued unchanged (an existing run's plan)."""
        directions = {
            rt.direction
            for rt in (self.runtime(z) for z in self.zone_ids)
            if rt.mode is ZoneMode.CONDITION and rt.direction is not None
        }
        direction = directions.pop() if len(directions) == 1 else None
        actions = {}
        for z in self.zone_ids:
            action = self.runtime(z).action
            if action.mode is ZoneMode.CONDITION and direction is None:
                action = ZoneAction.off()
            actions[z] = action
        return ActionPlan.start(direction, actions, label)

    def attainable(
        self,
        zone_id: str,
        direction: Direction,
        limits: ZoneLimits | None = None,
        lift_k: float | None = None,
    ) -> tuple[DepthOption, ...]:
        """Depth options with clipping, duty, conditional rate and plant input."""
        heads = self.topology.zone(zone_id).heads
        return self.delivery.options(zone_id, direction, heads, limits, lift_k)

    def passive_trusted(self, zone_id: str) -> bool:
        return self.passive[zone_id].quarantine is None

    def air(self, node_index: int) -> float:
        assert self.state.filter is not None
        return self.state.filter.mean[node_index]


# =============================================================================
# Forecast rollout
# =============================================================================


class DeliveryTreatment(StrEnum):
    RETAIN = "retain"  # pending energy, coil tails and queued targets kept
    ZEROED = "zeroed"  # passive diagnostic: no delivery at all


@dataclass(frozen=True)
class Scenario:
    """One deterministic joint perturbation (common to every room)."""

    name: str = "nominal"
    boundary_sigma: float = 0.0  # outdoor and aux shifted by this many sigma
    passive_sigma: float = 0.0  # exchange conductances scaled by (1 + this·sigma_rel)
    gain_sigma: float = 0.0  # gains shifted by this many sigma_q
    rate_factor: float = 1.0  # delivery scale
    duty: float | None = None  # pinned compression fraction (None = expected)
    initial_sigma: float = 0.0  # initial air/storage shifted by this many sigma


@dataclass
class _RunResult:
    air: list[list[float]]  # [grid][node]
    mass: list[list[float]]
    delivered_w: dict[str, list[float]]
    delivered_wh: dict[str, list[float]]
    phase: dict[str, list[Phase]]
    humidity: dict[str, list[float] | None]
    latent_w: dict[str, list[float]]
    film: dict[str, list[float]]
    electrical_w: list[float]
    electrical_wh: list[float]
    electrical_sigma_w: list[float]
    residual_wh: dict[str, float]
    saturated: dict[str, bool]
    audit_wh: float


def _rh_pct(temp_c: float, w: float) -> float:
    p_v = w * P_ATM_PA / (0.622 + w)
    return min(100.0, 100.0 * p_v / saturation_pressure_pa(temp_c))


class _Rollout:
    """Integrates one plan from a snapshot under one or more scenarios."""

    def __init__(
        self,
        snapshot: ModelSnapshot,
        inputs: FutureInputs,
        plan: ActionPlan,
        grid: tuple[float, ...],
        treatment: DeliveryTreatment,
    ) -> None:
        if snapshot.state.filter is None:
            raise ValueError("model has no state yet; observe at least once")
        self.s = snapshot
        self.inputs = inputs
        self.plan = plan
        self.grid = grid
        self.treatment = treatment
        topo = snapshot.topology
        self.topo = topo
        self.n = len(topo.nodes)
        horizon = grid[-1]
        self.segments = plan.segments(topo.zone_ids, horizon)
        self.regimes = {
            z: ZoneRegime(
                inputs.door_open.get(z, snapshot.runtime(z).regime.door_open),
                inputs.indoor_fans_on.get(z, snapshot.runtime(z).regime.fans_on),
                inputs.outdoor_exhaust_on.get(z, snapshot.runtime(z).regime.exhaust_on),
            )
            for z in topo.zone_ids
        }
        times = set(grid)
        times.update(seg.start_s for seg in self.segments)
        times.update(t for t in inputs.knots() if 0.0 < t < horizon)
        ordered = sorted(t for t in times if 0.0 <= t <= horizon)
        fine: list[float] = [ordered[0]]
        for t in ordered[1:]:
            prev = fine[-1]
            pieces = max(1, math.ceil((t - prev) / MAX_SUBSTEP_S - 1e-9))
            fine.extend(prev + (t - prev) * k / pieces for k in range(1, pieces))
            fine.append(t)
        self.times = fine
        self.grid_set = set(grid)
        self.segment_at = {seg.start_s: seg for seg in self.segments}
        # Passive inputs at each boundary, shared by all scenarios.
        house_mean = self._house_mean()
        self.aux_base: list[tuple[float, float]] = []
        for aux in topo.aux:
            boundary = snapshot.state.aux.get(aux.aux_id, AuxBoundary())
            self.aux_base.append(boundary.estimate(snapshot.ts, house_mean))
        # Door regime and passive fit are frozen across all forecast boundaries.
        self.gain_sigma = [
            snapshot.passive[node.zone_id].gain_sigma_k_h(self.regimes[node.zone_id].door_open)
            for node in topo.nodes
        ]
        self.gain_cache: dict[float, list[float]] = {}
        for t in self.times:
            hour = inputs.local_hour_at(t)
            solar = inputs.solar_scale.at(t)
            rain = inputs.rain_sink_k_h.at(t)
            self.gain_cache[t] = [
                snapshot.passive[node.zone_id].gain_k_h(
                    hour, self.regimes[node.zone_id].door_open, solar, rain
                )
                for node in topo.nodes
            ]

    def _house_mean(self) -> float:
        f = self.s.state.filter
        assert f is not None
        vols = [node.volume_m3 for node in self.topo.nodes]
        return math.fsum(v * f.mean[i] for i, v in enumerate(vols)) / math.fsum(vols)

    def _aux_at(self, t: float, scenario: Scenario) -> list[float]:
        out = []
        for k, aux in enumerate(self.topo.aux):
            profile = self.inputs.aux_c.get(aux.aux_id)
            if profile is not None:
                value, sigma = profile.at(t), profile.sigma_at(t)
            else:
                value, sigma = self.aux_base[k]
                sigma = math.sqrt(sigma**2 + AuxBoundary.GROWTH_K2_PER_H * t / 3600.0)
            out.append(value + scenario.boundary_sigma * sigma)
        return out

    def _forcing(
        self, spec: NetworkSpec, t: float, scenario: Scenario, gains: Sequence[float]
    ) -> list[float]:
        outdoor = self.inputs.outdoor_c.at(
            t
        ) + scenario.boundary_sigma * self.inputs.outdoor_c.sigma_at(t)
        aux = self._aux_at(t, scenario)
        q = [0.0] * (2 * self.n)
        for i in range(self.n):
            gain = self.gain_cache[t][i] + gains[i]
            gain += scenario.gain_sigma * self.gain_sigma[i]
            q[i] = (
                spec.outdoor_w_k[i] * outdoor
                + math.fsum(g * a for g, a in zip(spec.aux_w_k[i], aux, strict=True))
                + spec.capacity_wh_k[i] * gain
            )
        return q

    def _responses(self, scenario: Scenario) -> dict[tuple[str, Direction], ResponseModel]:
        out = {}
        for z in self.topo.zone_ids:
            for d in Direction:
                out[(z, d)] = self.s.response(z, d).scaled(scenario.rate_factor, scenario.duty)
        return out

    def _plant(
        self, seg: PlanSegment, responses: Mapping[tuple[str, Direction], ResponseModel]
    ) -> PlantDrive:
        if seg.direction is None or not seg.active_set:
            return PlantDrive(None, 0.0)
        idle = 1.0
        for z in seg.active_set:
            idle *= 1.0 - responses[(z, seg.direction)].duty_at(seg.actions[z].depth_k)
        return PlantDrive(seg.direction, 1.0 - idle)

    def _action_target(
        self,
        zone: str,
        action: ZoneAction,
        direction: Direction | None,
        plant: PlantDrive,
        responses: Mapping[tuple[str, Direction], ResponseModel],
    ) -> tuple[float, bool, float, bool]:
        """(target, fan, effective depth, saturated)."""
        depth, saturated = action.depth_k, False
        if action.mode is ZoneMode.CONDITION:
            limits = self.inputs.limits.get(zone)
            if limits is not None:
                depth, saturated = limits.clip(action.depth_k)
            capped = depth_bin(depth, direction)
            # The last grid step is heat-only: cooling stops at +3 K.
            saturated |= capped < depth_bin(depth)
            depth = capped
        resp_dir = direction or plant.direction or Direction.HEAT
        target, fan = responses[(zone, resp_dir)].target(action.mode, depth, None, plant)
        return target, fan, depth, saturated

    def run(self, scenario: Scenario) -> _RunResult:
        s, topo, n = self.s, self.topo, self.n
        filt = s.state.filter
        assert filt is not None
        storage = {z: s.storage[z] for z in topo.zone_ids}
        scale = 1.0
        if scenario.passive_sigma:
            # One common relative shift; the snapshot's worst zone sigma sets it.
            rel = max(s.passive[z].relative_sigma(self.regimes[z].door_open) for z in topo.zone_ids)
            scale = max(0.05, 1.0 + scenario.passive_sigma * rel)
        spec_key = ("spec", tuple(sorted(self.regimes.items())), round(scale, 9))
        if spec_key not in s._cache:
            spec = _build_spec(topo, s.passive, storage, self.regimes, s.link_multipliers, scale)
            s._cache[spec_key] = (spec, spec.network())
        spec, net = s._cache[spec_key]
        responses = self._responses(scenario)
        x = list(filt.mean[: 2 * n])
        if scenario.initial_sigma:
            for k in range(2 * n):
                x[k] += scenario.initial_sigma * math.sqrt(max(filt.cov[k][k], 0.0))
        gains = list(filt.mean[2 * n : 3 * n])
        slots: dict[str, DeliverySlot] = {}
        for z in topo.zone_ids:
            rt = s.runtime(z)
            state = rt.delivery if self.treatment is DeliveryTreatment.RETAIN else DeliveryState()
            slots[z] = DeliverySlot(
                state,
                responses[(z, Direction.HEAT)].params,
                responses[(z, Direction.COOL)].params,
                spec.zone_capacity_wh_k[z],
                tuple((i, spec.share[i]) for i in topo.zone_node_indices(z)),
            )
        moisture = {z: s.state.moisture.get(z, MoistureState()) for z in topo.zone_ids}
        prev_actions = {z: s.runtime(z).activity for z in topo.zone_ids}
        current_seg = self.segments[0]
        saturated = dict.fromkeys(topo.zone_ids, False)
        out = _RunResult(
            [],
            [],
            {z: [] for z in topo.zone_ids},
            {z: [] for z in topo.zone_ids},
            {z: [] for z in topo.zone_ids},
            {z: ([] if moisture[z].w is not None else None) for z in topo.zone_ids},
            {z: [] for z in topo.zone_ids},
            {z: [] for z in topo.zone_ids},
            [],
            [],
            [],
            {},
            saturated,
            0.0,
        )
        delivered_wh = dict.fromkeys(topo.zone_ids, 0.0)
        electrical_wh = 0.0
        latent_now = dict.fromkeys(topo.zone_ids, 0.0)
        now = s.ts

        def plant_of(seg: PlanSegment) -> PlantDrive:
            return self._plant(seg, responses)

        def apply_segment(seg: PlanSegment, t: float, first: bool) -> None:
            plant = plant_of(seg)
            for z in topo.zone_ids:
                action = seg.actions[z]
                if self.treatment is DeliveryTreatment.ZEROED:
                    continue
                target, fan, depth, sat = self._action_target(
                    z, action, seg.direction, plant, responses
                )
                saturated[z] = saturated[z] or sat
                new = (
                    action.mode,
                    depth,
                    seg.direction if action.mode is ZoneMode.CONDITION else None,
                )
                slot = slots[z]
                resp_dir = _response_direction(seg.direction, action.mode, plant, slot.state)
                resp = responses[(z, resp_dir)]
                # Continuing the observed action needs no command: only the
                # switch from observed to expected compression is delayed.
                continuing = first and new == prev_actions[z]
                slot.state = _schedule_activity(
                    slot.state,
                    resp,
                    prev_actions[z],
                    new,
                    (target, fan),
                    now + t,
                    Evidence.ACKNOWLEDGED if continuing else Evidence.PLANNED,
                )
                prev_actions[z] = new

        def phase_of(z: str, seg: PlanSegment) -> Phase:
            mode = seg.actions[z].mode
            if mode is ZoneMode.CONDITION:
                return Phase.ACTIVE
            if mode is ZoneMode.FAN:
                return Phase.FAN
            slot = slots[z]
            return Phase.PASSIVE if slot.state.is_quiet(slot.params) else Phase.COAST

        def electrical(seg: PlanSegment, x_now: Sequence[float], t: float) -> tuple[float, float]:
            fan_heads = sum(topo.zone(z).heads for z in seg.fan_set)
            fan_w = s.delivery.fan_w(fan_heads)
            if (
                seg.direction is None
                or not seg.active_set
                or self.treatment is DeliveryTreatment.ZEROED
            ):
                return fan_w, 0.0
            heads = sum(topo.zone(z).heads for z in seg.active_set)
            outdoor = self.inputs.outdoor_c.at(t)
            lift = math.fsum(abs(x_now[topo.sensed_index(z)] - outdoor) for z in seg.active_set)
            lift /= len(seg.active_set)
            comp = s.delivery.compress_w(seg.direction, heads, lift)
            p_any = plant_of(seg).probability
            return fan_w + p_any * comp.mean, p_any * comp.sigma

        def record(t: float, x_now: Sequence[float], seg: PlanSegment) -> None:
            out.air.append(list(x_now[:n]))
            out.mass.append(list(x_now[n : 2 * n]))
            for z in topo.zone_ids:
                slot = slots[z]
                out.delivered_w[z].append(
                    slot.state.delivery_k_h(slot.params) * slot.zone_capacity_wh_k
                )
                out.delivered_wh[z].append(delivered_wh[z])
                out.phase[z].append(phase_of(z, seg))
                hum = out.humidity[z]
                if hum is not None:
                    hum.append(moisture[z].w if moisture[z].w is not None else math.nan)
                out.latent_w[z].append(latent_now[z])
                out.film[z].append(moisture[z].film_kg)
            p, sig = electrical(seg, x_now, t)
            out.electrical_w.append(p)
            out.electrical_sigma_w.append(sig)
            out.electrical_wh.append(electrical_wh)

        apply_segment(current_seg, 0.0, True)
        q_prev = self._forcing(spec, self.times[0], scenario, gains)
        if 0.0 in self.grid_set:
            record(0.0, x, current_seg)
        for t0, t1 in zip(self.times, self.times[1:], strict=False):
            if t0 in self.segment_at and t0 > 0.0:
                current_seg = self.segment_at[t0]
                apply_segment(current_seg, t0, False)
            h_h = (t1 - t0) / 3600.0
            decay = math.exp(-h_h / GAIN_TAU_H)
            gains_next = [g * decay for g in gains]
            q_next = self._forcing(spec, t1, scenario, gains_next)
            # Moisture first: evaporation cools the air over this interval.
            evap_w = self._moisture_heat(moisture, slots, current_seg, h_h)
            q0 = list(q_prev)
            q1 = list(q_next)
            for z, w_evap in evap_w.items():
                for i, share in slots[z].shares:
                    q0[i] -= w_evap * share
                    q1[i] -= w_evap * share
            before = {z: slots[z].delivered_k for z in topo.zone_ids}
            p_interval, _ = electrical(current_seg, x, t0)
            res = _coupled_interval(net, x, q0, q1, list(slots.values()), now + t0, now + t1)
            out.audit_wh = max(out.audit_wh, res.audit_wh)
            for z in topo.zone_ids:
                d_k = slots[z].delivered_k - before[z]
                delivered_wh[z] += d_k * slots[z].zone_capacity_wh_k
                latent_now[z] = self._moisture_step(
                    z,
                    moisture,
                    slots[z],
                    d_k,
                    h_h,
                    res.x_mean,
                    t0,
                    t1,
                    current_seg,
                    evap_w.get(z, 0.0),
                )
            electrical_wh += p_interval * h_h
            x = list(res.x)
            gains = gains_next
            q_prev = q_next
            if t1 in self.grid_set:
                seg_at = self.segment_at.get(t1, current_seg)
                record(t1, x, seg_at if t1 in self.segment_at else current_seg)
        for z in topo.zone_ids:
            slot = slots[z]
            out.residual_wh[z] = slot.state.residual_k(slot.params) * slot.zone_capacity_wh_k
        return out

    # ---- moisture -----------------------------------------------------------------

    def _moisture_heat(
        self,
        moisture: dict[str, MoistureState],
        slots: Mapping[str, DeliverySlot],
        seg: PlanSegment,
        h_h: float,
    ) -> dict[str, float]:
        """Mean evaporative cooling (W) of a wet coil with its fan running.

        The film decays exponentially, so the interval mean is the mass it
        actually loses over ``h_h``: the same on any forecast grid.
        """
        out: dict[str, float] = {}
        if h_h <= 0.0:
            return out
        for z, m in moisture.items():
            if m.film_kg <= 0.0:
                continue
            slot = slots[z]
            if seg.actions[z].mode is ZoneMode.FAN or (
                slot.state.fan_on and slot.state.target_k_h == 0.0
            ):
                lost_kg = -m.film_kg * math.expm1(-h_h / EVAP_TAU_H)
                out[z] = lost_kg / h_h * H_FG_WH_KG
        return out

    def _moisture_step(
        self,
        zone: str,
        moisture: dict[str, MoistureState],
        slot: DeliverySlot,
        delivered_k: float,
        h_h: float,
        x_mean: Sequence[float],
        t0: float,
        t1: float,
        seg: PlanSegment,
        evap_w: float,
    ) -> float:
        """Advance humidity ratio and coil film; returns latent removal (W)."""
        m = moisture[zone]
        if m.w is None or h_h <= 0.0:
            return 0.0
        topo, s = self.topo, self.s
        volume = topo.zone_volume(zone)
        reg = self.regimes[zone]
        exchange = s.passive[zone].k_out(reg.door_open, reg.exhaust_on)  # 1/h, outdoor only
        w_out_profile = self.inputs.outdoor_w
        w_out = 0.5 * (w_out_profile.at(t0) + w_out_profile.at(t1)) if w_out_profile else m.w
        source = self.inputs.moisture_source_kg_h.get(zone, s.runtime(zone).moisture_source_kg_h)
        air_c = x_mean[topo.sensed_index(zone)]
        removal = 0.0
        mean_k_h = delivered_k / h_h
        if mean_k_h < 0.0:
            coil_c = air_c - COIL_APPROACH_K
            if m.w > psychro_humidity_ratio(coil_c, 100.0):
                ratio = s.latent_ratio.get(zone, LATENT_RATIO_PRIOR)
                removal = ratio * abs(mean_k_h) * slot.zone_capacity_wh_k / H_FG_WH_KG
        evap = evap_w / H_FG_WH_KG
        mass_air = AIR_DENSITY_KG_M3 * volume
        net_source = source - removal + evap
        if exchange > 1e-9:
            w_eq = w_out + net_source / (mass_air * exchange)
            w_new = w_eq + (m.w - w_eq) * math.exp(-exchange * h_h)
        else:
            w_new = m.w + net_source / mass_air * h_h
        film_cap = FILM_MAX_KG_PER_HEAD * topo.zone(zone).heads
        # Evaporation leaves the film exactly as fast as it enters the air.
        film = m.film_kg - evap * h_h
        film = min(film + removal * h_h, film_cap)
        moisture[zone] = MoistureState(max(w_new, 0.0), max(film, 0.0), m.last_ts)
        return removal * H_FG_WH_KG


# Single-factor +-1 sigma pairs whose half-differences combine into sigma, and
# composite joint draws for planners. All are common across rooms (shared
# weather, shared plant, shared parameter error), never independent per room.
SIGMA_PAIRS = ("boundary", "passive", "gain", "initial", "rate")
SCENARIO_NAMES = (
    "nominal",
    "warm",  # outdoor/aux and gains high, states high
    "cool",  # outdoor/aux and gains low, states low
    "weak_delivery",  # delivery rate -1 sigma
    "strong_delivery",  # delivery rate +1 sigma
    *(f"{name}{sign}" for name in SIGMA_PAIRS for sign in "+-"),
    "duty1",
    "duty0",
)


def _scenario(snapshot: ModelSnapshot, name: str) -> Scenario:
    """The one table of deterministic scenarios (unknown names raise)."""
    rate = math.exp(_rate_sigma_log(snapshot))
    single = {
        "boundary": {"boundary_sigma": 1.0},
        "passive": {"passive_sigma": 1.0},
        "gain": {"gain_sigma": 1.0},
        "initial": {"initial_sigma": 1.0},
    }
    if name == "nominal":
        return Scenario()
    if name in ("warm", "cool"):
        k = 1.0 if name == "warm" else -1.0
        return Scenario(name, boundary_sigma=k, gain_sigma=k, initial_sigma=k)
    if name in ("weak_delivery", "strong_delivery"):
        return Scenario(name, rate_factor=rate if name == "strong_delivery" else 1.0 / rate)
    if name in ("duty1", "duty0"):
        return Scenario(name, duty=1.0 if name == "duty1" else 0.0)
    base, sign = name[:-1], name[-1:]
    k = {"+": 1.0, "-": -1.0}.get(sign)
    if k is None or base not in (*single, "rate"):
        raise ValueError(f"unknown scenario {name!r}")
    if base == "rate":
        return Scenario(name, rate_factor=rate**k)
    return Scenario(name, **{key: k * v for key, v in single[base].items()})


def forecast(
    snapshot: ModelSnapshot,
    inputs: FutureInputs,
    plan: ActionPlan,
    grid_s: Sequence[float],
    *,
    uncertainty: bool = True,
    scenario: str = "nominal",
) -> Trajectory:
    """Roll the coupled model forward under ``plan`` on ``grid_s`` (s from now).

    The free forecast (``ActionPlan.all_off()``) turns future drive off but
    keeps pending energy, storage, current inputs and remaining delivery.
    ``scenario`` selects the central path from ``SCENARIO_NAMES`` (planners
    roll every candidate through the same names); ``uncertainty`` adds the
    sigma band from all single-factor pairs.
    """
    return _trajectory(
        snapshot,
        inputs,
        plan,
        _validate_grid(grid_s),
        DeliveryTreatment.RETAIN,
        uncertainty,
        scenario,
    )


def passive_drift(
    snapshot: ModelSnapshot,
    inputs: FutureInputs,
    grid_s: Sequence[float],
    *,
    uncertainty: bool = False,
) -> Trajectory:
    """Diagnostic: passive drift with delivery explicitly zeroed (no tails)."""
    return _trajectory(
        snapshot,
        inputs,
        ActionPlan.all_off("passive_diagnostic"),
        _validate_grid(grid_s),
        DeliveryTreatment.ZEROED,
        uncertainty,
        "nominal",
    )


def _variance(snapshot: ModelSnapshot, rollout: _Rollout, n_grid: int) -> dict[str, list[float]]:
    """Sensed-node variance from the common scenario pairs plus duty (Bernoulli)."""
    topo = snapshot.topology
    variance = {z: [0.0] * n_grid for z in topo.zone_ids}
    pairs = [(f"{name}+", f"{name}-", 1.0) for name in SIGMA_PAIRS]
    p = _plan_duty(snapshot, rollout)
    if 0.0 < p < 1.0:
        pairs.append(("duty1", "duty0", 2.0 * math.sqrt(p * (1.0 - p))))
    for plus, minus, weight in pairs:
        a = rollout.run(_scenario(snapshot, plus))
        b = rollout.run(_scenario(snapshot, minus))
        for z in topo.zone_ids:
            i = topo.sensed_index(z)
            var = variance[z]
            for k in range(n_grid):
                var[k] += (0.5 * weight * (a.air[k][i] - b.air[k][i])) ** 2
    return variance


def _trajectory(
    snapshot: ModelSnapshot,
    inputs: FutureInputs,
    plan: ActionPlan,
    grid: tuple[float, ...],
    treatment: DeliveryTreatment,
    uncertainty: bool,
    scenario: str,
) -> Trajectory:
    rollout = _Rollout(snapshot, inputs, plan, grid, treatment)
    central = rollout.run(_scenario(snapshot, scenario))
    topo = snapshot.topology
    n_grid = len(grid)
    if uncertainty:
        variance = _variance(snapshot, rollout, n_grid)
    else:
        variance = {z: [0.0] * n_grid for z in topo.zone_ids}
    zones: dict[str, ZoneTrajectory] = {}
    reasons = list(snapshot.reasons)
    for z in topo.zone_ids:
        i = topo.sensed_index(z)
        temps = tuple(row[i] for row in central.air)
        sigmas = [math.sqrt(v) for v in variance[z]]
        hum = central.humidity[z]
        node = topo.nodes[i]
        zones[z] = ZoneTrajectory(
            zone_id=z,
            temp_c=temps,
            temp_low_c=tuple(v - Z90 * sg for v, sg in zip(temps, sigmas, strict=True)),
            temp_high_c=tuple(v + Z90 * sg for v, sg in zip(temps, sigmas, strict=True)),
            sigma_k=tuple(sigmas),
            mass_c=tuple(row[i] for row in central.mass),
            delivered_w=tuple(central.delivered_w[z]),
            delivered_wh=tuple(central.delivered_wh[z]),
            phase=tuple(central.phase[z]),
            humidity_ratio=None if hum is None else tuple(hum),
            rh_pct=None
            if hum is None
            else tuple(_rh_pct(t, w) for t, w in zip(temps, hum, strict=True)),
            latent_w=tuple(central.latent_w[z]),
            condensate_kg=tuple(central.film[z]),
            residual_wh=central.residual_wh[z],
            saturated=central.saturated[z],
            proxy=node.proxy,
        )
        if snapshot.passive[z].quarantine is not None:
            reasons.append(f"passive_{snapshot.passive[z].quarantine}:{z}")
        if node.proxy:
            reasons.append(f"proxy:{z}")
        if not (
            all_finite(temps)
            and all_finite(sigmas)
            and all(TEMP_MIN_C <= v <= TEMP_MAX_C for v in temps)
        ):
            reasons.append(f"invalid_values:{z}")
    capacity = math.fsum(snapshot.passive[n.zone_id].capacity_wh_k(n.volume_m3) for n in topo.nodes)
    if not central.audit_wh <= AUDIT_TOLERANCE * max(capacity, 1.0):
        reasons.append("energy_audit_failed")
    return Trajectory(
        kind=TrajectoryKind.FORECAST
        if treatment is DeliveryTreatment.RETAIN
        else TrajectoryKind.PASSIVE_DIAGNOSTIC,
        issued_ts=snapshot.ts,
        grid_s=grid,
        zones=zones,
        nodes={
            node.node_id: tuple(row[k] for row in central.air) for k, node in enumerate(topo.nodes)
        },
        electrical_w=tuple(central.electrical_w),
        electrical_wh=tuple(central.electrical_wh),
        electrical_sigma_w=tuple(central.electrical_sigma_w),
        plan=plan,
        energy_audit_wh=central.audit_wh,
        scenario=scenario,
        valid=not any(r.startswith(("invalid_values", "energy_audit")) for r in reasons),
        reasons=tuple(dict.fromkeys(reasons)),
    )


def _rate_sigma_log(snapshot: ModelSnapshot) -> float:
    """Common log-sigma of delivery: the largest zone value at chase (capped)."""
    sig = max(
        snapshot.delivery.rate_sigma_log(z, d, -1.0) for z in snapshot.zone_ids for d in Direction
    )
    return min(sig, RATE_SCENARIO_MAX_LOG)


def _plan_duty(snapshot: ModelSnapshot, rollout: _Rollout) -> float:
    duties = []
    for seg in rollout.segments:
        if seg.direction is None:
            continue
        for z in seg.active_set:
            duties.append(snapshot.response(z, seg.direction).duty_at(seg.actions[z].depth_k))
    return math.fsum(duties) / len(duties) if duties else 0.0


def required_delivery_k_h(snapshot: ModelSnapshot, inputs: FutureInputs, zone_id: str) -> float:
    """Signed delivery (K/h of zone capacity) that holds the zone steady now.

    Sums passive heat into every node of the zone (air and storage; the
    internal air-storage exchange cancels) with sibling temperatures, aux
    boundaries, outdoor, gains and transient gain at their current values.
    Positive = heating needed.
    """
    rollout = _Rollout(
        snapshot, inputs, ActionPlan.all_off(), (0.0, 60.0), DeliveryTreatment.ZEROED
    )
    topo = snapshot.topology
    storage = {z: snapshot.storage[z] for z in topo.zone_ids}
    spec = _build_spec(topo, snapshot.passive, storage, rollout.regimes, snapshot.link_multipliers)
    filt = snapshot.state.filter
    assert filt is not None
    n = len(topo.nodes)
    q = rollout._forcing(spec, 0.0, Scenario(), filt.mean[2 * n : 3 * n])
    air = filt.mean[:n]
    members = set(topo.zone_node_indices(zone_id))
    boundary = spec.boundary_total()
    net_w = 0.0
    for i in members:
        net_w += q[i] - boundary[i] * air[i]
        for a, b, g in spec.links:
            if a == i and b not in members:
                net_w += g * (air[b] - air[i])
            elif b == i and a not in members:
                net_w += g * (air[a] - air[i])
    return -net_w / spec.zone_capacity_wh_k[zone_id]


def persistence_inputs(
    snapshot: ModelSnapshot, sigma_growth_k_per_sqrt_h: float = 0.7
) -> FutureInputs:
    """Inputs that hold the last observed exogenous values (sigma grows with √t)."""
    inp = snapshot.state.inputs
    if inp is None:
        raise ValueError("model has no observed inputs yet")
    times = (0.0, 3600.0, 4 * 3600.0, 12 * 3600.0, MAX_HORIZON_S)
    sig = tuple(
        math.sqrt(inp.outdoor_sigma_k**2 + sigma_growth_k_per_sqrt_h**2 * t / 3600.0) for t in times
    )
    return FutureInputs(
        local_hour=inp.local_hour,
        outdoor_c=Profile(times, (inp.outdoor_c,) * len(times), sig),
        outdoor_w=None if inp.outdoor_w is None else Profile.constant(inp.outdoor_w),
        solar_scale=Profile.constant(inp.solar_scale),
        rain_sink_k_h=Profile.constant(inp.rain_sink_k_h),
    )


# =============================================================================
# Observations
# =============================================================================


@dataclass(frozen=True)
class NodeReading:
    node_id: str
    temp_c: float
    sigma_k: float = 0.1
    source_id: str = ""
    observed_ts: float | None = None  # source report time (None = sample time)


@dataclass(frozen=True)
class ZoneObservation:
    zone_id: str
    mode: ZoneMode  # acknowledged head action
    direction: Direction | None = None  # selected direction when CONDITION
    depth_k: float = 0.0
    compressing: bool | None = None  # qualified electrical evidence for this zone
    rh_pct: float | None = None  # paired with the zone's own temperature reading
    command_latency_s: float | None = None  # dispatch → acknowledgement (adapter)
    door_open: bool = True
    indoor_fans_on: bool = False
    outdoor_exhaust_on: bool = False
    moisture_source_kg_h: float = 0.0


@dataclass(frozen=True)
class AuxReading:
    aux_id: str
    temp_c: float
    observed_ts: float | None = None
    exhaust_on: bool = False


@dataclass(frozen=True)
class PlantObservation:
    compressing: bool | None = None
    direction: Direction | None = None
    p_ac_w: float | None = None  # qualified electrical input (None when not qualified)
    phase_held: bool = False


@dataclass(frozen=True, eq=False)
class Observations:
    ts: float
    local_hour: float
    sample_id: int
    outdoor_c: float | None
    outdoor_sigma_k: float = 0.5
    outdoor_rh_pct: float | None = None  # paired with outdoor_c
    solar_scale: float = 1.0
    rain_sink_k_h: float = 0.0
    readings: tuple[NodeReading, ...] = ()
    zones: tuple[ZoneObservation, ...] = ()
    aux: tuple[AuxReading, ...] = ()
    plant: PlantObservation = field(default_factory=PlantObservation)
    passive: Mapping[str, PassiveRates] = field(default_factory=dict)
    unverified_zones: tuple[str, ...] = ()  # explicitly unknown action, never an observed stop


@dataclass(frozen=True)
class Innovation:
    node_id: str
    value_k: float  # observed - predicted
    sigma_k: float
    accepted: bool


@dataclass(frozen=True)
class ModelUpdate:
    model: HouseModel
    accepted: bool
    innovations: tuple[Innovation, ...] = ()
    events: tuple[str, ...] = ()
    reasons: tuple[str, ...] = ()


# =============================================================================
# The learner
# =============================================================================


@dataclass
class HouseModel:
    topology: Topology
    passive: dict[str, PassiveRates]
    storage: dict[str, StoragePosterior]
    links: LinkLearner
    delivery: DeliveryBook
    latent: dict[str, DecayingMoments]
    tracker: EpisodeTracker
    holdout: HoldoutGate
    state: DynamicState
    frozen_passive: dict[str, PassiveRates] = field(default_factory=dict)
    last_sample_id: int | None = None
    regressed_ts: float | None = None  # transient, awaiting confirmation of a clock reset
    reasons: tuple[str, ...] = ()

    @classmethod
    def create(cls, topology: Topology) -> HouseModel:
        passive = {
            z.zone_id: PassiveRates.prior(topology.zone_volume(z.zone_id)) for z in topology.zones
        }
        return cls(
            topology=topology,
            passive=passive,
            storage={z: StoragePosterior.prior(p.furniture_factor) for z, p in passive.items()},
            links=LinkLearner(),
            delivery=DeliveryBook(),
            latent={},
            tracker=EpisodeTracker(),
            holdout=HoldoutGate(),
            state=DynamicState(),
        )

    def aux_link(self, zone_id: str, aux_id: str) -> float:
        """Learned multiplier on the zone's sensed-node link to an aux room (S9).

        The same lookup ``_build_spec`` applies to the network: 1.0 (the passive
        fit's volume convention) until the link learner adopts a split.
        """
        node = self.topology.zone(zone_id).sensed_node
        return self.links.multipliers.get((node, aux_id), 1.0)

    def copy(self) -> HouseModel:
        return HouseModel(
            topology=self.topology,
            passive=dict(self.passive),
            storage={k: v.copy() for k, v in self.storage.items()},
            links=self.links.copy(),
            delivery=self.delivery.copy(),
            latent={k: DecayingMoments(**vars(v)) for k, v in self.latent.items()},
            tracker=self.tracker.copy(),
            holdout=self.holdout.copy(),
            state=self.state,
            frozen_passive=dict(self.frozen_passive),
            last_sample_id=self.last_sample_id,
            regressed_ts=self.regressed_ts,
            reasons=self.reasons,
        )

    def latent_ratio(self, zone_id: str) -> float:
        cell = self.latent.get(zone_id)
        if cell is None or cell.count < 3:
            return LATENT_RATIO_PRIOR
        return min(max(cell.mean, 0.0), LATENT_RATIO_MAX)

    def snapshot(self) -> ModelSnapshot:
        ts = self.state.filter.ts if self.state.filter is not None else 0.0
        return ModelSnapshot(
            ts=ts,
            topology=self.topology,
            passive=dict(self.passive),
            storage={z: p.params() for z, p in self.storage.items()},
            link_multipliers=dict(self.links.multipliers),
            link_reports=dict(self.links.reports),
            delivery=self.delivery.copy(),
            latent_ratio={z: self.latent_ratio(z) for z in self.topology.zone_ids},
            state=self.state,
            reasons=self.reasons,
        )

    # ---- persistence -------------------------------------------------------------

    def to_dict(self) -> dict:
        st = self.state
        return {
            "schema": SCHEMA_VERSION,
            "fingerprint": self.topology.fingerprint(),
            "zone_fingerprints": {
                z: self.topology.zone_fingerprint(z) for z in self.topology.zone_ids
            },
            "storage": {z: [p.mean, p.precision, p.episodes] for z, p in self.storage.items()},
            "links": self.links.to_dict(),
            "delivery": self.delivery.to_dict(),
            "latent": {z: v.to_dict() for z, v in self.latent.items()},
            "holdout": self.holdout.to_dict(),
            "filter": None if st.filter is None else st.filter.to_dict(),
            "zones": {z: rt.to_dict() for z, rt in st.zones.items()},
            "aux": {a: b.to_dict() for a, b in st.aux.items()},
            "moisture": {z: [m.w, m.film_kg, m.last_ts] for z, m in st.moisture.items()},
        }

    @classmethod
    def from_dict(cls, data: dict, topology: Topology, now_ts: float) -> HouseModel:
        """Restore with validation; corrupt or mismatched blocks are dropped
        individually and named in ``reasons``. Dynamic state survives only a
        short, forward gap; delivery queues are expired, pending scores and
        open episodes discarded (the gap hides the phase)."""
        model = cls.create(topology)
        reasons: list[str] = []
        if not isinstance(data, dict):
            model.reasons = ("restore_not_a_mapping",)
            return model
        schema = data.get("schema")
        if not isinstance(schema, int) or schema > SCHEMA_VERSION:
            model.reasons = ("restore_future_or_unknown_schema",)
            return model
        saved = data.get("zone_fingerprints") or {}
        zones = [z for z in topology.zone_ids if saved.get(z) == topology.zone_fingerprint(z)]
        for z in topology.zone_ids:
            if z not in zones:
                reasons.append(f"restore_zone_changed:{z}")

        def block(name: str, fn) -> None:
            try:
                fn()
            except (KeyError, TypeError, ValueError, IndexError, AttributeError):
                reasons.append(f"restore_corrupt:{name}")

        def load_storage() -> None:
            for z, row in (data.get("storage") or {}).items():
                if z not in zones:
                    continue
                mean, prec, n = [float(v) for v in row[0]], [float(v) for v in row[1]], int(row[2])
                if len(mean) == 2 and len(prec) == 2 and all_finite(mean + prec) and min(prec) > 0:
                    post = StoragePosterior(mean, [min(p, PRECISION_MAX) for p in prec], max(0, n))
                    post.params()
                    model.storage[z] = post

        def load_links() -> None:
            if data.get("fingerprint") == topology.fingerprint():
                model.links = LinkLearner.from_dict(data.get("links") or {}, topology)

        def load_delivery() -> None:
            model.delivery = DeliveryBook.from_dict(data.get("delivery") or {}, zones)

        def load_latent() -> None:
            for z, v in (data.get("latent") or {}).items():
                if z in zones:
                    model.latent[z] = DecayingMoments.from_dict(v)

        def load_holdout() -> None:
            model.holdout = HoldoutGate.from_dict(data.get("holdout") or {}, zones)

        def load_dynamic() -> None:
            raw = data.get("filter")
            if raw is None:
                return
            filt = FilterState.from_dict(raw, len(topology.nodes))
            gap = now_ts - filt.ts
            if gap < 0.0:
                reasons.append("restore_state_from_future")
                return
            if gap > MAX_GAP_S or len(zones) != len(topology.zone_ids):
                reasons.append("restore_state_expired")
                return
            runtimes = {}
            for z, v in (data.get("zones") or {}).items():
                if z in zones:
                    rt = ZoneRuntime.from_dict(v)
                    runtimes[z] = replace(rt, delivery=rt.delivery.expired(now_ts))
            aux = {}
            for a, v in (data.get("aux") or {}).items():
                if a in {x.aux_id for x in topology.aux}:
                    aux[a] = AuxBoundary.from_dict(v)
            moisture = {}
            for z, row in (data.get("moisture") or {}).items():
                if z in zones:
                    w = None if row[0] is None else finite_or(row[0], math.nan)
                    if w is not None and not (0.0 <= w < 0.1):
                        w = None
                    moisture[z] = MoistureState(w, max(0.0, finite_or(row[1])), None)
            model.state = DynamicState(filt, runtimes, aux, moisture, None)

        for name, fn in (
            ("storage", load_storage),
            ("links", load_links),
            ("delivery", load_delivery),
            ("latent", load_latent),
            ("holdout", load_holdout),
            ("dynamic", load_dynamic),
        ):
            block(name, fn)
        model.reasons = tuple(reasons)
        return model


def _day_ordinal(ts: float, local_hour: float) -> int:
    return round((ts - local_hour * 3600.0) / 86400.0)


class _Observer:
    """One transactional observation step on a private model copy."""

    def __init__(self, model: HouseModel, obs: Observations, dt_s: float) -> None:
        self.m = model
        self.obs = obs
        self.dt_s = dt_s
        self.topo = model.topology
        self.n = len(model.topology.nodes)
        self.events: list[str] = []
        self.reasons: list[str] = []
        self.innovations: list[Innovation] = []
        self.zone_obs = {z.zone_id: z for z in obs.zones if z.zone_id in self.topo.zone_ids}
        if obs.unverified_zones:
            self.reasons.append("unverified_heads")
        self.readings: dict[int, NodeReading] = {}
        for r in obs.readings:
            try:
                idx = self.topo.node_index(r.node_id)
            except KeyError:
                self.reasons.append(f"unknown_node:{r.node_id}")
                continue
            valid_sigma = math.isfinite(r.sigma_k) and r.sigma_k >= 0.0
            if not (
                valid_sigma and math.isfinite(r.temp_c) and TEMP_MIN_C <= r.temp_c <= TEMP_MAX_C
            ):
                self.reasons.append(f"reading_rejected:{r.node_id}")
                continue
            if r.observed_ts is not None and (
                not math.isfinite(r.observed_ts) or r.observed_ts > obs.ts + 1.0
            ):
                self.reasons.append(f"reading_future:{r.node_id}")
                continue
            self.readings[idx] = r

    # ---- helpers ------------------------------------------------------------------

    def spec(self, regimes: Mapping[str, ZoneRegime]) -> NetworkSpec:
        storage = {z: p.params() for z, p in self.m.storage.items()}
        return _build_spec(self.topo, self.m.passive, storage, regimes, self.m.links.multipliers)

    def house_mean(self, mean: Sequence[float]) -> float:
        vols = [node.volume_m3 for node in self.topo.nodes]
        return math.fsum(v * mean[i] for i, v in enumerate(vols)) / math.fsum(vols)

    def inputs_now(self, mean: Sequence[float], aux: Mapping[str, AuxBoundary]) -> InputsAtTime:
        o = self.obs
        prev = self.m.state.inputs
        outdoor = o.outdoor_c
        sigma = o.outdoor_sigma_k
        if outdoor is None or not math.isfinite(outdoor):
            if prev is None:
                outdoor, sigma = self.house_mean(mean), 10.0
                self.reasons.append("no_outdoor")
            else:
                outdoor = prev.outdoor_c
                sigma = math.sqrt(prev.outdoor_sigma_k**2 + 0.5 * max(self.dt_s, 0.0) / 3600.0)
                self.reasons.append("outdoor_held")
        w_out = None
        if (
            o.outdoor_rh_pct is not None
            and o.outdoor_c is not None
            and 0.0 < o.outdoor_rh_pct <= 100.0
        ):
            w_out = psychro_humidity_ratio(o.outdoor_c, o.outdoor_rh_pct)
        house = self.house_mean(mean)
        aux_vals, aux_sig = [], []
        for spec in self.topo.aux:
            value, sig = aux.get(spec.aux_id, AuxBoundary()).estimate(o.ts, house)
            aux_vals.append(value)
            aux_sig.append(sig)
        return InputsAtTime(
            ts=o.ts,
            local_hour=o.local_hour % 24.0,
            outdoor_c=outdoor,
            outdoor_sigma_k=max(sigma, 0.0),
            outdoor_w=w_out,
            solar_scale=min(max(finite_or(o.solar_scale, 1.0), 0.0), 1.0),
            rain_sink_k_h=min(finite_or(o.rain_sink_k_h), 0.0),
            aux_c=tuple(aux_vals),
            aux_sigma_k=tuple(aux_sig),
        )

    def forcing(
        self,
        spec: NetworkSpec,
        inp: InputsAtTime,
        regimes: Mapping[str, ZoneRegime],
        gains: Sequence[float],
        passive: Mapping[str, PassiveRates],
    ) -> list[float]:
        q = [0.0] * (2 * self.n)
        for i, node in enumerate(self.topo.nodes):
            reg = regimes[node.zone_id]
            gain = passive[node.zone_id].gain_k_h(
                inp.local_hour, reg.door_open, inp.solar_scale, inp.rain_sink_k_h
            )
            q[i] = (
                spec.outdoor_w_k[i] * inp.outdoor_c
                + math.fsum(g * a for g, a in zip(spec.aux_w_k[i], inp.aux_c, strict=True))
                + spec.capacity_wh_k[i] * (gain + gains[i])
            )
        return q

    # ---- main ---------------------------------------------------------------------

    def run(self) -> None:
        o, m = self.obs, self.m
        if not (math.isfinite(o.ts) and math.isfinite(o.local_hour)):
            raise ValueError("observation timestamp not finite")
        for z, rates in o.passive.items():
            if z in m.passive:
                m.passive[z] = rates
                if rates.quarantine is not None:
                    self.reasons.append(f"passive_{rates.quarantine}:{z}")
        filt = m.state.filter
        if filt is None:
            self.initialise()
            return
        elapsed = o.ts - filt.ts
        if not math.isfinite(self.dt_s) or abs(self.dt_s - elapsed) > ELAPSED_TOLERANCE_S:
            self.reasons.append("elapsed_mismatch")
        # Ignore a single out-of-order sample. Two increasing timestamps on
        # the earlier clock confirm a reset. Never propagate across it.
        earlier, m.regressed_ts = m.regressed_ts, None
        if elapsed == 0.0:
            self.reasons.append("zero_elapsed")
            return
        if elapsed < 0.0:
            self.reasons.append("clock_regression")
            if earlier is None or o.ts <= earlier or not self.readings:
                m.regressed_ts = o.ts
                return
            m.state = DynamicState()
        if elapsed < 0.0 or elapsed > MAX_GAP_S:
            self.reasons.append("gap_reinitialised")
            for ep in m.tracker.interrupt():
                self.events.append(f"episode_censored_gap:{ep.zone_id}")
            m.links.window = None
            m.frozen_passive.clear()
            self.initialise()
            return
        self.dt_s = elapsed
        learn = elapsed <= LEARN_GAP_S
        if not learn:
            self.reasons.append("long_step_no_learning")
        self.step(filt, learn)

    def regimes(self) -> dict[str, ZoneRegime]:
        out = {}
        for z in self.topo.zone_ids:
            zo = self.zone_obs.get(z)
            prev = self.m.state.zones.get(z, ZoneRuntime()).regime
            out[z] = (
                prev
                if zo is None
                else ZoneRegime(zo.door_open, zo.indoor_fans_on, zo.outdoor_exhaust_on)
            )
        return out

    def initialise(self) -> None:
        o, m, n = self.obs, self.m, self.n
        observed = {i: r.temp_c for i, r in self.readings.items()}
        if not observed:
            raise ValueError("cannot initialise without any room reading")
        fallback = math.fsum(observed.values()) / len(observed)
        mean = [0.0] * (3 * n)
        cov = [[0.0] * (3 * n) for _ in range(3 * n)]
        for i, node in enumerate(self.topo.nodes):
            sensed = self.topo.sensed_index(node.zone_id)
            if i in observed:
                value, var = (
                    observed[i],
                    self.readings[i].sigma_k ** 2 + (PROXY_SIGMA_K**2 if node.proxy else 0.0),
                )
            elif sensed in observed:
                value, var = observed[sensed], 1.0
            else:
                value, var = fallback, INIT_UNOBSERVED_VAR
            mean[i] = mean[n + i] = value
            cov[i][i] = max(var, VAR_MIN)
            cov[n + i][n + i] = var + INIT_MASS_VAR
            cov[i][n + i] = cov[n + i][i] = var
            cov[2 * n + i][2 * n + i] = INIT_GAIN_VAR
        sources = tuple(
            self.readings[i].source_id if i in self.readings else None for i in range(n)
        )
        last = tuple(
            (o.ts if r.observed_ts is None else r.observed_ts)
            if (r := self.readings.get(i)) is not None
            else None
            for i in range(n)
        )
        filt = FilterState(
            o.ts,
            tuple(mean),
            tuple(tuple(r) for r in cov),
            sources,
            last,
            (0,) * n,
            (o.ts + SOURCE_SETTLE_S,) * n,
        )
        regimes = self.regimes()
        zones = {}
        for z in self.topo.zone_ids:
            # Whatever ran before the (re)start is unknown: an observed action
            # is taken as already established (steady delivery, no delay).
            rt = ZoneRuntime(since_ts=o.ts, regime=regimes[z])
            zo = self.zone_obs.get(z)
            if zo is not None:
                rt = self._runtime_from(rt, zo, o.ts)
                target, fan = rt.delivery.final_target
                params = m.delivery.params(
                    z, _response_direction(rt.direction, rt.mode, self._plant_drive(), rt.delivery)
                )
                rt = replace(
                    rt,
                    delivery=DeliveryState.steady(target, fan, params),
                    awaiting_activation_ts=None,
                )
            zones[z] = rt
        aux = dict(m.state.aux)
        house = self.house_mean(mean)
        for r in self.obs.aux:
            if r.aux_id in {a.aux_id for a in self.topo.aux} and math.isfinite(r.temp_c):
                aux[r.aux_id] = aux.get(r.aux_id, AuxBoundary()).observed(r.temp_c, o.ts, house)
        moisture = self._moisture_observed(dict(m.state.moisture), mean, learn=False)
        m.state = DynamicState(filt, zones, aux, moisture, self.inputs_now(mean, aux))
        m.last_sample_id = o.sample_id
        self.events.append("initialised")

    def _runtime_from(self, rt: ZoneRuntime, zo: ZoneObservation, ts: float) -> ZoneRuntime:
        """Apply the observed activity to a zone runtime (schedules delivery)."""
        mode = zo.mode
        direction = zo.direction if mode is ZoneMode.CONDITION else None
        if mode is ZoneMode.CONDITION and direction is None:
            mode = ZoneMode.OFF
            self.reasons.append(f"condition_without_direction:{zo.zone_id}")
        depth = (
            depth_bin(zo.depth_k, zo.direction)
            if mode is ZoneMode.CONDITION and math.isfinite(zo.depth_k)
            else 0.0
        )
        new_activity = (mode, depth, direction)
        plant = self._plant_drive()
        resp_dir = _response_direction(direction, mode, plant, rt.delivery)
        response = self.m.delivery.response(zo.zone_id, resp_dir)
        changed = new_activity != rt.activity
        # Preserve the existing drive across meter skew without fabricating a
        # duty sample, activation latency, or evidence for a new head action.
        compression = zo.compressing
        if (
            self.obs.plant.phase_held
            and not changed
            and rt.compressing is self.obs.plant.compressing
        ):
            compression = rt.compressing
        target = response.target(mode, depth, compression, plant)
        evidence = Evidence.COMPRESSION if zo.compressing is not None else Evidence.ACKNOWLEDGED
        delivery = _schedule_activity(
            rt.delivery, response, rt.activity, new_activity, target, ts, evidence
        )
        # Only a measured solo start followed continuously to its first
        # compression edge identifies activation. Unknown power, overlapping
        # heads and depth changes cannot time a start.
        awaiting = rt.awaiting_activation_ts
        if (
            direction is None
            or zo.compressing is None
            or self.obs.plant.phase_held
            or self.obs.unverified_zones
            or self.dt_s > LEARN_GAP_S
            or any(
                other.mode is ZoneMode.CONDITION and other.zone_id != zo.zone_id
                for other in self.zone_obs.values()
            )
        ):
            awaiting = None
        elif changed:
            awaiting = ts if rt.mode is not ZoneMode.CONDITION and not zo.compressing else None
        elif awaiting is not None and zo.compressing:
            self.m.delivery.record_latency(zo.zone_id, direction, "activation_s", ts - awaiting, ts)
            awaiting = None
        if zo.command_latency_s is not None and direction is not None and changed:
            self.m.delivery.record_latency(
                zo.zone_id, direction, "command_s", zo.command_latency_s, ts
            )
        return replace(
            rt,
            mode=mode,
            depth_k=depth,
            direction=direction,
            compressing=compression,
            since_ts=ts if changed else rt.since_ts,
            awaiting_activation_ts=awaiting,
            session_counted=rt.session_counted and not changed,
            delivery=delivery,
            regime=ZoneRegime(zo.door_open, zo.indoor_fans_on, zo.outdoor_exhaust_on),
            moisture_source_kg_h=max(0.0, finite_or(zo.moisture_source_kg_h)),
        )

    def _plant_drive(self) -> PlantDrive:
        p = self.obs.plant
        if p.direction is None or p.compressing is None:
            return PlantDrive(None, 0.0)
        return PlantDrive(p.direction, 1.0 if p.compressing else 0.0)

    def step(self, filt: FilterState, learn: bool) -> None:
        m, o, n = self.m, self.obs, self.n
        prev_inputs = m.state.inputs
        regimes_prev = {z: m.state.zones.get(z, ZoneRuntime()).regime for z in self.topo.zone_ids}
        spec = self.spec(regimes_prev)
        net = spec.network()
        # Aux boundaries take this sample's readings (with wet-room disturbance).
        aux = dict(m.state.aux)
        house = self.house_mean(filt.mean)
        aux_specs = {a.aux_id: a for a in self.topo.aux}
        disturbed = False
        exhaust = False
        for r in o.aux:
            if r.aux_id not in aux_specs or not math.isfinite(r.temp_c):
                continue
            new = aux.get(r.aux_id, AuxBoundary()).observed(r.temp_c, r.observed_ts or o.ts, house)
            if aux_specs[r.aux_id].wet and abs(new.rate_k_h) >= WET_DISTURBANCE_K_H:
                disturbed = True
            exhaust = exhaust or r.exhaust_on
            aux[r.aux_id] = new
        inp_now = self.inputs_now(filt.mean, aux)
        inp_prev = prev_inputs or inp_now
        gains0 = filt.mean[2 * n : 3 * n]
        decay = math.exp(-self.dt_s / 3600.0 / GAIN_TAU_H)
        gains1 = [g * decay for g in gains0]
        q0 = self.forcing(spec, inp_prev, regimes_prev, gains0, m.passive)
        q1 = self.forcing(spec, inp_now, regimes_prev, gains1, m.passive)
        # Delivery over the interval follows the activity in effect (ZOH).
        slots: dict[str, DeliverySlot] = {}
        for z in self.topo.zone_ids:
            rt = m.state.zones.get(z, ZoneRuntime())
            slots[z] = DeliverySlot(
                rt.delivery,
                m.delivery.params(z, Direction.HEAT),
                m.delivery.params(z, Direction.COOL),
                spec.zone_capacity_wh_k[z],
                tuple((i, spec.share[i]) for i in self.topo.zone_node_indices(z)),
            )
        res = _coupled_interval(
            net, filt.mean[: 2 * n], q0, q1, list(slots.values()), filt.ts, o.ts
        )
        mean = list(res.x) + gains1
        cov = self._propagate_cov(filt, net, spec, slots, inp_prev, inp_now)
        mean, cov, filt_meta = self._update(filt, mean, cov, learn)
        new_filter = FilterState(o.ts, tuple(mean), tuple(tuple(r) for r in cov), *filt_meta)
        # Zone runtimes: duty for the elapsed interval, then the new activity.
        zones = {}
        for z in self.topo.zone_ids:
            rt = replace(m.state.zones.get(z, ZoneRuntime()), delivery=slots[z].state)
            zo = self.zone_obs.get(z)
            if (
                learn
                and rt.mode is ZoneMode.CONDITION
                and rt.direction is not None
                and zo is not None
            ):
                same = (
                    zo.mode is ZoneMode.CONDITION
                    and zo.direction == rt.direction
                    and depth_bin(zo.depth_k, zo.direction) == rt.depth_k
                )
                if same and zo.compressing is not None:
                    m.delivery.record_duty(
                        z,
                        rt.direction,
                        rt.depth_k,
                        zo.compressing,
                        self.dt_s / 3600.0,
                        not rt.session_counted,
                        o.ts,
                    )
                    rt = replace(rt, session_counted=True)
            if z in o.unverified_zones:
                # The last selection is not a new observation. Retain the
                # physical tail, but don't drive it indefinitely or replay
                # this hole as time at the previous action.
                rt = replace(
                    rt,
                    compressing=None,
                    awaiting_activation_ts=None,
                    delivery=replace(rt.delivery, target_k_h=0.0, pending=()),
                )
                m.tracker.interrupt(z)
                m.frozen_passive.pop(z, None)
            elif zo is not None:
                rt = self._runtime_from(rt, zo, o.ts)
            zones[z] = rt
        if learn and not o.unverified_zones:
            self._record_power(zones, mean)
        moisture = self._moisture_observed(dict(m.state.moisture), mean, learn=learn, slots=slots)
        m.state = DynamicState(new_filter, zones, aux, moisture, inp_now)
        m.last_sample_id = o.sample_id
        if o.unverified_zones:
            m.links.window = None
        if learn:
            if not o.unverified_zones:
                self._links(inp_prev, inp_now, disturbed, exhaust)
            self._episodes(spec, mean, inp_now)

    # ---- covariance ---------------------------------------------------------------

    def _propagate_cov(
        self,
        filt: FilterState,
        net: RCNetwork,
        spec: NetworkSpec,
        slots: Mapping[str, DeliverySlot],
        inp_prev: InputsAtTime,
        inp_now: InputsAtTime,
    ) -> list[list[float]]:
        n = self.n
        h = self.dt_s / 3600.0
        size = 3 * n
        phi = net.transition(h)
        decay = math.exp(-h / GAIN_TAU_H)
        # Response of the thermal states to a unit transient gain on node j.
        psi = []
        for j in range(n):
            unit0 = [0.0] * (2 * n)
            unit1 = [0.0] * (2 * n)
            unit0[j] = spec.capacity_wh_k[j]
            unit1[j] = spec.capacity_wh_k[j] * decay
            psi.append(list(net.step([0.0] * (2 * n), unit0, unit1, h).x_end))
        f = [[0.0] * size for _ in range(size)]
        for i in range(2 * n):
            for j in range(2 * n):
                f[i][j] = phi[i][j]
            for j in range(n):
                f[i][2 * n + j] = psi[j][i]
        for j in range(n):
            f[2 * n + j][2 * n + j] = decay
        p = filt.cov
        fp = [
            [math.fsum(f[i][k] * p[k][j] for k in range(size)) for j in range(size)]
            for i in range(size)
        ]
        cov = [
            [math.fsum(fp[i][k] * f[j][k] for k in range(size)) for j in range(size)]
            for i in range(size)
        ]
        out_sigma = 0.5 * (inp_prev.outdoor_sigma_k + inp_now.outdoor_sigma_k)
        aux_sigma = [
            0.5 * (a + b) for a, b in zip(inp_prev.aux_sigma_k, inp_now.aux_sigma_k, strict=True)
        ]
        caps = spec.capacity_wh_k
        for i in range(n):
            ca = caps[i] * spec.storage[i].air_fraction
            var = Q_AIR_K2_PER_H * h
            var += (spec.outdoor_w_k[i] / ca * out_sigma * h) ** 2
            for g, sg in zip(spec.aux_w_k[i], aux_sigma, strict=True):
                var += (g / ca * sg * h) ** 2
            zone = self.topo.nodes[i].zone_id
            rt = self.m.state.zones.get(zone, ZoneRuntime())
            if (
                rt.mode is ZoneMode.CONDITION
                and rt.compressing is None
                and rt.direction is not None
            ):
                resp = self.m.delivery.response(zone, rt.direction)
                duty = resp.duty_at(rt.depth_k)
                spread = resp.rate(rt.depth_k) * math.sqrt(duty * (1.0 - duty))
                var += (spread * spec.zone_capacity_wh_k[zone] * spec.share[i] / ca * h) ** 2
            cov[i][i] += var
            cov[n + i][n + i] += Q_MASS_K2_PER_H * h
            cov[2 * n + i][2 * n + i] += Q_GAIN_PER_H * h
        return cov

    # ---- measurement update -----------------------------------------------------------

    def _update(
        self, filt: FilterState, mean: list[float], cov: list[list[float]], learn: bool
    ) -> tuple[list[float], list[list[float]], tuple]:
        o, n, m = self.obs, self.n, self.m
        size = 3 * n
        sources = list(filt.sources)
        last = list(filt.last_obs_ts)
        rejects = list(filt.rejects)
        learn_after = list(filt.learn_after_ts)
        passive_now = {z: self._zone_passive(z) for z in self.topo.zone_ids}
        # Downstream learners see only readings accepted by this update.
        # The filter clock still advances on a rejected report, so its
        # reappearance cannot count as another rejection or observation.
        candidates, self.readings = self.readings, {}
        for i, r in sorted(candidates.items()):
            node = self.topo.nodes[i]
            zone = node.zone_id
            obs_ts = r.observed_ts if r.observed_ts is not None else o.ts
            if last[i] is not None and obs_ts <= last[i]:
                self.reasons.append(f"stale_reading:{node.node_id}")
                continue
            r_var = max(r.sigma_k, 0.01) ** 2 + (PROXY_SIGMA_K**2 if node.proxy else 0.0)
            if sources[i] is not None and r.source_id != sources[i]:
                self._reanchor(mean, cov, i, r.temp_c, r_var)
                sources[i] = r.source_id
                last[i] = obs_ts
                rejects[i] = 0
                learn_after[i] = o.ts + SOURCE_SETTLE_S
                self.events.append(f"source_changed:{node.node_id}")
                for ep in m.tracker.interrupt(zone):
                    self.events.append(f"episode_censored_source:{ep.zone_id}")
                m.links.window = None
                continue
            sources[i] = r.source_id
            s_total = cov[i][i] + r_var
            nu = r.temp_c - mean[i]
            z_score = nu / math.sqrt(s_total)
            if abs(z_score) > OUTLIER_N:
                rejects[i] += 1
                self.innovations.append(Innovation(node.node_id, nu, math.sqrt(s_total), False))
                if rejects[i] >= REANCHOR_REJECTS:
                    self._reanchor(mean, cov, i, r.temp_c, r_var)
                    rejects[i] = 0
                    learn_after[i] = o.ts + SOURCE_SETTLE_S
                    self.events.append(f"reanchored:{node.node_id}")
                last[i] = obs_ts
                continue
            rejects[i] = 0
            r_eff = r_var
            if abs(z_score) > HUBER_N:
                r_eff = r_var + s_total * (abs(z_score) / HUBER_N - 1.0)
            s_eff = cov[i][i] + r_eff
            gain = [cov[k][i] / s_eff for k in range(size)]
            # Storage is only weakly observable; while a zone's delivery is in
            # play its mismatch belongs to the disturbance state, not to a
            # drifting storage temperature (consider-state update).
            for j in range(n):
                if not passive_now[self.topo.nodes[j].zone_id]:
                    gain[n + j] = 0.0
            for k in range(size):
                mean[k] += gain[k] * nu
            # Joseph form keeps the covariance PSD for masked gains.
            ikh = [
                [(1.0 if a == b else 0.0) - (gain[a] if b == i else 0.0) for b in range(size)]
                for a in range(size)
            ]
            tmp = [
                [math.fsum(ikh[a][k] * cov[k][b] for k in range(size)) for b in range(size)]
                for a in range(size)
            ]
            cov = [
                [
                    math.fsum(tmp[a][k] * ikh[b][k] for k in range(size))
                    + gain[a] * r_eff * gain[b]
                    for b in range(size)
                ]
                for a in range(size)
            ]
            last[i] = obs_ts
            self.readings[i] = r
            self.innovations.append(Innovation(node.node_id, nu, math.sqrt(s_total), True))
        cov = symmetrize(cov)
        for k in range(size):
            if not math.isfinite(cov[k][k]) or cov[k][k] < VAR_MIN or cov[k][k] > VAR_MAX:
                cov[k][k] = (
                    min(max(cov[k][k], VAR_MIN), VAR_MAX) if math.isfinite(cov[k][k]) else VAR_MAX
                )
                self.reasons.append("covariance_clamped")
        for k in range(2 * n):
            if not (TEMP_MIN_C <= mean[k] <= TEMP_MAX_C):
                raise ValueError("state left physical bounds")
        for k in range(2 * n, size):
            mean[k] = min(max(mean[k], -GAIN_MAX_K_H), GAIN_MAX_K_H)
        if not all_finite(mean) or not matrix_finite(cov):
            raise ValueError("filter produced non-finite values")
        return mean, cov, (tuple(sources), tuple(last), tuple(rejects), tuple(learn_after))

    @staticmethod
    def _reanchor(
        mean: list[float], cov: list[list[float]], i: int, value: float, var: float
    ) -> None:
        size = len(mean)
        n = size // 3
        mean[i] = value
        for k in range(size):
            cov[i][k] = cov[k][i] = 0.0
            cov[n + i][k] = cov[k][n + i] = 0.0 if k != n + i else cov[n + i][n + i]
        cov[i][i] = max(var, VAR_MIN)
        cov[n + i][n + i] = min(cov[n + i][n + i] + INIT_MASS_VAR, VAR_MAX)
        cov[i][n + i] = cov[n + i][i] = 0.0

    def _zone_passive(self, zone: str) -> bool:
        rt = self.m.state.zones.get(zone, ZoneRuntime())
        if rt.mode is not ZoneMode.OFF:
            return False
        params = self.m.delivery.params(zone, _delivery_direction(rt.delivery) or Direction.HEAT)
        return rt.delivery.is_quiet(params)

    # ---- electrical, moisture ------------------------------------------------------------

    def _record_power(self, zones: Mapping[str, ZoneRuntime], mean: Sequence[float]) -> None:
        p = self.obs.plant
        if p.p_ac_w is None or p.compressing is None:
            return
        active = [
            z
            for z, rt in zones.items()
            if rt.mode is ZoneMode.CONDITION and rt.compressing is not False
        ]
        fans = [z for z, rt in zones.items() if rt.mode is not ZoneMode.OFF]
        heads_active = sum(self.topo.zone(z).heads for z in active) if p.compressing else 0
        heads_fan = sum(self.topo.zone(z).heads for z in fans)
        inp = self.m.state.inputs
        lift = None
        if active and inp is not None:
            lift = math.fsum(
                abs(mean[self.topo.sensed_index(z)] - inp.outdoor_c) for z in active
            ) / len(active)
        self.m.delivery.record_power(
            p.direction, heads_active, heads_fan, lift, p.p_ac_w, self.obs.ts
        )

    def _moisture_observed(
        self,
        moisture: dict[str, MoistureState],
        mean: Sequence[float],
        *,
        learn: bool,
        slots: Mapping[str, DeliverySlot] | None = None,
    ) -> dict[str, MoistureState]:
        o = self.obs
        for z in self.topo.zone_ids:
            zo = self.zone_obs.get(z)
            prev = moisture.get(z, MoistureState())
            if slots is not None and prev.last_ts is not None:
                # Carry delivery across ticks without a humidity report.
                prev = replace(
                    prev,
                    delivered_k=prev.delivered_k + slots[z].delivered_k,
                    covered_s=prev.covered_s + self.dt_s,
                )
            reading = self.readings.get(self.topo.sensed_index(z))
            if zo is None or zo.rh_pct is None or reading is None or not (0.0 < zo.rh_pct <= 100.0):
                moisture[z] = prev
                continue
            w = psychro_humidity_ratio(reading.temp_c, zo.rh_pct)
            if (
                learn
                and slots is not None
                and prev.w is not None
                and prev.last_ts is not None
                and o.ts > prev.last_ts
                # Only a fully propagated interval (not one opened by a
                # restore, a gap or a clock reset) can attribute delivery.
                and abs(prev.covered_s - (o.ts - prev.last_ts)) <= 1.0
                and self.m.state.inputs is not None
            ):
                self._learn_latent(z, prev, w, slots[z].zone_capacity_wh_k)
            moisture[z] = MoistureState(w, prev.film_kg, o.ts)
        return moisture

    def _learn_latent(self, zone: str, prev: MoistureState, w: float, capacity_wh_k: float) -> None:
        o = self.obs
        dt_h = (o.ts - (prev.last_ts or o.ts)) / 3600.0
        delivered_k_h = prev.delivered_k / dt_h if dt_h > 0 else 0.0
        if dt_h <= 0.0 or delivered_k_h > -0.5 or prev.w is None:
            return
        inp = self.m.state.inputs
        assert inp is not None
        reg = self.m.state.zones.get(zone, ZoneRuntime()).regime
        volume = self.topo.zone_volume(zone)
        flow = self.m.passive[zone].k_out(reg.door_open, reg.exhaust_on) * volume
        w_out = inp.outdoor_w if inp.outdoor_w is not None else prev.w
        source = self.m.state.zones.get(zone, ZoneRuntime()).moisture_source_kg_h
        removed = moisture_removal_kg_h(
            volume, flow, 0.5 * (prev.w + w), w_out, (w - prev.w) / dt_h, source
        )
        sensible_w = abs(delivered_k_h) * capacity_wh_k
        ratio = removed * H_FG_WH_KG / sensible_w
        if 0.0 <= ratio <= LATENT_RATIO_MAX:
            cell = self.m.latent.setdefault(zone, DecayingMoments())
            cell.decay_to(o.ts, LATENT_HALF_LIFE_S)
            cell.add(ratio)

    # ---- links (S9) -----------------------------------------------------------------

    def _links(
        self,
        inp_prev: InputsAtTime,
        inp_now: InputsAtTime,
        disturbed: bool,
        exhaust: bool,
    ) -> None:
        """Advance the current quiet window of the aux-link learner (S9).

        Nominal path and tangents use one forward step (the network at the
        current multipliers); tangent inputs are the derivatives of the heat
        input with respect to each column's parameter along the nominal path.
        """
        m, n, topo, o = self.m, self.n, self.topo, self.obs
        if not topo.aux:
            return
        learner = m.links
        quiet = (
            o.plant.compressing is not True
            and not exhaust
            and all(self._zone_passive(z) for z in topo.zone_ids)
            and all(not rt.regime.exhaust_on for rt in m.state.zones.values())
            and inp_now.outdoor_sigma_k <= 1.0
        )
        regimes = {z: m.state.zones.get(z, ZoneRuntime()).regime for z in topo.zone_ids}
        signature = (tuple(sorted(regimes.items())), tuple(sorted(learner.multipliers.items())))
        win = learner.window
        if not quiet or (win is not None and win.signature != signature):
            learner.window = None
            if not quiet:
                return
            win = None
        n_aux = len(topo.aux)
        if win is None:
            starts = [
                i
                for i in self.readings
                if topo.nodes[i].sensed and m.passive[topo.nodes[i].zone_id].quarantine is None
            ]
            storage = {z: post.params() for z, post in m.storage.items()}
            spec = _build_spec(topo, m.passive, storage, regimes, learner.multipliers)
            x_nom = list(m.state.filter.mean[: 2 * n])  # type: ignore[union-attr]
            for i in starts:
                x_nom[i] = self.readings[i].temp_c
            learner.window = LinkWindow(
                o.ts,
                signature,
                spec,
                spec.network(),
                x_nom,
                {i: [[0.0] * (2 * n) for _ in range(n_aux + 1)] for i in starts},
                dict.fromkeys(starts, 1.0),
                set(starts),
            )
            return
        spec, net = win.spec, win.net
        zero = [0.0] * n
        q0 = self.forcing(spec, inp_prev, regimes, zero, m.passive)
        q1 = self.forcing(spec, inp_now, regimes, zero, m.passive)
        h = self.dt_s / 3600.0
        x0 = win.x_nom
        x1 = list(net.step(x0, q0, q1, h).x_end)
        for i in list(win.eligible):
            node_id = topo.nodes[i].node_id
            for c in range(n_aux + 1):
                d0 = [0.0] * (2 * n)
                d1 = [0.0] * (2 * n)
                if c < n_aux:
                    base = spec.aux_w_k[i][c] / learner.multipliers.get(
                        (node_id, topo.aux[c].aux_id), 1.0
                    )
                    d0[i] = base * (inp_prev.aux_c[c] - x0[i])
                    d1[i] = base * (inp_now.aux_c[c] - x1[i])
                else:
                    d0[i] = spec.outdoor_w_k[i] * (inp_prev.outdoor_c - x0[i])
                    d1[i] = spec.outdoor_w_k[i] * (inp_now.outdoor_c - x1[i])
                win.tangents[i][c] = list(net.step(win.tangents[i][c], d0, d1, h).x_end)
            if disturbed:
                win.weight[i] = min(win.weight[i], WET_DISTURBANCE_WEIGHT)
            if o.ts < m.state.filter.learn_after_ts[i]:  # type: ignore[union-attr]
                win.eligible.discard(i)
        win.x_nom = x1
        if o.ts - win.start_ts < LINK_WINDOW_S:
            return
        day = _day_ordinal(o.ts, o.local_hour)
        for i in sorted(win.eligible):
            reading = self.readings.get(i)
            if reading is None:
                continue
            node_id = topo.nodes[i].node_id
            # Last column: window intercept (unmodelled mean gain, nuisance).
            row = [*(win.tangents[i][c][i] for c in range(n_aux + 1)), 1.0]
            y = reading.temp_c - x1[i]
            for a, aux in enumerate(topo.aux):
                y += row[a] * (learner.multipliers.get((node_id, aux.aux_id), 1.0) - 1.0)
            noise = 2.0 * reading.sigma_k**2 + LINK_MODEL_FLOOR_K**2
            scales = [
                g / learner.multipliers.get((node_id, aux.aux_id), 1.0)
                for g, aux in zip(spec.aux_w_k[i], topo.aux, strict=True)
            ]
            scales.append(spec.outdoor_w_k[i])
            learner.add_row(topo, i, LinkRow(row, y, win.weight[i] / noise, day), scales)
        learner.window = None

    # ---- episodes ----------------------------------------------------------------------

    def _frame(
        self,
        zone: str,
        spec: NetworkSpec,
        mean: Sequence[float],
        cov: Matrix,
        delivery: DeliveryState,
    ) -> EpisodeFrame:
        topo, n = self.topo, self.n
        members = topo.zone_node_indices(zone)
        local = {g: k for k, g in enumerate(members)}
        others = [i for i in range(n) if i not in local]
        boundary_ids = tuple(topo.nodes[i].node_id for i in others) + tuple(
            a.aux_id for a in topo.aux
        )
        link_g = {(a, b): g for a, b, g in spec.links}
        bg = []
        for i in members:
            row = [link_g.get((min(i, j), max(i, j)), 0.0) for j in others]
            row.extend(spec.aux_w_k[i])
            bg.append(tuple(row))
        links = tuple(
            (local[a], local[b], g) for a, b, g in spec.links if a in local and b in local
        )
        return EpisodeFrame(
            ts=self.obs.ts,
            capacity_wh_k=tuple(spec.capacity_wh_k[i] for i in members),
            outdoor_w_k=tuple(spec.outdoor_w_k[i] for i in members),
            boundary_ids=boundary_ids,
            boundary_w_k=tuple(bg),
            links=links,
            share=tuple(spec.share[i] for i in members),
            observed_index=local[topo.sensed_index(zone)],
            zone_capacity_wh_k=spec.zone_capacity_wh_k[zone],
            air_c=tuple(mean[i] for i in members),
            mass_c=tuple(mean[n + i] for i in members),
            delivery=delivery,
            storage_var_k2=math.fsum(cov[n + i][n + i] for i in members) / len(members),
        )

    def _episodes(self, spec: NetworkSpec, mean: Sequence[float], inp: InputsAtTime) -> None:
        # Frames carry the post-update state at this sample: filtered mean and
        # the delivery queue *after* this sample's activity was scheduled, so
        # a replay starting here must not schedule the first sample again.
        m, topo, n, o = self.m, self.topo, self.n, self.obs
        plant = self._plant_drive()
        for zone in topo.zone_ids:
            zo = self.zone_obs.get(zone)
            if zo is None:
                continue
            members = topo.zone_node_indices(zone)
            others = [i for i in range(n) if i not in members]
            sensed = topo.sensed_index(zone)
            reading = self.readings.get(sensed)
            if reading is not None and o.ts < m.state.filter.learn_after_ts[sensed]:  # type: ignore[union-attr]
                reading = None
            passive = m.frozen_passive.get(zone, m.passive[zone])
            reg = m.state.zones[zone].regime
            gains = tuple(
                passive.gain_k_h(inp.local_hour, reg.door_open, inp.solar_scale, inp.rain_sink_k_h)
                for _ in members
            )
            rt = m.state.zones[zone]
            frame = self._frame(zone, spec, mean, m.state.filter.cov, rt.delivery)  # type: ignore[union-attr]
            sample = EpisodeSample(
                ts=o.ts,
                temp_c=None if reading is None else reading.temp_c,
                sigma_k=0.1
                if reading is None
                else math.sqrt(
                    reading.sigma_k**2 + (PROXY_SIGMA_K**2 if topo.nodes[sensed].proxy else 0.0)
                ),
                outdoor_c=inp.outdoor_c,
                boundary_c=tuple(mean[i] for i in others) + inp.aux_c,
                gain_k_h=gains,
                mode=rt.mode,
                depth_k=rt.depth_k,
                direction=rt.direction,
                compressing=rt.compressing,
                plant=plant,
            )
            tail_direction = _response_direction(rt.direction, rt.mode, plant, rt.delivery)
            tail = m.delivery.params(zone, tail_direction).tail_s
            done = m.tracker.update(zone, frame, sample, tail)
            if zone in m.tracker.open and zone not in m.frozen_passive:
                m.frozen_passive[zone] = m.passive[zone]
            if zone not in m.tracker.open:
                m.frozen_passive.pop(zone, None)
            for ep in done:
                self._learn_episode(ep)

    def _learn_episode(self, episode: Episode) -> None:
        m = self.m
        train, validation = m.holdout.push(episode)
        tag = f"{episode.zone_id}:{episode.kind}:{episode.direction}"
        self.events.append(f"episode_held_out:{tag}")
        if train is None:
            return
        fit = _fit_episode(train, m.delivery, m.storage[train.zone_id])
        if fit is None:
            self.events.append(f"episode_unfit:{tag}")
            return
        candidate_book, candidate_storage = fit
        current_err = _replay_rmse(validation, m.delivery, m.storage[train.zone_id].params())
        cand_err = _replay_rmse(validation, candidate_book, candidate_storage.params())
        if HoldoutGate.accept(current_err, cand_err):
            m.delivery = candidate_book
            m.storage[train.zone_id] = candidate_storage
            self.events.append(f"episode_accepted:{tag}")
        else:
            self.events.append(f"episode_rejected_holdout:{tag}")


# =============================================================================
# Episode replay and identification
# =============================================================================


def _replay(
    episode: Episode, response: ResponseModel, storage: StorageParams
) -> tuple[list[float], list[float]]:
    """Predicted sensed-node temperature at every sample after the first,
    and its sensitivity to a unit offset of the initial storage temperatures.

    Runs the zone sub-network with the frozen frame, observed boundaries and
    the observed activity timeline through the same coupled step and the
    same scheduling rule as live filtering. The network is linear in its
    initial state, so the sensitivity is the unforced response from a unit
    storage offset.
    """
    frame = episode.frame
    k = len(frame.capacity_wh_k)
    boundary = [
        o + math.fsum(r) for o, r in zip(frame.outdoor_w_k, frame.boundary_w_k, strict=True)
    ]
    net = two_node_network(frame.capacity_wh_k, [storage] * k, boundary, frame.links)
    slot = DeliverySlot(
        frame.delivery,
        response.params,
        response.params,
        frame.zone_capacity_wh_k,
        tuple((i, frame.share[i]) for i in range(k)),
    )
    x = list(frame.air_c) + list(frame.mass_c)
    unit = [0.0] * k + [1.0] * k
    unforced = [0.0] * (2 * k)

    def forcing(s: EpisodeSample) -> list[float]:
        q = [0.0] * (2 * k)
        for i in range(k):
            q[i] = (
                frame.outdoor_w_k[i] * s.outdoor_c
                + math.fsum(g * t for g, t in zip(frame.boundary_w_k[i], s.boundary_c, strict=True))
                + frame.capacity_wh_k[i] * s.gain_k_h[i]
            )
        return q

    samples = episode.samples
    preds: list[float] = []
    sens: list[float] = []
    prev = (
        samples[0].mode,
        depth_bin(samples[0].depth_k, samples[0].direction),
        samples[0].direction,
    )
    q_prev = forcing(samples[0])
    for a, b in pairwise(samples):
        activity = (
            a.mode,
            depth_bin(a.depth_k, a.direction),
            a.direction if a.mode is ZoneMode.CONDITION else None,
        )
        target = response.target(a.mode, a.depth_k, a.compressing, a.plant)
        if a is not samples[0]:
            evidence = Evidence.COMPRESSION if a.compressing is not None else Evidence.ACKNOWLEDGED
            slot.state = _schedule_activity(
                slot.state, response, prev, activity, target, a.ts, evidence
            )
        prev = activity
        q_next = forcing(b)
        res = _coupled_interval(net, x, q_prev, q_next, [slot], a.ts, b.ts)
        x = list(res.x)
        unit = list(net.step(unit, unforced, unforced, (b.ts - a.ts) / 3600.0).x_end)
        q_prev = q_next
        preds.append(x[frame.observed_index])
        sens.append(unit[frame.observed_index])
    return preds, sens


@dataclass(frozen=True)
class ReplayErrors:
    """Observed minus replayed temperatures with the initial storage offset
    profiled out (closed-form Gaussian MAP: the replay is linear in it)."""

    errors_k: tuple[float, ...]
    sigmas_k: tuple[float, ...]
    storage_offset_k: float
    storage_var_k2: float

    def residuals(self) -> list[float]:
        """Whitened residuals plus the offset's prior term (for MAP fits)."""
        out = [e / s for e, s in zip(self.errors_k, self.sigmas_k, strict=True)]
        if self.storage_var_k2 > 0.0:
            out.append(self.storage_offset_k / math.sqrt(self.storage_var_k2))
        return out


def _replay_errors(
    episode: Episode, response: ResponseModel, storage: StorageParams
) -> ReplayErrors:
    preds, sens = _replay(episode, response, storage)
    rows = [
        (s.temp_c - p, d, math.hypot(s.sigma_k, FIT_MODEL_FLOOR_K))
        for s, p, d in zip(episode.samples[1:], preds, sens, strict=True)
        if s.temp_c is not None
    ]
    var0 = episode.frame.storage_var_k2
    offset = 0.0
    if var0 > 0.0 and rows:
        num = math.fsum(r * d / (sig * sig) for r, d, sig in rows)
        den = math.fsum(d * d / (sig * sig) for _, d, sig in rows) + 1.0 / var0
        offset = num / den
    return ReplayErrors(
        tuple(r - offset * d for r, d, _ in rows),
        tuple(sig for _, _, sig in rows),
        offset,
        var0,
    )


def _residuals(episode: Episode, response: ResponseModel, storage: StorageParams) -> list[float]:
    return _replay_errors(episode, response, storage).residuals()


def _replay_rmse(
    episodes: Sequence[Episode], book: DeliveryBook, storage: StorageParams
) -> float | None:
    errors: list[float] = []
    for ep in episodes:
        errors.extend(_replay_errors(ep, book.response(ep.zone_id, ep.direction), storage).errors_k)
    if not errors:
        return None
    return math.sqrt(math.fsum(e * e for e in errors) / len(errors))


_FIT_LOWER = (
    math.log(5.0),
    math.log(10.0),
    math.log(20.0),
    math.log(0.05),
    _logit(AIR_FRACTION_MIN),
    math.log(STORAGE_TAU_MIN_H),
    0.0,
)
_FIT_UPPER = (
    math.log(1800.0),
    math.log(3600.0),
    math.log(3600.0),
    math.log(20.0),
    _logit(AIR_FRACTION_MAX),
    math.log(STORAGE_TAU_MAX_H),
    10.0,
)


def _fit_episode(
    episode: Episode, book: DeliveryBook, storage: StoragePosterior
) -> tuple[DeliveryBook, StoragePosterior] | None:
    """MAP fit of one episode; returns candidate posteriors (not committed).

    Vector: log room delay, log ramp, log coil, log rate scale, logit air
    fraction, log storage τ, leak. Delivery episodes free the first six; leak
    episodes only the leak. Delay and ramp collapse to an effective kernel
    when the data cannot separate them. Precisions decay per episode so the
    posterior is a bounded window, and directions with little information
    stay at their priors.
    """
    zone, direction = episode.zone_id, episode.direction
    timing = book.effective_timing(zone, direction)
    base_response = book.response(zone, direction)
    dominant = episode.dominant_depth()
    ref_depth = dominant[0] if dominant is not None else -1.0
    rate_view = book.rate(zone, direction, ref_depth)
    prior_mean = [*timing.mean[:3], 0.0, *storage.mean, timing.mean[3]]
    prior_prec = [
        *(max(p * EPISODE_FORGET, 1e-3) for p in timing.precision[:3]),
        max(1.0 / rate_view.sigma**2 * EPISODE_FORGET, 1e-3),
        *(max(p * EPISODE_FORGET, 1e-3) for p in storage.precision),
        max(timing.precision[3] * EPISODE_FORGET, 1e-3),
    ]
    if episode.kind is EpisodeKind.LEAK:
        free = [False] * 6 + [True]
    else:
        free = [True] * 6 + [False]

    def build(x: Sequence[float]) -> tuple[ResponseModel, StorageParams]:
        params = replace(
            base_response.params,
            room_delay_s=math.exp(x[0]),
            ramp_s=math.exp(x[1]),
            coil_s=math.exp(x[2]),
            leak_k_h=x[6],
        )
        scale = math.exp(x[3])
        response = replace(
            base_response,
            params=params,
            rates_k_h={b: r * scale for b, r in base_response.rates_k_h.items()},
        )
        sp = StorageParams(_expit(x[4]), math.exp(x[5]))
        return response, sp

    def residuals(x: Sequence[float]) -> list[float] | None:
        try:
            response, sp = build(x)
            return _residuals(episode, response, sp)
        except (ValueError, OverflowError, ZeroDivisionError):
            return None

    est: MapEstimate | None = map_levenberg_marquardt(
        residuals,
        prior_mean,
        prior_prec,
        _FIT_LOWER,
        _FIT_UPPER,
        free=free,
        tie_groups=((0, 1),),
        max_iterations=6,
    )
    if est is None or (not est.converged and est.cost > est.prior_cost):
        return None
    if est.cost > est.prior_cost + 1e-9:
        return None
    candidate = book.copy()
    post = book.timing_posterior(zone, direction)
    new_post = TimingPosterior(list(post.mean), list(post.precision), post.episodes + 1)
    for src, dst in ((0, 0), (1, 1), (2, 2), (6, 3)):
        if est.identified[src]:
            new_post.mean[dst] = est.x[src]
            new_post.precision[dst] = min(
                prior_prec[src] + est.information[src][src], PRECISION_MAX
            )
    candidate.set_timing(zone, direction, new_post)
    if est.identified[3] and dominant is not None and dominant[1] >= RATE_ATTRIBUTION_SHARE:
        candidate.update_rate(
            zone,
            direction,
            dominant[0],
            math.log(rate_view.mean) + est.x[3],
            est.information[3][3],
        )
    new_storage = storage.copy()
    for src, dst in ((4, 0), (5, 1)):
        if est.identified[src]:
            new_storage.mean[dst] = est.x[src]
            new_storage.precision[dst] = min(
                prior_prec[src] + est.information[src][src], PRECISION_MAX
            )
    if est.identified[4] or est.identified[5]:
        new_storage.episodes += 1
    return candidate, new_storage


# =============================================================================
# Public learning entry point
# =============================================================================


def observe(model: HouseModel, observations: Observations, elapsed_s: float) -> ModelUpdate:
    """Learn from one coherent sample. Transactional: on any failure the
    previous model is returned unchanged with the reason."""
    if observations.sample_id == model.last_sample_id:
        return ModelUpdate(model, True, reasons=("duplicate_sample",))
    work = model.copy()
    observer = _Observer(work, observations, elapsed_s)
    try:
        observer.run()
    except (ValueError, ArithmeticError) as err:
        return ModelUpdate(model, False, reasons=(*observer.reasons, f"rejected:{err}"))
    return ModelUpdate(
        work,
        True,
        tuple(observer.innovations),
        tuple(observer.events),
        tuple(dict.fromkeys(observer.reasons)),
    )


# Re-exported for adapters building inputs and plans.
__all__ += [
    "DEPTH_BINS",
    "AuxReading",
    "Innovation",
    "LinkReport",
    "NodeReading",
    "PlantObservation",
    "ZoneObservation",
    "persistence_inputs",
]
