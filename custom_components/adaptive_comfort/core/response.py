"""Heat delivery subcomponent: delays, ramp, coil storage, duty and plant input.

One head-zone delivery path, in normalised units (K/h of the zone's total
capacity; energy in K = K/h · h). Absolute watts need an anchored capacity
scale and are produced only at the model interface.

    target u ──(pure delay queue)──► drive p ──► coil e ──► room  D = e/τ_coil
    dp/dt = (u - p)/τ_p        τ_p = ramp when |p| rises, drop otherwise
    de/dt = p - e/τ_coil       τ_coil longer when the head fan is stopped

The coil store carries the after-run: stopping drops the drive, the coil
keeps discharging into the room, and ``∫p dt = ∫D dt + Δe`` holds exactly per
interval, so residual energy is conserved across shutdown and a reversal
propagates the old tail before the opposite drive builds. Delay applies to
target changes: commanded starts wait command + activation + room delay,
acknowledged changes skip the command leg, observed compression edges only
the room delay.

The learning side keeps bounded, forgetting statistics per (zone, direction):
timing posteriors (fitted on whole episodes by the model), sustained rate
conditional on compression and duty (chance of compression) per signed
depth bin, and plant electrical input by direction, head count and outdoor
lift. Episode segmentation and chronological holdout live here too; the
episode *fit* replays the coupled thermal step and therefore lives in
``model.py``.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field, replace
from enum import StrEnum
from typing import ClassVar

from .head_depth import DEPTH_MAX_K, DEPTH_MIN_K, DEPTH_STEP_K, PARK_MARGIN_MAX_K
from .linalg import exp_convolution, phi1
from .numeric import finite_or
from .power import DEFAULT_AC_DRAW_W
from .stats import DecayingMoments

# -- enums -------------------------------------------------------------------


class Direction(StrEnum):
    """Shared compressor direction."""

    HEAT = "heat"
    COOL = "cool"

    @property
    def sign(self) -> float:
        """+1 when heat into the room is the useful effect, -1 for cooling."""
        return 1.0 if self is Direction.HEAT else -1.0


class ZoneMode(StrEnum):
    """What one zone's heads do: off, condition in the plant direction, fan only."""

    OFF = "off"
    CONDITION = "condition"
    FAN = "fan"


class Transition(StrEnum):
    START = "start"  # into CONDITION
    MODULATE = "modulate"  # CONDITION depth change
    STOP = "stop"  # out of CONDITION, or a fan change


class Evidence(StrEnum):
    """How much of a change has already been observed."""

    PLANNED = "planned"  # to be commanded: command + activation + room delay
    ACKNOWLEDGED = "acknowledged"  # head reported the new mode: activation + room
    COMPRESSION = "compression"  # electrical edge observed: room delay only


class EpisodeKind(StrEnum):
    DELIVERY = "delivery"  # start → stop → tail
    LEAK = "leak"  # fan-only head while a sibling compresses


DEPTH_BINS: tuple[float, ...] = tuple(
    round(DEPTH_MIN_K + i * DEPTH_STEP_K, 6)
    for i in range(round((DEPTH_MAX_K - DEPTH_MIN_K) / DEPTH_STEP_K) + 1)
)


def depth_bin(depth_k: float, direction: Direction | None = None) -> float:
    """Snap to the signed depth grid. Its last half step is heat-only."""
    if not math.isfinite(depth_k):
        raise ValueError("depth must be finite")
    snapped = round(depth_k / DEPTH_STEP_K) * DEPTH_STEP_K
    maximum = PARK_MARGIN_MAX_K if direction == Direction.COOL else DEPTH_MAX_K
    return round(min(max(snapped, DEPTH_MIN_K), maximum), 6)


def _depth_bins(direction: Direction) -> tuple[float, ...]:
    return DEPTH_BINS[:-1] if direction == Direction.COOL else DEPTH_BINS


def transition_between(
    prev_mode: ZoneMode, prev_depth: float, new_mode: ZoneMode, new_depth: float
) -> Transition | None:
    if new_mode is ZoneMode.CONDITION:
        if prev_mode is not ZoneMode.CONDITION:
            return Transition.START
        return None if depth_bin(prev_depth) == depth_bin(new_depth) else Transition.MODULATE
    if prev_mode is ZoneMode.CONDITION or prev_mode is not new_mode:
        return Transition.STOP
    return None


@dataclass(frozen=True)
class ZoneLimits:
    """Adapter-computed attainable depth range for the zone's heads right now."""

    max_chase_k: float = -DEPTH_MIN_K
    max_hold_k: float = DEPTH_MAX_K

    def clip(self, depth_k: float) -> tuple[float, bool]:
        lo, hi = -abs(self.max_chase_k), self.max_hold_k
        snapped = depth_bin(depth_k)
        clipped = depth_bin(min(max(snapped, lo), hi))
        return clipped, clipped != snapped


# -- delivery physics --------------------------------------------------------


@dataclass(frozen=True)
class DeliveryParams:
    command_s: float = 20.0  # dispatch → head acknowledgement
    activation_s: float = 90.0  # acknowledgement → compression (starts only)
    room_delay_s: float = 150.0  # plant output change → room response (transport + sensor)
    ramp_s: float = 300.0  # inverter ramp while output magnitude rises
    drop_s: float = 45.0  # output fall after a stop / reduction
    coil_s: float = 240.0  # coil discharge with the head fan running
    coil_off_factor: float = 4.0  # discharge slows by this with the head fan stopped
    leak_k_h: float = 0.0  # fan-only head on a coil fed by sibling compression

    BOUNDS: ClassVar[dict[str, tuple[float, float]]] = {
        "command_s": (0.0, 600.0),
        "activation_s": (0.0, 1200.0),
        "room_delay_s": (0.0, 1800.0),
        "ramp_s": (10.0, 3600.0),
        "drop_s": (5.0, 600.0),
        "coil_s": (20.0, 3600.0),
        "coil_off_factor": (1.0, 20.0),
        "leak_k_h": (0.0, 10.0),
    }

    def __post_init__(self) -> None:
        for name, (lo, hi) in self.BOUNDS.items():
            v = getattr(self, name)
            if not math.isfinite(v) or not (lo <= v <= hi):
                raise ValueError(f"DeliveryParams.{name}={v} outside [{lo}, {hi}]")

    @classmethod
    def bounded(cls, **values: float) -> DeliveryParams:
        clean = {}
        for name, v in values.items():
            lo, hi = cls.BOUNDS[name]
            clean[name] = min(max(finite_or(v, lo), lo), hi)
        return cls(**clean)

    def delay_s(self, transition: Transition, evidence: Evidence) -> float:
        delay = self.room_delay_s
        if transition is Transition.START and evidence is not Evidence.COMPRESSION:
            delay += self.activation_s
        if evidence is Evidence.PLANNED:
            delay += self.command_s
        return delay

    def coil_tau_h(self, fan_on: bool) -> float:
        tau = self.coil_s * (1.0 if fan_on else self.coil_off_factor)
        return tau / 3600.0

    @property
    def tail_s(self) -> float:
        """How long after a stop delivery is still materially non-zero."""
        return self.room_delay_s + self.drop_s + 4.0 * self.coil_s


PRIOR_PARAMS: dict[Direction, DeliveryParams] = {
    Direction.HEAT: DeliveryParams(),
    Direction.COOL: DeliveryParams(room_delay_s=120.0, coil_s=300.0),
}


@dataclass(frozen=True)
class PendingTarget:
    at_ts: float
    target_k_h: float
    fan_on: bool


MAX_PENDING = 16


@dataclass(frozen=True)
class DeliveryState:
    """Dynamic delivery state for one zone (epoch-stamped pending queue)."""

    drive_k_h: float = 0.0
    coil_k: float = 0.0
    target_k_h: float = 0.0
    fan_on: bool = False
    pending: tuple[PendingTarget, ...] = ()

    @classmethod
    def steady(cls, target_k_h: float, fan_on: bool, params: DeliveryParams) -> DeliveryState:
        """Fully established delivery at a constant target (drive and coil settled)."""
        return cls(target_k_h, target_k_h * params.coil_tau_h(fan_on), target_k_h, fan_on)

    def scheduled(self, at_ts: float, target_k_h: float, fan_on: bool) -> DeliveryState:
        """Queue a target; it supersedes anything that would take effect later."""
        kept = tuple(p for p in self.pending if p.at_ts < at_ts)
        entry = PendingTarget(at_ts, target_k_h, fan_on)
        return replace(self, pending=(*kept, entry)[-MAX_PENDING:])

    def due(self, ts: float) -> DeliveryState:
        """Apply every pending target effective at or before ``ts``."""
        if not self.pending or self.pending[0].at_ts > ts + 1e-9:
            return self
        state = self
        rest = list(self.pending)
        while rest and rest[0].at_ts <= ts + 1e-9:
            head = rest.pop(0)
            state = replace(state, target_k_h=head.target_k_h, fan_on=head.fan_on)
        return replace(state, pending=tuple(rest))

    def next_due_ts(self) -> float | None:
        return self.pending[0].at_ts if self.pending else None

    @property
    def final_target(self) -> tuple[float, bool]:
        """(target, fan) once every queued change has taken effect."""
        last = self.pending[-1] if self.pending else self
        return last.target_k_h, last.fan_on

    def expired(self, before_ts: float) -> DeliveryState:
        """Apply stale pending entries (after a gap the queue cannot be trusted)."""
        return self.due(before_ts)

    def delivery_k_h(self, params: DeliveryParams) -> float:
        """Instantaneous delivery into the room (K/h)."""
        return self.coil_k / params.coil_tau_h(self.fan_on)

    def residual_k(self, params: DeliveryParams) -> float:
        """Energy still to reach the room if the target dropped to 0 now (K)."""
        return self.coil_k + self.drive_k_h * params.drop_s / 3600.0

    def is_quiet(self, params: DeliveryParams, eps_k: float = 0.01) -> bool:
        return (
            abs(self.residual_k(params)) < eps_k
            and self.target_k_h == 0.0
            and all(p.target_k_h == 0.0 for p in self.pending)
        )

    def to_dict(self) -> dict:
        return {
            "drive": self.drive_k_h,
            "coil": self.coil_k,
            "target": self.target_k_h,
            "fan": self.fan_on,
            "pending": [[p.at_ts, p.target_k_h, p.fan_on] for p in self.pending],
        }

    @classmethod
    def from_dict(cls, data: dict) -> DeliveryState:
        pending = []
        for row in data.get("pending", [])[:MAX_PENDING]:
            try:
                at, target, fan = float(row[0]), float(row[1]), bool(row[2])
            except (TypeError, ValueError, IndexError):
                continue
            if math.isfinite(at) and math.isfinite(target):
                pending.append(PendingTarget(at, target, fan))
        pending.sort(key=lambda p: p.at_ts)
        return cls(
            drive_k_h=finite_or(data.get("drive")),
            coil_k=finite_or(data.get("coil")),
            target_k_h=finite_or(data.get("target")),
            fan_on=bool(data.get("fan", False)),
            pending=tuple(pending),
        )


@dataclass(frozen=True)
class DeliveryInterval:
    state: DeliveryState
    delivered_k: float  # ∫ D dt into the room over the interval
    supplied_k: float  # ∫ p dt into the coil; supplied = delivered + Δcoil


def _piece(
    p0: float, e0: float, u: float, tau_p: float, tau_c: float, h: float
) -> tuple[float, float, float]:
    """Exact drive/coil evolution for constant target over h hours."""
    a = p0 - u
    p1 = u + a * math.exp(-h / tau_p)
    supplied = u * h + a * h * phi1(-h / tau_p)
    e1 = u * tau_c + (e0 - u * tau_c) * math.exp(-h / tau_c)
    e1 += a * exp_convolution(1.0 / tau_c, 1.0 / tau_p, h)
    return p1, e1, supplied


def advance(state: DeliveryState, params: DeliveryParams, h_s: float) -> DeliveryInterval:
    """Advance with the current target held for ``h_s`` seconds.

    Callers split intervals at pending due times. A reversal splits once at
    the drive zero crossing: the old drive decays at the drop rate, the new
    direction then ramps up.
    """
    if h_s < 0.0 or not math.isfinite(h_s):
        raise ValueError("delivery interval must be finite and non-negative")
    if h_s == 0.0:
        return DeliveryInterval(state, 0.0, 0.0)
    h = h_s / 3600.0
    tau_c = params.coil_tau_h(state.fan_on)
    ramp, drop = params.ramp_s / 3600.0, params.drop_s / 3600.0
    p, e, u = state.drive_k_h, state.coil_k, state.target_k_h
    pieces: list[tuple[float, float]] = []
    if u * p < 0.0:
        t_zero = drop * math.log((u - p) / u)
        if t_zero < h:
            pieces = [(drop, t_zero), (ramp, h - t_zero)]
        else:
            pieces = [(drop, h)]
    elif abs(u) > abs(p):
        pieces = [(ramp, h)]
    else:
        pieces = [(drop, h)]
    supplied = 0.0
    for k, (tau_p, length) in enumerate(pieces):
        if k == 1:
            p = 0.0
        p, e, s = _piece(p, e, u, tau_p, tau_c, length)
        supplied += s
    delivered = supplied - (e - state.coil_k)
    return DeliveryInterval(replace(state, drive_k_h=p, coil_k=e), delivered, supplied)


@dataclass(frozen=True)
class PlantDrive:
    """Plant compression in one direction with a probability (fan-only leak)."""

    direction: Direction | None = None
    probability: float = 0.0


@dataclass(frozen=True)
class ResponseModel:
    """Everything needed to turn a zone action into a delivery target."""

    direction: Direction
    params: DeliveryParams
    rates_k_h: Mapping[float, float]  # sustained magnitude while compressing, by depth bin
    duty: Mapping[float, float]  # chance/fraction of compression, by depth bin

    def rate(self, depth_k: float) -> float:
        return self.rates_k_h[depth_bin(depth_k, self.direction)]

    def duty_at(self, depth_k: float) -> float:
        return self.duty[depth_bin(depth_k, self.direction)]

    def target(
        self,
        mode: ZoneMode,
        depth_k: float,
        compressing: bool | None,
        plant: PlantDrive,
    ) -> tuple[float, bool]:
        """(signed target K/h, head fan running) for an action and its evidence."""
        if mode is ZoneMode.CONDITION:
            if compressing is None:
                fraction = self.duty_at(depth_k)
            else:
                fraction = 1.0 if compressing else 0.0
            return self.direction.sign * fraction * self.rate(depth_k), True
        if mode is ZoneMode.FAN:
            if plant.direction is None or plant.probability <= 0.0:
                return 0.0, True
            return plant.direction.sign * plant.probability * self.params.leak_k_h, True
        return 0.0, False

    def scaled(self, rate_factor: float = 1.0, duty: float | None = None) -> ResponseModel:
        """Deterministic scenario: scale delivery and optionally pin the duty."""
        rates = {b: r * rate_factor for b, r in self.rates_k_h.items()}
        duties = self.duty if duty is None else dict.fromkeys(self.duty, min(max(duty, 0.0), 1.0))
        params = self.params
        if rate_factor != 1.0:
            leak = min(params.leak_k_h * rate_factor, DeliveryParams.BOUNDS["leak_k_h"][1])
            params = replace(params, leak_k_h=leak)
        return replace(self, rates_k_h=rates, duty=duties, params=params)


# -- priors -------------------------------------------------------------------

RATE_PRIOR_K_H = 4.0  # sustained delivery at chase, K/h of zone capacity
RATE_PRIOR_SIGMA_LOG = 1.0
PARAM_PRIOR_SIGMA_LOG = 0.8
LEAK_PRIOR_SIGMA = 1.0
PRECISION_MAX = 400.0
# Learned fallback settle for passive learning (``DeliveryBook.settle_s``).
SETTLE_MIN_EPISODES = 3
SETTLE_MIN_S = 900.0
SETTLE_MAX_S = 5400.0
EPISODE_FORGET = 0.92  # prior precision kept per fitted episode (bounded window)
POOL_PRECISION = 1.0  # light pooling of zone estimates toward the house


def rate_multiplier_prior(depth_k: float) -> float:
    """Prior shape of conditional output vs signed depth (chase = 1)."""
    d = depth_bin(depth_k)
    if d <= -1.0:
        return 1.0
    if d < 0.0:
        return 0.85
    if d == 0.0:
        return 0.6
    return max(0.25, 0.5 - 0.1 * (d - 0.5))


def duty_prior(depth_k: float) -> float:
    """Prior chance of compression vs signed depth (holds idle more often)."""
    d = depth_bin(depth_k)
    if d < 0.0:
        return 0.95
    if d == 0.0:
        return 0.85
    return max(0.05, 0.75 - 0.25 * (d - 0.5))


# -- learning books ---------------------------------------------------------------

TIMING_FIELDS = ("room_delay_s", "ramp_s", "coil_s")


@dataclass
class TimingPosterior:
    """Diagonal Gaussian over (log room_delay, log ramp, log coil, leak)."""

    mean: list[float]
    precision: list[float]
    episodes: int = 0

    @classmethod
    def prior(cls, direction: Direction) -> TimingPosterior:
        base = PRIOR_PARAMS[direction]
        prec_log = 1.0 / PARAM_PRIOR_SIGMA_LOG**2
        return cls(
            mean=[math.log(getattr(base, f)) for f in TIMING_FIELDS] + [base.leak_k_h],
            precision=[prec_log] * len(TIMING_FIELDS) + [1.0 / LEAK_PRIOR_SIGMA**2],
        )

    def to_dict(self) -> dict:
        return {"mean": list(self.mean), "prec": list(self.precision), "n": self.episodes}

    @classmethod
    def from_dict(cls, data: dict, direction: Direction) -> TimingPosterior:
        out = cls.prior(direction)
        mean, prec = data.get("mean"), data.get("prec")
        if isinstance(mean, list) and isinstance(prec, list) and len(mean) == len(out.mean):
            m = [finite_or(v, math.nan) for v in mean]
            p = [finite_or(v, math.nan) for v in prec]
            if all(math.isfinite(v) for v in m + p) and all(v > 0.0 for v in p):
                out.mean = m
                out.precision = [min(v, PRECISION_MAX) for v in p]
                out.episodes = max(0, int(finite_or(data.get("n"))))
        return out


@dataclass
class LogCell:
    """Gaussian over a log-rate with episode support."""

    mean: float
    precision: float
    episodes: int = 0


@dataclass
class DutyCell:
    on_h: float = 0.0
    total_h: float = 0.0
    sessions: float = 0.0
    last_ts: float | None = None


DUTY_HALF_LIFE_S = 14 * 86400.0
DUTY_PSEUDO_H = 0.5
DUTY_PSEUDO_SESSIONS = 2.0
POWER_HALF_LIFE_S = 30 * 86400.0
FAN_PRIOR_W_PER_HEAD = 30.0
POWER_MIN_SUPPORT = 3


def lift_band(lift_k: float | None) -> str:
    if lift_k is None or not math.isfinite(lift_k):
        return "mid"
    lift = abs(lift_k)
    if lift < 6.0:
        return "low"
    if lift < 14.0:
        return "mid"
    return "high"


def compress_prior_w(n_heads: int, lift_k: float | None) -> float:
    lift = 10.0 if lift_k is None or not math.isfinite(lift_k) else abs(lift_k)
    base = DEFAULT_AC_DRAW_W * max(1, n_heads) ** 0.8
    return base * min(max(1.0 + 0.02 * (lift - 10.0), 0.7), 1.5)


@dataclass(frozen=True)
class DepthOption:
    """One attainable depth for a zone, as the planner sees it."""

    requested_k: float
    depth_k: float
    saturated: bool
    duty: float
    duty_sigma: float
    rate_k_h: float  # conditional on compression, magnitude
    rate_sigma_log: float
    expected_k_h: float  # signed expected delivery = sign · duty · rate
    electrical_w: float  # expected plant input with only this zone active
    support: float  # independent sessions behind the duty estimate


@dataclass(frozen=True)
class EstimateView:
    mean: float
    sigma: float
    support: float


def _key(*parts: object) -> str:
    return "|".join(str(p) for p in parts)


@dataclass
class DeliveryBook:
    """All learned delivery quantities, bounded and serialisable."""

    timing: dict[str, TimingPosterior] = field(default_factory=dict)  # zone|dir
    rates: dict[str, LogCell] = field(default_factory=dict)  # zone|dir|bin
    duty: dict[str, DutyCell] = field(default_factory=dict)  # zone|dir|bin
    latency: dict[str, DecayingMoments] = field(default_factory=dict)  # zone|dir|kind (log s)
    power: dict[str, DecayingMoments] = field(default_factory=dict)  # see _power_key

    def copy(self) -> DeliveryBook:
        return DeliveryBook(
            timing={
                k: TimingPosterior(list(v.mean), list(v.precision), v.episodes)
                for k, v in self.timing.items()
            },
            rates={k: LogCell(v.mean, v.precision, v.episodes) for k, v in self.rates.items()},
            duty={
                k: DutyCell(v.on_h, v.total_h, v.sessions, v.last_ts) for k, v in self.duty.items()
            },
            latency={k: DecayingMoments(**vars(v)) for k, v in self.latency.items()},
            power={k: DecayingMoments(**vars(v)) for k, v in self.power.items()},
        )

    # ---- timing ---------------------------------------------------------------

    def timing_posterior(self, zone_id: str, direction: Direction) -> TimingPosterior:
        return self.timing.get(_key(zone_id, direction)) or TimingPosterior.prior(direction)

    def _pooled_timing(self, direction: Direction, exclude: str) -> TimingPosterior | None:
        cells = [
            v
            for k, v in self.timing.items()
            if k.endswith(f"|{direction}") and not k.startswith(f"{exclude}|") and v.episodes > 0
        ]
        if not cells:
            return None
        n = len(cells[0].mean)
        prec = [math.fsum(c.precision[i] for c in cells) for i in range(n)]
        mean = [math.fsum(c.precision[i] * c.mean[i] for c in cells) / prec[i] for i in range(n)]
        return TimingPosterior(mean, prec, sum(c.episodes for c in cells))

    def effective_timing(self, zone_id: str, direction: Direction) -> TimingPosterior:
        """Zone posterior lightly shrunk toward other zones of the same direction."""
        own = self.timing_posterior(zone_id, direction)
        pool = self._pooled_timing(direction, zone_id)
        if pool is None:
            return own
        mean = [
            (own.precision[i] * own.mean[i] + POOL_PRECISION * pool.mean[i])
            / (own.precision[i] + POOL_PRECISION)
            for i in range(len(own.mean))
        ]
        prec = [p + POOL_PRECISION for p in own.precision]
        return TimingPosterior(mean, prec, own.episodes)

    def settle_s(self, zone_id: str) -> float | None:
        """Quiet time after which this room's coil no longer biases passive learning.

        Three coil discharge time constants with the head fan stopped, taken
        one sigma above the learned mean, for the slower direction this room
        has learned. None until a direction has ``SETTLE_MIN_EPISODES``: the
        prior is too wide to replace the fixed settle.
        """
        worst = None
        for direction in Direction:
            post = self.timing_posterior(zone_id, direction)
            if post.episodes < SETTLE_MIN_EPISODES:
                continue
            index = TIMING_FIELDS.index("coil_s")
            coil_s = math.exp(post.mean[index] + 1.0 / math.sqrt(post.precision[index]))
            tau = coil_s * PRIOR_PARAMS[direction].coil_off_factor
            worst = tau if worst is None else max(worst, tau)
        if worst is None:
            return None
        return min(max(3.0 * worst, SETTLE_MIN_S), SETTLE_MAX_S)

    def set_timing(self, zone_id: str, direction: Direction, posterior: TimingPosterior) -> None:
        posterior.precision = [min(p, PRECISION_MAX) for p in posterior.precision]
        self.timing[_key(zone_id, direction)] = posterior

    def record_latency(
        self, zone_id: str, direction: Direction, kind: str, seconds: float, ts: float
    ) -> None:
        """Direct timing measurement (command ack latency / activation)."""
        if not math.isfinite(seconds) or seconds <= 0.0 or seconds > 3600.0:
            return
        cell = self.latency.setdefault(_key(zone_id, direction, kind), DecayingMoments())
        cell.decay_to(ts, DUTY_HALF_LIFE_S)
        cell.add(math.log(seconds))

    def params(self, zone_id: str, direction: Direction) -> DeliveryParams:
        base = PRIOR_PARAMS[direction]
        post = self.effective_timing(zone_id, direction)
        values = {f: math.exp(post.mean[i]) for i, f in enumerate(TIMING_FIELDS)}
        values["leak_k_h"] = post.mean[len(TIMING_FIELDS)]
        for kind in ("command_s", "activation_s"):
            cell = self.latency.get(_key(zone_id, direction, kind))
            values[kind] = (
                math.exp(cell.mean) if cell is not None and cell.count >= 3 else getattr(base, kind)
            )
        values["drop_s"] = base.drop_s
        values["coil_off_factor"] = base.coil_off_factor
        return DeliveryParams.bounded(**values)

    # ---- rates ------------------------------------------------------------------

    def _rate_cell(self, zone_id: str, direction: Direction, bin_k: float) -> LogCell | None:
        return self.rates.get(_key(zone_id, direction, bin_k))

    def rate(self, zone_id: str, direction: Direction, depth_k: float) -> EstimateView:
        """Conditional sustained rate (K/h) and its log-sigma for one depth bin."""
        b = depth_bin(depth_k, direction)
        prior_mean = math.log(RATE_PRIOR_K_H * rate_multiplier_prior(b))
        prior_prec = 1.0 / RATE_PRIOR_SIGMA_LOG**2
        own = self._rate_cell(zone_id, direction, b)
        pooled = [
            v
            for k, v in self.rates.items()
            if k.endswith(f"|{direction}|{b}") and not k.startswith(f"{zone_id}|")
        ]
        if own is None:
            own_bins = [
                (float(k.rsplit("|", 1)[1]), v)
                for k, v in self.rates.items()
                if k.startswith(f"{zone_id}|{direction}|")
            ]
            if own_bins:
                ref_bin, ref = min(own_bins, key=lambda kv: abs(kv[0] - b))
                shift = math.log(rate_multiplier_prior(b) / rate_multiplier_prior(ref_bin))
                inflated = 1.0 / (1.0 / ref.precision + 0.25 * abs(ref_bin - b))
                own = LogCell(ref.mean + shift, inflated, 0)
            else:
                own = LogCell(prior_mean, prior_prec, 0)
        if pooled:
            pool_prec = math.fsum(c.precision for c in pooled)
            pool_mean = math.fsum(c.precision * c.mean for c in pooled) / pool_prec
            mean = (own.precision * own.mean + POOL_PRECISION * pool_mean) / (
                own.precision + POOL_PRECISION
            )
            prec = own.precision + POOL_PRECISION
        else:
            mean, prec = own.mean, own.precision
        return EstimateView(math.exp(mean), 1.0 / math.sqrt(prec), float(own.episodes))

    def update_rate(
        self, zone_id: str, direction: Direction, depth_k: float, log_rate: float, precision: float
    ) -> None:
        if not math.isfinite(log_rate) or precision <= 0.0:
            return
        b = depth_bin(depth_k, direction)
        key = _key(zone_id, direction, b)
        cell = self.rates.get(key)
        if cell is None:
            prior = self.rate(zone_id, direction, b)
            cell = LogCell(math.log(prior.mean), 1.0 / prior.sigma**2, 0)
        prior_prec = cell.precision * EPISODE_FORGET
        total = min(prior_prec + precision, PRECISION_MAX)
        cell.mean = (prior_prec * cell.mean + precision * log_rate) / (prior_prec + precision)
        cell.precision = total
        cell.episodes += 1
        self.rates[key] = cell

    # ---- duty -------------------------------------------------------------------

    def record_duty(
        self,
        zone_id: str,
        direction: Direction,
        depth_k: float,
        compressing: bool,
        dt_h: float,
        new_session: bool,
        ts: float,
    ) -> None:
        if dt_h <= 0.0 or not math.isfinite(dt_h):
            return
        cell = self.duty.setdefault(
            _key(zone_id, direction, depth_bin(depth_k, direction)), DutyCell()
        )
        if cell.last_ts is not None and ts > cell.last_ts:
            f = 0.5 ** ((ts - cell.last_ts) / DUTY_HALF_LIFE_S)
            cell.on_h *= f
            cell.total_h *= f
            cell.sessions *= f
        cell.last_ts = ts if cell.last_ts is None else max(cell.last_ts, ts)
        cell.total_h += dt_h
        if compressing:
            cell.on_h += dt_h
        if new_session:
            cell.sessions += 1.0

    def duty_estimate(self, zone_id: str, direction: Direction, depth_k: float) -> EstimateView:
        b = depth_bin(depth_k, direction)
        prior = duty_prior(b)
        cell = self.duty.get(_key(zone_id, direction, b)) or DutyCell()
        mean = (cell.on_h + prior * DUTY_PSEUDO_H) / (cell.total_h + DUTY_PSEUDO_H)
        mean = min(max(mean, 0.0), 1.0)
        sessions = cell.sessions + DUTY_PSEUDO_SESSIONS
        return EstimateView(mean, math.sqrt(mean * (1.0 - mean) / sessions), cell.sessions)

    # ---- plant power ------------------------------------------------------------

    @staticmethod
    def _power_key(kind: str, direction: Direction | None, n_heads: int, band: str) -> str:
        return _key(kind, direction or "-", max(1, n_heads), band)

    def record_power(
        self,
        direction: Direction | None,
        compressing_heads: int,
        fan_heads: int,
        lift_k: float | None,
        p_ac_w: float,
        ts: float,
    ) -> None:
        """One qualified electrical sample (compressing or fan-only)."""
        if not math.isfinite(p_ac_w) or p_ac_w < 0.0:
            return
        if compressing_heads > 0 and direction is not None:
            key = self._power_key("compress", direction, compressing_heads, lift_band(lift_k))
            fan_part = self.fan_w(max(fan_heads, compressing_heads))
            value = max(0.0, p_ac_w - fan_part)
        elif fan_heads > 0:
            key = self._power_key("fan", None, fan_heads, "-")
            value = p_ac_w / fan_heads
        else:
            return
        cell = self.power.setdefault(key, DecayingMoments())
        cell.decay_to(ts, POWER_HALF_LIFE_S)
        cell.add(value)

    def fan_w(self, fan_heads: int) -> float:
        """Electrical draw of ``fan_heads`` head fans without compression."""
        if fan_heads <= 0:
            return 0.0
        cells = [v for k, v in self.power.items() if k.startswith("fan|") and v.count > 0]
        per_head = FAN_PRIOR_W_PER_HEAD
        if cells:
            weight = math.fsum(c.weight for c in cells)
            if weight > 0.0:
                per_head = math.fsum(c.weight * c.mean for c in cells) / weight
        return per_head * fan_heads

    def compress_w(self, direction: Direction, n_heads: int, lift_k: float | None) -> EstimateView:
        """Expected compressor input (W, beyond fans) for an active head count."""
        band = lift_band(lift_k)
        prior = compress_prior_w(n_heads, lift_k)
        cell = self.power.get(self._power_key("compress", direction, n_heads, band))
        if cell is not None and cell.count >= POWER_MIN_SUPPORT and cell.variance is not None:
            return EstimateView(cell.mean, math.sqrt(cell.variance), float(cell.count))
        others = [
            (int(k.split("|")[2]), v)
            for k, v in self.power.items()
            if k.startswith(f"compress|{direction}|")
            and k.endswith(f"|{band}")
            and v.count >= POWER_MIN_SUPPORT
        ]
        if others:
            n_ref, ref = min(others, key=lambda kv: abs(kv[0] - n_heads))
            scaled = ref.mean * (max(1, n_heads) / max(1, n_ref)) ** 0.8
            return EstimateView(scaled, 0.3 * scaled, 0.0)
        return EstimateView(prior, 0.5 * prior, 0.0)

    # ---- views -------------------------------------------------------------------

    def response(self, zone_id: str, direction: Direction) -> ResponseModel:
        return ResponseModel(
            direction=direction,
            params=self.params(zone_id, direction),
            rates_k_h={b: self.rate(zone_id, direction, b).mean for b in _depth_bins(direction)},
            duty={
                b: self.duty_estimate(zone_id, direction, b).mean for b in _depth_bins(direction)
            },
        )

    def rate_sigma_log(self, zone_id: str, direction: Direction, depth_k: float) -> float:
        return self.rate(zone_id, direction, depth_k).sigma

    def options(
        self,
        zone_id: str,
        direction: Direction,
        heads: int,
        limits: ZoneLimits | None = None,
        lift_k: float | None = None,
    ) -> tuple[DepthOption, ...]:
        """Every grid depth with its clipped attainable value and expectations."""
        lim = limits or ZoneLimits()
        out: list[DepthOption] = []
        fan = self.fan_w(heads)
        comp = self.compress_w(direction, heads, lift_k).mean
        for requested in _depth_bins(direction):
            depth, saturated = lim.clip(requested)
            duty = self.duty_estimate(zone_id, direction, depth)
            rate = self.rate(zone_id, direction, depth)
            out.append(
                DepthOption(
                    requested_k=requested,
                    depth_k=depth,
                    saturated=saturated,
                    duty=duty.mean,
                    duty_sigma=duty.sigma,
                    rate_k_h=rate.mean,
                    rate_sigma_log=rate.sigma,
                    expected_k_h=direction.sign * duty.mean * rate.mean,
                    electrical_w=fan + duty.mean * comp,
                    support=duty.support,
                )
            )
        return tuple(out)

    # ---- persistence ---------------------------------------------------------------

    def drop_zone(self, zone_id: str) -> None:
        prefix = f"{zone_id}|"
        for table in (self.timing, self.rates, self.duty, self.latency):
            for k in [k for k in table if k.startswith(prefix)]:
                del table[k]

    def to_dict(self) -> dict:
        return {
            "timing": {k: v.to_dict() for k, v in self.timing.items()},
            "rates": {k: [v.mean, v.precision, v.episodes] for k, v in self.rates.items()},
            "duty": {k: [v.on_h, v.total_h, v.sessions, v.last_ts] for k, v in self.duty.items()},
            "latency": {k: v.to_dict() for k, v in self.latency.items()},
            "power": {k: v.to_dict() for k, v in self.power.items()},
        }

    @classmethod
    def from_dict(cls, data: dict, zone_ids: Iterable[str]) -> DeliveryBook:
        zones = set(zone_ids)
        book = cls()

        def zone_ok(key: str) -> bool:
            return key.split("|", 1)[0] in zones

        def bin_ok(key: str) -> bool:
            parts = key.split("|")
            if len(parts) != 3 or not zone_ok(key):
                return False
            try:
                return float(parts[2]) in _depth_bins(Direction(parts[1]))
            except ValueError:
                return False

        for k, v in (data.get("timing") or {}).items():
            parts = k.split("|")
            if len(parts) == 2 and zone_ok(k) and parts[1] in Direction.__members__.values():
                book.timing[k] = TimingPosterior.from_dict(v or {}, Direction(parts[1]))
        for k, v in (data.get("rates") or {}).items():
            try:
                mean, prec, n = float(v[0]), float(v[1]), int(v[2])
            except (TypeError, ValueError, IndexError):
                continue
            if bin_ok(k) and math.isfinite(mean) and math.isfinite(prec) and prec > 0.0:
                book.rates[k] = LogCell(mean, min(prec, PRECISION_MAX), max(0, n))
        for k, v in (data.get("duty") or {}).items():
            try:
                on, tot, ses = float(v[0]), float(v[1]), float(v[2])
                ts = None if v[3] is None else float(v[3])
            except (TypeError, ValueError, IndexError):
                continue
            if (
                bin_ok(k)
                and all(math.isfinite(x) and x >= 0.0 for x in (on, tot, ses))
                and on <= tot + 1e-9
            ):
                book.duty[k] = DutyCell(on, tot, ses, ts)
        for k, v in (data.get("latency") or {}).items():
            if zone_ok(k):
                book.latency[k] = DecayingMoments.from_dict(v or {})
        for k, v in (data.get("power") or {}).items():
            book.power[k] = DecayingMoments.from_dict(v or {})
        return book


# -- episodes ----------------------------------------------------------------------

MAX_EPISODE_SAMPLES = 240
MIN_EPISODE_SAMPLES = 6
MIN_LEAK_SAMPLES = 10
HOLDOUT_SIZE = 2
STORAGE_VAR_MAX_K2 = 25.0  # cap on a frame's storage-offset prior variance
HOLDOUT_TOLERANCE = 0.05  # relative
HOLDOUT_FLOOR_K = 0.005


@dataclass(frozen=True)
class EpisodeFrame:
    """Zone sub-network frozen at the episode start.

    Other conditioned nodes and auxiliary rooms appear as fixed boundaries
    (their temperatures are recorded per sample). Passive conductances and
    gains are frozen here so the fit cannot chase a moving passive model.
    ``storage_var_k2`` is the filter's variance of the storage temperatures
    at the frame (mean over the zone's nodes): the fit profiles a common
    initial storage offset with that prior instead of trusting the filtered
    storage state as exact.
    """

    ts: float
    capacity_wh_k: tuple[float, ...]
    outdoor_w_k: tuple[float, ...]
    boundary_ids: tuple[str, ...]
    boundary_w_k: tuple[tuple[float, ...], ...]  # [zone node][boundary]
    links: tuple[tuple[int, int, float], ...]
    share: tuple[float, ...]
    observed_index: int
    zone_capacity_wh_k: float
    air_c: tuple[float, ...]
    mass_c: tuple[float, ...]
    delivery: DeliveryState
    storage_var_k2: float = 0.0

    def to_dict(self) -> dict:
        return {
            "ts": self.ts,
            "cap": list(self.capacity_wh_k),
            "out": list(self.outdoor_w_k),
            "bid": list(self.boundary_ids),
            "bg": [list(r) for r in self.boundary_w_k],
            "links": [list(x) for x in self.links],
            "share": list(self.share),
            "obs": self.observed_index,
            "zcap": self.zone_capacity_wh_k,
            "air": list(self.air_c),
            "mass": list(self.mass_c),
            "delivery": self.delivery.to_dict(),
            "svar": self.storage_var_k2,
        }

    @classmethod
    def from_dict(cls, data: dict) -> EpisodeFrame:
        return cls(
            ts=float(data["ts"]),
            capacity_wh_k=tuple(float(v) for v in data["cap"]),
            outdoor_w_k=tuple(float(v) for v in data["out"]),
            boundary_ids=tuple(str(v) for v in data["bid"]),
            boundary_w_k=tuple(tuple(float(v) for v in r) for r in data["bg"]),
            links=tuple((int(a), int(b), float(g)) for a, b, g in data["links"]),
            share=tuple(float(v) for v in data["share"]),
            observed_index=int(data["obs"]),
            zone_capacity_wh_k=float(data["zcap"]),
            air_c=tuple(float(v) for v in data["air"]),
            mass_c=tuple(float(v) for v in data["mass"]),
            delivery=DeliveryState.from_dict(data["delivery"]),
            storage_var_k2=min(max(finite_or(data.get("svar", 0.0), 0.0), 0.0), STORAGE_VAR_MAX_K2),
        )


@dataclass(frozen=True)
class EpisodeSample:
    ts: float
    temp_c: float | None  # observed sensed-node temperature (None = missing)
    sigma_k: float
    outdoor_c: float
    boundary_c: tuple[float, ...]  # aligned with frame.boundary_ids
    gain_k_h: tuple[float, ...]  # per zone node
    mode: ZoneMode
    depth_k: float
    direction: Direction | None
    compressing: bool | None
    plant: PlantDrive

    def to_dict(self) -> list:
        return [
            self.ts,
            self.temp_c,
            self.sigma_k,
            self.outdoor_c,
            list(self.boundary_c),
            list(self.gain_k_h),
            str(self.mode),
            self.depth_k,
            None if self.direction is None else str(self.direction),
            self.compressing,
            None if self.plant.direction is None else str(self.plant.direction),
            self.plant.probability,
        ]

    @classmethod
    def from_dict(cls, row: list) -> EpisodeSample:
        return cls(
            ts=float(row[0]),
            temp_c=None if row[1] is None else float(row[1]),
            sigma_k=float(row[2]),
            outdoor_c=float(row[3]),
            boundary_c=tuple(float(v) for v in row[4]),
            gain_k_h=tuple(float(v) for v in row[5]),
            mode=ZoneMode(row[6]),
            depth_k=float(row[7]),
            direction=None if row[8] is None else Direction(row[8]),
            compressing=None if row[9] is None else bool(row[9]),
            plant=PlantDrive(None if row[10] is None else Direction(row[10]), float(row[11])),
        )


@dataclass
class Episode:
    zone_id: str
    kind: EpisodeKind
    direction: Direction
    frame: EpisodeFrame
    samples: list[EpisodeSample] = field(default_factory=list)
    stop_ts: float | None = None
    censored: bool = False

    @property
    def end_ts(self) -> float:
        return self.samples[-1].ts if self.samples else self.frame.ts

    @property
    def observed_count(self) -> int:
        return sum(1 for s in self.samples if s.temp_c is not None)

    def dominant_depth(self) -> tuple[float, float] | None:
        """(depth bin, share of conditioning time) while conditioning."""
        time_at: dict[float, float] = {}
        for a, b in zip(self.samples, self.samples[1:], strict=False):
            if a.mode is ZoneMode.CONDITION and a.compressing is not False:
                d = depth_bin(a.depth_k, a.direction)
                time_at[d] = time_at.get(d, 0.0) + (b.ts - a.ts)
        total = math.fsum(time_at.values())
        if total <= 0.0:
            return None
        best = max(time_at, key=lambda d: time_at[d])
        return best, time_at[best] / total

    def copy(self) -> Episode:
        return Episode(
            self.zone_id,
            self.kind,
            self.direction,
            self.frame,
            list(self.samples),
            self.stop_ts,
            self.censored,
        )

    def to_dict(self) -> dict:
        return {
            "zone": self.zone_id,
            "kind": str(self.kind),
            "dir": str(self.direction),
            "frame": self.frame.to_dict(),
            "samples": [s.to_dict() for s in self.samples],
            "stop": self.stop_ts,
            "censored": self.censored,
        }

    @classmethod
    def from_dict(cls, data: dict) -> Episode:
        return cls(
            zone_id=str(data["zone"]),
            kind=EpisodeKind(data["kind"]),
            direction=Direction(data["dir"]),
            frame=EpisodeFrame.from_dict(data["frame"]),
            samples=[EpisodeSample.from_dict(r) for r in data["samples"]][:MAX_EPISODE_SAMPLES],
            stop_ts=None if data.get("stop") is None else float(data["stop"]),
            censored=bool(data.get("censored", False)),
        )


def _episode_kind(sample: EpisodeSample) -> EpisodeKind | None:
    if sample.mode is ZoneMode.CONDITION and sample.direction is not None:
        return EpisodeKind.DELIVERY
    if (
        sample.mode is ZoneMode.FAN
        and sample.plant.direction is not None
        and sample.plant.probability >= 1.0
    ):
        return EpisodeKind.LEAK
    return None


def _usable(ep: Episode) -> bool:
    minimum = MIN_LEAK_SAMPLES if ep.kind is EpisodeKind.LEAK else MIN_EPISODE_SAMPLES
    return len(ep.samples) >= minimum and ep.observed_count >= minimum - 1


@dataclass
class EpisodeTracker:
    """Segments natural episodes per zone from the observation stream.

    A delivery episode starts one sample before the first CONDITION sample
    (pre-start state), runs through the stop and closes when the delivery
    tail has elapsed. A restart, direction change, gap or sample cap closes
    it as *censored*; censored episodes keep their data up to that point.
    """

    open: dict[str, Episode] = field(default_factory=dict)
    pre: dict[str, tuple[EpisodeFrame, EpisodeSample]] = field(default_factory=dict)

    def copy(self) -> EpisodeTracker:
        return EpisodeTracker({k: v.copy() for k, v in self.open.items()}, dict(self.pre))

    def _close(self, ep: Episode, censored: bool) -> list[Episode]:
        ep.censored = ep.censored or censored
        return [ep] if _usable(ep) else []

    def interrupt(self, zone_id: str | None = None) -> list[Episode]:
        """Censor open episodes (gap, source change, clock regression)."""
        zones = self.open.keys() | self.pre.keys() if zone_id is None else [zone_id]
        done: list[Episode] = []
        for z in zones:
            ep = self.open.pop(z, None)
            if ep is not None:
                done.extend(self._close(ep, censored=True))
            self.pre.pop(z, None)
        return done

    def update(
        self, zone_id: str, frame: EpisodeFrame, sample: EpisodeSample, tail_s: float
    ) -> list[Episode]:
        done: list[Episode] = []
        kind_now = _episode_kind(sample)
        ep = self.open.get(zone_id)
        if ep is not None:
            if ep.kind is EpisodeKind.DELIVERY:
                restarted = ep.stop_ts is not None and kind_now is EpisodeKind.DELIVERY
                redirected = kind_now is EpisodeKind.DELIVERY and sample.direction != ep.direction
                broken = restarted or redirected
            else:
                broken = kind_now is not EpisodeKind.LEAK or sample.plant.direction != ep.direction
            if broken:
                done.extend(
                    self._close(self.open.pop(zone_id), censored=ep.kind is EpisodeKind.DELIVERY)
                )
                ep = None
            else:
                ep.samples.append(sample)
                if (
                    ep.kind is EpisodeKind.DELIVERY
                    and ep.stop_ts is None
                    and kind_now is not EpisodeKind.DELIVERY
                ):
                    ep.stop_ts = sample.ts
                if ep.stop_ts is not None and sample.ts - ep.stop_ts >= tail_s:
                    done.extend(self._close(self.open.pop(zone_id), censored=False))
                elif len(ep.samples) >= MAX_EPISODE_SAMPLES:
                    done.extend(self._close(self.open.pop(zone_id), censored=True))
                self.pre[zone_id] = (frame, sample)
                return done
        if kind_now is not None:
            direction = (
                sample.direction if kind_now is EpisodeKind.DELIVERY else sample.plant.direction
            )
            assert direction is not None
            start_frame, start_sample = self.pre.get(zone_id, (frame, sample))
            samples = [start_sample] if start_sample is not sample else []
            samples.append(sample)
            self.open[zone_id] = Episode(zone_id, kind_now, direction, start_frame, samples)
        self.pre[zone_id] = (frame, sample)
        return done

    def to_dict(self) -> dict:
        return {"open": {k: v.to_dict() for k, v in self.open.items()}}

    @classmethod
    def from_dict(cls, data: dict, zone_ids: Iterable[str]) -> EpisodeTracker:
        # Open episodes cannot be resumed across a restart (the gap hides the
        # phase); they are restored only so callers may censor and fit them.
        tracker = cls()
        zones = set(zone_ids)
        for k, v in (data.get("open") or {}).items():
            if k in zones:
                try:
                    tracker.open[k] = Episode.from_dict(v)
                except (KeyError, TypeError, ValueError):
                    continue
        return tracker


def _holdout_key(ep: Episode) -> str:
    return _key(ep.zone_id, ep.kind, ep.direction)


@dataclass
class HoldoutGate:
    """Chronological holdout: newer episodes validate, the oldest trains.

    Each completed episode is first held out. When more than ``HOLDOUT_SIZE``
    comparable episodes wait, the oldest is released for training and the
    remaining (later) ones form its validation set.
    """

    waiting: dict[str, list[Episode]] = field(default_factory=dict)

    def copy(self) -> HoldoutGate:
        return HoldoutGate({k: [e.copy() for e in v] for k, v in self.waiting.items()})

    def push(self, episode: Episode) -> tuple[Episode | None, tuple[Episode, ...]]:
        queue = self.waiting.setdefault(_holdout_key(episode), [])
        queue.append(episode)
        if len(queue) <= HOLDOUT_SIZE:
            return None, ()
        train = queue.pop(0)
        return train, tuple(queue)

    def validation(
        self, zone_id: str, kind: EpisodeKind, direction: Direction
    ) -> tuple[Episode, ...]:
        return tuple(self.waiting.get(_key(zone_id, kind, direction), ()))

    @staticmethod
    def accept(current_rmse: float | None, candidate_rmse: float | None) -> bool:
        if candidate_rmse is None or not math.isfinite(candidate_rmse):
            return False
        if current_rmse is None or not math.isfinite(current_rmse):
            return True
        return candidate_rmse <= current_rmse * (1.0 + HOLDOUT_TOLERANCE) + HOLDOUT_FLOOR_K

    def drop_zone(self, zone_id: str) -> None:
        for k in [k for k in self.waiting if k.startswith(f"{zone_id}|")]:
            del self.waiting[k]

    def to_dict(self) -> dict:
        return {k: [e.to_dict() for e in v] for k, v in self.waiting.items()}

    @classmethod
    def from_dict(cls, data: dict, zone_ids: Iterable[str]) -> HoldoutGate:
        gate = cls()
        zones = set(zone_ids)
        for k, rows in (data or {}).items():
            if k.split("|", 1)[0] not in zones:
                continue
            eps: list[Episode] = []
            for row in rows[: HOLDOUT_SIZE + 1]:
                try:
                    eps.append(Episode.from_dict(row))
                except (KeyError, TypeError, ValueError):
                    continue
            if eps:
                gate.waiting[k] = eps
        return gate
