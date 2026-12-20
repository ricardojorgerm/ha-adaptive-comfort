"""Learned less-conditioned head depth (park / hysteresis hold).

Positive head depth commands a setpoint on the satisfied side of the
internal reading (cool: ``internal + margin``; heat: ``internal - margin``)
while the compressor mode stays active. Devices differ: some thermo-off
cleanly, others hold a keep-temperature residual — modulating at minimal
output in a hysteresis band around the setpoint. On a multi-split, a
"satisfied" head's expansion valve may also pass residual refrigerant
while sibling heads keep the compressor running.

``pick_depth_k`` is the shared selector: demand/helper may choose that
positive depth when residual bins cover standing load (small-house COP
advantage); want-off park / run-out still use the same table. Negative
depth is ordinary tracking (``internal - |delta|`` in cool).

Two axes — do not conflate them:

1. **Thermal classification** (`idle` / `residual` / `unknown`) — EWMA of
   parked *extraction* (W of heat removed from the room model). This is
   not electrical fan watts. `idle` means almost no heat moved (<= IDLE_MAX_W);
   a quiet indoor fan still draws ~60-75 W on the meter.
2. **Electrical compression** (fan floor / duty) — the shared, debounced
   ``power.ElectricalEvidence`` (qualified ``p_ac`` against
   ``fan_floor_w(N)``) says whether the compressor runs. A solo park owns
   that evidence; it gates observations and duty bins and decides residual
   vs fan-type for control, not IDLE_MAX_W.

Heat and cool hysteresis differ, so evidence is kept per compressor
direction (``ModeParks``); pre-split estimators mixed seasons and are kept
read-only for audit.

Rather than assuming either device behavior, we park heads deliberately
(bounded probes at first, exploitation once learned) and measure what
happens. The learned thermal class lets the controller prefer park over
hard off when a measured residual head covers standing load.

Entry depth targets the *residual-hold* edge, not the fan-type shelf:
`residual_max_margin_k()` / `residual_edge_k()` find the deepest margin
that is still meaningfully compressing (just before the dead-band edge),
which keeps the head doing real work instead of merely idling its fan.
`fan_type_min_margin_k()` remains for diagnostics (charts the cheapest
no-compression depth) but is no longer used to pick where to park.
Ranking a satisfied zone's options: residual-hold park (real output) >
plain off > fan-type park (fan running, no output) — a live fan-type
session inside the coil-dry window is released to off exactly like
`fan_assist` would be, since blowing air over a wet coil re-evaporates
condensate whether the fan runs standalone or as a keep-temperature park.

preferred_margin_k is the learned park depth (K from the internal
reading) that has held the room: each park session starts one step below
it (floored at the minimum park margin so the setpoint stays on the park
side of the head), may escalate further, and feeds the value back so the
next park converges on what this head needs.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from .delivery import along
from .numeric import finite_float
from .types import MODE_COOL, MODE_HEAT

# Thermal extraction thresholds for ParkEstimator.classification (W of heat
# moved while parked — NOT meter watts / fan draw):
#   idle:     extraction_w <= IDLE_MAX_W   (thermo-off / no useful cooling)
#   unknown:  between the two (keep probing)
#   residual: extraction_w >= RESIDUAL_MIN_W  (residual compression useful)
# Fan electronics alone are typically 60-130 W electric and must not be
# read as these numbers.
RESIDUAL_MIN_W = 60.0
IDLE_MAX_W = 25.0
CLASSIFY_MIN_SAMPLES = 6
# "No heat at this depth" stops the controller from using that depth, so
# nothing would ever revise it. Forget it after this long without renewal and
# let the depth be tried again. Useful depths stay in use and revise themselves.
IDLE_EVIDENCE_MAX_AGE_S = 7 * 86400.0
OVERALL = "overall"  # ``seen`` key of the all-depth extraction class
# Electrical truth: below this AC draw there is no compression - just fans
# and electronics - regardless of what hvac_action claims. Field data: one
# indoor fan + electronics sits ~60-75 W; two-head fan-type parks ~100-130 W.
# Floor = base + per_head * open_heads (per_head is HA-tunable).
FAN_FLOOR_BASE_W = 20.0
FAN_FLOOR_PER_HEAD_W = 55.0
MARGIN_BIN_K = 0.5
# Default / bounds re-exported as controller.PARK_MARGIN_* from MARGIN_*.
DEFAULT_MARGIN_K = 1.0
MARGIN_MIN_K = 1.0
MARGIN_MAX_K = 3.0
# Pull preferred toward a settled session margin on a clean park exit.
MARGIN_SETTLE_ALPHA = 0.3
# Compression duty at/above this counts as "meaningfully still compressing"
# for the residual-hold search; below it a bin is fan-type (no compression).
# Same threshold as fan_type_min_margin_k's <0.3 so the two searches meet at the
# same boundary rather than leaving a dead zone between them.
RESIDUAL_HOLD_DUTY_MIN = 0.3
# Finer resolution than MARGIN_BIN_K for the dead-band edge: bisecting
# between the deepest still-compressing bin and the shallowest fan-type bin
# above it lands within this many K of the true device hysteresis edge.
EDGE_STEP_K = 0.25
# Fraction of per-head standing load a residual bin must cover to be
# eligible as a hysteresis (positive) depth. Kept in sync with
# controller.PARK_LOAD_COVER_FRACTION.
LOAD_COVER_FRACTION = 0.6


def fan_floor_w(
    n_heads: int = 1,
    per_head_w: float | None = None,
    base_w: float | None = None,
) -> float:
    """Electrical floor below which a solo park has no compression (fan-type).

    This is meter watts, not IDLE_MAX_W. Mirrored heads fan together, so
    house draw scales with head count. Default 20 + 55*N puts East (~75 W)
    and West (~130 W) fan-only parks below the gate while real compression
    (~300 W+) stays above.
    """
    base = FAN_FLOOR_BASE_W if base_w is None else base_w
    per = FAN_FLOOR_PER_HEAD_W if per_head_w is None else per_head_w
    return base + per * max(1, int(n_heads))


def margin_bin(margin_k: float | None) -> str | None:
    """Bin a park margin to MARGIN_BIN_K steps ('1.0', '1.5', ...)."""
    if margin_k is None:
        return None
    return f"{round(margin_k / MARGIN_BIN_K) * MARGIN_BIN_K:.1f}"


def shallowest_covering_margin_k(
    margin_bins: dict[str, list[float]],
    required_w: float,
) -> float | None:
    """Smallest residual-duty margin whose extraction covers ``required_w``."""
    best: float | None = None
    for bin_key, (ext, duty, n) in margin_bins.items():
        if n < CLASSIFY_MIN_SAMPLES or duty < RESIDUAL_HOLD_DUTY_MIN:
            continue
        if float(ext) < required_w:
            continue
        m = float(bin_key)
        if best is None or m < best:
            best = m
    return best


def pick_depth_k(
    *,
    mode: str,
    temp: float | None,
    lo: float,
    hi: float,
    standing_load_w: float | None,
    n_rooms: int,
    park_residuals: bool | None,
    margin_bins: dict[str, list[float]] | None,
    track_delta: float,
    park_learning: bool = True,
) -> tuple[float, str]:
    """Signed head depth for cool ``SP = internal + depth`` / heat ``- depth``.

    Negative depth is chase tracking; positive is hysteresis residual hold.
    Pull-down (cool ``temp > hi`` / heat ``temp < lo``) and far-edge
    overshoot never pick positive depth. Unknown / non-residual heads stay
    on track until park probes classify them.
    """
    chase = -abs(track_delta)
    if temp is None or mode not in (MODE_COOL, MODE_HEAT) or not park_learning:
        return chase, "depth_track"
    if (mode == MODE_COOL and temp > hi) or (mode == MODE_HEAT and temp < lo):
        return chase, "depth_track"
    # Past the far edge: demand must not keep coasting deeper.
    if (mode == MODE_COOL and temp <= lo) or (mode == MODE_HEAT and temp >= hi):
        return chase, "depth_track"
    if park_residuals is not True:
        return chase, "depth_track"
    bins = margin_bins or {}
    if standing_load_w is None:
        # Unknown load: only a proven residual bin may hold (not duty-only).
        required = RESIDUAL_MIN_W
    else:
        required = LOAD_COVER_FRACTION * standing_load_w / max(1, int(n_rooms))
    covering = shallowest_covering_margin_k(bins, required)
    # The extra heating step is reserved for observed excess. Evidence there
    # cannot establish that the ordinary maximum covers the load at startup.
    if covering is None or covering > MARGIN_MAX_K:
        return chase, "depth_track"
    # A covering +0.5 K bin is a supported shallow hold: keep it.
    return max(covering, MARGIN_BIN_K), "depth_residual"


def extraction_w(sensible_w: float, mode: str) -> float:
    """Heat a park moves in its own direction (W, >= 0): cool removes, heat adds."""
    return max(0.0, along(mode, sensible_w))


@dataclass(frozen=True)
class ParkObservation:
    """Independent observations of a thermal interval and the current duty."""

    extraction_w: float | None
    compressing: bool | None


def park_observation(
    *,
    solo: bool,
    settled_compressing: bool | None,
    extraction_w: float | None,
    interval_compressing: bool | None = None,
) -> ParkObservation | None:
    """Gate one parked tick (None = nothing to learn).

    Solo duty is sampled at the settled electrical cadence. A fresh room fit
    covers a longer interval: keep its extraction if the compressor cycled,
    suppress phantom heat only for confirmed fan-only intervals, and withhold
    an unverified fit. With a sibling running, electrical attribution is
    ambiguous: judge activity from a fresh extraction magnitude only.
    """
    if solo:
        if interval_compressing is None:
            extraction_w = None
        elif not interval_compressing and extraction_w is not None:
            extraction_w = 0.0
        if settled_compressing is None and extraction_w is None:
            return None
        return ParkObservation(extraction_w, settled_compressing)
    if extraction_w is None:
        return None
    return ParkObservation(extraction_w, extraction_w > IDLE_MAX_W)


def idle_bin(ext: float, duty: float) -> bool:
    """No useful heat at this depth: fan-type, or compressing without moving heat."""
    return duty < RESIDUAL_HOLD_DUTY_MIN or float(ext) <= IDLE_MAX_W


def depth_is_idle(margin_bins: Mapping[str, list[float]], depth_k: float) -> bool | None:
    """Does the map show that ``depth_k`` moves no useful heat? None without any evidence.

    The depth's own bin decides. Otherwise a shallower idle bin implies it;
    evidence only about deeper or useful depths does not condemn this one.
    """
    mature = {
        float(key): idle_bin(ext, duty)
        for key, (ext, duty, n) in margin_bins.items()
        if n >= CLASSIFY_MIN_SAMPLES
    }
    if not mature:
        return None
    own = margin_bin(depth_k)
    if own is not None and float(own) in mature:
        return mature[float(own)]
    shallower = [m for m in mature if m < depth_k]
    return mature[max(shallower)] if shallower else False


def usable_residual_bin(ext: float, duty: float, n: float) -> bool:
    """Compressing electrically and thermally residual (not idle / unknown)."""
    return n >= CLASSIFY_MIN_SAMPLES and duty >= RESIDUAL_HOLD_DUTY_MIN and ext >= RESIDUAL_MIN_W


class ParkEstimator:
    """EWMA of parked thermal extraction, idle/residual class, preferred margin.

    `classification` is thermal (extraction_w). Compression vs fan-type is
    electrical — see fan_floor_w / margin_bins duty / fan_type_min_margin_k.
    """

    def __init__(self, alpha: float = 0.15) -> None:
        self.alpha = alpha
        # Heat moved while parked in the conditioning direction (W, >= 0).
        # Thermal frame — not house meter / fan watts.
        self.extraction_w: float | None = None
        self.active_ratio: float | None = (
            None  # fraction of parked ticks reporting active conditioning
        )
        self.samples = 0
        # Learned park depth to target on the next park entry (K).
        self.preferred_margin_k: float = DEFAULT_MARGIN_K
        # Per-margin hysteresis map: bin -> [ewma extraction W, ewma
        # compression duty, samples]. Duty uses the electrical fan floor:
        # ~0 in the fan-type region, ~1 where hysteresis re-engages
        # compression. That map is the residual vs fan-type axis.
        self.margin_bins: dict[str, list[float]] = {}
        # Keep duty from before the first thermal fit without publishing a
        # bin with invented extraction. Rebuild this warm-up after restart.
        self._initial_duty: dict[str, float] = {}
        # When each bin (and the overall class) last had supporting evidence.
        self.seen: dict[str, float] = {}

    def expire_idle(self, now: float) -> None:
        """Forget idle verdicts nothing has renewed for ``IDLE_EVIDENCE_MAX_AGE_S``.

        Evidence without a date (older stores) starts ageing now.
        """

        def stale(key: str) -> bool:
            seen = self.seen[key] = min(self.seen.get(key, now), now)
            return now - seen >= IDLE_EVIDENCE_MAX_AGE_S

        for key, (ext, duty, _n) in list(self.margin_bins.items()):
            if stale(key) and idle_bin(ext, duty):
                del self.margin_bins[key], self.seen[key]
        if self.extraction_w is not None and stale(OVERALL) and self.residuals is False:
            self.extraction_w, self.samples = None, 0
            del self.seen[OVERALL]

    def update(
        self,
        extraction_w: float,
        action_active: bool | None,
        margin_k: float | None = None,
        now: float | None = None,
    ) -> None:
        if action_active is not None:
            self.update_duty(action_active, margin_k, now)
        x = max(0.0, extraction_w)
        b = margin_bin(margin_k)
        if b is not None:
            if b in self.margin_bins:
                ext, duty, n = self.margin_bins[b]
                self.margin_bins[b] = [ext + self.alpha * (x - ext), duty, n + 1]
            elif b in self._initial_duty:
                self.margin_bins[b] = [x, self._initial_duty.pop(b), 1]
            if now is not None and b in self.margin_bins:
                self.seen[b] = now
        if now is not None:
            self.seen[OVERALL] = now
        if self.extraction_w is None:
            self.extraction_w = x
        else:
            self.extraction_w += self.alpha * (x - self.extraction_w)
        self.samples += 1

    def update_duty(
        self, action_active: bool, margin_k: float | None = None, now: float | None = None
    ) -> None:
        """One settled tick, independent of extraction and the thermal count."""
        a = float(action_active)
        if self.active_ratio is None:
            self.active_ratio = a
        else:
            self.active_ratio += self.alpha * (a - self.active_ratio)
        b = margin_bin(margin_k)
        if b is None:
            return
        if b in self.margin_bins:
            entry = self.margin_bins[b]
            entry[1] += self.alpha * (a - entry[1])
            if now is not None and entry[1] < RESIDUAL_HOLD_DUTY_MIN:
                self.seen[b] = now  # duty alone renews only a fan-type verdict
        else:
            duty = self._initial_duty.get(b, a)
            self._initial_duty[b] = duty + self.alpha * (a - duty)

    def observe(
        self, observation: ParkObservation, margin_k: float | None, now: float | None = None
    ) -> None:
        """Advance each channel only when it has its own observation."""
        if observation.extraction_w is not None:
            self.update(observation.extraction_w, observation.compressing, margin_k, now)
        elif observation.compressing is not None:
            self.update_duty(observation.compressing, margin_k, now)

    @property
    def classification(self) -> str:
        """Thermal class from extraction EWMA: 'residual' | 'idle' | 'unknown'.

        idle = almost no heat removed (<= IDLE_MAX_W), not 'fan under 30 W
        electric'. Needs CLASSIFY_MIN_SAMPLES. Between IDLE_MAX_W and
        RESIDUAL_MIN_W stays unknown (probe). Electrical fan-type vs residual
        compression is margin_bins duty / fan_floor_w, not this label alone.
        """
        if self.samples < CLASSIFY_MIN_SAMPLES or self.extraction_w is None:
            return "unknown"
        if self.extraction_w >= RESIDUAL_MIN_W:
            return "residual"
        if self.extraction_w <= IDLE_MAX_W:
            return "idle"
        return "unknown"

    @property
    def fan_only_ratio(self) -> float | None:
        """Fraction of parked time not reporting active conditioning (device)."""
        if self.active_ratio is None:
            return None
        return 1.0 - self.active_ratio

    def fan_type_min_margin_k(self) -> float | None:
        """Shallowest margin (K) whose bins are fan-type: mode on, no compression.

        Reads margin_bins for the smallest depth with duty < RESIDUAL_HOLD_DUTY_MIN.
        That is the *fan-type shelf* — useful for charts and for locating the
        dead-band edge next to residual_max_margin_k(). Not an entry target:
        parking here removes no heat and re-humidifies; entry uses
        residual_edge_k() instead.
        """
        best = None
        for bin_key, (_ext, duty, n) in self.margin_bins.items():
            if n >= CLASSIFY_MIN_SAMPLES and duty < RESIDUAL_HOLD_DUTY_MIN:
                m = float(bin_key)
                if best is None or m < best:
                    best = m
        return best

    def residual_max_margin_k(self) -> float | None:
        """Deepest margin (K) that is still residual: compressing and moving heat.

        Duty alone is not enough: house p_ac from a sibling can mark every
        depth as compressing while extraction is 0 W (idle). 25-60 W stays
        unknown and is not this ceiling.
        """
        best = None
        for bin_key, (ext, duty, n) in self.margin_bins.items():
            if usable_residual_bin(ext, duty, n):
                m = float(bin_key)
                if best is None or m > best:
                    best = m
        return best

    def residual_edge_k(self) -> float | None:
        """Residual↔fan-type edge (K), finer than the 0.5 K bin grid.

        Bisects residual_max_margin_k() and fan_type_min_margin_k() when both
        are known. Fan-type alone is not an entry target (no residual hold).
        """
        hold = self.residual_max_margin_k()
        fan = self.fan_type_min_margin_k()
        if hold is not None and fan is not None and fan > hold:
            midpoint = (hold + fan) / 2.0
            return round(midpoint / EDGE_STEP_K) * EDGE_STEP_K
        # Fan-type alone is not a residual entry target.
        return hold

    def current_is_fan_type(self, margin_k: float | None) -> bool | None:
        """Live electrical read for a session currently parked at margin_k.

        True: this depth's bin has enough evidence of low duty (fan-type,
        no compression). False: enough evidence of real compression.
        None: no margin, or not enough samples in that bin yet.
        """
        b = margin_bin(margin_k)
        if b is None:
            return None
        entry = self.margin_bins.get(b)
        if entry is None or entry[2] < CLASSIFY_MIN_SAMPLES:
            return None
        return entry[1] < RESIDUAL_HOLD_DUTY_MIN

    @property
    def residuals(self) -> bool | None:
        cls = self.classification
        if cls == "unknown":
            return None
        return cls == "residual"

    def to_dict(self) -> dict:
        data = {
            "extraction_w": self.extraction_w,
            "active_ratio": self.active_ratio,
            "samples": self.samples,
            "preferred_margin_k": self.preferred_margin_k,
            "margin_bins": {k: list(v) for k, v in self.margin_bins.items()},
        }
        if self.seen:
            data["seen"] = dict(self.seen)  # optional; older readers ignore it
        return data

    @classmethod
    def from_dict(cls, data: dict) -> ParkEstimator:
        est = cls()
        if data.get("extraction_w") is not None:
            est.extraction_w = float(data["extraction_w"])
        if data.get("active_ratio") is not None:
            est.active_ratio = float(data["active_ratio"])
        est.samples = int(data.get("samples", 0))
        for k, v in data.get("margin_bins", {}).items():
            try:
                ext, duty, n = float(v[0]), float(v[1]), int(v[2])
            except (TypeError, ValueError, IndexError):
                continue
            est.margin_bins[str(k)] = [ext, duty, n]
        seen = data.get("seen")
        if isinstance(seen, Mapping):
            for k, v in seen.items():
                ts = finite_float(v, low=0.0)
                if ts is not None and (k == OVERALL or k in est.margin_bins):
                    est.seen[str(k)] = ts
        if data.get("preferred_margin_k") is not None:
            # A learned +0.5 K hold survives a restart (one grid step minimum).
            est.preferred_margin_k = min(
                max(float(data["preferred_margin_k"]), MARGIN_BIN_K), MARGIN_MAX_K
            )
        # Idle-only map: a latched 3.0 preferred would re-enter at 2.5.
        # Keep the bins (ceiling evidence) and cap preferred until residual
        # extraction exists.
        if est.residual_max_margin_k() is None and est.margin_bins:
            est.preferred_margin_k = min(est.preferred_margin_k, DEFAULT_MARGIN_K)
        return est


PARK_SCHEMA = 2


class ModeParks:
    """Park evidence per compressor direction; heat and cool hysteresis differ.

    ``active`` follows the house direction so readers (snapshot, sensors,
    diagnostics) see the estimator for the mode being controlled; learners
    write to the estimator of the observation's own direction.
    """

    def __init__(self) -> None:
        self.by_mode: dict[str, ParkEstimator] = {
            MODE_COOL: ParkEstimator(),
            MODE_HEAT: ParkEstimator(),
        }
        self.active_mode = MODE_COOL
        self.legacy: dict | None = None  # pre-split mixed-season estimator, audit only

    @property
    def active(self) -> ParkEstimator:
        return self.by_mode[self.active_mode]

    def select(self, mode: str) -> bool:
        """Follow a heat/cool house direction; True when the active mode changed."""
        if mode not in self.by_mode or mode == self.active_mode:
            return False
        self.active_mode = mode
        return True

    def expire_idle(self, now: float) -> None:
        for estimator in self.by_mode.values():
            estimator.expire_idle(now)

    def to_dict(self) -> dict:
        return {
            "schema": PARK_SCHEMA,
            "active_mode": self.active_mode,
            "modes": {mode: est.to_dict() for mode, est in self.by_mode.items()},
            "legacy": self.legacy,
        }

    @classmethod
    def from_dict(cls, data: Mapping) -> ModeParks:
        parks = cls()
        if data.get("schema") != PARK_SCHEMA:
            parks.legacy = dict(data)
            return parks
        modes = data.get("modes")
        for mode in parks.by_mode:
            raw = modes.get(mode) if isinstance(modes, Mapping) else None
            if isinstance(raw, Mapping):
                parks.by_mode[mode] = ParkEstimator.from_dict(raw)
        parks.select(str(data.get("active_mode")))
        legacy = data.get("legacy")
        parks.legacy = dict(legacy) if isinstance(legacy, Mapping) else None
        return parks
