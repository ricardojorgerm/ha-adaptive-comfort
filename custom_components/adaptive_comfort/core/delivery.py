"""AC delivery evidence: sign-checked interval response and mode-split episode ledgers.

Per interval, the room's response to its AC is the observed rate minus the
validated passive rate over the same synchronized interval (K/h, heat in
positive). Its sign is judged against the selected direction *before* any
magnitude is used:

* beyond ``DELIVERY_NOISE_Z`` predictive sigma in the selected direction:
  ``consistent``; within noise: ``indeterminate`` (a valid small number);
* beyond noise against it inside the start-up lag: ``lag`` - not evidence;
* beyond noise against it in the post-run tail: ``rebound`` - stored
  conditioning returning, which the episode must net out;
* beyond noise against it otherwise: ``wrong_direction`` - rejected, and the
  whole episode it belongs to is rejected with it.

Episodes are whole sole-active runs (start-up, steady, hold and the
post-run tail) with matched electrical energy over exactly the same
intervals. Ledgers are ratio-of-sums per mode, so heating and cooling
evidence never mix and short noisy cycles cannot dominate. The identifiable
quantity is ``response_k_per_kwh``; a COP needs the capacitance scale,
which is only a volume prior, and is labelled as such.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from enum import StrEnum

from .numeric import all_finite, finite_float
from .persisted import bump, counts, decode
from .thermal_intervals import (
    INTERVAL_S,
    MAX_TICK_GAP_S,
    DeliveryPhase,
    IntervalKind,
    IntervalOutcome,
    ZoneInterval,
)
from .types import MODE_COOL, MODE_HEAT

DELIVERY_NOISE_Z = 2.0
EPISODE_MIN_WH = 20.0
LEDGER_FORGET = 0.97  # per committed episode
LEDGER_MIN_EPISODES = 3
DAYS_TRACKED = 60
COP_MIN, COP_MAX = 0.5, 8.0  # plausibility of the published prior-scaled ratio


class ResponseStatus(StrEnum):
    """Whether a delivery interval's measured room response fits its commanded direction."""

    CONSISTENT = "consistent"
    INDETERMINATE = "indeterminate"
    LAG = "lag"
    REBOUND = "rebound"  # post-run give-back of stored conditioning
    WRONG_DIRECTION = "wrong_direction"
    UNAVAILABLE = "unavailable"  # no trustworthy passive basis to subtract


@dataclass(frozen=True, slots=True)
class DeliveryObservation:
    """One interval of AC delivery to the sensed room (signed: heat in > 0)."""

    start_ts: float
    end_ts: float
    mode: str
    phase: DeliveryPhase
    status: ResponseStatus
    reason: str | None = None
    response_k_per_h: float | None = None  # identifiable: observed - passive rate
    sigma_k_per_h: float | None = None  # passive predictive std behind the sign test
    sensible_w: float | None = None  # prior-scaled: C_eff * response
    latent_w: float | None = None  # cooling coil removal; 0 heating; None undefended

    @property
    def usable(self) -> bool:
        """Sign-consistent (or within noise) with a known passive basis."""
        return self.status in (ResponseStatus.CONSISTENT, ResponseStatus.INDETERMINATE)

    def diagnostics(self) -> dict:
        def rounded(value: float | None, digits: int) -> float | None:
            return None if value is None else round(value, digits)

        return {
            "start_ts": self.start_ts,
            "end_ts": self.end_ts,
            "mode": self.mode,
            "phase": self.phase.value,
            "status": self.status.value,
            "reason": self.reason,
            "response_k_per_h": rounded(self.response_k_per_h, 4),
            "sigma_k_per_h": rounded(self.sigma_k_per_h, 4),
            "sensible_w": rounded(self.sensible_w, 1),
            "latent_w": rounded(self.latent_w, 1),
        }


def delivery_status(
    along_k_per_h: float, sigma_k_per_h: float, phase: DeliveryPhase
) -> ResponseStatus:
    """Sign check before magnitude; ``along`` is positive in the selected direction."""
    threshold = DELIVERY_NOISE_Z * sigma_k_per_h
    if along_k_per_h > threshold:
        return ResponseStatus.CONSISTENT
    if along_k_per_h >= -threshold:
        return ResponseStatus.INDETERMINATE
    if phase is DeliveryPhase.STARTUP:
        return ResponseStatus.LAG
    if phase is DeliveryPhase.TAIL:
        return ResponseStatus.REBOUND
    return ResponseStatus.WRONG_DIRECTION


def along(mode: str, signed: float) -> float:
    """A signed (heat in > 0) quantity measured in the mode's direction."""
    return signed if mode == MODE_HEAT else -signed


@dataclass
class _Episode:
    mode: str
    run_started_ts: float | None  # the builder's run identity
    last_ts: float
    day: int
    response_k: float = 0.0  # integrated along-direction room response
    energy_wh: float = 0.0  # electrical, per sensed head
    latent_wh: float = 0.0
    latent_complete: bool = True
    in_tail: bool = False
    defect: str | None = None


@dataclass
class _Sums:
    """Forgotten sums over committed episodes."""

    response_k: float = 0.0
    energy_wh: float = 0.0
    latent_wh: float = 0.0
    episodes: int = 0

    def add(self, episode: _Episode) -> None:
        f = LEDGER_FORGET
        self.response_k = f * self.response_k + episode.response_k
        self.energy_wh = f * self.energy_wh + episode.energy_wh
        self.latent_wh = f * self.latent_wh + episode.latent_wh
        self.episodes += 1

    def to_list(self) -> list[float]:
        return [self.response_k, self.energy_wh, self.latent_wh, self.episodes]

    @classmethod
    def from_list(cls, raw: Sequence[float]) -> _Sums:
        response, energy, latent, episodes = raw
        out = cls(float(response), float(energy), float(latent), int(episodes))
        values = [out.response_k, out.energy_wh, out.latent_wh]
        if not all_finite(values) or out.energy_wh < 0 or out.latent_wh < 0 or out.episodes < 0:
            raise ValueError("invalid ledger sums")
        return out


@dataclass
class DeliveryLedger:
    """One mode's ratio-of-sums over clean sole-active run episodes.

    ``total`` includes censored observations for normalized response. COP uses
    ``settled`` episodes, with cooling requiring defensible latent removal
    over every interval in ``with_latent``.
    """

    total: _Sums = field(default_factory=_Sums)
    settled: _Sums = field(default_factory=_Sums)
    with_latent: _Sums = field(default_factory=_Sums)
    censored: int = 0
    days: tuple[int, ...] = ()
    last_ts: float | None = None
    rejected: dict[str, int] = field(default_factory=dict)

    def add(self, episode: _Episode, *, censored: bool) -> None:
        self.total.add(episode)
        if not censored:
            self.settled.add(episode)
            if episode.latent_complete:
                self.with_latent.add(episode)
        self.censored += int(censored)
        if episode.day not in self.days:
            self.days = (*self.days, episode.day)[-DAYS_TRACKED:]
        self.last_ts = episode.last_ts

    def response_k_per_kwh(self) -> float | None:
        """Identifiable delivery: room K per electrical kWh per sensed head."""
        if self.total.episodes < LEDGER_MIN_EPISODES or self.total.energy_wh <= 0.0:
            return None
        response = 1000.0 * (self.total.response_k / self.total.energy_wh)
        return response if math.isfinite(response) else None

    def to_dict(self) -> dict:
        return {
            "total": self.total.to_list(),
            "settled": self.settled.to_list(),
            "with_latent": self.with_latent.to_list(),
            "censored": self.censored,
            "days": list(self.days),
            "last_ts": self.last_ts,
            "rejected": dict(self.rejected),
        }

    @classmethod
    def from_dict(cls, data: dict) -> DeliveryLedger:
        out = cls(
            _Sums.from_list(data["total"]),
            _Sums.from_list(data.get("settled", [0.0, 0.0, 0.0, 0])),
            _Sums.from_list(data["with_latent"]) if "settled" in data else _Sums(),
            int(data["censored"]),
            tuple(int(d) for d in data["days"])[-DAYS_TRACKED:],
            finite_float(data.get("last_ts")),
            counts(data.get("rejected")),
        )
        if not 0 <= out.censored <= out.total.episodes:
            raise ValueError("invalid ledger")
        if not out.with_latent.episodes <= out.settled.episodes <= out.total.episodes:
            raise ValueError("invalid ledger")
        return out


@dataclass(frozen=True, slots=True)
class CopEstimate:
    """Model ratio of delivered heat to electrical energy. Prior-scaled, not measured."""

    mode: str
    value: float
    complete: bool  # False: cooling without defensible latent (sensible-only lower bound)
    plausible: bool
    episodes: int
    response_k_per_kwh: float | None
    scale_source: str


def _episode_defect(outcome: IntervalOutcome, obs: DeliveryObservation) -> str | None:
    """Why an interval invalidates its whole run episode."""
    if not outcome.sole_active:
        return "shared_plant"  # the electrical energy is not this zone's alone
    energy_wh = outcome.energy_wh
    if energy_wh is None or not math.isfinite(energy_wh) or energy_wh < 0.0:
        return "energy_unknown"
    if obs.status is ResponseStatus.UNAVAILABLE or obs.response_k_per_h is None:
        return obs.reason or "passive_unavailable"
    if obs.status is ResponseStatus.WRONG_DIRECTION:
        return "wrong_direction"
    return None


class DeliveryEvidence:
    """Mode-split ledgers plus the run episode being assembled."""

    def __init__(self) -> None:
        self.ledgers: dict[str, DeliveryLedger] = {
            MODE_HEAT: DeliveryLedger(),
            MODE_COOL: DeliveryLedger(),
        }
        self.last_mode: str | None = None  # direction of the last committed episode
        self._episode: _Episode | None = None

    def stage(self, outcome: IntervalOutcome, obs: DeliveryObservation, *, n_rooms: int) -> None:
        """Add one delivery or tail interval to its run episode.

        Clean episodes are sole-active, so the plant's energy is this zone's;
        it is split evenly over the zone's mirrored heads (``n_rooms``).
        """
        interval: ZoneInterval = outcome.interval
        episode = self._episode
        if episode is not None and (
            episode.mode != obs.mode or episode.run_started_ts != outcome.run_started_ts
        ):
            self.close(censored=True)  # another run: this one ended unobserved
            episode = None
        is_tail = outcome.kind is IntervalKind.TAIL
        if episode is None:
            if is_tail:
                return  # a tail whose run was never observed is not an episode
            episode = self._episode = _Episode(
                obs.mode, outcome.run_started_ts, interval.end_ts, interval.day
            )
        else:
            if interval.end_ts <= episode.last_ts:
                return  # already processed
            gap = interval.start_ts - episode.last_ts
            # The stop edge drops one partially observed straddling interval.
            straddles_stop = (
                is_tail and not episode.in_tail and 0 < gap <= INTERVAL_S + MAX_TICK_GAP_S
            )
            if gap != 0.0 and not straddles_stop:
                episode.defect = episode.defect or "thermal_gap"
        episode.in_tail = is_tail
        episode.last_ts = interval.end_ts
        energy_wh = outcome.energy_wh
        defect = _episode_defect(outcome, obs)
        if defect is not None:
            episode.defect = episode.defect or defect
            return
        # _episode_defect guarantees a response and energy here. Start-up lag
        # and tail rebound count too: energy and response stay matched in time.
        assert obs.response_k_per_h is not None and energy_wh is not None
        episode.response_k += along(obs.mode, obs.response_k_per_h) * interval.dt_h
        episode.energy_wh += energy_wh / max(1, n_rooms)
        if obs.latent_w is None:
            episode.latent_complete = False
        else:
            episode.latent_wh += obs.latent_w * interval.dt_h

    def close(self, *, censored: bool) -> None:
        """Commit the open episode (``censored``: it ended without a settled quiet)."""
        episode, self._episode = self._episode, None
        if episode is None:
            return
        ledger = self.ledgers[episode.mode]
        if episode.defect is not None:
            bump(ledger.rejected, episode.defect)
            return
        if episode.energy_wh < EPISODE_MIN_WH:
            bump(ledger.rejected, "low_energy")
            return
        ledger.add(episode, censored=censored)
        self.last_mode = episode.mode

    def estimate(self, mode: str, c_eff_wh_per_k: float, scale_source: str) -> CopEstimate | None:
        ledger = self.ledgers.get(mode)
        if ledger is None:
            return None
        complete = ledger.settled if mode == MODE_HEAT else ledger.with_latent
        sums = complete if complete.episodes >= LEDGER_MIN_EPISODES else ledger.settled
        if sums.episodes < LEDGER_MIN_EPISODES or sums.energy_wh <= 0.0:
            return None
        is_complete = sums is complete
        latent = sums.latent_wh if is_complete else 0.0
        value = (c_eff_wh_per_k * sums.response_k + latent) / sums.energy_wh
        if not math.isfinite(value):
            return None
        return CopEstimate(
            mode=mode,
            value=value,
            complete=is_complete,
            plausible=COP_MIN <= value <= COP_MAX,
            episodes=sums.episodes,
            response_k_per_kwh=ledger.response_k_per_kwh(),
            scale_source=scale_source,
        )

    def diagnostics(self, c_eff_wh_per_k: float, scale_source: str) -> dict:
        out = {}
        for mode, ledger in self.ledgers.items():
            estimate = self.estimate(mode, c_eff_wh_per_k, scale_source)
            response = ledger.response_k_per_kwh()
            out[mode] = {
                "episodes": ledger.total.episodes,
                "settled_episodes": ledger.settled.episodes,
                "episodes_with_latent": ledger.with_latent.episodes,
                "censored": ledger.censored,
                "days": len(ledger.days),
                "last_ts": ledger.last_ts,
                "response_k_per_kwh": None if response is None else round(response, 3),
                "cop_model": None
                if estimate is None
                else {
                    "value": round(estimate.value, 3),
                    "complete": estimate.complete,
                    "plausible": estimate.plausible,
                    "scale_source": estimate.scale_source,
                },
                "rejected": dict(ledger.rejected),
            }
        out["open_episode"] = self._episode is not None
        return out

    def to_dict(self) -> dict:
        return {
            "ledgers": {mode: ledger.to_dict() for mode, ledger in self.ledgers.items()},
            "last_mode": self.last_mode,
        }

    @classmethod
    def from_dict(cls, data: dict) -> DeliveryEvidence:
        """Section-wise: a corrupt mode ledger restarts empty, the other survives."""
        out = cls()
        raw = data.get("ledgers")
        for mode in (MODE_HEAT, MODE_COOL):
            section = raw.get(mode) if isinstance(raw, dict) else None
            out.ledgers[mode] = decode(DeliveryLedger.from_dict, section) or DeliveryLedger()
        mode = data.get("last_mode")
        out.last_mode = mode if mode in (MODE_HEAT, MODE_COOL) else None
        return out
