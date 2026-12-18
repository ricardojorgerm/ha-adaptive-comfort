"""Learning: delivery episodes, chronological holdout and S9 link identification.

Truth comes from the independent RK4 oracle in ``model_support``. The model
sees only noisy 60 s (links: 5 min) readings and head reports, never the
oracle's parameters.
"""

from __future__ import annotations

import ast
import math
import random
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import pytest

from custom_components.adaptive_comfort.core import model as M
from custom_components.adaptive_comfort.core.response import (
    DeliveryBook,
    DeliveryParams,
    Direction,
    EpisodeKind,
    Evidence,
    Transition,
)
from custom_components.adaptive_comfort.core.types import UnconditionedRoom
from tests.model_support import (
    OracleRoom,
    heat,
    inputs,
    off,
    oracle,
    rates,
    started,
    topology,
    zone,
)

CORE = Path(__file__).parents[1] / "custom_components" / "adaptive_comfort" / "core"
ONE_ZONE = topology([zone("a", 10.0)])


# -- delivery episodes -------------------------------------------------------------------------


@dataclass
class Run:
    model: M.HouseModel
    events: list[str]
    truth: dict[float, list[float]]
    room: OracleRoom
    params: DeliveryParams
    rate_k_h: float


def _cycled(
    params: DeliveryParams | None,
    runs: list[tuple[float, float]],
    *,
    noise_k: float = 0.0,
    rate_k_h: float | None = None,
    bias: Callable[[float], float] = lambda t: 0.0,
) -> Run:
    """Heat runs (start, stop) observed with compression evidence; the oracle
    applies each change one room delay after the report, fan with the drive."""
    model, feed = started(ONE_ZONE, {"a": 18.0}, (off(),), outdoor_c=10.0)
    snap = model.snapshot()
    st = snap.storage["a"]
    room = OracleRoom(snap.passive["a"].capacity_wh_k(26.0), st.air_fraction, st.tau_h, 0.2)
    params = params or DeliveryParams()
    rate = model.delivery.rate("a", Direction.HEAT, -1.0).mean if rate_k_h is None else rate_k_h
    delay = params.delay_s(Transition.START, Evidence.COMPRESSION)

    def target(t: float) -> float:
        return rate if any(a + delay <= t < b + delay for a, b in runs) else 0.0

    truth = oracle(
        [room],
        [],
        lambda t: 10.0,
        [18.0, 18.0],
        runs[-1][1] + 3600.0,
        delivery={0: (params, target, lambda t: target(t) != 0.0)},
        dt_s=5.0,
    )
    rng = random.Random(3)
    events: list[str] = []
    for t in sorted(truth)[1:]:
        on = any(a <= t < b for a, b in runs)
        reading = truth[t][0] + bias(t) + (rng.gauss(0.0, noise_k) if noise_k else 0.0)
        update = feed.step(model, {"a": reading}, (heat(compressing=True),) if on else (off(),))
        assert update.accepted, update.reasons
        model = update.model
        events.extend(update.events)
    return Run(model, events, truth, room, params, rate)


def _every(period_s: float, on_s: float, count: int, first_s: float = 1200.0):
    return [(first_s + k * period_s, first_s + k * period_s + on_s) for k in range(count)]


TRUE_SLOW = DeliveryParams(room_delay_s=300.0)  # prior believes 150 s


@pytest.fixture(scope="module")
def learned() -> Run:
    return _cycled(TRUE_SLOW, _every(6000.0, 2400.0, 8), noise_k=0.03, rate_k_h=6.0)


def test_delivery_episodes_are_held_out_then_accepted(learned):
    tag = "a:delivery:heat"
    held = learned.events.count(f"episode_held_out:{tag}")
    accepted = learned.events.count(f"episode_accepted:{tag}")
    assert held == 8
    # The newest HOLDOUT_SIZE episodes stay as validation; every older one trains.
    assert accepted == 6
    assert learned.model.delivery.timing_posterior("a", Direction.HEAT).episodes == accepted


def test_delivery_episodes_recover_the_true_timing_and_rate(learned):
    fitted = learned.model.delivery.params("a", Direction.HEAT)
    assert fitted.room_delay_s == pytest.approx(300.0, abs=30.0)  # prior 150 s
    assert fitted.ramp_s == pytest.approx(300.0, rel=0.2)
    assert fitted.coil_s == pytest.approx(240.0, rel=0.2)
    rate = learned.model.delivery.rate("a", Direction.HEAT, -1.0)
    assert rate.mean == pytest.approx(6.0, rel=0.03)  # prior 4 K/h
    assert rate.support > 0
    # Untouched directions keep their priors.
    cool = learned.model.delivery.params("a", Direction.COOL)
    assert cool == DeliveryBook().params("a", Direction.COOL)


def test_learned_response_beats_the_prior_on_a_fresh_planned_cycle(learned):
    """Out-of-sample: a planned 40 min run from the final quiet state."""
    p = learned.params
    on_s = p.delay_s(Transition.START, Evidence.PLANNED)
    off_s = 2400.0 + p.delay_s(Transition.STOP, Evidence.PLANNED)

    def target(t: float) -> float:
        return 6.0 if on_s <= t < off_s else 0.0

    truth = oracle(
        [learned.room],
        [],
        lambda t: 10.0,
        learned.truth[max(learned.truth)],
        7200.0,
        delivery={0: (p, target, lambda t: target(t) != 0.0)},
        dt_s=5.0,
    )
    plan = M.ActionPlan.start(Direction.HEAT, {"a": M.ZoneAction.condition(-1.0)}).then(
        2400.0, {"a": M.ZoneAction.off()}
    )
    grid = [60.0 * k for k in range(121)]
    prior = learned.model.copy()
    prior.delivery = DeliveryBook()
    prior.storage = {"a": M.StoragePosterior.prior(prior.passive["a"].furniture_factor)}

    def rmse(model: M.HouseModel) -> float:
        snap = model.snapshot()
        path = M.forecast(snap, inputs(snap), plan, grid, uncertainty=False).zones["a"].temp_c
        return math.sqrt(sum((v - truth[t][0]) ** 2 for v, t in zip(path, grid, strict=True)) / 121)

    learned_err, prior_err = rmse(learned.model), rmse(prior)
    assert learned_err < 0.06
    assert prior_err > 10.0 * learned_err


def test_restart_after_one_quiet_sample_replays_the_live_schedule():
    """A stop followed by a restart one sample later: the restarted episode's
    frame must already hold the pending stop, so replay equals filtering."""
    runs = []
    for k in range(5):
        s = 1200.0 + k * 7200.0
        runs += [(s, s + 1500.0), (s + 1560.0, s + 3000.0)]
    run = _cycled(None, runs)  # truth == prior, noise free
    validation = run.model.holdout.validation("a", EpisodeKind.DELIVERY, Direction.HEAT)
    assert validation
    restarted = [ep for ep in validation if not ep.censored]
    assert restarted
    for ep in restarted:
        frame = ep.frame.delivery
        assert frame.target_k_h != 0.0 and frame.final_target == (0.0, False)
    storage = run.model.storage["a"].params()
    for ep in validation:
        assert M._replay_rmse([ep], run.model.delivery, storage) < 1e-5
    fitted = run.model.delivery.params("a", Direction.HEAT)
    assert fitted.room_delay_s == pytest.approx(150.0, rel=1e-3)
    assert fitted.coil_s == pytest.approx(240.0, rel=1e-3)


def test_disturbed_episode_is_rejected_on_holdout_and_clean_ones_accepted():
    """A draught on the sensor during the first run fits a wrong response;
    the later clean episodes veto it. The next clean episode's frame starts
    with a storage estimate still off after the disturbance; profiling that
    offset keeps the clean fit from distorting the response."""
    runs = _every(6000.0, 2400.0, 4)
    a0, b0 = runs[0]

    def draught(t: float) -> float:
        return -min((t - a0 - 600.0) / 600.0, 1.0) if a0 + 600.0 <= t < b0 else 0.0

    run = _cycled(None, runs, bias=draught)
    tag = "a:delivery:heat"
    assert run.events.count(f"episode_rejected_holdout:{tag}") == 1
    assert run.events.count(f"episode_accepted:{tag}") == 1
    assert run.events.index(f"episode_rejected_holdout:{tag}") < run.events.index(
        f"episode_accepted:{tag}"
    )
    fitted = run.model.delivery.params("a", Direction.HEAT)
    assert fitted.room_delay_s == pytest.approx(150.0, rel=0.02)
    assert fitted.ramp_s == pytest.approx(300.0, rel=0.02)
    assert run.model.delivery.rate("a", Direction.HEAT, -1.0).mean == pytest.approx(4.0, rel=0.04)


def test_episode_frames_survive_persistence_with_their_storage_prior(learned):
    data = learned.model.to_dict()
    restored = M.HouseModel.from_dict(data, ONE_ZONE, learned.model.state.filter.ts)
    before = learned.model.holdout.validation("a", EpisodeKind.DELIVERY, Direction.HEAT)
    after = restored.holdout.validation("a", EpisodeKind.DELIVERY, Direction.HEAT)
    assert [ep.frame for ep in after] == [ep.frame for ep in before]
    assert all(0.0 < ep.frame.storage_var_k2 < 25.0 for ep in after)
    assert restored.delivery.params("a", Direction.HEAT) == learned.model.delivery.params(
        "a", Direction.HEAT
    )


# -- S9: auxiliary-link identification ---------------------------------------------------------

BATH = UnconditionedRoom("bath", 5.0, temp_sensor="sensor.bath")
LINK_TOPO = topology([zone("a", 10.0)], [BATH])


def _outdoor(t: float) -> float:
    return 10.0 + 4.0 * math.sin(2.0 * math.pi * t / 86400.0)


def _independent_aux(t: float) -> float:
    return 18.0 + 3.0 * math.sin(2.0 * math.pi * t / (7.0 * 3600.0))


def _collinear_aux(t: float) -> float:
    return _outdoor(t) + 8.0


def _linked(
    aux: Callable[[float], float],
    *,
    multiplier: float = 2.5,
    days: float = 4.0,
    outdoor: Callable[[float], float] = _outdoor,
):
    passive = {"a": rates(26.0, 0.2, 0.15)}
    model, feed = started(LINK_TOPO, {"a": 20.0}, passive=passive, outdoor_c=outdoor(0.0))
    snap = model.snapshot()
    st = snap.storage["a"]
    cap = snap.passive["a"].capacity_wh_k(26.0)
    room = OracleRoom(cap, st.air_fraction, st.tau_h, 0.2)
    # Single zone and one aux room: the model's base conductance is cap·k_mix.
    g_true = multiplier * cap * snap.passive["a"].k_mix(True)
    truth = oracle(
        [room],
        [],
        outdoor,
        [20.0, 20.0],
        days * 86400.0,
        aux=[(0, g_true, aux)],
        dt_s=10.0,
        sample_every_s=300.0,
    )
    rng = random.Random(1)
    for t in sorted(truth)[1:]:
        update = feed.step(
            model,
            {"a": truth[t][0] + rng.gauss(0.0, 0.05)},
            dt_s=300.0,
            outdoor_c=outdoor(t),
            aux=(M.AuxReading("bath", aux(t)),),
        )
        assert update.accepted, update.reasons
        model = update.model
    return model, truth, room, g_true


@pytest.fixture(scope="module")
def independent():
    return _linked(_independent_aux)


def test_link_is_identified_from_an_independent_aux_room(independent):
    model = independent[0]
    report = model.links.reports[("a", "bath")]
    assert report.identified and report.reason == "identified"
    assert report.multiplier == pytest.approx(2.5, abs=0.3)
    assert abs(report.multiplier - 2.5) < 3.0 * report.sigma + 0.1
    assert model.links.multipliers[("a", "bath")] == report.multiplier
    assert report.combined_sigma_w_k is not None and report.combined_sigma_w_k > 0.0


def test_identified_link_improves_the_passive_forecast(independent):
    model, truth, room, g_true = independent
    end = max(truth)
    horizon = 3.0 * 3600.0
    shifted_out = lambda t: _outdoor(end + t)  # noqa: E731
    shifted_aux = lambda t: _independent_aux(end + t)  # noqa: E731
    fresh = oracle(
        [room],
        [],
        shifted_out,
        truth[end],
        horizon,
        aux=[(0, g_true, shifted_aux)],
        dt_s=10.0,
        sample_every_s=300.0,
    )
    knots = [600.0 * k for k in range(19)]
    profile = lambda f: M.Profile(tuple(knots), tuple(f(t) for t in knots))  # noqa: E731
    grid = [300.0 * k for k in range(37)]
    unlearned = model.copy()
    unlearned.links = M.LinkLearner()

    def rmse(m: M.HouseModel) -> float:
        snap = m.snapshot()
        future = inputs(snap, profile(shifted_out), aux_c={"bath": profile(shifted_aux)})
        path = M.forecast(snap, future, M.ActionPlan.all_off(), grid, uncertainty=False)
        temps = path.zones["a"].temp_c
        return math.sqrt(sum((v - fresh[t][0]) ** 2 for v, t in zip(temps, grid, strict=True)) / 37)

    assert rmse(model) < 0.5 * rmse(unlearned)


def test_link_collinear_with_outdoor_is_refused():
    model = _linked(_collinear_aux)[0]
    report = model.links.reports[("a", "bath")]
    assert not report.identified and report.reason == "collinear_with_outdoor"
    assert report.multiplier == 1.0 and ("a", "bath") not in model.links.multipliers
    # The combined (outdoor + aux) conductance is still reported for diagnostics.
    assert report.combined_sigma_w_k is not None


def test_link_without_contrast_is_weak_excitation():
    flat = lambda t: 20.0  # noqa: E731
    model = _linked(flat, multiplier=1.0, outdoor=flat)[0]
    report = model.links.reports[("a", "bath")]
    assert not report.identified and report.reason == "weak_excitation"
    assert ("a", "bath") not in model.links.multipliers


def test_link_needs_independent_days_of_support():
    model = _linked(_independent_aux, days=1.0)[0]
    report = model.links.reports[("a", "bath")]
    assert not report.identified and report.reason == "insufficient_support"
    assert ("a", "bath") not in model.links.multipliers


def test_link_learner_roundtrip_keeps_identification(independent):
    model = independent[0]
    data = model.links.to_dict()
    restored = M.LinkLearner.from_dict(data, LINK_TOPO)
    assert restored.multipliers == model.links.multipliers
    assert restored.reports == model.links.reports
    # Corrupt or inconsistent report rows are dropped, not trusted.
    good = data["reports"][0]
    data["reports"] = [
        [*good[:5], "made_up", *good[6:]],  # unknown reason
        [*good[:4], False, *good[5:]],  # identified flag contradicts the reason
        [*good[:2], float("nan"), *good[3:]],
        ["ghost", *good[1:]],  # unknown node
        "garbage",
    ]
    assert M.LinkLearner.from_dict(data, LINK_TOPO).reports == {}


# -- boundaries --------------------------------------------------------------------------------


@pytest.mark.parametrize("module", ["linalg", "rc_network", "stats"])
def test_numeric_helpers_depend_on_the_standard_library_only(module):
    allowed = {
        "__future__",
        "math",
        "dataclasses",
        "functools",
        "collections",
        "typing",
        "linalg",
        "numeric",
        "stats",
    }
    tree = ast.parse((CORE / f"{module}.py").read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names = [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            names = [node.module or ""]
        else:
            continue
        for name in names:
            assert name.split(".")[0] in allowed, f"{module} imports {name}"
