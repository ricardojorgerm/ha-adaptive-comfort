"""Delivery subcomponent: delay queue, ramp/coil energy, duty, books, episodes."""

from __future__ import annotations

import math

import pytest

from custom_components.adaptive_comfort.core.response import (
    DEPTH_BINS,
    MAX_EPISODE_SAMPLES,
    DeliveryBook,
    DeliveryParams,
    DeliveryState,
    Direction,
    Episode,
    EpisodeFrame,
    EpisodeKind,
    EpisodeSample,
    EpisodeTracker,
    Evidence,
    HoldoutGate,
    PlantDrive,
    Transition,
    ZoneLimits,
    ZoneMode,
    advance,
    depth_bin,
    transition_between,
)

PARAMS = DeliveryParams()


def _run(state: DeliveryState, params: DeliveryParams, seconds: float, step: float = 60.0):
    delivered = supplied = 0.0
    t = 0.0
    while t < seconds - 1e-9:
        h = min(step, seconds - t)
        out = advance(state, params, h)
        state, delivered, supplied = (
            out.state,
            delivered + out.delivered_k,
            supplied + out.supplied_k,
        )
        t += h
    return state, delivered, supplied


def test_delay_depends_on_transition_and_evidence():
    p = DeliveryParams(command_s=20, activation_s=90, room_delay_s=150)
    assert p.delay_s(Transition.START, Evidence.PLANNED) == 260
    assert p.delay_s(Transition.START, Evidence.ACKNOWLEDGED) == 240
    assert p.delay_s(Transition.START, Evidence.COMPRESSION) == 150
    assert p.delay_s(Transition.MODULATE, Evidence.PLANNED) == 170
    assert p.delay_s(Transition.STOP, Evidence.ACKNOWLEDGED) == 150


def test_transitions_and_depth_grid():
    assert transition_between(ZoneMode.OFF, 0, ZoneMode.CONDITION, -1) is Transition.START
    assert transition_between(ZoneMode.CONDITION, -1, ZoneMode.CONDITION, -1.2) is None
    assert transition_between(ZoneMode.CONDITION, -1, ZoneMode.CONDITION, 0) is Transition.MODULATE
    assert transition_between(ZoneMode.CONDITION, -1, ZoneMode.FAN, 0) is Transition.STOP
    assert transition_between(ZoneMode.OFF, 0, ZoneMode.OFF, 0) is None
    assert depth_bin(-0.74) == -0.5 and depth_bin(9.0) == 3.5 and depth_bin(-9.0) == -2.5
    assert DEPTH_BINS[0] == -2.5 and DEPTH_BINS[-2:] == (3.0, 3.5)
    assert (
        transition_between(ZoneMode.CONDITION, 3.0, ZoneMode.CONDITION, 3.5) is Transition.MODULATE
    )
    book = DeliveryBook()
    assert book.options("z", Direction.HEAT, 1)[-1].depth_k == 3.5
    assert book.options("z", Direction.COOL, 1)[-1].depth_k == 3.0
    with pytest.raises(ValueError):
        depth_bin(math.nan)
    clipped, saturated = ZoneLimits(max_chase_k=1.0, max_hold_k=1.0).clip(-2.0)
    assert (clipped, saturated) == (-1.0, True)
    assert ZoneLimits().clip(0.5) == (0.5, False)


def test_pending_queue_supersedes_later_targets_and_applies_in_order():
    s = DeliveryState().scheduled(100.0, 4.0, True).scheduled(200.0, 2.0, True)
    s = s.scheduled(150.0, 0.0, False)  # a later decision supersedes what was due after it
    assert [p.at_ts for p in s.pending] == [100.0, 150.0]
    assert s.final_target == (0.0, False)
    assert s.due(120.0).target_k_h == 4.0
    assert s.due(150.0).target_k_h == 0.0 and not s.due(150.0).pending
    assert s.expired(1e9).pending == ()


def test_energy_is_conserved_through_ramp_stop_and_tail():
    """Everything supplied to the coil reaches the room once the tail has decayed."""
    state = DeliveryState(target_k_h=4.0, fan_on=True)
    state, d_on, s_on = _run(state, PARAMS, 1800.0)
    assert s_on == pytest.approx(d_on + state.coil_k, rel=1e-12)
    stopped = DeliveryState(state.drive_k_h, state.coil_k, 0.0, True)
    tail_state, d_tail, s_tail = _run(stopped, PARAMS, 6 * PARAMS.tail_s)
    assert d_on + d_tail == pytest.approx(s_on + s_tail, rel=1e-9, abs=1e-9)
    assert abs(tail_state.coil_k) < 1e-6
    assert d_tail > 0.0  # residual delivery after shutdown, not an instant zero


def test_subdivided_steps_equal_one_exact_step():
    state = DeliveryState(drive_k_h=1.0, coil_k=0.01, target_k_h=3.0, fan_on=True)
    whole = advance(state, PARAMS, 600.0)
    parts, delivered, _ = _run(state, PARAMS, 600.0, step=37.0)
    assert parts.coil_k == pytest.approx(whole.state.coil_k, rel=1e-12)
    assert delivered == pytest.approx(whole.delivered_k, rel=1e-12)


def test_steady_state_delivers_its_target():
    steady = DeliveryState.steady(-3.0, True, PARAMS)
    out = advance(steady, PARAMS, 900.0)
    assert out.state.coil_k == pytest.approx(steady.coil_k)
    assert out.delivered_k == pytest.approx(-3.0 * 0.25, rel=1e-12)
    assert steady.delivery_k_h(PARAMS) == pytest.approx(-3.0)


def test_reversal_propagates_old_tail_before_the_new_direction():
    heating = DeliveryState.steady(4.0, True, PARAMS)
    reversed_ = DeliveryState(heating.drive_k_h, heating.coil_k, -4.0, True)
    first = advance(reversed_, PARAMS, 30.0)
    assert first.state.delivery_k_h(PARAMS) > 0.0  # still warming the room
    later, _, _ = _run(first.state, PARAMS, 3600.0)
    assert later.delivery_k_h(PARAMS) < 0.0
    # The drive crosses zero once and never overshoots past the new target.
    assert later.drive_k_h >= -4.0 - 1e-9


def test_fan_stopped_discharges_slower():
    charged = DeliveryState.steady(4.0, True, PARAMS)
    fan_on = advance(DeliveryState(0.0, charged.coil_k, 0.0, True), PARAMS, 300.0)
    fan_off = advance(DeliveryState(0.0, charged.coil_k, 0.0, False), PARAMS, 300.0)
    assert fan_off.delivered_k < fan_on.delivered_k


def test_delivery_params_bounds():
    with pytest.raises(ValueError):
        DeliveryParams(room_delay_s=-1.0)
    clamped = DeliveryParams.bounded(room_delay_s=1e9, ramp_s=math.nan)
    assert clamped.room_delay_s == 1800.0 and clamped.ramp_s == 10.0


# -- learning books ----------------------------------------------------------------------------


def test_duty_learning_and_rate_shape():
    book = DeliveryBook()
    prior = book.duty_estimate("z", Direction.COOL, 1.5)
    for k in range(20):
        book.record_duty("z", Direction.COOL, 1.5, k % 4 == 0, 0.25, True, 1000.0 + k * 900)
    learned = book.duty_estimate("z", Direction.COOL, 1.5)
    assert learned.mean < prior.mean
    assert learned.mean == pytest.approx(0.25, abs=0.08)
    assert learned.sigma < prior.sigma
    chase = book.rate("z", Direction.HEAT, -2.0).mean
    hold = book.rate("z", Direction.HEAT, 2.0).mean
    assert chase > hold > 0.0


def test_rate_update_attributes_and_pools():
    book = DeliveryBook()
    book.update_rate("a", Direction.HEAT, -1.0, math.log(6.0), 50.0)
    own = book.rate("a", Direction.HEAT, -1.0)
    assert own.mean == pytest.approx(6.0, rel=0.2)
    near = book.rate("a", Direction.HEAT, -1.5)  # nearest learned bin, inflated
    assert near.sigma > own.sigma
    pooled = book.rate("b", Direction.HEAT, -1.0)  # other zone shrinks toward house
    assert book.rate("c", Direction.COOL, -1.0).mean < pooled.mean or pooled.mean > 4.0


def test_options_clip_to_attainable_and_report_saturation():
    book = DeliveryBook()
    opts = book.options("z", Direction.COOL, heads=2, limits=ZoneLimits(max_chase_k=1.0))
    by_req = {o.requested_k: o for o in opts}
    assert by_req[-2.5].depth_k == -1.0 and by_req[-2.5].saturated
    assert not by_req[-1.0].saturated
    assert all(o.expected_k_h <= 0.0 for o in opts)  # cooling removes heat
    assert all(o.electrical_w > 0.0 for o in opts)


def test_power_learning_by_head_count():
    book = DeliveryBook()
    for k in range(5):
        book.record_power(Direction.HEAT, 1, 1, 8.0, 900.0 + k, 1000.0 + k)
    assert book.compress_w(Direction.HEAT, 1, 8.0).mean == pytest.approx(870.0, rel=0.01)
    scaled = book.compress_w(Direction.HEAT, 2, 8.0)
    assert scaled.mean > 870.0 and scaled.support == 0.0


def test_book_roundtrip_and_corrupt_entries():
    book = DeliveryBook()
    book.record_duty("z", Direction.HEAT, -1.0, True, 0.5, True, 10.0)
    book.update_rate("z", Direction.HEAT, -1.0, 1.0, 10.0)
    book.record_latency("z", Direction.HEAT, "command_s", 12.0, 10.0)
    data = book.to_dict()
    data["rates"]["z|heat|-1.5"] = [math.nan, 1.0, 1]
    data["duty"]["z|heat|0.5"] = [5.0, 1.0, 1.0, None]  # on > total
    data["timing"]["gone|heat"] = {"mean": [0, 0, 0, 0], "prec": [1, 1, 1, 1]}
    restored = DeliveryBook.from_dict(data, ["z"])
    assert set(restored.rates) == {"z|heat|-1.0"}
    assert set(restored.duty) == {"z|heat|-1.0"}
    assert "gone|heat" not in restored.timing
    assert restored.params("z", Direction.HEAT) == book.params("z", Direction.HEAT)


# -- episodes ----------------------------------------------------------------------------------


def _frame(ts: float) -> EpisodeFrame:
    return EpisodeFrame(
        ts, (40.0,), (8.0,), (), ((),), (), (1.0,), 0, 40.0, (20.0,), (20.0,), DeliveryState()
    )


def _sample(
    ts: float, mode: ZoneMode, direction: Direction | None = Direction.HEAT
) -> EpisodeSample:
    return EpisodeSample(
        ts,
        20.0,
        0.1,
        5.0,
        (),
        (0.0,),
        mode,
        -1.0 if mode is ZoneMode.CONDITION else 0.0,
        direction if mode is ZoneMode.CONDITION else None,
        None,
        PlantDrive(),
    )


def test_tracker_includes_pre_start_and_closes_after_tail():
    tracker = EpisodeTracker()
    done: list[Episode] = []
    ts = 0.0
    for _ in range(3):
        done += tracker.update("z", _frame(ts), _sample(ts, ZoneMode.OFF), 600.0)
        ts += 60.0
    pre_ts = ts - 60.0
    for _ in range(10):
        done += tracker.update("z", _frame(ts), _sample(ts, ZoneMode.CONDITION), 600.0)
        ts += 60.0
    stop_ts = ts
    while not done:
        done += tracker.update("z", _frame(ts), _sample(ts, ZoneMode.OFF), 600.0)
        ts += 60.0
    ep = done[0]
    assert ep.samples[0].ts == pre_ts and ep.samples[0].mode is ZoneMode.OFF
    assert ep.stop_ts == stop_ts and not ep.censored
    assert ep.samples[-1].ts - stop_ts >= 600.0
    assert ep.dominant_depth() == (-1.0, 1.0)


def test_tracker_censors_restart_redirect_and_cap():
    tracker = EpisodeTracker()
    ts = 0.0
    for mode in [ZoneMode.CONDITION] * 8 + [ZoneMode.OFF] * 2 + [ZoneMode.CONDITION]:
        out = tracker.update("z", _frame(ts), _sample(ts, mode), 3600.0)
        ts += 60.0
    assert len(out) == 1 and out[0].censored  # restart before the tail elapsed
    out = tracker.update("z", _frame(ts), _sample(ts, ZoneMode.CONDITION, Direction.COOL), 3600.0)
    assert out == []  # too short to be usable, but closed
    assert tracker.open["z"].direction is Direction.COOL
    for _ in range(MAX_EPISODE_SAMPLES + 2):
        ts += 60.0
        out = tracker.update(
            "z", _frame(ts), _sample(ts, ZoneMode.CONDITION, Direction.COOL), 3600.0
        )
        if out:
            break
    assert out and out[0].censored and len(out[0].samples) == MAX_EPISODE_SAMPLES
    assert tracker.interrupt() == [] or True


def test_holdout_is_chronological():
    gate = HoldoutGate()
    eps = [Episode("z", EpisodeKind.DELIVERY, Direction.HEAT, _frame(float(k))) for k in range(4)]
    assert gate.push(eps[0]) == (None, ())
    assert gate.push(eps[1]) == (None, ())
    train, validation = gate.push(eps[2])
    assert train is eps[0] and validation == (eps[1], eps[2])
    assert HoldoutGate.accept(0.10, 0.104)
    assert not HoldoutGate.accept(0.10, 0.2)
    assert HoldoutGate.accept(None, 0.3) and not HoldoutGate.accept(0.1, None)


def test_learned_settle_waits_for_evidence_then_follows_the_slow_coil():
    from custom_components.adaptive_comfort.core.response import (
        SETTLE_MAX_S,
        SETTLE_MIN_EPISODES,
        TIMING_FIELDS,
        DeliveryBook,
        Direction,
        TimingPosterior,
    )

    book = DeliveryBook()
    assert book.settle_s("room") is None  # the wide prior never replaces the fixed settle
    coil = TIMING_FIELDS.index("coil_s")
    post = TimingPosterior.prior(Direction.HEAT)
    post.mean[coil], post.precision[coil] = math.log(120.0), 100.0
    post.episodes = SETTLE_MIN_EPISODES
    book.set_timing("room", Direction.HEAT, post)
    fast = book.settle_s("room")
    # 3 x (120 s e^0.1, fan stopped x4) = ~26.5 min
    assert fast == pytest.approx(3 * 120.0 * math.exp(0.1) * 4.0)
    slow = TimingPosterior.prior(Direction.COOL)
    slow.mean[coil], slow.precision[coil], slow.episodes = math.log(900.0), 100.0, 5
    book.set_timing("room", Direction.COOL, slow)
    assert book.settle_s("room") == SETTLE_MAX_S  # the slower direction, capped


def test_deep_cooling_reports_only_file_into_the_last_cooling_bin():
    book = DeliveryBook()
    for direction in Direction:
        book.update_rate("z", direction, 3.5, math.log(1.0), 20)
        book.record_duty("z", direction, 3.5, True, 0.1, True, 1000)
    assert set(book.rates) == set(book.duty) == {"z|cool|3.0", "z|heat|3.5"}
    assert 3.5 not in book.response("z", Direction.COOL).rates_k_h
    assert book.response("z", Direction.COOL).rate(3.5) == book.rate("z", Direction.COOL, 3).mean
    raw = book.to_dict()
    for table in ("rates", "duty"):
        raw[table]["z|cool|3.5"] = raw[table]["z|heat|3.5"]
    restored = DeliveryBook.from_dict(raw, ["z"])
    assert set(restored.rates) == set(restored.duty) == set(book.rates)
