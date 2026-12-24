"""The owner's core truths, through the public tick or a simulated house.

1. Where a room sits in its band drives output.        5. Comfort is anywhere in the band.
2. The house runs on while it can, and cycles otherwise. 6. A power limit is a pause.
3. A run starts gently and steps up by room latency.   7. Fewer heads, longer quiet.
4. A gentle request is not a gentle start.             8. Fans share before heads start.
"""

from dataclasses import replace
from itertools import pairwise

import pytest

from custom_components.adaptive_comfort.core import fan_sharing, house, plant, power, tracker
from custom_components.adaptive_comfort.core.room_evidence import RoomEvidence
from custom_components.adaptive_comfort.core.types import (
    MODE_COOL,
    MODE_FAN,
    MODE_HEAT,
    HeadObservation,
    HeadSetting,
)
from tests.modulation_support import MINUTE, NOW, Loop, held_state, settings, zone

BOTH = pytest.mark.parametrize("mode", [MODE_HEAT, MODE_COOL])
TARGET = 22.5  # band 21.8 .. 23.2


def c(mode: str, conditioned_k: float) -> float:
    """A temperature ``conditioned_k`` past the target in the direction of ``mode``."""
    return TARGET + (conditioned_k if mode == MODE_HEAT else -conditioned_k)


def one_room(mode, conditioned_k, depth=0.5, **kw) -> Loop:
    loop = Loop(
        settings(mode),
        held_state("z", depth, mode),
        {"z": zone("z", c(mode, conditioned_k), mode, **kw)},
    )
    loop.seed("z", [c(mode, conditioned_k)] * 40, start=NOW - 40 * MINUTE)
    return loop


def two_rooms(mode, served_k, other_k, *, other_on=False, option=None, **other_kw) -> Loop:
    """``a`` runs and is ``served_k`` past the target; ``b`` is the other room."""
    s = settings(mode, **(option or {}))
    state = held_state("a", 0.0, mode)
    state.zone("b").on = other_on
    state.zone("b").since = NOW - 7200.0
    loop = Loop(
        s,
        state,
        {
            "a": zone("a", c(mode, served_k), mode),
            "b": zone("b", c(mode, other_k), mode, on=other_on, **other_kw),
        },
    )
    loop.seed("a", [c(mode, served_k)] * 40, start=NOW - 40 * MINUTE)
    loop.seed("b", [c(mode, other_k)] * 40, start=NOW - 40 * MINUTE)
    return loop


def hold(loop: Loop, minutes: int, **temps) -> None:
    for _ in range(minutes):
        loop.tick(temps)


def evidence(now, watts, *, compressing=None, since=None):
    above = watts > 100.0
    return power.ElectricalEvidence(
        now,
        p_ac_w=watts,
        load_w=watts,
        compressing=above if compressing is None else compressing,
        settled_above=above,
        run_since=since,
        start_observed=since is not None,
    )


# -- 1. position in the band drives output -------------------------------------


@BOTH
def test_leaning_to_either_edge_moves_output_the_other_way(mode):
    short = one_room(mode, -0.5)
    hold(short, 30, z=c(mode, -0.5))
    assert short.depth("z") < 0.5
    over = one_room(mode, 0.5)
    hold(over, 30, z=c(mode, 0.5))
    assert over.depth("z") > 0.5
    middle = one_room(mode, 0.0)
    hold(middle, 30, z=c(mode, 0.0))
    assert middle.depth("z") == 0.5


@BOTH
def test_a_raised_hold_never_lowers_its_setpoint_while_the_head_already_calls(mode):
    """The reading fell past the setpoint: one step more, not a jump past the reading."""
    more = tracker.stepped(HeadSetting(1.0), -1.0, 1, mode)
    assert (more.depth_k, more.offset_k) == (0.5, 0.5)
    # From the last positive step it follows the reading from where it stands.
    assert tracker.stepped(HeadSetting(0.5), -1.0, 1, mode) == HeadSetting(-1.5)


@BOTH
def test_a_compressor_pause_restarts_the_response_wait(mode):
    """Judging a room on the minutes nothing was delivered pushed the head too hard."""
    loop = one_room(mode, -0.4)
    loop.state.zone("z").depth_changed_ts = NOW - MINUTE
    for i in range(12):
        watts = 25.0 if i < 4 else 600.0
        loop.tick(
            {"z": c(mode, -0.4 - 0.05 * min(i, 4))},
            electrical=evidence(loop.now, watts, compressing=True),
        )
    assert loop.depth("z") == 0.5  # 8 minutes since it resumed have not passed
    hold(loop, 30, z=c(mode, -0.6))
    assert loop.depth("z") < 0.5


# -- 2. continuous while it can ------------------------------------------------


@BOTH
def test_it_cycles_once_the_lowest_output_proved_too_much_and_returns(mode):
    loop = one_room(mode, 0.9, depth=2.0, heads=())
    loop.state.zone("z").cutoff = (mode, NOW - 60.0, 2.5)  # deeper stops the compressor
    decision = loop.tick({"z": c(mode, 0.9)})
    assert decision.diag["why"]["z"] == "overconditioned"
    assert loop.state.cycling == mode
    # A run that has to be pushed hard shows the load is back.
    loop.on["z"] = loop.state.zone("z").on = True
    loop.state.zone("z").since = NOW - 7200.0
    loop.state.zone("z").setting = HeadSetting(-1.0)
    loop.issued["z"] = -1.0
    assert loop.tick({"z": c(mode, -0.5)}).diag["strategy"] == "continuous"


@BOTH
def test_the_learned_strategy_replaces_the_preference(mode):
    loop = one_room(mode, 0.0)
    assert loop.tick({"z": TARGET}).diag["strategy"] == "continuous"
    assert loop.tick({"z": TARGET}, run_on=False).diag["strategy"] == "cycling"


# -- 3. gentle starts -----------------------------------------------------------


@BOTH
def test_a_far_room_starts_gently_and_steps_up_only_when_it_does_not_answer(mode):
    loop = Loop(settings(mode), held_state("z", 0.0, mode), {"z": zone("z", 20.0, mode, on=False)})
    loop.state.zone("z").on = False
    loop.state.zone("z").setting = None
    loop.initial["z"] = loop.issued["z"] = None
    loop.seed("z", [c(mode, -2.0)] * 10, start=NOW - 10 * MINUTE)
    hold(loop, 40, z=c(mode, -2.0))
    changes = loop.depth_changes("z")
    assert changes[0][1] == -0.5
    assert all(b == a - 0.5 for (_, a), (_, b) in pairwise(changes))
    gaps = [b - a for (a, _), (b, _) in pairwise(changes)]
    assert min(gaps) >= tracker.RESPONSE_WAIT_DEFAULT_S


def off_room(mode, short_k, **kw) -> Loop:
    loop = one_room(mode, -0.7 - short_k, **kw)
    room = loop.state.zone("z")
    loop.on["z"] = room.on = False
    room.setting = room.depth_changed_ts = loop.initial["z"] = loop.issued["z"] = None
    return loop


@BOTH
def test_a_barely_short_room_opens_far_past_the_reading_and_learns_from_failure(mode):
    loop = off_room(mode, 0.02)
    for _ in range(7):  # nothing compresses
        loop.tick({"z": c(mode, -0.72)}, electrical=evidence(loop.now, 5.0))
    depths = [d for _, d in loop.depth_changes("z")]
    assert depths == [tracker.START_DEPTH_K, 0.0]  # one try, then a normal start
    room = loop.state.zone("z")
    assert room.start_depths[mode][0] == tracker.START_DEPTH_K / 2.0
    need = house.Need(mode, 0.0, 0.0, 1.4, 0.7)

    def opens(at, **kw):
        return tracker.first_depth_k(room, need, at, holds=True, **kw)

    assert opens(loop.now) == 1.0
    assert opens(loop.now + tracker.START_RETRY_S) == 1.5  # the weather may differ by then


@BOTH
def test_every_start_opens_by_how_short_the_room_will_be_when_it_can_be_judged(mode):
    room = one_room(mode, 0.0).state.zone("z")

    def opens(short_k, rate=0.0):
        need = house.Need(mode, 0.0, short_k, 1.4 + short_k, 0.7 + short_k)
        return tracker.first_depth_k(room, need, NOW, holds=True, rate=rate)

    depths = [opens(k / 10.0) for k in range(7)]
    assert depths == sorted(depths, reverse=True)
    assert (depths[0], depths[-1]) == (tracker.START_DEPTH_K, -0.5)
    assert opens(0.0, rate=0.5) == opens(0.0)
    room.delay_s = {mode: [60.0]}
    quick = opens(0.0, rate=-2.0)
    room.delay_s = {mode: [600.0]}
    assert opens(0.0, rate=-2.0) < quick < opens(0.0)  # a slow room falls further meanwhile


@BOTH
def test_a_room_joining_a_running_compressor_also_opens_below_its_reading(mode):
    loop = two_rooms(mode, 0.0, -0.75, option={"fan_assist": False})
    hold(loop, 10, a=TARGET, b=c(mode, -0.75))
    assert loop.depth_changes("b")[0][1] > 0.0


# -- 3b. each room's own timing -------------------------------------------------


def _delays(mode, minutes, *, before=0.0, gain=6.0, other=True):
    """``b`` keeps moving at ``before`` K/h and gains ``gain`` more ``minutes`` after its start."""
    loop = two_rooms(mode, 0.0, -0.75, option={"fan_assist": False, "coordination": other})
    if not other:
        loop.on["a"] = loop.state.zone("a").on = False
        loop.state.zone("a").setting = loop.initial["a"] = loop.issued["a"] = None
    loop.evidence["b"] = RoomEvidence()
    level = -0.8 - before * 40 / 60.0
    loop.seed("b", [c(mode, level + before * i / 60.0) for i in range(40)], start=NOW - 2400)
    level = -0.8
    started = None
    for _ in range(40):
        heated = started is not None and loop.now - started >= minutes * MINUTE
        level += (before + gain * heated) / 60.0
        loop.tick(
            {"a": TARGET, "b": c(mode, level)},
            electrical=evidence(loop.now, 500.0, since=NOW - 3600.0),
        )
        if started is None and loop.state.zone("b").on:
            started = loop.state.zone("b").since
    return loop.state.zone("b").delay_s.get(mode, [])


@BOTH
@pytest.mark.parametrize("other", [True, False])
@pytest.mark.parametrize("before", [-0.3, 0.0, 0.1])  # a neighbour's mild hold is near neutral
def test_each_room_learns_its_own_delay_beside_a_running_head_too(mode, other, before):
    for minutes in (2, 9):
        assert _delays(mode, minutes, before=before, other=other) == [
            pytest.approx(minutes * MINUTE, abs=100.0)
        ]


@BOTH
def test_only_leaving_its_earlier_course_counts_as_an_answer(mode):
    """A room its neighbour was already warming times its own heads, not that warmth."""
    assert _delays(mode, 5, before=1.0, gain=0.0, other=False) == []
    assert _delays(mode, 5, before=1.0, other=False) == [pytest.approx(300.0, abs=100.0)]


@BOTH
def test_the_wait_follows_the_learned_delay_and_ends_early_for_a_clear_answer(mode):
    def first_step_min(delay, k_h):
        loop = one_room(mode, -0.5, depth=0.5)
        room = loop.state.zone("z")
        room.delay_s, room.depth_changed_ts = {mode: [delay]}, NOW
        for i in range(30):
            loop.tick({"z": c(mode, -0.5 + k_h * i / 60.0)})
            if loop.depth("z") != 0.5:
                assert loop.depth("z") == 1.0
                return (loop.now - NOW) / 60.0
        raise AssertionError("never eased")

    quick, slow = first_step_min(120.0, 6.0), first_step_min(600.0, 6.0)
    assert quick < tracker.RESPONSE_WAIT_DEFAULT_S / 60.0 < slow
    assert quick < first_step_min(120.0, 2.0)  # a movement near its noise needs longer


@BOTH
def test_a_gentle_start_that_compresses_is_kept(mode):
    loop = off_room(mode, 0.02)
    for i in range(7):
        loop.tick({"z": c(mode, -0.72)}, electrical=evidence(loop.now, 5.0 if i < 2 else 400.0))
    assert [d for _, d in loop.depth_changes("z")] == [tracker.START_DEPTH_K]
    assert loop.state.zone("z").start_depths[mode] == (tracker.START_DEPTH_K, None)


@BOTH
@pytest.mark.parametrize(("gap", "anchors"), [(-1.5, 1), (2.0, 0), (3.0, 0)])
def test_a_start_is_anchored_again_once_only_if_its_head_calls_too_hard(mode, gap, anchors):
    """The first reading is air that stood in the head; its fan then corrects it."""
    head = HeadObservation(
        "climate.z", True, mode, mode, NOW, NOW, 22.0, 22.0, achieved_depth_k=gap
    )
    loop = off_room(mode, 0.1, heads=(head,))
    for _ in range(7):
        loop.tick({"z": c(mode, -0.8)}, electrical=evidence(loop.now, 400.0))
    assert sum(cmd.anchor for _, cmd in loop.commands("z")) == anchors


# -- the two futures ------------------------------------------------------------


@BOTH
def test_a_fast_room_hands_over_earlier_than_a_slow_one(mode):
    def stopped_at(k_h, coast):
        loop = two_rooms(mode, 0.0, 0.0, other_on=True)
        loop.state.zone("a").coast_h = {mode: [coast]}
        for i in range(400):
            level = k_h * i / 60.0 - (1.0 if k_h > 1.0 else 0.0)
            loop.tick({"a": c(mode, level), "b": TARGET})
            if not loop.state.zone("a").on:
                return level
        raise AssertionError("never handed over")

    slow, fast = stopped_at(0.3, 0.05), stopped_at(6.0, 0.05)
    assert slow == pytest.approx(0.6, abs=0.1)  # just short of the 0.7 K edge
    assert fast < slow - 0.1
    assert fast + 6.0 * 0.05 <= 0.75  # what still arrives stays in the band
    assert stopped_at(6.0, 0.0) > fast  # a room measured not to coast runs on


@BOTH
def test_on_and_off_are_predicted_apart_for_the_same_moment(mode):
    loop = one_room(mode, 0.0)
    for i in range(12):
        loop.tick({"z": c(mode, 0.1 * i)})
    room, zone_now = loop.state.zone("z"), loop.snapshot().zones[0]
    need = house.Need.of(zone_now, (21.8, 23.2), TARGET, mode)
    room.coast_h = {mode: [0.02, 0.02, 0.02]}
    ahead = house.outlook(room, zone_now, need, loop.now)
    pace = house.pace_k_h(zone_now, mode, loop.now)
    assert pace > 4.0
    assert ahead.on == pytest.approx(need.level + pace * house.COAST_S / 3600.0)
    assert ahead.off == pytest.approx(need.level + pace * 0.02)


@BOTH
@pytest.mark.parametrize(
    ("rise_k", "disturbance", "kept"),
    [
        (0.2, None, True),
        (0.0, None, True),
        (-0.1, None, True),
        (0.2, "fan", False),
        (0.2, "restart", False),
    ],
)
def test_only_undisturbed_real_stops_teach_what_stopping_does(mode, rise_k, disturbance, kept):
    """The branch not taken is never scored, and no rise is as much evidence as a rise."""
    loop = one_room(mode, 0.0)
    room = loop.state.zone("z")
    template = loop.snapshot().zones[0]
    band = (21.8, 23.2)

    def seen(level, at, **kw):
        now_zone = replace(template, temp=c(mode, level), evidence=None, **kw)
        house.learn_coast(room, now_zone, house.Need.of(now_zone, band, TARGET, mode), at)

    seen(0.5, NOW)
    assert room.pace[2] == pytest.approx(c(mode, 0.5) * (1 if mode == MODE_HEAT else -1))
    room.pace = (*room.pace[:3], 6.0)
    room.on, room.since = False, NOW + 1.0
    if disturbance == "fan":
        room.fan_since = NOW + MINUTE
    seen(0.9, NOW + 120.0, is_on=False, head_state="standby")  # a peak on the way: not read
    assert room.coast_h == {}
    seen(0.5 + rise_k, NOW + 302.0, is_on=disturbance == "restart", head_state="standby")
    assert room.coast_h == ({mode: [pytest.approx(rise_k / 6.0, abs=1e-3)]} if kept else {})


# -- 4. a start costs more than a gentle run -----------------------------------


def _start(counter, at, peak):
    for minute, watts in enumerate((200.0, peak, peak * 0.6, 460.0)):
        counter.record(evidence(at + minute * MINUTE, watts, since=at), "heat|demand")
    counter.record(evidence(at + 20 * MINUTE, 460.0, since=at), "heat|demand")


def test_start_draw_is_measured_and_one_appliance_cannot_set_it():
    starts = power.StartCounter()
    for i, peak in enumerate((1500.0, 1600.0)):
        _start(starts, NOW + i * 7200.0, peak)
    assert starts.draw_w is None  # too few to know
    _start(starts, NOW + 3 * 7200.0, 3900.0)  # an oven came on during this one
    assert starts.draw_w == 1600.0
    assert power.StartCounter.from_dict(starts.to_dict()).draw_w == 1600.0
    assert power.StartCounter.from_dict({"events": [], "peaks": ["x", -5]}).peaks == []


def test_a_restart_after_a_power_limit_waits_for_the_start_draw():
    loop = one_room(MODE_HEAT, -1.0, draw_w=460.0)
    loop.settings = settings(MODE_HEAT, contracted_kva=3.45)
    loop.state.shed["z"] = NOW
    loop.on["z"] = loop.state.zone("z").on = False
    loop.state.zone("z").setting = None
    stopped = {"electrical": evidence(NOW, 5.0), "p_demand": 1900.0}
    loop.tick({"z": 21.5}, start_draw_w=1700.0, **stopped)
    assert "z" in loop.state.shed  # 1,900 W + 1,700 W would trip it again
    loop.tick({"z": 21.5}, **stopped)
    assert "z" not in loop.state.shed


# -- 6. a power limit is a pause ------------------------------------------------


@BOTH
def test_a_run_paused_by_the_power_limit_resumes_while_it_still_helps(mode):
    loop = one_room(mode, -0.3)
    loop.settings = replace(loop.settings, min_off_min=50.0)
    loop.tick({"z": c(mode, -0.3)}, p_demand=9000.0, shed_urgent=True)
    assert loop.offs("z") and "z" in loop.state.shed
    for _ in range(6):
        decision = loop.tick({"z": c(mode, -0.3)}, p_demand=200.0)
        if loop.state.zone("z").on:
            break
    assert decision.diag["why"]["z"] == "resume"
    assert loop.state.zone("z").on  # not only wanted: the head runs again


@BOTH
@pytest.mark.parametrize("short_k", [-0.4, 0.1])  # still short of its aim, or of its band
def test_a_pause_is_not_held_for_the_minimum_off_time(mode, short_k):
    """Field: a 90 s power limit became a 50 minute stop."""

    def off_minutes(limited):
        level = -0.7 - short_k
        loop = one_room(mode, level)
        loop.settings = replace(loop.settings, min_off_min=50.0)
        room = loop.state.zone("z")
        if limited:
            loop.tick({"z": c(mode, level)}, p_demand=9000.0, shed_urgent=True)
        else:
            room.since, room.setting = NOW, None
            loop.on["z"] = room.on = False
        stopped = room.since
        for _ in range(60):
            loop.tick({"z": c(mode, level)}, p_demand=200.0)
            if room.on:
                assert room.paused_ts is None  # a later stop is judged on its own
                return (room.since - stopped) / MINUTE
        return None

    assert off_minutes(True) == pytest.approx(5.0, abs=1.0)
    chosen = off_minutes(False)
    assert chosen is None or chosen >= 50.0


@BOTH
def test_a_paused_room_needs_the_headroom_when_it_starts_not_when_the_limit_cleared(mode):
    loop = one_room(mode, -0.8)
    room, reading = loop.state.zone("z"), {"z": c(mode, -0.8)}
    loop.tick(reading, p_demand=9000.0, shed_urgent=True)
    for _ in range(3):
        loop.tick(reading, p_demand=200.0)  # the oven's thermostat opens
    for _ in range(10):
        loop.tick(reading, p_demand=2900.0)  # and closes: under the limit, but no room to start
        assert not room.on
    loop.tick(reading, p_demand=200.0)
    assert room.on  # at once: it has rested


@BOTH
def test_every_start_needs_headroom_at_that_moment(mode):
    loop = off_room(mode, 0.3)  # never paused: an ordinary start
    loop.settings = settings(mode, contracted_kva=3.45)
    for _ in range(5):
        decision = loop.tick({"z": c(mode, -1.0)}, p_demand=2900.0)
        assert not loop.commands("z")
    assert decision.blocked["z"].guard == "power_limit"
    loop.tick({"z": c(mode, -1.0)}, p_demand=500.0)
    assert loop.state.zone("z").on


@BOTH
def test_two_rooms_cannot_both_start_into_the_same_headroom(mode):
    loop = two_rooms(mode, -1.0, -1.0, option={"contracted_kva": 3.45})
    loop.on["a"] = loop.state.zone("a").on = False
    loop.state.zone("a").since = NOW - 7200.0
    loop.state.zone("a").setting = loop.initial["a"] = loop.issued["a"] = None
    loop.tick({"a": c(mode, -1.0), "b": c(mode, -1.0)}, p_demand=1800.0)  # room for one
    assert [loop.state.zone(z).on for z in "ab"].count(True) == 1


def test_a_lost_meter_does_not_keep_the_house_cold():
    loop = off_room(MODE_HEAT, 0.3)
    loop.tick({"z": 21.5}, p_demand=None, p_grid=None)
    assert loop.state.zone("z").on


@BOTH
def test_repeated_pauses_still_respect_the_start_budget(mode):
    loop = one_room(mode, -0.8)
    room, starts = loop.state.zone("z"), 0
    for i in range(59):
        was = room.on
        over = i % 8 == 0  # an appliance that keeps cycling
        loop.tick({"z": c(mode, -0.8)}, p_demand=9000.0 if over else 200.0, shed_urgent=over)
        starts += bool(room.on and not was)
    assert 1 < starts <= plant.MAX_STARTS_PER_H


# -- 7. fewer heads, longer quiet ----------------------------------------------


@BOTH
def test_a_comfortable_room_is_never_recruited(mode):
    loop = two_rooms(mode, -1.0, -0.3)
    hold(loop, 60, a=c(mode, -1.0), b=c(mode, -0.3))
    assert loop.commands("b") == []


@BOTH
@pytest.mark.parametrize("occupied", [False, True, None])
def test_only_an_empty_room_runs_past_its_edge_to_save_a_restart(mode, occupied):
    loop = one_room(mode, 0.9, depth=2.0, occupied=occupied)
    loop.state.zone("z").cutoff = (mode, NOW - 60.0, 2.5)
    loop.state.quiet_h = [0.5, 0.6, 0.7]  # pauses here are short: a stop saves little
    decision = loop.tick({"z": c(mode, 0.9)})
    assert ("z" in decision.diag["want"]) and (
        decision.diag["want"]["z"] == ("demand" if occupied is False else "off")
    )


@BOTH
def test_the_empty_room_allowance_ends_at_its_limit_and_when_it_saves_nothing(mode):
    far = one_room(mode, 1.8, depth=2.0, occupied=False)  # band edge 0.7 + widened 1.5 at most
    far.settings = settings(mode, zone_presence_adaptation=False)
    far.state.zone("z").cutoff = (mode, NOW - 60.0, 2.5)
    far.state.quiet_h = [0.5, 0.6, 0.7]
    assert far.tick({"z": c(mode, 1.8)}).diag["want"]["z"] == "off"


# -- 8. fans share before a head starts ----------------------------------------


def sharing(mode, *, coil_c=None, fall=0.008, minutes=40, **kw) -> Loop:
    """``b`` is off and drifting out of its band while ``a`` runs."""
    loop = two_rooms(mode, -0.1, -0.1, occupied=True, coil_c=coil_c, **kw)
    for i in range(minutes):
        loop.tick({"a": c(mode, -0.1), "b": c(mode, -0.4 - fall * i)})
    return loop


def fans(loop, zid="b"):
    return [ts for ts, cmd in loop.commands(zid) if cmd.hvac_mode == MODE_FAN]


def test_a_hot_coil_warms_a_falling_room_before_it_leaves_its_band():
    loop = sharing(MODE_HEAT)
    assert fans(loop)
    first = fans(loop)[0]
    assert first - NOW < 40 * MINUTE  # still inside the band at that point
    assert not [cmd for _, cmd in loop.commands("b") if cmd.hvac_mode == MODE_HEAT]


def test_cooling_shares_only_through_a_coil_measured_colder_than_the_room():
    assert not fans(sharing(MODE_COOL))  # unknown coil: no claim
    assert not fans(sharing(MODE_COOL, coil_c=21.0))
    assert fans(sharing(MODE_COOL, coil_c=10.0))
    assert not fans(sharing(MODE_HEAT, coil_c=24.0))  # a lukewarm coil warms nothing


def barely_short(mode, short_k=0.1, served_k=0.0, minutes=30, **kw) -> Loop:
    loop = two_rooms(mode, served_k, -0.7 - short_k, occupied=True, coil_c=35.0, **kw)
    hold(loop, minutes, a=c(mode, served_k), b=c(mode, -0.7 - short_k))
    return loop


def head_starts(loop, zid="b"):
    return [ts for ts, cmd in loop.commands(zid) if cmd.hvac_mode == MODE_HEAT]


def test_a_barely_short_room_gets_the_fans_full_run_before_its_head():
    loop = barely_short(MODE_HEAT)
    assert fans(loop)[0] == NOW
    assert head_starts(loop)[0] - NOW == fan_sharing.FAN_MIN_RUN_S
    # It changed nothing: the next time the head does not wait for it.
    assert loop.state.zone("b").fan_backoff is not None


def test_the_fan_does_not_delay_a_clearly_short_room_or_a_handover():
    assert head_starts(barely_short(MODE_HEAT, short_k=0.5))[0] == NOW
    # ``a`` is about to reach its edge: waiting would stop and restart the compressor.
    assert head_starts(barely_short(MODE_HEAT, served_k=0.75, minutes=2))[0] == NOW


def test_no_fan_in_quiet_hours_or_for_an_empty_room():
    assert not fans(_quiet_sharing())
    empty = two_rooms(MODE_HEAT, -0.1, -0.1, occupied=False)
    for i in range(40):
        empty.tick({"a": 22.4, "b": 22.1 - 0.008 * i})
    assert not fans(empty)


def _quiet_sharing() -> Loop:
    loop = two_rooms(
        MODE_HEAT, -0.1, -0.1, occupied=True, option={"zone_night_noise": {"b": "quieter"}}
    )
    snapshot = loop.snapshot
    loop.snapshot = lambda **kw: replace(snapshot(**kw), local_hour=23.0)
    for i in range(40):
        loop.tick({"a": 22.4, "b": 22.1 - 0.008 * i})
    return loop


def test_a_fan_runs_its_minimum_then_must_show_a_measured_gain():
    loop = sharing(MODE_HEAT, minutes=30)
    started = loop.state.zone("b").fan_since
    assert started is not None
    # The room recovers at once: the nudge still runs its minimum.
    while loop.now < started + fan_sharing.FAN_MIN_RUN_S:
        loop.tick({"a": 22.4, "b": 22.5})
        assert loop.state.zone("b").fan_since == started
    # A room that keeps falling exactly as before gained nothing: end and back off.
    useless = sharing(MODE_HEAT, minutes=30)
    started = useless.state.zone("b").fan_since
    level, rate = useless.state.zone("b").fan_ref
    while useless.now <= started + fan_sharing.FAN_EFFECT_S + MINUTE:
        hours = (useless.now - started) / 3600.0
        useless.tick({"a": 22.4, "b": max(21.85, level + rate * hours)})
    room = useless.state.zone("b")
    assert room.fan_since is None or room.fan_backoff is None
