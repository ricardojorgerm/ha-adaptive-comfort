"""The owner's core truths, through the public tick or a simulated house.

1. Where a room sits in its band drives output.        5. Comfort is anywhere in the band.
2. The house runs on while it can, and cycles otherwise. 6. A power limit is a pause.
3. A run starts gently and steps up by room latency.   7. Fewer heads, longer quiet.
4. A gentle request is not a gentle start.             8. Fans share before heads start.
"""

from dataclasses import replace
from itertools import pairwise

import pytest

from custom_components.adaptive_comfort.core import fan_sharing, power, tracker
from custom_components.adaptive_comfort.core.types import (
    MODE_COOL,
    MODE_FAN,
    MODE_HEAT,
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
    loop.tick({"z": c(mode, -0.3)}, p_demand=9000.0, shed_urgent=True)
    assert loop.offs("z") and "z" in loop.state.shed
    loop.state.zone("z").since = NOW - 7200.0
    decision = loop.tick({"z": c(mode, -0.3)}, p_demand=200.0)
    assert decision.diag["why"]["z"] == "resume"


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
