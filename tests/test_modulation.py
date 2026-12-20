"""Signed-depth modulation: paced steps on room evidence, issued as decided.

Reported field repros (heat, target 22.5 ±0.7 K, blend 0, untrusted
forecast, Prefer continuous, one running head) and their cooling mirrors,
gentle starts, equilibrium, crossings through zero, thermostat dropout,
and the guards that must still win.
"""

from __future__ import annotations

from dataclasses import replace
from itertools import pairwise

import pytest

from custom_components.adaptive_comfort.core import (
    controller,
    head_depth,
    modulation,
    power,
    tick_context,
)
from custom_components.adaptive_comfort.core.head_depth import HeadDepth
from custom_components.adaptive_comfort.core.types import (
    MODE_COOL,
    MODE_HEAT,
    MODE_OFF,
    PRESET_MANUAL,
    ControllerState,
    HeadSetting,
    ModeInputs,
)
from tests.modulation_support import MINUTE, NOW, Loop, held_state, settings, zone

WAIT = modulation.RESPONSE_WAIT_DEFAULT_S
RESIDUAL_1K = dict(
    park_residuals=True,
    park_margin_bins={"1.0": [150.0, 0.8, 12.0]},
    park_residual_max_margin_k=1.0,
    park_residual_edge_k=1.0,
    park_extraction_w=150.0,
    standing_load_w=100.0,
)


def heat_anchor(depth: float = 1.0, **zone_kw) -> Loop:
    loop = Loop(
        settings(MODE_HEAT),
        held_state("z", depth, MODE_HEAT),
        {"z": zone("z", 22.3, MODE_HEAT, **zone_kw)},
    )
    return loop


def cool_anchor(depth: float = 1.0, **zone_kw) -> Loop:
    return Loop(
        settings(MODE_COOL),
        held_state("z", depth, MODE_COOL),
        {"z": zone("z", 22.7, MODE_COOL, **zone_kw)},
    )


def assert_paced(changes: list[tuple[float, float]], first_ok_from: float = 0.0) -> None:
    """One 0.5 K step at a time, at least a response wait apart."""
    for (t0, d0), (t1, d1) in pairwise(changes):
        assert abs(d1 - d0) == pytest.approx(0.5), changes
        assert t1 - t0 >= WAIT - 1e-6, changes


# -- reported repros ------------------------------------------------------------


def test_repro1_rising_room_does_not_ratchet_hold_to_three_kelvin():
    """21.98→22.42 one per minute used to drive +1 → +3 K in four minutes."""
    loop = heat_anchor()
    loop.seed("z", [21.9] * 15, start=NOW - 15 * MINUTE)
    for value in (21.98, 22.09, 22.20, 22.31, 22.42):
        loop.tick({"z": value})
    depths = [d for _ts, d in loop.depth_changes("z")]
    assert all(d <= 1.5 for d in depths)
    assert len(depths) <= 1
    assert loop.depth("z") <= 1.5
    assert loop.offs("z") == []


def test_repro2_marginal_breach_steps_progressively_and_is_issued():
    """21.84…21.76 around lo=21.8 used to jump +1 → -0.5 internally before any send."""
    loop = heat_anchor()
    loop.seed("z", [22.0 - 0.015 * i for i in range(10)], start=NOW - 10 * MINUTE)
    seen = []
    pending = []
    for value in (21.84, 21.79, 21.78, 21.77, 21.76):
        decision = loop.tick({"z": value})
        seen.append(loop.depth("z"))
        pending.append(decision.diag["breach_pending"].get("z"))
        # check_issued (inside tick) already proves state == last command.
    assert min(seen) >= 0.5, seen
    for before, after in zip([1.0, *seen], seen, strict=False):
        assert before - after <= 0.5 + 1e-9
    assert "below" in pending  # held at the edge while unconfirmed
    # A few more fresh reports confirm it; then one paced, issued step.
    for value in (21.75, 21.74, 21.73):
        loop.tick({"z": value})
        seen.append(loop.depth("z"))
    assert seen[-1] == 0.5, seen
    assert loop.offs("z") == []


def test_repro3_falling_room_never_switches_the_lone_anchor_off():
    """22.30, 22.19, 22.08 with a known +1 residual bin used to go +1, +0.5, Off."""
    loop = heat_anchor(**RESIDUAL_1K)
    loop.seed("z", [22.4] * 15, start=NOW - 15 * MINUTE)
    for value in (22.30, 22.19, 22.08):
        loop.tick({"z": value})
    assert loop.offs("z") == []
    assert loop.depth("z") >= 0.5
    assert loop.state.anchor_zone == "z"
    assert loop.state.zone("z").parked_since is not None


def _drive(loop: Loop, start: float, rate_k_h: float, minutes: int) -> float:
    value = start
    for _ in range(minutes):
        value += rate_k_h / 60.0
        loop.tick({"z": round(value, 2)})
    return value


@pytest.mark.parametrize("mapped", [False, True])
def test_extra_heat_step_is_paced_capped_and_reversible(mapped):
    kw = dict(park_residual_max_margin_k=3.0, park_residuals=True) if mapped else {}
    loop = heat_anchor(depth=3.0, **kw)
    loop.seed("z", [22.55 + 0.02 * i for i in range(12)], start=NOW - 12 * MINUTE)
    loop.state.zone("z").depth_changed_ts = NOW - WAIT + MINUTE
    loop.tick({"z": 22.79})
    assert loop.depth("z") == 3.0
    value = _drive(loop, 22.79, 1.2, 12)
    assert [d for _, d in loop.depth_changes("z")] == [3.5]
    assert loop.state.zone("z").park_preferred == 3.0
    restored = ControllerState.from_dict(loop.state.to_dict())
    assert restored.zone("z").head_depth_k == restored.zone("z").park_margin == 3.5
    _drive(loop, value, -1.8, 24)
    changes = loop.depth_changes("z")
    assert [d for _, d in changes][:2] == [3.5, 3.0]
    assert_paced(changes)
    assert not loop.offs("z")


@pytest.mark.parametrize("depth", [2.0, 3.0, 3.5])
def test_stable_heating_does_not_probe_extra_depth(depth):
    loop = heat_anchor(depth=depth)
    loop.seed("z", [22.7] * 12, start=NOW - 12 * MINUTE)
    for i in range(30):
        loop.tick({"z": 23.7 if i == 7 else 22.7})
    assert not loop.depth_changes("z")
    assert loop.depth("z") == depth


@pytest.mark.parametrize(
    "kw",
    [
        {"park_fan_type_min_margin_k": 3.5},
        {"park_margin_bins": {"3.5": [0.0, 0.0, 12.0]}},
        {"park_current_is_fan_type": True},
        {"park_residual_max_margin_k": 2.5},
    ],
)
def test_heating_does_not_extend_past_an_ineffective_hold(kw):
    loop = heat_anchor(depth=3.0, **kw)
    loop.seed("z", [22.55 + 0.02 * i for i in range(12)], start=NOW - 12 * MINUTE)
    loop.tick({"z": 22.79})
    assert loop.depth("z") == 3.0


def test_solo_idle_heating_does_not_step_deeper_on_lingering_warmth():
    loop = heat_anchor(depth=3.0)
    loop.seed("z", [22.55 + 0.02 * i for i in range(12)], start=NOW - 12 * MINUTE)
    loop.tick({"z": 22.79}, electrical=_quiet(loop.now))
    assert loop.depth("z") == 3.0


def test_helper_can_ease_one_extra_step_only_on_excess_warming():
    loop = heat_anchor(depth=3.0)
    loop.seed("z", [22.55 + 0.02 * i for i in range(12)], start=NOW - 12 * MINUTE)
    loop.report("z", 22.79)
    room = loop.snapshot().zones[0]
    args = (loop.state, room, 21.8, 23.2, MODE_HEAT, NOW)
    assert modulation._helper_walk_depth(*args, adapt=False) == 3.0
    assert modulation._helper_walk_depth(*args) == 3.5
    assert modulation._helper_walk_depth(*args, max_depth_k=0.5) == 0.5


def test_excess_cooling_still_stops_at_three():
    loop = cool_anchor(depth=3.0)
    loop.seed("z", [22.45 - 0.02 * i for i in range(12)], start=NOW - 12 * MINUTE)
    loop.tick({"z": 22.21})
    assert loop.depth("z") == 3.0


def test_anchor_eases_through_zero_into_gentle_chase_and_back_heat():
    loop = heat_anchor(**RESIDUAL_1K)
    loop.seed("z", [22.9] * 15, start=NOW - 15 * MINUTE)
    value = _drive(loop, 22.9, -1.2, 40)  # load slowly beats the hold
    down = loop.depth_changes("z")
    assert [d for _t, d in down][-3:] == [0.5, 0.0, -0.5], down
    assert_paced(down)
    assert loop.offs("z") == []
    assert loop.state.zone("z").on is True
    # Load eases off: the same head climbs back through zero, still loaded.
    _drive(loop, value, +1.2, 40)
    changes = loop.depth_changes("z")
    ups = [d for _t, d in changes[len(down) :]]
    assert ups[:2] == [0.0, 0.5], changes
    assert_paced(changes)
    assert loop.offs("z") == []
    assert loop.state.anchor_zone == "z"


def test_anchor_eases_through_zero_and_back_cool_mirror():
    loop = cool_anchor(**RESIDUAL_1K)
    loop.seed("z", [22.1] * 15, start=NOW - 15 * MINUTE)
    value = _drive(loop, 22.1, +1.2, 40)
    down = loop.depth_changes("z")
    assert [d for _t, d in down][-3:] == [0.5, 0.0, -0.5], down
    assert_paced(down)
    _drive(loop, value, -1.2, 40)
    changes = loop.depth_changes("z")
    assert [d for _t, d in changes[len(down) :]][:2] == [0.0, 0.5], changes
    assert loop.offs("z") == []


@pytest.mark.parametrize("mode", [MODE_HEAT, MODE_COOL])
def test_repeated_zero_crossings_with_sparse_delayed_reports(mode):
    """Load swings twice each way; the sensor reports every 3 min, 2 min late.

    Every change is a single paced, issued 0.5 K step; the head crosses zero
    both ways repeatedly without an Off, and the anchor is never cleared.
    """
    loop = heat_anchor(**RESIDUAL_1K) if mode == MODE_HEAT else cool_anchor(**RESIDUAL_1K)
    need = -1.0 if mode == MODE_HEAT else 1.0  # direction the load pushes the room
    start = 22.9 if mode == MODE_HEAT else 22.1
    loop.seed("z", [start] * 6, start=NOW - 18 * MINUTE, period=3 * MINUTE)
    true = start
    history: list[tuple[float, float]] = []
    for leg in range(4):
        rate = need * 1.2 if leg % 2 == 0 else -need * 1.2
        for _ in range(40):
            true += rate / 60.0
            history.append((loop.now, round(true, 2)))
            minute = int((loop.now - NOW) // MINUTE)
            if minute % 3 == 0 and len(history) > 2:
                ts, value = history[-3]  # two minutes old when it arrives
                loop.report("z", value, ts=ts)
            loop.tick()
    changes = loop.depth_changes("z")
    assert_paced(changes)
    signs = [(-1 if d < 0 else (0 if d == 0 else 1)) for _t, d in changes]
    crossings = sum(1 for a, b in pairwise(signs) if a != b)
    assert crossings >= 4, changes
    assert loop.offs("z") == []
    assert loop.state.anchor_zone == "z"


@pytest.mark.parametrize("mode", [MODE_HEAT, MODE_COOL])
def test_learned_hold_is_only_an_estimate_sparse_history(mode):
    """No bins at all: a +1 K initial estimate eases on credible shortfall."""
    loop = heat_anchor() if mode == MODE_HEAT else cool_anchor()
    sign = -1.0 if mode == MODE_HEAT else 1.0
    start = 22.6 if mode == MODE_HEAT else 22.4
    loop.seed("z", [start] * 15, start=NOW - 15 * MINUTE)
    _drive(loop, start, sign * 0.9, 25)
    changes = loop.depth_changes("z")
    assert changes and changes[0][1] == 0.5
    assert_paced(changes)


@pytest.mark.parametrize("mode", [MODE_HEAT, MODE_COOL])
def test_excessive_output_deepens_hold_paced(mode):
    loop = heat_anchor(depth=0.5) if mode == MODE_HEAT else cool_anchor(depth=0.5)
    sign = 1.0 if mode == MODE_HEAT else -1.0  # moving toward the far edge
    loop.seed("z", [22.5] * 15, start=NOW - 15 * MINUTE)
    _drive(loop, 22.5, sign * 1.0, 30)
    changes = loop.depth_changes("z")
    assert changes and changes[0][1] == 1.0
    assert_paced(changes)
    assert all(d <= 2.0 for _t, d in changes)


@pytest.mark.parametrize("mode", [MODE_HEAT, MODE_COOL])
def test_equilibrium_with_jitter_holds_steady(mode):
    loop = heat_anchor() if mode == MODE_HEAT else cool_anchor()
    loop.seed("z", [22.5, 22.6] * 8, start=NOW - 16 * MINUTE)
    for i in range(90):
        loop.tick({"z": 22.5 + (0.1 if i % 2 else 0.0) + (0.1 if i % 7 == 0 else 0.0)})
    assert loop.depth_changes("z") == []
    assert loop.offs("z") == []


# -- demand starts and recovery --------------------------------------------------


def demand_loop(mode: str, temp: float) -> Loop:
    st = ControllerState()
    st.mode = mode
    st.mode_since = NOW - 86400.0
    st.zone("z").on = False
    st.zone("z").since = NOW - 7200.0
    return Loop(settings(mode, prefer_continuous=False), st, {"z": zone("z", temp, mode, on=False)})


@pytest.mark.parametrize(
    ("mode", "temp", "sign"), [(MODE_COOL, 24.6, 1.0), (MODE_HEAT, 20.4, -1.0)]
)
def test_gentle_start_holds_while_recovering(mode, temp, sign):
    """Old: delta went 0.5 → 1.0 on the first tick and stuck there. Now: -0.5 holds."""
    loop = demand_loop(mode, temp)
    loop.seed("z", [temp] * 10, start=NOW - 10 * MINUTE)
    loop.tick({"z": temp})
    first = loop.commands("z")[0][1]
    assert first.hvac_mode == mode and first.head_depth_k == -0.5 and first.track_delta == 0.5
    _drive(loop, temp, -sign * 3.0, 25)  # recovering well, still out of band
    assert [d for _t, d in loop.depth_changes("z")] == [-0.5]
    assert loop.state.zone("z").track_delta == 0.5
    assert loop.log[-1][1].diag["modulation"]["z"]["reason"] == "recovering"


@pytest.mark.parametrize(("mode", "temp"), [(MODE_COOL, 23.6), (MODE_HEAT, 21.4)])
def test_stalled_recovery_steps_up_one_step_per_wait(mode, temp):
    loop = demand_loop(mode, temp)
    loop.seed("z", [temp] * 10, start=NOW - 10 * MINUTE)
    for _ in range(40):
        loop.tick({"z": temp})
    changes = loop.depth_changes("z")
    assert changes[0][1] == -0.5
    assert len(changes) >= 2 and changes[1][1] == -1.0
    assert_paced(changes)


def test_start_aligns_with_planner_start_action():
    loop = demand_loop(MODE_COOL, 23.6)
    loop.state.zone("z").track_delta = 2.0  # leftover from an earlier run
    loop.seed("z", [23.6] * 10, start=NOW - 10 * MINUTE)
    loop.tick({"z": 23.6})
    assert loop.commands("z")[0][1].head_depth_k == -0.5
    assert HeadDepth(loop.state, "z").chase_floor == -0.5


def test_held_head_wanted_again_continues_from_its_depth():
    """A confirmed breach ends the kept-loaded session but not the depth."""
    loop = heat_anchor()
    loop.seed("z", [21.6] * 10, start=NOW - 10 * MINUTE)
    decision = loop.tick({"z": 21.6})
    assert "hold_to_demand" in decision.diag
    assert loop.state.zone("z").parked_since is None
    assert loop.depth("z") == 0.5  # one paced step from +1, issued


def test_same_sample_callback_never_steps():
    loop = heat_anchor()
    loop.seed("z", [22.9 - 0.02 * i for i in range(20)], start=NOW - 20 * MINUTE)
    decision = loop.tick({"z": 22.5}, adapt=False)
    assert loop.depth("z") == 1.0
    assert not decision.commands


# -- thermostat dropout near zero --------------------------------------------------


def _quiet(now: float) -> power.ElectricalEvidence:
    return power.ElectricalEvidence(
        now, p_ac_w=40.0, compressing=False, settled_above=False, load_w=340.0
    )


JITTER = (0.12, -0.1, 0.0, -0.12, 0.1)


def _dropout_loop(*, sibling: bool) -> Loop:
    """Heat hold at zero, last changed 10 min ago (one response wait has passed)."""
    zones = {"z": zone("z", 22.15, MODE_HEAT)}
    if sibling:
        zones["s"] = zone("s", 22.0, MODE_HEAT)
    loop = Loop(settings(MODE_HEAT), held_state("z", 0.0, MODE_HEAT), zones)
    if sibling:
        loop.state.zone("s").on = True
        loop.state.zone("s").since = NOW - 7200.0
        loop.seed("s", [22.0] * 15, start=NOW - 15 * MINUTE)
    loop.state.zone("z").depth_changed_ts = NOW - 10 * MINUTE
    loop.seed("z", [22.15] * 15, start=NOW - 15 * MINUTE)
    return loop


def _dropout_drift(loop: Loop, minutes: int, *, compressing: bool = False) -> None:
    """Noisy slow heat-loss drift of ~0.35 K/h on ``z`` (a sibling stays put)."""
    value = 22.15
    for i in range(minutes):
        value -= 0.35 / 60.0
        temps = {"z": round(value + JITTER[i % len(JITTER)], 2)}
        if "s" in loop.templates:
            temps["s"] = 22.0
        electrical = (
            power.ElectricalEvidence(
                loop.now, p_ac_w=600.0, compressing=True, settled_above=True, load_w=900.0
            )
            if compressing
            else _quiet(loop.now)
        )
        loop.tick(temps, electrical=electrical)


def _first_change_min(loop: Loop) -> float:
    changes = loop.depth_changes("z")
    assert [d for _t, d in changes] == [-0.5], changes
    return (changes[0][0] - NOW) / MINUTE


def test_solo_head_thermostat_dropout_recovers_toward_gentle_chase():
    """At zero hold the unit's own thermostat stops calling (no controller Off).
    Settled no-compression on a solo plant makes a need-ward point trend
    credible: ease one step after one wait, no Off/On, no oscillating retries."""
    loop = _dropout_loop(sibling=False)
    _dropout_drift(loop, 25)
    assert _first_change_min(loop) < 12
    assert loop.offs("z") == []
    reasons = [e["reason"] for _t, d in loop.log if (e := d.diag["modulation"].get("z"))]
    assert "no_delivery" in reasons
    # Output returns: the gentle chase is kept (no hunting back across zero).
    value = 22.0
    for _ in range(10):
        value += 0.6 / 60.0
        loop.tick({"z": round(value, 2)})
    assert [d for _t, d in loop.depth_changes("z")] == [-0.5]
    assert loop.offs("z") == []


@pytest.mark.parametrize("compressing", [False, True])
def test_shared_dropout_needs_room_evidence_not_sibling_power(compressing):
    """With a sibling on the plant the electrical side proves nothing about this
    head (either way): only the room trend counts, so the same noisy drift
    acts later, on the bounded persistent path, identically with or without
    the sibling compressing."""
    solo = _dropout_loop(sibling=False)
    _dropout_drift(solo, 25)
    shared = _dropout_loop(sibling=True)
    _dropout_drift(shared, 25, compressing=compressing)
    assert _first_change_min(shared) > _first_change_min(solo)
    assert _first_change_min(shared) <= 16  # persistent drift is not starved
    assert shared.offs("z") == []


def test_brief_dip_is_not_chased():
    loop = heat_anchor(depth=0.0)
    loop.seed("z", [22.4] * 15, start=NOW - 15 * MINUTE)
    for i in range(20):
        loop.tick({"z": 21.3 if i == 5 else 22.4}, electrical=_quiet(loop.now))
    assert loop.depth_changes("z") == []


# -- evidence-protected decisions --------------------------------------------------


def cool_idle_loop(temp: float = 22.6) -> Loop:
    st = ControllerState()
    st.mode = MODE_COOL
    st.mode_since = NOW - 86400.0
    st.zone("z").on = False
    st.zone("z").since = NOW - 7200.0
    loop = Loop(
        settings(MODE_COOL, prefer_continuous=False),
        st,
        {"z": zone("z", temp, MODE_COOL, on=False)},
    )
    loop.seed("z", [temp] * 15, start=NOW - 15 * MINUTE)
    return loop


def test_isolated_one_kelvin_spike_does_not_start():
    loop = cool_idle_loop()
    for i in range(10):
        loop.tick({"z": 23.6 if i == 3 else 22.6})
    assert loop.commands("z") == []
    assert loop.evidence["z"].rejected == 1


def test_sustained_large_step_starts_on_the_second_report():
    loop = cool_idle_loop()
    loop.tick({"z": 23.9})
    assert loop.commands("z") == []
    loop.tick({"z": 23.95})
    assert loop.commands("z")[0][1].hvac_mode == MODE_COOL


def test_marginal_breach_waits_for_several_fresh_reports():
    loop = cool_idle_loop(23.1)
    started = first_past = None
    for i in range(12):
        value = round(23.1 + 0.03 * (i + 1), 2)
        loop.tick({"z": value})
        if first_past is None and value > 23.2:
            first_past = i
        if loop.commands("z") and started is None:
            started = i
    assert first_past is not None and started is not None
    assert 3 <= started - first_past <= 5  # several fresh reports over ~3-5 min


def test_jitter_across_the_edge_does_not_start():
    loop = cool_idle_loop(23.1)
    for i in range(20):
        loop.tick({"z": 23.25 if i % 2 else 23.15})
    assert loop.commands("z") == []


def test_slow_sensor_is_not_starved():
    """A report-on-change sensor goes quiet after one step past the edge."""
    loop = cool_idle_loop(23.1)
    loop.tick({"z": 23.3})
    for _ in range(6):
        loop.tick()  # no new report: the value stands
    assert loop.commands("z"), "a standing breach on a slow sensor must act within ~5 min"


def test_duplicate_polling_adds_no_evidence():
    loop = cool_idle_loop()
    loop.tick({"z": 22.8})
    for _ in range(3):
        loop.report("z", 22.8, ts=NOW)  # the same report polled again
    assert len(loop.evidence["z"].view().reports) == 16


def test_missing_source_keeps_history_and_recovers():
    loop = cool_idle_loop()
    loop.tick({"z": None})
    loop.tick({"z": None})
    view_before = loop.evidence["z"]._histories["external"].accepted
    assert len(view_before) == 15
    for _ in range(5):
        loop.tick({"z": 23.3})
    assert loop.commands("z")


# -- guards still win ---------------------------------------------------------------


def test_manual_issues_nothing_even_when_a_step_is_due():
    loop = heat_anchor()
    loop.settings.preset = PRESET_MANUAL
    loop.seed("z", [22.9 - 0.03 * i for i in range(20)], start=NOW - 20 * MINUTE)
    decision = loop.tick({"z": 22.3})
    assert decision.commands == []


def test_hub_off_stops_regardless_of_pending_confirmation():
    loop = heat_anchor()
    loop.settings.hvac_mode = MODE_OFF
    loop.seed("z", [22.4] * 10, start=NOW - 10 * MINUTE)
    decision = loop.tick({"z": 21.75})
    assert [c.hvac_mode for c in decision.commands] == [MODE_OFF]


def test_min_on_runout_holds_without_unissued_changes():
    loop = demand_loop(MODE_COOL, 23.6)
    loop.seed("z", [23.6] * 10, start=NOW - 10 * MINUTE)
    loop.tick({"z": 23.6})
    # Room satisfied a few minutes later while min-on still forbids off.
    for _ in range(5):
        loop.tick({"z": 22.4})
    assert loop.offs("z") == []
    assert loop.state.zone("z").parked_since is not None  # run-out hold, issued


def test_shed_releases_a_held_head():
    loop = heat_anchor()
    loop.seed("z", [22.4] * 10, start=NOW - 10 * MINUTE)
    loop.state.shed["z"] = NOW - 10.0
    loop.state.last_shed_action = NOW - 10.0
    decision = loop.tick({"z": 22.4})
    assert any(c.hvac_mode == MODE_OFF for c in decision.commands)


@pytest.mark.parametrize(("mode", "sign"), [(MODE_COOL, 1), (MODE_HEAT, -1)])
def test_predictive_start_uses_response_lead_and_requires_trust(mode, sign):

    # Crossing after 10 minutes. A 2 min delay plus 4 min observation
    # doesn't need to start yet, but an 8 min delay plus 4 min does.
    temp = 22.5 + sign * 0.6
    path = (temp, temp + sign * 0.6)
    for delay, trusted, starts in [(120, True, False), (480, True, True), (480, False, False)]:
        loop = demand_loop(mode, temp)
        loop.seed("z", [temp] * 10, start=NOW - 10 * MINUTE)
        snap = loop.snapshot(mode_inputs={mode: ModeInputs(response_delay_s={"z": delay})})
        snap.zones[0] = replace(snap.zones[0], free_float=path, free_float_trusted=trusted)
        decision = controller.tick(snap, loop.state)
        assert bool(decision.commands) == starts
        if starts:
            assert decision.commands[0].head_depth_k == -0.5


@pytest.mark.parametrize(("mode", "temp"), [(MODE_COOL, 23.6), (MODE_HEAT, 21.4)])
def test_no_depth_ratchet_from_one_standing_report(mode, temp):
    loop = demand_loop(mode, temp)
    loop.seed("z", [temp] * 10, start=NOW - 10 * MINUTE)
    loop.tick({"z": temp})
    for _ in range(30):
        loop.tick()
    assert loop.depth("z") == -0.5
    for _ in range(10):
        loop.tick({"z": temp})
    assert loop.depth("z") < -0.5


@pytest.mark.parametrize("depth", [-0.5, 0.0, 0.5])
def test_satisfied_anchor_preserves_live_equilibrium_and_response_clock(depth):
    loop = heat_anchor(depth)
    for room in loop.state.zones.values():
        room.parked_since = None
    changed = loop.state.zone("z").depth_changed_ts
    loop.seed("z", [22.1] * 10, start=NOW - 10 * MINUTE)
    for _ in range(15):
        loop.tick({"z": 22.1})
    assert loop.state.zone("z").parked_since is not None
    assert loop.state.zone("z").depth_changed_ts == changed
    assert loop.depth("z") == depth
    assert not loop.offs("z")


def test_suspect_cannot_start_via_forecast():

    loop = cool_idle_loop()
    loop.report("z", 23.6)
    snap = loop.snapshot()
    snap.zones[0] = replace(snap.zones[0], free_float_trusted=True, free_float=(23.6, 24.0))
    assert not controller.tick(snap, loop.state).commands


def test_wet_fan_type_hold_eases_to_neutral_without_dropping_the_anchor():
    loop = cool_anchor(0.5, park_current_is_fan_type=True)
    loop.seed("z", [22.7] * 10, start=NOW - 10 * MINUTE)
    loop.state.zone("z").last_cool = NOW - MINUTE
    loop.tick({"z": 22.7}, adapt=False)
    assert loop.depth("z") == 0.5
    decision = loop.tick({"z": 22.7})
    assert [cmd.head_depth_k for cmd in decision.commands] == [0.0]
    assert loop.offs("z") == []
    assert loop.state.anchor_zone == "z"


# -- seek lower: a steady hold probes for less output ---------------------------------


def _running(now: float, watts: float = 700.0) -> power.ElectricalEvidence:
    return power.ElectricalEvidence(
        now, p_ac_w=watts, compressing=True, settled_above=True, load_w=watts + 300.0
    )


def _head(achieved: float | None):
    from custom_components.adaptive_comfort.core.types import HeadObservation

    return HeadObservation(
        "climate.z", True, MODE_HEAT, "heating", NOW, NOW - 7200.0, achieved_depth_k=achieved
    )


def _steady(loop: Loop, minutes: int, temp: float = 22.6, watts: float | None = 700.0) -> None:
    for i in range(minutes):
        ev = _quiet(loop.now) if watts is None else _running(loop.now, watts)
        loop.tick({"z": round(temp + JITTER[i % len(JITTER)] / 4, 2)}, electrical=ev)


def _seek_loop(depth: float = 1.0, temp: float = 22.6, **kw) -> Loop:
    kw.setdefault("heads", (_head(None),))  # a reporting head; no achieved depth yet
    loop = heat_anchor(depth=depth, **kw)
    loop.seed("z", [temp] * 15, start=NOW - 15 * MINUTE)
    return loop


def test_steady_hold_seeks_lower_output_slowly():
    """Steady is not minimal: with the compressor running, give up half a step at a time."""
    loop = _seek_loop()
    _steady(loop, 150)
    changes = loop.depth_changes("z")
    assert [d for _, d in changes][:3] == [1.5, 2.0, 2.5]
    for (t0, _), (t1, _) in pairwise(changes):
        assert t1 - t0 >= modulation.PERSISTENT_WAITS * WAIT - 1e-6
    assert not loop.offs("z")


def test_seek_follows_the_heads_reading_past_the_depth_range():
    """Output fell and the head's reading with it: shift the frozen setpoint, keep depth."""
    loop = _seek_loop(depth=2.0, heads=(_head(1.0),))
    _steady(loop, 100)
    trims = [c.hold_offset_k - c.head_depth_k for _, c in loop.commands("z")]
    assert trims[:2] == [0.5, 1.0]
    assert loop.depth("z") == 2.0 and not loop.depth_changes("z")


def test_seek_rests_at_the_minimum_draw_and_near_the_need_edge():
    at_floor = _seek_loop()
    at_floor.settings = replace(at_floor.settings, min_heat_draw_w=250.0)
    _steady(at_floor, 90, watts=265.0)
    assert not at_floor.commands("z")
    near_edge = _seek_loop(temp=22.0)  # band floor 21.8: no headroom to give output away
    _steady(near_edge, 90, temp=22.0)
    assert not near_edge.depth_changes("z")
    unproven = _seek_loop()  # no electrical evidence: never probe blind
    for _ in range(90):
        unproven.tick({"z": 22.6})
    assert not unproven.depth_changes("z")


def test_a_probe_that_stops_the_compressor_is_undone_at_once_and_rests():
    loop = _seek_loop()
    while not loop.depth_changes("z"):
        _steady(loop, 1)
    assert loop.depth("z") == 1.5
    _steady(loop, 2, watts=None)  # alone on the plant and it went quiet
    assert loop.depth("z") == 1.0
    _steady(loop, 120)  # running again: no new probe inside the backoff
    assert loop.depth("z") == 1.0
    assert not loop.offs("z")


def test_a_probe_never_starts_on_a_response_clock_inherited_from_before_the_hold():
    """The hold's last change was an hour ago: the probe still waits its own span."""
    loop = _seek_loop()
    start = loop.now
    while not loop.depth_changes("z"):
        _steady(loop, 1)
    first = loop.depth_changes("z")[0][0]
    assert first - start >= modulation.PERSISTENT_WAITS * WAIT - MINUTE


def test_a_lost_mirror_prevents_probing():
    from custom_components.adaptive_comfort.core.types import HeadObservation

    lost = HeadObservation("climate.z2", False, MODE_HEAT, None, NOW, NOW - 7200.0)
    loop = _seek_loop(heads=(_head(None), lost))
    _steady(loop, 150)
    assert not loop.depth_changes("z")
    assert all(c.hold_offset_k is None for _, c in loop.commands("z"))


def test_an_undone_follow_probe_restores_exactly_the_trim_it_changed():
    loop = _seek_loop(depth=2.0, heads=(_head(1.0),))
    while not loop.commands("z"):
        _steady(loop, 1)
    assert loop.state.zone("z").setting.trim_k == 0.5
    _steady(loop, 2, watts=None)
    assert loop.state.zone("z").setting.trim_k == 0.0
    assert loop.depth("z") == 2.0  # a trim-only probe never moves the depth back
    assert loop.state.zone("z").seek is None


@pytest.mark.parametrize("change", ["off", "manual"])
def test_hub_off_or_manual_cancels_a_pending_probe(change):
    loop = _seek_loop()
    while not loop.depth_changes("z"):
        _steady(loop, 1)
    assert loop.state.zone("z").seek is not None
    if change == "off":
        loop.settings = replace(loop.settings, hvac_mode=MODE_OFF)
    else:
        loop.settings = replace(loop.settings, preset=PRESET_MANUAL)
    _steady(loop, 1)
    assert loop.state.zone("z").seek is None


def test_a_hold_that_inherits_a_deep_chase_eases_toward_its_floor_at_the_response_pace():
    loop = heat_anchor(depth=-2.5, heads=(_head(None),))
    loop.seed("z", [22.6] * 15, start=NOW - 15 * MINUTE)
    _steady(loop, 60)
    changes = loop.depth_changes("z")
    assert changes and changes[0][1] == -2.0
    for (t0, d0), (t1, d1) in pairwise(changes):
        assert d1 - d0 == pytest.approx(0.5)
        assert t1 - t0 >= WAIT - 1e-6
    assert loop.depth("z") >= -head_depth.TRACK_DELTA_MIN_K - 1e-9


@pytest.mark.parametrize("failed", [False, True])
def test_a_hold_is_re_requested_on_spacing_only_after_a_failed_send(failed):
    head = replace(_head(None), delivery_failed=failed)
    loop = heat_anchor(depth=1.0, heads=(head,))
    loop.seed("z", [22.6] * 15, start=NOW - 15 * MINUTE)
    loop.state.zone("z").seek_backoff_ts = NOW  # keep the probe out of this test
    _steady(loop, 10)
    sent = loop.commands("z")
    assert bool(sent) is failed
    if failed:
        assert all(c.head_depth_k == 1.0 for _, c in sent)
        for (t0, _), (t1, _) in pairwise(sent):
            assert t1 - t0 >= tick_context.COMMAND_SPACING_S - 1e-6


def test_failed_hold_retries_slow_down_but_never_stop():
    def sends(attempts: int) -> list[float]:
        head = replace(_head(None), delivery_failed=True, delivery_attempts=attempts)
        loop = heat_anchor(depth=1.0, heads=(head,))
        loop.seed("z", [22.6] * 15, start=NOW - 15 * MINUTE)
        loop.state.zone("z").seek_backoff_ts = NOW
        _steady(loop, 75)
        return [t for t, _ in loop.commands("z")]

    counts = [len(sends(n)) for n in (1, 2, 3, 50)]
    assert counts[0] > counts[1] > counts[2] > counts[3] >= 2
    deaf = sends(50)
    assert all(b - a <= tick_context.HOLD_RETRY_MAX_S + MINUTE for a, b in pairwise(deaf))


def test_undo_never_jumps_past_a_later_ordinary_step():
    loop = _seek_loop()
    while not loop.depth_changes("z"):
        _steady(loop, 1)
    assert loop.state.zone("z").seek.before == HeadSetting(1.0)
    HeadDepth(loop.state, "z").sync(2.0)  # an ordinary step deepened the hold
    loop.issued["z"] = 2.0
    loop.state.zone("z").depth_changed_ts = loop.now
    _steady(loop, 1, watts=None)
    assert loop.depth("z") == 2.0
    assert loop.state.zone("z").seek is None


def test_hold_to_demand_ends_the_probe_but_keeps_the_issued_shift():
    loop = _seek_loop(depth=2.0, heads=(_head(1.0),))
    while not loop.commands("z"):
        _steady(loop, 1)
    assert loop.state.zone("z").setting.trim_k == 0.5
    for _ in range(30):  # the room falls out of the band: the hold becomes demand
        loop.tick({"z": 21.2}, electrical=_running(loop.now))
        if loop.state.zone("z").parked_since is None:
            break
    assert loop.state.zone("z").parked_since is None
    assert loop.state.zone("z").seek is None
    assert loop.state.zone("z").seek_hold_ts is None
    if (loop.depth("z") or 0.0) > 0.0:
        assert loop.state.zone("z").setting.trim_k == 0.5


def test_no_probe_while_a_send_is_failing():
    loop = _seek_loop(heads=(replace(_head(None), delivery_failed=True, delivery_attempts=1),))
    _steady(loop, 150)
    assert not loop.depth_changes("z")


def test_the_gap_that_stopped_the_compressor_is_not_tried_again_the_same_day():
    loop = _seek_loop(depth=1.0, heads=(_head(0.8),))
    while not loop.depth_changes("z"):
        _steady(loop, 1)
    _steady(loop, 2, watts=None)
    assert loop.depth("z") == 1.0
    mode, _, gap = loop.state.zone("z").seek_cutoff
    assert mode == MODE_HEAT and gap == pytest.approx(1.3)
    before = len(loop.depth_changes("z"))
    _steady(loop, 8 * 60)  # well past the rest; the head still reads as close
    assert len(loop.depth_changes("z")) == before
    # The head has moved well clear of its cutoff: lower output may be tried.
    loop.templates["z"] = replace(loop.templates["z"], heads=(_head(0.3),))
    _steady(loop, 60)
    assert loop.state.zone("z").setting.trim_k > 0.0 or loop.depth("z") > 1.0


def test_a_deep_chase_is_not_eased_while_the_room_needs_more():
    loop = heat_anchor(depth=-2.5, heads=(_head(None),))
    loop.seed("z", [22.6 - 0.04 * i for i in range(15)], start=NOW - 15 * MINUTE)
    for i in range(12):
        loop.tick({"z": round(22.0 - 0.03 * i, 2)}, electrical=_running(loop.now))
    assert all(d <= -2.5 for _, d in loop.depth_changes("z"))
