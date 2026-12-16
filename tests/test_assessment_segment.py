"""Streaming segmentation and frozen pre-event measurement (plan §8 steps 1-5)."""

from __future__ import annotations

import copy
from dataclasses import replace

import pytest

from custom_components.adaptive_comfort.core.assessment_match import channel_value
from custom_components.adaptive_comfort.core.assessment_segment import EpisodeSegmenter
from custom_components.adaptive_comfort.core.assessment_types import (
    AssessmentConfig,
    Channel,
    Corroboration,
    CorroborationKind,
    EndReason,
    Mark,
    OperatingContext,
)
from custom_components.adaptive_comfort.core.power import (
    COMPRESSION_SETTLE_S,
    START_DEBOUNCE_S,
    EvidenceIssue,
)
from custom_components.adaptive_comfort.core.response import Direction

from .assessment_harness import (
    T0,
    Phase,
    Script,
    ambient,
    quiet,
    running,
    topology,
    with_evidence,
)

CFG = AssessmentConfig()
START = T0 + 8 * 3600.0


def segment(observations, config: AssessmentConfig = CFG):
    seg = EpisodeSegmenter(config)
    episodes = []
    for obs in observations:
        episodes += seg.push(obs)
    return episodes, seg


def only(episodes):
    assert len(episodes) == 1, [(e.end_reason, sorted(e.marks)) for e in episodes]
    return episodes[0]


def clean_run(script: Script | None = None, *, on_min: int = 60):
    script = script or Script()
    return script.run(quiet(40), running(on_min), quiet(40))


# --------------------------------------------------------------------------- boundaries


def test_clean_episode_boundaries_come_from_the_shared_debounce():
    ep = only(segment(clean_run())[0])
    start = START + 40 * 60.0  # first above-floor sample, backdated by the tracker
    assert ep.start_ts == start
    assert ep.stop_ts == start + 3600.0  # first sample after the last above-floor reading
    assert ep.end_ts == ep.stop_ts + CFG.tail_s
    assert ep.end_reason is EndReason.TAIL_COMPLETE
    assert ep.marks == frozenset()
    assert ep.steady
    assert ep.phases.on_s == 3600.0 and ep.phases.cycles == 0
    assert ep.phases.pre_quiet_s >= CFG.min_quiet_s
    assert ep.heads == ("e1", "w1") and ep.direction is Direction.HEAT


def test_response_is_excess_over_the_frozen_passive_path_after_latency():
    ep = only(segment(clean_run())[0])
    for zone in ("west", "east"):
        outcome = ep.zones[zone]
        assert outcome.eligible
        # 1.8 K/h delivered beyond the passive path, counted from start + latency.
        for h, value in outcome.excess_k.items():
            assert value == pytest.approx(1.8 * h / 60.0, abs=1e-6)
        assert outcome.excess_sigma_k[30] > 0
        assert outcome.time_to_useful_s == pytest.approx(360.0)
        assert outcome.peak_k == pytest.approx(1.8 * 58 / 60, abs=1e-6)  # 60 min run - latency
        assert outcome.area_k_h is not None and outcome.area_k_h > 0
        assert outcome.covariates.start_load_k_per_h == pytest.approx(0.6)
        assert outcome.covariates.door_open is True  # no door sensor -> open
        assert outcome.coil_lift_k == pytest.approx(15.0)
    assert ep.ambient_c == 5.0
    assert ep.latency_s == 120.0


def test_energy_is_signed_residual_integrated_once_per_window():
    ep = only(segment(clean_run())[0])
    energy = ep.energy
    assert energy.qualified
    # Shared IntervalEnergy convention: each reading holds over the interval it
    # closes, so the first below-floor reading at the stop closes the last minute.
    assert energy.on_wh == pytest.approx(1200.0 * 59 / 60)
    assert energy.tail_wh == pytest.approx(0.0)
    # horizon counted from start + latency: 32 min at 1200 W
    assert energy.at_horizon_wh[30] == pytest.approx(1200.0 * 32 / 60)
    assert energy.sigma_wh[30] == pytest.approx(10.0 * 32 / 60)


def test_negative_residual_in_tail_is_kept_signed_not_clamped():
    def noise(i: int) -> float:
        return -60.0 if i >= 100 else 0.0  # baseline over-estimate after the stop

    ep = only(segment(clean_run(Script(residual_noise=noise)))[0])
    assert ep.energy.qualified
    assert ep.energy.tail_wh == pytest.approx(-60.0 * 0.5)
    assert ep.energy.min_residual_w == pytest.approx(-60.0)


def test_heat_and_cool_are_mirror_images():
    heat = only(segment(clean_run(Script(direction=Direction.HEAT)))[0])
    cool = only(segment(clean_run(Script(direction=Direction.COOL)))[0])
    assert cool.direction is Direction.COOL
    for zone in ("west", "east"):
        assert cool.zones[zone].excess_k == pytest.approx(heat.zones[zone].excess_k)
        assert cool.zones[zone].coil_lift_k == pytest.approx(heat.zones[zone].coil_lift_k)
        assert cool.zones[zone].covariates.start_load_k_per_h == pytest.approx(
            heat.zones[zone].covariates.start_load_k_per_h
        )
    assert cool.energy == heat.energy


def test_ordinary_cycling_stays_one_episode():
    script = Script()
    obs = script.run(quiet(40), running(30), quiet(10), running(30), quiet(40))
    ep = only(segment(obs)[0])
    assert ep.phases.cycles == 1
    assert ep.phases.cycling_off_s == pytest.approx(600.0)
    assert ep.steady


def test_restart_after_a_settled_quiet_is_a_new_episode():
    script = Script()
    obs = script.run(quiet(40), running(40), quiet(25), running(40), quiet(40))
    episodes, _ = segment(obs)
    assert [e.end_reason for e in episodes] == [EndReason.NEXT_START, EndReason.TAIL_COMPLETE]
    first, second = episodes
    assert first.stop_ts is not None and first.end_ts == second.start_ts
    assert Mark.INTERRUPTED not in first.marks


def test_head_set_change_while_compressing_splits_and_marks_mid_run():
    script = Script()
    obs = script.run(quiet(40), running(30), running(30, heads=("w1",)), quiet(40))
    first, second = segment(obs)[0]
    assert first.end_reason is EndReason.CONTEXT_CHANGE
    assert first.end_ts == second.start_ts
    assert Mark.MID_RUN_START in second.marks and not second.steady
    assert second.heads == ("w1",) and set(second.zones) == {"west"}


def test_fan_mode_change_in_tail_closes_the_episode():
    script = Script()
    obs = script.run(quiet(40), running(30), quiet(10), quiet(30, fan_only=frozenset({"e1"})))
    ep = segment(obs)[0][0]
    assert ep.end_reason is EndReason.CONTEXT_CHANGE
    assert ep.steady  # the run itself was clean; only its tail was cut


def test_start_without_settled_observed_quiet_is_marked():
    ep = only(segment(Script().run(quiet(8), running(40), quiet(40)))[0])
    assert Mark.SHORT_QUIET in ep.marks and not ep.steady


@pytest.mark.parametrize("cut", ["gap", "restart", "clock"])
def test_discontinuities_interrupt_the_open_episode(cut):
    script = Script()
    obs = script.run(quiet(40), running(40), quiet(40))
    split = 60
    if cut == "gap":
        obs = obs[:split] + obs[split + 20 :]
    elif cut == "restart":
        obs[split] = replace(obs[split], restarted=True)
    else:
        obs = [*obs[:split], replace(obs[split], ts=obs[split - 5].ts - 1.0), *obs[split + 1 :]]
    episodes, _ = segment(obs)
    first = episodes[0]
    assert (
        first.end_reason
        is {"gap": EndReason.GAP, "restart": EndReason.RESTART, "clock": EndReason.CLOCK}[cut]
    )
    assert Mark.INTERRUPTED in first.marks and not first.steady
    assert first.end_ts <= obs[split - 1].ts


def test_unknown_phase_closes_the_episode_as_a_gap():
    obs = Script().run(quiet(40), running(40), quiet(40))
    for i in range(55, 60):
        obs[i] = with_evidence(obs[i], compressing=None, p_ac_w=None)
    episodes, _ = segment(obs)
    assert episodes[0].end_reason is EndReason.GAP
    assert Mark.INTERRUPTED in episodes[0].marks


def test_repeated_samples_add_no_evidence():
    obs = clean_run()
    doubled = [o for pair in zip(obs, obs, strict=True) for o in pair]
    assert segment(doubled)[0] == segment(obs)[0]


def test_episode_is_frozen_before_the_start():
    obs = clean_run()
    ep = only(segment(obs)[0])
    poisoned = [
        replace(
            o,
            zones={
                z: replace(
                    zo,
                    passive=replace(zo.passive, temps_c=tuple(t + 5 for t in zo.passive.temps_c)),
                )
                if zo.passive is not None
                else zo
                for z, zo in o.zones.items()
            },
            ambient=ambient(o.ts, 30.0),
        )
        if o.ts >= ep.start_ts
        else o
        for o in obs
    ]
    assert only(segment(poisoned)[0]) == ep


def test_inputs_are_never_mutated():
    obs = clean_run()
    before = copy.deepcopy(obs)
    segment(obs)
    assert obs == before


# --------------------------------------------------------------------------- qualification marks


def test_horizons_are_recorded_only_while_the_run_covers_them():
    ep = only(segment(Script().run(quiet(40), running(20), quiet(40)))[0])
    outcome = ep.zones["west"]
    assert set(outcome.excess_k) == {h for h in CFG.horizons_min if h * 60 + 120 <= 20 * 60}
    assert 30 not in ep.energy.at_horizon_wh
    assert channel_value(ep, "west", Channel.THERMAL, CFG) is None


def test_small_or_uncertain_energy_suppresses_the_per_kwh_channel_only():
    ep = only(segment(clean_run())[0])
    strict = replace(CFG, min_energy_wh=10_000.0)
    assert channel_value(ep, "west", Channel.RESPONSE, strict) is None
    assert channel_value(ep, "west", Channel.THERMAL, strict) is not None
    uncertain = replace(CFG, max_energy_rel_sigma=0.001)
    assert channel_value(ep, None, Channel.ELECTRICAL, uncertain) is None
    assert channel_value(ep, "west", Channel.RESPONSE, CFG) == pytest.approx(
        0.9 / (1200.0 * 32 / 60 / 1000.0)
    )


@pytest.mark.parametrize(
    ("change", "mark"),
    [
        ({"trusted": False}, Mark.PASSIVE_SKILL),
        ({"model_version": "v0"}, Mark.PASSIVE_SKILL),
        ({"skill_mae_k": 0.9}, Mark.PASSIVE_SKILL),
        (None, Mark.NO_FORECAST),
    ],
)
def test_poor_passive_skill_invalidates_the_zone(change, mark):
    obs = clean_run()
    altered = []
    for o in obs:
        west = o.zones["west"]
        passive = (
            None if change is None or west.passive is None else replace(west.passive, **change)
        )
        altered.append(replace(o, zones={**o.zones, "west": replace(west, passive=passive)}))
    ep = only(segment(altered)[0])
    assert mark in ep.zones["west"].marks and not ep.zones["west"].eligible
    assert ep.zones["east"].eligible and ep.steady


def test_open_window_and_sensor_source_change_mark_one_zone():
    obs = clean_run()
    for i in range(35, 45):
        west = obs[i].zones["west"]
        obs[i] = replace(obs[i], zones={**obs[i].zones, "west": replace(west, window_open=True)})
    for i in range(70, 75):
        east = obs[i].zones["east"]
        obs[i] = replace(obs[i], zones={**obs[i].zones, "east": replace(east, temp_source="other")})
    ep = only(segment(obs)[0])
    assert Mark.WINDOW_OPEN in ep.zones["west"].marks
    assert Mark.SOURCE_CHANGE in ep.zones["east"].marks
    assert ep.steady


def test_missing_room_readings_fail_coverage():
    obs = clean_run()
    for i in range(45, 70):
        west = obs[i].zones["west"]
        obs[i] = replace(obs[i], zones={**obs[i].zones, "west": replace(west, temp_valid=False)})
    ep = only(segment(obs)[0])
    assert Mark.TEMP_COVERAGE in ep.zones["west"].marks


def test_unexplained_pre_event_disturbance_marks_the_zone():
    obs = clean_run()
    for i in range(25, 40):
        west = obs[i].zones["west"]
        obs[i] = replace(
            obs[i], zones={**obs[i].zones, "west": replace(west, innovation_k_per_h=3.0)}
        )
    ep = only(segment(obs)[0])
    assert Mark.DISTURBANCE in ep.zones["west"].marks
    assert ep.zones["east"].eligible


def test_untrusted_or_synthetic_ambient_is_unavailable():
    obs = [replace(o, ambient=ambient(o.ts, 5.0, trusted=False)) for o in clean_run()]
    ep = only(segment(obs)[0])
    assert Mark.AMBIENT_UNAVAILABLE in ep.marks and ep.ambient_c is None


def test_unqualified_electrical_sample_marks_the_episode_and_voids_energy():
    obs = clean_run()
    obs[60] = with_evidence(obs[60], p_ac_w=None, issues=(EvidenceIssue.ACCOUNTING_STEP,))
    ep = only(segment(obs)[0])
    assert Mark.ELECTRICAL_UNQUALIFIED in ep.marks
    assert ep.energy.total_wh is None and not ep.energy.at_horizon_wh
    assert ep.zones["west"].excess_k  # the room response itself is still measured


def test_pre_event_load_offset_is_marked():
    def noise(i: int) -> float:
        return 400.0 if 25 <= i < 40 else 0.0  # an unmetered load before the start

    ep = only(segment(clean_run(Script(residual_noise=noise)))[0])
    assert Mark.PRE_LOAD_OFFSET in ep.marks
    assert ep.energy.pre_load_w > CFG.pre_load_max_w


def test_defrost_is_marked_with_its_duration_and_energy():
    script = Script()
    obs = script.run(quiet(40), running(25), running(5, defrost=True), running(30), quiet(40))
    ep = only(segment(obs)[0])
    assert Mark.DEFROST_SUSPECTED in ep.marks and not ep.steady
    assert ep.marked_s[Mark.DEFROST_SUSPECTED] == pytest.approx(300.0)
    assert ep.marked_wh[Mark.DEFROST_SUSPECTED] == pytest.approx(100.0)


def test_heating_coil_falling_below_room_after_lift_is_suspected_defrost():
    script = Script()
    obs = script.run(quiet(40), running(25), running(4, coil_lift_k=-2.0), running(30), quiet(40))
    ep = only(segment(obs)[0])
    assert Mark.DEFROST_SUSPECTED in ep.marks


def test_direction_conflict_is_marked_ambiguous_with_duration():
    obs = clean_run()
    for i in range(60, 63):
        obs[i] = replace(obs[i], context=replace(obs[i].context, direction_conflict=True))
    ep = only(segment(obs)[0])
    assert Mark.AMBIGUOUS_DIRECTION in ep.marks
    assert ep.marked_s[Mark.AMBIGUOUS_DIRECTION] == pytest.approx(180.0)


def test_shared_or_uncertain_coil_probe_is_omitted():
    shared = Script(top=topology({"west": ("w1",), "east": ("e1",)}, shared_coil=True))
    ep = only(segment(clean_run(shared))[0])
    assert ep.zones["west"].coil_lift_k is None and ep.zones["east"].coil_lift_k is None
    uncertain = []
    for o in clean_run():
        uncertain.append(
            replace(
                o,
                corroboration=tuple(replace(c, mapping_certain=False) for c in o.corroboration),
            )
        )
    ep = only(segment(uncertain)[0])
    assert ep.zones["west"].coil_lift_k is None


def test_compressor_telemetry_contradicting_the_meter_is_marked():
    top = topology({"west": ("w1",), "east": ("e1",)}, compressor=True)
    ep = only(segment(clean_run(Script(top=top)))[0])
    assert ep.compressor_hz == pytest.approx(50.0)
    assert Mark.TELEMETRY_INCONSISTENT not in ep.marks
    zero = [
        replace(
            o,
            corroboration=(
                *(
                    replace(c, value=0.0) if c.kind is CorroborationKind.COMPRESSOR_FREQUENCY else c
                    for c in o.corroboration
                ),
                # an undesignated alias reporting drive must not mask the contradiction
                Corroboration(CorroborationKind.COMPRESSOR_FREQUENCY, "alias", 55.0),
            ),
        )
        for o in clean_run(Script(top=top))
    ]
    ep = only(segment(zero)[0])
    assert Mark.TELEMETRY_INCONSISTENT in ep.marks and ep.compressor_hz is None


def test_episode_records_marked_fan_only_and_unmapped_heads():
    script = Script()
    obs = script.run(
        quiet(40),
        Phase(
            60,
            p_ac_w=1200.0,
            heads=frozenset({"w1", "x9"}),
            lift_k_per_h=1.8,
            fan_only=frozenset({"e1"}),
        ),
        quiet(40, fan_only=frozenset({"e1"})),
    )
    ep = only(segment(obs)[0])
    assert ep.unmapped_heads == ("x9",)
    assert ep.fan_only == ("e1",)
    assert "e1" in ep.stratum


def test_debounce_constants_match_the_assumed_shared_tracker():
    # The scripted expectations above assume the one shared debounce.
    assert COMPRESSION_SETTLE_S == 60.0 and START_DEBOUNCE_S == 180.0
    assert OperatingContext(direction=None).run_signature()[0] is None


def test_zone_order_in_topology_is_irrelevant():
    forward = Script(rooms={"west": ("w1",), "east": ("e1",)})
    backward = Script(rooms={"east": ("e1",), "west": ("w1",)})
    assert segment(clean_run(forward))[0] == segment(clean_run(backward))[0]


def test_local_clock_jump_after_the_start_changes_nothing():
    obs = clean_run()
    ep = only(segment(obs)[0])
    shifted = [
        replace(o, local_hour=(o.local_hour + 1.0) % 24.0) if o.ts > ep.start_ts else o for o in obs
    ]
    assert only(segment(shifted)[0]) == ep  # durations run on epoch time
