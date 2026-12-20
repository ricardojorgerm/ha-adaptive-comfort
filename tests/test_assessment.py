"""Cohorts, classification, persistence, invalidation and isolation (plan §8, §10, §12)."""

from __future__ import annotations

import ast
import json
import math
import subprocess
import sys
from dataclasses import fields, is_dataclass, replace
from enum import Enum
from pathlib import Path

import pytest

from custom_components.adaptive_comfort.core.assessment import (
    SCHEMA,
    PassiveAssessment,
    classify,
)
from custom_components.adaptive_comfort.core.assessment_codec import CodecError, decode, encode
from custom_components.adaptive_comfort.core.assessment_match import (
    MatchResult,
    ReferenceIndex,
    channel_change,
)
from custom_components.adaptive_comfort.core.assessment_types import (
    AssessmentConfig,
    AssessmentReport,
    AssessmentState,
    Channel,
    ChannelChange,
    Corroboration,
    CorroborationKind,
    EndReason,
    Mark,
    RunEpisode,
    Verdict,
)

from .assessment_harness import (
    DAY,
    T0,
    EpisodeFeed,
    Script,
    make_episode,
    quiet,
    running,
    topology,
)

CFG = AssessmentConfig()
ROOT = Path(__file__).parents[1]
CORE = ROOT / "custom_components" / "adaptive_comfort" / "core"
State = AssessmentState


def run_days(assessment, feed, days, **kw):
    """Feed whole days of synthetic episodes; returns [(day, update)]."""
    out = []
    for day in days:
        episodes = feed.day(day, **kw)
        out.append((day, assessment.ingest(episodes, now_ts=T0 + (day + 1) * DAY - 60.0)))
    return out


def warmed(seed: int = 5, *, healthy_days: int = 9, **kw):
    """Reference formed (days 0-5) and a healthy recent cohort (to day 8)."""
    assessment = PassiveAssessment()
    feed = EpisodeFeed(seed, **kw)
    run_days(assessment, feed, range(healthy_days))
    return assessment, feed


def change(channel, zone, verdict, effect=None, days=()):
    return ChannelChange(
        channel=channel,
        zone_id=zone,
        verdict=verdict,
        effect=effect,
        day_effects=tuple(days),
        recent_runs=8,
        recent_days=3,
        reference_runs=20,
        reference_days=6,
    )


A, U, INS = Verdict.ADVERSE, Verdict.UNCHANGED, Verdict.INSUFFICIENT
T, C, E, R = Channel.THERMAL, Channel.COIL, Channel.ELECTRICAL, Channel.RESPONSE


# --------------------------------------------------------------------------- classification


def test_one_weak_room_with_unchanged_coil_is_a_room_change():
    cand = classify(
        [
            change(T, "west", A, -0.5),
            change(C, "west", U),
            change(T, "east", U),
            change(E, None, U),
        ],
        (),
        frozenset(),
        CFG,
    )
    assert cand.state is State.ROOM_RESPONSE_CHANGE
    assert cand.zones == ("west",)
    assert any("coil response unchanged" in r for r in cand.reasons)


def test_broad_weakness_with_lower_coil_and_valid_input_is_system_review():
    changes = [
        change(T, "west", A, -0.4),
        change(T, "east", A, -0.4),
        change(C, "west", A, -0.4),
        change(E, None, U, 0.01),
    ]
    cand = classify(changes, (), frozenset(), CFG)
    assert cand.state is State.SYSTEM_REVIEW
    assert set(cand.channels) == {T, C}
    assert "electrical input sustained" in cand.reasons


@pytest.mark.parametrize(("effect", "verdict"), [(0.5, A), (-0.5, Verdict.IMPROVED)])
def test_longer_coil_response_delay_is_adverse(effect, verdict):
    support = {i: i // 2 for i in range(CFG.reference_runs)}
    normal = MatchResult(ratios=[(d, 0.0) for d in support.values()])
    recent = MatchResult(
        ratios=[(7 + i // 2, effect) for i in range(CFG.recent_runs)], support=support
    )
    delay = channel_change(Channel.COIL_DELAY, "west", recent, lambda: normal, CFG, held=False)
    assert delay.verdict is verdict
    assert delay.channel.measurand is C.measurand
    candidate = classify(
        [change(T, "west", A, -0.5), change(T, "east", A, -0.5), change(E, None, U), delay],
        (),
        frozenset(),
        CFG,
    )
    expected = State.SYSTEM_REVIEW if verdict is A else State.ROOM_RESPONSE_CHANGE
    assert candidate.state is expected


@pytest.mark.parametrize(
    ("extra", "issues", "reason"),
    [
        ([], (), "without a distinct equipment-side channel"),  # one measurand only
        ([change(C, "west", A, -0.4)], ("meter_counter_disagreement",), "validated electrical"),
        ([change(C, "west", A, -0.4), change(E, None, INS)], (), "validated electrical"),
    ],
)
def test_system_escalation_needs_distinct_channels_and_valid_input(extra, issues, reason):
    changes = [change(T, "west", A, -0.4), change(T, "east", A, -0.4), *extra]
    if not any(c.channel is E for c in changes):
        changes.append(change(E, None, U))
    cand = classify(changes, issues, frozenset(), CFG)
    assert cand.state is State.ROOM_RESPONSE_CHANGE
    assert any(reason in r for r in cand.reasons)


def test_coil_witness_must_come_from_an_affected_room():
    changes = [
        change(T, "west", A, -0.4),
        change(T, "east", A, -0.4),
        change(C, "office", A, -0.4),
        change(E, None, U),
    ]
    assert classify(changes, (), frozenset(), CFG).state is State.ROOM_RESPONSE_CHANGE


@pytest.mark.parametrize("channel", [R, E, C, Channel.COMPRESSOR, Channel.DELIVERY_AT_DRIVE])
def test_low_cop_or_other_single_channel_shift_routes_to_measurement(channel):
    zone = None if channel in (E, Channel.COMPRESSOR) else "west"
    cand = classify([change(T, "west", U), change(channel, zone, A, -0.4)], (), frozenset(), CFG)
    assert cand.state is State.MEASUREMENT_SUSPECT


def test_integrity_issue_alone_is_measurement_suspect():
    cand = classify([change(T, "west", U)], ("telemetry_disagrees_with_meter",), frozenset(), CFG)
    assert cand.state is State.MEASUREMENT_SUSPECT
    assert "telemetry_disagrees_with_meter" in cand.reasons


def test_held_finding_without_its_evidence_is_insufficient():
    cand = classify(
        [change(T, "west", INS), change(T, "east", U)], (), frozenset({(T, "west")}), CFG
    )
    assert cand.state is State.INSUFFICIENT_EVIDENCE


def test_improvement_is_no_detected_change_and_gaps_are_insufficient():
    cand = classify([change(T, "west", Verdict.IMPROVED, 0.5)], (), frozenset(), CFG)
    assert cand.state is State.NO_DETECTED_CHANGE and "improved" in cand.reasons[0]
    gap = ChannelChange(T, "west", INS, reasons=("recent days 1/3",))
    cand = classify([gap], (), frozenset(), CFG)
    assert cand.state is State.INSUFFICIENT_EVIDENCE and cand.reasons == ("recent days 1/3",)


def test_onset_is_the_first_day_of_the_trailing_adverse_run():
    days = [(1, 0.0), (2, -0.4), (3, -0.1), (4, -0.4), (5, -0.45)]
    cand = classify([change(T, "west", A, -0.4, days), change(E, None, U)], (), frozenset(), CFG)
    assert cand.onset_day == 4


# --------------------------------------------------------------------------- cohorts and tracker


def test_healthy_feed_settles_to_no_detected_change_with_age_labelled_reference():
    assessment, _ = warmed()
    status = assessment.status()
    assert status.state is State.NO_DETECTED_CHANGE
    report = assessment.report()
    (ref,) = report.references
    assert ref.runs >= CFG.reference_runs and ref.days >= CFG.reference_days
    assert ref.from_day == 0 and ref.to_day is not None
    assert ref.health_verified is False
    thermal = [c for c in report.changes if c.channel is T]
    assert {c.zone_id for c in thermal} == {"west", "east"}
    assert all(c.verdict is U for c in thermal)


def test_finding_needs_repeated_days_notifies_once_and_freezes_the_reference():
    assessment, feed = warmed()
    version = assessment.status().reference_version
    updates = run_days(assessment, feed, range(9, 20), health={"west": 0.5})
    states = [(d, u.status.state) for d, u in updates]
    entered = [d for d, u in updates if u.status.state is State.ROOM_RESPONSE_CHANGE]
    assert entered, states
    first = entered[0]
    # never on the first adverse evaluation: the shift must repeat on another day
    before = dict(updates)[first - 1].status
    assert before.state is State.NO_DETECTED_CHANGE
    assert before.reasons == ("room_response_change awaiting confirmation on another day",)
    assert sum(u.notify for _, u in updates) == 1
    status = assessment.status()
    assert status.zones == ("west",) and status.revision >= 2
    assert status.onset_day is not None and 9 <= status.onset_day <= first
    assert status.reference_version == version  # never replaced during a decline
    # unsupported episodes during a finding are compared, never admitted
    run_days(assessment, feed, [20], health={"west": 0.5}, ambient_c=15.0)
    assert assessment.status().reference_version == version
    unmatched = {c.zone_id: c.unmatched for c in assessment.report().changes if c.channel is T}
    assert unmatched["west"] > 0


def test_global_loss_with_lower_coil_escalates_to_system_review():
    assessment, feed = warmed()
    health = {"west": 0.55, "east": 0.55}
    updates = run_days(assessment, feed, range(9, 22), health=health, coil_health=health)
    final = assessment.status()
    assert final.state is State.SYSTEM_REVIEW, [u.status.state for _, u in updates]
    assert "professional evaluation" in final.message
    assert "compressor" not in final.message.lower()  # never identifies a part
    assert sum(u.notify for _, u in updates) in (1, 2)  # room then system at most


def test_recovery_needs_fresh_days_under_the_exit_threshold():
    assessment, feed = warmed()
    run_days(assessment, feed, range(9, 19), health={"west": 0.5})
    assert assessment.status().state is State.ROOM_RESPONSE_CHANGE
    # partial improvement inside the hysteresis band keeps the finding
    run_days(assessment, feed, range(19, 27), health={"west": 0.8})
    assert assessment.status().state is State.ROOM_RESPONSE_CHANGE
    updates = run_days(assessment, feed, range(27, 40))
    assert assessment.status().state is State.NO_DETECTED_CHANGE
    assert not any(u.notify for _, u in updates)
    events = [h["event"] for h in assessment.report().history]
    assert events[-1] == "recover"


def test_missing_data_never_recovers_and_marks_the_finding_stale():
    assessment, feed = warmed()
    run_days(assessment, feed, range(9, 19), health={"west": 0.5})
    assert assessment.status().state is State.ROOM_RESPONSE_CHANGE
    later = T0 + 30 * DAY
    stale = assessment.status(later)
    assert stale.state is State.ROOM_RESPONSE_CHANGE and stale.stale
    assert "stale" in stale.message
    # ineligible episodes (no forecast) carry no evidence and cannot clear it
    blind = {"west": frozenset({Mark.NO_FORECAST}), "east": frozenset({Mark.NO_FORECAST})}
    run_days(assessment, feed, range(30, 40), zone_marks=blind)
    assert assessment.status().state is State.ROOM_RESPONSE_CHANGE
    assert assessment.status().stale


def test_missing_room_data_does_not_confirm_a_pending_finding():
    assessment, feed = warmed()
    for day in range(9, 14):
        [(_, update)] = run_days(assessment, feed, [day], health={"west": 0.5})
        if any("awaiting confirmation" in reason for reason in update.status.reasons):
            break
    else:
        pytest.fail("the fixture did not produce a pending finding")
    [(_, update)] = run_days(
        assessment, feed, [day + 1], zone_marks={"west": frozenset({Mark.NO_FORECAST})}
    )
    assert not update.notify
    assert not update.status.state.is_finding


def test_permanently_weak_baseline_cannot_be_detected():
    assessment = PassiveAssessment()
    feed = EpisodeFeed()
    run_days(assessment, feed, range(20), health={"west": 0.5, "east": 0.5})
    assert assessment.status().state is State.NO_DETECTED_CHANGE
    assert all(not r.health_verified for r in assessment.report().references)
    assert "cannot establish original health" in assessment.status().message


def test_low_support_stays_insufficient_with_reasons():
    assessment = PassiveAssessment()
    run_days(assessment, EpisodeFeed(), range(3))
    status = assessment.status()
    assert status.state is State.INSUFFICIENT_EVIDENCE and status.reasons


def test_marked_episodes_are_excluded_but_reported_with_duration_and_energy():
    assessment = PassiveAssessment()
    ep = make_episode(1, 0, marks=frozenset({Mark.DEFROST_SUSPECTED}))
    ep = replace(
        ep, marked_s={Mark.DEFROST_SUSPECTED: 300.0}, marked_wh={Mark.DEFROST_SUSPECTED: 90.0}
    )
    assessment.ingest([ep])
    report = assessment.report()
    assert report.episodes_total == 1 and report.episodes_eligible == 0
    totals = report.excluded[Mark.DEFROST_SUSPECTED]
    assert (totals.count, totals.duration_s, totals.energy_wh) == (1, 300.0, 90.0)
    assert report.whole_run.count == 1 and report.whole_run.energy_wh == pytest.approx(1280.0)
    assert "defrost_suspected" in report.status.reasons[0]


def test_a_zone_exclusion_shared_by_two_rooms_counts_the_house_energy_once():
    opened = frozenset({Mark.WINDOW_OPEN})
    ep = make_episode(1, 0, zone_marks={"west": opened, "east": opened})
    assessment = PassiveAssessment()
    assessment.ingest([ep])
    report = assessment.report()
    assert report.excluded[Mark.WINDOW_OPEN] == report.whole_run


def test_reference_is_bounded_by_thinning_the_most_redundant():
    config = replace(CFG, max_reference=16)
    assessment = PassiveAssessment(config)
    run_days(assessment, EpisodeFeed(), range(12), n=6)
    (ref,) = assessment.report().references
    assert ref.runs <= 16


def test_live_matching_cannot_use_reference_runs_from_after_the_target():
    index = ReferenceIndex(CFG)
    target = make_episode(1, 0)
    for day in range(1, CFG.reference_runs + 1):
        index.add(make_episode(day + 1, day))
    result = index.compare([target], "west", T)
    assert result.unmatched == 1
    assert not result.ratios and not result.support


def test_cop_estimate_needs_anchored_complete_rooms_and_keeps_history():
    assessment = PassiveAssessment()
    feed = EpisodeFeed()
    run_days(assessment, feed, range(8), model_delivery_wh=1500.0)
    (heat, _cool) = assessment.report().cop
    assert heat.estimate == pytest.approx(1500.0 * 2 / 1280.0, rel=0.05)
    assert heat.measured is None and "independent" in heat.measured_reason
    assert heat.scale_dependent and heat.estimate_interval is not None
    run_days(assessment, feed, range(8, 16))  # unanchored scale from now on
    (heat, _cool) = assessment.report().cop
    assert heat.estimate is None
    assert any("unanchored" in r for r in heat.estimate_reasons)
    assert heat.historical == pytest.approx(1500.0 * 2 / 1280.0, rel=0.05)


def test_cop_estimate_expires_without_new_episodes_and_remains_in_history():
    assessment = PassiveAssessment()
    run_days(assessment, EpisodeFeed(), range(8), model_delivery_wh=1500.0)
    before = assessment.report()
    assert before.cop[0].estimate is not None
    heat = assessment.report(before.ts + CFG.stale_after_s).cop[0]
    assert heat.estimate is None and heat.estimate_interval is None
    assert heat.historical == before.cop[0].estimate
    assert heat.age_s > CFG.stale_after_s


def test_independent_cop_does_not_require_a_valid_model_scale_and_ages_separately():
    assessment = PassiveAssessment()
    episodes = []
    for i in range(CFG.recent_runs):
        ep = make_episode(i + 1, i // 2, hour=8 + 4 * (i % 2))
        zones = {
            z: replace(
                outcome,
                independent_delivery_wh=1920.0,
                marks=frozenset({Mark.NO_FORECAST}),
            )
            for z, outcome in ep.zones.items()
        }
        episodes.append(replace(ep, zones=zones))
    assessment.ingest(episodes)
    before = assessment.report()
    assert before.cop[0].measured == pytest.approx(3.0)
    assert before.cop[0].estimate is None
    heat = assessment.report(before.ts + CFG.stale_after_s + 1).cop[0]
    assert heat.measured is None and heat.historical_measured == pytest.approx(3.0)
    restored = PassiveAssessment.from_dict(json.loads(json.dumps(assessment.to_dict())))
    assert restored.report().cop[0].historical_measured == pytest.approx(3.0)


# --------------------------------------------------------------------------- persistence


def test_round_trip_through_json_preserves_findings_and_evidence():
    assessment, feed = warmed()
    run_days(assessment, feed, range(9, 18), health={"west": 0.5})
    before = assessment.report()
    data = json.loads(json.dumps(assessment.to_dict()))
    restored = PassiveAssessment.from_dict(data)
    after = restored.report()
    assert restored.restore_issues == ()
    assert after.status == before.status
    assert after.references == before.references
    assert after.excluded == before.excluded and after.history == before.history
    assert after.changes == before.changes
    # both instances keep evaluating identically on the same next day
    episodes = feed.day(18, health={"west": 0.5})
    now = T0 + 19 * DAY
    assert assessment.ingest(episodes, now).status == restored.ingest(episodes, now).status
    assert assessment.report().changes == restored.report().changes


def test_open_episode_is_not_persisted_and_never_replayed():
    script = Script()
    obs = script.run(quiet(40), running(30), running(30), quiet(40))
    first = PassiveAssessment()
    for o in obs[:55]:
        first.observe(o)
    restored = PassiveAssessment.from_dict(json.loads(json.dumps(first.to_dict())))
    completed = []
    for i, o in enumerate(obs[55:]):
        completed += restored.observe(replace(o, restarted=i == 0)).completed
    assert all(not ep.steady for ep in completed)  # the start was before the restart
    assert all(ep.start_ts >= obs[55].ts for ep in completed)


@pytest.mark.parametrize(
    ("data", "issue"),
    [
        ({"schema": SCHEMA + 1}, "future assessment schema"),
        ({"schema": "1"}, "unrecognized"),
        ({"schema": True}, "unrecognized"),
    ],
)
def test_future_or_unknown_schema_starts_fresh(data, issue):
    restored = PassiveAssessment.from_dict(data)
    assert issue in restored.restore_issues[0]
    assert restored.status().state is State.INSUFFICIENT_EVIDENCE


def test_corrupt_items_and_sections_are_dropped_alone():
    assessment, _ = warmed()
    data = json.loads(json.dumps(assessment.to_dict()))
    stratum = data["strata"][0]
    stratum["reference"][0]["zones"]["west"]["excess_k"]["30"] = "NaN"
    stratum["reference"][1]["energy"]["on_wh"] = True  # bool posing as a number
    stratum["recent"][0]["stratum_extra"] = 1  # unknown keys are ignored
    stratum["recent"][1]["direction"] = "sideways"
    data["tracker"] = {"state": "on fire"}
    restored = PassiveAssessment.from_dict(data)
    issues = " | ".join(restored.restore_issues)
    assert "strata: 3 corrupt item(s) dropped" in issues
    assert "tracker reset" in issues
    report = restored.report()
    assert report.references[0].runs == assessment.report().references[0].runs - 2
    assert restored.status().state is State.INSUFFICIENT_EVIDENCE
    assert report.episodes_total == assessment.report().episodes_total  # ledger intact


def test_corrupt_ledger_section_resets_as_a_unit():
    assessment, _ = warmed()
    data = assessment.to_dict()
    data["ledger"]["whole"] = "corrupt"
    restored = PassiveAssessment.from_dict(data)
    report = restored.report()
    assert any("ledger reset" in issue for issue in report.restore_issues)
    assert report.episodes_total == report.whole_run.count == 0
    assert report.references == assessment.report().references


def test_persistence_snapshot_can_be_changed_without_mutating_live_evidence():
    assessment, _ = warmed()
    before = assessment.report()
    data = assessment.to_dict()
    data["ledger"]["whole"][0] = 50_000
    data["history"].clear()
    assert assessment.report() == before


def test_codec_rejects_non_finite_and_round_trips_every_episode_field():
    ep = make_episode(7, 3, compressor_hz=48.0, marks=frozenset({Mark.GAP}))
    raw = json.loads(json.dumps(encode(ep)))
    assert decode(RunEpisode, raw) == ep
    with pytest.raises(CodecError):
        encode(replace(ep, ambient_c=math.inf))
    raw["latency_s"] = None
    with pytest.raises(CodecError):
        decode(RunEpisode, raw)


# --------------------------------------------------------------------------- topology


def _observe_topology(assessment, top):
    script = Script(top=top)
    for o in script.run(quiet(3)):
        assessment.observe(o)


def test_topology_change_counts_an_interrupted_episode_once():
    script = Script()
    samples = script.run(quiet(40), running(15))
    assessment = PassiveAssessment()
    for obs in samples[:-1]:
        assessment.observe(obs)
    obs = samples[-1]
    changed = replace(obs.topology, electrical_source="new-meter")
    update = assessment.observe(replace(obs, topology=changed))
    (interrupted,) = update.completed
    assert interrupted.end_reason is EndReason.TOPOLOGY
    report = assessment.report()
    assert report.episodes_total == report.whole_run.count == 1
    assert report.end_reasons[EndReason.TOPOLOGY] == 1
    assert report.whole_run.energy_wh == pytest.approx(interrupted.energy.total_wh)


def test_model_change_in_one_zone_expires_only_that_zones_evidence():
    assessment = PassiveAssessment()
    rooms = {"west": ("w1",), "east": ("e1",)}
    _observe_topology(assessment, topology(rooms))
    feed = EpisodeFeed()
    run_days(assessment, feed, range(9, 18))
    run_days(assessment, feed, range(18, 30), health={"west": 0.5})
    assert assessment.status().state is State.ROOM_RESPONSE_CHANGE
    version = assessment.status().reference_version
    top = topology(rooms)
    top = replace(top, zones={**top.zones, "west": replace(top.zones["west"], model_version="v2")})
    _observe_topology(assessment, top)
    status = assessment.status()
    assert status.state is State.INSUFFICIENT_EVIDENCE  # finding rested on west
    assert status.reference_version > version
    report = assessment.report()
    event = report.history[-1]
    assert event["event"] == "invalidated" and event["parts"] == ["zones"]
    assert event["references"]  # archived summary of what expired
    thermal = {c.zone_id: c for c in report.changes if c.channel is T}
    assert "west" not in thermal or thermal["west"].verdict is INS
    assert thermal["east"].verdict is U  # east evidence survived


def test_coil_mapping_change_drops_coil_metrics_only():
    assessment = PassiveAssessment()
    rooms = {"west": ("w1",), "east": ("e1",)}
    _observe_topology(assessment, topology(rooms))
    run_days(assessment, EpisodeFeed(), range(10))
    top = topology(rooms)
    top = replace(top, coil_sources={**top.coil_sources, "w1": "coil:other"})
    _observe_topology(assessment, top)
    report = assessment.report()
    assert report.history[-1]["parts"] == ["coil"]
    by_key = {(c.channel, c.zone_id): c for c in report.changes}
    assert by_key[(C, "west")].verdict is INS
    assert by_key[(T, "west")].verdict is U and by_key[(C, "east")].verdict is U


def test_sensor_change_cannot_reuse_incomplete_episodes_for_house_cop():
    assessment = PassiveAssessment()
    rooms = {"west": ("w1",), "east": ("e1",)}
    top = topology(rooms)
    _observe_topology(assessment, top)
    feed = EpisodeFeed()
    run_days(assessment, feed, range(8), model_delivery_wh=1500.0)
    earlier = assessment.report().cop[0].estimate
    assert earlier is not None
    top = replace(top, zones={**top.zones, "west": replace(top.zones["west"], model_version="v2")})
    _observe_topology(assessment, top)
    run_days(assessment, feed, [8], model_delivery_wh=1500.0)
    heat = assessment.report().cop[0]
    assert heat.estimate is None and heat.historical == earlier


def test_electrical_chain_change_expires_energy_but_keeps_room_response():
    assessment = PassiveAssessment()
    rooms = {"west": ("w1",), "east": ("e1",)}
    _observe_topology(assessment, topology(rooms))
    run_days(assessment, EpisodeFeed(), range(10))
    _observe_topology(assessment, topology(rooms, electrical="dedicated-meter"))
    by_key = {(c.channel, c.zone_id): c for c in assessment.report().changes}
    assert by_key[(E, None)].verdict is INS and by_key[(R, "west")].verdict is INS
    assert by_key[(T, "west")].verdict is U


def test_reduced_support_is_reported_without_identities():
    assessment = PassiveAssessment()
    top = replace(
        topology({"west": ("w1",), "east": ("e1",)}, shared_coil=True, served_rooms={"west": 2}),
        ambiguous_channels=("sensor.mystery_coil",),
    )
    for o in Script(top=top).run(quiet(2)):
        o = replace(
            o,
            corroboration=(
                *o.corroboration,
                Corroboration(CorroborationKind.COMPRESSOR_CURRENT, "odu:amps", 3.0),
                Corroboration(CorroborationKind.COIL_TEMP, "coil:x", 30.0, mapping_certain=False),
            ),
        )
        assessment.observe(o)
    notes = assessment.report().reduced_support
    text = " ".join(notes)
    assert "1 ambiguous telemetry channel(s) omitted" in notes
    assert "coil probe shared across zones omitted" in notes
    assert "undesignated compressor_current ignored" in notes
    assert "uncertain indoor_coil_temperature mapping omitted" in notes
    assert "1 zone sensor(s) stand in for unobserved rooms" in notes
    assert "mystery" not in text and "odu" not in text


def test_diagnostics_are_anonymized_and_json_ready():
    assessment, feed = warmed()
    run_days(assessment, feed, range(9, 18), health={"west": 0.5})
    text = json.dumps(assessment.diagnostics())
    for identity in ("west", "east", "w1", "e1"):
        assert f'"{identity}"' not in text and f"{identity}:" not in text
    assert "zone_" in text and "head_" in text
    plain = json.dumps(assessment.diagnostics(anonymize=False))
    assert "west" in plain


# --------------------------------------------------------------------------- isolation

ALLOWED_CORE = {
    "assessment",
    "assessment_codec",
    "assessment_integrity",
    "assessment_match",
    "assessment_segment",
    "assessment_types",
    "ambient",
    "numeric",
    "power",
    "predictor",
    "response",
    "series",
}


def _assessment_modules():
    return sorted(CORE.glob("assessment*.py"))


@pytest.mark.parametrize("module", _assessment_modules(), ids=lambda p: p.stem)
def test_assessment_imports_only_stdlib_and_read_side_core(module):
    tree = ast.parse(module.read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            if node.level == 1:
                assert node.module in ALLOWED_CORE, node.module
            else:
                assert node.level == 0
                root = (node.module or "").split(".")[0]
                assert root in sys.stdlib_module_names, node.module
        elif isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name.split(".")[0] in sys.stdlib_module_names, alias.name


def test_runtime_import_closure_reaches_no_actuation_module():
    code = f"""
import sys, types
for name, path in (("custom_components", {str(ROOT / "custom_components")!r}),
                   ("custom_components.adaptive_comfort",
                    {str(ROOT / "custom_components" / "adaptive_comfort")!r})):
    mod = types.ModuleType(name); mod.__path__ = [path]; sys.modules[name] = mod
sys.path.insert(0, {str(ROOT)!r})
import custom_components.adaptive_comfort.core.assessment
print("\\n".join(sorted(m for m in sys.modules if m.startswith("custom_components"))))
"""
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    ).stdout.split()
    loaded = {m.rsplit(".", 1)[-1] for m in out}
    forbidden = {
        "controller",
        "planning",
        "plant",
        "heads",
        "actuation",
        "coordinator",
        "intent",
        "advice",
        "regime",
        "comfort",
        "cop_timing",
        "climate",
        "switch",
    }
    assert not loaded & forbidden, loaded & forbidden
    assert not any("homeassistant" in m for m in out)


def test_public_surface_is_read_only():
    public = {n for n in dir(PassiveAssessment) if not n.startswith("_")}
    assert public == {
        "observe",
        "ingest",
        "status",
        "report",
        "diagnostics",
        "to_dict",
        "from_dict",
    }


def _leaf_types(value, seen=None):
    seen = set() if seen is None else seen
    if is_dataclass(value):
        for f in fields(value):
            _leaf_types(getattr(value, f.name), seen)
    elif isinstance(value, dict):
        for k, v in value.items():
            _leaf_types(k, seen)
            _leaf_types(v, seen)
    elif isinstance(value, list | tuple | frozenset | set):
        for v in value:
            _leaf_types(v, seen)
    else:
        seen.add(type(value))
    return seen


def test_outputs_are_plain_values_with_no_command_shapes():
    assessment, feed = warmed()
    run_days(assessment, feed, range(9, 18), health={"west": 0.5})
    report = assessment.report()
    assert isinstance(report, AssessmentReport)
    leaves = _leaf_types(report)
    allowed = (str, int, float, bool, type(None))
    assert all(issubclass(t, allowed) or issubclass(t, Enum) for t in leaves), leaves
    names = {type(v).__name__ for v in _all_values(report)}
    assert not names & {"Command", "Decision", "Settings", "Intent"}


def _all_values(value):
    yield value
    if is_dataclass(value):
        for f in fields(value):
            yield from _all_values(getattr(value, f.name))
    elif isinstance(value, dict):
        for v in value.values():
            yield from _all_values(v)
    elif isinstance(value, list | tuple | frozenset):
        for v in value:
            yield from _all_values(v)


def test_controller_decisions_are_identical_with_and_without_assessment():
    try:
        from custom_components.adaptive_comfort.core import controller
        from custom_components.adaptive_comfort.core.types import (
            MODE_AUTO,
            ControllerState,
            HouseSnapshot,
            Settings,
            ZoneSnapshot,
        )
    except ImportError as err:  # another change in flight may break the controller import
        pytest.skip(f"controller unavailable in this checkout: {err}")

    def snapshots():
        temps = {"bed": 25.5, "office": 23.0}
        for i in range(120):
            now = 1_000_000.0 + 60.0 * i
            zones = [
                ZoneSnapshot(
                    zone_id=z,
                    name=z,
                    n_rooms=1,
                    temp=t - 0.01 * i,
                    occupied=None,
                    free_float=tuple([t] * 24),
                    free_float_trusted=True,
                )
                for z, t in temps.items()
            ]
            yield HouseSnapshot(
                now_ts=now, local_hour=12.0, settings=Settings(hvac_mode=MODE_AUTO), zones=zones
            )

    def run(with_assessment: bool):
        state = ControllerState()
        assessment = PassiveAssessment() if with_assessment else None
        script = Script(rooms={"bed": ("b1",), "office": ("o1",)})
        decisions = []
        for snap in snapshots():
            decision = controller.tick(snap, state)
            decisions.append(repr(decision.commands))
            if assessment is not None:
                assessment.observe(script.step(running(1, heads=("b1",))))
        return decisions, repr(state.to_dict())

    assert run(True) == run(False)


# --------------------------------------------------------------------------- adapter bridges


def test_passive_forecast_bridge_matches_the_common_model_trajectory_shape():
    from types import SimpleNamespace

    from custom_components.adaptive_comfort.core import model
    from custom_components.adaptive_comfort.core.assessment_types import passive_forecast

    names = {f.name for f in fields(model.Trajectory)}
    assert {"issued_ts", "grid_s", "zones"} <= names
    assert {"temp_c", "sigma_k"} <= {f.name for f in fields(model.ZoneTrajectory)}
    path = SimpleNamespace(
        issued_ts=100.0,
        grid_s=(0.0, 900.0, 1800.0),
        zones={"west": SimpleNamespace(temp_c=(21.0, 20.8, 20.6), sigma_k=(0.0, 0.05, 0.1))},
    )
    forecast = passive_forecast(path, "west", model_version="m1", trusted=True)
    assert forecast is not None and forecast.at(100.0 + 450.0) == pytest.approx((20.9, 0.025))
    assert passive_forecast(path, "east", model_version="m1", trusted=True) is None
    broken = SimpleNamespace(**{**vars(path), "grid_s": (0.0, 0.0, 1800.0)})
    assert passive_forecast(broken, "west", model_version="m1", trusted=True) is None


def test_state_stays_bounded_over_a_long_record():
    config = replace(CFG, max_reference=40, max_recent=20, max_history=5)
    assessment = PassiveAssessment(config)
    feed = EpisodeFeed()
    for start in range(0, 200, 25):
        run_days(assessment, feed, range(start, start + 20))
        run_days(assessment, feed, range(start + 20, start + 25), health={"west": 0.5})
    data = assessment.to_dict()
    for stratum in data["strata"]:
        assert len(stratum["reference"]) <= 40 and len(stratum["recent"]) <= 20
    assert len(data["history"]) <= 5
    assert len(data["tracker"]["days"]) <= 60
    assert len(json.dumps(data)) < 2_000_000


def test_room_finding_keeps_its_reference_but_other_rooms_can_learn_and_recover():
    assessment, feed = warmed()
    run_days(assessment, feed, range(9, 19), health={"west": 0.5})
    assert assessment.status().zones == ("west",)
    (original,) = assessment.report().references
    east = EpisodeFeed(zones=("east",))
    east.next_id = feed.next_id
    run_days(assessment, east, range(19, 30), heads=("e1",))
    frozen, independent = assessment.report().references
    assert independent.runs >= CFG.reference_runs
    assert any(
        c.zone_id == "east" and c.channel is T and c.verdict is U
        for c in assessment.report().changes
    )
    assert frozen.version == original.version
    assert assessment.status().state is State.ROOM_RESPONSE_CHANGE
    assert assessment.status().stale
    feed.next_id = east.next_id
    run_days(assessment, feed, range(30, 40))
    assert assessment.status().state is State.NO_DETECTED_CHANGE


def test_room_finding_recovers_when_affected_rooms_report_on_alternate_days():
    assessment, feed = warmed()
    run_days(assessment, feed, range(9, 19), health={"west": 0.5, "east": 0.5})
    assert assessment.status().zones == ("east", "west")
    for day in range(19, 35):
        missing = "west" if day % 2 else "east"
        run_days(assessment, feed, [day], zone_marks={missing: frozenset({Mark.NO_FORECAST})})
    assert assessment.status().state is State.NO_DETECTED_CHANGE


def test_unanchored_model_delivery_is_reported_only_as_a_volume_prior_diagnostic():
    assessment = PassiveAssessment()
    feed = EpisodeFeed()
    for day in range(CFG.recent_days):
        episodes = feed.day(day, model_delivery_wh=1500.0)
        assessment.ingest(
            [
                replace(
                    ep,
                    zones={
                        z: replace(outcome, scale_anchored=False) for z, outcome in ep.zones.items()
                    },
                )
                for ep in episodes
            ]
        )
    report = assessment.report()
    heat = report.cop[0]
    assert heat.estimate is None and heat.measured is None
    assert heat.prior_scaled_estimate == pytest.approx(3000.0 / 1280.0, rel=0.05)
    assert heat.estimate_interval is not None and heat.scale_dependent
    assert any("unanchored" in r for r in heat.estimate_reasons)
    stale = assessment.report(report.ts + CFG.stale_after_s + 1).cop[0]
    assert stale.prior_scaled_estimate is None and stale.historical is None
