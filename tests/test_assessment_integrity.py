"""Meter cross-checks: merged counters and designated compressor telemetry (§8 steps 1-2)."""

from __future__ import annotations

import json
from dataclasses import replace

from custom_components.adaptive_comfort.core.assessment_integrity import (
    CounterReconciliation,
    TelemetryAgreement,
    designated_reading,
    telemetry_contradicts,
    telemetry_disagrees,
)
from custom_components.adaptive_comfort.core.assessment_types import (
    AssessmentConfig,
    Corroboration,
    CorroborationKind,
)

from .assessment_harness import Script, quiet, running, topology, with_evidence

CFG = AssessmentConfig()


def reconcile(observations, config: AssessmentConfig = CFG) -> CounterReconciliation:
    rec = CounterReconciliation(config)
    for obs in observations:
        rec.update(obs)
    return rec


def long_runs(script: Script, n: int = 4):
    phases = [quiet(30)]
    for _ in range(n):
        phases += [running(150, p_ac_w=1000.0), quiet(30)]
    return script.run(*phases)


def test_counter_and_integrated_residual_agree():
    rec = reconcile(long_runs(Script()))
    assert len(rec.results) >= 3
    assert all(ok for *_, ok in rec.results)
    assert rec.issue() is None


def test_load_contaminating_the_residual_disagrees_with_the_counter():
    script = Script(residual_noise=lambda i: 700.0)  # an unmetered load in the residual
    rec = reconcile(long_runs(script))
    assert rec.issue() == "meter_counter_disagreement"


def test_stalled_counter_is_flagged_without_waiting_for_a_step():
    obs = long_runs(Script())
    frozen = [replace(o, counter_wh=obs[40].counter_wh) if i > 40 else o for i, o in enumerate(obs)]
    rec = reconcile(frozen)
    assert rec.results and not rec.results[-1][3]


def test_unresolved_reset_or_unqualified_sample_voids_the_window():
    obs = long_runs(Script(), n=2)
    reset = [
        replace(o, counter_reset_unresolved=True) if i % 50 == 0 else o for i, o in enumerate(obs)
    ]
    assert not reconcile(reset).results
    unqualified = [with_evidence(o, p_ac_w=None) if i % 50 == 0 else o for i, o in enumerate(obs)]
    assert not reconcile(unqualified).results
    backwards = [replace(o, counter_wh=0.0) if i % 50 == 0 else o for i, o in enumerate(obs)]
    assert not reconcile(backwards).results


def test_counter_results_restore_and_ignore_corrupt_items():
    rec = reconcile(long_runs(Script()))
    data = json.loads(json.dumps(rec.to_dict()))
    data["results"].append(["x", 1.0, 2.0, True])
    data["results"].append([1.0, float("nan"), 2.0, True])
    restored = CounterReconciliation(CFG)
    restored.restore(data)
    assert list(restored.results) == list(rec.results)[-CFG.counter_results :]


def _telemetry(zero_while_running: bool, *, days: int = 1) -> TelemetryAgreement:
    top = topology({"west": ("w1",), "east": ("e1",)}, compressor=True)
    agreement = TelemetryAgreement(CFG)
    script = Script(top=top)
    for _ in range(days):
        for o in script.run(quiet(30), running(90), quiet(30)):
            if zero_while_running and o.electrical.compressing:
                o = replace(
                    o,
                    corroboration=tuple(
                        replace(c, value=0.0)
                        if c.kind is CorroborationKind.COMPRESSOR_FREQUENCY
                        else c
                        for c in o.corroboration
                    ),
                )
            agreement.update(o)
    return agreement


def test_zero_frequency_while_the_meter_compresses_is_flagged():
    assert _telemetry(False).issue() is None
    assert _telemetry(True).issue() == "telemetry_disagrees_with_meter"


def test_edge_grace_excludes_transitions():
    agreement = _telemetry(False)
    checked = sum(c for c, _ in agreement.days.values())
    # 150 samples per day, minus grace windows after each debounced edge
    assert 0 < checked < 150
    restored = TelemetryAgreement(CFG)
    restored.restore(json.loads(json.dumps(agreement.to_dict())))
    assert restored.days == agreement.days


def test_only_the_designated_certain_source_counts():
    top = topology({"west": ("w1",)}, compressor=True)
    (obs,) = Script(rooms={"west": ("w1",)}, top=top).run(running(1, heads=("w1",)))
    obs = replace(
        obs,
        corroboration=(
            Corroboration(CorroborationKind.COMPRESSOR_FREQUENCY, "alias", 0.0),
            Corroboration(
                CorroborationKind.COMPRESSOR_FREQUENCY, "odu:freq", 40.0, mapping_certain=False
            ),
        ),
    )
    assert designated_reading(obs, CorroborationKind.COMPRESSOR_FREQUENCY, "odu:freq") is None
    assert telemetry_contradicts(True, [0.0]) and telemetry_contradicts(False, [12.0])
    assert not telemetry_contradicts(True, [40.0]) and not telemetry_contradicts(False, [0.0])


def test_standby_current_while_quiet_is_not_a_contradiction():
    # Outdoor-unit electronics and crankcase heaters draw current with the
    # compressor stopped; only frequency proves drive, and only zero current
    # proves its absence.
    top = topology({"west": ("w1",)}, compressor=True)
    (obs,) = Script(rooms={"west": ("w1",)}, top=top).run(quiet(1))
    sources = {
        CorroborationKind.COMPRESSOR_FREQUENCY: "odu:freq",
        CorroborationKind.COMPRESSOR_CURRENT: "odu:current",
    }
    obs = replace(obs, topology=replace(obs.topology, compressor_sources=sources))

    def with_values(hz, amps):
        return replace(
            obs,
            corroboration=(
                Corroboration(CorroborationKind.COMPRESSOR_FREQUENCY, "odu:freq", hz),
                Corroboration(CorroborationKind.COMPRESSOR_CURRENT, "odu:current", amps),
            ),
        )

    assert telemetry_disagrees(with_values(0.0, 0.4), False) is False
    assert telemetry_disagrees(with_values(30.0, 0.4), False) is True
    assert telemetry_disagrees(with_values(40.0, 0.0), True) is True
    assert telemetry_disagrees(with_values(40.0, 6.0), True) is False
    assert telemetry_disagrees(replace(obs, corroboration=()), True) is None
