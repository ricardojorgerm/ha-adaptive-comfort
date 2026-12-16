"""The operations trace is bounded, detached and covers failing paths too."""

import pytest

from custom_components.adaptive_comfort.operations import Operations


def test_retention_and_duration_percentiles():
    ops = Operations()
    for i in range(1000):
        ops.duration("dispatch", i / 1000)
        ops.record(i, {"mode": "heat", "want": {"z": "demand"}, "presence_history": [i]})
    dump = ops.diagnostics()
    timing = dump["duration_ms"]["dispatch"]
    assert timing["n"] <= 256
    assert 0 < timing["median"] < timing["p95"] <= timing["p99"] < 1000
    assert len(dump["trace"]) <= 64
    assert dump["trace"][-1]["ts"] == 999
    assert "presence_history" not in dump["trace"][-1]
    dump["trace"][-1]["want"]["z"] = "off"
    assert ops.diagnostics()["trace"][-1]["want"]["z"] == "demand"


def test_failed_inference_does_not_hide_its_cost():
    ops = Operations()
    with pytest.raises(RuntimeError), ops.measure("inference"):
        raise RuntimeError
    assert ops.diagnostics()["duration_ms"]["inference"]["n"] == 1
