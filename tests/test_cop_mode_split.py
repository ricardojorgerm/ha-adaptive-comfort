"""Mode-split COP ledgers: qualified hints, persistence and legacy audit separation."""

import pytest

from custom_components.adaptive_comfort.core import cop
from custom_components.adaptive_comfort.core.cop import CopLedgers, CopWindow, WindowLabels

T0 = 1_700_000_000.0


def window(mode, n_heads, cop_value, *, end, band=None, depth=None, state=None, wh=100.0):
    return CopWindow(
        mode, end - 600.0, end, cop_value * wh, wh, n_heads, WindowLabels(band, state, depth)
    )


def filled(*specs, repeats=cop.HINT_MIN_WINDOWS):
    """File ``repeats`` independent windows for each (mode, n, cop, band, depth) spec."""
    ledgers = CopLedgers()
    for i in range(repeats):
        for mode, n, value, band, depth in specs:
            ledgers.file(window(mode, n, value, end=T0 + 900.0 * i, band=band, depth=depth))
    return ledgers


def test_migrate_heads_and_banded_to_cool_prefix():
    heads = cop.migrate_cop_table_keys({"1": [1.2, 10], "2": [2.0, 5]}, kind="heads")
    assert heads == {"cool|1": (1.2, 10), "cool|2": (2.0, 5)}
    banded = cop.migrate_cop_table_keys({"1|hot": [0.9, 20], "3|mild": [2.4, 40]}, kind="banded")
    assert banded["cool|1|hot"] == (0.9, 20)
    assert banded["cool|3|mild"] == (2.4, 40)


def test_migrate_state_and_passthrough_prefixed():
    state = cop.migrate_cop_table_keys(
        {"park": [3.3, 44], "cool|conditioning": [0.8, 10]}, kind="state"
    )
    assert state["cool|park"] == (3.3, 44)
    assert state["cool|conditioning"] == (0.8, 10)
    heat = cop.migrate_cop_table_keys({"heat|2": [2.5, 8]}, kind="heads")
    assert heat == {"heat|2": (2.5, 8)}
    junk = cop.migrate_cop_table_keys(
        {"x": [1, 2], "1": ["nan", 3], "2": [float("inf"), 1]}, kind="heads"
    )
    assert junk == {}


def test_cop_depth_key_half_grid():
    assert cop.cop_depth_key("cool", -0.5) == "cool|-0.5"
    assert cop.cop_depth_key("cool", 0.0) == "cool|+0.0"
    assert cop.cop_depth_key("heat", 1.26) == "heat|+1.5"
    assert cop.cop_depth_key("cool", -0.74) == "cool|-0.5"


def test_hints_filter_mode_and_need_enough_windows():
    ledgers = filled(("cool", 1, 1.0, "hot", None), ("cool", 2, 1.5, "mild", None))
    ledgers.file(window("heat", 1, 2.5, end=T0, band="mild"))  # one heat window only
    cool = ledgers.hints("cool", "hot")
    assert cool.by_head_count == pytest.approx({1: 1.0, 2: 1.5})
    assert cool.by_head_count_banded == pytest.approx({1: 1.0})
    assert ledgers.hints("heat", "mild").by_head_count == {}
    assert ledgers.hints("cool", "hot", min_windows=cop.HINT_MIN_WINDOWS + 1).by_head_count == {}


def test_band_hint_is_a_ratio_of_sums_across_head_counts():
    ledgers = CopLedgers()
    for i in range(cop.HINT_MIN_WINDOWS):
        ledgers.file(window("cool", 1, 0.9, end=T0 + 900.0 * i, band="hot", wh=100.0))
        ledgers.file(window("cool", 3, 1.5, end=T0 + 900.0 * i, band="hot", wh=300.0))
    by_band = ledgers.hints("cool", None).by_band
    # Not the mean of 0.9 and 1.5: each Wh weighs once.
    assert by_band["hot"] == pytest.approx((0.9 * 100 + 1.5 * 300) / 400)
    assert ledgers.hints("cool", None).by_head_count_banded == {}


def test_depth_hint_skips_mixed_depth_composites():
    ledgers = filled(("heat", 2, 2.0, None, "heat|+0.5"), ("heat", 2, 3.0, None, "heat|+0.5/-1.0"))
    assert ledgers.hints("heat", None).by_depth == pytest.approx({0.5: 2.0})


def test_ledger_entry_is_a_discounted_ratio_of_sums():
    entry = cop.LedgerEntry(0.0, 0.0, 0, T0)
    entry = entry.add(window("cool", 1, 2.0, end=T0 + 600, wh=100.0))
    entry = entry.add(window("cool", 1, 4.0, end=T0 + 1200, wh=100.0))
    keep = 1.0 - cop.LEDGER_DECAY
    assert entry.cop == pytest.approx((200.0 * keep + 400.0) / (100.0 * keep + 100.0))
    assert entry.windows == 2 and entry.last_ts == T0 + 1200


def test_round_trip_keeps_qualified_and_legacy_apart():
    ledgers = filled(("cool", 2, 2.2, "warm", "cool|-0.5"))
    stored = {
        "cop_schema": 4,
        "cop_table": {"cool|2": [9.9, 5000]},
        "cop_table_depth": {"cool|-0.5": [9.9, 5000]},
    }
    old = CopLedgers.from_persisted(stored)
    old.tables = ledgers.tables
    restored = CopLedgers.from_persisted(old.to_persisted())
    assert restored.tables == ledgers.tables
    assert restored.legacy["heads"] == {"cool|2": (9.9, 5000)}
    # Legacy audit rows never decide, however many samples they claim.
    assert restored.hints("cool", "warm").by_head_count == pytest.approx({2: 2.2})
    summary = restored.summary(T0 + 900.0 * cop.HINT_MIN_WINDOWS)
    assert summary["qualified"]["heads"]["cool|2"]["windows"] == cop.HINT_MIN_WINDOWS
    assert summary["qualified"]["heads"]["cool|2"]["age_s"] == 900
    assert summary["legacy_audit_only"]["cop_table"] == {"cool|2": (9.9, 5000)}


@pytest.mark.parametrize(
    ("schema", "expected_heads", "expected_depth"),
    [
        (2, {"cool|1": (1.2, 10)}, {}),  # bare keys migrate into cool
        (3, {"1": (1.2, 10)}, {}),  # read raw; no depth ledger before schema 4
        (4, {"1": (1.2, 10)}, {"cool|-0.5": (2.0, 3)}),
        (1, {}, {}),  # inflated-latent history is not even audit data
    ],
)
def test_legacy_schemas_stay_readable_for_audit(schema, expected_heads, expected_depth):
    stored = {
        "cop_schema": schema,
        "cop_table": {"1": [1.2, 10]},
        "cop_table_depth": {"cool|-0.5": [2.0, 3]},
    }
    ledgers = CopLedgers.from_persisted(stored)
    assert ledgers.legacy_schema == schema
    assert ledgers.legacy["heads"] == expected_heads
    assert ledgers.legacy["depth"] == expected_depth
    assert all(not table for table in ledgers.tables.values())


def test_malformed_or_foreign_qualified_rows_are_dropped():
    good = [220.0, 100.0, 20, T0]
    stored = {
        "qualified_cop": {
            "schema": cop.COP_SCHEMA,
            "tables": {
                "heads": {
                    "cool|2": good,
                    "auto|2": good,
                    "cool|two": good,
                    "cool|3": [220.0, 0.0, 20, T0],  # no electrical energy
                    "heat|1": [220.0, 100.0, 1.5, T0],  # fractional window count
                    "heat|2": [float("nan"), 100.0, 20, T0],
                },
                "banded": {"cool|2|mild": good, "cool|2|tropical": good},
                "state": {"cool|park": good, "cool|parked": good},
                "depth": {"cool|+0.5/-1.0": good, "cool|deep": good},
            },
        }
    }
    ledgers = CopLedgers.from_persisted(stored)
    assert {name: sorted(t) for name, t in ledgers.tables.items()} == {
        "heads": ["cool|2"],
        "banded": ["cool|2|mild"],
        "state": ["cool|park"],
        "depth": ["cool|+0.5/-1.0"],
    }
    other_schema = CopLedgers.from_persisted({"qualified_cop": {"schema": 99, "tables": stored}})
    assert all(not table for table in other_schema.tables.values())
    assert CopLedgers.from_persisted({"qualified_cop": "x", "cop_schema": "4"}).legacy_schema == 0


def test_ha_park_tokens_unchanged():
    """Recorder/schema: ENUM and unique_id suffixes keep the token park."""
    from custom_components.adaptive_comfort.sensor import ZONE_SENSORS
    from custom_components.adaptive_comfort.switch import HOUSE_SWITCHES

    control = next(s for s in ZONE_SENSORS if s.key == "control_state")
    assert "park" in (control.options or [])
    assert any(s.key == "park_learning" for s in HOUSE_SWITCHES)
    assert cop.control_state_key(False, True) == "park"
