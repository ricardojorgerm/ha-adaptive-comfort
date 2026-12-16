"""Offline chronological as-of replay (scripts/replay.py)."""

from __future__ import annotations

import csv
import json
from datetime import UTC, datetime

import pytest

from custom_components.adaptive_comfort.core.planning import GateReason
from custom_components.adaptive_comfort.core.predictor import (
    EndpointScore,
    ErrorTally,
    Outcome,
    Phase,
    StratumKey,
)
from custom_components.adaptive_comfort.core.response import Direction
from scripts.replay import (
    AsOf,
    History,
    IssueContext,
    RecordedSource,
    ReplaySpec,
    ZoneSpec,
    build_report,
    day_block_ci,
    main,
    plant_on,
    replay,
)

START = datetime(2026, 12, 5, tzinfo=UTC).timestamp()
DAY = 86_400.0
WEST = ZoneSpec(
    "West",
    temperature="sensor.w_temp",
    heads=("climate.w1", "climate.w2"),
    recorded={60: "sensor.w_pred_60m"},
)
SPEC = ReplaySpec(zones=(WEST,))
QUIET_60 = StratumKey("West", Phase.QUIET, Direction.HEAT, 60)


def iso(ts: float) -> str:
    return datetime.fromtimestamp(ts, UTC).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def write_csv(path, rows) -> None:
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["entity_id", "state", "last_changed"])
        for entity, state, ts in rows:
            writer.writerow([entity, state, iso(ts)])


def house(days: int = 8, recorded_bias_k: float = -1.0) -> list[tuple[str, str, float]]:
    """West heats 06:00-07:00 daily (+1.84 K/h) and drifts -0.08 K/h otherwise.

    Temperatures and the deployed 60-min forecast are reported every 5 min; the
    recorded forecast misses the realized free float by ``recorded_bias_k``.
    """
    rows = [("climate.w1", "off", START), ("climate.w2", "off", START)]
    temp = 22.0
    for minute in range(days * 1440):
        ts = START + minute * 60
        clock = minute % 1440
        if clock in (360, 420):
            mode = "heat" if clock == 360 else "off"
            rows += [("climate.w1", mode, ts), ("climate.w2", mode, ts)]
        if minute % 5 == 0:
            rows.append(("sensor.w_temp", f"{temp:.4f}", ts))
            rows.append(("sensor.w_pred_60m", f"{temp - 0.08 + recorded_bias_k:.4f}", ts))
        temp += (1.84 if 360 <= clock < 420 else -0.08) / 60
    return rows


def history_of(rows) -> History:
    series: dict[str, list[tuple[float, str]]] = {}
    for entity, state, ts in rows:
        series.setdefault(entity, []).append((ts, state))
    return History(series)


class SlopeSource:
    """Toy development model: extrapolates the last half hour's as-of slope."""

    name = "slope"

    def __init__(self) -> None:
        self.learned_at: list[float] = []

    def learn(self, view: AsOf) -> None:
        self.learned_at.append(view.ts)

    def forecasts(self, view: AsOf, ctx: IssueContext):
        assert view.ts == ctx.ts
        past = view.back(1800).number(ctx.zone.temperature, max_age_s=600)
        if past is None:
            return ()
        per_h = 2.0 * (ctx.initial_c - past)
        return (ctx.forecast([(m * 60.0, ctx.initial_c + per_h * m / 60) for m in (5, 30, 60)]),)


# -- history and as-of view ------------------------------------------------------------


def test_history_sorts_stably_dedupes_overlapping_exports_and_preserves_unknowns(tmp_path):
    first, second = tmp_path / "a.csv", tmp_path / "b.csv"
    write_csv(first, [("sensor.t", "21.0", START + 120), ("sensor.t", "20.0", START)])
    write_csv(
        second,
        [
            ("sensor.t", "21.0", START + 120),  # duplicate row from an overlapping export
            ("sensor.t", "unavailable", START + 300),
            ("sensor.t", "nan", START + 400),
            ("sensor.t", "22.5", START + 600),
        ],
    )
    history = History.from_csv([first, second])
    view = AsOf(history, START + 130)
    assert AsOf(history, START - 1).number("sensor.t") is None  # startup gap
    assert view.number("sensor.t") == 21.0
    assert history.times("sensor.t", START, START + 601) == [
        START,
        START + 120,
        START + 300,
        START + 400,
        START + 600,
    ]
    # Unavailability is not bridged by the previous value.
    assert AsOf(history, START + 350).number("sensor.t") is None
    assert AsOf(history, START + 450).number("sensor.t") is None
    assert AsOf(history, START + 650).number("sensor.t", max_age_s=30) is None
    assert AsOf(history, START + 650).number("sensor.t", max_age_s=60) == 22.5


def test_state_age_ignores_repeated_identical_rows():
    rows = [("off", START), ("off", START + 600), ("heat", START + 900), ("heat", START + 960)]
    history = history_of(("climate.w1", state, ts) for state, ts in rows)
    assert AsOf(history, START + 700).since("climate.w1") == START
    assert AsOf(history, START + 1000).since("climate.w1") == START + 900
    assert AsOf(history, START - 1).since("climate.w1") is None


def test_as_of_view_never_sees_rows_after_its_instant():
    history = history_of([("sensor.t", "20", START), ("sensor.t", "25", START + 60)])
    view = AsOf(history, START + 59.9)
    assert view.number("sensor.t") == 20.0
    assert view.back(-600).ts == view.ts  # cannot be moved forward
    assert view.back(30).number("sensor.t") == 20.0


def test_day_block_interval_is_deterministic_and_needs_two_days():
    def tally(errors):
        scores = (EndpointScore(QUIET_60, START, 22.0 + e, 22.0, 22.0, True, None) for e in errors)
        return (ErrorTally.of(scores),)

    days = [tally([0.1, -0.1]), tally([0.3]), tally([0.2, 0.2, 0.2])]
    first = day_block_ci(days, lambda t: t.mae_k)
    assert first == day_block_ci(days, lambda t: t.mae_k)
    assert 0.1 <= first[0] <= first[1] <= 0.3
    assert day_block_ci(days[:1], lambda t: t.mae_k) is None


def test_plant_activity_from_power_ignores_fan_draw_and_unknowns():
    spec = ReplaySpec(zones=(WEST,), plant="sensor.ac_power", plant_on_above=150.0)
    rows = [("45", START), ("620", START + 60), ("unavailable", START + 120)]
    history = history_of(("sensor.ac_power", state, ts) for state, ts in rows)
    assert [plant_on(AsOf(history, START + t), spec) for t in (0, 60, 120)] == [
        False,
        True,
        None,
    ]


# -- replay ----------------------------------------------------------------------------


def test_recorded_forecasts_issue_at_their_exact_report_times():
    rows = [("climate.w1", "off", START), ("climate.w2", "off", START)]
    rows += [("sensor.w_temp", "22.0", START + m * 60) for m in range(0, 200, 5)]
    rows += [
        ("sensor.w_pred_60m", "21.9", START + 3617.5),  # off the 60 s grid
        ("sensor.w_pred_60m", "21.8", START + 3677.5),  # sooner than issue_every_s
    ]
    result = replay(history_of(rows), SPEC, [RecordedSource()])
    (score,) = result.scores["recorded"]
    assert score.issued_ts == START + 3617.5
    assert score.key == StratumKey("West", Phase.QUIET, None, 60)
    assert score.error_k == pytest.approx(-0.1)


def test_recorded_forecasts_score_only_on_factual_free_float_windows():
    history = history_of(house())
    result = replay(history, SPEC, [RecordedSource()])
    scorer = result.scorers["recorded"]

    scores = [s for s in result.scores["recorded"] if s.key == QUIET_60]
    assert scores
    assert all(s.error_k == pytest.approx(-1.0, abs=1e-3) for s in scores)
    assert all(s.persistence_error_k == pytest.approx(0.08, abs=1e-3) for s in scores)
    # Forecasts issued before 06:00 run into heating; those issued while heating
    # assume the heads stop, which never happened.
    coast = scorer.outcomes(StratumKey("West", Phase.COAST, Direction.HEAT, 60))
    assert scorer.outcomes(QUIET_60)[Outcome.INTERRUPTED] > 0
    assert coast[Outcome.COUNTERFACTUAL] > 0
    assert not any(
        6 <= datetime.fromtimestamp(s.issued_ts, UTC).hour < 7 for s in scores
    )  # nothing scored across a heating hour


def test_report_splits_days_withholds_trust_and_compares_with_the_recorded_baseline():
    slope = SlopeSource()
    result = replay(history_of(house()), SPEC, [RecordedSource(), slope])
    report = build_report(result, SPEC)

    window = report["window"]
    assert window["train_days"] == ["2026-12-05", "2026-12-06", "2026-12-07", "2026-12-08"]
    assert window["test_days"] == ["2026-12-09", "2026-12-10", "2026-12-11", "2026-12-12"]

    recorded = row(report, "recorded", QUIET_60)
    test = recorded["test"]
    assert test["mae_k"] == pytest.approx(1.0, abs=1e-3)
    assert test["persistence_mae_k"] == pytest.approx(0.08, abs=1e-3)
    assert test["skill"] < 0
    assert test["days"] == 4
    assert test["effective_events"] < test["n"]
    assert test["ci90"]["mae_k"][0] <= test["mae_k"] <= test["ci90"]["mae_k"][1]
    assert not recorded["trust"]["trusted"]
    assert {GateReason.BIASED, GateReason.NO_SKILL} <= set(recorded["trust"]["reasons"])

    model = row(report, "slope", QUIET_60)
    assert model["test"]["mae_k"] < 0.01
    assert model["trust"]["trusted"]
    (comparison,) = [
        c
        for c in report["comparisons"]
        if (c["source"], c["phase"], c["direction"], c["horizon_min"])
        == ("slope", "quiet", "heat", 60)
    ]
    assert comparison["baseline"] == "recorded"
    assert comparison["delta_mae_k"] == pytest.approx(-1.0, abs=0.01)
    assert comparison["delta_mae_ci90_k"][1] < 0

    assert slope.learned_at == sorted(slope.learned_at)
    json.dumps(report, allow_nan=False)


def test_coverage_and_exclusions_are_reported():
    rows = house(days=2)
    outage = (START + DAY + 12 * 3600, START + DAY + 12 * 3600 + 2400)
    rows = [
        (e, "unavailable" if e == "sensor.w_temp" and outage[0] <= ts < outage[1] else s, ts)
        for e, s, ts in rows
    ]
    lost = START + DAY + 15 * 3600  # one mirrored head unknown: action and plant unknown
    rows += [("climate.w2", "unavailable", lost), ("climate.w2", "off", lost + 600)]
    conflict = START + DAY + 18 * 3600  # mirrored heads disagree while the plant runs
    rows += [("climate.w2", "cool", conflict), ("climate.w2", "off", conflict + 600)]
    result = replay(history_of(rows), SPEC, [RecordedSource()], end=START + 2 * DAY)
    report = build_report(result, SPEC)

    coverage = report["coverage"]["West"]
    assert coverage["ticks"] == 2 * 1440
    assert coverage["temp_missing"] == 40
    assert coverage["action_unknown"] == 20
    assert coverage["plant_unknown"] == 10
    assert coverage["issue_without_temp"] == 8
    outcomes = row(report, "recorded", QUIET_60)["outcomes"]
    assert outcomes["missing"] > 0
    assert outcomes["unverified"] > 0
    assert report["sources"]["recorded"]["open_at_end"]["West"] > 0


def test_cli_writes_a_json_report_and_a_text_summary(tmp_path, capsys):
    history, config, out = tmp_path / "h.csv", tmp_path / "zones.json", tmp_path / "r.json"
    write_csv(history, house(days=2))
    config.write_text(
        json.dumps(
            {
                "timezone": "Europe/Lisbon",
                "zones": [
                    {
                        "id": "West",
                        "temperature": "sensor.w_temp",
                        "heads": ["climate.w1", "climate.w2"],
                        "recorded": {"60": "sensor.w_pred_60m"},
                        "band": [21.7, 22.9],
                    }
                ],
            }
        )
    )
    assert main([str(history), "--config", str(config), "--out", str(out)]) == 0
    report = json.loads(out.read_text())
    assert set(report) == {"window", "coverage", "sources", "comparisons"}
    assert "recorded West quiet/heat 60m" in capsys.readouterr().out


def row(report: dict, source: str, key: StratumKey) -> dict:
    (match,) = [
        r
        for r in report["sources"][source]["strata"]
        if (r["zone"], r["phase"], r["direction"], r["horizon_min"])
        == (key.zone_id, key.phase, key.direction, key.horizon_min)
    ]
    return match
