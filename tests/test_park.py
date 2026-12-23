"""What a positive depth delivers: the learned per-depth evidence."""

from custom_components.adaptive_comfort.core.park import (
    CLASSIFY_MIN_SAMPLES,
    ParkEstimator,
)
from custom_components.adaptive_comfort.core.types import (
    MODE_COOL,
    MODE_HEAT,
)

NOW = 1_000_000.0


# --- estimator -----------------------------------------------------------------


def test_estimator_classifies_residual_head():
    est = ParkEstimator()
    for _ in range(CLASSIFY_MIN_SAMPLES):
        est.update(150.0, True)
    assert est.residuals is True
    assert est.classification == "residual"


def test_estimator_classifies_idler():
    est = ParkEstimator()
    for _ in range(CLASSIFY_MIN_SAMPLES):
        est.update(0.0, False)
    assert est.residuals is False


def test_estimator_unknown_until_enough_samples():
    est = ParkEstimator()
    est.update(150.0, True)
    assert est.residuals is None


def test_estimator_round_trips():
    est = ParkEstimator()
    for _ in range(CLASSIFY_MIN_SAMPLES):
        est.update(90.0, True)
    restored = ParkEstimator.from_dict(est.to_dict())
    assert restored.residuals is est.residuals
    assert restored.samples == est.samples


# --- power-gated observation and hysteresis learning ---------------------------


def test_solo_park_distinguishes_interval_compression_from_current_duty():
    from custom_components.adaptive_comfort.core.park import ParkObservation, park_observation

    # A single below-floor tick proves nothing about the fit.
    assert park_observation(
        solo=True, settled_compressing=False, extraction_w=250.0
    ) == ParkObservation(None, False)
    assert park_observation(
        solo=True, settled_compressing=False, extraction_w=250.0, interval_compressing=False
    ) == ParkObservation(0.0, False)
    # A cycling interval stands even on a below-floor tick or during an edge.
    for settled in (True, False, None):
        assert park_observation(
            solo=True, settled_compressing=settled, extraction_w=250.0, interval_compressing=True
        ) == ParkObservation(250.0, settled)
    # A delayed fit from a fan-only interval cannot borrow a later start.
    assert park_observation(
        solo=True, settled_compressing=True, extraction_w=250.0, interval_compressing=False
    ) == ParkObservation(0.0, True)
    # Compressing without a fresh fit is duty-only, never a fake 0 W active sample.
    assert park_observation(
        solo=True, settled_compressing=True, extraction_w=None
    ) == ParkObservation(None, True)
    # Unsettled or unqualified evidence teaches nothing (no thermal fallback).
    assert park_observation(solo=True, settled_compressing=None, extraction_w=250.0) is None


def test_shared_park_is_judged_by_fresh_extraction_only():
    from custom_components.adaptive_comfort.core.park import (
        IDLE_MAX_W,
        ParkObservation,
        park_observation,
    )

    assert park_observation(
        solo=False, settled_compressing=True, extraction_w=10.0
    ) == ParkObservation(10.0, False)
    assert park_observation(
        solo=False, settled_compressing=False, extraction_w=200.0
    ) == ParkObservation(200.0, True)
    assert park_observation(
        solo=False, settled_compressing=True, extraction_w=IDLE_MAX_W
    ) == ParkObservation(IDLE_MAX_W, False)
    assert park_observation(solo=False, settled_compressing=True, extraction_w=None) is None


def test_extraction_is_measured_in_the_park_direction():
    from custom_components.adaptive_comfort.core.park import extraction_w

    assert extraction_w(-300.0, MODE_COOL) == 300.0
    assert extraction_w(300.0, MODE_COOL) == 0.0  # warming while cooling: none
    assert extraction_w(300.0, MODE_HEAT) == 300.0
    assert extraction_w(-300.0, MODE_HEAT) == 0.0


def test_observe_files_duty_only_and_full_samples():
    from custom_components.adaptive_comfort.core.park import ParkObservation

    est = ParkEstimator()
    est.observe(ParkObservation(None, True), 1.0)
    assert est.samples == 0 and est.extraction_w is None  # duty only
    est.observe(ParkObservation(200.0, True), 1.0)
    assert est.samples == 1 and est.extraction_w == 200.0


def test_mode_parks_keep_heat_and_cool_evidence_apart():
    from custom_components.adaptive_comfort.core.park import ModeParks, ParkObservation

    parks = ModeParks()
    assert parks.active_mode == MODE_COOL
    parks.active.observe(ParkObservation(300.0, True), 1.0)
    assert parks.select(MODE_HEAT) is True
    assert parks.select(MODE_HEAT) is False
    assert parks.select("fan_only") is False and parks.active_mode == MODE_HEAT
    assert parks.active.samples == 0  # heat starts from its own evidence
    restored = ModeParks.from_dict(parks.to_dict())
    assert restored.active_mode == MODE_HEAT
    assert restored.by_mode[MODE_COOL].extraction_w == 300.0
    assert restored.by_mode[MODE_HEAT].samples == 0


def test_mode_parks_keep_pre_split_evidence_for_audit_only():
    from custom_components.adaptive_comfort.core.park import ModeParks

    mixed = ParkEstimator()
    mixed.update(400.0, True, margin_k=1.0)
    parks = ModeParks.from_dict(mixed.to_dict())
    assert parks.legacy == mixed.to_dict()
    assert all(est.samples == 0 for est in parks.by_mode.values())
    again = ModeParks.from_dict(parks.to_dict())
    assert again.legacy == mixed.to_dict()


def test_margin_bins_learn_hysteresis_map():
    from custom_components.adaptive_comfort.core.park import (
        CLASSIFY_MIN_SAMPLES,
        ParkEstimator,
    )

    est = ParkEstimator()
    # Shallow margin: hysteresis keeps re-engaging compression.
    for _ in range(CLASSIFY_MIN_SAMPLES):
        est.update(300.0, True, margin_k=1.0)
    # Deep margin: head is fan-type (no compression).
    for _ in range(CLASSIFY_MIN_SAMPLES):
        est.update(0.0, False, margin_k=2.5)
    assert est.margin_bins["1.0"][1] > 0.7  # compression duty high
    assert est.margin_bins["2.5"][1] < 0.3  # fan-type region
    assert est.fan_type_min_margin_k() == 2.5
    assert est.fan_only_ratio is not None and 0.3 < est.fan_only_ratio < 0.7


def test_margin_bins_round_trip():
    from custom_components.adaptive_comfort.core.park import ParkEstimator

    est = ParkEstimator()
    for _ in range(8):
        est.update(150.0, True, margin_k=1.4)  # bins to "1.5"
    restored = ParkEstimator.from_dict(est.to_dict())
    assert "1.5" in restored.margin_bins
    assert restored.margin_bins["1.5"][2] == 8


def test_margin_bin_edges():
    from custom_components.adaptive_comfort.core.park import margin_bin

    assert margin_bin(None) is None
    assert margin_bin(1.0) == "1.0"
    assert margin_bin(1.24) == "1.0"
    assert margin_bin(1.26) == "1.5"
    assert margin_bin(3.0) == "3.0"


def test_control_state_key():
    from custom_components.adaptive_comfort.core.cop import activity_state, control_state_key
    from custom_components.adaptive_comfort.core.power import HeadActivity
    from custom_components.adaptive_comfort.core.types import STATE_COOLING, STATE_STANDBY

    assert control_state_key(True, False) == "conditioning"
    assert control_state_key(False, True) == "park"
    assert control_state_key(True, True) == "mixed"
    assert control_state_key(False, False) is None

    def state(depth_k, parked=False, action=STATE_COOLING):
        return activity_state([HeadActivity("z", 1, action, depth_k=depth_k, parked=parked)])

    assert state(-0.5) == "conditioning"
    assert state(0.0) == "conditioning"  # zero hold is not a positive hold
    assert state(1.0) == "park"
    assert state(None, parked=True) == "park"  # depth unknown: the park session decides
    assert state(1.0, action=STATE_STANDBY) is None  # not running: no control state
    assert state(None) == "conditioning"


# --- residual-hold vs fan-type: entry target, live coil-dry, settle bounds -----


def test_residual_hold_margin_prefers_deepest_compressing_bin():
    from custom_components.adaptive_comfort.core.park import ParkEstimator

    est = ParkEstimator()
    # 2.5 K: still meaningfully compressing.
    for _ in range(CLASSIFY_MIN_SAMPLES):
        est.update(300.0, True, margin_k=2.5)
    # 3.0 K: fan-type, no compression.
    for _ in range(CLASSIFY_MIN_SAMPLES):
        est.update(0.0, False, margin_k=3.0)
    assert est.residual_max_margin_k() == 2.5
    assert est.fan_type_min_margin_k() == 3.0
    # Edge bisects between the two to finer-than-0.5 K resolution.
    assert est.residual_edge_k() == 2.75


def test_residual_max_ignores_duty_high_idle_extraction():
    """Sibling house duty must not make a 0 W bin the residual ceiling."""
    est = ParkEstimator()
    for _ in range(CLASSIFY_MIN_SAMPLES):
        est.update(0.0, True, margin_k=3.0)
    for _ in range(CLASSIFY_MIN_SAMPLES):
        est.update(370.0, True, margin_k=0.5)
    assert est.residual_max_margin_k() == 0.5


def test_unknown_extraction_is_not_residual_max():
    est = ParkEstimator()
    for _ in range(CLASSIFY_MIN_SAMPLES):
        est.update(40.0, True, margin_k=1.5)
    assert est.residual_max_margin_k() is None


def test_from_dict_keeps_idle_bins():
    """Idle high-duty bins say which depth moves no heat: a restart keeps them."""
    idle_only = ParkEstimator.from_dict(
        {"margin_bins": {"3.0": [0.0, 0.9, 20]}, "preferred_margin_k": 3.0}
    )
    assert "3.0" in idle_only.margin_bins
    assert idle_only.residual_max_margin_k() is None

    mixed = ParkEstimator.from_dict(
        {"margin_bins": {"3.0": [0.0, 0.38, 20], "0.5": [370.0, 0.9, 20]}}
    )
    assert "3.0" in mixed.margin_bins
    assert mixed.residual_max_margin_k() == 0.5


def test_residual_edge_falls_back_without_a_clean_pair():
    from custom_components.adaptive_comfort.core.park import ParkEstimator

    est = ParkEstimator()
    for _ in range(CLASSIFY_MIN_SAMPLES):
        est.update(300.0, True, margin_k=1.5)
    # Only a compressing bin is known: edge falls back to it.
    assert est.residual_edge_k() == 1.5
    assert est.fan_type_min_margin_k() is None


def test_current_is_fan_type_reads_live_margin_bin():
    from custom_components.adaptive_comfort.core.park import ParkEstimator

    est = ParkEstimator()
    for _ in range(CLASSIFY_MIN_SAMPLES):
        est.update(300.0, True, margin_k=1.5)
    for _ in range(CLASSIFY_MIN_SAMPLES):
        est.update(0.0, False, margin_k=3.0)
    assert est.current_is_fan_type(1.5) is False
    assert est.current_is_fan_type(3.0) is True
    assert est.current_is_fan_type(2.0) is None  # no evidence at that bin
    assert est.current_is_fan_type(None) is None


def test_update_duty_skips_virgin_bin_and_keeps_thermal_n():
    est = ParkEstimator()
    est.update_duty(True, margin_k=3.0)
    assert "3.0" not in est.margin_bins
    assert est.samples == 0
    for _ in range(CLASSIFY_MIN_SAMPLES):
        est.update(100.0, True, margin_k=1.5)
    n_before = est.margin_bins["1.5"][2]
    ext_before = est.margin_bins["1.5"][0]
    est.update_duty(False, margin_k=1.5)
    assert est.margin_bins["1.5"][2] == n_before
    assert est.margin_bins["1.5"][0] == ext_before
    assert est.samples == CLASSIFY_MIN_SAMPLES


# -- idle evidence is judged per depth and does not last forever -------------------------


def test_idle_verdict_belongs_to_its_own_depth():
    from custom_components.adaptive_comfort.core.park import depth_is_idle

    idle, useful = [0.0, 0.0, 8], [90.0, 1.0, 8]
    assert depth_is_idle({}, 1.0) is None
    assert depth_is_idle({"1.0": [0.0, 0.0, 1]}, 1.0) is None  # not enough samples
    assert depth_is_idle({"3.5": idle}, 1.0) is False  # a deeper idle proves nothing here
    assert depth_is_idle({"1.0": idle}, 2.0) is True  # less output than an idle depth
    assert depth_is_idle({"1.0": idle, "2.0": useful}, 2.0) is False


def test_idle_evidence_expires_unless_renewed_and_useful_evidence_stays():
    from custom_components.adaptive_comfort.core.park import IDLE_EVIDENCE_MAX_AGE_S as AGE

    est = ParkEstimator()
    for i in range(8):
        est.update(90.0, True, 1.0, NOW + i)
    for i in range(30):
        est.update(0.0, False, 3.5, NOW + i)
    assert est.residuals is False
    est.expire_idle(NOW + AGE - 60.0)
    assert set(est.margin_bins) == {"1.0", "3.5"}
    renewed = ParkEstimator.from_dict(est.to_dict())
    assert renewed.seen == est.seen
    renewed.update(0.0, False, 3.5, NOW + AGE - 60.0)
    est.expire_idle(NOW + AGE + 60.0)
    renewed.expire_idle(NOW + AGE + 60.0)
    assert set(est.margin_bins) == {"1.0"} and est.residuals is None
    assert set(renewed.margin_bins) == {"1.0", "3.5"} and renewed.residuals is False


def test_undated_idle_evidence_starts_ageing_when_first_seen():
    from custom_components.adaptive_comfort.core.park import IDLE_EVIDENCE_MAX_AGE_S as AGE

    est = ParkEstimator()
    for _ in range(8):
        est.update(0.0, False, 2.0)
    assert "seen" not in est.to_dict()  # unchanged store until the clock starts
    est.expire_idle(NOW)
    assert "2.0" in est.margin_bins
    est.seen["2.0"] = NOW + 99 * AGE  # a clock jump cannot protect it
    est.expire_idle(NOW)
    est.expire_idle(NOW + AGE)
    assert "2.0" not in est.margin_bins
