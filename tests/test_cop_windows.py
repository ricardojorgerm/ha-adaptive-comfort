"""Aligned house-COP windows (P1, P2, S8 house side)."""

import pytest

from custom_components.adaptive_comfort.core import cop
from custom_components.adaptive_comfort.core.cop import (
    CopAccumulator,
    CopLedgers,
    Rejection,
    ThermalInterval,
    WindowContext,
    WindowLabels,
)
from custom_components.adaptive_comfort.core.delivery import (
    DeliveryObservation,
    ResponseStatus,
    delivery_status,
)
from custom_components.adaptive_comfort.core.power import HeadActivity
from custom_components.adaptive_comfort.core.thermal_intervals import DeliveryPhase
from custom_components.adaptive_comfort.core.types import (
    MODE_COOL,
    MODE_HEAT,
    STATE_COOLING,
    STATE_FAN_ONLY,
    STATE_HEATING,
    STATE_STANDBY,
)

T0 = 1_700_000_000.0
HEAT_AB = WindowContext(MODE_HEAT, frozenset({"a", "b"}), 2)
NO_LABELS = WindowLabels()


def interval(
    zone: str,
    end: float,
    sensible_w: float,
    *,
    status: ResponseStatus = ResponseStatus.CONSISTENT,
    latent_w: float | None = 0.0,
    span: float = 300.0,
) -> ThermalInterval:
    return ThermalInterval(zone, end - span, end, status, sensible_w, latent_w)


def drive(acc, context, start, end, p_ac, fits=None, labels=NO_LABELS):
    """One sample per minute over [start, end]; ``fits`` maps ts -> intervals."""
    windows = []
    ts = start
    while ts <= end:
        watts = p_ac(ts) if callable(p_ac) else p_ac
        window = acc.observe(ts, context, labels, watts, (fits or {}).get(ts, ()))
        if window is not None:
            windows.append(window)
        ts += 60.0
    return windows


def both_zones(sensible_a, sensible_b, ends):
    return {e: [interval("a", e, sensible_a), interval("b", e, sensible_b)] for e in ends}


FITS_ENDS = (T0 + 600, T0 + 900)


def test_two_complete_zones_close_one_ratio_of_sums_window():
    acc = CopAccumulator()
    windows = drive(acc, HEAT_AB, T0, T0 + 900, 1000.0, both_zones(1500.0, 900.0, FITS_ENDS))
    assert len(windows) == 1
    window = windows[0]
    assert (window.start_ts, window.end_ts) == (T0 + 300, T0 + 900)
    assert window.thermal_wh == pytest.approx(2400.0 * 600 / 3600)
    assert window.electrical_wh == pytest.approx(1000.0 * 600 / 3600)
    assert window.cop == pytest.approx(2.4)
    assert acc.current_cop(T0 + 900) == pytest.approx(2.4)


def test_plan_fixture_stale_sibling_skips_the_whole_sample():
    """§3.1: fresh +600 W, an hour-old -1800 W sibling, 1000 W, both heat at +0.5 K."""
    acc, ledgers = CopAccumulator(), CopLedgers()
    labels = WindowLabels(state="heat|park", depth="heat|+0.5")
    fresh_only = {e: [interval("a", e, 600.0)] for e in (T0 + 600, T0 + 900, T0 + 1200)}
    windows = drive(acc, HEAT_AB, T0, T0 + 2400, 1000.0, fresh_only, labels)
    assert windows == []  # never 0.6 from the fresh zone, never 2.4 from the stale one
    assert acc.current_cop(T0 + 2400) is None
    assert acc.rejections == {Rejection.THERMAL_LAG: 1}
    assert all(not table for table in ledgers.tables.values())


def test_plan_fixture_fresh_opposite_sibling_is_wrong_direction():
    acc = CopAccumulator()
    fits = both_zones(600.0, -1800.0, FITS_ENDS)
    fits[T0 + 600][1] = interval("b", T0 + 600, -1800.0, status=ResponseStatus.WRONG_DIRECTION)
    assert drive(acc, HEAT_AB, T0, T0 + 900, 1000.0, fits) == []
    assert acc.status == Rejection.WRONG_DIRECTION
    assert acc.rejections == {Rejection.WRONG_DIRECTION: 1}


def test_valid_same_depth_window_counts_once_per_key():
    acc, ledgers = CopAccumulator(), CopLedgers()
    labels = WindowLabels(band="mild", state="heat|park", depth="heat|+0.5")
    [window] = drive(acc, HEAT_AB, T0, T0 + 900, 1000.0, both_zones(1500, 900, FITS_ENDS), labels)
    ledgers.file(window)
    ledgers.file(window)  # a replayed window
    assert ledgers.tables["depth"]["heat|+0.5"].windows == 1
    assert ledgers.tables["heads"]["heat|2"].windows == 1
    assert ledgers.tables["banded"]["heat|2|mild"].windows == 1
    assert ledgers.tables["state"]["heat|park"].windows == 1


@pytest.mark.parametrize(
    ("phase", "zone_verdict", "house_rejection"),
    [
        (DeliveryPhase.STARTUP, ResponseStatus.LAG, Rejection.THERMAL_LAG),
        (DeliveryPhase.STEADY, ResponseStatus.WRONG_DIRECTION, Rejection.WRONG_DIRECTION),
    ],
)
def test_house_gate_follows_the_zone_gate_on_the_same_fixture(phase, zone_verdict, house_rejection):
    """S8: one sign check. The same opposite-sign interval, judged by the zone
    gate (``thermal.delivery_status``), is lag in start-up and wrong direction
    later; the house window rejects it for that same reason."""
    sigma, along = 0.2, -1.5  # K/h: passive predictive std; response against heating
    status = delivery_status(along, sigma, phase)
    assert status is zone_verdict
    assert delivery_status(-along, sigma, phase) is ResponseStatus.CONSISTENT
    observation = DeliveryObservation(
        T0 + 300, T0 + 600, MODE_HEAT, phase, status, sensible_w=-1800.0, latent_w=0.0
    )
    acc = CopAccumulator()
    fits = {
        T0 + 600: [
            interval("a", T0 + 600, 600.0),
            ThermalInterval.from_delivery("b", observation, 1),
        ]
    }
    drive(acc, HEAT_AB, T0, T0 + 600, 1000.0, fits)
    assert acc.rejections == {house_rejection: 1}
    assert acc.current_cop(T0 + 600) is None


def test_unobservable_zone_and_undefended_cooling_latent_are_rejected():
    no_basis = CopAccumulator()
    fits = both_zones(1500.0, 900.0, FITS_ENDS)
    fits[T0 + 600][0] = interval("a", T0 + 600, 0.0, status=ResponseStatus.UNAVAILABLE)
    drive(no_basis, HEAT_AB, T0, T0 + 600, 1000.0, fits)
    assert no_basis.rejections == {Rejection.NO_BASIS: 1}

    cool = WindowContext(MODE_COOL, frozenset({"a"}), 1)
    latent = CopAccumulator()
    drive(
        latent,
        cool,
        T0,
        T0 + 600,
        1000.0,
        {T0 + 600: [interval("a", T0 + 600, -2000.0, latent_w=None)]},
    )
    assert latent.rejections == {Rejection.LATENT_UNKNOWN: 1}


def test_cooling_counts_latent_removal_once():
    cool = WindowContext(MODE_COOL, frozenset({"a"}), 1)
    fits = {e: [interval("a", e, -1800.0, latent_w=600.0)] for e in FITS_ENDS}
    [window] = drive(CopAccumulator(), cool, T0, T0 + 900, 1000.0, fits)
    assert window.cop == pytest.approx(2.4)


def test_scaled_from_a_mirrored_zone_delivery():
    observation = DeliveryObservation(
        T0,
        T0 + 300,
        MODE_COOL,
        DeliveryPhase.STEADY,
        ResponseStatus.CONSISTENT,
        sensible_w=-900.0,
        latent_w=-5.0,
    )
    scaled = ThermalInterval.from_delivery("z", observation, 2)
    assert (scaled.sensible_w, scaled.latent_w) == (-1800.0, 0.0)
    undefended = DeliveryObservation(
        T0, T0 + 300, MODE_COOL, DeliveryPhase.STEADY, ResponseStatus.CONSISTENT
    )
    assert ThermalInterval.from_delivery("z", undefended, 1).latent_w is None


def test_conflicting_actions_reject_and_withdraw_the_live_value():
    acc = CopAccumulator()
    drive(acc, HEAT_AB, T0, T0 + 900, 1000.0, both_zones(1500, 900, FITS_ENDS))
    assert acc.current_cop(T0 + 900) is not None
    activities = [HeadActivity("a", 1, STATE_HEATING), HeadActivity("b", 1, STATE_COOLING)]
    context = cop.window_context(MODE_HEAT, activities, manual=False, shed=False)
    assert context is Rejection.CONFLICT
    acc.observe(T0 + 960, context, WindowLabels(), 1000.0)
    assert acc.current_cop(T0 + 960) is None
    published = acc.publication(T0 + 960)
    assert published["status"] == Rejection.CONFLICT
    assert published["historical_cop"] == pytest.approx(2.4)
    assert published["observation_age_s"] == 60
    assert published["estimate"] == "model_scale_dependent"


def test_mode_sample_requires_agreeing_controller_and_plant():
    assert cop.cop_sample_mode(MODE_HEAT, any_heating=True, any_cooling=True) is None
    assert cop.cop_sample_mode(MODE_HEAT, any_heating=False, any_cooling=True) is None
    assert cop.cop_sample_mode(MODE_COOL, any_heating=False, any_cooling=False) is None
    assert cop.cop_sample_mode("off", any_heating=False, any_cooling=True) is None
    assert cop.cop_sample_mode(MODE_COOL, any_heating=False, any_cooling=True) == MODE_COOL
    lagging = [HeadActivity("a", 1, STATE_COOLING)]
    assert cop.window_context(MODE_HEAT, lagging, manual=False, shed=False) is Rejection.IDLE


@pytest.mark.parametrize(
    "other",
    [
        HeadActivity("b", 1, STATE_FAN_ONLY),
        HeadActivity("b", 1, STATE_STANDBY, off_for_s=120.0),  # coil tail still delivering
        HeadActivity("b", 1, STATE_STANDBY, off_for_s=None),
        HeadActivity("b", 1, STATE_STANDBY, off_for_s=900.0, parked=True),  # idle hold
    ],
)
def test_heat_no_interval_observes_makes_the_window_incomplete(other):
    running = HeadActivity("a", 1, STATE_COOLING, depth_k=-0.5)
    context = cop.window_context(MODE_COOL, [running, other], manual=False, shed=False)
    assert context is Rejection.INCOMPLETE


def test_settled_off_zone_is_outside_the_window():
    running = HeadActivity("a", 2, STATE_COOLING, depth_k=0.5, parked=True)
    off = HeadActivity("b", 1, STATE_STANDBY, off_for_s=900.0)
    context = cop.window_context(MODE_COOL, [running, off], manual=False, shed=True)
    assert context == WindowContext(MODE_COOL, frozenset({"a"}), 2, shed=True)


def test_labels_mixed_depths_keep_an_explicit_composite_key():
    activities = [
        HeadActivity("a", 1, STATE_HEATING, depth_k=0.5, parked=True),
        HeadActivity("b", 1, STATE_HEATING, depth_k=-1.0),
    ]
    labels = cop.window_labels(MODE_HEAT, activities, "mild", manual=False)
    assert labels == WindowLabels("mild", "heat|mixed", "heat|+0.5/-1.0")
    unknown = [HeadActivity("a", 1, STATE_HEATING, depth_k=None, parked=True)]
    assert cop.window_labels(MODE_HEAT, unknown, None, manual=False) == WindowLabels(
        None, "heat|park", None
    )
    assert cop.window_labels(MODE_HEAT, activities, "hot", manual=True) == WindowLabels("hot")


def test_a_label_that_changes_inside_a_window_is_not_filed():
    acc, ledgers = CopAccumulator(), CopLedgers()
    fits = both_zones(1500, 900, FITS_ENDS)
    windows = []
    for ts in range(int(T0), int(T0 + 901), 60):
        band = "mild" if ts < T0 + 600 else "warm"
        labels = WindowLabels(band=band, depth="heat|+0.5")
        if (
            w := acc.observe(float(ts), HEAT_AB, labels, 1000.0, fits.get(float(ts), ()))
        ) is not None:
            windows.append(w)
    [window] = windows
    assert window.labels == WindowLabels(None, None, "heat|+0.5")
    ledgers.file(window)
    assert ledgers.tables["banded"] == {}
    assert "heat|2" in ledgers.tables["heads"]


def test_segment_change_resettles_before_a_new_window():
    acc = CopAccumulator()
    drive(acc, HEAT_AB, T0, T0 + 540, 1000.0, both_zones(1500, 900, (T0 + 600,)))
    only_a = WindowContext(MODE_HEAT, frozenset({"a"}), 1)
    early = {T0 + 900: [interval("a", T0 + 900, 1500.0, span=360.0)]}
    assert drive(acc, only_a, T0 + 600, T0 + 900, 1000.0, early) == []
    assert acc.rejections == {Rejection.SEGMENT: 1}  # its fit began before the settle


def test_a_change_inside_the_settle_discards_nothing_admissible():
    acc = CopAccumulator()
    drive(acc, HEAT_AB, T0, T0 + 240, 1000.0)
    only_a = WindowContext(MODE_HEAT, frozenset({"a"}), 1)
    acc.observe(T0 + 300, only_a, NO_LABELS, 1000.0)
    assert acc.rejections == {}  # nothing had been admitted yet
    assert acc.status == cop.ACCUMULATING


def test_unqualified_or_gapped_electrical_restarts_the_window():
    acc = CopAccumulator()
    windows = drive(
        acc,
        HEAT_AB,
        T0,
        T0 + 900,
        lambda ts: None if ts == T0 + 420 else 1000.0,
        both_zones(1500, 900, FITS_ENDS),
    )
    assert windows == [] and acc.rejections == {Rejection.ELECTRICAL: 1}
    gapped = CopAccumulator()
    drive(gapped, HEAT_AB, T0, T0 + 360, 1000.0)
    gapped.observe(T0 + 600, HEAT_AB, WindowLabels(), 1000.0)
    assert gapped.rejections == {Rejection.GAP: 1}


def test_electrical_energy_integrates_trapezoids_over_the_window():
    acc = CopAccumulator()
    [window] = drive(
        acc, HEAT_AB, T0, T0 + 900, lambda ts: 600.0 + (ts - T0), both_zones(1500, 900, FITS_ENDS)
    )
    # Linear ramp: trapezoids are exact (mean of 900 W and 1500 W over 600 s).
    assert window.electrical_wh == pytest.approx(1200.0 * 600 / 3600)


@pytest.mark.parametrize(
    ("p_ac", "sensible", "reason"),
    [(200.0, 500.0, Rejection.LOW_POWER), (1000.0, 6000.0, Rejection.IMPLAUSIBLE)],
)
def test_low_power_and_implausible_windows_are_counted_not_published(p_ac, sensible, reason):
    acc = CopAccumulator()
    assert drive(acc, HEAT_AB, T0, T0 + 900, p_ac, both_zones(sensible, sensible, FITS_ENDS)) == []
    assert acc.rejections == {reason: 1}
    assert acc.status == reason and acc.last is None


def test_live_value_is_a_ratio_of_sums_and_expires():
    acc = CopAccumulator()
    ends = (T0 + 600, T0 + 900, T0 + 1200, T0 + 1500)
    fits = both_zones(1500.0, 900.0, ends[:2]) | both_zones(500.0, 100.0, ends[2:])
    windows = drive(acc, HEAT_AB, T0, T0 + 1500, 1000.0, fits)
    assert [round(w.cop, 2) for w in windows] == [2.4, 0.6]
    assert acc.current_cop(T0 + 1500) == pytest.approx((400.0 + 100.0) / (2 * 1000.0 / 6))
    assert acc.current_cop(T0 + 1500 + cop.WINDOW_MAX_S + 1) is None


def test_replayed_sample_is_ignored():
    acc = CopAccumulator()
    drive(acc, HEAT_AB, T0, T0 + 600, 1000.0, both_zones(1500, 900, (T0 + 600,)))
    before = (acc.status, dict(acc.rejections))
    assert acc.observe(T0 + 600, HEAT_AB, WindowLabels(), None) is None
    assert acc.observe(T0 + 300, HEAT_AB, WindowLabels(), None) is None
    assert (acc.status, acc.rejections) == before
