"""Plan cases (§3.2, §3.3, M1, M2, M5) against the independent oracle house.

The planner never sees the oracle's equations: every candidate is executed on
a private fork through the documented command contract
(``tests/planning_oracle.py``). Assertions are about decisions and their
physical consequences, mirrored between heating and cooling.
"""

from __future__ import annotations

import time

import pytest

from custom_components.adaptive_comfort.core import planning, plant
from custom_components.adaptive_comfort.core.model import ZoneAction
from custom_components.adaptive_comfort.core.planning import (
    Band,
    BandSchedule,
    Family,
    PlanningBudget,
    PlanningContext,
    Stage,
    ZoneContext,
)
from custom_components.adaptive_comfort.core.simulator import (
    COOL,
    HEAT,
    HeadSpec,
    OracleHouse,
    PlantSpec,
    SimRoom,
)
from tests.oracle_harness import CommandAdapter, SimZone
from tests.planning_oracle import (
    OracleForecaster,
    ambient_shift,
    command_delay,
    command_for,
    joint,
    nominal,
)

NOW = 1_000_000.0
MIRROR_SUM = 44.0  # cool frame: T' = 44 - T (outdoor 34 °C mirrors 10 °C)
LIMITS = plant.GuardLimits(min_on_s=900.0, min_off_s=1800.0)
OFF = ZoneAction.off()
GENEROUS = PlanningBudget(deadline_s=60.0, max_rollouts=5000)


def run(depth: float) -> ZoneAction:
    return ZoneAction.condition(depth)


def frame(temp: float, mode: str) -> float:
    """Heating-frame view of a temperature (cool runs are mirrored back)."""
    return MIRROR_SUM - temp if mode == COOL else temp


def far_peak(room: planning.RoomSummary, mode: str) -> float:
    """Highest heating-frame temperature (the lowest one when cooling)."""
    return frame(room.low_c if mode == COOL else room.high_c, mode)


def band_for(lo: float, hi: float, mode: str) -> Band:
    return Band(lo, hi) if mode == HEAT else Band(MIRROR_SUM - hi, MIRROR_SUM - lo)


def rails_for(mode: str) -> Band:
    return band_for(18.8, 26.2, mode)


# --------------------------------------------------------------------------
# §3.3 room: 51 Wh/K, 0.08 1/h, 306 W head, 10 °C outside (34 °C mirrored).
# --------------------------------------------------------------------------

ROOM = SimZone("r", heads=("h",), rooms=("r",))


def plan_room(start: float, mode: str, *, lag_s: float = 0.0) -> OracleHouse:
    room = SimRoom(
        "r",
        k=0.08,
        volume_m3=30.0,
        furniture_factor=5.0,
        internal_gain=0.0,
        solar_amplitude=0.0,
        temp=frame(start, mode),
    )
    head = HeadSpec(
        "h",
        "r",
        capacity_w=306.0,
        min_modulation=0.16,
        coil_wh_per_k=0.6,
        coil_ua_fan_w_per_k=15.0,
        command_delay_s=lag_s,
    )
    unit = PlantSpec(rated_output_w=306.0, start_delay_s=0.0, min_off_s=0.0, ramp_up_tau_s=60.0)
    outside = frame(10.0, mode)
    return OracleHouse([room], [head], unit, ambient=lambda _hour: outside)


def drive_until(house: OracleHouse, zone: SimZone, mode: str, action: ZoneAction, done) -> None:
    adapter = CommandAdapter()
    cmd = command_for(zone.zone_id, mode, action)
    while not done(house):
        for head in zone.heads:
            house.command(head, adapter.translate(cmd, head, house.head_reading(head).internal_c))
        house.advance(60.0)


WEATHER = {"nominal": nominal, "colder": ambient_shift(-1.0), "warmer": ambient_shift(1.0)}


def room_context(house: OracleHouse, mode: str, *, current, baseline, demand, chase, clock, unit):
    zone = ZoneContext(
        zone_id="r",
        n_rooms=1,
        temp_c=house.room_sensor_level("r"),
        bands=BandSchedule.constant(band_for(21.4, 22.6, mode)),
        occupied=True,
        demand=demand,
        current=current,
        baseline=baseline,
        clock=clock,
        chase_floor_k=chase,
        stages=frozenset(Stage),
    )
    return PlanningContext(
        now_ts=NOW,
        direction=mode,
        zones=(zone,),
        rails=rails_for(mode),
        limits=LIMITS,
        plant_clock=unit,
        coil_dry_s=1800.0,
        energy_trusted=True,
    )


def start_veto(mode: str) -> planning.PlanResult:
    """§3.2/M1: 22.45 °C, in band and drifting toward the lower edge (heat frame)."""
    house = plan_room(22.45, mode)
    ctx = room_context(
        house,
        mode,
        current=OFF,
        baseline=run(-1.5),
        demand=True,
        chase=-1.5,
        clock=plant.ZoneClock(False, NOW - 7200.0),
        unit=plant.PlantClock(),
    )
    return planning.plan(ctx, OracleForecaster(house, [ROOM], WEATHER), budget=GENEROUS)


@pytest.mark.parametrize("mode", [HEAT, COOL])
def test_full_start_is_vetoed_when_waiting_is_safe(mode):
    result = start_veto(mode)
    assert result.first_actions["r"] == OFF
    assert result.chosen.family is Family.DEFERRED_START
    chosen = result.score()
    strong_start = result.score(result.baseline)
    # The baseline's full-output minimum run overshoots the far edge.
    assert far_peak(strong_start.rooms["r"], mode) > 22.6 + 0.3
    assert strong_start.worst_room_kh > chosen.worst_room_kh + planning.COMFORT_TOLERANCE_KH
    assert result.baseline.candidate_id in result.ranked.rejections
    # Pure coasting is not the answer either: the room would leave its band.
    coast = next(c for c in result.candidates.values() if c.family is Family.INACTION)
    assert result.score(coast).worst_room_kh > chosen.worst_room_kh


def test_start_veto_mirrors_between_heating_and_cooling():
    heat, cool = start_veto(HEAT), start_veto(COOL)
    assert heat.chosen.candidate_id == cool.chosen.candidate_id
    assert heat.evaluations.keys() == cool.evaluations.keys()
    for cid, ev in heat.evaluations.items():
        # Runaway paths reach the oracle's device setpoint limits (16-30 °C),
        # which are not symmetric about the 22 °C mirror point.
        if ev.score is None or ev.score.worst_room_kh > 1.0:
            continue
        assert cool.evaluations[cid].score.worst_room_kh == pytest.approx(
            ev.score.worst_room_kh, abs=1e-6
        )


def running_at_22_1(mode: str, lag_s: float) -> tuple[OracleHouse, planning.PlanningContext]:
    """§3.3 second group: full output until the room reaches 22.1 °C (heat frame)."""
    house = plan_room(21.3, mode, lag_s=lag_s)
    drive_until(
        house, ROOM, mode, run(-1.5), lambda h: frame(h.room_sensor_level("r"), mode) >= 22.1
    )
    ctx = room_context(
        house,
        mode,
        current=run(-1.5),
        baseline=run(-1.5),
        demand=False,
        chase=-1.5,
        clock=plant.ZoneClock(True, NOW - 3600.0),
        unit=plant.PlantClock(compress_since=NOW - 3600.0),
    )
    return house, ctx


@pytest.mark.parametrize("mode", [HEAT, COOL])
def test_slow_delivery_stops_early_instead_of_finishing_the_run(mode):
    house, ctx = running_at_22_1(mode, lag_s=9 * 60.0)
    result = planning.plan(ctx, OracleForecaster(house, [ROOM], WEATHER), budget=GENEROUS)
    assert result.first_actions["r"] == OFF
    assert result.deviates
    # Residual delivery still carries the room upward after the stop.
    assert far_peak(result.score().rooms["r"], mode) > 22.1


@pytest.mark.parametrize("mode", [HEAT, COOL])
def test_longer_runs_to_finish_a_cycle_are_rejected_for_the_peak(mode):
    house, ctx = running_at_22_1(mode, lag_s=0.0)
    result = planning.plan(ctx, OracleForecaster(house, [ROOM], WEATHER), budget=GENEROUS)
    chosen_peak = far_peak(result.score().rooms["r"], mode)
    for cid, ev in result.evaluations.items():
        cand = result.candidates[cid]
        option = cand.options["r"]
        if option.family is Family.CONTINUE and option.extension_s in (900.0, 2700.0):
            assert ev.score is not None
            assert far_peak(ev.score.rooms["r"], mode) > chosen_peak
            assert cid in result.ranked.rejections


# --------------------------------------------------------------------------
# M5: the 10 Dec East helper. West (two mirrored heads, one sensor) is hot;
# East is comfortable and would lose its margin while serving West.
# --------------------------------------------------------------------------

WEST = SimZone("west", heads=("bed", "office"), rooms=("bed", "office"))
EAST = SimZone("east", heads=("living",), rooms=("living",))


def fabric_room(name: str, area: float, k: float, temp: float) -> SimRoom:
    room = SimRoom(
        name, k=k, volume_m3=area * 2.8, temp=temp, solar_amplitude=0.0, internal_gain=0.0
    )
    room.mass_wh_per_k = 25.0 * room.c_eff_wh_per_k
    room.mass_ua_w_per_k = 10.0 * room.c_eff_wh_per_k
    return room


def west_east_house(temps: dict[str, float], outside: float, *, aux: float | None = None):
    rooms = [
        fabric_room("bed", 9.0, 0.8, temps["bed"]),
        fabric_room("office", 9.0, 0.9, temps["office"]),
        fabric_room("living", 21.0, 0.35, temps["living"]),
    ]
    links = [("bed", "office", 8.0), ("bed", "living", 12.0), ("office", "living", 6.0)]
    if aux is not None:  # unconditioned bathroom: an auxiliary node, not a zone
        rooms.append(fabric_room("bath", 5.0, 0.6, aux))
        links.append(("bath", "living", 10.0))
    heads = [HeadSpec("bed", "bed", 2500.0), HeadSpec("office", "office", 2500.0)]
    heads.append(HeadSpec("living", "living", 3500.0))
    return OracleHouse(
        rooms, heads, PlantSpec(), links=links, ambient=lambda _h: outside, start_hour=18.0
    )


def zone_ctx(zid, n_rooms, temp, band, *, current, baseline, demand, since, chase=-1.0):
    return ZoneContext(
        zone_id=zid,
        n_rooms=n_rooms,
        temp_c=temp,
        bands=BandSchedule.constant(band),
        occupied=True,
        demand=demand,
        current=current,
        baseline=baseline,
        clock=plant.ZoneClock(current.running, since),
        chase_floor_k=chase,
        stages=frozenset(Stage),
    )


def east_helper_case():
    house = west_east_house({"bed": 24.6, "office": 24.8, "living": 22.0}, outside=16.0)
    drive_until(house, WEST, COOL, run(-1.0), lambda h: h.t_s >= 180.0)
    west = zone_ctx(
        "west",
        2,
        house.room_sensor_level("bed"),
        Band(21.7, 22.9),
        current=run(-1.0),
        baseline=run(-1.0),
        demand=True,
        since=NOW - 180.0,
    )
    east = zone_ctx(
        "east",
        1,
        house.room_sensor_level("living"),
        Band(21.4, 22.6),
        current=OFF,
        baseline=run(-1.0),  # the policy recruited East as a cooling helper
        demand=False,
        since=NOW - 7200.0,
    )
    ctx = PlanningContext(
        now_ts=NOW,
        direction=COOL,
        zones=(west, east),
        rails=Band(18.8, 26.2),
        limits=LIMITS,
        plant_clock=plant.PlantClock(compress_since=NOW - 180.0),
        coil_dry_s=1800.0,
        energy_trusted=True,
    )
    variants = {"nominal": nominal, "colder": ambient_shift(-1.5), "warmer": ambient_shift(1.5)}
    return house, ctx, OracleForecaster(house, [WEST, EAST], variants)


def east_chase_s(cand: planning.Candidate) -> float:
    """Seconds East is commanded to chase (negative depth) for West's sake."""
    steps = cand.schedules["east"]
    ends = [s.at_s for s in steps[1:]] + [float("inf")]
    return sum(
        end - s.at_s
        for s, end in zip(steps, ends, strict=True)
        if s.action.running and s.action.depth_k < 0.0
    )


def test_helper_must_pass_its_own_comfort_test():
    _house, ctx, model = east_helper_case()
    result = planning.plan(ctx, model, budget=GENEROUS)
    assert result.first_actions["east"] == OFF
    assert result.score().rooms["east"].low_c >= 21.4
    helped = {
        cid: ev
        for cid, ev in result.evaluations.items()
        if ev.score is not None and "east" in planning.helper_zones(ctx, result.candidates[cid])
    }
    # 10 Dec: a sustained chase helper drags East below its own band.
    sustained = [ev for cid, ev in helped.items() if east_chase_s(result.candidates[cid]) >= 900.0]
    assert sustained
    for ev in sustained:
        assert not ev.feasible
        assert ev.invalid_reason == "helper_harms_own_room:east"
        assert ev.score.rooms["east"].low_c < 21.4
    # Any help that survives keeps East as comfortable as not helping.
    for ev in helped.values():
        if ev.feasible:
            assert ev.score.rooms["east"].worst_kh <= planning.COMFORT_TOLERANCE_KH


def test_helper_rejection_does_not_cost_the_served_room():
    _house, ctx, model = east_helper_case()
    result = planning.plan(ctx, model, budget=GENEROUS)
    west_alone = result.score().rooms["west"].worst_kh
    helped = [
        ev.score.rooms["west"].worst_kh
        for cid, ev in result.evaluations.items()
        if ev.score is not None and east_chase_s(result.candidates[cid]) >= 900.0
    ]
    assert helped
    # Help barely moves West: refusing it sacrifices nothing beyond uncertainty.
    spread = result.score().weighted_spread_kh
    assert min(helped) >= west_alone - spread - planning.COMFORT_TOLERANCE_KH


# --------------------------------------------------------------------------
# Realistic house: mirrored West, East and an auxiliary bathroom node.
# --------------------------------------------------------------------------


def winter_morning():
    house = west_east_house({"bed": 20.6, "office": 20.2, "living": 21.9}, outside=8.0, aux=19.0)
    west = zone_ctx(
        "west",
        2,
        house.room_sensor_level("bed"),
        Band(21.4, 22.6),
        current=OFF,
        baseline=run(-1.0),
        demand=True,
        since=NOW - 7200.0,
    )
    east = zone_ctx(
        "east",
        1,
        house.room_sensor_level("living"),
        Band(21.4, 22.6),
        current=OFF,
        baseline=OFF,
        demand=False,
        since=NOW - 7200.0,
    )
    ctx = PlanningContext(
        now_ts=NOW,
        direction=HEAT,
        zones=(west, east),
        rails=Band(18.8, 26.2),
        limits=LIMITS,
        plant_clock=plant.PlantClock(),
        coil_dry_s=1800.0,
        energy_trusted=True,
        fan_assist=True,
    )
    variants = {
        "nominal": nominal,
        "colder_slow": joint(ambient_shift(-1.5), command_delay(180.0)),
        "warmer": ambient_shift(1.5),
    }
    return house, ctx, OracleForecaster(house, [WEST, EAST], variants)


def test_realistic_house_plan_is_bounded_pure_and_sacrifices_no_room():
    house, ctx, model = winter_morning()
    before = (house.t_s, {r: house.air_c(r) for r in house.rooms}, len(house.history))
    started = time.perf_counter()
    result = planning.plan(ctx, model, budget=PlanningBudget(deadline_s=30.0))
    elapsed = time.perf_counter() - started
    assert (house.t_s, {r: house.air_c(r) for r in house.rooms}, len(house.history)) == before
    assert result.fallback is None and not result.stats.truncated
    assert result.stats.rollouts <= PlanningBudget().max_rollouts
    assert len(result.grid_s) <= planning.GRID_MAX_POINTS
    assert result.stats.enumerated <= planning.MAX_POOL
    assert elapsed < 30.0
    # Ranking end to end: no room ends worse than under the baseline policy.
    reference = min(
        (ev for ev in result.evaluations.values() if ev.feasible and ev.is_baseline),
        key=lambda ev: ev.score.worst_room_kh,
    )
    for zid in ("west", "east"):
        assert result.score().room_worst(zid) <= (
            reference.score.room_worst(zid) + planning.COMFORT_TOLERANCE_KH
        )
    # The cold mirrored zone is served.
    assert result.first_actions["west"].running
    again = planning.plan(ctx, model, budget=PlanningBudget(deadline_s=30.0))
    assert again.plan_id == result.plan_id
    assert result.diagnostics()["plan_id"] == result.plan_id
