"""Independent simulation oracle and closed-loop scorecards (plan §§3.3, 11, 12).

1. Oracle physics: conservation, equilibrium, step and sampling
   invariance, delay, post-run tail, hysteretic duty, shared-plant
   saturation and direction arbitration, defrost, sensor bias.
2. Plan §3.3 on the oracle: gentle vs full start and delayed stop, mirrored
   heat/cool. These are facts about the oracle's physics under fixed
   open-loop schedules, not claims about any controller.
3. The real ``controller.tick`` in heat and cool, with per-zone scorecards
   and deterministic perturbations. Assertions are integrity contracts
   (direction, guards, accounting, improvement over doing nothing, physical
   direction of a sensor bias); efficiency or comfort benefits that the
   current controller does not demonstrably deliver are reported, not
   asserted.
"""

from __future__ import annotations

import ast
import itertools
import random
from pathlib import Path

import pytest

from custom_components.adaptive_comfort.core import controller, simulator
from custom_components.adaptive_comfort.core.simulator import (
    COOL,
    HEAT,
    OFF,
    HeadCommand,
    HeadSpec,
    OracleHouse,
    PlantSpec,
    SensorSpec,
    SimRoom,
    ThermalNetwork,
    sinusoidal_outdoor,
)
from custom_components.adaptive_comfort.core.types import Settings
from tests.oracle_harness import (
    CONDITIONING,
    ClosedLoop,
    CommandAdapter,
    HouseScore,
    OracleForecast,
    SimZone,
    ZoneEdge,
    band_at,
    cold_start,
    post_stop_excursion,
    score_room,
)

MIN = 60.0
HOUR = 3600.0


def _room(name: str, temp: float, *, k: float = 0.08, volume: float = 30.0, **kw) -> SimRoom:
    """Envelope-only room (no gains unless given)."""
    kw.setdefault("internal_gain", 0.0)
    kw.setdefault("solar_amplitude", 0.0)
    return SimRoom(name, k=k, volume_m3=volume, temp=temp, **kw)


def _constant(value: float):
    return lambda hour: value


def _run_drive(house: OracleHouse, head: str, mode: str, schedule, minutes: int) -> None:
    """Open-loop: per-minute drive fraction (0 = off), commanded on change."""
    last = None
    for minute in range(minutes):
        drive = schedule(minute)
        if drive != last:
            house.command(head, HeadCommand(mode, drive=drive) if drive > 0 else HeadCommand(OFF))
            last = drive
        house.advance(MIN)


# =========================================================================== 1. oracle physics


def test_oracle_imports_nothing_from_the_integration():
    """The oracle must stay independent of the model and planner it judges."""
    tree = ast.parse(Path(simulator.__file__).read_text())
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0, "relative import in the oracle"
            imported.add((node.module or "").split(".")[0])
    assert imported <= {"__future__", "copy", "math", "random", "collections", "dataclasses"}


def test_network_conserves_energy_of_a_closed_pair():
    net = ThermalNetwork()
    net.add_node("a", 50.0, 26.0)
    net.add_node("b", 150.0, 18.0)
    before = net.stored_wh()
    for _ in range(600):
        net.step(0.05, [("a", "b", 40.0)], {}, {})
    assert net.stored_wh() == pytest.approx(before, abs=1e-9)
    mean = (50.0 * 26.0 + 150.0 * 18.0) / 200.0
    assert net.temp["a"] == pytest.approx(mean, abs=1e-6)
    assert net.temp["b"] == pytest.approx(mean, abs=1e-6)


def test_equilibrium_is_constant_and_steady_state_matches_analytic():
    """No drive: a house at outdoor temperature stays; a gain sets T_out + Q/UA."""
    rooms = [_room("a", 12.0, mass_wh_per_k=800.0, mass_ua_w_per_k=300.0), _room("b", 12.0)]
    house = OracleHouse(rooms, links=[("a", "b", 20.0)], ambient=_constant(12.0))
    house.advance(6 * HOUR)
    assert house.air_c("a") == pytest.approx(12.0, abs=1e-9)
    assert house.mass_c("a") == pytest.approx(12.0, abs=1e-9)

    gain = _room("g", 12.0, k=0.5, internal_gain=0.5)  # gain in K/h of its air capacity
    house = OracleHouse([gain], ambient=_constant(12.0), max_substep_s=600.0)
    house.advance(72 * HOUR)
    expected = 12.0 + gain.gain_w(0.0) / gain.ua_out_w_per_k
    assert house.air_c("g") == pytest.approx(expected, abs=1e-3)


def test_mass_gives_fast_then_slow_response_without_changing_steady_state():
    def drop(mass: bool) -> tuple[float, float]:
        kw = {"mass_wh_per_k": 1500.0, "mass_ua_w_per_k": 400.0} if mass else {}
        house = OracleHouse([_room("r", 22.0, k=0.6, **kw)], ambient=_constant(10.0))
        house.advance(10 * MIN)
        early = 22.0 - house.air_c("r")
        house.advance(50 * MIN)
        return early, 22.0 - house.air_c("r") - early

    early_light, later_light = drop(mass=False)
    early_heavy, later_heavy = drop(mass=True)
    assert early_heavy < early_light  # storage slows the air node
    assert later_heavy < early_heavy * 5  # slow tail: 50 min loses < 5x the first 10 min
    assert later_light > early_light  # single node keeps its exponential pace


def _cycling_house(max_substep_s: float = 10.0, seed: int = 0) -> OracleHouse:
    room = _room("r", 20.0, k=0.5, mass_wh_per_k=600.0, mass_ua_w_per_k=250.0)
    head = HeadSpec("h", "r", capacity_w=2500.0)
    house = OracleHouse(
        [room], [head], PlantSpec(), ambient=_constant(8.0), seed=seed, max_substep_s=max_substep_s
    )
    house.command("h", HeadCommand(HEAT, setpoint_c=24.0))
    return house


def test_halving_the_integration_step_changes_little():
    coarse, fine = _cycling_house(10.0), _cycling_house(5.0)
    coarse.advance(3 * HOUR)
    fine.advance(3 * HOUR)
    assert abs(coarse.air_c("r") - fine.air_c("r")) < 0.05
    assert abs(coarse.energy_wh - fine.energy_wh) / fine.energy_wh < 0.02
    assert abs(coarse.thermo_starts("h") - fine.thermo_starts("h")) <= 1


def test_irregular_sampling_does_not_change_the_physics():
    regular, irregular = _cycling_house(), _cycling_house()
    for _ in range(180):
        regular.advance(MIN)
    rng = random.Random(3)
    remaining = 3 * HOUR
    while remaining > 0:
        step = min(rng.uniform(1.0, 400.0), remaining)
        irregular.advance(step)
        remaining -= step
    assert irregular.t_s == pytest.approx(regular.t_s)
    assert abs(regular.air_c("r") - irregular.air_c("r")) < 0.05
    assert abs(regular.energy_wh - irregular.energy_wh) / regular.energy_wh < 0.02
    assert abs(regular.compressor_starts - irregular.compressor_starts) <= 1


def test_runs_are_deterministic_and_noise_only_touches_readings():
    def run(seed: int) -> tuple[list[float], float]:
        room = _room("r", 21.0)
        house = OracleHouse(
            [room], sensors={"r": SensorSpec(noise_k=0.2)}, ambient=_constant(5.0), seed=seed
        )
        readings = []
        for _ in range(30):
            house.advance(MIN)
            readings.append(house.room_reading("r"))
        return readings, house.air_c("r")

    assert run(1) == run(1)
    assert run(1)[0] != run(2)[0]
    assert run(1)[1] == run(2)[1]


def test_room_sensor_has_offset_lag_and_resolution():
    house = OracleHouse(
        [_room("r", 20.0)],
        sensors={"r": SensorSpec(offset_k=0.4, tau_s=300.0, resolution_k=0.1)},
        ambient=_constant(20.0),
    )
    assert house.room_reading("r") == pytest.approx(20.4)
    house.net.temp["r.air"] = 22.0  # instantaneous step of the true air
    house.advance(1.0)
    assert house.room_reading("r") < 20.6  # still lagging
    house.advance(30 * MIN)
    reading = house.room_reading("r")
    assert reading == pytest.approx(round(house.air_c("r") + 0.4, 1), abs=1e-9)
    assert abs(reading * 10 - round(reading * 10)) < 1e-9


def _single_head(*, command_delay_s: float = 0.0, start_delay_s: float = 120.0, ambient=10.0):
    room = _room("r", 20.0, k=0.3, mass_wh_per_k=1000.0, mass_ua_w_per_k=400.0)
    head = HeadSpec("h", "r", capacity_w=2500.0, command_delay_s=command_delay_s)
    plant = PlantSpec(start_delay_s=start_delay_s)
    return OracleHouse([room], [head], plant, ambient=_constant(ambient))


def _first_response_s(house: OracleHouse, threshold_k: float = 0.05) -> float:
    house.command("h", HeadCommand(HEAT, drive=1.0))
    passive = house.passive_fork()
    while house.air_c("r") - passive.air_c("r") < threshold_k:
        house.advance(10.0)
        passive.advance(10.0)
    return house.t_s


def test_response_waits_for_command_and_start_delays():
    prompt = _first_response_s(_single_head(start_delay_s=0.0))
    delayed = _first_response_s(_single_head(command_delay_s=180.0, start_delay_s=120.0))
    assert delayed - prompt >= 300.0 - 10.0
    late = _single_head(command_delay_s=180.0, start_delay_s=120.0)
    late.command("h", HeadCommand(HEAT, drive=1.0))
    late.advance(170.0)
    assert late.head_reading("h").mode == OFF  # not yet acknowledged
    late.advance(20.0)
    assert late.head_reading("h").mode == HEAT
    assert late.plant_phase == "starting"


def test_energy_balance_closes_across_shutdown_and_tail_is_delivered():
    house = _single_head()
    house.command("h", HeadCommand(HEAT, drive=1.0))
    house.advance(40 * MIN)
    coils_at_stop = house.coil_c("h")
    delivered_at_stop = house.delivered_wh["r"]
    lift = coils_at_stop - house.air_c("r")
    assert lift > 15.0  # hot coil while heating
    house.command("h", HeadCommand(OFF))
    house.advance(30 * MIN)
    spec_c = house.heads["h"].spec.coil_wh_per_k
    tail = house.delivered_wh["r"] - delivered_at_stop
    # No injection after stop: everything the room gets came out of the coil.
    assert tail == pytest.approx(spec_c * (coils_at_stop - house.coil_c("h")), rel=1e-9)
    assert tail > 0.8 * spec_c * lift
    # Whole-run balance: plant heat = room delivery + coil storage change.
    assert house.plant_thermal_wh == pytest.approx(
        house.delivered_wh["r"] + spec_c * (house.coil_c("h") - 20.0), rel=1e-9
    )


def test_passive_fork_keeps_the_remaining_delivery_tail():
    house = _single_head()
    house.command("h", HeadCommand(HEAT, drive=1.0))
    house.advance(30 * MIN)
    free = house.passive_fork()
    before = free.delivered_wh["r"]
    free.advance(5 * MIN)
    assert free.delivered_wh["r"] > before + 10.0
    assert free.plant_thermal_wh == house.plant_thermal_wh  # no new drive


def test_light_load_cycles_through_hysteresis_and_closes_the_energy_balance():
    room = _room("r", 21.0, k=0.25)
    head = HeadSpec("h", "r", capacity_w=2500.0, min_modulation=0.35)
    house = OracleHouse([room], [head], PlantSpec(), ambient=_constant(14.0))
    house.command("h", HeadCommand(HEAT, setpoint_c=22.0))
    house.advance(3 * HOUR)  # settle
    mark = len(house.history) - 1
    delivered0, starts0, air0 = house.delivered_wh["r"], house.compressor_starts, house.air_c("r")
    house.advance(6 * HOUR)
    window = house.history[mark:]
    # Backward Euler uses end-of-step temperatures, so the right Riemann sum is exact.
    loss_wh = sum(
        room.ua_out_w_per_k * (s.air["r"] - 14.0) * (s.t_s - prev.t_s) / HOUR
        for prev, s in itertools.pairwise(window)
    )
    delivered = house.delivered_wh["r"] - delivered0
    stored = room.c_eff_wh_per_k * (house.air_c("r") - air0)
    assert delivered - loss_wh == pytest.approx(stored, abs=1e-6)
    assert house.compressor_starts - starts0 >= 6  # 875 W floor against a ~80 W load
    # On average the duty cycle delivers the load; the residual is the sawtooth's stored heat.
    assert delivered == pytest.approx(loss_wh, rel=0.1)


def test_shared_plant_saturates_and_splits_by_request():
    rooms = [_room(n, 20.0, k=0.5, volume=v) for n, v in (("a", 30.0), ("b", 30.0), ("c", 60.0))]
    heads = [HeadSpec("a", "a", 2500.0), HeadSpec("b", "b", 2500.0), HeadSpec("c", "c", 5000.0)]
    plant = PlantSpec(rated_output_w=4500.0, derate_per_k=0.0)  # isolate saturation
    house = OracleHouse(rooms, heads, plant, ambient=_constant(10.0))
    for name in ("a", "b", "c"):
        house.command(name, HeadCommand(HEAT, drive=1.0))
    house.advance(20 * MIN)
    start = dict(house.delivered_wh), house.plant_thermal_wh
    house.advance(10 * MIN)
    rate = (house.plant_thermal_wh - start[1]) * 6.0
    assert rate == pytest.approx(4500.0, rel=0.02)  # 10 kW asked, capacity delivered
    share = {n: house.delivered_wh[n] - start[0][n] for n in ("a", "b", "c")}
    assert share["a"] == pytest.approx(share["b"], rel=0.02)
    assert share["c"] == pytest.approx(2.0 * share["a"], rel=0.05)


def test_one_direction_per_plant_and_reversal_is_counted():
    rooms = [_room("w", 25.0, k=0.3), _room("e", 19.0, k=0.3)]
    heads = [HeadSpec("w", "w"), HeadSpec("e", "e")]
    house = OracleHouse(rooms, heads, PlantSpec(min_off_s=180.0), ambient=_constant(10.0))
    house.command("e", HeadCommand(HEAT, drive=1.0))
    house.advance(MIN)
    house.command("w", HeadCommand(COOL, drive=1.0))
    house.advance(20 * MIN)
    assert house.plant_mode == HEAT
    assert house.head_reading("w").action == "idle"
    assert house.delivered_wh["w"] > -1.0  # no cooling reached the cooled room
    assert house.conflict_s == pytest.approx(20 * MIN, abs=1.0)
    assert house.reversals == 0
    house.command("e", HeadCommand(OFF))
    house.advance(2 * MIN)
    assert house.plant_phase == "idle"  # anti-short-cycle holds the reversal
    house.advance(10 * MIN)
    assert house.plant_mode == COOL and house.reversals == 1
    assert house.delivered_wh["w"] < -100.0


def test_defrost_interrupts_heating_only_in_the_cold():
    def run(ambient: float) -> OracleHouse:
        house = _single_head(ambient=ambient)
        house.command("h", HeadCommand(HEAT, drive=1.0))
        house.advance(2 * HOUR)
        return house

    assert run(10.0).defrosts == 0
    house = _single_head(ambient=0.0)
    house.command("h", HeadCommand(HEAT, drive=1.0))
    defrost_delivery_w, running_probe, defrost_probe, coil_drop = [], [], [], []
    for _ in range(2 * 360):
        before_phase, delivered = house.plant_phase, house.delivered_wh["r"]
        coil = house.coil_c("h")
        house.advance(10.0)
        if before_phase == house.plant_phase == "defrost":
            coil_drop.append(coil - house.coil_c("h"))
            defrost_delivery_w.append((house.delivered_wh["r"] - delivered) * 360.0)
            defrost_probe.append(house.outdoor_reading())  # ambient is 0 °C
            assert house.electrical_w > house.plant.spec.standby_w
            assert house.head_reading("h").action == "heating"  # reported as heating
        elif before_phase == house.plant_phase == "running" and house.defrosts == 0:
            running_probe.append(house.outdoor_reading())
    assert house.defrosts == 2  # 2 h of running at a 45 min interval
    # Fan stopped: only still-air conduction from the coil while it is pulled cold.
    assert max(defrost_delivery_w) < 0.05 * house.heads["h"].spec.capacity_w
    assert sum(coil_drop) > 2 * 10.0  # two defrosts, each chilling the coil > 10 K
    assert max(running_probe[len(running_probe) // 2 :]) < -1.0  # heating chills the probe
    assert defrost_probe[-1] > 1.0  # defrost warms it


def test_head_and_outdoor_sensors_carry_equipment_bias():
    def phase_offsets(mode: str, ambient: float) -> tuple[float, float, float, float]:
        house = _single_head(ambient=ambient)
        quiet = house.outdoor_reading()
        house.command("h", HeadCommand(mode, drive=1.0))
        house.advance(30 * MIN)
        running_head = house.head_reading("h").internal_c - house.air_c("r")
        running_probe = house.outdoor_reading() - quiet
        house.command("h", HeadCommand(OFF))
        house.advance(40 * MIN)
        after_head = house.head_reading("h").internal_c - house.air_c("r")
        after_probe = house.outdoor_reading() - quiet
        return running_head, running_probe, after_head, after_probe

    heat = phase_offsets(HEAT, 10.0)
    cool = phase_offsets(COOL, 32.0)
    assert heat[0] > 2.0 and cool[0] < -2.0  # coil contaminates the internal sensor
    assert heat[1] <= -1.5 and cool[1] >= 1.0  # outdoor probe moves with compression
    for after_head, after_probe in ((heat[2], heat[3]), (cool[2], cool[3])):
        assert abs(after_head) < 0.3 and abs(after_probe) <= 0.5  # relaxes after stop
    quiet = _single_head()
    before = quiet.outdoor_reading()
    quiet.advance(HOUR)
    assert quiet.outdoor_reading() == before


# =========================================================================== 2. plan §3.3

BAND = (21.4, 22.6)
MIRROR_SUM = 44.0  # cool case: T' = 44 - T, outdoor 34 °C, same band


def _plan_room_house(start: float, lag_min: float, mode: str) -> OracleHouse:
    """Plan §3.3 room: 51 Wh/K, 0.08 1/h, 306 W full output, no mass."""
    cool = mode == COOL
    room = _room("r", MIRROR_SUM - start if cool else start, furniture_factor=5.0)
    head = HeadSpec(
        "h",
        "r",
        capacity_w=306.0,
        min_modulation=0.16,
        coil_wh_per_k=0.6,
        coil_ua_fan_w_per_k=15.0,
        command_delay_s=lag_min * MIN,
    )
    plant = PlantSpec(rated_output_w=306.0, start_delay_s=0.0, min_off_s=0.0, ramp_up_tau_s=60.0)
    ambient = MIRROR_SUM - 10.0 if cool else 10.0
    return OracleHouse([room], [head], plant, ambient=_constant(ambient))


def _heat_frame(house: OracleHouse, mode: str) -> list[float]:
    """Room trajectory in the heating frame (cool runs are mirrored back)."""
    return [MIRROR_SUM - s.air["r"] if mode == COOL else s.air["r"] for s in house.history]


def _outcome(house: OracleHouse, mode: str) -> dict[str, float]:
    frame = _heat_frame(house, mode)
    mirrored = [
        simulator.Sample(s.t_s, {"r": t}, s.electrical_w)
        for s, t in zip(house.history, frame, strict=True)
    ]
    score = score_room(mirrored, "r", lambda _t: BAND, 22.0)
    return {
        "kh": score.kh_outside,
        "peak": score.peak_k,
        "max_c": max(frame),
        # Electrical Wh of this branch only (a fork's history starts at the fork).
        "wh": sum(s.electrical_w * (s.t_s - p.t_s) / HOUR for p, s in itertools.pairwise(mirrored)),
    }


START_CANDIDATES = {
    "off": lambda m: 0.0,
    "full_15": lambda m: 1.0 if m < 15 else 0.0,
    "gentle_now": lambda m: 0.16,
    "wait_30_gentle": lambda m: 0.16 if m >= 30 else 0.0,
}


def _rank(outcomes: dict[str, dict[str, float]]) -> list[str]:
    """Plan §3.3 ranking: integrated discomfort, then peak, then Wh."""
    return sorted(
        outcomes,
        key=lambda n: (
            round(outcomes[n]["kh"], 4),
            round(outcomes[n]["peak"], 3),
            outcomes[n]["wh"],
        ),
    )


@pytest.mark.parametrize("lag_min", [0, 3, 9])
def test_gentle_after_waiting_beats_a_full_burst_at_any_delay(lag_min):
    outcomes = {}
    for name, schedule in START_CANDIDATES.items():
        house = _plan_room_house(22.45, lag_min, HEAT)
        _run_drive(house, "h", HEAT, schedule, 90)
        outcomes[name] = _outcome(house, HEAT)
    assert outcomes["off"]["kh"] > 0.03  # coasting leaves the band
    assert outcomes["full_15"]["max_c"] > BAND[1] + 0.3  # the burst overshoots
    assert outcomes["gentle_now"]["kh"] == 0.0
    assert outcomes["wait_30_gentle"]["kh"] == 0.0
    assert outcomes["wait_30_gentle"]["wh"] < outcomes["gentle_now"]["wh"]
    assert _rank(outcomes)[0] == "wait_30_gentle"


def _warm_running_house(lag_min: float, mode: str) -> OracleHouse:
    """Running at full output when the room (heat frame) reaches 22.1 °C."""
    house = _plan_room_house(21.3, lag_min, mode)
    house.command("h", HeadCommand(mode, drive=1.0))
    while _heat_frame(house, mode)[-1] < 22.1:
        house.advance(10.0)
    return house


STOP_CANDIDATES = {
    "stop_now": lambda m: 0.0,
    "hold_gentle": lambda m: 0.16,
    "full_5_then_stop": lambda m: 1.0 if m < 5 else 0.0,
    "full_10_then_stop": lambda m: 1.0 if m < 10 else 0.0,
}


def _stop_outcomes(lag_min: float, mode: str) -> dict[str, dict[str, float]]:
    running = _warm_running_house(lag_min, mode)
    outcomes = {}
    for name, schedule in STOP_CANDIDATES.items():
        branch = running.fork()
        _run_drive(branch, "h", mode, schedule, 90)
        outcomes[name] = _outcome(branch, mode)
    return outcomes


@pytest.mark.parametrize("lag_min", [0, 3, 9])
def test_stop_keeps_rising_and_later_stops_peak_higher(lag_min):
    outcomes = _stop_outcomes(lag_min, HEAT)
    peaks = [outcomes[n]["max_c"] for n in ("stop_now", "full_5_then_stop", "full_10_then_stop")]
    assert peaks == sorted(peaks) and peaks[0] < peaks[-1] - 0.2
    assert outcomes["stop_now"]["max_c"] > 22.1  # residual delivery after the stop


def test_delay_decides_between_gentle_hold_and_immediate_stop():
    prompt, slow = _stop_outcomes(0, HEAT), _stop_outcomes(9, HEAT)
    assert _rank(prompt)[0] == "hold_gentle"
    assert _rank(slow)[0] == "stop_now"
    # With a 9 min delay even an immediate stop overshoots: the decision was due earlier.
    assert slow["stop_now"]["max_c"] > BAND[1]
    assert prompt["stop_now"]["max_c"] < BAND[1]


@pytest.mark.parametrize("lag_min", [0, 9])
def test_mirrored_cooling_reproduces_heating_costs(lag_min):
    for name, schedule in START_CANDIDATES.items():
        heat, cool = (_plan_room_house(22.45, lag_min, m) for m in (HEAT, COOL))
        _run_drive(heat, "h", HEAT, schedule, 90)
        _run_drive(cool, "h", COOL, schedule, 90)
        for key in ("kh", "peak", "max_c"):
            assert _outcome(cool, COOL)[key] == pytest.approx(
                _outcome(heat, HEAT)[key], abs=1e-9
            ), name
    heat_stop, cool_stop = _stop_outcomes(lag_min, HEAT), _stop_outcomes(lag_min, COOL)
    for name in STOP_CANDIDATES:
        assert cool_stop[name]["kh"] == pytest.approx(heat_stop[name]["kh"], abs=1e-9)
        assert cool_stop[name]["max_c"] == pytest.approx(heat_stop[name]["max_c"], abs=1e-9)


# =========================================================================== 3. real controller

ZONES = (
    SimZone("west", heads=("bed", "office"), rooms=("bed", "office")),  # mirrored, one sensor
    SimZone("east", heads=("living",), rooms=("living",)),
)
SEASONS = {
    HEAT: {
        "start": {"bed": 19.4, "office": 19.0, "living": 20.2},
        "ambient": (9.0, 3.0),
        "start_hour": 6.0,
        "t_rm": 12.9,
    },
    COOL: {
        "start": {"bed": 26.5, "office": 27.0, "living": 25.8},
        "ambient": (29.0, 4.0),
        "start_hour": 13.0,
        "t_rm": 24.0,
    },
}


def _house_room(name: str, area: float, height: float, k: float, temp: float) -> SimRoom:
    """Room air plus furnishings, with interior surfaces coupled to fabric mass."""
    room = SimRoom(name, k=k, volume_m3=area * height, temp=temp, solar_amplitude=0.1)
    room.mass_wh_per_k = 25.0 * room.c_eff_wh_per_k
    room.mass_ua_w_per_k = 10.0 * room.c_eff_wh_per_k
    return room


def _house(
    season: str,
    *,
    seed: int = 0,
    bed_sensor: SensorSpec | None = None,
    command_delay_s: float = 0.0,
    ambient_mean: float | None = None,
    plant: PlantSpec | None = None,
) -> OracleHouse:
    cfg = SEASONS[season]
    start = cfg["start"]
    rooms = [
        _house_room("bed", 9.0, 3.0, 0.8, start["bed"]),
        _house_room("office", 9.0, 3.0, 0.9, start["office"]),
        _house_room("living", 21.0, 2.8, 0.35, start["living"]),
    ]
    heads = [
        HeadSpec(name, name, capacity_w=capacity, command_delay_s=command_delay_s)
        for name, capacity in (("bed", 2500.0), ("office", 2500.0), ("living", 3500.0))
    ]
    mean, amplitude = cfg["ambient"]
    mean = mean if ambient_mean is None else ambient_mean
    return OracleHouse(
        rooms,
        heads,
        plant or PlantSpec(),
        links=[("bed", "office", 8.0), ("bed", "living", 12.0), ("office", "living", 6.0)],
        sensors={
            "bed": bed_sensor or SensorSpec(noise_k=0.02),
            "living": SensorSpec(noise_k=0.02),
        },
        ambient=lambda hour: sinusoidal_outdoor(hour, mean, amplitude),
        start_hour=cfg["start_hour"],
        seed=seed,
    )


def _settings() -> Settings:
    """Field snapshot policy: 22 °C ± 0.6 K, 15 min ON, 30 min OFF, fixed center."""
    return Settings(
        hvac_mode="auto", target=22.0, band_k=0.6, adaptive_blend=0.0, min_on_min=15, min_off_min=30
    )


def _loop(season: str, forecaster=cold_start, **house_kw) -> ClosedLoop:
    return ClosedLoop(
        _house(season, **house_kw),
        ZONES,
        _settings(),
        t_rm=SEASONS[season]["t_rm"],
        forecaster=forecaster,
    )


def _restart_gaps_s(loop: ClosedLoop, zone_id: str) -> list[float]:
    """Seconds from each conditioning stop to the next conditioning start."""
    gaps, stopped_at = [], None
    edges = loop.edges[zone_id]
    for previous, edge in itertools.pairwise(edges):
        if previous.mode in CONDITIONING and edge.mode not in CONDITIONING:
            stopped_at = edge.t_s
        elif edge.mode in CONDITIONING and previous.mode not in CONDITIONING and stopped_at:
            gaps.append(edge.t_s - stopped_at)
    return gaps


def _assert_integrity(loop: ClosedLoop, season: str, score: HouseScore, baseline: HouseScore):
    """Contracts any acceptable controller must keep in a single-season scenario."""
    sign = 1.0 if season == HEAT else -1.0
    assert score.plant_reversals == 0 and score.conflict_minutes == 0.0
    for zone in score.zones.values():
        assert zone.reversals == 0
        assert sign * zone.delivered_wh > 0.0, zone.zone_id
        for room in zone.rooms:
            assert 0.0 <= room.minutes_outside <= score.hours * 60.0 + 1e-6
            assert room.kh_outside <= room.peak_k * score.hours + 1e-9
    min_off_s = loop.settings.min_off_min * MIN
    for zone_id in loop.zones:
        assert all(gap >= min_off_s - 1e-6 for gap in _restart_gaps_s(loop, zone_id)), zone_id
    # Doing something must beat doing nothing in every physical room.
    for zone_id, zone in score.zones.items():
        for room, passive in zip(zone.rooms, baseline.zones[zone_id].rooms, strict=True):
            assert room.kh_outside < passive.kh_outside, room.room
    assert score.effectiveness(baseline) > 0.0
    assert 0.0 < score.delivered_cop <= 8.0  # the oracle's plant never beats its COP cap


@pytest.mark.parametrize("season", [HEAT, COOL])
@pytest.mark.parametrize("forecaster", [cold_start, OracleForecast()], ids=["cold", "oracle"])
def test_closed_loop_keeps_integrity_and_scores_every_room(season, forecaster):
    loop = _loop(season, forecaster=forecaster)
    loop.run(8 * HOUR)
    score, baseline = loop.score(), loop.score(loop.passive_baseline())
    _assert_integrity(loop, season, score, baseline)
    west = score.zones["west"]
    assert {r.room for r in west.rooms} == {"bed", "office"}  # unobserved office still scored
    assert score.worst_room.kh_outside >= max(r.kh_outside for r in west.rooms)
    assert score.compressor_starts >= 1 and score.energy_wh > 0.0


def test_closed_loop_is_deterministic():
    def run():
        loop = _loop(HEAT, forecaster=OracleForecast(), seed=5, bed_sensor=SensorSpec(noise_k=0.1))
        loop.run(4 * HOUR)
        return loop.edges, loop.score()

    assert run() == run()


@pytest.mark.parametrize("season", [HEAT, COOL])
def test_warm_biased_room_sensor_leaves_the_room_cooler(season):
    """Physical direction of a warm sensor error on the model-driven path.

    Under cold-start fallback the 30 min restart guard makes the outcome
    phase-sensitive (not monotone in the bias), so only the forecast-driven
    path is held to this contract.
    """
    means = []
    for offset_k in (0.0, 0.3, 0.6, 1.0):
        loop = _loop(season, forecaster=OracleForecast(), bed_sensor=SensorSpec(offset_k=offset_k))
        loop.run(8 * HOUR)
        bed = next(r for r in loop.score().zones["west"].rooms if r.room == "bed")
        means.append(bed.mean_c)
    assert means == sorted(means, reverse=True)
    assert means[0] - means[-1] > 0.3


@pytest.mark.parametrize(
    "perturbation",
    [
        {"seed": 11, "bed_sensor": SensorSpec(noise_k=0.15)},
        {"command_delay_s": 6 * MIN},
        {"plant": PlantSpec(probe_offset_k=-3.0)},
        {"forecaster": OracleForecast(error_k_per_h=-0.5)},
        {"forecaster": OracleForecast(error_k_per_h=0.5)},
    ],
    ids=["noise", "command_delay", "outdoor_bias", "forecast_cold", "forecast_warm"],
)
@pytest.mark.parametrize("season", [HEAT, COOL])
def test_integrity_survives_deterministic_perturbations(season, perturbation):
    loop = _loop(season, **perturbation)
    loop.run(8 * HOUR)
    _assert_integrity(loop, season, loop.score(), loop.score(loop.passive_baseline()))


@pytest.mark.parametrize("season", [HEAT, COOL])
def test_irregular_controller_sampling_keeps_integrity(season):
    rng = random.Random(7)
    loop = _loop(season)
    loop.run(8 * HOUR, intervals=(rng.uniform(20.0, 150.0) for _ in range(10_000)))
    _assert_integrity(loop, season, loop.score(), loop.score(loop.passive_baseline()))
    ticks = [t for t, _ in loop.bands]
    assert len(ticks) > 8 * 60 * 60 / 150.0
    assert len({round(b - a, 3) for a, b in itertools.pairwise(ticks)}) > 10


def test_defrost_interruptions_do_not_reverse_or_strand_heating():
    loop = _loop(HEAT, ambient_mean=1.5)
    loop.run(8 * HOUR)
    score = loop.score()
    _assert_integrity(loop, HEAT, score, loop.score(loop.passive_baseline()))
    assert score.defrosts >= 1


@pytest.mark.parametrize(("resolution", "entry_c"), [(0.1, 23.9), (0.5, 24.0)])
def test_command_adapter_follows_the_command_contract(resolution, entry_c):
    from custom_components.adaptive_comfort.core.types import Command
    from custom_components.adaptive_comfort.head_frame import DeviceLimits

    adapter = CommandAdapter(
        static_offset_k={COOL: -3.0}, limits={"a": DeviceLimits(step_c=resolution)}
    )
    assert adapter.translate(Command("z", COOL, head_depth_k=-1.0), "h", 24.0).setpoint_c == 23.0
    assert adapter.translate(Command("z", HEAT, head_depth_k=-1.0), "h", 20.0).setpoint_c == 21.0
    assert adapter.translate(Command("z", COOL, track_delta=0.5), "h", 24.0).setpoint_c == 23.5
    assert adapter.translate(Command("z", COOL, setpoint=23.0), "h", 99.0).setpoint_c == 20.0
    # Positive depth freezes per head and steps by delta, ignoring the live reading.
    entry = adapter.translate(Command("z", COOL, head_depth_k=1.0), "a", 22.9)
    other = adapter.translate(Command("z", COOL, head_depth_k=1.0), "b", 24.0)
    held = adapter.translate(Command("z", COOL, head_depth_k=1.0), "a", 21.0)
    stepped = adapter.translate(Command("z", COOL, head_depth_k=1.5), "a", 20.0)
    assert (entry.setpoint_c, other.setpoint_c) == (pytest.approx(entry_c), 25.0)
    assert held.setpoint_c == pytest.approx(entry_c)
    assert stepped.setpoint_c == pytest.approx(entry_c + 0.5)
    assert adapter.translate(Command("z", OFF), "a", 20.0).mode == OFF
    assert adapter.translate(Command("z", COOL, head_depth_k=1.0), "a", 20.0).setpoint_c == 21.0


def test_scorecard_integrates_exactly_against_the_contemporaneous_band():
    """Ramp 21 -> 23 °C over 1 h on a 75 s grid (cold crossing off-grid); band changes at 30 min."""
    history = [
        simulator.Sample(float(t), {"r": 21.0 + 2.0 * t / HOUR}, 100.0) for t in range(0, 3601, 75)
    ]
    timeline = [(0.0, {"z": (21.4, 22.6)}), (1800.0, {"z": (21.0, 22.5)})]
    score = score_room(history, "r", lambda t: band_at(timeline, t, "z"), target=22.0)
    # Cold: 0.4 K triangle over 720 s. Hot: 0.5 K triangle over the last 900 s.
    assert score.kh_cold == pytest.approx(0.4 * 720 / 2 / HOUR)
    assert score.kh_hot == pytest.approx(0.5 * 900 / 2 / HOUR)
    assert score.minutes_outside == pytest.approx(12.0 + 15.0)
    assert (score.peak_below_k, score.peak_above_k) == (pytest.approx(0.4), pytest.approx(0.5))
    assert score.mean_c == pytest.approx(22.0)
    assert score.target_mae_k == pytest.approx(0.5)
    heat_stop = [ZoneEdge(0.0, HEAT), ZoneEdge(1200.0, OFF)]
    assert post_stop_excursion(history, "r", heat_stop) == pytest.approx(2.0 * 1200 / HOUR)
    cool_stop = [ZoneEdge(0.0, COOL), ZoneEdge(1200.0, OFF)]
    assert post_stop_excursion(history, "r", cool_stop) == 0.0


# ============================================ 4. the seek-lower probe against a real thermostat


def _steady_day(season: str, probe: bool, monkeypatch) -> ClosedLoop:
    """A heavy room at constant weather whose load one head carries without pause."""
    if not probe:
        monkeypatch.setattr(controller, "SEEK_HEADROOM_K", 99.0)
    room = _room("living", 22.0, k=1.3, volume=59.0)
    room.mass_wh_per_k = 25.0 * room.c_eff_wh_per_k
    room.mass_ua_w_per_k = 10.0 * room.c_eff_wh_per_k
    house = OracleHouse(
        [room],
        [HeadSpec("living", "living", capacity_w=3500.0)],
        sensors={"living": SensorSpec(noise_k=0.02)},
        ambient=_constant(6.0 if season == HEAT else 38.0),
        start_hour=8.0,
    )
    loop = ClosedLoop(
        house,
        [SimZone("living", ("living",), ("living",))],
        Settings(
            hvac_mode=season,
            target=22.0,
            band_k=0.6,
            adaptive_blend=0.0,
            min_on_min=15,
            min_off_min=30,
            prefer_continuous=True,
        ),
        t_rm=8.0 if season == HEAT else 27.0,
        metered=True,
    )
    loop.run(24 * HOUR)
    return loop


@pytest.mark.parametrize("season", [HEAT, COOL])
def test_probe_finds_the_cutoff_once_and_does_not_make_the_plant_cycle(season, monkeypatch):
    with monkeypatch.context() as patched:
        quiet = _steady_day(season, False, patched).score()
    loop = _steady_day(season, True, monkeypatch)
    steps = [
        (i * MIN, (d.diag.get("modulation") or {}).get("living", {}).get("reason"))
        for i, d in enumerate(loop.decisions)
    ]
    probes = [t for t, reason in steps if reason in ("seek_lower", "seek_lower_follow")]
    stops = [t for t, reason in steps if reason == "seek_stopped_compressor"]
    score = loop.score()
    assert probes, "the meter evidence never let the probe run"
    assert all(b - a >= controller.PERSISTENT_WAITS * 300.0 for a, b in itertools.pairwise(probes))
    # One stop teaches the head's own cutoff; it is not approached again that day.
    assert len(stops) <= 1
    assert score.compressor_starts <= quiet.compressor_starts + 2
    assert score.energy_wh <= quiet.energy_wh * 1.01
    assert score.kh_outside <= quiet.kh_outside + 0.1 * score.hours
