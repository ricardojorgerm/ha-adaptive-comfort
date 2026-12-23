"""A two-zone house in a mild winter spell, shaped like a real installation.

``east`` is one living-room head, ``west`` two mirrored bedroom heads. Three
traits matter and come from field records: switched-off heads still receive hot
refrigerant while the plant heats elsewhere, every compressor start draws far
more than a steady gentle run whatever the setpoint asks, and each evening an
appliance briefly exceeds the contracted power.
"""

from __future__ import annotations

from custom_components.adaptive_comfort.core.simulator import (
    HeadSpec,
    OracleHouse,
    PlantSpec,
    SensorSpec,
    SimRoom,
    sinusoidal_outdoor,
)
from custom_components.adaptive_comfort.core.types import Settings
from tests.oracle_harness import ClosedLoop, SimZone

ZONES = (
    SimZone("west", ("bed", "office"), ("bed", "office")),
    SimZone("east", ("living",), ("living",)),
)
START_HOUR = 17.0


def room(name: str, area: float, height: float, k: float, temp: float, solar: float) -> SimRoom:
    result = SimRoom(
        name, k=k, volume_m3=area * height, temp=temp, solar_amplitude=solar, internal_gain=0.1
    )
    result.mass_wh_per_k = 20.0 * result.c_eff_wh_per_k
    result.mass_ua_w_per_k = 20.0 * result.c_eff_wh_per_k
    return result


def field_settings(**kw) -> Settings:
    defaults = {
        "hvac_mode": "auto",
        "target": 22.5,
        "band_k": 0.6,
        "weather_band_k": 0.0,
        "min_on_min": 20,
        "min_off_min": 10,
        "contracted_kva": 3.45,
        "prefer_continuous": True,
        "min_heat_draw_w": 350.0,
    }
    return Settings(**(defaults | kw))


def evening_appliance(watts: float = 3400.0, hour: float = 22.0, minutes: float = 2.0):
    """An appliance that starts at ``hour`` every day and trips the limit for ``minutes``."""

    def load(t_s: float) -> float:
        past = ((START_HOUR * 3600.0 + t_s) - hour * 3600.0) % 86400.0
        return watts if past < minutes * 60.0 else 0.0

    return load


def field_house(
    *,
    outdoor: float = 13.5,
    swing: float = 2.5,
    start_c: float = 22.2,
    solar: float = 0.4,
    seed=0,
    **head,
) -> OracleHouse:
    rooms = [
        room("bed", 9.0, 3.0, 0.8, start_c, solar),
        room("office", 9.0, 3.0, 0.8, start_c, solar),
        room("living", 21.0, 2.8, 0.8, start_c, solar),
    ]
    # Thermostat slope from the field: ~1,000 W at the live reading, ~460 W
    # with the setpoint 2.2 K under it, and still running there.
    traits = {
        "off_leak_w": 120.0,
        "fan_leak_w": 120.0,
        "coil_ua_still_w_per_k": 5.0,
        "min_modulation": 0.2,
        "modulation_per_k": 0.19,
        "start_error_k": 0.0,
        "stop_error_k": 3.0,
        "fan_stops_idle": True,
    } | head
    heads = [
        HeadSpec("bed", "bed", 2500.0, **traits),
        HeadSpec("office", "office", 2500.0, **traits),
        HeadSpec("living", "living", 3500.0, **traits),
    ]
    plant = PlantSpec(carnot_fraction=0.28, start_boost_w=2400.0, start_boost_s=900.0)
    return OracleHouse(
        rooms,
        heads,
        plant,
        links=[("bed", "office", 25.0), ("bed", "living", 25.0), ("office", "living", 15.0)],
        sensors={"bed": SensorSpec(noise_k=0.02), "living": SensorSpec(noise_k=0.02)},
        ambient=lambda hour: sinusoidal_outdoor(hour, outdoor, swing),
        start_hour=START_HOUR,
        seed=seed,
    )


def field_loop(house: OracleHouse | None = None, *, t_rm: float = 14.4, appliance=True, **settings):
    return ClosedLoop(
        house or field_house(),
        ZONES,
        field_settings(**settings),
        t_rm=t_rm,
        metered=True,
        appliance_w=evening_appliance() if appliance else None,
    )
