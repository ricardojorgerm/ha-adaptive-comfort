"""Home Assistant state → qualified ``Observation``: the one adapter reader.

Every numeric read of a sensor, meter or entity attribute goes through here
so availability, finiteness, units, plausible range and the *source's* report
time are checked once, the same way, at ingestion. ``last_reported`` moves
whenever the integration re-writes a state (even unchanged); ``last_changed``
alone cannot tell a fresh constant from a dead sensor.
"""

from __future__ import annotations

import math
from typing import Any

from homeassistant.const import ATTR_UNIT_OF_MEASUREMENT
from homeassistant.core import HomeAssistant

from .core.source import (
    UNAVAILABLE_STATES,
    Observation,
    Quality,
    Quantity,
    absent,
    observe,
)


def report_ts(state: Any) -> float | None:
    """The source's own report time (epoch s), newest first."""
    for name in ("last_reported_timestamp", "last_updated_timestamp"):
        value = getattr(state, name, None)
        if isinstance(value, (int, float)) and math.isfinite(value):
            return float(value)
    return None


def read_state(
    hass: HomeAssistant,
    entity_id: str | None,
    quantity: Quantity,
    now_ts: float,
    *,
    bounds: tuple[float, float] | None = None,
) -> Observation:
    """A sensor's state in canonical units (W, Wh, °C, %, mm)."""
    if not entity_id:
        return absent("", quantity, now_ts)
    state = hass.states.get(entity_id)
    if state is None:
        return absent(entity_id, quantity, now_ts)
    return observe(
        entity_id,
        quantity,
        state.state,
        received_ts=now_ts,
        unit=state.attributes.get(ATTR_UNIT_OF_MEASUREMENT),
        observed_ts=report_ts(state),
        bounds=bounds,
    )


def attribute_source_id(entity_id: str, attribute: str) -> str:
    """Source id of one entity attribute (its own report clock and cadence)."""
    return f"{entity_id}#{attribute}"


def read_attribute(
    hass: HomeAssistant,
    entity_id: str | None,
    attribute: str,
    quantity: Quantity,
    now_ts: float,
    *,
    unit_attribute: str | None = None,
    unit: str | None = None,
    bounds: tuple[float, float] | None = None,
) -> Observation:
    """An entity attribute; an unavailable entity's attributes are not evidence."""
    source_id = attribute_source_id(entity_id or "", attribute)
    state = hass.states.get(entity_id) if entity_id else None
    if state is None:
        return absent(source_id, quantity, now_ts)
    if str(state.state).strip().lower() in UNAVAILABLE_STATES:
        return Observation(source_id, quantity, Quality.UNAVAILABLE, now_ts, raw=state.state)
    declared = (
        unit
        if unit is not None
        else (state.attributes.get(unit_attribute) if unit_attribute else None)
    )
    return observe(
        source_id,
        quantity,
        state.attributes.get(attribute),
        received_ts=now_ts,
        unit=declared,
        observed_ts=report_ts(state),
        bounds=bounds,
    )
