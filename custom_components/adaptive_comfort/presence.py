"""House and zone presence resolution."""

from __future__ import annotations

from homeassistant.const import STATE_UNAVAILABLE, STATE_UNKNOWN
from homeassistant.core import HomeAssistant

HOME_STATES = frozenset({"home", "on"})
AWAY_STATES = frozenset({"not_home", "off", "away"})


def presence_state(hass: HomeAssistant, entity_id: str | None) -> bool | None:
    """Return True/False when occupied/unoccupied, or None when unknown."""
    if not entity_id:
        return None
    state = hass.states.get(entity_id)
    if state is None:
        return None
    domain = entity_id.split(".", 1)[0]
    if domain == "zone":
        try:
            return float(state.state) > 0
        except (ValueError, TypeError):
            return None
    lowered = state.state.strip().lower()
    if not lowered or lowered in (STATE_UNKNOWN, STATE_UNAVAILABLE):
        return None
    if lowered in HOME_STATES:
        return True
    # HA reports the zone name (for example "Work") instead of not_home.
    if lowered in AWAY_STATES or domain in ("person", "device_tracker"):
        return False
    return None
