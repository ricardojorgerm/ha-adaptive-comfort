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
    if state is None or state.state in (STATE_UNKNOWN, STATE_UNAVAILABLE):
        return None
    domain = entity_id.split(".", 1)[0]
    if domain == "zone":
        try:
            return float(state.state) > 0
        except (ValueError, TypeError):
            return None
    lowered = state.state.lower()
    if lowered in HOME_STATES:
        return True
    if lowered in AWAY_STATES:
        return False
    return None
