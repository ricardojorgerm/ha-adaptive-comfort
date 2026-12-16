"""Atomic HA storage with a bounded rollback checkpoint and a stable settings envelope."""

from __future__ import annotations

from copy import deepcopy
from typing import Any

from homeassistant.core import HomeAssistant
from homeassistant.helpers.storage import Store

from .const import DOMAIN, STORAGE_VERSION

CHECKPOINT_SCHEMA = 1


def _readable(data: dict) -> bool:
    version = data.get("checkpoint_schema", 0)
    return isinstance(version, int) and 0 <= version <= CHECKPOINT_SCHEMA


def _checkpoint(data: dict) -> dict:
    """Keep the original top-level fields readable by older integrations."""
    current = dict(data)
    previous = current.pop("previous", None)
    if _readable(current):
        return current
    recovered = dict(previous) if isinstance(previous, dict) and _readable(previous) else {}
    recovered.pop("previous", None)
    # A downgrade must never undo a more recent Off or Manual takeover.
    if isinstance(current.get("settings"), dict):
        settings = recovered.get("settings")
        recovered["settings"] = {
            **(settings if isinstance(settings, dict) else {}),
            **current["settings"],
        }
    return recovered


class AdaptiveComfortStore:
    """Write private, detached snapshots so the executor never sees live state."""

    def __init__(self, hass: HomeAssistant, entry_id: str) -> None:
        self._store: Store[dict[str, Any]] = Store(
            hass,
            STORAGE_VERSION,
            f"{DOMAIN}.{entry_id}",
            private=True,
            atomic_writes=True,
            serialize_in_event_loop=False,
        )
        self._last: dict = {}

    async def async_load(self) -> dict[str, Any]:
        raw = await self._store.async_load()
        self._last = _checkpoint(raw) if isinstance(raw, dict) else {}
        return deepcopy(self._last)

    def _snapshot(self, data: dict) -> dict:
        return {**deepcopy(data), "checkpoint_schema": CHECKPOINT_SCHEMA, "previous": self._last}

    async def async_save(self, data: dict[str, Any]) -> None:
        snapshot = self._snapshot(data)
        await self._store.async_save(snapshot)
        self._last = _checkpoint(snapshot)

    def async_delay_save(self, data: dict[str, Any], delay_s: float = 60.0) -> None:
        snapshot = self._snapshot(data)
        self._store.async_delay_save(lambda: snapshot, delay_s)

    async def async_remove(self) -> None:
        await self._store.async_remove()
        self._last = {}
