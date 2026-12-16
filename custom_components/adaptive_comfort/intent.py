"""User intent: revisioned hub edits, applied in order (plan A1, section 4).

Every edit from the hub climate, number or switch entities becomes one
:class:`UserIntent` with a monotonic revision. Intents are applied in order
under the runtime's decision lock; consecutive ordinary edits coalesce into
one evaluation, while hub Off is a barrier: it is evaluated (and its stops
dispatched) before any later edit is applied, so a rapid Auto cannot erase
an Off that the user issued first.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable
from dataclasses import dataclass

from .core.types import MODE_OFF, Settings


@dataclass(frozen=True, slots=True)
class UserIntent:
    """One atomic user edit; unset fields keep their current value.

    ``leave_manual`` resumes the preset Manual replaced. ``edit`` applies a
    tunable from a number or switch entity.
    """

    hvac_mode: str | None = None
    target: float | None = None
    preset: str | None = None
    leave_manual: bool = False
    edit: Callable[[Settings], None] | None = None

    @property
    def barrier(self) -> bool:
        return self.hvac_mode == MODE_OFF


@dataclass(frozen=True, slots=True)
class Received:
    revision: int
    received_ts: float
    intent: UserIntent


class IntentQueue:
    """Received intents awaiting their serialized application."""

    def __init__(self) -> None:
        self.received = 0
        self.applied = 0
        self._queue: deque[Received] = deque()

    def receive(self, intent: UserIntent, now: float) -> Received:
        self.received += 1
        item = Received(self.received, now, intent)
        self._queue.append(item)
        return item

    def take(self) -> list[Received]:
        """Intents to apply in one evaluation: up to and including the first Off."""
        batch: list[Received] = []
        while self._queue:
            item = self._queue.popleft()
            batch.append(item)
            if item.intent.barrier:
                break
        if batch:
            self.applied = batch[-1].revision
        return batch

    def covered(self, revision: int) -> bool:
        """True once an evaluation has applied this revision."""
        return self.applied >= revision
