"""Decoding helpers for persisted learner state.

A learner restores section by section: one malformed section yields None
(the caller substitutes a fresh learner or quarantines) and never raises
into the runtime or poisons sibling sections.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

DECODE_ERRORS = (KeyError, TypeError, ValueError, IndexError, OverflowError)


def decode[T](reader: Callable[[dict], T], raw: Any) -> T | None:
    """``reader(raw)`` for a dict section; None when absent or malformed."""
    if not isinstance(raw, dict):
        return None
    try:
        return reader(raw)
    except DECODE_ERRORS:
        return None


def counts(raw: Any) -> dict[str, int]:
    """A persisted reason -> count map, keeping only non-negative integer counts."""
    if not isinstance(raw, dict):
        return {}
    return {
        str(k): v
        for k, v in raw.items()
        if isinstance(v, int) and not isinstance(v, bool) and v >= 0
    }


def bump(counter: dict[str, int], reason: str) -> None:
    counter[reason] = counter.get(reason, 0) + 1
