"""Finite-number guards shared by every layer.

Kernel module: imports nothing from the package. A "real number" is an
``int`` or ``float`` that is not a ``bool``; text, None, NaN and inf are never
coerced into one, so a corrupt persisted field reads as absent instead of as a
plausible value.
"""

from __future__ import annotations

import math
from collections.abc import Iterable


def is_finite(value: object) -> bool:
    """A real, finite number."""
    return isinstance(value, int | float) and not isinstance(value, bool) and math.isfinite(value)


def finite_float(value: object, low: float = -math.inf, high: float = math.inf) -> float | None:
    """``value`` as a float when it is a finite real number inside [low, high]."""
    if not is_finite(value):
        return None
    number = float(value)  # type: ignore[arg-type]
    return number if low <= number <= high else None


def finite_or(value: object, default: float = 0.0) -> float:
    """``value`` as a finite float, else ``default``."""
    number = finite_float(value)
    return default if number is None else number


def require_finite(value: object) -> float:
    """``value`` as a finite float; ValueError otherwise."""
    number = finite_float(value)
    if number is None:
        raise ValueError(f"not a finite number: {value!r}")
    return number


def all_finite(values: Iterable[float]) -> bool:
    """Every float is finite (hot path: numbers only, no type checks)."""
    return all(math.isfinite(v) for v in values)
