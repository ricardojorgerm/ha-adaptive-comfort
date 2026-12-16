"""JSON codec for assessment records, driven by their type hints.

One encoder and one validating decoder for every frozen record, so a new
field cannot be forgotten in a hand-written ``to_dict``. Decoding rejects
non-finite numbers, bools posing as numbers, unknown enum values and
missing required fields with :class:`CodecError`; callers drop the corrupt
item and report it instead of restoring a partial record.
"""

from __future__ import annotations

import dataclasses
import math
import types
import typing
from collections.abc import Mapping
from enum import Enum
from functools import cache
from typing import Any


class CodecError(ValueError):
    """A persisted value does not fit its declared type."""


def encode(value: Any) -> Any:
    """JSON-ready form: records -> dicts, enums -> values, collections -> lists."""
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {f.name: encode(getattr(value, f.name)) for f in dataclasses.fields(value)}
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, Mapping):
        return {_encode_key(k): encode(v) for k, v in value.items()}
    if isinstance(value, tuple | list | frozenset | set):
        items = [encode(v) for v in value]
        return sorted(items, key=repr) if isinstance(value, frozenset | set) else items
    if isinstance(value, float) and not math.isfinite(value):
        raise CodecError("non-finite number")
    return value


def _encode_key(key: Any) -> str:
    return str(key.value if isinstance(key, Enum) else key)


@cache
def _hints(cls: type) -> dict[str, Any]:
    return typing.get_type_hints(cls)


def decode(tp: Any, raw: Any) -> Any:
    """Rebuild a value of type ``tp`` from :func:`encode` output, validating it."""
    origin = typing.get_origin(tp)
    args = typing.get_args(tp)
    if origin in (typing.Union, types.UnionType):
        if raw is None and type(None) in args:
            return None
        errors = []
        for arg in args:
            if arg is type(None):
                continue
            try:
                return decode(arg, raw)
            except CodecError as err:
                errors.append(str(err))
        raise CodecError("; ".join(errors) or "no matching type")
    if tp is Any:
        return raw
    if dataclasses.is_dataclass(tp):
        return _decode_record(tp, raw)
    if isinstance(tp, type) and issubclass(tp, Enum):
        try:
            return tp(raw)
        except ValueError as err:
            raise CodecError(f"bad {tp.__name__}: {raw!r}") from err
    if tp is bool:
        if not isinstance(raw, bool):
            raise CodecError(f"expected bool, got {raw!r}")
        return raw
    if tp is int:
        if isinstance(raw, bool) or not isinstance(raw, int):
            raise CodecError(f"expected int, got {raw!r}")
        return raw
    if tp is float:
        if isinstance(raw, bool) or not isinstance(raw, int | float) or not math.isfinite(raw):
            raise CodecError(f"expected finite number, got {raw!r}")
        return float(raw)
    if tp is str:
        if not isinstance(raw, str):
            raise CodecError(f"expected text, got {raw!r}")
        return raw
    if origin in (tuple, frozenset, list):
        if not isinstance(raw, list):
            raise CodecError(f"expected list, got {type(raw).__name__}")
        if origin is tuple and not (len(args) == 2 and args[1] is Ellipsis):
            if len(raw) != len(args):
                raise CodecError("tuple length mismatch")
            return tuple(decode(a, v) for a, v in zip(args, raw, strict=True))
        items = [decode(args[0], v) for v in raw]
        return origin(items)
    if origin in (dict, Mapping, typing.Mapping) or tp in (dict, Mapping):
        if not isinstance(raw, dict):
            raise CodecError(f"expected mapping, got {type(raw).__name__}")
        key_tp, value_tp = args or (str, Any)
        return {_decode_key(key_tp, k): decode(value_tp, v) for k, v in raw.items()}
    raise CodecError(f"unsupported type {tp!r}")


def _decode_key(tp: Any, raw: str) -> Any:
    if tp is int:
        try:
            return int(raw)
        except (TypeError, ValueError) as err:
            raise CodecError(f"bad integer key {raw!r}") from err
    return decode(tp, raw)


def _decode_record(cls: type, raw: Any) -> Any:
    if not isinstance(raw, dict):
        raise CodecError(f"expected {cls.__name__} mapping")
    hints = _hints(cls)
    values = {}
    for f in dataclasses.fields(cls):
        if f.name in raw:
            values[f.name] = decode(hints[f.name], raw[f.name])
        elif f.default is dataclasses.MISSING and f.default_factory is dataclasses.MISSING:
            raise CodecError(f"{cls.__name__}.{f.name} missing")
    return cls(**values)
