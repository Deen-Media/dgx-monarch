"""JSON in and out for the engine's frozen records.

Reading is strict: an unknown or repeated key, a wrong type, a number that is
not finite, another record or another version raises ValueError with the path of
the fault. Each text names its record, so one reader can accept a plan or a
refusal.

A missing key takes the default of its field, and is a fault when the field has
none. So a record may gain a field later: give it a default that says what was
true before, and every older text stays readable. Writing always names every
field. The digest of a stored text is therefore made from that text, never from
the record written again.
"""
from __future__ import annotations

import functools
import json
import math
import types
from dataclasses import MISSING, fields, is_dataclass
from enum import Enum
from typing import Any, TypeVar, Union, get_args, get_origin, get_type_hints

RECORD_VERSION = 1
_ENVELOPE = {"record", "version", "data"}
R = TypeVar("R")


def to_json(record: Any) -> str:
    """One record as JSON text with sorted keys, so equal records give equal text.

    It writes only what ``from_json`` reads back as the same record: a value of
    another type than its field names raises ValueError with its path.
    """
    if not is_dataclass(record) or isinstance(record, type):
        raise ValueError(f"{type(record).__name__} is not an engine record")
    kind = type(record)
    body = {"record": kind.__name__, "version": RECORD_VERSION, "data": _plain(kind, record, kind.__name__)}
    return json.dumps(body, allow_nan=False, ensure_ascii=False, separators=(",", ":"), sort_keys=True)


def from_json(text: str | bytes, *kinds: type[R]) -> R:
    """Read one record that is of one of ``kinds``."""
    try:
        body = json.loads(text, object_pairs_hook=_no_repeats, parse_constant=_no_constant)
    except RecursionError:
        raise ValueError("the JSON is nested too deeply") from None
    _need_keys(body, _ENVELOPE, _ENVELOPE, "the text")
    if type(body["version"]) is not int or body["version"] != RECORD_VERSION:
        raise ValueError(f"record version {body['version']!r} is not {RECORD_VERSION}")
    for kind in kinds:
        if kind.__name__ == body["record"]:
            return _read(kind, body["data"], kind.__name__)
    raise ValueError(f"found record {body['record']!r}, expected {' or '.join(k.__name__ for k in kinds)}")


def _plain(hint: Any, value: Any, path: str) -> Any:
    """Turn a field's value into plain JSON data, held to the field's type as strictly as ``_read`` is."""
    origin = get_origin(hint)
    if origin in (Union, types.UnionType):
        return None if value is None else _plain(_inner(hint), value, path)
    if origin is tuple:
        if type(value) is not tuple:
            raise ValueError(f"{path} must be a tuple")
        return [_plain(get_args(hint)[0], item, f"{path}[{index}]") for index, item in enumerate(value)]
    if is_dataclass(hint) or issubclass(hint, Enum):
        if type(value) is not hint:
            raise ValueError(f"{path} must be of type {getattr(hint, '__name__', hint)}")
        if isinstance(value, Enum):
            return value.value
        return {name: _plain(inner, getattr(value, name), f"{path}.{name}")
                for name, inner in _hints(hint).items()}  # type: ignore[arg-type]
    return _read_plain(hint, value, path)


def _inner(hint: Any) -> Any:
    """The type beside None in an optional field."""
    (inner,) = (arm for arm in get_args(hint) if arm is not type(None))
    return inner


def _no_repeats(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    found = dict(pairs)
    if len(found) != len(pairs):
        raise ValueError("a JSON object holds the same key twice")
    return found


def _no_constant(token: str) -> Any:
    raise ValueError(f"{token} is not a finite number")


def _need_keys(value: Any, names: set[str], needed: set[str], path: str) -> None:
    if not isinstance(value, dict):
        raise ValueError(f"{path} must be a JSON object")
    if unknown := sorted(set(value) - names):
        raise ValueError(f"{path} holds unknown keys: {', '.join(unknown)}")
    if missing := sorted(needed - set(value)):
        raise ValueError(f"{path} lacks keys: {', '.join(missing)}")


@functools.cache
def _hints(kind: type) -> dict[str, Any]:
    return get_type_hints(kind)


@functools.cache
def _without_default(kind: type) -> set[str]:
    return {each.name for each in fields(kind) if each.default is MISSING and each.default_factory is MISSING}


def _read(hint: Any, value: Any, path: str) -> Any:
    origin = get_origin(hint)
    if origin in (Union, types.UnionType):
        return None if value is None else _read(_inner(hint), value, path)
    if origin is tuple:
        if not isinstance(value, list):
            raise ValueError(f"{path} must be a JSON list")
        inner = get_args(hint)[0]
        return tuple(_read(inner, item, f"{path}[{index}]") for index, item in enumerate(value))
    if is_dataclass(hint):
        hints = _hints(hint)  # type: ignore[arg-type]
        _need_keys(value, set(hints), _without_default(hint), path)  # type: ignore[arg-type]
        found = {name: _read(hints[name], value[name], f"{path}.{name}") for name in hints if name in value}
        try:
            return hint(**found)  # type: ignore[operator]
        except ValueError as fault:
            raise ValueError(f"{path}: {fault}") from None
    if issubclass(hint, Enum):
        if not isinstance(value, str) or value not in {member.value for member in hint}:
            raise ValueError(f"{path} is {value!r}, expected one of {', '.join(m.value for m in hint)}")
        return hint(value)
    return _read_plain(hint, value, path)


def _read_plain(hint: type, value: Any, path: str) -> Any:
    if hint is float and type(value) in (int, float):
        try:
            number = float(value)
        except OverflowError:
            number = math.inf
        if not math.isfinite(number):
            raise ValueError(f"{path} is not a finite number")
        if number != value:
            raise ValueError(f"{path} has more digits than a number of type float can hold")
        return number + 0.0  # minus zero equals zero, so both get one text
    if type(value) is not hint:  # exact, so true is no integer
        raise ValueError(f"{path} must be of type {hint.__name__}")
    if isinstance(value, str):
        try:
            value.encode()
        except UnicodeEncodeError:
            raise ValueError(f"{path} holds half of a character pair, which is no text") from None
    return value
