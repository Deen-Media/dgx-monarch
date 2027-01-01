"""Value checks shared by the engine's records. Each raises ValueError."""
from __future__ import annotations

import math
import re
from collections.abc import Hashable, Iterable
from itertools import pairwise

_SHA256 = re.compile(r"[0-9a-f]{64}")


def need_text(**values: str) -> None:
    """Every value holds something other than blanks."""
    for name, value in values.items():
        if not value.strip():
            raise ValueError(f"{name} is empty")


def need_at_least(least: int, **values: float | None) -> None:
    """Every value that is given is finite and not below ``least``."""
    for name, value in values.items():
        if value is not None and not (math.isfinite(value) and value >= least):
            raise ValueError(f"{name} is {value}, and must be at least {least}")


def need_above_zero(**values: float) -> None:
    """Every value is finite and above zero."""
    for name, value in values.items():
        if not (math.isfinite(value) and value > 0):
            raise ValueError(f"{name} is {value}, and must be above 0")


def need_unique(name: str, values: Iterable[Hashable]) -> None:
    """No value appears twice."""
    seen: set[Hashable] = set()
    for value in values:
        if value in seen:
            raise ValueError(f"{name} holds {value!r} twice")
        seen.add(value)


def need_rising(name: str, values: tuple[int, ...]) -> None:
    """Layer numbers start at 0 or later, and each is larger than the one before."""
    if any(value < 0 for value in values) or any(b <= a for a, b in pairwise(values)):
        raise ValueError(f"{name} must be rising numbers from 0")


def need_sha256(name: str, value: str) -> None:
    """The value is a SHA-256 digest in lower-case hex."""
    if not _SHA256.fullmatch(value):
        raise ValueError(f"{name} is not a SHA-256 digest in lower-case hex")
