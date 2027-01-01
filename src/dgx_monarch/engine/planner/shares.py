"""Who holds what: rows and parts per machine, and which layers stay in memory."""
from __future__ import annotations

from collections.abc import Sequence
from fractions import Fraction


def split(units: int, paces: Sequence[float]) -> tuple[int, ...] | None:
    """Divide whole units by pace, or None when a machine would get nothing.

    What rounding leaves over goes to the largest remainders, the earlier
    machine first. Fractions keep the result the same on every computer.
    """
    total = sum(Fraction(pace) for pace in paces)
    exact = [units * Fraction(pace) / total for pace in paces]
    found = [int(share) for share in exact]
    by_remainder = sorted(range(len(found)), key=lambda at: (found[at] - exact[at], at))
    for at in by_remainder[:units - sum(found)]:
        found[at] += 1
    return tuple(found) if all(found) else None


def split_rows(tokens: int, block: int, paces: Sequence[float]) -> tuple[int, ...] | None:
    """Divide rows in whole blocks. Only the last machine may end in a part of a block."""
    blocks = split(-(-tokens // block), paces)
    if blocks is None:
        return None
    rows = [count * block for count in blocks]
    rows[-1] -= sum(rows) - tokens
    return tuple(rows)


def spread(layers: Sequence[int], keep: int) -> tuple[int, ...]:
    """Choose ``keep`` layers at even distances.

    The layers are visited in a loop, so the distance from the last one of a
    step to the first one of the next step counts like any other.
    """
    count = len(layers)
    return tuple(layer for at, layer in enumerate(layers)
                 if (at + 1) * keep // count > at * keep // count)
