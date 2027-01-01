"""Who holds what: rows and parts per machine, and which layers stay in memory."""
from __future__ import annotations

from collections.abc import Sequence
from fractions import Fraction


def split(units: int, paces: Sequence[float]) -> tuple[int, ...] | None:
    """Divide whole units by pace, or None when there are fewer units than machines.

    A machine whose share is below one unit gets one, and the others share the
    rest by pace. What rounding leaves over goes to the largest remainders, the
    earlier machine first. Fractions keep the result the same on every computer.
    """
    if units < len(paces):
        return None
    found = [1] * len(paces)
    sharing = list(range(len(paces)))
    while True:
        rest = units - (len(paces) - len(sharing))
        total = sum(Fraction(paces[at]) for at in sharing)
        exact = {at: rest * Fraction(paces[at]) / total for at in sharing}
        enough = [at for at in sharing if exact[at] >= 1]
        if enough == sharing:
            break
        sharing = enough  # never empty: the rest is at least one unit for each
    for at in sharing:
        found[at] = int(exact[at])
    by_remainder = sorted(sharing, key=lambda at: (found[at] - exact[at], at))
    for at in by_remainder[:units - sum(found)]:
        found[at] += 1
    return tuple(found)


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
