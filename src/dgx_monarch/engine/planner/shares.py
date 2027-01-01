"""Who holds what: rows and parts per machine, and which layers stay in memory."""
from __future__ import annotations

import heapq
from collections.abc import Sequence
from fractions import Fraction
from math import floor
from typing import NamedTuple


class Work(NamedTuple):
    """Seconds that one machine would take in a step if it had everything, from measured times and its own pace."""

    fixed: Fraction
    rows: Fraction  # for all rows
    parts: Fraction  # for all parts


class Cut(NamedTuple):
    """Rows and parts of each machine, in the order of the machines."""

    rows: tuple[int, ...]
    parts: tuple[int, ...]


def share_out(tokens: int, block: int, parts: int, work: Sequence[Work]) -> Cut | None:
    """Share rows and parts out so that a step is as short as whole parts and the grid of ``block`` rows allow.

    In every layer parts can start only when the rows of all machines are there, and
    rows only when all parts are. So a step takes the longest work with rows plus
    the longest work with parts, and each of the two is made as short as it can be by
    itself. More rows cannot make up for fewer parts: the others would wait for them.

    None when a machine would have no work.
    """
    if -(-tokens // block) < len(work) or parts < len(work):
        return None
    return Cut(_give_out(tokens, block, [row.fixed for row in work], [row.rows / tokens for row in work]),
               _give_out(parts, 1, [Fraction(0)] * len(work), [row.parts for row in work]))


def split(units: int, paces: Sequence[float]) -> tuple[int, ...] | None:
    """Divide whole units by pace, or None when there are fewer units than machines.

    A machine whose share is below one unit gets one, and the others share the
    rest by pace. What rounding leaves over goes to the largest remainders, the
    earlier machine first. Fractions keep the result the same on every computer.
    """
    return None if units < len(paces) else _split(units, [Fraction(pace) for pace in paces])


def _split(units: int, paces: Sequence[Fraction]) -> tuple[int, ...]:
    found = [1] * len(paces)
    sharing = list(range(len(paces)))
    while True:
        rest = units - (len(paces) - len(sharing))
        total = sum(paces[at] for at in sharing)
        exact = {at: rest * paces[at] / total for at in sharing}
        enough = [at for at in sharing if exact[at] >= 1]
        if enough == sharing:
            break
        sharing = enough  # never empty: the rest is at least one unit for each
    for at in sharing:
        found[at] = floor(exact[at])
    by_remainder = sorted(sharing, key=lambda at: (found[at] - exact[at], at))
    for at in by_remainder[:units - sum(found)]:
        found[at] += 1
    return tuple(found)


def split_rows(tokens: int, block: int, paces: Sequence[float]) -> tuple[int, ...] | None:
    """Divide rows by pace in whole blocks. Only the last machine may end in a part of a block."""
    if -(-tokens // block) < len(paces):
        return None
    return _give_out(tokens, block, [Fraction(0)] * len(paces), [1 / Fraction(pace) for pace in paces])


def _give_out(units: int, block: int, beside: Sequence[Fraction], per_unit: Sequence[Fraction]) -> tuple[int, ...]:
    """Give out whole blocks so that the longest of ``beside`` plus the time of the units is as short as it can be.

    Each block goes to the machine that would be done with it first. That is the
    best way, because more units never make a machine quicker. The last machine has
    the short block at the end, and every machine gets one at least.
    """
    count, blocks = len(beside), -(-units // block)
    short = [0] * (count - 1) + [blocks * block - units]

    def done(at: int, held: int) -> Fraction:
        return beside[at] + (held * block - short[at]) * per_unit[at]

    # Without the grid all end at the same moment. What fits whole before it is given out in one go.
    speed = sum(1 / each for each in per_unit)
    level = (units + sum(first / each for first, each in zip(beside, per_unit, strict=True))) / speed
    held = [floor(((level - first) / each + less) / block)
            for first, each, less in zip(beside, per_unit, short, strict=True)]
    if min(held) < 1:
        held = [1] * count
    waiting = [(done(at, held[at] + 1), at) for at in range(count)]
    heapq.heapify(waiting)
    for _ in range(blocks - sum(held)):
        _, at = waiting[0]
        held[at] += 1
        heapq.heapreplace(waiting, (done(at, held[at] + 1), at))
    return tuple(mine * block - less for mine, less in zip(held, short, strict=True))


def spread(layers: Sequence[int], keep: int) -> tuple[int, ...]:
    """Choose ``keep`` layers at even distances.

    The layers are visited in a loop, so the distance from the last one of a
    step to the first one of the next step counts like any other.
    """
    count = len(layers)
    return tuple(layer for at, layer in enumerate(layers)
                 if (at + 1) * keep // count > at * keep // count)
