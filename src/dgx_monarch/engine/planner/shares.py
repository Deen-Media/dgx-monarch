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
    """Share rows and parts out so that the work of a step takes equally long on every machine.

    Parts are coarse, so the rows make up for them: for every way to divide the
    parts, the rows are cut so that the longest sum of both is as short as the
    grid of ``block`` rows allows. Ways whose sums differ by less than one call
    of rows are called equal. Of those the one is taken whose machines wait
    least for each other, because parts can start only when the rows of all
    are there, and the other way round.

    Two machines try every way. More than two get their parts by pace.
    None when a machine would have no work.
    """
    count = len(work)
    blocks = -(-tokens // block)
    if blocks < count or parts < count:
        return None
    ways: list[tuple[int, ...]]
    if count <= 2:
        ways = [(parts,)] if count == 1 else [(first, parts - first) for first in range(1, parts)]
    else:
        ways = [_split(parts, [1 / row.parts for row in work])]
    found = []
    for way in ways:
        with_parts = [row.parts * held / parts for row, held in zip(work, way, strict=True)]
        rows = _cut_rows(tokens, block, [row.fixed + spent for row, spent in zip(work, with_parts, strict=True)],
                         [row.rows / tokens for row in work])
        with_rows = [row.fixed + row.rows * mine / tokens for row, mine in zip(work, rows, strict=True)]
        longest = max(a + b for a, b in zip(with_rows, with_parts, strict=True))
        found.append((max(with_rows) + max(with_parts) - longest, longest, Cut(rows, way)))
    enough = min(longest for _, longest, _ in found) + max(row.rows for row in work) * block / tokens
    return min((row for row in found if row[1] <= enough), key=lambda row: row[:2])[2]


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
    return _cut_rows(tokens, block, [Fraction(0)] * len(paces), [1 / Fraction(pace) for pace in paces])


def _cut_rows(tokens: int, block: int, beside: Sequence[Fraction], per_row: Sequence[Fraction]) -> tuple[int, ...]:
    """Give out whole blocks so that the longest of ``beside`` plus the time of the rows is as short as it can be.

    Each block goes to the machine that would be done with it first. That is the
    best way, because more rows never make a machine quicker. The last machine has
    the short block at the end of the clip, and every machine gets one at least.
    """
    count, blocks = len(beside), -(-tokens // block)
    short = [0] * (count - 1) + [blocks * block - tokens]

    def done(at: int, held: int) -> Fraction:
        return beside[at] + (held * block - short[at]) * per_row[at]

    # Without the grid all end at the same moment. What fits whole before it is given out in one go.
    speed = sum(1 / each for each in per_row)
    level = (tokens + sum(first / each for first, each in zip(beside, per_row, strict=True))) / speed
    held = [floor(((level - first) / each + less) / block)
            for first, each, less in zip(beside, per_row, short, strict=True)]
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
