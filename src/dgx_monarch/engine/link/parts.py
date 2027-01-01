"""Parts: how many rows or heads each rank holds, in rank order."""
from __future__ import annotations

from collections.abc import Sequence


def check_parts(parts: Sequence[int], total: int, edge: int, borders: Sequence[int] = ()) -> None:
    """Refuse parts that do not add up, or that start anywhere but on a whole unit of ``edge``.

    The units are counted from 0, and again from each of the ``borders``. A rank
    may hold nothing. Only the end of the whole may fall inside a unit, or a border.
    """
    if any(part < 0 for part in parts) or sum(parts) != total:
        raise ValueError(f"the parts {tuple(parts)} do not add up to {total}")
    start = 0
    for rank, part in enumerate(parts):
        if part and (start - max((border for border in borders if border <= start), default=0)) % edge:
            raise ValueError(f"rank {rank} starts at {start}, which is not a multiple of {edge}"
                             f"{f' behind one of the borders {tuple(borders)}' if borders else ''}")
        start += part


def part_range(parts: Sequence[int], rank: int) -> slice:
    """Return the slice of the whole that ``rank`` holds."""
    start = sum(parts[:rank])
    return slice(start, start + parts[rank])
