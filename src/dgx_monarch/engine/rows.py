"""How rows are cut: the block size of the operations, and the cut into pieces.

The operations compute in blocks and the planner shares rows out by them. One
number for both, in a module without torch, so a plan can never cut rows where
the operations refuse to.
"""
from __future__ import annotations

from collections.abc import Iterator

BLOCK_ROWS = 128


def spans(count: int, size: int | None) -> Iterator[tuple[int, int]]:
    """Cut ``count`` neighbours into pieces of ``size``, as (start, stop). The last may be shorter; None is one piece."""
    size = count if size is None else size
    if count < 1 or size < 1:
        raise ValueError(f"cannot cut {count} into pieces of {size}")
    for start in range(0, count, size):
        yield start, min(start + size, count)
