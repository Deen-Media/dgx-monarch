"""Row work in calls of one fixed row count.

A matrix library may take another code path for another row count, or for the
last rows of a call, and then the last bit of a row can differ. So every call
here has the same shape: BLOCK_ROWS rows, the last block filled up with zeros.
Rows are shared out on block edges only, which leaves each row at the same
place in the same kind of call on one machine or on four.
"""
from __future__ import annotations

from collections.abc import Callable

import torch

from ..rows import BLOCK_ROWS


def in_blocks(function: Callable[..., torch.Tensor], *rows: torch.Tensor) -> torch.Tensor:
    """Run ``function`` on blocks of BLOCK_ROWS rows and join the real rows of its results.

    Every tensor in ``rows`` has the rows as its first dimension. ``function``
    must treat each row alone and return one result row per input row. With no
    rows at all it still runs once, on zeros, to learn the result's shape.
    """
    if not rows:
        raise ValueError("in_blocks needs at least one tensor")
    count = rows[0].shape[0]
    if any(tensor.shape[0] != count for tensor in rows):
        raise ValueError(f"in_blocks got unequal row counts: {[tensor.shape[0] for tensor in rows]}")
    results = []
    for start in range(0, max(count, 1), BLOCK_ROWS):
        result = function(*(_full_block(tensor, start) for tensor in rows))
        if result.shape[0] != BLOCK_ROWS:
            raise ValueError(f"the function returned {result.shape[0]} rows for a block of {BLOCK_ROWS}")
        results.append(result[: max(0, min(BLOCK_ROWS, count - start))])
    return torch.cat(results)


def _full_block(tensor: torch.Tensor, start: int) -> torch.Tensor:
    """Copy the rows from ``start`` on into a new block, zeros after the last row."""
    block = tensor.new_zeros((BLOCK_ROWS, *tensor.shape[1:]))
    piece = tensor[start : start + BLOCK_ROWS]
    block[: piece.shape[0]] = piece
    return block
