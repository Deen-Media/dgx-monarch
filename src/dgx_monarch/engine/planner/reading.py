"""The read order: which layer goes into which slot, and when it may start."""
from __future__ import annotations

from collections.abc import Sequence

from ..api.plan import Read


def read_order(streamed: Sequence[int], steps: int, slots: int) -> tuple[Read, ...]:
    """Every read of the clip, in order.

    The order wraps: while the last layers of a step are computed, the first
    layers of the next step are already being read. The slots take turns. The
    first reads fill them before the first step, and nothing is read for a
    step after the last one.
    """
    due = [(step, layer) for step in range(1, steps + 1) for layer in streamed]
    reads = []
    for at, (step, layer) in enumerate(due):
        after = due[at - slots] if at >= slots else (None, None)
        reads.append(Read(step, layer, at % slots, *after))
    return tuple(reads)
