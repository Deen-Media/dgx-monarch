"""The read order: which part of which layer goes into which slot, and when it may start."""
from __future__ import annotations

from collections.abc import Iterator, Sequence

from ..api.plan import MachinePlan, Read


def read_order(streamed: Sequence[int], steps: int, slots: int, reads_per_layer: int = 1) -> tuple[Read, ...]:
    """Every read of the clip, in order, without the layers that stay in memory.

    The order wraps: while the last layers of a step are computed, the first
    layers of the next step are already being read. The slots take turns. The
    first reads fill them before the first step, and nothing is read for a
    step after the last one. A layer that fills several slots is read part by
    part.
    """
    due = [(step, layer, part) for step in range(1, steps + 1) for layer in streamed for part in range(reads_per_layer)]
    reads = []
    for at, (step, layer, part) in enumerate(due):
        after_step, after_layer, after_part = due[at - slots] if at >= slots else (None, None, 0)
        reads.append(Read(step, layer, at % slots, after_step, after_layer, part, after_part))
    return tuple(reads)


def fill_order(plan: MachinePlan, steps: int) -> Iterator[tuple[int, int]]:
    """Every (layer, part) that one machine's forward passes ask for in ``steps`` steps, in that order.

    The layers that stay are named in every step like the others, each at its
    place, because the first step reads them as it passes. A clip that goes on
    after a saved step asks for the steps that are left.
    """
    layers = sorted(plan.resident_layers + plan.streamed_layers)
    return ((layer, part) for _ in range(steps) for layer in layers for part in range(plan.reads_per_layer))


def kept_fills(plan: MachinePlan) -> frozenset[tuple[int, int]]:
    """The (layer, part) that stay in memory: every part of every layer that stays.

    Each needs a slot of its own beside ``MachinePlan.slots``, which are for the others.
    """
    return frozenset((layer, part) for layer in plan.resident_layers for part in range(plan.reads_per_layer))
