"""The order of a clip's reads when a layer fills several slots, for one machine and for two."""
from __future__ import annotations

from dataclasses import replace
from itertools import islice, pairwise

import pytest

from dgx_monarch.engine.api import MachinePlan
from dgx_monarch.engine.planner.reading import fill_order, kept_fills, read_order
from dgx_monarch.engine.planner.shares import spread

LAYERS = tuple(range(2, 38))
SLOTS = 3


def machine(first: int, parts: int, keep: int, steps: int, each: int | None = 8, layers: tuple[int, ...] = LAYERS,
            ) -> MachinePlan:
    """A machine with ``parts`` of 16 heads and ``keep`` layers that stay."""
    resident = spread(layers, keep)
    streamed = tuple(layer for layer in layers if layer not in resident)
    reads = read_order(streamed, steps, SLOTS, -(-parts // (each or parts)))
    return MachinePlan("m", 0, 128, first, parts, 10**12, (), resident, streamed, 1000 * parts, SLOTS, reads, (), (),
                       parts_per_read=each)


@pytest.mark.parametrize(("plan", "reads_per_layer", "kept"), [
    (machine(0, 8, 12, 3), 1, 12),  # the first of two machines
    (machine(8, 8, 12, 3), 1, 12),  # the second
    (machine(0, 9, 10, 3), 2, 20),  # unequal shares: one machine needs a second, short read
    (machine(9, 7, 13, 3), 1, 13),
    (machine(0, 16, 5, 3), 2, 10),  # one machine alone
    (machine(0, 16, 36, 3), 2, 72),  # everything stays
    (machine(0, 16, 0, 3, None), 1, 0),
])
def test_every_step_asks_for_every_part_of_every_layer_in_turn(plan, reads_per_layer, kept):
    order = list(fill_order(plan, 3))
    step = [(layer, part) for layer in LAYERS for part in range(reads_per_layer)]
    assert order == step * 3
    stay = kept_fills(plan)
    assert len(stay) == kept and {layer for layer, _ in stay} == set(plan.resident_layers)
    # What does not stay is read in the order of the plan's own table, and its bytes are whole layers.
    assert [(read.layer, read.part) for read in plan.reads] == [each for each in order if each not in stay]
    assert sum(plan.bytes_of(read) for read in plan.reads) == 3 * plan.read_bytes_per_step


def test_the_layers_that_stay_lie_evenly_between_the_others():
    plan = machine(0, 8, 12, 1)
    at = [place for place, each in enumerate(fill_order(plan, 2)) if each in kept_fills(plan)]
    assert {after - before for before, after in pairwise(at)} == {3}


def test_the_order_of_a_long_clip_is_not_written_down_in_advance():
    order = fill_order(machine(0, 8, 12, 1), 10**12)
    assert list(islice(order, 2)) == [(2, 0), (3, 0)]


def test_a_read_waits_for_the_part_that_frees_its_slot():
    reads = read_order((1, 4), steps=2, slots=3, reads_per_layer=2)
    assert [(r.step, r.layer, r.part, r.slot, r.after_step, r.after_layer, r.after_part) for r in reads] == [
        (1, 1, 0, 0, None, None, 0), (1, 1, 1, 1, None, None, 0), (1, 4, 0, 2, None, None, 0),
        (1, 4, 1, 0, 1, 1, 0),
        (2, 1, 0, 1, 1, 1, 1), (2, 1, 1, 2, 1, 4, 0), (2, 4, 0, 0, 1, 4, 1), (2, 4, 1, 1, 2, 1, 0),
    ]


@pytest.mark.parametrize("reads_per_layer", [1, 2, 3])
def test_no_read_goes_into_a_slot_that_still_waits_for_its_turn(reads_per_layer):
    held: dict[int, tuple[int | None, int | None, int]] = {}
    for read in read_order((0, 2, 3, 7), 4, SLOTS, reads_per_layer):
        assert (read.after_step, read.after_layer, read.after_part) == held.get(read.slot, (None, None, 0))
        held[read.slot] = (read.step, read.layer, read.part)


def test_the_orders_of_three_steps_are_those_written_by_hand():
    """Five layers of two parts, layer 2 stays, three slots. Step, layer, part, slot, and what must be computed before."""
    step = [(0, 0), (0, 1), (1, 0), (1, 1), (2, 0), (2, 1), (3, 0), (3, 1), (4, 0), (4, 1)]
    by_hand = [
        (1, 0, 0, 0, None, None, 0), (1, 0, 1, 1, None, None, 0), (1, 1, 0, 2, None, None, 0),
        (1, 1, 1, 0, 1, 0, 0), (1, 3, 0, 1, 1, 0, 1), (1, 3, 1, 2, 1, 1, 0), (1, 4, 0, 0, 1, 1, 1), (1, 4, 1, 1, 1, 3, 0),
        (2, 0, 0, 2, 1, 3, 1), (2, 0, 1, 0, 1, 4, 0), (2, 1, 0, 1, 1, 4, 1), (2, 1, 1, 2, 2, 0, 0),
        (2, 3, 0, 0, 2, 0, 1), (2, 3, 1, 1, 2, 1, 0), (2, 4, 0, 2, 2, 1, 1), (2, 4, 1, 0, 2, 3, 0),
        (3, 0, 0, 1, 2, 3, 1), (3, 0, 1, 2, 2, 4, 0), (3, 1, 0, 0, 2, 4, 1), (3, 1, 1, 1, 3, 0, 0),
        (3, 3, 0, 2, 3, 0, 1), (3, 3, 1, 0, 3, 1, 0), (3, 4, 0, 1, 3, 1, 1), (3, 4, 1, 2, 3, 3, 0),
    ]
    plan = machine(0, 16, 1, 3, layers=tuple(range(5)))
    assert plan.resident_layers == (4,)  # the last one of five; the list by hand is about one in the middle
    plan = replace(plan, resident_layers=(2,), streamed_layers=(0, 1, 3, 4), reads=read_order((0, 1, 3, 4), 3, 3, 2))
    assert [(r.step, r.layer, r.part, r.slot, r.after_step, r.after_layer, r.after_part) for r in plan.reads] == by_hand
    assert list(fill_order(plan, 3)) == step + step + step
    assert kept_fills(plan) == {(2, 0), (2, 1)}
