"""One fill: where each plane of a run of heads goes in a slot, and what of it the drive reads."""
from __future__ import annotations

from pathlib import Path

import pytest
from hypothesis import given
from hypothesis import strategies as st

from dgx_monarch.engine.weights.buffers import ALIGN
from dgx_monarch.engine.weights.fills import Blocks, Cut, fill_of

FILE = Path("weights.safetensors")
NUMBERS = st.integers(0, 5 * ALIGN)


@given(st.lists(st.tuples(NUMBERS, NUMBERS.map(lambda size: size + 1)), min_size=1, max_size=6))
def test_every_plane_keeps_its_odd_start_and_shares_no_block_of_the_slot(ranges):
    fill = fill_of(3, 1, [(FILE, start, nbytes) for start, nbytes in ranges])
    assert (fill.layer, fill.part) == (3, 1)
    assert [(cut.file, cut.start, cut.nbytes) for cut in fill.cuts] == [(FILE, *each) for each in ranges]
    end = 0
    for cut in fill.cuts:
        start, at, nbytes = cut.blocks
        assert cut.start % ALIGN == cut.at % ALIGN
        assert start % ALIGN == at % ALIGN == nbytes % ALIGN == 0
        assert start <= cut.start < start + ALIGN and 0 <= start + nbytes - (cut.start + cut.nbytes) < ALIGN
        assert cut.at - at == cut.start - start
        assert at == end  # right behind the blocks of the plane before
        end = at + nbytes
    assert fill.slot_bytes == end < sum(nbytes for _, nbytes in ranges) + 2 * ALIGN * len(ranges)


def test_neighbours_in_the_file_get_blocks_of_their_own():
    first, second = fill_of(0, 0, [(FILE, 100, 5000), (FILE, 5100, 10)]).cuts
    assert first == Cut(FILE, 100, 5000, 100) and first.blocks == Blocks(0, 0, 2 * ALIGN)
    assert second == Cut(FILE, 5100, 10, 2 * ALIGN + 5100 - ALIGN)
    assert second.blocks == Blocks(ALIGN, 2 * ALIGN, ALIGN)  # the block that both share in the file is read twice


@pytest.mark.parametrize(("start", "nbytes", "blocks"), [
    (0, 1, Blocks(0, 0, ALIGN)),
    (0, ALIGN, Blocks(0, 0, ALIGN)),
    (ALIGN - 1, 2, Blocks(0, 0, 2 * ALIGN)),  # two bytes on both sides of a border
    (3, ALIGN, Blocks(0, 0, 2 * ALIGN)),
    (ALIGN + 3, ALIGN - 3, Blocks(ALIGN, 0, ALIGN)),
])
def test_a_range_is_widened_to_the_blocks_that_it_touches_and_no_further(start, nbytes, blocks):
    assert fill_of(0, 0, [(FILE, start, nbytes)]).cuts[0].blocks == blocks


def test_who_knows_the_format_says_which_planes_are_scales():
    planes = [(FILE, 0, 10), (FILE, 10, 20), (FILE, 30, 5)]
    assert [cut.scales for cut in fill_of(0, 0, planes).cuts] == [False, False, False]
    marked = fill_of(0, 0, planes, frozenset({1}))
    assert [cut.scales for cut in marked.cuts] == [False, True, False]
    assert marked.slot_bytes == fill_of(0, 0, planes).slot_bytes
    with pytest.raises(ValueError, match=r"has 3 planes and none at the places \[-1, 3\]"):
        fill_of(0, 0, planes, frozenset({1, 3, -1}))


@pytest.mark.parametrize(("layer", "part", "planes", "words"), [
    (-1, 0, [(FILE, 0, 1)], "count from 0"),
    (0, -1, [(FILE, 0, 1)], "count from 0"),
    (0, 0, [], "at least one"),
    (0, 0, [(FILE, -1, 1)], "no range of weights.safetensors"),
    (0, 0, [(FILE, 0, 0)], "no range of weights.safetensors"),
])
def test_what_cannot_be_a_fill_is_refused(layer, part, planes, words):
    with pytest.raises(ValueError, match=words):
        fill_of(layer, part, planes)
