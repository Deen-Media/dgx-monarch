"""What one read brings: some neighbouring expert heads of one layer, as byte ranges of its file.

Direct reads want the place in the file and the address in memory to be equal
within a block. So a range is widened to whole blocks on both sides, and each
plane keeps the odd start that it has in the file.
"""
from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import NamedTuple

from .buffers import ALIGN, round_up


class Blocks(NamedTuple):
    """Whole blocks around a byte range: where they start in the file, where in the slot, and how long they are."""

    start: int
    at: int
    nbytes: int


class Cut(NamedTuple):
    """One byte range and where it goes in the slot. ``start`` and ``at`` are equal modulo 4096.

    These are the plane's own bytes: a view of it is ``nbytes`` from ``at`` on.
    What the drive reads and what the slot gives up for it is ``blocks``.
    """

    file: Path
    start: int
    nbytes: int
    at: int

    @property
    def blocks(self) -> Blocks:
        """The range widened to whole blocks. The last one may reach past the end of the file."""
        odd = self.start % ALIGN
        return Blocks(self.start - odd, self.at - odd, round_up(odd + self.nbytes))


class Fill(NamedTuple):
    """One filling of a slot: part ``part`` of the heads of a layer, counted from 0 on this machine."""

    layer: int
    part: int
    cuts: tuple[Cut, ...]

    @property
    def slot_bytes(self) -> int:
        """How large a slot must be for it: the planes, and at most two blocks more for each."""
        return max(blocks.at + blocks.nbytes for blocks in (cut.blocks for cut in self.cuts))


def fill_of(layer: int, part: int, planes: Sequence[tuple[Path, int, int]]) -> Fill:
    """Place the planes, each (file, start, bytes), one behind the other in a slot. ``cuts`` keeps their order.

    No block of the slot serves two planes, also when one block of the file holds
    the end of one plane and the start of the next. That block is read twice.
    """
    if layer < 0 or part < 0:
        raise ValueError(f"layers and parts count from 0, not layer {layer} part {part}")
    if not planes:
        raise ValueError(f"layer {layer} part {part} names no plane; a fill needs at least one")
    cuts: list[Cut] = []
    room = 0
    for file, start, nbytes in planes:
        if start < 0 or nbytes <= 0:
            raise ValueError(f"{nbytes} bytes from byte {start} on are no range of {file.name}")
        cuts.append(Cut(file, start, nbytes, room + start % ALIGN))
        room += cuts[-1].blocks.nbytes
    return Fill(layer, part, tuple(cuts))
