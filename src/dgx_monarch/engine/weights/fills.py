"""What one read brings: some neighbouring expert heads of one layer, as byte ranges of its file.

Direct reads want the place in the file and the address in memory to be equal
within a block. So a range is widened to whole blocks on both sides, and each
plane keeps the odd start that it has in the file.
"""
from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import NamedTuple

from ..unbuilt import NotBuiltYet


class Cut(NamedTuple):
    """One byte range and where it goes in the slot. ``start`` and ``at`` are equal modulo 4096."""

    file: Path
    start: int
    nbytes: int
    at: int


class Fill(NamedTuple):
    """One filling of a slot: part ``part`` of the heads of a layer, counted from 0 on this machine."""

    layer: int
    part: int
    cuts: tuple[Cut, ...]


def fill_of(layer: int, part: int, planes: Sequence[tuple[Path, int, int]]) -> Fill:
    """Place the planes, each (file, start, bytes), one behind the other in a slot. ``cuts`` keeps their order."""
    raise NotBuiltYet("placing the planes of a layer in a slot", "Fills", "LayerStream reads whole aligned pieces")
