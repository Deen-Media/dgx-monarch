"""Reads fills ahead of the GPU, in the order of the plan."""
from __future__ import annotations

from collections.abc import Iterator
from typing import Any

from ..unbuilt import NotBuiltYet
from .fills import Fill
from .reader import Backend
from .slots import Lease, SlotPool


def _unbuilt() -> NotBuiltYet:
    return NotBuiltYet("reading fills in the order of a plan", "Fills", "LayerStream reads one file over and over")


class FillStream:
    """One thread that fills slots, for one clip after the other.

    The stream and its pool live as long as the model does, and so do the kept
    fills. Each clip brings its own order.
    """

    def __init__(self, backend: Backend, pool: SlotPool) -> None:
        """Take over a reader and a pool. Nothing is read before ``start``."""
        raise _unbuilt()

    def start(self, order: Iterator[Fill], kept: frozenset[tuple[int, int]]) -> None:
        """Begin to read a clip's fills. ``kept`` names those that stay in memory, as (layer, part).

        A kept fill that is there already is not read again, and one that is no
        longer named gives its slot back. Nothing is read after the last entry of
        ``order``. Every lease of the clip before is released by then, except for
        kept fills. What that clip left unread or untaken is dropped, as when it
        was cancelled in the middle.
        """
        raise _unbuilt()

    def take(self, layer: int, part: int) -> Lease:
        """Claim a fill for the GPU; ``pool.buffer(lease)`` is its memory.

        It is the only place where the CPU may wait for the drive.
        """
        raise _unbuilt()

    def release(self, lease: Lease, *streams: Any) -> None:
        """Hand a slot back once its last kernel is queued on ``streams``. For a kept fill it does nothing."""
        raise _unbuilt()

    def stop(self) -> None:
        """End the reading for good, with the life of the model and not of a clip.

        When this returns, nothing writes into the slots any more.
        """
        raise _unbuilt()
