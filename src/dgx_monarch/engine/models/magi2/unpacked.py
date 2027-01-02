"""The bank of a source that unpacks expert heads itself, one at a time, for plain maths."""
from __future__ import annotations

from collections.abc import Callable, Mapping

import torch

from ...loop.contract import FusedExpertHead


class UnpackedBank:
    """Implements ``ExpertBank``, and is the ``with`` block that lends it.

    It has no packed planes, so no kernel can read it. Each head is read when it
    is asked for. The one before goes back then, and the last one at the end. After
    that the bank is closed.
    """

    form = "unpacked"
    planes: Mapping[str, torch.Tensor] = {}
    factors: Mapping[str, torch.Tensor] = {}

    def __init__(
        self, layer: int, heads: range, read: Callable[[int, int], FusedExpertHead],
        give_back: Callable[[FusedExpertHead], None] = lambda head: None,
    ) -> None:
        """``read`` takes the layer and the number of the head in it."""
        self.layer, self.heads = layer, heads
        self._read, self._give_back = read, give_back
        self._out: FusedExpertHead | None = None
        self._closed = False

    def plain(self, head: int) -> FusedExpertHead:
        """Read one head of the bank."""
        if self._closed:
            raise ValueError(f"this bank of layer {self.layer} was given back; ask the weights for another one")
        if not 0 <= head < len(self.heads):
            raise IndexError(f"head {head} is not one of the {len(self.heads)} in this bank")
        self._take_back()
        self._out = self._read(self.layer, self.heads[head])
        return self._out

    def __enter__(self) -> UnpackedBank:
        return self

    def __exit__(self, *error: object) -> None:
        self._closed = True
        self._take_back()

    def _take_back(self) -> None:
        out, self._out = self._out, None
        if out is not None:
            self._give_back(out)
