"""The weights of a network during a job: what they gave is counted, and they can be let go of."""
from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from typing import Any

import torch

from ..loop.contract import ExpertHead, FusedExpertHead
from ..maths.contract import ExpertBank


class CountedWeights:
    """Stands between a forward pass and its source of weights, and changes no tensor.

    It implements ``OpenWeights``, and ``WeightSource`` or ``BankSource`` as its
    source does. A tensor got by name is kept here to the end, so a source that
    reads the drive at each request does so once in a job. The source must
    therefore leave the memory of such an answer alone. A bank is never kept here: it
    goes back to the source when its ``with`` block ends. ``kept`` says how many bytes
    of such banks the source holds on to by itself.
    """

    def __init__(self, source: Any, identity: str, kept: Callable[[], int] = lambda: 0) -> None:
        self._source, self._kept = source, kept
        self._identity = identity
        self._named: dict[str, torch.Tensor] = {}
        self._held: dict[str, int] = {}  # expert heads that the source keeps
        self._given = 0

    @property
    def identity(self) -> str:
        """Which weights these are."""
        return self._identity

    @property
    def held_bytes(self) -> int:
        """What stays in memory because it was asked for, here and in the source."""
        return sum(tensor.nbytes for tensor in self._named.values()) + sum(self._held.values()) + self._kept()

    @property
    def given_bytes(self) -> int:
        """The bytes of every tensor, bank and head that was asked for, each time it was."""
        return self._given

    def __getitem__(self, name: str) -> torch.Tensor:
        """Return a tensor that every rank holds whole."""
        source = self._open()
        if name not in self._named:
            self._named[name] = source[name]
        found = self._named[name]
        self._given += found.nbytes
        return found

    def expert_head(self, layer: int, head: int) -> ExpertHead:
        """Return the expert weights of one head of one layer. The source keeps them."""
        found: ExpertHead = self._open().expert_head(layer, head)
        self._held[f"experts of layer {layer}, head {head}"] = self._count(found)
        return found

    @contextmanager
    def bank(self, layer: int, heads: range) -> Iterator[ExpertBank]:
        """Lend the bank of the source."""
        with self._open().bank(layer, heads) as bank:
            self._count(bank.planes.values())
            yield _CountedBank(bank, self)

    def close(self) -> None:
        """Close the source if it can be closed, and forget it. A second call does nothing."""
        source, self._source, self._kept = self._source, None, lambda: 0
        self._named.clear()
        self._held.clear()
        if hasattr(source, "close"):
            source.close()

    def _open(self) -> Any:
        if self._source is None:
            raise ValueError("these weights are closed; open them again for another clip")
        return self._source

    def _count(self, parts: Any) -> int:
        size = sum(part.nbytes for part in parts)
        self._given += size
        return size


class _CountedBank:
    """A bank that counts the heads which its source unpacks. A bank with packed planes was counted when it was lent."""

    def __init__(self, bank: ExpertBank, weights: CountedWeights) -> None:
        self._bank, self._weights = bank, weights
        self.layer: int = bank.layer
        self.heads: range = bank.heads
        self.form: str = bank.form
        self.planes: Mapping[str, torch.Tensor] = bank.planes
        self.factors: Mapping[str, torch.Tensor] = bank.factors

    def plain(self, head: int) -> FusedExpertHead:
        """Decode one head of the bank."""
        found = self._bank.plain(head)
        if not self.planes:
            self._weights._count(found)
        return found
