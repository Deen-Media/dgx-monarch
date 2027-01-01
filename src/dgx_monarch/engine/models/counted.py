"""The weights of a network during a job: what they gave is counted, banks go back in time, and they can be let go of."""
from __future__ import annotations

from typing import Any

import torch

from ..loop.contract import ExpertHead, FusedExpertHead


class CountedWeights:
    """Stands between a forward pass and its source of weights, and changes no tensor.

    It implements ``OpenWeights``, and ``WeightSource`` or ``FusedWeightSource``
    as its source does. A tensor got by name is kept here to the end, so a source
    that reads the drive at each request does so once in a job. The source must
    therefore leave the memory of such an answer alone. With
    ``banks_out`` None the source keeps the banks. With a number it takes banks
    back: only so many are out at once, and the oldest goes back, through the
    source's ``give_back``, before the next one is asked for.
    """

    def __init__(self, source: Any, identity: str, banks_out: int | None = None) -> None:
        if banks_out is not None and banks_out < 1:
            raise ValueError(f"{banks_out} banks cannot be out at once; one call of experts needs at least 1")
        self._source, self._banks_out = source, banks_out
        self._identity = identity
        self._named: dict[str, torch.Tensor] = {}
        self._held: dict[str, int] = {}  # banks that the source keeps
        self._out: list[ExpertHead | FusedExpertHead] = []
        self._given = 0

    @property
    def identity(self) -> str:
        """Which weights these are."""
        return self._identity

    @property
    def held_bytes(self) -> int:
        """What is in memory now because it was asked for."""
        named = sum(tensor.nbytes for tensor in self._named.values())
        return named + sum(self._held.values()) + sum(_bytes(bank) for bank in self._out)

    @property
    def given_bytes(self) -> int:
        """The bytes of every tensor and bank that was asked for, each time it was."""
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
        """Return the expert weights of one head of one layer."""
        self._make_room()
        found: ExpertHead = self._open().expert_head(layer, head)
        self._note(layer, head, found)
        return found

    def fused_expert_head(self, layer: int, head: int) -> FusedExpertHead:
        """The same for a model with fused experts."""
        self._make_room()
        found: FusedExpertHead = self._open().fused_expert_head(layer, head)
        self._note(layer, head, found)
        return found

    def close(self) -> None:
        """Give every bank back, close the source if it can be closed, and forget it. A second call does nothing."""
        source, self._source = self._source, None
        while self._out and source is not None:
            source.give_back(self._out.pop(0))
        self._named.clear()
        self._held.clear()
        if hasattr(source, "close"):
            source.close()

    def _open(self) -> Any:
        if self._source is None:
            raise ValueError("these weights are closed; open them again for another clip")
        return self._source

    def _make_room(self) -> None:
        source = self._open()
        while self._banks_out is not None and len(self._out) >= self._banks_out:
            source.give_back(self._out.pop(0))

    def _note(self, layer: int, head: int, bank: ExpertHead | FusedExpertHead) -> None:
        self._given += _bytes(bank)
        if self._banks_out is None:
            self._held[f"experts of layer {layer}, head {head}"] = _bytes(bank)
        else:
            self._out.append(bank)


def _bytes(bank: ExpertHead | FusedExpertHead) -> int:
    return sum(part.nbytes for part in bank)
