"""What every part asks of the object that holds its weights.

A part asks for one layer after the other, for each tensor once per pass, and
drops a layer, or a group of them, before it asks for the next. Each part says
what a pass is. So the object may read from a drive, decode a stored form, or
hold everything; the part cannot tell.
"""
from __future__ import annotations

from collections.abc import Mapping
from typing import Protocol

import torch


class NamedTensors(Protocol):
    """Weights by their published names, decoded, in any floating type. A plain dictionary of tensors will do."""

    def __getitem__(self, name: str, /) -> torch.Tensor: ...


class TableTensors(NamedTensors, Protocol):
    """Weights with a table that is larger than any layer, and of which a pass needs a few rows."""

    def rows(self, name: str, numbers: torch.Tensor) -> torch.Tensor:
        """Return the rows with these numbers, in this order."""
        ...


class HeldTensors:
    """Weights that are all in memory already."""

    def __init__(self, tensors: Mapping[str, torch.Tensor]) -> None:
        self._tensors = tensors

    def __getitem__(self, name: str) -> torch.Tensor:
        return self._tensors[name]

    def rows(self, name: str, numbers: torch.Tensor) -> torch.Tensor:
        return self._tensors[name][numbers]


class Renamed:
    """The same weights under other names, for a file that is published with a second set of them."""

    def __init__(self, tensors: NamedTensors, table: Mapping[str, str]) -> None:
        self._tensors, self._table = tensors, table

    def __getitem__(self, name: str) -> torch.Tensor:
        return self._tensors[self._table[name]]
