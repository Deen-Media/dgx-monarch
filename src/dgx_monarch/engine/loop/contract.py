"""What the loop asks of a model, and what a model's forward may ask of the loop.

Model code imports this module, ``maths/contract.py`` and ``ops`` only. It sees
its own rows and never a rank, a cable, a disk or a kernel.

Two ways stand side by side here. ``attention``, ``experts``, ``look_at_all``
and ``expert_pieces`` with the sources ``WeightSource`` and
``FusedWeightSource`` are the slow path, which runs. ``all_rows``, ``to_heads``,
``from_heads``, ``fills`` and ``count`` with ``BankSource`` and ``Maths`` are
what streamed weights and fast kernels need.
"""
from __future__ import annotations

from collections.abc import Callable
from contextlib import AbstractContextManager
from typing import NamedTuple, Protocol

import torch

from ..maths.contract import ExpertBank, FusedExpertHead, Weight
from ..ops import GroupedRows
from ..pending import Pending

__all__ = [
    "BankSource",
    "ExpertHead",
    "FusedExpertHead",
    "FusedWeightSource",
    "Latent",
    "Pending",
    "RowWork",
    "StepModel",
    "Weight",
    "WeightSource",
]

# Everything that goes from one step to the next, by name: the parts of a clip that are being denoised, for example a
# picture and a sound part, and what a sampler remembers. Saved steps hold all of it.
Latent = dict[str, torch.Tensor]


class ExpertHead(NamedTuple):
    """The expert weights of one head."""

    router: torch.Tensor  # [experts, width]
    gate: torch.Tensor  # [experts, hidden, width]
    up: torch.Tensor  # [experts, hidden, width]
    down: torch.Tensor  # [experts, width, hidden]


class WeightSource(Protocol):
    """Where a clip's weights come from: random numbers here, prepared files later.

    The forward asks by name or by head and never learns which it was.
    """

    @property
    def identity(self) -> str:
        """Which weights these are. It goes into the clip's key."""
        ...

    def __getitem__(self, name: str) -> torch.Tensor:
        """Return a tensor that every rank holds whole."""
        ...

    def expert_head(self, layer: int, head: int) -> ExpertHead:
        """Return the expert weights of one head of one layer."""
        ...


class FusedWeightSource(Protocol):
    """A ``WeightSource`` for a model with fused experts."""

    @property
    def identity(self) -> str:
        """Which weights these are. It goes into the clip's key."""
        ...

    def __getitem__(self, name: str) -> torch.Tensor:
        """Return a tensor that every rank holds whole."""
        ...

    def fused_expert_head(self, layer: int, head: int) -> FusedExpertHead:
        """Return the expert weights of one head of one layer."""
        ...


class BankSource(Protocol):
    """Where a clip's weights come from when its experts are read as they lie in the file.

    It takes the place of ``FusedWeightSource``.
    """

    @property
    def identity(self) -> str:
        """Which weights these are, with every extra weight file and its strength. It goes into the clip's key."""
        ...

    def __getitem__(self, name: str) -> Weight:
        """Return a weight that every rank holds whole.

        It is good until the next ``next_layer()`` and not longer, so a forward
        asks again in every layer and keeps nothing. What goes into ``linear`` or
        ``gated`` comes as [1 or classes, width out, width in] and is passed on
        unseen. Every other tensor has the shape that it has in the file.
        """
        ...

    def bank(self, layer: int, heads: range) -> AbstractContextManager[ExpertBank]:
        """Lend the expert weights of some neighbouring heads of one layer, one of the ranges of ``fills()``.

        Every kernel that reads them is queued inside the ``with`` block.
        Leaving it gives the memory back for the next read.
        """
        ...


class RowWork(Protocol):
    """The services a forward uses for everything that is not plain work on its own rows."""

    def mine(self, whole: torch.Tensor) -> torch.Tensor:
        """Return my rows of a tensor that holds all rows."""
        ...

    def next_layer(self) -> None:
        """Mark the start of a layer; a cancelled clip ends here."""
        ...

    def attention(
        self,
        queries: torch.Tensor,
        keys: torch.Tensor,
        values: torch.Tensor,
        sink_key: torch.Tensor,
        sink_value: torch.Tensor,
    ) -> torch.Tensor:
        """Let my rows look at all rows; every input but the sink is [my rows, heads, width]."""
        ...

    def experts(
        self, rows: torch.Tensor, bank: Callable[[int], ExpertHead], k: int, limit: float
    ) -> torch.Tensor:
        """Route my rows [my rows, heads, width] through ``k`` experts per head; ``bank`` gives a head's weights."""
        ...

    def look_at_all(
        self,
        queries: torch.Tensor,
        keys: torch.Tensor,
        values: torch.Tensor,
        look: Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor],
    ) -> torch.Tensor:
        """Return ``look(my queries, keys of all rows, values of all rows)``.

        For a model whose attention is not the one above. ``look`` must treat each query row alone.
        """
        ...

    def expert_pieces(
        self, rows: torch.Tensor, piece: Callable[[range, torch.Tensor], GroupedRows]
    ) -> torch.Tensor:
        """Send my rows [my rows, heads, width] to where their expert heads are, and bring the answers back.

        ``piece`` gets some heads and all rows of these heads, [all rows, heads,
        width], and returns as many rows with the loads that it counted. For a
        model whose experts are not the ones above.
        """
        ...

    def all_rows(self, mine: torch.Tensor) -> Pending:
        """Start to gather [my rows, ...] to [all rows, ...].

        This exchange and the two below keep the number type that they are given
        and round nothing. The model rounds before it hands a tensor over, and it
        does so on one rank too: where nothing crosses, the bytes must be the same.
        """
        ...

    def to_heads(self, mine: torch.Tensor) -> Pending:
        """Start to turn [my rows, all heads, width] into [all rows, my heads, width], in the type that it has."""
        ...

    def from_heads(self, answers: torch.Tensor) -> Pending:
        """Start to turn [all rows, my heads, width] back into [my rows, all heads, width]."""
        ...

    def fills(self) -> tuple[range, ...]:
        """Return my expert heads by their numbers in the layer, rising, one range for each ``bank``. None when I hold none."""
        ...

    def count(self, name: str, number: torch.Tensor) -> None:
        """Add to a counter of this step. The CPU reads it once, at the end of the step."""
        ...


class StepModel(Protocol):
    """One clip of one model, ready to run.

    One step here is one run of the network. A sampler that runs the network
    twice for a step counts two, and every one of them can be saved and continued
    from. What a sampler remembers between steps are named tensors of the
    ``Latent``. They are there from ``first_latent()`` on, with the same shapes
    and types to the end, and nothing else carries over.
    """

    @property
    def key(self) -> str:
        """Everything that decides the result, as one digest. Saved steps carry it."""
        ...

    @property
    def steps(self) -> int:
        """Runs of the network. The number that the user gave is ``Job.steps``."""
        ...

    @property
    def rows(self) -> int: ...

    @property
    def borders(self) -> tuple[int, ...]:
        """Row numbers, rising, where a new sequence begins: rows look only at rows between the same two borders.

        The numbering of calls starts again there, and a cut between ranks may lie
        there. Empty for a network that sees the whole clip in one sequence.
        """
        ...

    @property
    def heads(self) -> int:
        """Heads of the expert banks."""
        ...

    @property
    def piece_heads(self) -> int:
        """Heads per expert call; ranks hold whole pieces."""
        ...

    def first_latent(self) -> Latent:
        """Return the starting noise."""
        ...

    def predict(self, work: RowWork, latent: Latent, step: int) -> torch.Tensor:
        """Run the forward for ``step``, counted from 0, and return my rows of the prediction."""
        ...

    def advance(self, latent: Latent, prediction: torch.Tensor, step: int) -> Latent:
        """Take one sampler step with the prediction of all rows."""
        ...
