"""What the loop asks of a model, and what a model's forward may ask of the loop.

Model code imports this module, ``maths/contract.py`` and ``ops`` only. It sees
its own rows and never a rank, a cable, a disk or a kernel.

``RowWork`` moves rows between ranks and counts. ``Maths`` does the sums, and
``BankSource`` lends the weights. A small model may add its own sums with ``ops``
and take its weights from a ``WeightSource``.
"""
from __future__ import annotations

from contextlib import AbstractContextManager
from typing import NamedTuple, Protocol

import torch

from ..maths.contract import ExpertBank, FusedExpertHead, MathsSizes, Weight
from ..pending import Pending

__all__ = [
    "ROUTED_ROWS",
    "BankSource",
    "ExpertHead",
    "FusedExpertHead",
    "Latent",
    "Pending",
    "RowWork",
    "StepModel",
    "Weight",
    "WeightSource",
]

# The counter of the rows that experts worked on, one for every chosen expert of every head. Each finished step keeps it.
ROUTED_ROWS = "routed rows"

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
    """Where a clip's weights come from when gate and up of an expert are two matrices.

    The forward asks by name or by head and never learns what stands behind it.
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


class BankSource(Protocol):
    """Where a clip's weights come from when its experts are lent bank by bank, as they lie in the file or unpacked."""

    @property
    def identity(self) -> str:
        """Which weights these are, with every extra weight file and its strength. It goes into the clip's key."""
        ...

    def __getitem__(self, name: str) -> Weight:
        """Return a weight that every rank holds whole.

        It is good until the next ``next_layer()`` and not longer, so a forward
        asks again in every layer and keeps nothing. Inside the layers, a matrix
        for ``linear``, ``gated`` or the walk comes as [1 or classes, width out,
        width in], and a scale of a norm as [1 or classes, width]. They are passed
        on unseen. Every other tensor has the shape that it has in the file.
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

    def all_rows(self, mine: torch.Tensor) -> Pending:
        """Start to gather [my rows, ...] to [all rows, ...].

        This exchange and the two below keep the number type that they are given
        and round nothing. The model rounds before it hands a tensor over, and it
        does so on one rank too: where nothing crosses, the bytes must be the same.
        A rank without rows or heads starts every one of them as well.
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

    def need_finite(self, place: str, rows: torch.Tensor) -> None:
        """Count the rows that hold a number that is not finite. One of them on any rank ends the clip with this step.

        ``place`` names what the rows come out of, for example a layer. The first
        place in a step that lost a row is the one that the error names.
        """
        ...

    def sizes(self, experts: int, expert_width: int, expert_hidden: int) -> MathsSizes:
        """Return the sizes that the maths of this clip is made for: my rows, the calls, the borders, and these three."""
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
