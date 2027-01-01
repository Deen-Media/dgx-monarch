"""What the loop asks of a model, and what a model's forward may ask of the loop.

Model code imports this module and ``ops`` only. It sees its own rows and never
a rank, a cable or a disk.
"""
from __future__ import annotations

from collections.abc import Callable
from typing import NamedTuple, Protocol

import torch

# The parts of a clip that are being denoised, by name, for example a picture and a sound part.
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


class StepModel(Protocol):
    """One clip of one model, ready to run."""

    @property
    def key(self) -> str:
        """Everything that decides the result, as one digest. Saved steps carry it."""
        ...

    @property
    def steps(self) -> int: ...

    @property
    def rows(self) -> int: ...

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
