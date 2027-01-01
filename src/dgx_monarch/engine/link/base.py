"""The link interface, its checks, and the link of a single process."""
from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from types import TracebackType

import torch

from ..pending import Arrived, Pending
from .parts import part_range


class LinkError(RuntimeError):
    """The exchange between ranks failed or was set up wrongly."""


class WorldSizeError(LinkError):
    """The work was laid out for another number of ranks than are running."""


class Link(ABC):
    """Two data operations between ranks, and short notes. Tensors keep their bytes and their dtype.

    Every rank must make the same calls in the same order with the same parts.
    Each operation has a second form that only starts it and gives a ``Pending``.
    Several may be on their way at once and may be waited for in any order.
    ``received_bytes`` counts the tensor bytes that came from other ranks, the
    measured value beside the planned exchanges. Notes are not counted.
    """

    def __init__(self, rank: int, world: int) -> None:
        if world < 1 or not 0 <= rank < world:
            raise WorldSizeError(f"rank {rank} of {world} ranks does not exist")
        self.rank = rank
        self.world = world
        self.received_bytes = 0

    def gather_rows(self, mine: torch.Tensor, rows: Sequence[int]) -> torch.Tensor:
        """Return the rows of all ranks in rank order; ``rows`` names how many each rank holds."""
        self.check_world(rows)
        if mine.shape[0] != rows[self.rank]:
            raise LinkError(f"rank {self.rank} holds {mine.shape[0]} rows, the parts say {rows[self.rank]}")
        return self._gather(mine, rows)

    def swap_heads(
        self, mine: torch.Tensor, rows: Sequence[int], heads: Sequence[int], back: bool = False
    ) -> torch.Tensor:
        """Turn [my rows, all heads, ...] into [all rows, my heads, ...], or ``back`` again."""
        self.check_world(rows)
        self.check_world(heads)
        wanted = (sum(rows), heads[self.rank]) if back else (rows[self.rank], sum(heads))
        if tuple(mine.shape[:2]) != wanted:
            raise LinkError(f"rank {self.rank} holds {tuple(mine.shape[:2])} rows and heads, the parts say {wanted}")
        return self._swap(mine, rows, heads, back)

    def start_gather(self, mine: torch.Tensor, rows: Sequence[int]) -> Pending:
        """Start ``gather_rows``. This one does all of it at once; a link that can work beside the GPU overrides it."""
        return Arrived(self.gather_rows(mine, rows))

    def start_swap(
        self, mine: torch.Tensor, rows: Sequence[int], heads: Sequence[int], back: bool = False
    ) -> Pending:
        """Start ``swap_heads``, in the same way."""
        return Arrived(self.swap_heads(mine, rows, heads, back))

    @abstractmethod
    def gather_notes(self, mine: bytes) -> list[bytes]:
        """Return every rank's note in rank order. Notes are short, may differ in length, and stay off the GPU."""

    def check_world(self, parts: Sequence[int]) -> None:
        """Refuse parts made for another number of ranks."""
        if len(parts) != self.world:
            raise WorldSizeError(f"the work is laid out for {len(parts)} ranks, but {self.world} are running")

    def close(self) -> None:  # noqa: B027  (a link without resources has nothing to close)
        """Give back what the link holds."""

    def __enter__(self) -> Link:
        return self

    def __exit__(
        self, kind: type[BaseException] | None, error: BaseException | None, trace: TracebackType | None
    ) -> None:
        self.close()

    @abstractmethod
    def _gather(self, mine: torch.Tensor, rows: Sequence[int]) -> torch.Tensor: ...

    @abstractmethod
    def _swap(self, mine: torch.Tensor, rows: Sequence[int], heads: Sequence[int], back: bool) -> torch.Tensor: ...


class NoLink(Link):
    """One process holds everything, so both operations return what they were given."""

    def __init__(self) -> None:
        super().__init__(rank=0, world=1)

    def gather_notes(self, mine: bytes) -> list[bytes]:
        """Return the one note there is."""
        return [mine]

    def _gather(self, mine: torch.Tensor, rows: Sequence[int]) -> torch.Tensor:
        return mine

    def _swap(self, mine: torch.Tensor, rows: Sequence[int], heads: Sequence[int], back: bool) -> torch.Tensor:
        return mine


def swap_pieces(mine: torch.Tensor, rows: Sequence[int], heads: Sequence[int], back: bool) -> list[torch.Tensor]:
    """Cut a swap's input into the piece for each rank, in rank order."""
    if back:
        return [mine[part_range(rows, rank)] for rank in range(len(rows))]
    return [mine[:, part_range(heads, rank)] for rank in range(len(heads))]
