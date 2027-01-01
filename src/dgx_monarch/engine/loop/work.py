"""The services behind a forward: my rows, the exchange, expert pieces and the cancel check."""
from __future__ import annotations

from collections.abc import Callable, Sequence

import torch

from .. import ops
from ..link import Link, any_rank, check_parts, part_range
from ..pending import Pending
from ..unbuilt import NotBuiltYet
from .contract import ExpertHead

# Keys, values, expert inputs and expert results are rounded to this dtype before
# they cross between ranks, also when one process holds them all. These are the
# only rounding points of the exchange. The prediction crosses in FP32, unrounded.
# ``all_rows``, ``to_heads`` and ``from_heads`` do not round: there the model does it.
CARRIED = torch.bfloat16


class Cancelled(Exception):
    """The clip was cancelled between two layers."""

    def __init__(self, finished_steps: int, layer: int) -> None:
        super().__init__(f"cancelled before layer {layer} of step {finished_steps + 1}")
        self.finished_steps = finished_steps
        self.layer = layer


class Work:
    """Implements ``RowWork`` for one rank."""

    def __init__(
        self,
        link: Link,
        rows: Sequence[int],
        heads: Sequence[int],
        piece_heads: int,
        cancelled: Callable[[], bool],
    ) -> None:
        """Hold the parts: ``rows`` and ``heads`` name what each rank gets, in rank order."""
        link.check_world(rows)
        link.check_world(heads)
        check_parts(rows, sum(rows), ops.BLOCK_ROWS)
        check_parts(heads, sum(heads), piece_heads)
        self._link = link
        self._rows = tuple(rows)
        self._heads = tuple(heads)
        self._piece_heads = piece_heads
        self._cancelled = cancelled
        self._finished_steps = 0
        self._layer = 0
        self.routed_rows = 0  # rows my experts worked on in this step, counted while running

    def begin_step(self, finished_steps: int) -> None:
        """Start a step: the layer count and the row count begin again."""
        self._finished_steps = finished_steps
        self._layer = 0
        self.routed_rows = 0

    def mine(self, whole: torch.Tensor) -> torch.Tensor:
        """Return my rows of a tensor that holds all rows."""
        if whole.shape[0] != sum(self._rows):
            raise ValueError(f"{whole.shape[0]} rows given, the parts hold {sum(self._rows)}")
        return whole[part_range(self._rows, self._link.rank)]

    def next_layer(self) -> None:
        """End the clip on every rank at the same layer when any rank was told to cancel or could not say."""
        stop = False
        error: BaseException | None = None
        try:
            stop = self._cancelled()
        except BaseException as caught:  # an exit too: the others wait for this rank
            error = caught
        failed = f"failed in cancelled before layer {self._layer} of step {self._finished_steps + 1}"
        if any_rank(self._link, stop, error, failed):
            raise Cancelled(self._finished_steps, self._layer)
        self._layer += 1

    def attention(
        self,
        queries: torch.Tensor,
        keys: torch.Tensor,
        values: torch.Tensor,
        sink_key: torch.Tensor,
        sink_value: torch.Tensor,
    ) -> torch.Tensor:
        """Gather the keys and values of all ranks, then answer my queries."""

        def look(mine: torch.Tensor, all_keys: torch.Tensor, all_values: torch.Tensor) -> torch.Tensor:
            return ops.attention(mine, all_keys, all_values, sink_key, sink_value)

        return self.look_at_all(queries, keys, values, look)

    def experts(
        self, rows: torch.Tensor, bank: Callable[[int], ExpertHead], k: int, limit: float
    ) -> torch.Tensor:
        """Choose the experts of every row, then let them answer, piece by piece."""

        def piece(heads: range, here: torch.Tensor) -> ops.GroupedRows:
            weights = ExpertHead(*(torch.stack(part) for part in zip(*(bank(head) for head in heads), strict=True)))
            experts, shares = ops.route(here, weights.router, k)
            return ops.grouped_experts(here, experts, shares, weights.gate, weights.up, weights.down, limit)

        return self.expert_pieces(rows, piece)

    def look_at_all(
        self,
        queries: torch.Tensor,
        keys: torch.Tensor,
        values: torch.Tensor,
        look: Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor],
    ) -> torch.Tensor:
        """Gather the keys and values of all ranks, then let ``look`` answer my queries."""
        all_keys = self._link.gather_rows(keys.to(CARRIED), self._rows)
        all_values = self._link.gather_rows(values.to(CARRIED), self._rows)
        return look(queries, all_keys, all_values)

    def expert_pieces(
        self, rows: torch.Tensor, piece: Callable[[range, torch.Tensor], ops.GroupedRows]
    ) -> torch.Tensor:
        """Swap to all rows of my heads, run my experts piece by piece, and swap back."""
        here = self._link.swap_heads(rows.to(CARRIED), self._rows, self._heads)
        mine = part_range(self._heads, self._link.rank)
        answers = [here[:, :0]]
        for first in range(mine.start, mine.stop, self._piece_heads):
            heads = range(first, min(first + self._piece_heads, mine.stop))
            done = piece(heads, here[:, first - mine.start : heads.stop - mine.start])
            self.routed_rows += int(done.loads.sum())
            answers.append(done.rows.to(CARRIED))
        return self._link.swap_heads(torch.cat(answers, dim=1), self._rows, self._heads, back=True).float()

    def all_rows(self, mine: torch.Tensor) -> Pending:
        """Start to gather my rows with those of all ranks, in the type that they have."""
        return self._link.start_gather(mine, self._rows)

    def to_heads(self, mine: torch.Tensor) -> Pending:
        """Start to swap to all rows of my heads, in the type that they have."""
        return self._link.start_swap(mine, self._rows, self._heads)

    def from_heads(self, answers: torch.Tensor) -> Pending:
        """Start to swap back to my rows of all heads."""
        return self._link.start_swap(answers, self._rows, self._heads, back=True)

    def fills(self) -> tuple[range, ...]:
        """Return my heads, one range for each bank."""
        raise _unbuilt("sharing my heads out to banks")

    def count(self, name: str, number: torch.Tensor) -> None:
        """Add to a counter on the GPU."""
        raise _unbuilt("counting on the GPU")


def _unbuilt(part: str) -> NotBuiltYet:
    return NotBuiltYet(part, "Plain maths, and the model on the contract", "a model calls expert_pieces")
