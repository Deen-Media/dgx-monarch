"""The services behind a forward: my rows, the exchanges, my heads bank by bank, the counters and the cancel check."""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence

import torch

from ..link import Link, any_rank, check_parts, part_range
from ..maths.contract import MathsSizes
from ..pending import Pending
from ..rows import BLOCK_ROWS

_LOST = "rows that are not finite after "  # a counter of ``need_finite``: this and the place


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
        *,
        borders: Sequence[int] = (),
        rows_per_call: int = BLOCK_ROWS,
        heads_per_fill: int | None = None,
    ) -> None:
        """Hold the parts: ``rows`` and ``heads`` name what each rank gets, in rank order.

        A cut between two ranks lies at a border or a multiple of
        ``rows_per_call`` behind one. ``heads_per_fill`` is how many heads one
        bank of weights holds, a multiple of ``piece_heads``, which it is without it.
        """
        link.check_world(rows)
        link.check_world(heads)
        if rows_per_call < 1 or rows_per_call % BLOCK_ROWS:
            raise ValueError(f"{rows_per_call} rows per call; choose a multiple of {BLOCK_ROWS}")
        check_parts(rows, sum(rows), rows_per_call, borders)
        check_parts(heads, sum(heads), piece_heads)
        self._heads_per_fill = piece_heads if heads_per_fill is None else heads_per_fill
        if self._heads_per_fill < 1 or self._heads_per_fill % piece_heads:
            raise ValueError(f"{self._heads_per_fill} heads in a fill; choose a multiple of {piece_heads}")
        self._link = link
        self._rows = tuple(rows)
        self._heads = tuple(heads)
        self._borders = tuple(borders)
        self._rows_per_call = rows_per_call
        self._cancelled = cancelled
        self._finished_steps = 0
        self._layer = 0
        self._counts: dict[str, torch.Tensor] = {}

    def begin_step(self, finished_steps: int) -> None:
        """Start a step: the layers and every counter begin again."""
        self._finished_steps = finished_steps
        self._layer = 0
        self._counts.clear()

    def sizes(self, experts: int, expert_width: int, expert_hidden: int) -> MathsSizes:
        """Return the sizes that the maths of this clip is made for."""
        mine = part_range(self._rows, self._link.rank)
        return MathsSizes(
            rows=mine.stop - mine.start, all_rows=sum(self._rows), first_row=mine.start, rows_per_call=self._rows_per_call,
            heads=sum(self._heads), experts=experts, expert_width=expert_width, expert_hidden=expert_hidden,
            borders=self._borders)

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
        """Return my heads, one range for each bank. They are counted from my first head, as the reads of a layer are."""
        mine = part_range(self._heads, self._link.rank)
        return tuple(range(first, min(first + self._heads_per_fill, mine.stop))
                     for first in range(mine.start, mine.stop, self._heads_per_fill))

    def count(self, name: str, number: torch.Tensor) -> None:
        """Add to a counter where ``number`` lies, which makes the CPU wait for nothing."""
        before = self._counts.get(name)
        self._counts[name] = number.detach() if before is None else before + number

    def need_finite(self, place: str, rows: torch.Tensor) -> None:
        """Count the rows that hold a number that is not finite. ``run_steps`` ends the clip when there is one."""
        self.count(_LOST + place, (~torch.isfinite(rows)).flatten(1).any(dim=1).sum())

    def counts(self) -> dict[str, int]:
        """Read all counters of this step, in the order in which they began. On a GPU this waits for its work."""
        found: dict[str, int] = {}
        for device in {number.device for number in self._counts.values()}:
            names = [name for name, number in self._counts.items() if number.device == device]
            found |= dict(zip(names, torch.stack([self._counts[name] for name in names]).tolist(), strict=True))
        return {name: found[name] for name in self._counts}


def need_no_lost_row(counts: Mapping[str, int], step: int) -> None:
    """End a clip that lost a row. ``counts`` are those of all ranks, so that every rank ends with the same words."""
    for name, count in counts.items():
        if count and name.startswith(_LOST):
            raise FloatingPointError(f"step {step} went wrong in {name.removeprefix(_LOST)}: {count} rows hold a number "
                                     "that is not finite. The steps before it are saved")
