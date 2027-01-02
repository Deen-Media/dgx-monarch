"""What a forward pass asks of the maths, and what a weight source hands to it.

Model code imports this module and never a kernel. Three rules hold for every
call. Rows come first in every tensor. A weight is [1 or classes, ...], and with
1 all rows share it. Plain maths answers in FP32 and fast maths may answer
rounded to BF16 already, so the caller rounds every answer where its model does;
on an answer in BF16 that changes nothing.

Fast maths refuses a layout, an activation or a form that its kernel does not
know. It never goes over to the plain side by itself.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from itertools import pairwise
from typing import NamedTuple, Protocol, TypeAlias

import torch

from ..kernels.streams_plain import StreamRecipe, Wanted
from ..ops import Activation, GroupedRows
from ..rows import BLOCK_ROWS

# A weight as the source gives it and as ``linear`` and ``gated`` take it. Today it is a tensor. Model code passes
# it on and looks at nothing in it, no shape and no type, because later it may be a matrix with its changes beside it.
Weight: TypeAlias = torch.Tensor


class FusedExpertHead(NamedTuple):
    """The expert weights of one head when gate and up lie in one matrix. Its router is a tensor of its own."""

    gate_up: torch.Tensor  # [experts, 2 hidden, width]
    down: torch.Tensor  # [experts, width, hidden]


class Row(NamedTuple):
    """What a sublayer gets: one vector for each of my rows."""

    normed: torch.Tensor  # [rows, width] BF16
    source: torch.Tensor | None  # the same before its norm, only when the walk was told to keep it


class Walk(Protocol):
    """Owns the state of my rows during one forward pass. Call ``start``, ``cross`` between sublayers, ``finish``."""

    def start(self, wanted: Wanted) -> Row:
        """Read and normalize the row of the first sublayer."""
        ...

    def cross(self, answer: torch.Tensor, wanted: Wanted) -> Row:
        """Write a sublayer's answer into the streams, then read and normalize the row of the next one."""
        ...

    def finish(self, answer: torch.Tensor) -> torch.Tensor:
        """Write the last answer and return the state. The walk is over then."""
        ...


class TurnRule(NamedTuple):
    """Which channels turn together: channel n with channel n + ``apart``.

    The first 2 * ``pairs`` channels are cut into stretches of 2 * ``apart``, and
    n runs over the first half of each stretch. With ``apart`` equal to ``pairs``
    there is one stretch, whose two halves turn. With 1 neighbours turn. Angle p
    belongs to the pair p in this order.
    """

    pairs: int
    apart: int

    def channels(self) -> tuple[list[int], list[int]]:
        """Return the two channels of every pair, as ``ops.rotate_pairs`` takes them."""
        if self.apart < 1 or self.pairs < 0 or self.pairs % self.apart:
            raise ValueError(f"{self.pairs} pairs do not fill stretches of {self.apart}; choose a divisor of the pairs")
        first = [pair + pair // self.apart * self.apart for pair in range(self.pairs)]
        return first, [channel + self.apart for channel in first]


class RouteRule(NamedTuple):
    """How each head chooses its experts, and how their scores become shares. See ``ops.route_by_logistic``."""

    chosen: int
    factor: float
    floor: float
    bias_on_logit: bool


class Routed(NamedTuple):
    """The chosen experts of some heads."""

    experts: torch.Tensor  # [rows, heads, chosen] INT32, rising in each row: sums are added in this order
    shares: torch.Tensor  # the same shape, FP32


class ExpertBank(Protocol):
    """The expert weights of some neighbouring heads of one layer, as they lie in the file.

    It is good until the ``with`` block that gave it ends. Plain and fast maths
    read the same bytes. A head is counted from 0 within the bank here; head 0
    is number ``heads.start`` of the layer.
    """

    @property
    def layer(self) -> int: ...

    @property
    def heads(self) -> range:
        """Which heads of the layer these are."""
        ...

    @property
    def form(self) -> str:
        """How the planes are packed, by the name that the kernels have for it."""
        ...

    @property
    def planes(self) -> Mapping[str, torch.Tensor]:
        """Views of the bytes: ``gate_up`` and ``down``, and for forms with block scales ``gate_up_scale`` and
        ``down_scale``. They may start at an odd address."""
        ...

    @property
    def factors(self) -> Mapping[str, torch.Tensor]:
        """One FP32 number for each expert, [heads, experts], under ``gate_up`` and ``down``."""
        ...

    def plain(self, head: int) -> FusedExpertHead:
        """Decode one head of the bank with the slow reader of its format.

        The answer is good until the next call and until the ``with`` block ends,
        so that one head at a time takes memory.
        """
        ...


class Maths(Protocol):
    """Every operation of a forward pass. One object serves one clip, because calls are cut by the clip's rows.

    What is not finite stays so in every answer. A rank then still makes all its
    exchanges, and ``RowWork.need_finite`` ends the clip on every rank at once.
    ``classes`` names the class of each of my rows. ``layout`` says how gate and
    up share their matrix, in the words of ``ops.split_fused``.
    """

    def walk(
        self, recipe: StreamRecipe, state: torch.Tensor, classes: torch.Tensor, keep_source: bool
    ) -> Walk:
        """Begin a forward pass on the state [rows, state width].

        The recipe also says how a row's raw table becomes its mixing table.
        """
        ...

    def linear(self, rows: torch.Tensor, weight: Weight, classes: torch.Tensor) -> torch.Tensor:
        """Multiply each row by the matrix of its class, [1 or classes, width out, width in]."""
        ...

    def gated(
        self, rows: torch.Tensor, gate_up: Weight, down: Weight, classes: torch.Tensor, layout: str,
        numbers: Activation,
    ) -> torch.Tensor:
        """Run each row through the gated product of its class. The hidden values are rounded to BF16."""
        ...

    def turned(
        self, heads: torch.Tensor, scale: torch.Tensor, classes: torch.Tensor, small: float, angles: torch.Tensor,
        rule: TurnRule,
    ) -> torch.Tensor:
        """Normalize every head of [rows, heads, width] with the scale of its row's class, then turn it.

        ``scale`` is [1 or classes, width] and ``angles`` [rows, pairs].
        """
        ...

    def attend(
        self, queries: torch.Tensor, keys: torch.Tensor, values: torch.Tensor, sinks: torch.Tensor,
        gates: torch.Tensor,
    ) -> torch.Tensor:
        """Let my rows look at all rows and at one empty row; return the gated heads [my rows, query heads, width].

        When the clip has borders, a row looks only at the rows between the same
        two borders as itself. So a prompt and a negative prompt can be two
        sequences of one clip.

        Queries are [my rows, query heads, width], keys and values [all rows, key
        heads, width], ``sinks`` [query heads] the score of the empty row, and
        ``gates`` [my rows, query heads] the numbers before the logistic
        function. Neighbouring query heads share a key head. A model that groups
        them in another way hands its query heads over in that order.
        """
        ...

    def add_up(self, parts: Sequence[torch.Tensor], factors: Sequence[float]) -> torch.Tensor:
        """Add the parts from the first to the last, each times its factor, in FP32 with one rounding at the end."""
        ...

    def route(self, rows: torch.Tensor, router: torch.Tensor, bias: torch.Tensor, rule: RouteRule) -> Routed:
        """Choose the experts of [rows, heads, width]. Between equal scores the lower expert wins.

        A row and head with a score that is not finite is not refused. It gets
        the experts 0, 1, 2 and so on, and shares that are not numbers.
        ``router`` is [heads, experts, width] and ``bias`` [heads, experts].
        """
        ...

    def experts(
        self, rows: torch.Tensor, routed: Routed, bank: ExpertBank, layout: str, numbers: Activation
    ) -> GroupedRows:
        """Let the chosen experts of the bank's heads answer [rows, heads of the bank, width].

        The sum over a row's experts runs in FP32, from the lowest expert number
        to the highest. All kernels are queued when it returns, and the caller's
        stream waits for any other stream that took part.
        """
        ...


@dataclass(frozen=True)
class MathsSizes:
    """The sizes of one clip that decide how its work is cut into calls.

    Calls start at multiples of ``rows_per_call`` in the numbering of the whole
    clip and never on a rank's own. The last call may be smaller, and nothing is
    filled up. ``borders`` are the row numbers of ``StepModel.borders``, where that
    numbering starts again. A rank may hold no rows.
    """

    rows: int  # mine
    all_rows: int
    first_row: int  # the number of my first row in the whole clip
    rows_per_call: int
    heads: int  # expert heads of the whole layer
    experts: int
    expert_width: int
    expert_hidden: int
    borders: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        """Refuse a cut that would give a call other rows on two ranks than on one."""
        if min(self.rows, self.first_row) < 0 or self.first_row + self.rows > self.all_rows:
            raise ValueError(f"{self.rows} rows from row {self.first_row} on do not lie in a clip of {self.all_rows}")
        if self.rows_per_call < 1 or self.rows_per_call % BLOCK_ROWS:
            raise ValueError(f"{self.rows_per_call} rows per call; choose a multiple of {BLOCK_ROWS}")
        edges = (0, *self.borders, self.all_rows)
        if self.borders and any(after <= before for before, after in pairwise(edges)):
            raise ValueError(f"the borders {self.borders} must rise and lie inside a clip of {self.all_rows} rows")
        begin = max(edge for edge in edges if edge <= self.first_row)
        if self.rows and (self.first_row - begin) % self.rows_per_call:
            raise ValueError(f"row {self.first_row} lies inside a call; cut at a border, or a multiple of "
                             f"{self.rows_per_call} rows behind one or behind row 0")

    def sequences(self, whole: bool = False) -> tuple[range, ...]:
        """Return my rows from border to border, counted from my first row, or with ``whole`` those of the clip.

        There is always one. It is empty when I hold no rows.
        """
        first, end = (0, self.all_rows) if whole else (self.first_row, self.first_row + self.rows)
        edges = (first, *(border for border in self.borders if first < border < end), end)
        return tuple(range(start - first, stop - first) for start, stop in pairwise(edges))

    def calls(self, whole: bool = False) -> tuple[range, ...]:
        """Return the same rows call by call. Each call holds the rows that it would hold on one rank."""
        return tuple(range(start, min(start + self.rows_per_call, part.stop)) for part in self.sequences(whole)
                     for start in range(part.start, part.stop, self.rows_per_call))


# What a clip gets when it is opened. It asks for its maths when it knows which rows are its own.
MakeMaths: TypeAlias = Callable[[MathsSizes], Maths]
