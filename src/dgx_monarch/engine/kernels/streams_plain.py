"""The slow truth of the stream pass: what lies between two sublayers, built from the plain operations.

A row carries several streams. Around a sublayer its streams are read and then
written, and the write after one sublayer and the read before the next touch the
same row. ``cross_plain`` is both in one call:

1. write: new stream i = the sum over j of mix[i, j] * stream j, plus gain[i] * answer, rounded to BF16;
2. numbers: the whole new row over its root mean square, times the matrix of the row's class, plus the bias;
3. read: the sum of the new streams, each times the logistic of its read number, rounded to BF16;
4. norm: the read row over its root mean square, times the scale of the row's class, rounded to BF16.

The first sublayer has nothing to write and the last one nothing to read. The
rest of the numbers become gains and a mixing table in ``coefficients_plain``,
outside the pass, because only the next write needs them. How the numbers turn
into a mixing table is a setting of the recipe, one of ``MIXINGS``:

* ``rounds``: the exponential of the table less its largest entry, then the rounds, which divide the columns and the
  rows by their sums in turn;
* ``softmax``: the softmax of each row of the table, and no rounds;
* ``softmax-rounds``: the softmax of each row, then the same rounds on those shares, without another exponential.

A row here is a row of the table as it stands among the numbers, before ``turned``.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import NamedTuple

import torch
from torch import Tensor

from .. import ops

STATE = torch.bfloat16
MIXINGS = ("rounds", "softmax", "softmax-rounds")


@dataclass(frozen=True)
class StreamRecipe:
    """Sizes and settings of the pass. They belong to a model, so none has a default.

    ``read_at``, ``write_at`` and ``mix_at`` say where each part starts among the
    numbers of a row. ``factor`` is multiplied to the product with the matrix.
    ``small`` is added to each mean square. ``rounded`` rounds read weights,
    gains and tables to BF16. ``turned`` says that a column of the table, and
    not a row, makes one new stream. ``mixing`` is one of ``MIXINGS``. ``rounds``
    counts its rounds, ``round_small`` is added to each of their sums, and with
    ``rows_first`` a round begins with the rows; ``softmax`` uses none of the three.
    """

    streams: int
    width: int
    read_at: int
    write_at: int
    mix_at: int
    write_gain: float
    factor: float
    small: float
    rounded: bool
    turned: bool
    mixing: str
    rounds: int
    round_small: float
    rows_first: bool

    def __post_init__(self) -> None:
        sizes = {self.read_at: self.streams, self.write_at: self.streams, self.mix_at: self.streams**2}
        end = 0
        for start in sorted(sizes):
            if start != end:
                raise ValueError("read, write and mixing numbers must lie one after the other")
            end += sizes[start]
        if len(sizes) != 3 or self.streams < 1 or self.width < 1:
            raise ValueError("read, write and mixing numbers need a place each")
        if self.mixing not in MIXINGS:
            raise ValueError(f"unknown mixing {self.mixing!r}; there are {', '.join(MIXINGS)}")
        if self.rounds < 1:
            raise ValueError("the mixing table needs at least one round; the form without rounds is called softmax")

    @property
    def numbers(self) -> int:
        """Numbers that the matrix makes for a row."""
        return self.streams * (self.streams + 2)

    @property
    def row(self) -> int:
        """Values in a whole row."""
        return self.streams * self.width


@dataclass(frozen=True)
class Written:
    """What the write needs: the sublayer's answer [rows, width], the tables [rows, streams, streams] and the gains."""

    answer: Tensor
    mix: Tensor
    gains: Tensor


@dataclass(frozen=True)
class Wanted:
    """What the next sublayer brings: matrices [classes, numbers, row], one bias [numbers], scales [classes, width].

    All FP32. What the classes share has a first dimension of 1. ``scales`` are
    what the norm multiplies with, not what a file may store in their place.
    """

    matrices: Tensor
    bias: Tensor
    scales: Tensor


# Raw tables [rows, streams, streams] to mixing tables, both FP32, in the way that the recipe names.
Balance = Callable[[StreamRecipe, Tensor], Tensor]


class Crossed(NamedTuple):
    """The new state, and what the next sublayer gets: FP32 numbers, the read row and the normed read row."""

    state: Tensor
    numbers: Tensor | None
    source: Tensor | None
    normed: Tensor | None


def cross_plain(recipe: StreamRecipe, state: Tensor, classes: Tensor, written: Written | None,
                wanted: Wanted | None) -> Crossed:
    """The pass in plain operations: write if ``written`` is given, then read if ``wanted`` is given."""
    streams = state.unflatten(1, (recipe.streams, recipe.width))
    if written is not None:
        streams = ops.write_streams_by_row(streams, written.answer, written.mix, written.gains, STATE)
        state = streams.flatten(1)
    if wanted is None:
        return Crossed(state, None, None, None)
    numbers = ops.rms_linear_by_class(state, wanted.matrices, block_of(classes, wanted.matrices), wanted.bias,
                                      recipe.factor, recipe.small)
    source = ops.read_streams_by_row(streams, read_weights(recipe, numbers), STATE)
    normed = ops.rms_norm_by_class(source, wanted.scales, block_of(classes, wanted.scales), recipe.small).to(STATE)
    return Crossed(state, numbers, source, normed)


def block_of(classes: Tensor, blocks: Tensor) -> Tensor:
    """The class block that each row uses; all use the first when there is only one."""
    return classes if blocks.shape[0] > 1 else torch.zeros_like(classes)


def read_weights(recipe: StreamRecipe, numbers: Tensor) -> Tensor:
    """The weight of each stream in the read sum, [rows, streams]."""
    return _kept(recipe, ops.logistic(numbers[:, recipe.read_at:recipe.read_at + recipe.streams], 1.0))


def balance_plain(recipe: StreamRecipe, raw: Tensor) -> Tensor:
    """The mixing table of each row, from its raw table, in the way that the recipe names."""
    if recipe.mixing == "rounds":
        return ops.balanced(raw, recipe.rounds, recipe.round_small, recipe.rows_first)
    shares = ops.row_shares(raw)
    if recipe.mixing == "softmax":
        return shares
    return ops.evened(shares, recipe.rounds, recipe.round_small, recipe.rows_first)


def coefficients_plain(recipe: StreamRecipe, numbers: Tensor) -> tuple[Tensor, Tensor]:
    """The mixing tables and the gains of the write after the sublayer, from the numbers before it."""
    count = recipe.streams
    raw = numbers[:, recipe.mix_at:recipe.mix_at + count**2].unflatten(1, (count, count))
    mix = balance_plain(recipe, raw)
    gains = ops.logistic(numbers[:, recipe.write_at:recipe.write_at + count], recipe.write_gain)
    return _kept(recipe, mix.transpose(1, 2) if recipe.turned else mix), _kept(recipe, gains)


def _kept(recipe: StreamRecipe, values: Tensor) -> Tensor:
    return values.to(torch.bfloat16).float() if recipe.rounded else values
