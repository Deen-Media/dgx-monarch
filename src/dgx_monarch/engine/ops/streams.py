"""Stream mixing: a row carries several copies of its state instead of one.

A layer part reads one weighted sum of the streams. Its answer goes back into
all of them, after the streams were mixed with each other. The weights say how
many streams there are. The state is FP32, and the terms are always added from
stream 0 upwards.

The weights are the same for all rows in the first two functions. In the ones
that end in ``by_row`` every row brings its own.
"""
from __future__ import annotations

import torch

from .blocks import in_blocks

# The forms of a mixing table, see ``mixing_tables``.
MIXINGS = ("rounds", "softmax", "softmax-rounds")


def read_streams(state: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    """Return the weighted sum of the streams: state [rows, streams, width], weights [streams]."""
    _check(state, weights, 1)
    factors = weights.float()
    return in_blocks(lambda block: _weighted_sum(block, factors), state.float())


def write_streams(state: torch.Tensor, answer: torch.Tensor, mix: torch.Tensor, gains: torch.Tensor) -> torch.Tensor:
    """Mix the streams with each other, then add the answer to each.

    New stream ``i`` is the sum over ``j`` of ``mix[i, j] * stream j``, plus
    ``gains[i] * answer``. Shapes: answer [rows, width], mix [streams,
    streams], gains [streams].
    """
    _check(state, mix, 2)
    _check(state, gains, 1)
    factors, wide_gains = mix.float(), gains.float()

    def run(block: torch.Tensor, added: torch.Tensor) -> torch.Tensor:
        return torch.stack(
            [_weighted_sum(block, factors[i]) + wide_gains[i] * added for i in range(len(gains))], dim=1
        )

    return in_blocks(run, state.float(), answer.float())


def logistic(rows: torch.Tensor, gain: float) -> torch.Tensor:
    """Return ``gain / (1 + exp(-x))`` of every number, in FP32."""
    return in_blocks(lambda block: gain * torch.sigmoid(block.float()), rows)


def balanced(tables: torch.Tensor, rounds: int, small: float, rows_first: bool) -> torch.Tensor:
    """Turn each row's table [rows, n, n] into positive shares whose rows and columns sum to about one, in FP32.

    Start with the exponential of the table less its largest entry. Each round
    divides every column by its sum plus ``small``, then every row, or the other
    way round when ``rows_first``. What was divided last sums to one.
    """
    order = (-1, -2) if rows_first else (-2, -1)

    def run(block: torch.Tensor) -> torch.Tensor:
        wide = block.float()
        shares = torch.exp(wide - wide.amax(dim=(-2, -1), keepdim=True))
        for _ in range(rounds):
            for dim in order:
                shares = shares / (shares.sum(dim=dim, keepdim=True) + small)
        return shares

    return in_blocks(run, tables)


def row_shares(tables: torch.Tensor) -> torch.Tensor:
    """Turn each row's table [rows, n, n] into positive shares whose rows sum to one, in FP32: a softmax of each row."""
    return in_blocks(lambda block: torch.softmax(block.float(), dim=-1), tables)


def row_logs(tables: torch.Tensor) -> torch.Tensor:
    """Return the logarithm of ``row_shares``, in FP32. ``balanced`` then starts from rows that sum to one."""
    return in_blocks(lambda block: torch.log_softmax(block.float(), dim=-1), tables)


def mixing_tables(tables: torch.Tensor, form: str, rounds: int, small: float, rows_first: bool) -> torch.Tensor:
    """Turn each row's raw table [rows, n, n] into its mixing table, in FP32, in the ``form`` of ``MIXINGS``.

    ``rounds`` is ``balanced`` and ``softmax`` is ``row_shares``, which uses none
    of the last three arguments. ``softmax-rounds`` is the softmax of each row
    and then the rounds: twenty rounds do not wash out how they start.
    """
    if form not in MIXINGS:
        raise ValueError(f"unknown mixing {form!r}; there are {', '.join(MIXINGS)}")
    if form == "softmax":
        return row_shares(tables)
    return balanced(row_logs(tables) if form == "softmax-rounds" else tables, rounds, small, rows_first)


def read_streams_by_row(state: torch.Tensor, weights: torch.Tensor, rounded: torch.dtype) -> torch.Tensor:
    """Return each row's weighted sum of its streams: state [rows, streams, width], weights [rows, streams].

    The sum is FP32, then ``rounded`` to that dtype.
    """
    _check_by_row(state, weights, 1)
    return in_blocks(lambda block, factors: _sum_by_row(block.float(), factors.float()).to(rounded), state, weights)


def write_streams_by_row(
    state: torch.Tensor, answer: torch.Tensor, mix: torch.Tensor, gains: torch.Tensor, rounded: torch.dtype
) -> torch.Tensor:
    """Mix each row's streams with its own table, then add the answer to each.

    As ``write_streams``, with mix [rows, streams, streams] and gains [rows,
    streams]. The sum is FP32, then ``rounded`` to that dtype.
    """
    _check_by_row(state, mix, 2)
    _check_by_row(state, gains, 1)

    def run(block: torch.Tensor, added: torch.Tensor, factors: torch.Tensor, own: torch.Tensor) -> torch.Tensor:
        wide, extra = block.float(), added.float()
        return torch.stack(
            [
                (_sum_by_row(wide, factors[:, i].float()) + own[:, i, None].float() * extra).to(rounded)
                for i in range(own.shape[1])
            ],
            dim=1,
        )

    return in_blocks(run, state, answer, mix, gains)


def _sum_by_row(block: torch.Tensor, factors: torch.Tensor) -> torch.Tensor:
    """Add the weighted streams in their fixed order, with the factors of each row."""
    total = factors[:, 0, None] * block[:, 0]
    for stream in range(1, factors.shape[1]):
        total = total + factors[:, stream, None] * block[:, stream]
    return total


def _check_by_row(state: torch.Tensor, weights: torch.Tensor, dims: int) -> None:
    """Refuse weights that do not name every stream of every row in each of their last ``dims`` dimensions."""
    wanted = (state.shape[0], *(state.shape[1],) * dims)
    if state.dim() != 3 or state.shape[1] == 0 or tuple(weights.shape) != wanted:
        raise ValueError(f"weights {tuple(weights.shape)} do not fit the streams of a state {tuple(state.shape)}")


def _weighted_sum(block: torch.Tensor, factors: torch.Tensor) -> torch.Tensor:
    """Add the weighted streams in their fixed order."""
    total = factors[0] * block[:, 0]
    for stream in range(1, len(factors)):
        total = total + factors[stream] * block[:, stream]
    return total


def _check(state: torch.Tensor, weights: torch.Tensor, dims: int) -> None:
    """Refuse weights that do not name every stream of the state in each of their ``dims`` dimensions."""
    if state.dim() != 3 or state.shape[1] == 0 or tuple(weights.shape) != (state.shape[1],) * dims:
        raise ValueError(f"weights {tuple(weights.shape)} do not fit the streams of a state {tuple(state.shape)}")
