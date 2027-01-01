"""Stream mixing: a row carries several copies of its state instead of one.

A layer part reads one weighted sum of the streams. Its answer goes back into
all of them, after the streams were mixed with each other. The weights say how
many streams there are. The state is FP32, and the terms are always added from
stream 0 upwards.
"""
from __future__ import annotations

import torch

from .blocks import in_blocks


def read_streams(state: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    """Return the weighted sum of the streams: state [rows, streams, width], weights [streams]."""
    _check(state, weights, 1)
    factors = weights.float()
    return in_blocks(lambda block: _weighted_sum(block, factors), state.float())


def write_streams(state: torch.Tensor, answer: torch.Tensor, mix: torch.Tensor, write: torch.Tensor) -> torch.Tensor:
    """Mix the streams with each other, then add the answer to each.

    New stream ``i`` is the sum over ``j`` of ``mix[i, j] * stream j``, plus
    ``write[i] * answer``. Shapes: answer [rows, width], mix [streams,
    streams], write [streams].
    """
    _check(state, mix, 2)
    _check(state, write, 1)
    factors, gains = mix.float(), write.float()

    def run(block: torch.Tensor, added: torch.Tensor) -> torch.Tensor:
        return torch.stack(
            [_weighted_sum(block, factors[i]) + gains[i] * added for i in range(len(gains))], dim=1
        )

    return in_blocks(run, state.float(), answer.float())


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
