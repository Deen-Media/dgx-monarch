"""Row work where each row's class picks the weights.

A row never leaves its place for this. Each block runs once for every class
that it holds, always with all its rows, and every row keeps the answer of its
own class. Sorting the rows by class instead would move them between blocks, and
then their last bits would depend on how the rows are shared out.
"""
from __future__ import annotations

from collections.abc import Callable, Sequence
from functools import cache

import torch

from .blocks import in_blocks


def in_blocks_by_class(
    functions: Sequence[Callable[..., torch.Tensor]], classes: torch.Tensor, *rows: torch.Tensor
) -> torch.Tensor:
    """Like ``in_blocks``, with ``functions[c]`` for the rows of class ``c``.

    All functions return the same shape and dtype for a block. A block without
    any class, which only happens when there are no rows, runs the first one.
    """
    if classes.numel() and not 0 <= int(classes.min()) <= int(classes.max()) < len(functions):
        raise ValueError(f"a class lies outside 0 to {len(functions) - 1}")

    def run(marks: torch.Tensor, *blocks: torch.Tensor) -> torch.Tensor:
        # The rows that fill up the last block have mark 0 and belong to no class.
        present = [int(mark) - 1 for mark in torch.unique(marks) if int(mark)] or [0]
        result = functions[present[0]](*blocks)
        for index in present[1:]:
            mine = (marks == index + 1).reshape(-1, *[1] * (result.dim() - 1))
            result = torch.where(mine, functions[index](*blocks), result)
        return result

    return in_blocks(run, classes + 1, *rows)


def affine(weight: torch.Tensor, bias: torch.Tensor | None) -> Callable[[torch.Tensor], torch.Tensor]:
    """Return ``weight x + bias`` in FP32 as a function of one block; the weight is [width out, width in]."""
    turned = weight.float().T.contiguous()
    if bias is None:
        return lambda block: block.float() @ turned
    added = bias.float()
    return lambda block: block.float() @ turned + added


def linear_by_class(rows: torch.Tensor, weights: torch.Tensor, classes: torch.Tensor) -> torch.Tensor:
    """Multiply each row by the matrix of its class, in FP32; weights are [classes, width out, width in]."""
    return in_blocks_by_class(per_class(len(weights), lambda index: affine(weights[index], None)), classes, rows)


def rms_norm_by_class(
    rows: torch.Tensor, scales: torch.Tensor, classes: torch.Tensor, eps: float
) -> torch.Tensor:
    """Divide the last dimension by its root mean square, then multiply by the scale of the row's class, in FP32.

    Shapes: rows [rows, ..., width], scales [classes, width]. Everything between
    the first and the last dimension shares the scale.
    """
    gains = scales.float()

    def scaled(index: int) -> Callable[[torch.Tensor], torch.Tensor]:
        return lambda block: unit_rms(block.float(), eps) * gains[index]

    return in_blocks_by_class(per_class(len(scales), scaled), classes, rows)


def unit_rms(block: torch.Tensor, eps: float) -> torch.Tensor:
    """Divide the last dimension of an FP32 block by the root of its mean square plus ``eps``."""
    return block * torch.rsqrt(block.square().mean(dim=-1, keepdim=True) + eps)


def rms_linear_by_class(
    rows: torch.Tensor,
    weights: torch.Tensor,
    classes: torch.Tensor,
    bias: torch.Tensor | None,
    factor: float,
    eps: float | None,
) -> torch.Tensor:
    """Return ``factor * (weight x') + bias`` in FP32, where x' is the row divided by its root mean square.

    The division has no learned scale. With ``eps`` None the row stays as it is.
    ``weights`` are [classes, width out, width in]; all classes share the bias.
    """

    def product(index: int) -> Callable[[torch.Tensor], torch.Tensor]:
        times = affine(weights[index], None)

        def run(block: torch.Tensor) -> torch.Tensor:
            wide = block.float()
            answer = times(wide if eps is None else unit_rms(wide, eps)) * factor
            return answer if bias is None else answer + bias.float()

        return run

    return in_blocks_by_class(per_class(len(weights), product), classes, rows)


def per_class(count: int, make: Callable[[int], Callable[..., torch.Tensor]]) -> list[Callable[..., torch.Tensor]]:
    """Return one function per class. Each is made when a block first needs it, so absent classes cost nothing."""
    made = cache(make)
    return [lambda *blocks, index=index: made(index)(*blocks) for index in range(count)]
