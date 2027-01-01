"""Rotary positions in the two layouts that models use.

``rotary_angles`` and ``rotate``: neighbouring channels form a pair, and any
number of axes each have their own share of the width. ``half_speeds`` and
``rotate_halves``: channel ``m`` pairs with channel ``m`` + half the width.
"""
from __future__ import annotations

from collections.abc import Sequence
from typing import NamedTuple

import torch

from .blocks import in_blocks


class RotaryAxis(NamedTuple):
    """One position axis: how many channels it turns, and the base of its frequencies."""

    width: int
    base: float


def rotary_angles(positions: torch.Tensor, axes: Sequence[RotaryAxis]) -> torch.Tensor:
    """Return the turning angle of every channel pair, in FP32, shape [rows, pairs].

    ``positions`` is [rows, axes]. The axes take their channels in the order
    given, and a position may be a fraction or negative.
    """
    if positions.shape[1] != len(axes):
        raise ValueError(f"{positions.shape[1]} position columns for {len(axes)} axes")
    if any(axis.width <= 0 or axis.width % 2 for axis in axes):
        raise ValueError(f"every axis needs an even, positive width: {[axis.width for axis in axes]}")
    parts = []
    for column, axis in enumerate(axes):
        steps = [axis.base ** (-2.0 * pair / axis.width) for pair in range(axis.width // 2)]
        frequencies = torch.tensor(steps, dtype=torch.float64, device=positions.device)
        parts.append(positions[:, column].double()[:, None] * frequencies)
    return torch.cat(parts, dim=1).float()


def rotate(rows: torch.Tensor, angles: torch.Tensor) -> torch.Tensor:
    """Turn neighbouring channel pairs of [rows, heads, width] by their row's angles, in FP32.

    Channels past the last angle pair stay as they are, so a layout may leave a
    part of the width without a position.
    """
    turned = 2 * angles.shape[1]
    if turned > rows.shape[2]:
        raise ValueError(f"{turned} channels to turn in a width of {rows.shape[2]}")

    def run(block: torch.Tensor, angle: torch.Tensor) -> torch.Tensor:
        cos, sin = torch.cos(angle)[:, None], torch.sin(angle)[:, None]
        first, second = block[..., 0:turned:2], block[..., 1:turned:2]
        pairs = torch.stack([first * cos - second * sin, first * sin + second * cos], dim=-1)
        return torch.cat([pairs.flatten(-2), block[..., turned:]], dim=-1)

    return in_blocks(run, rows.float(), angles)


def half_speeds(pairs: int, base: float, device: torch.device) -> torch.Tensor:
    """Radians for each step of position, one number for each pair. The arithmetic is FP32 too: FP64 gives other last bits."""
    return 1.0 / base ** (torch.arange(pairs, dtype=torch.float32, device=device) / pairs)


def rotate_halves(rows: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Turn the first numbers of the last dimension; number ``m`` pairs with ``m`` + the count of pairs.

    ``cos`` and ``sin`` end in that count, and their other dimensions spread over those of ``rows``. What is
    left of the width stays as it is. The arithmetic runs in the type of the inputs.
    """
    pairs = cos.shape[-1]
    if 2 * pairs > rows.shape[-1]:
        raise ValueError(f"{2 * pairs} channels to turn in a width of {rows.shape[-1]}")
    first, second, rest = rows.split([pairs, pairs, rows.shape[-1] - 2 * pairs], dim=-1)
    return torch.cat([first * cos - second * sin, second * cos + first * sin, rest], dim=-1)
