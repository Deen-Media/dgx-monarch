"""Rotary positions in the layouts that models use.

``rotary_angles`` and ``rotate``: neighbouring channels form a pair, and any
number of axes each have their own share of the width. ``band_angles`` and
``rotate_pairs``: the model names the frequencies and the two channels of every
pair. ``half_speeds`` and ``rotate_halves``: channel ``m`` pairs with channel
``m`` + half the width.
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
    return band_angles(
        positions,
        [[axis.base ** (-2.0 * pair / axis.width) for pair in range(axis.width // 2)] for axis in axes],
    )


def rotate(rows: torch.Tensor, angles: torch.Tensor) -> torch.Tensor:
    """Turn neighbouring channel pairs of [rows, heads, width] by their row's angles, in FP32.

    Channels past the last angle pair stay as they are, so a layout may leave a
    part of the width without a position.
    """
    turned = 2 * angles.shape[1]
    if turned > rows.shape[2]:
        raise ValueError(f"{turned} channels to turn in a width of {rows.shape[2]}")
    return rotate_pairs(rows, angles, range(0, turned, 2), range(1, turned, 2))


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


def band_angles(positions: torch.Tensor, bands: Sequence[Sequence[float]]) -> torch.Tensor:
    """Return the turning angle of every channel pair, in FP32, shape [rows, pairs].

    ``positions`` is [rows, axes] and ``bands`` names the frequencies of each
    axis. The angles of the first axis come first, its bands in the order given.
    """
    if positions.shape[1] != len(bands):
        raise ValueError(f"{positions.shape[1]} position columns for {len(bands)} axes")
    parts = [
        positions[:, column].double()[:, None] * torch.tensor(steps, dtype=torch.float64, device=positions.device)
        for column, steps in enumerate(bands)
    ]
    return torch.cat(parts, dim=1).float()


def rotate_pairs(
    rows: torch.Tensor, angles: torch.Tensor, first: Sequence[int], second: Sequence[int]
) -> torch.Tensor:
    """Turn channel ``first[n]`` with channel ``second[n]`` by angle ``n`` of the row, in FP32.

    Shapes: rows [rows, heads, width], angles [rows, pairs]. A channel that no
    pair names stays as it is.
    """
    named = [*first, *second]
    if not len(first) == len(second) == angles.shape[1]:
        raise ValueError(f"{len(first)} and {len(second)} channels for {angles.shape[1]} angles")
    if len(set(named)) != len(named) or not set(named) <= set(range(rows.shape[2])):
        raise ValueError(f"the pairs must name different channels below {rows.shape[2]}")
    one, other = (torch.tensor(list(side), dtype=torch.int64, device=rows.device) for side in (first, second))

    def run(block: torch.Tensor, angle: torch.Tensor) -> torch.Tensor:
        wide = block.float()
        cos, sin = torch.cos(angle)[:, None], torch.sin(angle)[:, None]
        a, b = wide[..., one], wide[..., other]
        turned = wide.clone()
        turned[..., one] = a * cos - b * sin
        turned[..., other] = a * sin + b * cos
        return turned

    return in_blocks(run, rows, angles)
