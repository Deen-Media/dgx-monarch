"""MAGI-2's sampler: the noise levels of both streams and the step between two of them. Chapter 13."""
from __future__ import annotations

from fractions import Fraction
from math import floor
from typing import NamedTuple

import torch

from .choices import AROUND_FIRST, Around


class StreamLevels(NamedTuple):
    """One stream's noise levels, all of them FP32 numbers."""

    levels: tuple[float, ...]  # one more than there are steps, from 1 down to 0
    times: tuple[float, ...]  # what the network is told at each step, S-SAMP-5


def stream_levels(steps: int, shift: int, choices: Around = AROUND_FIRST) -> StreamLevels:
    """Return the levels of one stream, S-SAMP-2. They are worked out as exact fractions and stored as FP32."""
    found = []
    for point in range(steps + 1):
        even = Fraction(str(choices.level_start)) * (1 - Fraction(point, steps))
        found.append(shift * even / (1 + (shift - 1) * even))
    levels = tuple(_fp32(level) for level in found)
    if choices.network_time == "whole thousandths":
        return StreamLevels(levels, tuple(_fp32(Fraction(floor(level * 1000), 1000)) for level in found[:-1]))
    return StreamLevels(levels, levels[:-1])


def euler_step(latent: torch.Tensor, velocity: torch.Tensor, level: float, next_level: float) -> torch.Tensor:
    """Move an FP32 latent along the velocity, which points from clean to noise, S-SAMP-4. Nothing is limited."""
    return latent - velocity * (level - next_level)


def _fp32(number: Fraction) -> float:
    """Round to the nearest FP32 number, by way of FP64."""
    return torch.tensor(float(number), dtype=torch.float64).float().item()
