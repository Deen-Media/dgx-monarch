"""Tiny's positions and its sampler."""
from __future__ import annotations

import torch


def positions(picture: tuple[int, int, int], sound: int, text: int) -> torch.Tensor:
    """Return [rows, 3] positions: time, height and width, in FP64.

    Picture rows come first, then sound, then text. Sound runs along the same
    time as the picture, in fractions of a frame. Text stands before time 0.
    """
    frames, height, width = picture
    grid = torch.cartesian_prod(*(torch.arange(size, dtype=torch.float64) for size in (frames, height, width)))
    sound_rows = torch.zeros((sound, 3), dtype=torch.float64)
    sound_rows[:, 0] = torch.arange(sound, dtype=torch.float64) * frames / max(sound, 1)
    text_rows = torch.zeros((text, 3), dtype=torch.float64)
    text_rows[:, 0] = torch.arange(text, dtype=torch.float64) - text
    return torch.cat([grid, sound_rows, text_rows])


def noise_levels(steps: int, shift: float) -> list[float]:
    """Return ``steps + 1`` noise levels from 1 down to 0; a shift above 1 stays longer at high noise."""
    even = [1.0 - step / steps for step in range(steps + 1)]
    return [shift * level / (1.0 + (shift - 1.0) * level) for level in even]


def euler_step(latent: torch.Tensor, velocity: torch.Tensor, level: float, next_level: float) -> torch.Tensor:
    """Move the latent along the velocity from one noise level to the next, in FP32."""
    return latent + (next_level - level) * velocity
