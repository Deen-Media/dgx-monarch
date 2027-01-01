"""Into the space that the network works in, and back. Always in FP32, once each way."""
from __future__ import annotations

import torch

from .sizes import Statistics


def normalize(latent: torch.Tensor, statistics: Statistics) -> torch.Tensor:
    """Take the mean of each channel away and divide by its deviation. The channels are the first axis."""
    means, scale = _parts(latent, statistics)
    return (latent.float() - means) * scale


def undo(normalized: torch.Tensor, statistics: Statistics) -> torch.Tensor:
    """Undo ``normalize``. Both decoders take the result."""
    means, scale = _parts(normalized, statistics)
    return normalized.float() / scale + means


def _parts(latent: torch.Tensor, statistics: Statistics) -> tuple[torch.Tensor, torch.Tensor]:
    """The means, and 1 / deviation rounded once, as the makers hold it."""
    if latent.shape[0] != len(statistics.means):
        raise ValueError(f"{latent.shape[0]} channels, but statistics for {len(statistics.means)}")
    shape = (-1,) + (1,) * (latent.dim() - 1)
    means, deviations = (torch.tensor(part, dtype=torch.float32, device=latent.device).reshape(shape)
                         for part in (statistics.means, statistics.deviations))
    return means, 1 / deviations
