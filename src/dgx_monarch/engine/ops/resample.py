"""Scaling a picture with a filter that widens when the picture shrinks, so that nothing flickers. In FP32."""
from __future__ import annotations

from collections.abc import Callable

import torch

Kernel = Callable[[torch.Tensor], torch.Tensor]


def resample(picture: torch.Tensor, height: int, width: int, kernel: Kernel, radius: float) -> torch.Tensor:
    """Scale [..., rows, columns] to ``height`` x ``width``. ``kernel`` weighs a distance and is 0 beyond ``radius``."""
    down = _weights(picture.shape[-2], height, kernel, radius).to(picture.device)
    across = _weights(picture.shape[-1], width, kernel, radius).to(picture.device)
    return down @ (picture.float() @ across.T)


def lanczos(distance: torch.Tensor, lobes: int) -> torch.Tensor:
    """A sinc under the middle of a wider sinc; its radius is ``lobes``."""
    return torch.where(distance.abs() < lobes, torch.sinc(distance) * torch.sinc(distance / lobes), 0.0)


def cubic(distance: torch.Tensor, slope: float) -> torch.Tensor:
    """The cubic convolution kernel with this slope at distance 1; its radius is 2."""
    x = distance.abs()
    near = ((slope + 2) * x - (slope + 3)) * x * x + 1
    far = (((x - 5) * x + 8) * x - 4) * slope
    return torch.where(x < 1, near, torch.where(x < 2, far, 0.0))


def linear_falloff(distance: torch.Tensor) -> torch.Tensor:
    """A triangle; its radius is 1."""
    return (1 - distance.abs()).clamp(min=0)


def _weights(size: int, wanted: int, kernel: Kernel, radius: float) -> torch.Tensor:
    """Return [wanted, size]: how much each old place gives to each new one. Every row sums to 1."""
    step = size / wanted
    stretch = max(step, 1.0)
    centres = (torch.arange(wanted, dtype=torch.float64) + 0.5) * step
    places = torch.arange(size, dtype=torch.float64) + 0.5
    distances = (places - centres[:, None]) / stretch
    found = torch.where(distances.abs() < radius, kernel(distances), 0.0)
    return (found / found.sum(dim=1, keepdim=True)).float()
