"""One number per row, written as cosine and sine values of falling frequency."""
from __future__ import annotations

import torch

from .blocks import in_blocks


def waves(
    values: torch.Tensor, pairs: int, scale: float, base: float, sine_first: bool, alternating: bool
) -> torch.Tensor:
    """Return [rows, 2 pairs] values in FP32 for ``values`` [rows].

    Pair ``i`` is the cosine and the sine of ``scale * value * base^(-i / pairs)``,
    worked out in FP64. First come all cosines, then all sines, or the two of
    a pair side by side when ``alternating``. ``sine_first`` changes the two.
    """
    steps = [scale * base ** (-pair / pairs) for pair in range(pairs)]
    frequencies = torch.tensor(steps, dtype=torch.float64, device=values.device)

    def run(block: torch.Tensor) -> torch.Tensor:
        turns = block[:, None] * frequencies
        parts = (torch.sin(turns), torch.cos(turns)) if sine_first else (torch.cos(turns), torch.sin(turns))
        joined = torch.stack(parts, dim=-1).flatten(1) if alternating else torch.cat(parts, dim=1)
        return joined.float()

    return in_blocks(run, values.double())
