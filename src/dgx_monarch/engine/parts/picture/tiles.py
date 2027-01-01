"""A cut in height and width. The result is not the one of the whole picture, so a clip made with it is marked.

Each tile sees zeros at its edges in place of the picture, and attention sees
its own tile only. The engine uses no tiles for the encoder (the specification
decides so), and the slow decoder is no quality reference when it uses them.
"""
from __future__ import annotations

from collections.abc import Callable

import torch


def in_tiles(run: Callable[[torch.Tensor], torch.Tensor], whole: torch.Tensor, tile: int, step: int) -> torch.Tensor:
    """Run [channels, time, height, width] tile by tile and mix the overlaps.

    ``tile`` and ``step`` count places of ``whole``. A tile is mixed first into
    the one above, then into the one on its left, and both are taken as they are
    after their own mixing.
    """
    if not 0 < step <= tile:
        raise ValueError(f"tiles of {tile} every {step}")
    lines, above = [], list[torch.Tensor]()
    for top in range(0, whole.shape[2], step):
        row = list[torch.Tensor]()
        for left in range(0, whole.shape[3], step):
            part = whole[:, :, top:top + tile, left:left + tile]
            made = run(part)
            size, every = (made.shape[2] * count // part.shape[2] for count in (tile, step))
            if above:
                _mix(above[len(row)], made, size - every, 2)
            if row:
                _mix(row[-1], made, size - every, 3)
            row.append(made)
        lines.append(torch.cat([made[:, :, :every, :every] for made in row], dim=3))
        above = row
    return torch.cat(lines, dim=2)


def _mix(earlier: torch.Tensor, tile: torch.Tensor, overlap: int, axis: int) -> None:
    """Fade from the end of ``earlier`` to the start of ``tile``, in place."""
    count = min(overlap, earlier.shape[axis], tile.shape[axis])
    if not count:
        return
    share = torch.arange(count, dtype=tile.dtype, device=tile.device) / count
    share = share.reshape((-1,) + (1,) * (3 - axis))
    old = earlier.narrow(axis, earlier.shape[axis] - count, count)
    new = tile.narrow(axis, 0, count)
    new.copy_(old * (1 - share) + new * share)
