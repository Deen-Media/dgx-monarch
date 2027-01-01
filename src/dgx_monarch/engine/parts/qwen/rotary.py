"""Positions as turning angles, for ``ops.rotate_halves``."""
from __future__ import annotations

import torch

from ...ops import half_speeds


def text_turns(
    positions: torch.Tensor, turned: int, base: float, sections: tuple[int, int, int], kind: torch.dtype
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return cos and sin, [rows, turned / 2] each, for positions [3, rows] in time, height and width.

    The speeds take the three axes in turn, until an axis has had its share;
    what is left over goes to time. Angles are FP32, the result is ``kind``.
    """
    half = turned // 2
    count = len(sections)
    axes = [m % count if m < count * sections[m % count] else 0 for m in range(half)]
    if [axes.count(axis) for axis in range(count)] != list(sections):
        raise ValueError(f"{sections} cannot be dealt out in turn over {half} speeds")
    angles = positions.float()[axes].T * half_speeds(half, base, positions.device)
    return angles.cos().to(kind), angles.sin().to(kind)


def cell_turns(cells: torch.Tensor, head_width: int, base: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Return cos and sin in FP32, [cells, head_width / 2], for cells [cells, 2] as (line, column)."""
    speeds = half_speeds(head_width // 4, base, cells.device)
    angles = (cells.float()[:, :, None] * speeds).flatten(1)
    return angles.cos(), angles.sin()
