"""LTXAV's per-frame timestep modulation on one sequence-parallel rank.

Under a per-frame noise mask (image to video, a guide) every token of a latent
frame shares its timestep, so stock keeps the video modulation one row a frame
(``CompressedTimestep``) and expands one parameter set at a time inside the
block. A rank's share of the token rows can begin and end inside a frame, so it
keeps the same frame rows and an index from its own rows to them. At LTX's
widths the three video modulations take 114,688 bytes a row in bf16, 14 times a
hidden video row, so one row a token of the whole clip would hold 13.9 GiB on
every rank at 3840x2176 and 121 frames.
"""
from __future__ import annotations

import functools
from typing import Any

import torch


@functools.lru_cache(maxsize=1)
def _rank_frames_class(stock: Any) -> Any:
    """``stock``, comfy's CompressedTimestep, read through a row to frame index."""

    class RankFrames(stock):
        __slots__ = ("rows",)

        def __init__(self, frames: torch.Tensor, rows: torch.Tensor) -> None:
            # Uncompressed over the frame rows, so stock's own arithmetic runs once a frame.
            super().__init__(frames, None)
            self.rows = rows

        def expand(self):
            return super().expand().index_select(1, self.rows)

        def expand_for_computation(self, scale_shift_table, batch_size, indices=slice(None)):
            values = super().expand_for_computation(scale_shift_table, batch_size, indices)
            return tuple(value.index_select(1, self.rows) for value in values)

    return RankFrames


def rank_frames(ts: Any, rows: torch.Tensor) -> Any:
    """``ts`` for the rank whose row ``i`` belongs to frame ``rows[i]``; shares ts's data."""
    return _rank_frames_class(ts.__class__)(ts.data, rows)
