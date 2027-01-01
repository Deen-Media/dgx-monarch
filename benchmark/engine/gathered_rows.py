"""The older way to feed the experts: a sorted copy of all rows, made before gate and up.

The engine reads the rows by number and makes no copy. This one stays here so that A5, A6 and
A11 can time it beside the engine's way and tests can compare the bytes, which must be equal.
"""
from __future__ import annotations

import torch
from torch import Tensor

from dgx_monarch.engine.kernels.expert_layout import RowPlan
from dgx_monarch.engine.kernels.experts_bf16 import PieceBuffers
from dgx_monarch.engine.kernels.experts_int8 import Int8Buffers


class GatheredPiece(PieceBuffers):
    """The buffers of a BF16 piece with room for the copy beside them."""

    def __init__(self, usual: PieceBuffers) -> None:
        super().__init__(**vars(usual))
        self.gathered = torch.empty_like(usual.results)

    def rows_for(self, inputs: Tensor, plan: RowPlan) -> tuple[Tensor, Tensor | None]:
        """Copy each routed row's input, sorted by expert."""
        torch.index_select(inputs.reshape(-1, inputs.shape[-1]), 0, plan.source,
                           out=self.gathered[:plan.source.numel()])
        return self.gathered, None


class GatheredInt8(Int8Buffers):
    """The buffers of an INT8 piece with room for the copies of the rounded rows and of their scales."""

    def __init__(self, usual: Int8Buffers) -> None:
        super().__init__(**vars(usual))
        rows = len(usual.numbers)
        self.gathered = self.inputs.new_empty(rows, self.inputs.shape[1])
        self.gathered_scale = self.input_scale.new_empty(rows)

    def rows_for(self, plan: RowPlan) -> tuple[Tensor, Tensor, Tensor | None]:
        """Copy each routed row and its scale, sorted by expert."""
        rows = plan.source.numel()
        torch.index_select(self.inputs, 0, plan.source, out=self.gathered[:rows])
        torch.index_select(self.input_scale, 0, plan.source, out=self.gathered_scale[:rows])
        return self.gathered, self.gathered_scale, None


def copy_bytes(rows: int, width: int, whole: bool) -> int:
    """Bytes of the copy: BF16 rows, or with ``whole`` INT8 rows with an FP32 scale each."""
    return rows * (width + 4 if whole else 2 * width)
