"""Norms, always in FP32. What a model adds, a scale or an offset, is its own business."""
from __future__ import annotations

import torch

from .blocks import in_blocks


def rms_norm(rows: torch.Tensor, scale: torch.Tensor, eps: float) -> torch.Tensor:
    """Divide each row by its root mean square, then multiply by the learned scale.

    ``eps`` belongs to the model, so there is no default that it could inherit by mistake.
    """
    gain = scale.float()
    return in_blocks(lambda block: unit_rms(block, eps, -1) * gain, rows.float())


def unit_rms(values: torch.Tensor, eps: float, axis: int) -> torch.Tensor:
    """Divide by the root mean square along ``axis``, in one call for all of ``values``."""
    wide = values.float()
    return wide * torch.rsqrt(wide.square().mean(dim=axis, keepdim=True) + eps)


def unit_deviation(rows: torch.Tensor, eps: float) -> torch.Tensor:
    """Take the mean of each row away, then divide by the deviation. The variance divides by the full count."""
    wide = rows.float()
    return unit_rms(wide - wide.mean(dim=-1, keepdim=True), eps, -1)
