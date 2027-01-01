"""The norm over the last dimension, in FP32."""
from __future__ import annotations

import torch

from .blocks import in_blocks


def rms_norm(rows: torch.Tensor, scale: torch.Tensor, eps: float) -> torch.Tensor:
    """Divide each row by its root mean square, then multiply by the learned scale.

    ``eps`` belongs to the model, so there is no default that it could inherit by mistake.
    """
    gain = scale.float()

    def run(block: torch.Tensor) -> torch.Tensor:
        return block * torch.rsqrt(block.square().mean(dim=-1, keepdim=True) + eps) * gain

    return in_blocks(run, rows.float())
