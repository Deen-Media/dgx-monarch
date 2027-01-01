"""Dense products on rows, in FP32 with the stored weights widened first."""
from __future__ import annotations

from collections.abc import Callable

import torch

from .blocks import in_blocks


def linear(rows: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Multiply each row by ``weight``, which is stored as [width out, width in]."""
    turned = weight.float().T.contiguous()
    return in_blocks(lambda block: block @ turned, rows.float())


def gated_dense(
    rows: torch.Tensor, gate: torch.Tensor, up: torch.Tensor, down: torch.Tensor, limit: float
) -> torch.Tensor:
    """Return ``down(clamped_silu(gate x) * up x)`` for each row; weights as in ``linear``."""
    return in_blocks(gated_product(gate, up, down, limit), rows.float())


def gated_product(
    gate: torch.Tensor, up: torch.Tensor, down: torch.Tensor, limit: float
) -> Callable[[torch.Tensor], torch.Tensor]:
    """Return the gated product as a function of one block of rows."""
    gate_t, up_t, down_t = (weight.float().T.contiguous() for weight in (gate, up, down))

    def run(block: torch.Tensor) -> torch.Tensor:
        return (clamped_silu(block @ gate_t, limit) * (block @ up_t)) @ down_t

    return run


def clamped_silu(value: torch.Tensor, limit: float) -> torch.Tensor:
    """SiLU that never rises above ``limit``."""
    return torch.nn.functional.silu(value).clamp(max=limit)
