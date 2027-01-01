"""Grouped experts: every head has its own bank, every expert sees only its own rows."""
from __future__ import annotations

from typing import NamedTuple

import torch

from .blocks import in_blocks
from .dense import gated_product


class GroupedRows(NamedTuple):
    """The result rows, and how many rows each expert really worked on."""

    rows: torch.Tensor  # [rows, heads, width], FP32
    loads: torch.Tensor  # [heads, experts], counted after each product was added


def grouped_experts(
    rows: torch.Tensor,
    experts: torch.Tensor,
    shares: torch.Tensor,
    gate: torch.Tensor,
    up: torch.Tensor,
    down: torch.Tensor,
    limit: float,
) -> GroupedRows:
    """Send each row to its chosen experts and add their answers in FP32.

    Shapes: rows [rows, heads, width], experts and shares [rows, heads, k],
    gate and up [heads, experts, hidden, width], down [heads, experts, width,
    hidden]. One expert computes ``down(clamped_silu(gate x) * up x)``.

    Two fixed orders make the bytes independent of the machine count. An
    expert takes its rows in row order and starts on a block of its own. A row
    adds its experts from the lowest number to the highest.
    """
    heads, count = gate.shape[:2]
    if rows.shape[1] != heads or experts.shape != shares.shape or experts.shape[:2] != rows.shape[:2]:
        raise ValueError(
            f"rows {tuple(rows.shape)}, experts {tuple(experts.shape)}, shares {tuple(shares.shape)} "
            f"and a bank of {heads} heads do not fit together"
        )
    if experts.numel() and not 0 <= int(experts.min()) <= int(experts.max()) < count:
        raise ValueError(f"an expert number lies outside 0 to {count - 1}")
    result = torch.zeros(rows.shape, dtype=torch.float32, device=rows.device)
    loads = torch.zeros((heads, count), dtype=torch.int64)
    for head in range(heads):
        for expert in range(count):
            which, slot = torch.nonzero(experts[:, head] == expert, as_tuple=True)
            if which.numel() == 0:
                continue
            product = in_blocks(
                gated_product(gate[head, expert], up[head, expert], down[head, expert], limit),
                rows[which, head].float(),
            )
            share = shares[which, head, slot].float()
            result[:, head].index_add_(0, which, product * share[:, None])
            loads[head, expert] += product.shape[0]  # after the work, so a skipped expert is missing here
    return GroupedRows(result, loads)
