"""Gated products whose gate and up weights lie in one matrix."""
from __future__ import annotations

from collections.abc import Callable
from typing import NamedTuple

import torch

from .by_class import affine, in_blocks_by_class, per_class


class Activation(NamedTuple):
    """The numbers of ``clamped_gate``. A limit of infinity, slope 1 and shift 0 give a plain gated SiLU."""

    limit: float
    slope: float
    shift: float


def clamped_gate(gate: torch.Tensor, up: torch.Tensor, numbers: Activation) -> torch.Tensor:
    """Return ``g * logistic(slope * g) * (u + shift)`` in FP32.

    ``g`` is the gate, never above the limit and free below. ``u`` is the up
    value, held between minus and plus the limit.
    """
    low = gate.float().clamp(max=numbers.limit)
    held = up.float().clamp(min=-numbers.limit, max=numbers.limit)
    return low * torch.sigmoid(numbers.slope * low) * (held + numbers.shift)


def split_fused(product: torch.Tensor, layout: str) -> tuple[torch.Tensor, torch.Tensor]:
    """Return gate and up from the last dimension of a fused matrix's product.

    ``layout`` is "gate half first", "up half first", "even rows gate" or "even rows up".
    """
    if product.shape[-1] % 2:
        raise ValueError(f"{product.shape[-1]} values do not split into gate and up")
    first, second = product.chunk(2, dim=-1)
    if layout.startswith("even rows"):
        first, second = product[..., 0::2], product[..., 1::2]
    if layout in ("gate half first", "even rows gate"):
        return first, second
    if layout in ("up half first", "even rows up"):
        return second, first
    raise ValueError(f"unknown layout of gate and up: {layout!r}")


def fused_product(
    gate_up: torch.Tensor, down: torch.Tensor, layout: str, numbers: Activation, rounded: torch.dtype
) -> Callable[[torch.Tensor], torch.Tensor]:
    """Return ``down(clamped_gate(gate x, up x))`` as a function of one block of rows.

    Shapes: gate_up [2 hidden, width in], down [width out, hidden]. Products are
    FP32. The hidden values and the result are ``rounded`` to that dtype.
    """
    both, back = affine(gate_up, None), affine(down, None)

    def run(block: torch.Tensor) -> torch.Tensor:
        return back(clamped_gate(*split_fused(both(block), layout), numbers).to(rounded)).to(rounded)

    return run


def fused_dense_by_class(
    rows: torch.Tensor,
    gate_up: torch.Tensor,
    down: torch.Tensor,
    classes: torch.Tensor,
    layout: str,
    numbers: Activation,
    rounded: torch.dtype,
) -> torch.Tensor:
    """Run each row through the gated product of its class; both weights have the classes in front."""
    functions = per_class(
        len(gate_up), lambda index: fused_product(gate_up[index], down[index], layout, numbers, rounded))
    return in_blocks_by_class(functions, classes, rows)
