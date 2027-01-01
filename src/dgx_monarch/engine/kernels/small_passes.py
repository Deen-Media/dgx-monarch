"""Two small passes between the large products: the gated activation, and the sum of three parts.

Both take BF16 and give BF16, and hold FP32 in registers only. In plain torch the same
work writes the numbers between in FP32 and reads them back.

``gated`` is the fast twin of ``ops.clamped_gate`` behind ``ops.split_fused``, and
``add_up`` of a plain sum in FP32 with one rounding at the end. With factors of 1 that
sum has the bytes of the plain one. Every value stands alone, so a row has the same bytes
in any place and any share of the rows. What is no number in the input is none in the
result. The clamps are written as comparisons for that, because Triton's own minimum
would put the limit there.
"""
from __future__ import annotations

import functools
from collections.abc import Sequence
from types import SimpleNamespace
from typing import Any

import torch
from torch import Tensor

from .card import KernelCard
from .triton_parts import FUSE_ROUNDING, launch

VALUE_TILE = 2048  # the most values of one row that one block makes
WARPS = 4  # of 32 threads in a block, for every small kernel
PARTS = 3  # that one sum adds
# Which half of a row holds the gate values and which the up values, by the layouts of ``ops.split_fused``.
LAYOUTS = {"gate half first": (0, 1), "up half first": (1, 0)}


@functools.lru_cache(maxsize=1)
def kernels() -> Any:
    """The Triton kernels ``gate`` and ``add``."""
    import triton
    import triton.language as tl
    from triton.language.extra import libdevice

    @triton.jit
    def gate(product, hidden, limit, slope, shift, HIDDEN: tl.constexpr, GATE_AT: tl.constexpr, UP_AT: tl.constexpr,
             BN: tl.constexpr):
        # The output counts from 0 over all rows; a row of the input is twice as long.
        block = tl.program_id(0).to(tl.int64)
        steps = HIDDEN // BN
        row, column = block // steps, (block % steps) * BN + tl.arange(0, BN)
        source = product + row * (2 * HIDDEN) + column
        low = tl.load(source + GATE_AT).to(tl.float32)
        held = tl.load(source + UP_AT).to(tl.float32)
        low = tl.where(low > limit, limit, low)
        held = tl.where(held > limit, limit, held)
        held = tl.where(held < -limit, -limit, held)
        # The library's exponential and a rounded division, as in torch's logistic function.
        open_part = tl.div_rn(1.0, 1.0 + libdevice.exp(-(slope * low)))
        tl.store(hidden + row * HIDDEN + column, (low * open_part * (held + shift)).to(tl.bfloat16))

    @triton.jit
    def add(first, second, third, total, first_factor, second_factor, third_factor, BN: tl.constexpr):
        place = tl.program_id(0).to(tl.int64) * BN + tl.arange(0, BN)
        value = first_factor * tl.load(first + place).to(tl.float32)
        value = value + second_factor * tl.load(second + place).to(tl.float32)
        value = value + third_factor * tl.load(third + place).to(tl.float32)
        tl.store(total + place, value.to(tl.bfloat16))

    return SimpleNamespace(gate=gate, add=add)


def check_tensor(name: str, tensor: Tensor, size: tuple[int, ...], dtype: torch.dtype, row_step: bool = False) -> None:
    """Refuse a tensor that is not as said: a kernel would read past its end without an error.

    With ``row_step`` the rows may lie further apart than they are long, as in a part of a wider product.
    """
    inner = tensor[0] if row_step and tensor.dim() > 1 and len(tensor) else tensor
    if tuple(tensor.shape) != size or tensor.dtype != dtype or not inner.is_contiguous():
        raise ValueError(f"{name} must be {size} in one run of {dtype}, not {tuple(tensor.shape)} of {tensor.dtype} "
                         f"with steps {tensor.stride()}")


def tile_of(width: int, most: int) -> int:
    """The largest power of two up to ``most`` that divides ``width``, so that no block needs a mask."""
    return min(width & -width, most)


def gated(product: Tensor, layout: str, limit: float, slope: float, shift: float) -> Tensor:
    """Return the hidden values [rows, hidden] in BF16 from the product [rows, 2 hidden] of a fused matrix.

    ``layout`` says where gate and up lie, in the words of ``ops.split_fused``. The numbers are those of
    ``ops.Activation``.
    """
    if layout not in LAYOUTS:
        raise ValueError(f"unknown layout of gate and up: {layout!r}; there are {', '.join(LAYOUTS)}")
    if product.dim() != 2 or product.shape[1] % 2 or product.shape[1] == 0:
        raise ValueError(f"the product must be [rows, 2 hidden], not {tuple(product.shape)}")
    rows, hidden = product.shape[0], product.shape[1] // 2
    check_tensor("product", product, (rows, 2 * hidden), torch.bfloat16)
    answer = torch.empty(rows, hidden, dtype=torch.bfloat16, device=product.device)
    gate_at, up_at = LAYOUTS[layout]
    tile = tile_of(hidden, VALUE_TILE)
    launch(kernels().gate, rows * (hidden // tile), product, answer, limit, slope, shift, HIDDEN=hidden,
           GATE_AT=gate_at * hidden, UP_AT=up_at * hidden, BN=tile, num_warps=WARPS)
    return answer


def add_up(parts: Sequence[Tensor], factors: Sequence[float]) -> Tensor:
    """Add three BF16 parts [rows, width] from the first to the last, each times its factor, and round once to BF16."""
    if len(parts) != PARTS or len(factors) != PARTS:
        raise ValueError(f"this kernel adds {PARTS} parts with a factor each, not {len(parts)} with {len(factors)}; "
                         "take the plain sum for another count")
    size = tuple(parts[0].shape)
    if len(size) != 2 or size[1] == 0:
        raise ValueError(f"a part must be [rows, width], not {size}")
    for number, part in enumerate(parts):
        check_tensor(f"part {number}", part, size, torch.bfloat16)
    answer = torch.empty(size, dtype=torch.bfloat16, device=parts[0].device)
    tile = tile_of(size[1], VALUE_TILE)
    launch(kernels().add, answer.numel() // tile, *parts, answer, *map(float, factors), BN=tile, num_warps=WARPS)
    return answer


SETTINGS: dict[str, int | float | str | bool] = {"warps": WARPS, "enable_fp_fusion": FUSE_ROUNDING}
CARD_GATED = KernelCard(
    name="gated-bf16",
    part="gated",
    shapes="product [rows, 2 hidden], gate and up in two halves",
    formats=("bf16",),
    arithmetic="clamps, logistic function and product in FP32, one rounding to BF16",
    twin="ops.split_fused and ops.clamped_gate",
    row_multiple=1,
    settings={**SETTINGS, "most_values_per_block": VALUE_TILE},
)
CARD_ADD_UP = KernelCard(
    name="add-up-bf16",
    part="add_up",
    shapes="three parts [rows, width], a factor for each",
    formats=("bf16",),
    arithmetic="FP32 sum from the first part to the last, one rounding to BF16",
    twin="the FP32 sum of torch in the order of the parts",
    row_multiple=1,
    settings={**SETTINGS, "most_values_per_block": VALUE_TILE, "parts": PARTS},
)
