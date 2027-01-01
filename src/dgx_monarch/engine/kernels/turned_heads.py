"""What surrounds attention: the norm of each head of queries or keys with the turn by position, and the head gates.

Both take BF16 and give BF16, with FP32 in between. ``turned`` is the fast twin of
``ops.rms_norm_by_class`` with ``ops.rotate_pairs`` behind it. There the order of the
sum of squares is torch's own, and here it is a tree over the channels, so the
two differ in the last bits of FP32. A row sees only itself: its bytes are the same in any
place and any share of the rows.

``gate_heads`` needs no kernel of its own. Torch multiplies in FP32 and writes BF16 in
one pass when it is told where to put the result, so nothing in between goes to memory.
"""
from __future__ import annotations

import functools
from typing import Any

import torch
from torch import Tensor

from .card import KernelCard
from .small_passes import SETTINGS, WARPS, check_tensor, tile_of
from .triton_parts import launch

HEAD_TILE = 16  # the most heads of one row that one block takes


@functools.lru_cache(maxsize=1)
def kernels() -> Any:
    """The Triton kernel of ``turned``."""
    import triton
    import triton.language as tl
    from triton.language.extra import libdevice

    @triton.jit
    def turn(heads, scales, classes, angles, result, row_step, small, HEADS: tl.constexpr, WIDTH: tl.constexpr,
             PAIRS: tl.constexpr, APART: tl.constexpr, SCALES: tl.constexpr, BH: tl.constexpr):
        block = tl.program_id(0).to(tl.int64)
        steps = HEADS // BH
        row = block // steps
        line = ((block % steps) * BH + tl.arange(0, BH))[:, None] * WIDTH
        channel = tl.arange(0, WIDTH)
        # The channel that turns with each channel, and the number of their angle.
        inside = channel % (2 * APART)
        second = inside >= APART
        turns = channel < 2 * PAIRS
        other = tl.where(turns, tl.where(second, channel - APART, channel + APART), channel)
        pair = tl.where(turns, channel // (2 * APART) * APART + inside % APART, 0)
        angle = tl.load(angles + row * PAIRS + pair, mask=turns, other=0.0)
        cos, sin = libdevice.cos(angle), libdevice.sin(angle)
        sin = tl.where(second, sin, -sin)
        block_of = scales
        if SCALES > 1:
            block_of = scales + tl.load(classes + row).to(tl.int64) * WIDTH
        source = heads + row * row_step + line
        value = tl.load(source + channel[None, :]).to(tl.float32)
        over = tl.rsqrt(tl.div_rn(tl.sum(value * value, axis=1), 1.0 * WIDTH) + small)[:, None]
        own = value * over * tl.load(block_of + channel)[None, :]
        # Its partner comes from memory too, which the cache has by now, and not from another thread.
        partner = tl.load(source + other[None, :]).to(tl.float32) * over * tl.load(block_of + other)[None, :]
        answer = tl.where(turns[None, :], own * cos[None, :] + partner * sin[None, :], own)
        tl.store(result + row * (HEADS * WIDTH) + line + channel[None, :], answer.to(tl.bfloat16))

    return turn


def turned(heads: Tensor, scales: Tensor, classes: Tensor, small: float, angles: Tensor, pairs: int, apart: int) -> Tensor:
    """Normalize every head of [rows, heads, width] with the scale of its row's class, then turn it. Returns BF16.

    ``scales`` are FP32 [1 or classes, width]; with 1 all rows share it. ``classes``
    are INT32 [rows], and nobody checks here that each has a scale: that
    would wait for the GPU, so the caller does it once for a clip. ``angles`` are FP32
    [rows, pairs]. Channel n turns with channel n + ``apart`` as ``TurnRule`` in
    ``maths/contract.py`` describes it. The rows may lie apart, as in a part of a wider product.
    """
    if heads.dim() != 3 or min(heads.shape[1:]) < 1 or heads.shape[2] & (heads.shape[2] - 1):
        raise ValueError(f"heads must be [rows, heads, width] with a power of two as width, not {tuple(heads.shape)}")
    rows, count, width = heads.shape
    if apart < 1 or pairs < 1 or pairs % apart or 2 * pairs > width:
        raise ValueError(f"{pairs} pairs that lie {apart} apart do not fit a width of {width}; choose a divisor of the "
                         "pairs, and at most half the width as pairs")
    check_tensor("heads", heads, (rows, count, width), torch.bfloat16, row_step=True)
    check_tensor("scales", scales, (max(len(scales), 1), width), torch.float32)
    check_tensor("classes", classes, (rows,), torch.int32)
    check_tensor("angles", angles, (rows, pairs), torch.float32)
    answer = torch.empty(rows, count, width, dtype=torch.bfloat16, device=heads.device)
    tile = tile_of(count, HEAD_TILE)
    launch(kernels(), rows * (count // tile), heads, scales, classes, angles, answer, heads.stride(0), small,
           HEADS=count, WIDTH=width, PAIRS=pairs, APART=apart, SCALES=len(scales), BH=tile, num_warps=WARPS)
    return answer


def gate_heads(heads: Tensor, gates: Tensor) -> Tensor:
    """Multiply every BF16 head of [rows, heads, width] by the logistic function of its FP32 gate [rows, heads].

    The bytes are those of ``ops.gate_heads`` rounded to BF16.
    """
    if heads.dim() != 3 or gates.shape != heads.shape[:2] or (heads.dtype, gates.dtype) != (torch.bfloat16, torch.float32):
        raise ValueError(f"heads must be BF16 [rows, heads, width] and gates FP32 [rows, heads], not {tuple(heads.shape)} "
                         f"of {heads.dtype} and {tuple(gates.shape)} of {gates.dtype}")
    answer = torch.empty(heads.shape, dtype=torch.bfloat16, device=heads.device)
    return torch.mul(heads, torch.sigmoid(gates)[..., None], out=answer)


CARD = KernelCard(
    name="turned-bf16",
    part="turned",
    shapes="heads [rows, heads, width], the width a power of two, one scale for all or one for each class",
    formats=("bf16 heads", "fp32 scales and angles"),
    arithmetic="FP32 norm with a sum of squares as a tree, sine and cosine of the device library, one rounding to BF16",
    twin="ops.rms_norm_by_class and ops.rotate_pairs",
    row_multiple=1,
    settings={**SETTINGS, "most_heads_per_block": HEAD_TILE},
)
# No kernel of ours, but a form that a plan can name like one.
CARD_GATES = KernelCard(
    name="gate-heads-torch",
    part="gate_heads",
    shapes="heads [rows, heads, width], gates [rows, heads]",
    formats=("bf16 heads", "fp32 gates"),
    arithmetic="logistic function and product in FP32 in torch, one rounding to BF16",
    twin="ops.gate_heads",
    row_multiple=1,
    settings={"out": "bf16"},
)
