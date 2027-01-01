"""Unpacking as a separate pass: packed weights in, BF16 or INT8 weights out.

One pass over a whole routing head writes 1.5 GiB of BF16, and the product then
reads it back. The kernels in ``experts_bf16.py`` and ``experts_int8.py`` can do
without this pass. It exists to be timed against them.
"""
from __future__ import annotations

import functools
from types import SimpleNamespace
from typing import Any

from torch import Tensor

from .packing import SCALE_GROUP, TURN_FACTOR, TURN_GROUP
from .triton_parts import BF16, FP4, INT8, launch, parts

ROW_TILE = 64


@functools.lru_cache(maxsize=1)
def _kernels() -> Any:
    import triton
    import triton.language as tl

    shared = parts()
    weight_tile, turn_tile = shared.weight_tile, shared.turn_tile
    fp4_tile, round_rows = shared.fp4_tile, shared.round_rows

    @triton.jit
    def widen(weights, block_scales, wide, WIDTH: tl.constexpr, FORM: tl.constexpr,
              BN: tl.constexpr, BK: tl.constexpr):
        block = tl.program_id(0)
        steps = WIDTH // BK
        row = (block // steps).to(tl.int64) * BN + tl.arange(0, BN)
        k = (block % steps) * BK
        tile = weight_tile(weights, block_scales, row, k, WIDTH, FORM, BN, BK)
        tl.store(wide + row[:, None] * WIDTH + k + tl.arange(0, BK)[None, :], tile)

    @triton.jit
    def turn_back(weights, wide, WIDTH: tl.constexpr, BN: tl.constexpr):
        block = tl.program_id(0)
        groups = WIDTH // 256
        row = (block // groups).to(tl.int64) * BN + tl.arange(0, BN)
        cell = row[:, None] * WIDTH + (block % groups) * 256 + tl.arange(0, 256)[None, :]
        tl.store(wide + cell, turn_tile(tl.load(weights + cell), BN).to(tl.bfloat16))

    @triton.jit
    def turn_inputs(values, turned, rows, WIDTH: tl.constexpr, BN: tl.constexpr):
        block = tl.program_id(0)
        groups = WIDTH // 256
        row = (block // groups).to(tl.int64) * BN + tl.arange(0, BN)
        cell = row[:, None] * WIDTH + (block % groups) * 256 + tl.arange(0, 256)[None, :]
        inside = row[:, None] < rows
        tile = tl.load(values + cell, mask=inside, other=0.0)
        tl.store(turned + cell, (turn_tile(tile, BN) * 0.0625).to(tl.bfloat16), mask=inside)

    @triton.jit
    def round_fp4(packed, block_scales, whole, row_scale, WIDTH: tl.constexpr, BN: tl.constexpr):
        row = tl.program_id(0).to(tl.int64) * BN + tl.arange(0, BN)
        value = fp4_tile(packed, block_scales, row, 0, WIDTH, BN, WIDTH).to(tl.float32)
        tile, tile_scale = round_rows(value)
        tl.store(whole + row[:, None] * WIDTH + tl.arange(0, WIDTH)[None, :], tile)
        tl.store(row_scale + row, tile_scale)

    return SimpleNamespace(widen=widen, turn_back=turn_back, turn_inputs=turn_inputs, round_fp4=round_fp4)


def _rows(weights: Tensor, tile: int) -> int:
    rows = weights.shape[:-1].numel()
    if rows % tile:
        raise ValueError(f"{rows} output rows are not a multiple of {tile}")
    return rows


def widen(weights: Tensor, block_scales: Tensor | None, out: Tensor) -> Tensor:
    """Write BF16 weights ``[..., N, K]`` from 4-bit codes (with block scales) or from INT8 as it is."""
    width = out.shape[-1]
    form = INT8 if block_scales is None else FP4
    blocks = _rows(out, ROW_TILE) // ROW_TILE * (width // 256)
    launch(_kernels().widen, blocks, weights, weights if block_scales is None else block_scales, out,
           WIDTH=width, FORM=form, BN=ROW_TILE, BK=256, num_warps=4)
    return out


def turn_back(weights: Tensor, scales: Tensor, out: Tensor) -> Tensor:
    """Write BF16 weights from turned INT8 in one pass and return the output scales to use with them."""
    width = out.shape[-1]
    if width % TURN_GROUP:
        raise ValueError(f"{width} columns are not a multiple of {TURN_GROUP}")
    blocks = _rows(out, ROW_TILE) // ROW_TILE * (width // TURN_GROUP)
    launch(_kernels().turn_back, blocks, weights, out, WIDTH=width, BN=ROW_TILE, num_warps=8)
    return scales * TURN_FACTOR


def turn_inputs(values: Tensor, out: Tensor) -> Tensor:
    """Write the turned BF16 inputs ``[..., T, K]``, any number of rows."""
    width, rows = values.shape[-1], values.shape[:-1].numel()
    if width % TURN_GROUP:
        raise ValueError(f"{width} columns are not a multiple of {TURN_GROUP}")
    launch(_kernels().turn_inputs, -(-rows // 16) * (width // TURN_GROUP), values, out, rows,
           WIDTH=width, BN=16, num_warps=4)
    return out


def round_fp4(packed: Tensor, block_scales: Tensor, out: Tensor, out_scale: Tensor) -> None:
    """Round 4-bit weights to INT8 with one scale per output row, as 540p Fast needs."""
    width = out.shape[-1]
    if width % SCALE_GROUP:
        raise ValueError(f"{width} columns are not a multiple of {SCALE_GROUP}")
    tile = 32 if width <= 512 else 8
    launch(_kernels().round_fp4, _rows(out, tile) // tile, packed, block_scales, out, out_scale,
           WIDTH=width, BN=tile, num_warps=4)


__all__ = ["BF16", "FP4", "INT8", "round_fp4", "turn_back", "turn_inputs", "widen"]
