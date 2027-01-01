"""Unpacking as a separate pass: packed weights in, BF16 or INT8 weights out.

4-bit codes with a level table become the INT8 weights of a turned file, which
the kernels then read as such.

One pass over a whole routing head writes 1.5 GiB of BF16, and the product then
reads it back. The kernels in ``experts_bf16.py`` and ``experts_int8.py`` can do
without this pass. It exists to be timed against them.
"""
from __future__ import annotations

import functools
from types import SimpleNamespace
from typing import Any

import torch
from torch import Tensor

from .packing import FILE_TURN, LEVELS, SCALE_GROUP, TURN_FACTOR, TURN_GROUP, TURNS
from .triton_parts import launch, parts

ROW_TILE = 64
WIDE_TILE = 256  # columns that one block widens
NARROW_ROW = 512  # the longest row of which one block rounds 32; of a longer one it rounds 8


@functools.cache
def _widen_kernel(form: str) -> Any:
    import triton
    import triton.language as tl

    weight_tile = parts().tiles[form]

    @triton.jit
    def widen(weights, block_scales, levels, wide, WIDTH: tl.constexpr, LEVEL_ROWS: tl.constexpr,
              BN: tl.constexpr, BK: tl.constexpr):
        block = tl.program_id(0)
        steps = WIDTH // BK
        first = (block // steps).to(tl.int64) * BN
        row = first + tl.arange(0, BN)
        k = (block % steps) * BK
        tile = weight_tile(weights, block_scales, levels + first // LEVEL_ROWS * 16, row, k, WIDTH, BN, BK)
        tl.store(wide + row[:, None] * WIDTH + k + tl.arange(0, BK)[None, :], tile.to(wide.type.element_ty))

    return widen


@functools.lru_cache(maxsize=1)
def _kernels() -> Any:
    import triton
    import triton.language as tl

    shared = parts()
    fp4_tile, turn_tile, round_rows = shared.tiles["fp4"], shared.turn_tile, shared.round_rows

    @triton.jit
    def turn_back(weights, wide, WIDTH: tl.constexpr, TURN: tl.constexpr, BN: tl.constexpr):
        block = tl.program_id(0)
        groups = WIDTH // 256
        row = (block // groups).to(tl.int64) * BN + tl.arange(0, BN)
        cell = row[:, None] * WIDTH + (block % groups) * 256 + tl.arange(0, 256)[None, :]
        tl.store(wide + cell, turn_tile(tl.load(weights + cell), TURN, BN).to(tl.bfloat16))

    @triton.jit
    def turn_inputs(values, turned, rows, WIDTH: tl.constexpr, TURN: tl.constexpr, BN: tl.constexpr):
        block = tl.program_id(0)
        groups = WIDTH // 256
        row = (block // groups).to(tl.int64) * BN + tl.arange(0, BN)
        cell = row[:, None] * WIDTH + (block % groups) * 256 + tl.arange(0, 256)[None, :]
        inside = row[:, None] < rows
        tile = tl.load(values + cell, mask=inside, other=0.0)
        tl.store(turned + cell, (turn_tile(tile, TURN, BN) * 0.0625).to(tl.bfloat16), mask=inside)

    @triton.jit
    def round_fp4(packed, block_scales, whole, row_scale, WIDTH: tl.constexpr, BN: tl.constexpr):
        row = tl.program_id(0).to(tl.int64) * BN + tl.arange(0, BN)
        value = fp4_tile(packed, block_scales, block_scales, row, 0, WIDTH, BN, WIDTH).to(tl.float32)
        tile, tile_scale = round_rows(value)
        tl.store(whole + row[:, None] * WIDTH + tl.arange(0, WIDTH)[None, :], tile)
        tl.store(row_scale + row, tile_scale)

    return SimpleNamespace(turn_back=turn_back, turn_inputs=turn_inputs, round_fp4=round_fp4)


def _rows(weights: Tensor, tile: int) -> int:
    rows = weights.shape[:-1].numel()
    if rows % tile:
        raise ValueError(f"{rows} output rows are not a multiple of {tile}")
    return rows


def _check_sizes(**parts: tuple[Tensor | None, int]) -> None:
    """Refuse tensors that hold another number of values than the kernel will read or write."""
    for name, (tensor, size) in parts.items():
        if tensor is None or tensor.numel() != size or not tensor.is_contiguous():
            raise ValueError(f"{name} must hold {size} values in one run, not "
                             f"{'none' if tensor is None else tuple(tensor.shape)}")


def widen(weights: Tensor, block_scales: Tensor | None, out: Tensor, levels: Tensor | None = None) -> Tensor:
    """Write weights ``[..., N, K]`` into ``out``: FP4 codes with block scales and INT8 as it is into BF16,
    codes with level tables ``[tables, 16]`` into INT8. The output rows are shared out evenly among the tables."""
    width, rows = out.shape[-1], _rows(out, ROW_TILE)
    form = "w4a8" if levels is not None else "int8" if block_scales is None else "fp4"
    if out.dtype != (torch.int8 if form == "w4a8" else torch.bfloat16):
        raise ValueError(f"{form} weights cannot be written as {out.dtype}")
    if width % WIDE_TILE:
        raise ValueError(f"{width} columns are not a multiple of {WIDE_TILE}")
    cells = rows * width
    _check_sizes(out=(out, cells), weights=(weights, cells if form == "int8" else cells // 2))
    if form != "int8":
        _check_sizes(block_scales=(block_scales, cells // SCALE_GROUP))
    tables = 1 if levels is None else max(levels.numel() // LEVELS, 1)
    if levels is not None:
        _check_sizes(levels=(levels, tables * LEVELS))
    if rows % tables or rows // tables % ROW_TILE:
        raise ValueError(f"{rows} output rows cannot share {tables} level tables in tiles of {ROW_TILE}")
    launch(_widen_kernel(form), rows // ROW_TILE * (width // WIDE_TILE), weights,
           weights if block_scales is None else block_scales, weights if levels is None else levels, out,
           WIDTH=width, LEVEL_ROWS=max(rows // tables, 1), BN=ROW_TILE, BK=WIDE_TILE, num_warps=4)
    return out


def _turning(width: int, table: str) -> int:
    """The compile-time number of a sign table, for a width it can turn."""
    if width % TURN_GROUP:
        raise ValueError(f"{width} columns are not a multiple of {TURN_GROUP}")
    if not TURNS.get(table):
        raise ValueError(f"{table!r} is no sign table")
    return TURNS[table]


def turn_back(weights: Tensor, scales: Tensor, out: Tensor, table: str = FILE_TURN) -> Tensor:
    """Write BF16 weights from turned INT8 in one pass and return the output scales to use with them."""
    width = out.shape[-1]
    number = _turning(width, table)
    blocks = _rows(out, ROW_TILE) // ROW_TILE * (width // TURN_GROUP)
    _check_sizes(out=(out, out.numel()), weights=(weights, out.numel()))
    launch(_kernels().turn_back, blocks, weights, out, WIDTH=width, TURN=number, BN=ROW_TILE, num_warps=8)
    return scales * TURN_FACTOR


def turn_inputs(values: Tensor, out: Tensor, table: str = FILE_TURN) -> Tensor:
    """Write the turned BF16 inputs ``[..., T, K]``, any number of rows."""
    width, rows = values.shape[-1], values.shape[:-1].numel()
    number = _turning(width, table)
    if out.shape[-1] != width or out.numel() < values.numel() or not (
            values.is_contiguous() and out.is_contiguous()):
        raise ValueError(f"inputs {tuple(values.shape)} cannot be turned into {tuple(out.shape)}")
    launch(_kernels().turn_inputs, -(-rows // 16) * (width // TURN_GROUP), values, out, rows,
           WIDTH=width, TURN=number, BN=16, num_warps=4)
    return out


def round_fp4(packed: Tensor, block_scales: Tensor, out: Tensor, out_scale: Tensor) -> None:
    """Round 4-bit weights to INT8 with one scale per output row, as the INT8 experts need."""
    width = out.shape[-1]
    if width % SCALE_GROUP:
        raise ValueError(f"{width} columns are not a multiple of {SCALE_GROUP}")
    tile = 32 if width <= NARROW_ROW else 8
    rows, cells = _rows(out, tile), out.numel()
    _check_sizes(packed=(packed, cells // 2), block_scales=(block_scales, cells // SCALE_GROUP), out=(out, cells),
                 out_scale=(out_scale, rows))
    launch(_kernels().round_fp4, rows // tile, packed, block_scales, out, out_scale,
           WIDTH=width, BN=tile, num_warps=4)
