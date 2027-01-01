"""Unpacking as a separate pass: packed weights in, BF16 or INT8 weights out.

4-bit codes with a level table become the INT8 weights of a turned file, which
the kernels then read as such. A published 4-bit file is read as it lies, in its own
byte order and from any start (``packing.ByteOrder``).

One pass over a whole routing head writes 1.5 GiB of BF16, and the product then
reads it back. The kernels in ``experts_bf16.py`` and ``experts_int8.py`` can do
without this pass. ``expert_groups.py`` uses the same kernels for a few experts at
a time: each takes the first row to read, and writes from the start of its buffer.
"""
from __future__ import annotations

import functools
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

import torch
from torch import Tensor

from .packing import (
    BYTE_ORDERS,
    FILE_TURN,
    LEVELS,
    SCALE_GROUP,
    SCALED_CODES,
    TILE_COLUMNS,
    TILE_ROWS,
    TURN_FACTOR,
    TURN_GROUP,
    TURNS,
    ByteOrder,
    for_kernel,
)
from .triton_parts import Bound, launch, parts

ROW_TILE = 64
WIDE_TILE = 256  # columns that one block widens
NARROW_ROW = 512  # the longest row of which one block rounds 32; of a longer one it rounds 8


@functools.cache
def _widen_kernel(form: str | ByteOrder) -> Any:
    import triton
    import triton.language as tl

    weight_tile = parts().tiles[form]

    @triton.jit(do_not_specialize=("start",))
    def widen(weights, block_scales, levels, wide, start, WIDTH: tl.constexpr, LEVEL_ROWS: tl.constexpr,
              BN: tl.constexpr, BK: tl.constexpr):
        block = tl.program_id(0)
        steps = WIDTH // BK
        first = (block // steps).to(tl.int64) * BN
        place = first + tl.arange(0, BN)
        k = (block % steps) * BK
        tile = weight_tile(weights, block_scales, levels + (start + first) // LEVEL_ROWS * 16, start + place, k, WIDTH,
                           BN, BK)
        tl.store(wide + place[:, None] * WIDTH + k + tl.arange(0, BK)[None, :], tile.to(wide.type.element_ty))

    return widen


@functools.cache
def _round_kernel(form: str | ByteOrder) -> Any:
    import triton
    import triton.language as tl

    weight_tile, round_rows = parts().tiles[form], parts().round_rows

    @triton.jit(do_not_specialize=("start",))
    def round_fp4(packed, block_scales, factor, whole, row_scale, start, WIDTH: tl.constexpr, BN: tl.constexpr):
        place = tl.program_id(0).to(tl.int64) * BN + tl.arange(0, BN)
        row = start + place
        value = weight_tile(packed, block_scales, block_scales, row, 0, WIDTH, BN, WIDTH).to(tl.float32)
        tile, tile_scale = round_rows(value)
        tl.store(whole + place[:, None] * WIDTH + tl.arange(0, WIDTH)[None, :], tile)
        tl.store(row_scale + row, tile_scale * tl.load(factor + row))

    return round_fp4


@functools.lru_cache(maxsize=1)
def _kernels() -> Any:
    import triton
    import triton.language as tl

    turn_tile = parts().turn_tile

    @triton.jit(do_not_specialize=("start",))
    def turn_back(weights, wide, start, WIDTH: tl.constexpr, TURN: tl.constexpr, BN: tl.constexpr):
        block = tl.program_id(0)
        groups = WIDTH // 256
        place = (block // groups).to(tl.int64) * BN + tl.arange(0, BN)
        column = (block % groups) * 256 + tl.arange(0, 256)[None, :]
        tile = tl.load(weights + (start + place)[:, None] * WIDTH + column)
        tl.store(wide + place[:, None] * WIDTH + column, turn_tile(tile, TURN, BN).to(tl.bfloat16))

    @triton.jit
    def turn_inputs(values, turned, rows, WIDTH: tl.constexpr, TURN: tl.constexpr, BN: tl.constexpr):
        block = tl.program_id(0)
        groups = WIDTH // 256
        row = (block // groups).to(tl.int64) * BN + tl.arange(0, BN)
        cell = row[:, None] * WIDTH + (block % groups) * 256 + tl.arange(0, 256)[None, :]
        inside = row[:, None] < rows
        tile = tl.load(values + cell, mask=inside, other=0.0)
        tl.store(turned + cell, (turn_tile(tile, TURN, BN) * 0.0625).to(tl.bfloat16), mask=inside)

    return SimpleNamespace(turn_back=turn_back, turn_inputs=turn_inputs)


@dataclass(frozen=True)
class Pass:
    """An unpacking kernel with its tensors. A block writes ``rows`` output rows, and ``across`` blocks lie side by side.

    Row 0 of the output is row ``start`` of the packed weights. Output scales that a pass
    makes lie at the number of the packed row, whatever the start.
    """

    kernel: Any
    arguments: dict[str, Any]
    options: dict[str, Any]
    rows: int
    across: int = 1

    def blocks(self, rows: int) -> int:
        """The blocks for this many output rows."""
        if rows % self.rows:
            raise ValueError(f"{rows} output rows are not a multiple of {self.rows}")
        return rows // self.rows * self.across

    def run(self, rows: int) -> None:
        """Unpack the first ``rows`` rows."""
        launch(self.kernel, self.blocks(rows), start=0, **self.arguments, **self.options)

    def bound(self) -> Bound:
        """The same pass for many starts; each takes its blocks and its first row."""
        return Bound(self.kernel, ("start",), self.arguments, **self.options)


def _check_sizes(**parts: tuple[Tensor | None, int]) -> None:
    """Refuse tensors that hold another number of values than the kernel will read or write."""
    for name, (tensor, size) in parts.items():
        if tensor is None or tensor.numel() != size or not tensor.is_contiguous():
            raise ValueError(f"{name} must hold {size} values in one run, not "
                             f"{'none' if tensor is None else tuple(tensor.shape)}")


def _check_form(form: str, block_scales: Tensor | None, levels: Tensor | None, rows: int, width: int) -> None:
    """Refuse a name that does not fit the tensors, and a bank without whole tiles of block scales."""
    if form not in (*SCALED_CODES, "int8", "w4a8"):
        raise ValueError(f"no pass unpacks {form!r} weights")
    if (block_scales is not None, levels is not None) != (form != "int8", form == "w4a8"):
        raise ValueError(f"{form} weights {'have no' if form == 'int8' else 'need'} block scales and "
                         f"{'need' if form == 'w4a8' else 'have no'} level tables")
    if form in BYTE_ORDERS and (width % TILE_COLUMNS or (BYTE_ORDERS[form][1] == "tiled" and rows % TILE_ROWS)):
        raise ValueError(f"{form} weights come in whole tiles of {TILE_ROWS} rows and {TILE_COLUMNS} columns, not "
                         f"{rows} x {width}")


# Each of the next three takes ``rows``, the rows of the packed weights. The output may hold fewer:
# then a pass is started several times, each time at another row.
def _widening(form: str, weights: Tensor, block_scales: Tensor | None, out: Tensor, levels: Tensor | None,
              rows: int) -> Pass:
    _check_form(form, block_scales, levels, rows, out.shape[-1])
    if out.dtype not in {"w4a8": (torch.int8,), "int8": (torch.int8, torch.bfloat16)}.get(form, (torch.bfloat16,)):
        raise ValueError(f"{form} weights cannot be written as {out.dtype}")
    width = out.shape[-1]
    if width % WIDE_TILE:
        raise ValueError(f"{width} columns are not a multiple of {WIDE_TILE}")
    cells = rows * width
    _check_sizes(out=(out, out.numel()), weights=(weights, cells if form == "int8" else cells // 2))
    if form != "int8":
        _check_sizes(block_scales=(block_scales, cells // SCALE_GROUP))
    tables = 1 if levels is None else max(levels.numel() // LEVELS, 1)
    if levels is not None:
        _check_sizes(levels=(levels, tables * LEVELS))
    if rows % tables or rows // tables % ROW_TILE:
        raise ValueError(f"{rows} output rows cannot share {tables} level tables in tiles of {ROW_TILE}")
    key, weights, block_scales = for_kernel(form, weights, block_scales)
    return Pass(_widen_kernel(key), {
        "weights": weights, "block_scales": weights if block_scales is None else block_scales,
        "levels": weights if levels is None else levels, "wide": out, "WIDTH": width,
        "LEVEL_ROWS": max(rows // tables, 1), "BN": ROW_TILE, "BK": WIDE_TILE}, {"num_warps": 4}, ROW_TILE,
        width // WIDE_TILE)


def _turning_back(weights: Tensor, out: Tensor, table: str, rows: int) -> Pass:
    width = out.shape[-1]
    number = _turning(width, table)
    _check_sizes(out=(out, out.numel()), weights=(weights, rows * width))
    return Pass(_kernels().turn_back, {"weights": weights, "wide": out, "WIDTH": width, "TURN": number,
                                       "BN": ROW_TILE}, {"num_warps": 8}, ROW_TILE, width // TURN_GROUP)


def _rounding(form: str, packed: Tensor, block_scales: Tensor | None, factor: Tensor, out: Tensor, out_scale: Tensor,
              rows: int) -> Pass:
    width = out.shape[-1]
    _check_form(form, block_scales, None, rows, width)
    if width % SCALE_GROUP:
        raise ValueError(f"{width} columns are not a multiple of {SCALE_GROUP}")
    tile, cells = 32 if width <= NARROW_ROW else 8, rows * width
    _check_sizes(packed=(packed, cells // 2), block_scales=(block_scales, cells // SCALE_GROUP),
                 factor=(factor, rows), out=(out, out.numel()), out_scale=(out_scale, rows))
    key, packed, block_scales = for_kernel(form, packed, block_scales)
    return Pass(_round_kernel(key), {"packed": packed, "block_scales": block_scales, "factor": factor, "whole": out,
                                     "row_scale": out_scale, "WIDTH": width, "BN": tile}, {"num_warps": 4}, tile)


def opening(form: str, weights: Tensor, block_scales: Tensor | None, levels: Tensor | None, turn: str, scale: Tensor,
            out: Tensor, out_scale: Tensor) -> Pass:
    """The pass that writes packed weights of any form as the type of ``out``.

    ``scale`` are the output scales of the packed weights.

    BF16 comes out without the turn, so whoever asks for it must use the scales times ``TURN_FACTOR``
    where there was one. INT8 stays as it is, turned or not, and codes with level tables become it.
    4-bit weights without level tables are rounded to INT8. Their new scales, times ``scale``, go to ``out_scale``.
    """
    rows = weights.shape[:-1].numel()
    if out.dtype == torch.int8 and form in SCALED_CODES:
        return _rounding(form, weights, block_scales, scale, out, out_scale, rows)
    if out.dtype == torch.bfloat16 and turn != "none" and levels is None:
        return _turning_back(weights, out, turn, rows)
    return _widening(form, weights, block_scales, out, levels, rows)


def widen(form: str, weights: Tensor, block_scales: Tensor | None, out: Tensor, levels: Tensor | None = None) -> Tensor:
    """Write weights ``[..., N, K]`` into ``out``: 4-bit codes with block scales into BF16, INT8 as it is into BF16 or
    INT8, codes with level tables ``[tables, 16]`` into INT8. The tables share the output rows evenly."""
    rows = out.shape[:-1].numel()
    _widening(form, weights, block_scales, out, levels, rows).run(rows)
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
    rows = out.shape[:-1].numel()
    _turning_back(weights, out, table, rows).run(rows)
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


def round_fp4(form: str, packed: Tensor, block_scales: Tensor, scale: Tensor, out: Tensor, out_scale: Tensor) -> None:
    """Round 4-bit weights to INT8 with one scale per output row, as the INT8 experts need.

    The output scales that the 4-bit weights have already, ``scale``, go into the new ones.
    """
    rows = out.shape[:-1].numel()
    _rounding(form, packed, block_scales, scale, out, out_scale, rows).run(rows)
