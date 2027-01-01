"""Kernels that compute wrong numbers on purpose, for A11 only. The engine never runs them.

Each is a kernel of ``experts_bf16.py`` with one thing taken away, so that the
time it saves can be seen:

* ``down_wrapped`` reads the middle result of other rows, from a few MiB that the chip's
  cache can keep, and writes its results where ``down`` does.
* ``gate_up_summed`` has the loop of ``gate_up``, but in place of everything after it
  each block stores one sum. The sum keeps the compiler from leaving the loop out.
"""
from __future__ import annotations

import functools
from types import SimpleNamespace
from typing import Any

import torch
from torch import Tensor

from dgx_monarch.engine.kernels.expert_layout import ExpertShape, Tile, TileTable
from dgx_monarch.engine.kernels.experts_bf16 import PieceBuffers, Weights
from dgx_monarch.engine.kernels.triton_parts import launch, parts


@functools.lru_cache(maxsize=1)
def kernels() -> Any:
    """The Triton kernels ``down_wrapped`` and ``gate_up_summed``, for BF16 weights."""
    import triton
    import triton.language as tl

    weight_tile = parts().tiles["bf16"]  # of its three tensors it reads only the first

    @triton.jit
    def down_wrapped(middle, weights, out_scale, rows_out, tile_expert, tile_first, tile_middle, tile_count,
                     WIDTH: tl.constexpr, HIDDEN: tl.constexpr,
                     BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
        block = tl.program_id(0)
        column_tiles = WIDTH // BN
        tile = block // column_tiles
        count = tl.load(tile_count + tile)
        if count == 0:
            return
        column = (block % column_tiles) * BN + tl.arange(0, BN)
        weight_row = tl.load(tile_expert + tile).to(tl.int64) * WIDTH + column
        line = tl.arange(0, BM)
        row = tl.load(tile_first + tile) + line
        wrapped = tl.load(tile_middle + tile) + line
        source = middle + wrapped[:, None] * HIDDEN + tl.arange(0, BK)[None, :]
        total = tl.zeros((BM, BN), dtype=tl.float32)
        for k in range(0, HIDDEN, BK):
            data = weight_tile(weights, weights, weights, weight_row, k, HIDDEN, BN, BK)
            total += tl.dot(tl.load(source + k), tl.trans(data))
        total = total * tl.load(out_scale + weight_row)[None, :]
        tl.store(rows_out + row[:, None] * WIDTH + column[None, :], total.to(tl.bfloat16),
                 mask=(line < count)[:, None])

    @triton.jit
    def gate_up_summed(rows_in, weights, sums, tile_expert, tile_first, tile_count,
                       WIDTH: tl.constexpr, HIDDEN: tl.constexpr,
                       BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
        block = tl.program_id(0)
        column_tiles = HIDDEN // BN
        tile = block // column_tiles
        count = tl.load(tile_count + tile)
        if count == 0:
            return
        first_row = tl.load(tile_expert + tile).to(tl.int64) * (2 * HIDDEN)
        gate_row = first_row + (block % column_tiles) * BN + tl.arange(0, BN)
        up_row = gate_row + HIDDEN
        row = tl.load(tile_first + tile) + tl.arange(0, BM)
        source = rows_in + row[:, None] * WIDTH + tl.arange(0, BK)[None, :]
        gate = tl.zeros((BM, BN), dtype=tl.float32)
        up = tl.zeros((BM, BN), dtype=tl.float32)
        for k in range(0, WIDTH, BK):
            data = tl.load(source + k)
            gate += tl.dot(data, tl.trans(weight_tile(weights, weights, weights, gate_row, k, WIDTH, BN, BK)))
            up += tl.dot(data, tl.trans(weight_tile(weights, weights, weights, up_row, k, WIDTH, BN, BK)))
        tl.store(sums + block, tl.sum(tl.sum(gate + up, axis=1), axis=0))

    return SimpleNamespace(down_wrapped=down_wrapped, gate_up_summed=gate_up_summed)


def _only_bf16(weights: Weights) -> None:
    if weights.form != "bf16":
        raise ValueError("the probes read BF16 weights only")


def wrapped_rows(first: Tensor, kept_rows: int, tile_rows: int) -> Tensor:
    """First middle row for each tile, so that no tile reads at or past row ``kept_rows``."""
    if kept_rows <= tile_rows:
        raise ValueError(f"{kept_rows} rows leave no room for a tile of {tile_rows}")
    return first % (kept_rows - tile_rows)


def run_down_wrapped(buffers: PieceBuffers, table: TileTable, weights: Weights, tile: Tile, shape: ExpertShape,
                     kept_rows: int) -> None:
    """The work of ``run_down`` on the first ``kept_rows`` rows of the middle result, again and again."""
    _only_bf16(weights)
    tile.check(2, False, shape.hidden, shape.width)
    launch(kernels().down_wrapped, table.expert.numel() * (shape.width // tile.cols), buffers.middle, weights.down,
           weights.down_scale, buffers.results, table.expert, table.first,
           wrapped_rows(table.first, kept_rows, tile.rows), table.count, WIDTH=shape.width, HIDDEN=shape.hidden,
           BM=tile.rows, BN=tile.cols, BK=tile.inner, num_warps=tile.warps, num_stages=tile.stages)


def run_gate_up_summed(rows: Tensor, table: TileTable, weights: Weights, tile: Tile, shape: ExpertShape,
                       sums: Tensor) -> None:
    """The loop of ``run_gate_up`` and one FP32 number for each block in ``sums``."""
    _only_bf16(weights)
    tile.check(2, True, shape.width, shape.hidden)
    blocks = table.expert.numel() * (shape.hidden // tile.cols)
    if sums.numel() < blocks or sums.dtype != torch.float32:
        raise ValueError(f"the sums need {blocks} places in FP32")
    launch(kernels().gate_up_summed, blocks, rows, weights.gate_up, sums, table.expert, table.first, table.count,
           WIDTH=shape.width, HIDDEN=shape.hidden, BM=tile.rows, BN=tile.cols, BK=tile.inner,
           num_warps=tile.warps, num_stages=tile.stages)
