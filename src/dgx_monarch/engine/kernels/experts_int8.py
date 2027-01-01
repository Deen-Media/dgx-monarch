"""Experts in INT8: whole-number products with the gate fused, and the middle result in INT8.

The shape of the work is that of ``experts_bf16.py``: same row order, same tile
table, same final sum. What differs:

* Inputs become INT8 once per token, before the rows are gathered, with one
  FP32 scale per token.
* The products are exact in INT32. Scales are applied afterwards in FP32.
* The middle result goes back to INT8 in the kernel's last lines. A block sees
  only its own hidden columns, so the scale is per row and per block of columns,
  not per row. That is finer than one scale per row, and it lets the kernel stay
  a single pass. ``down`` applies each scale as it adds that step to the FP32 sum.
* The middle result takes 2,048 bytes and 8 to 32 scales a row, half of BF16.

With a turned weight file the inputs are turned before they are rounded, and
the middle result is turned in the kernel before it is rounded. The turn mixes
256 hidden values, so those tiles have 256 columns. A kernel that leaves the
turn out gives a wrong result without any error, so ``Int8Weights.turned`` has
no default.

Sizes of the sums: 512 x 127 x 127 is 8.3 million and a down step is smaller, so
INT32 cannot overflow, and every sum converts to FP32 exactly.
"""
from __future__ import annotations

import functools
from collections.abc import Callable
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

import torch
from torch import Tensor

from . import expert_layout as layout
from .card import KernelCard
from .expert_layout import ExpertShape, Tile, TileTable
from .experts_bf16 import SUM_TILE, run_add_up
from .plain import ClampedGate
from .triton_parts import FUSE_ROUNDING, launch, parts


@functools.lru_cache(maxsize=1)
def kernels() -> Any:
    """The Triton kernels ``to_int8``, ``gate_up`` and ``down``."""
    import triton
    import triton.language as tl

    shared = parts()
    dense_tile, turn_tile = shared.dense_tile, shared.turn_tile
    clamped_gate, round_rows = shared.clamped_gate, shared.round_rows

    @triton.jit
    def to_int8(values, whole, scale, rows, WIDTH: tl.constexpr, BT: tl.constexpr):
        row = tl.program_id(0) * BT + tl.arange(0, BT)
        inside = row < rows
        row = row.to(tl.int64)
        cell = row[:, None] * WIDTH + tl.arange(0, WIDTH)[None, :]
        tile, tile_scale = round_rows(tl.load(values + cell, mask=inside[:, None], other=0.0).to(tl.float32))
        tl.store(whole + cell, tile, mask=inside[:, None])
        tl.store(scale + row, tile_scale, mask=inside)

    @triton.jit
    def gate_up(rows_in, row_scale, weights, out_scale, middle, middle_scale, tile_expert, tile_first, tile_count,
                slope, limit, WIDTH: tl.constexpr, HIDDEN: tl.constexpr, TURN: tl.constexpr,
                BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
        block = tl.program_id(0)
        column_tiles = HIDDEN // BN
        tile = block // column_tiles
        count = tl.load(tile_count + tile)
        if count == 0:
            return
        part = block % column_tiles
        column = part * BN + tl.arange(0, BN)
        gate_row = tl.load(tile_expert + tile).to(tl.int64) * (2 * HIDDEN) + column
        up_row = gate_row + HIDDEN
        line = tl.arange(0, BM)
        inside = line < count
        row = tl.load(tile_first + tile) + line
        source = rows_in + row[:, None] * WIDTH + tl.arange(0, BK)[None, :]
        gate_sum = tl.zeros((BM, BN), dtype=tl.int32)
        up_sum = tl.zeros((BM, BN), dtype=tl.int32)
        for k in range(0, WIDTH, BK):
            data = tl.load(source + k)
            gate_sum += tl.dot(data, tl.trans(dense_tile(weights, gate_row, k, WIDTH, BK)))
            up_sum += tl.dot(data, tl.trans(dense_tile(weights, up_row, k, WIDTH, BK)))
        scale = tl.load(row_scale + row, mask=inside, other=0.0)[:, None]
        gate = gate_sum.to(tl.float32) * scale * tl.load(out_scale + gate_row)[None, :]
        up = up_sum.to(tl.float32) * scale * tl.load(out_scale + up_row)[None, :]
        result = clamped_gate(gate, up, slope, limit)
        if TURN:
            result = turn_tile(result, BM) * 0.0625
        whole, whole_scale = round_rows(result)
        tl.store(middle + row[:, None] * HIDDEN + column[None, :], whole, mask=inside[:, None])
        tl.store(middle_scale + row * column_tiles + part, whole_scale, mask=inside)

    @triton.jit
    def down(middle, middle_scale, weights, out_scale, rows_out, tile_expert, tile_first, tile_count,
             WIDTH: tl.constexpr, HIDDEN: tl.constexpr, CHUNK: tl.constexpr,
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
        inside = line < count
        row = tl.load(tile_first + tile) + line
        source = middle + row[:, None] * HIDDEN + tl.arange(0, BK)[None, :]
        total = tl.zeros((BM, BN), dtype=tl.float32)
        for k in range(0, HIDDEN, BK):
            step = tl.dot(tl.load(source + k), tl.trans(dense_tile(weights, weight_row, k, HIDDEN, BK)))
            scale = tl.load(middle_scale + row * (HIDDEN // CHUNK) + k // CHUNK, mask=inside, other=0.0)
            total += step.to(tl.float32) * scale[:, None]
        total = total * tl.load(out_scale + weight_row)[None, :]
        tl.store(rows_out + row[:, None] * WIDTH + column[None, :], total.to(tl.bfloat16), mask=inside[:, None])

    return SimpleNamespace(to_int8=to_int8, gate_up=gate_up, down=down)


@dataclass(frozen=True)
class Int8Weights:
    """The experts of one piece: INT8 ``gate_up [E, 2 * hidden, width]`` and ``down [E, width, hidden]``.

    The FP32 scales have one entry per weight row. ``turned`` says whether the
    weights are still multiplied by the Hadamard signs; the caller must know.
    """

    gate_up: Tensor
    gate_up_scale: Tensor
    down: Tensor
    down_scale: Tensor
    turned: bool


@dataclass
class Int8Buffers:
    """The working memory of one INT8 piece, allocated once and used for every piece."""

    inputs: Tensor
    input_scale: Tensor
    gathered: Tensor
    gathered_scale: Tensor
    middle: Tensor
    middle_scale: Tensor
    results: Tensor

    @classmethod
    def allocate(cls, shape: ExpertShape, tokens: int, heads: int, spare_rows: int, gate_cols: int,
                 device: torch.device | str) -> Int8Buffers:
        """Buffers for ``heads`` whole heads, with spare rows that unmasked loads may touch."""
        rows = shape.rows(tokens, heads) + spare_rows

        def empty(*size: int, dtype: torch.dtype = torch.int8) -> Tensor:
            return torch.empty(*size, dtype=dtype, device=device)

        return cls(inputs=empty(heads * tokens, shape.width), input_scale=empty(heads * tokens, dtype=torch.float32),
                   gathered=empty(rows, shape.width), gathered_scale=empty(rows, dtype=torch.float32),
                   middle=empty(rows, shape.hidden),
                   middle_scale=empty(rows, shape.hidden // gate_cols, dtype=torch.float32),
                   results=empty(rows, shape.width, dtype=torch.bfloat16))

    @staticmethod
    def planned_bytes(shape: ExpertShape, tokens: int, heads: int, spare_rows: int, gate_cols: int) -> int:
        """Bytes that ``allocate`` will take."""
        rows = shape.rows(tokens, heads) + spare_rows
        per_row = shape.width + 4 + shape.hidden + 4 * (shape.hidden // gate_cols) + 2 * shape.width
        return heads * tokens * (shape.width + 4) + rows * per_row


def run_to_int8(inputs: Tensor, buffers: Int8Buffers) -> None:
    """Round each token's input to INT8 with one scale per token."""
    flat = inputs.reshape(-1, inputs.shape[-1])
    launch(kernels().to_int8, -(-flat.shape[0] // 16), flat, buffers.inputs, buffers.input_scale, flat.shape[0],
           WIDTH=flat.shape[1], BT=16, num_warps=4)


def run_gate_up(buffers: Int8Buffers, table: TileTable, weights: Int8Weights, tile: Tile, shape: ExpertShape,
                setting: ClampedGate) -> None:
    """gathered -> middle."""
    tile.check(1, True, shape.width, shape.hidden)
    if weights.turned and tile.cols != 256:
        raise ValueError("turned weights need 256 columns in the gate and up tile")
    launch(kernels().gate_up, table.expert.numel() * (shape.hidden // tile.cols), buffers.gathered,
           buffers.gathered_scale, weights.gate_up, weights.gate_up_scale, buffers.middle, buffers.middle_scale,
           table.expert, table.first, table.count, setting.slope, setting.limit,
           WIDTH=shape.width, HIDDEN=shape.hidden, TURN=weights.turned,
           BM=tile.rows, BN=tile.cols, BK=tile.inner, num_warps=tile.warps, num_stages=tile.stages)


def run_down(buffers: Int8Buffers, table: TileTable, weights: Int8Weights, tile: Tile, shape: ExpertShape) -> None:
    """middle -> results."""
    tile.check(1, False, shape.hidden, shape.width)
    chunk = shape.hidden // buffers.middle_scale.shape[1]
    if chunk % tile.inner:
        raise ValueError(f"a step of {tile.inner} crosses the scale blocks of {chunk} hidden values")
    launch(kernels().down, table.expert.numel() * (shape.width // tile.cols), buffers.middle, buffers.middle_scale,
           weights.down, weights.down_scale, buffers.results, table.expert, table.first, table.count,
           WIDTH=shape.width, HIDDEN=shape.hidden, CHUNK=chunk,
           BM=tile.rows, BN=tile.cols, BK=tile.inner, num_warps=tile.warps, num_stages=tile.stages)


def run_piece(inputs: Tensor, choice: Tensor, share: Tensor, weights: Int8Weights, buffers: Int8Buffers, out: Tensor,
              gate_up_tile: Tile = layout.GATE_UP_INT8[0], down_tile: Tile = layout.DOWN_INT8[0],
              shape: ExpertShape = ExpertShape(), setting: ClampedGate = ClampedGate(),
              after: Callable[[str], None] = lambda stage: None) -> None:
    """One piece: ``inputs [heads, tokens, width]`` BF16 in, ``out`` of the same shape in FP32.

    Turned weights need inputs that ``unpack.turn_inputs`` has turned. The call
    never waits for the GPU. ``after`` is called with the name of each stage once its
    work has been queued, so that a caller can time the stages.
    """
    if buffers.middle_scale.shape[1] != shape.hidden // gate_up_tile.cols:
        raise ValueError("the buffers were made for another gate and up tile")
    plan = layout.order_rows(choice, shape.experts_per_head)
    after("sort")
    rows, experts = plan.source.numel(), plan.offsets.numel() - 1
    if buffers.gathered.shape[0] < rows + max(gate_up_tile.rows, down_tile.rows):
        raise ValueError("the piece buffers are too small for these rows and their spare rows")
    run_to_int8(inputs, buffers)
    after("to_int8")
    torch.index_select(buffers.inputs, 0, plan.source, out=buffers.gathered[:rows])
    torch.index_select(buffers.input_scale, 0, plan.source, out=buffers.gathered_scale[:rows])
    after("gather")
    table = layout.tile_table(plan.offsets, gate_up_tile.rows, layout.tile_bound(rows, experts, gate_up_tile.rows))
    run_gate_up(buffers, table, weights, gate_up_tile, shape, setting)
    after("gate_up")
    if down_tile.rows != gate_up_tile.rows:
        table = layout.tile_table(plan.offsets, down_tile.rows, layout.tile_bound(rows, experts, down_tile.rows))
    run_down(buffers, table, weights, down_tile, shape)
    after("down")
    run_add_up(buffers.results, plan, share, out)
    after("add_up")


CARD = KernelCard(
    name="experts-int8",
    part="experts",
    shapes="rows sorted by expert; 512 in, 2 x 2048 gate and up, 512 out; any load, empty experts included",
    formats=("int8 with one scale per output row", "turned int8"),
    arithmetic="INT8 products, INT32 sums, clamped gate in FP32, middle in INT8 with a scale per row and column "
               "block, results in BF16, token sums in FP32",
    twin="plain.expert_int8_plain",
    row_multiple=0,
    settings={"gate_up_tile": layout.GATE_UP_INT8[0].label(), "down_tile": layout.DOWN_INT8[0].label(),
              "sum_tile": SUM_TILE, "heads_per_piece": 1, "chosen": 8,
              "enable_fp_fusion": FUSE_ROUNDING},
)
