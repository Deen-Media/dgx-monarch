"""Experts in BF16: gate, up and the clamped activation in one kernel, then down, then the sum.

A piece is a fixed number of whole routing heads (``expert_layout.py``). Weights
come in three forms, all with BF16 inputs and FP32 sums:

* ``BF16``: as they are, or written by the separate pass in ``unpack.py``.
* ``FP4``: 4-bit codes with FP8 block scales, widened inside the kernel. The
  widened values are exact, so the bytes equal those of the separate pass.
* ``INT8`` from a turned file. Its weights are widened inside the kernel, which
  is exact, and the turn is moved to the inputs: x times (W H) transposed equals
  (x H) times W transposed. Gate and up get inputs turned once per token; the
  middle result is turned in the kernel's last lines.

Why the turn moves to the inputs: a block would have to turn its own weights
again for every row tile. That is 32 multiplications per weight against the 128
of a 128 row tile, a quarter more work. Turning a row of the middle result costs
32 for each of its 2,048 values, 2 percent of that row's work.

The row tiles at an expert's end are not full. The kernels load past the end,
where the next expert's rows or spare rows lie, and do not store those results.
That saves a mask on every load. Row buffers therefore hold ``spare_rows`` more.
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
from .expert_layout import ExpertShape, RowPlan, Tile, TileTable
from .plain import ClampedGate
from .triton_parts import BF16, FP4, FUSE_ROUNDING, INT8, launch, parts

SUM_TILE = 16


@functools.lru_cache(maxsize=1)
def kernels() -> Any:
    """The three Triton kernels ``gate_up``, ``down`` and ``add_up``."""
    import triton
    import triton.language as tl

    shared = parts()
    weight_tile, turn_tile, clamped_gate = shared.weight_tile, shared.turn_tile, shared.clamped_gate

    @triton.jit
    def gate_up(rows_in, weights, block_scales, out_scale, middle, tile_expert, tile_first, tile_count,
                slope, limit, WIDTH: tl.constexpr, HIDDEN: tl.constexpr, FORM: tl.constexpr, TURN: tl.constexpr,
                BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
        block = tl.program_id(0)
        column_tiles = HIDDEN // BN
        tile = block // column_tiles
        count = tl.load(tile_count + tile)
        if count == 0:
            return
        first_row = tl.load(tile_expert + tile).to(tl.int64) * (2 * HIDDEN)
        column = (block % column_tiles) * BN + tl.arange(0, BN)
        gate_row = first_row + column
        up_row = gate_row + HIDDEN
        line = tl.arange(0, BM)
        row = tl.load(tile_first + tile) + line
        source = rows_in + row[:, None] * WIDTH + tl.arange(0, BK)[None, :]
        gate = tl.zeros((BM, BN), dtype=tl.float32)
        up = tl.zeros((BM, BN), dtype=tl.float32)
        for k in range(0, WIDTH, BK):
            data = tl.load(source + k)
            gate += tl.dot(data, tl.trans(weight_tile(weights, block_scales, gate_row, k, WIDTH, FORM, BN, BK)))
            up += tl.dot(data, tl.trans(weight_tile(weights, block_scales, up_row, k, WIDTH, FORM, BN, BK)))
        gate = gate * tl.load(out_scale + gate_row)[None, :]
        up = up * tl.load(out_scale + up_row)[None, :]
        result = clamped_gate(gate, up, slope, limit)
        if TURN:
            result = turn_tile(result, BM) * 0.0625
        tl.store(middle + row[:, None] * HIDDEN + column[None, :], result.to(tl.bfloat16),
                 mask=(line < count)[:, None])

    @triton.jit
    def down(middle, weights, block_scales, out_scale, rows_out, tile_expert, tile_first, tile_count,
             WIDTH: tl.constexpr, HIDDEN: tl.constexpr, FORM: tl.constexpr,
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
        source = middle + row[:, None] * HIDDEN + tl.arange(0, BK)[None, :]
        total = tl.zeros((BM, BN), dtype=tl.float32)
        for k in range(0, HIDDEN, BK):
            tile_w = weight_tile(weights, block_scales, weight_row, k, HIDDEN, FORM, BN, BK)
            total += tl.dot(tl.load(source + k), tl.trans(tile_w))
        total = total * tl.load(out_scale + weight_row)[None, :]
        tl.store(rows_out + row[:, None] * WIDTH + column[None, :], total.to(tl.bfloat16),
                 mask=(line < count)[:, None])

    @triton.jit
    def add_up(rows_out, position, share, result, inputs, WIDTH: tl.constexpr, CHOSEN: tl.constexpr,
               BT: tl.constexpr):
        number = tl.program_id(0) * BT + tl.arange(0, BT)
        inside = number < inputs
        number = number.to(tl.int64)
        column = tl.arange(0, WIDTH)[None, :]
        total = tl.zeros((BT, WIDTH), dtype=tl.float32)
        for rank in range(0, CHOSEN):
            row = tl.load(position + number * CHOSEN + rank, mask=inside, other=0)
            part = tl.load(share + number * CHOSEN + rank, mask=inside, other=0.0)
            value = tl.load(rows_out + row[:, None] * WIDTH + column, mask=inside[:, None], other=0.0)
            total += part[:, None] * value.to(tl.float32)
        tl.store(result + number[:, None] * WIDTH + column, total, mask=inside[:, None])

    return SimpleNamespace(gate_up=gate_up, down=down, add_up=add_up)


@dataclass(frozen=True)
class Weights:
    """The experts of one piece, in one of the three forms.

    ``gate_up [E, 2 * hidden, width]`` has the gate rows first and ``down`` is
    ``[E, width, hidden]``; 4-bit tensors have half as many bytes in the last
    axis and a block scale for every 16 values. The FP32 output scales have one
    entry per weight row.
    """

    form: int
    gate_up: Tensor
    gate_up_scale: Tensor
    down: Tensor
    down_scale: Tensor
    gate_up_blocks: Tensor | None = None
    down_blocks: Tensor | None = None
    turned: bool = False

    def __post_init__(self) -> None:
        if self.form not in (BF16, INT8, FP4):
            raise ValueError(f"unknown weight form {self.form}")
        if (self.form == FP4) != (self.gate_up_blocks is not None and self.down_blocks is not None):
            raise ValueError("4-bit weights, and only those, need block scales")
        if self.turned and self.form != INT8:
            raise ValueError("only INT8 weights may stay turned")


@dataclass
class PieceBuffers:
    """The working memory of one piece, allocated once and used for every piece."""

    gathered: Tensor
    middle: Tensor
    results: Tensor

    @classmethod
    def allocate(cls, shape: ExpertShape, rows: int, spare_rows: int, device: torch.device | str) -> PieceBuffers:
        """Buffers for ``rows`` routed rows plus the spare rows that unmasked loads may touch."""
        size = rows + spare_rows
        return cls(*(torch.empty(size, width, dtype=torch.bfloat16, device=device)
                     for width in (shape.width, shape.hidden, shape.width)))

    @staticmethod
    def planned_bytes(shape: ExpertShape, rows: int, spare_rows: int) -> int:
        """Bytes that ``allocate`` will take."""
        return (rows + spare_rows) * 2 * (2 * shape.width + shape.hidden)


def run_gate_up(buffers: PieceBuffers, table: TileTable, weights: Weights, tile: Tile, shape: ExpertShape,
                setting: ClampedGate) -> None:
    """gathered -> middle."""
    tile.check(2, True, shape.width, shape.hidden)
    if weights.turned and tile.cols != 256:
        raise ValueError("turned weights need 256 columns in the gate and up tile")
    blocks = table.expert.numel() * (shape.hidden // tile.cols)
    launch(kernels().gate_up, blocks, buffers.gathered, weights.gate_up,
           weights.gate_up if weights.gate_up_blocks is None else weights.gate_up_blocks, weights.gate_up_scale,
           buffers.middle, table.expert, table.first, table.count, setting.slope, setting.limit,
           WIDTH=shape.width, HIDDEN=shape.hidden, FORM=weights.form, TURN=weights.turned,
           BM=tile.rows, BN=tile.cols, BK=tile.inner, num_warps=tile.warps, num_stages=tile.stages)


def run_down(buffers: PieceBuffers, table: TileTable, weights: Weights, tile: Tile, shape: ExpertShape) -> None:
    """middle -> results."""
    tile.check(2, False, shape.hidden, shape.width)
    blocks = table.expert.numel() * (shape.width // tile.cols)
    launch(kernels().down, blocks, buffers.middle, weights.down,
           weights.down if weights.down_blocks is None else weights.down_blocks, weights.down_scale,
           buffers.results, table.expert, table.first, table.count,
           WIDTH=shape.width, HIDDEN=shape.hidden, FORM=weights.form,
           BM=tile.rows, BN=tile.cols, BK=tile.inner, num_warps=tile.warps, num_stages=tile.stages)


def run_add_up(results: Tensor, plan: RowPlan, share: Tensor, out: Tensor) -> None:
    """Weigh a token's results and add them in FP32 in rank order into ``out [heads, tokens, width]``."""
    inputs, chosen = plan.position.shape
    launch(kernels().add_up, -(-inputs // SUM_TILE), results, plan.position, share, out, inputs,
           WIDTH=out.shape[-1], CHOSEN=chosen, BT=SUM_TILE, num_warps=8)


def gather(inputs: Tensor, plan: RowPlan, out: Tensor) -> None:
    """Copy each routed row's input into ``out``, sorted by expert."""
    rows = plan.source.numel()
    torch.index_select(inputs.reshape(-1, inputs.shape[-1]), 0, plan.source, out=out[:rows])


def run_piece(inputs: Tensor, choice: Tensor, share: Tensor, weights: Weights, buffers: PieceBuffers, out: Tensor,
              gate_up_tile: Tile = layout.GATE_UP_BF16[0], down_tile: Tile = layout.DOWN_BF16[0],
              shape: ExpertShape = ExpertShape(), setting: ClampedGate = ClampedGate(),
              after: Callable[[str], None] = lambda stage: None) -> None:
    """One piece: ``inputs [heads, tokens, width]`` BF16 in, ``out`` of the same shape in FP32.

    ``choice`` holds the chosen experts ``[heads, tokens, chosen]`` and
    ``share`` their FP32 weights. Turned weights need turned inputs. The call
    never waits for the GPU. ``after`` is called with the name of each stage once its
    work has been queued, so that a caller can time the stages.
    """
    plan = layout.order_rows(choice, shape.experts_per_head)
    after("sort")
    rows, experts = plan.source.numel(), plan.offsets.numel() - 1
    if buffers.gathered.shape[0] < rows + max(gate_up_tile.rows, down_tile.rows):
        raise ValueError("the piece buffers are too small for these rows and their spare rows")
    gather(inputs, plan, buffers.gathered)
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
    name="experts-bf16",
    part="experts",
    shapes="rows sorted by expert; 512 in, 2 x 2048 gate and up, 512 out; any load, empty experts included",
    formats=("bf16", "fp4 with fp8 block scales", "turned int8"),
    arithmetic="BF16 products, FP32 sums, clamped gate in FP32, middle and results in BF16, token sums in FP32",
    twin="plain.piece_plain",
    row_multiple=0,
    settings={"gate_up_tile": layout.GATE_UP_BF16[0].label(), "down_tile": layout.DOWN_BF16[0].label(),
              "sum_tile": SUM_TILE, "heads_per_piece": 1, "chosen": 8,
              "enable_fp_fusion": FUSE_ROUNDING},
)
