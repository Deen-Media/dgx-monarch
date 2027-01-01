"""Experts in INT8: whole-number products with the gate fused, and the middle result in INT8.

The shape of the work is that of ``experts_bf16.py``: same row order, same tile
table, same final sum. What differs:

* Inputs become INT8 once per token, with one FP32 scale per token. Gate and up
  then read the rounded rows and their scales by row number.
* The products are exact in INT32. Scales are applied afterwards in FP32.
* The middle result goes back to INT8 in the kernel's last lines. A block sees
  only its own hidden columns, so the scale is per row and per block of columns,
  not per row. That is finer than one scale per row, and it lets the kernel stay
  a single pass. ``down`` applies each scale as it adds that step to the FP32 sum,
  so the columns of the gate and up tile and the step of the down tile both decide
  how a result is rounded. Tiles that differ there give other bytes.
* The middle result takes 2,048 bytes and 8 to 32 scales a row, half of BF16.

With a turned weight file the inputs are turned before they are rounded, and
the middle result is turned in the kernel before it is rounded. The turn mixes
256 hidden values, so those tiles have 256 columns. A kernel that leaves the
turn out, or uses the other sign table, gives a wrong result without any error,
so ``Int8Weights.turn`` has no default.

Weights with a level table (``w4a8``) become the whole numbers of such a file
inside the kernel, rounded once as the format asks, and go straight into the
product.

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

from ..weights.buffers import refuse_pinned
from . import expert_layout as layout
from .card import KernelCard
from .expert_groups import GroupedWeights
from .expert_layout import ExpertShape, RowPlan, Tile, TileTable
from .experts_bf16 import (
    NUMBER_BYTES,
    SUM_TILE,
    check_piece,
    check_room,
    check_turn,
    given,
    number_rows,
    run_add_up,
)
from .packing import FILE_TURN, TURNS
from .plain import ClampedGate
from .triton_parts import FUSE_ROUNDING, launch, parts


@functools.cache
def kernels(form: str) -> Any:
    """The Triton kernels ``gate_up`` and ``down`` for one weight form, and ``to_int8``, the same for all."""
    import triton
    import triton.language as tl

    shared = parts()
    weight_tile, turn_tile = shared.tiles[form], shared.turn_tile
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
    def gate_up_tile(rows_in, row_scale, numbers, weights, block_scales, levels, out_scale, middle, middle_scale,
                     expert, held, part, first, count, slope, limit,
                     WIDTH: tl.constexpr, HIDDEN: tl.constexpr, TURN: tl.constexpr,
                     BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
        # ``held`` is the expert's place among the weights at hand; its output scales lie at its own number.
        column = part * BN + tl.arange(0, BN)
        gate_levels = levels + held * 32
        up_levels = gate_levels + 16
        gate_row = held * (2 * HIDDEN) + column
        up_row = gate_row + HIDDEN
        line = tl.arange(0, BM)
        inside = line < count
        row = first + line
        if numbers is None:
            place = row
        else:
            place = tl.load(numbers + row)
        source = rows_in + place[:, None] * WIDTH + tl.arange(0, BK)[None, :]
        gate_sum = tl.zeros((BM, BN), dtype=tl.int32)
        up_sum = tl.zeros((BM, BN), dtype=tl.int32)
        for k in range(0, WIDTH, BK):
            data = tl.load(source + k)
            tile_w = weight_tile(weights, block_scales, gate_levels, gate_row, k, WIDTH, BN, BK)
            gate_sum += tl.dot(data, tl.trans(tile_w))
            tile_w = weight_tile(weights, block_scales, up_levels, up_row, k, WIDTH, BN, BK)
            up_sum += tl.dot(data, tl.trans(tile_w))
        scale = tl.load(row_scale + place, mask=inside, other=0.0)[:, None]
        scale_row = expert * (2 * HIDDEN) + column
        gate = gate_sum.to(tl.float32) * scale * tl.load(out_scale + scale_row)[None, :]
        up = up_sum.to(tl.float32) * scale * tl.load(out_scale + scale_row + HIDDEN)[None, :]
        result = clamped_gate(gate, up, slope, limit)
        if TURN != 0:
            result = turn_tile(result, TURN, BM) * 0.0625
        whole, whole_scale = round_rows(result)
        tl.store(middle + row[:, None] * HIDDEN + column[None, :], whole, mask=inside[:, None])
        tl.store(middle_scale + row * (HIDDEN // BN) + part, whole_scale, mask=inside)

    @triton.jit
    def gate_up(rows_in, row_scale, numbers, weights, block_scales, levels, out_scale, middle, middle_scale,
                tile_expert, tile_first, tile_count, slope, limit,
                WIDTH: tl.constexpr, HIDDEN: tl.constexpr, TURN: tl.constexpr,
                BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
        block = tl.program_id(0)
        column_tiles = HIDDEN // BN
        tile = block // column_tiles
        count = tl.load(tile_count + tile)
        if count == 0:
            return
        expert = tl.load(tile_expert + tile).to(tl.int64)
        gate_up_tile(rows_in, row_scale, numbers, weights, block_scales, levels, out_scale, middle, middle_scale,
                     expert, expert, block % column_tiles, tl.load(tile_first + tile), count, slope, limit, WIDTH,
                     HIDDEN, TURN, BM, BN, BK)

    @triton.jit(do_not_specialize=("group_first", "group_end"))
    def gate_up_walk(rows_in, row_scale, numbers, weights, out_scale, middle, middle_scale, tile_expert, tile_first,
                     tile_count, tile_start, group_first, group_end, slope, limit,
                     WIDTH: tl.constexpr, HIDDEN: tl.constexpr, TURN: tl.constexpr,
                     BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
        column_tiles = HIDDEN // BN
        start = tl.load(tile_start + group_first)
        work = ((tl.load(tile_start + group_end) - start) * column_tiles).to(tl.int32)
        for number in range(tl.program_id(0), work, tl.num_programs(0)):
            tile = start + number // column_tiles
            expert = tl.load(tile_expert + tile).to(tl.int64)
            gate_up_tile(rows_in, row_scale, numbers, weights, weights, weights, out_scale, middle, middle_scale,
                         expert, expert - group_first, number % column_tiles, tl.load(tile_first + tile),
                         tl.load(tile_count + tile), slope, limit, WIDTH, HIDDEN, TURN, BM, BN, BK)

    @triton.jit
    def down_tile(middle, middle_scale, weights, block_scales, levels, out_scale, rows_out, expert, held, part, first,
                  count, WIDTH: tl.constexpr, HIDDEN: tl.constexpr, CHUNK: tl.constexpr,
                  BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
        column = part * BN + tl.arange(0, BN)
        own_levels = levels + held * 16
        weight_row = held * WIDTH + column
        line = tl.arange(0, BM)
        inside = line < count
        row = first + line
        source = middle + row[:, None] * HIDDEN + tl.arange(0, BK)[None, :]
        total = tl.zeros((BM, BN), dtype=tl.float32)
        for k in range(0, HIDDEN, BK):
            tile_w = weight_tile(weights, block_scales, own_levels, weight_row, k, HIDDEN, BN, BK)
            step = tl.dot(tl.load(source + k), tl.trans(tile_w))
            scale = tl.load(middle_scale + row * (HIDDEN // CHUNK) + k // CHUNK, mask=inside, other=0.0)
            total += step.to(tl.float32) * scale[:, None]
        total = total * tl.load(out_scale + expert * WIDTH + column)[None, :]
        tl.store(rows_out + row[:, None] * WIDTH + column[None, :], total.to(tl.bfloat16), mask=inside[:, None])

    @triton.jit
    def down(middle, middle_scale, weights, block_scales, levels, out_scale, rows_out,
             tile_expert, tile_first, tile_count, WIDTH: tl.constexpr, HIDDEN: tl.constexpr, CHUNK: tl.constexpr,
             BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
        block = tl.program_id(0)
        column_tiles = WIDTH // BN
        tile = block // column_tiles
        count = tl.load(tile_count + tile)
        if count == 0:
            return
        expert = tl.load(tile_expert + tile).to(tl.int64)
        down_tile(middle, middle_scale, weights, block_scales, levels, out_scale, rows_out, expert, expert,
                  block % column_tiles, tl.load(tile_first + tile), count, WIDTH, HIDDEN, CHUNK, BM, BN, BK)

    @triton.jit(do_not_specialize=("group_first", "group_end"))
    def down_walk(middle, middle_scale, weights, out_scale, rows_out, tile_expert, tile_first, tile_count, tile_start,
                  group_first, group_end, WIDTH: tl.constexpr, HIDDEN: tl.constexpr, CHUNK: tl.constexpr,
                  BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
        column_tiles = WIDTH // BN
        start = tl.load(tile_start + group_first)
        work = ((tl.load(tile_start + group_end) - start) * column_tiles).to(tl.int32)
        for number in range(tl.program_id(0), work, tl.num_programs(0)):
            tile = start + number // column_tiles
            expert = tl.load(tile_expert + tile).to(tl.int64)
            down_tile(middle, middle_scale, weights, weights, weights, out_scale, rows_out, expert,
                      expert - group_first, number % column_tiles, tl.load(tile_first + tile),
                      tl.load(tile_count + tile), WIDTH, HIDDEN, CHUNK, BM, BN, BK)

    return SimpleNamespace(to_int8=to_int8, gate_up=gate_up, down=down, gate_up_walk=gate_up_walk,
                           down_walk=down_walk)


@dataclass(frozen=True)
class Int8Weights:
    """The experts of one piece: INT8 ``gate_up [E, 2 * hidden, width]`` and ``down [E, width, hidden]``.

    The FP32 scales have one entry per weight row. ``turn`` names the sign table
    the weights are still multiplied by, or ``none``; the caller must know. With
    block scales and level tables the weights are 4-bit codes, as in
    ``experts_bf16.Weights``.
    """

    gate_up: Tensor
    gate_up_scale: Tensor
    down: Tensor
    down_scale: Tensor
    turn: str
    gate_up_blocks: Tensor | None = None
    down_blocks: Tensor | None = None
    gate_up_levels: Tensor | None = None
    down_levels: Tensor | None = None

    def __post_init__(self) -> None:
        extra = (self.gate_up_blocks, self.down_blocks, self.gate_up_levels, self.down_levels)
        if len({part is None for part in extra}) != 1:
            raise ValueError("4-bit weights need block scales and level tables for gate and up and for down")
        check_turn(self.turn, self.form, self.gate_up, (self.gate_up_levels, self.down_levels))

    @property
    def form(self) -> str:
        """The name of the weights' tile function."""
        return "int8" if self.gate_up_levels is None else "w4a8"


@dataclass
class Int8Buffers:
    """The working memory of one INT8 piece, allocated once and used for every piece.

    ``inputs`` are the rounded rows, and ``numbers`` holds the input row of each sorted row.
    """

    inputs: Tensor
    input_scale: Tensor
    numbers: Tensor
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
                   numbers=empty(rows, dtype=torch.int64),
                   middle=empty(rows, shape.hidden),
                   middle_scale=empty(rows, shape.hidden // gate_cols, dtype=torch.float32),
                   results=empty(rows, shape.width, dtype=torch.bfloat16))

    @staticmethod
    def planned_bytes(shape: ExpertShape, tokens: int, heads: int, spare_rows: int, gate_cols: int) -> int:
        """Bytes that ``allocate`` will take."""
        rows = shape.rows(tokens, heads) + spare_rows
        per_row = NUMBER_BYTES + shape.hidden + 4 * (shape.hidden // gate_cols) + 2 * shape.width
        return heads * tokens * (shape.width + 4) + rows * per_row

    def rows_for(self, plan: RowPlan) -> tuple[Tensor, Tensor, Tensor | None]:
        """What gate and up read: rounded rows, their scales, and each sorted row's number (None: they are sorted)."""
        number_rows(plan, self.numbers)
        return self.inputs, self.input_scale, self.numbers


def run_to_int8(inputs: Tensor, buffers: Int8Buffers) -> None:
    """Round each token's input to INT8 with one scale per token."""
    flat = inputs.reshape(-1, inputs.shape[-1])
    launch(kernels("int8").to_int8, -(-flat.shape[0] // 16), flat, buffers.inputs, buffers.input_scale, flat.shape[0],
           WIDTH=flat.shape[1], BT=16, num_warps=4)


def run_gate_up(buffers: Int8Buffers, table: TileTable, weights: Int8Weights | GroupedWeights, tile: Tile,
                shape: ExpertShape, setting: ClampedGate, rows_in: Tensor, row_scale: Tensor,
                numbers: Tensor | None) -> None:
    """``rows_in`` and their scales -> middle. Without ``numbers`` both must lie sorted."""
    tile.check(1, True, shape.width, shape.hidden)
    if weights.turn != "none" and tile.cols != 256:
        raise ValueError("turned weights need 256 columns in the gate and up tile")
    if isinstance(weights, GroupedWeights):
        weights.run_gate_up(kernels("int8").gate_up_walk, tile, table, shape, {
            "rows_in": rows_in, "row_scale": row_scale, "numbers": numbers, "middle": buffers.middle,
            "middle_scale": buffers.middle_scale, "slope": setting.slope, "limit": setting.limit,
            "WIDTH": shape.width, "HIDDEN": shape.hidden, "TURN": TURNS[weights.turn]})
        return
    packed = weights.gate_up
    launch(kernels(weights.form).gate_up, table.expert.numel() * (shape.hidden // tile.cols), rows_in,
           row_scale, numbers, packed, given(weights.gate_up_blocks, packed),
           given(weights.gate_up_levels, packed), weights.gate_up_scale, buffers.middle, buffers.middle_scale,
           table.expert, table.first, table.count, setting.slope, setting.limit,
           WIDTH=shape.width, HIDDEN=shape.hidden, TURN=TURNS[weights.turn],
           BM=tile.rows, BN=tile.cols, BK=tile.inner, num_warps=tile.warps, num_stages=tile.stages)


def run_down(buffers: Int8Buffers, table: TileTable, weights: Int8Weights | GroupedWeights, tile: Tile,
             shape: ExpertShape) -> None:
    """middle -> results."""
    tile.check(1, False, shape.hidden, shape.width)
    chunk = shape.hidden // buffers.middle_scale.shape[1]
    if chunk % tile.inner:
        raise ValueError(f"a step of {tile.inner} crosses the scale blocks of {chunk} hidden values")
    if isinstance(weights, GroupedWeights):
        weights.run_down(kernels("int8").down_walk, tile, table, shape, {
            "middle": buffers.middle, "middle_scale": buffers.middle_scale, "rows_out": buffers.results,
            "WIDTH": shape.width, "HIDDEN": shape.hidden, "CHUNK": chunk})
        return
    packed = weights.down
    launch(kernels(weights.form).down, table.expert.numel() * (shape.width // tile.cols), buffers.middle,
           buffers.middle_scale, packed, given(weights.down_blocks, packed), given(weights.down_levels, packed),
           weights.down_scale, buffers.results, table.expert, table.first, table.count,
           WIDTH=shape.width, HIDDEN=shape.hidden, CHUNK=chunk,
           BM=tile.rows, BN=tile.cols, BK=tile.inner, num_warps=tile.warps, num_stages=tile.stages)


def run_piece(inputs: Tensor, choice: Tensor, share: Tensor, weights: Int8Weights | GroupedWeights, buffers: Int8Buffers,
              out: Tensor, gate_up_tile: Tile | None = None, down_tile: Tile | None = None,
              *, shape: ExpertShape, setting: ClampedGate,
              after: Callable[[str], None] = lambda stage: None) -> None:
    """One piece: ``inputs [heads, tokens, width]`` BF16 in, ``out`` of the same shape in FP32.

    Turned weights need inputs that ``unpack.turn_inputs`` has turned with the same
    table. The call asks for no result of the GPU, so it only waits when the driver cannot
    take more work, which CUDA allows for any call. ``after`` is called with the name of each
    stage once its work has been queued, so that a caller can time the stages. Without
    tiles the form's own are taken. ``GroupedWeights`` with INT8 room are unpacked, or rounded,
    a few experts at a time on the way, as part of the two products.
    """
    if isinstance(weights, GroupedWeights):
        if weights.form != "int8":
            raise ValueError("the INT8 kernel needs room for INT8 weights")
    else:
        refuse_pinned("The INT8 expert kernel", weights.gate_up, weights.down, weights.gate_up_blocks,
                      weights.down_blocks, weights.gate_up_levels, weights.down_levels)
    usual = layout.tiles_int8(weights.turn)
    gate_up_tile, down_tile = gate_up_tile or usual[0], down_tile or usual[1]
    if buffers.middle_scale.shape[1] != shape.hidden // gate_up_tile.cols:
        raise ValueError("the buffers were made for another gate and up tile")
    check_piece(inputs, choice, share, out, weights, shape)
    check_room(buffers, choice.numel(), max(gate_up_tile.rows, down_tile.rows), shape)
    if buffers.inputs.shape[0] < inputs.shape[0] * inputs.shape[1]:
        raise ValueError("the piece buffers are too small for these tokens")
    plan = layout.order_rows(choice, shape.experts_per_head)
    after("sort")
    rows, experts = plan.source.numel(), plan.offsets.numel() - 1
    run_to_int8(inputs, buffers)
    after("to_int8")
    found = buffers.rows_for(plan)
    after("gather")
    table = layout.tile_table(plan.offsets, gate_up_tile.rows, layout.tile_bound(rows, experts, gate_up_tile.rows))
    run_gate_up(buffers, table, weights, gate_up_tile, shape, setting, *found)
    after("gate_up")
    if down_tile.rows != gate_up_tile.rows:
        table = layout.tile_table(plan.offsets, down_tile.rows, layout.tile_bound(rows, experts, down_tile.rows))
    run_down(buffers, table, weights, down_tile, shape)
    after("down")
    run_add_up(buffers.results, plan, share, out)
    after("add_up")


def _card(name: str, turn: str, *formats: str, rereads: bool = True) -> KernelCard:
    gate_up, down = layout.tiles_int8(turn)
    return KernelCard(
        name=name,
        part="experts",
        shapes="rows read by number and sorted by expert; 512 in, 2 x 2048 gate and up, 512 out; any load, empty "
               "experts included",
        formats=formats,
        arithmetic="INT8 products, INT32 sums, clamped gate in FP32, middle in INT8 with a scale per row and column "
                   "block, results in BF16, token sums in FP32",
        twin="plain.expert_int8_plain",
        row_multiple=0,
        turn=turn,
        settings={"gate_up_tile": gate_up.label(), "down_tile": down.label(), "sum_tile": SUM_TILE,
                  "heads_per_piece": 1, "chosen": 8, "enable_fp_fusion": FUSE_ROUNDING},
        rereads_weights=rereads,
    )


CARD = _card("experts-int8", "none", "int8 with one scale per output row")
CARD_TURNED = _card("experts-int8-turned", FILE_TURN, "turned int8", "w4a8 with level tables, turned")
CARD_TURNED_GROUPS = _card("experts-int8-turned-groups", FILE_TURN, "turned int8, copied a few experts at a time",
                           "w4a8 with level tables, turned, unpacked the same way", rereads=False)
