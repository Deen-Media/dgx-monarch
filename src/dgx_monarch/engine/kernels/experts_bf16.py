"""Experts in BF16: gate, up and the clamped activation in one kernel, then down, then the sum.

A piece is a fixed number of whole routing heads (``expert_layout.py``). Weights
come in these forms, all with BF16 inputs and FP32 sums:

* ``bf16``: as they are, or written by the separate pass in ``unpack.py``.
* ``fp4``: 4-bit codes with FP8 block scales, widened inside the kernel. The
  widened values are exact, but the bytes are not those of the separate pass: the
  compiler then deals the input columns to the tensor cores in other groups of 16
  than for weights that come from memory as BF16, and a sum rounds after each group.
  The names in ``packing.BYTE_ORDERS`` are the same for published files as they lie.
* ``int8`` from a turned file. Its weights are widened inside the kernel, which
  is exact, and the turn is moved to the inputs: x times (W H) transposed equals
  (x H) times W transposed. Gate and up get inputs turned once per token; the
  middle result is turned in the kernel's last lines.
* ``w4a8``: 4-bit codes with a level table. The kernel makes the whole numbers of
  a turned INT8 file from them and goes on as for ``int8``, with the same bytes.

Each form has a kernel of its own, built around its tile function.

Why the turn moves to the inputs: a block would have to turn its own weights
again for every row tile. That is 32 multiplications per weight against the 128
of a 128 row tile, a quarter more work. Turning a row of the middle result costs
32 for each of its 2,048 values, 2 percent of that row's work.

No sorted copy of the rows is made: gate and up load each row from the inputs
themselves, by its number. The row tiles at an expert's end are not full. The kernels
load past the end, where the next expert's rows or spare rows lie, and do not store
those results. That saves a mask on every load. Row buffers therefore hold
``spare_rows`` more, and so does the list of row numbers. Its spare places must hold
valid numbers. Whatever lies there otherwise would be taken for a row number, and the
kernel would read from an address that nobody chose. ``number_rows`` writes them for
every piece.

Both products read the weights again for every row tile. That is quick only from
memory that the GPU's cache keeps, so weights in pinned slots are refused. The
kernels named ``walk`` do the same work for a few experts that were just unpacked
(``expert_groups.py``), and those weights may come from anywhere.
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
from .packing import (
    BYTE_ORDERS,
    FILE_TURN,
    LEVELS,
    SCALE_GROUP,
    SCALED_CODES,
    TURNS,
    ByteOrder,
    check_tiles,
    for_kernel,
)
from .plain import ClampedGate
from .triton_parts import FORMS, FUSE_ROUNDING, launch, parts

SUM_TILE = 16
NUMBER_BYTES = 8  # of one row number


@functools.cache
def kernels(form: str | ByteOrder) -> Any:
    """The Triton kernels ``gate_up`` and ``down`` for one weight form, and ``add_up``, the same for all."""
    import triton
    import triton.language as tl

    shared = parts()
    weight_tile, turn_tile, clamped_gate = shared.tiles[form], shared.turn_tile, shared.clamped_gate

    @triton.jit
    def gate_up_tile(rows_in, numbers, weights, block_scales, levels, out_scale, middle, expert, held, part, first,
                     count, slope, limit, WIDTH: tl.constexpr, HIDDEN: tl.constexpr, TURN: tl.constexpr,
                     BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
        # ``held`` is the expert's place among the weights at hand; its output scales lie at its own number.
        gate_levels = levels + held * 32
        up_levels = gate_levels + 16
        column = part * BN + tl.arange(0, BN)
        gate_row = held * (2 * HIDDEN) + column
        up_row = gate_row + HIDDEN
        line = tl.arange(0, BM)
        row = first + line
        if numbers is None:
            place = row
        else:
            place = tl.load(numbers + row)
        source = rows_in + place[:, None] * WIDTH + tl.arange(0, BK)[None, :]
        gate = tl.zeros((BM, BN), dtype=tl.float32)
        up = tl.zeros((BM, BN), dtype=tl.float32)
        for k in range(0, WIDTH, BK):
            data = tl.load(source + k)
            tile_w = weight_tile(weights, block_scales, gate_levels, gate_row, k, WIDTH, BN, BK)
            gate += tl.dot(data, tl.trans(tile_w.to(tl.bfloat16)))
            tile_w = weight_tile(weights, block_scales, up_levels, up_row, k, WIDTH, BN, BK)
            up += tl.dot(data, tl.trans(tile_w.to(tl.bfloat16)))
        scale_row = expert * (2 * HIDDEN) + column
        gate = gate * tl.load(out_scale + scale_row)[None, :]
        up = up * tl.load(out_scale + scale_row + HIDDEN)[None, :]
        result = clamped_gate(gate, up, slope, limit)
        if TURN != 0:
            result = turn_tile(result, TURN, BM) * 0.0625
        tl.store(middle + row[:, None] * HIDDEN + column[None, :], result.to(tl.bfloat16),
                 mask=(line < count)[:, None])

    @triton.jit
    def gate_up(rows_in, numbers, weights, block_scales, levels, out_scale, middle, tile_expert, tile_first,
                tile_count, slope, limit, WIDTH: tl.constexpr, HIDDEN: tl.constexpr, TURN: tl.constexpr,
                BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
        block = tl.program_id(0)
        column_tiles = HIDDEN // BN
        tile = block // column_tiles
        count = tl.load(tile_count + tile)
        if count == 0:
            return
        expert = tl.load(tile_expert + tile).to(tl.int64)
        gate_up_tile(rows_in, numbers, weights, block_scales, levels, out_scale, middle, expert, expert,
                     block % column_tiles, tl.load(tile_first + tile), count, slope, limit, WIDTH, HIDDEN, TURN,
                     BM, BN, BK)

    @triton.jit(do_not_specialize=("group_first", "group_end"))
    def gate_up_walk(rows_in, numbers, weights, out_scale, middle, tile_expert, tile_first, tile_count, tile_start,
                     group_first, group_end, slope, limit, WIDTH: tl.constexpr, HIDDEN: tl.constexpr,
                     TURN: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
        column_tiles = HIDDEN // BN
        start = tl.load(tile_start + group_first)
        work = ((tl.load(tile_start + group_end) - start) * column_tiles).to(tl.int32)
        for number in range(tl.program_id(0), work, tl.num_programs(0)):
            tile = start + number // column_tiles
            expert = tl.load(tile_expert + tile).to(tl.int64)
            gate_up_tile(rows_in, numbers, weights, weights, weights, out_scale, middle, expert, expert - group_first,
                         number % column_tiles, tl.load(tile_first + tile), tl.load(tile_count + tile), slope, limit,
                         WIDTH, HIDDEN, TURN, BM, BN, BK)

    @triton.jit
    def down_tile(middle, weights, block_scales, levels, out_scale, rows_out, expert, held, part, first, count,
                  WIDTH: tl.constexpr, HIDDEN: tl.constexpr,
                  BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
        column = part * BN + tl.arange(0, BN)
        own_levels = levels + held * 16
        weight_row = held * WIDTH + column
        line = tl.arange(0, BM)
        row = first + line
        source = middle + row[:, None] * HIDDEN + tl.arange(0, BK)[None, :]
        total = tl.zeros((BM, BN), dtype=tl.float32)
        for k in range(0, HIDDEN, BK):
            tile_w = weight_tile(weights, block_scales, own_levels, weight_row, k, HIDDEN, BN, BK)
            total += tl.dot(tl.load(source + k), tl.trans(tile_w.to(tl.bfloat16)))
        total = total * tl.load(out_scale + expert * WIDTH + column)[None, :]
        tl.store(rows_out + row[:, None] * WIDTH + column[None, :], total.to(tl.bfloat16),
                 mask=(line < count)[:, None])

    @triton.jit
    def down(middle, weights, block_scales, levels, out_scale, rows_out, tile_expert, tile_first, tile_count,
             WIDTH: tl.constexpr, HIDDEN: tl.constexpr,
             BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
        block = tl.program_id(0)
        column_tiles = WIDTH // BN
        tile = block // column_tiles
        count = tl.load(tile_count + tile)
        if count == 0:
            return
        expert = tl.load(tile_expert + tile).to(tl.int64)
        down_tile(middle, weights, block_scales, levels, out_scale, rows_out, expert, expert, block % column_tiles,
                  tl.load(tile_first + tile), count, WIDTH, HIDDEN, BM, BN, BK)

    @triton.jit(do_not_specialize=("group_first", "group_end"))
    def down_walk(middle, weights, out_scale, rows_out, tile_expert, tile_first, tile_count, tile_start, group_first,
                  group_end, WIDTH: tl.constexpr, HIDDEN: tl.constexpr,
                  BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
        column_tiles = WIDTH // BN
        start = tl.load(tile_start + group_first)
        work = ((tl.load(tile_start + group_end) - start) * column_tiles).to(tl.int32)
        for number in range(tl.program_id(0), work, tl.num_programs(0)):
            tile = start + number // column_tiles
            expert = tl.load(tile_expert + tile).to(tl.int64)
            down_tile(middle, weights, weights, weights, out_scale, rows_out, expert, expert - group_first,
                      number % column_tiles, tl.load(tile_first + tile), tl.load(tile_count + tile), WIDTH, HIDDEN,
                      BM, BN, BK)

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

    return SimpleNamespace(gate_up=gate_up, down=down, gate_up_walk=gate_up_walk, down_walk=down_walk, add_up=add_up)


@dataclass(frozen=True)
class Weights:
    """The experts of one piece, in one of the forms.

    ``gate_up [E, 2 * hidden, width]`` has the gate rows first and ``down`` is
    ``[E, width, hidden]``; 4-bit tensors have half as many bytes in the last
    axis and a block scale for every 16 values. The FP32 output scales have one
    entry per weight row. Level tables are FP32, ``[E, 2, 16]`` for gate and up
    and ``[E, 16]`` for down; a file with one table for many matrices repeats it.
    ``turn`` names the table by which the weights are still turned.
    """

    form: str
    gate_up: Tensor
    gate_up_scale: Tensor
    down: Tensor
    down_scale: Tensor
    gate_up_blocks: Tensor | None = None
    down_blocks: Tensor | None = None
    gate_up_levels: Tensor | None = None
    down_levels: Tensor | None = None
    turn: str = "none"

    def __post_init__(self) -> None:
        if self.form not in FORMS:
            raise ValueError(f"unknown weight form {self.form!r}")
        extra = (self.gate_up_blocks, self.down_blocks, self.gate_up_levels, self.down_levels)
        levelled = self.form == "w4a8"
        coded = levelled or self.form in SCALED_CODES
        if [part is not None for part in extra] != [coded, coded, levelled, levelled]:
            raise ValueError("4-bit forms need block scales, w4a8 also level tables, and no other form has any")
        for codes in (self.gate_up, self.down) if self.form in BYTE_ORDERS else ():
            check_tiles(self.form, codes, 2 * codes.shape[-1])
        check_turn(self.turn, self.form, self.gate_up, extra[2:])
        if self.turn != "none" and self.form not in ("int8", "w4a8"):
            raise ValueError("only whole-number weights may stay turned")


def check_turn(turn: str, form: str, gate_up: Tensor, levels: tuple[Tensor | None, ...]) -> None:
    """Refuse an unknown sign table, and level tables that are not as the format has them."""
    if turn not in TURNS:
        raise ValueError(f"unknown turn {turn!r}; there are {', '.join(TURNS)}")
    if form == "w4a8":
        if turn != FILE_TURN:
            raise ValueError(f"weights with a level table are always turned with the {FILE_TURN} table")
        experts = gate_up.shape[0]
        for table, size in zip(levels, (2 * experts * LEVELS, experts * LEVELS), strict=True):
            # A table repeated with ``expand`` has one copy in memory, and the kernel would read past it.
            if table is None or table.numel() != size or table.dtype != torch.float32 or not table.is_contiguous():
                raise ValueError("an expert needs an FP32 table of 16 levels of its own for each of gate, up and down")


def check_piece(inputs: Tensor, choice: Tensor, share: Tensor, out: Tensor, weights: Any, shape: ExpertShape) -> None:
    """Refuse tensors that are not as ``shape`` says: a kernel would read or write past their end without an error.

    Of ``GroupedWeights`` both are looked at: the packed weights, and the room they are unpacked in.
    """
    heads, tokens, _ = choice.shape
    experts = heads * shape.experts_per_head
    if isinstance(weights, GroupedWeights):
        weights.check_room(shape, experts)
        weights = weights.packed
    packed = 2 if weights.form in (*SCALED_CODES, "w4a8") else 1
    gate_rows, down_rows = (experts, 2 * shape.hidden), (experts, shape.width)
    kind = {"bf16": torch.bfloat16, "int8": torch.int8}.get(weights.form)  # codes may be signed or not
    wanted = [("inputs", inputs, (heads, tokens, shape.width), torch.bfloat16),
              ("share", share, tuple(choice.shape), torch.float32),
              ("out", out, (heads, tokens, shape.width), torch.float32),
              ("gate_up", weights.gate_up, (*gate_rows, shape.width // packed), kind),
              ("down", weights.down, (*down_rows, shape.hidden // packed), kind),
              ("gate_up_scale", weights.gate_up_scale, gate_rows, torch.float32),
              ("down_scale", weights.down_scale, down_rows, torch.float32)]
    if packed == 2:
        wanted += [("gate_up_blocks", weights.gate_up_blocks, (*gate_rows, shape.width // SCALE_GROUP), None),
                   ("down_blocks", weights.down_blocks, (*down_rows, shape.hidden // SCALE_GROUP), None)]
    for name, tensor, size, dtype in wanted:
        if tuple(tensor.shape) != size or not tensor.is_contiguous() or dtype not in (None, tensor.dtype):
            raise ValueError(f"{name} must be {size} in one run{f' of {dtype}' if dtype else ''}, "
                             f"not {tuple(tensor.shape)} of {tensor.dtype}")


def check_room(buffers: Any, rows: int, spare_rows: int, shape: ExpertShape) -> None:
    """Refuse the buffers of another shape, or of fewer rows than these and the spare ones."""
    if (buffers.results.shape[1], buffers.middle.shape[1]) != (shape.width, shape.hidden):
        raise ValueError("the piece buffers were made for experts of another size")
    if min(len(buffers.numbers), len(buffers.middle), len(buffers.results)) < rows + spare_rows:
        raise ValueError("the piece buffers are too small for these rows and their spare rows")


@dataclass
class PieceBuffers:
    """The working memory of one piece, allocated once and used for every piece.

    ``numbers`` holds the input row of each sorted row.
    """

    numbers: Tensor
    middle: Tensor
    results: Tensor

    @classmethod
    def allocate(cls, shape: ExpertShape, rows: int, spare_rows: int, device: torch.device | str) -> PieceBuffers:
        """Buffers for ``rows`` routed rows plus the spare rows that unmasked loads may touch."""
        size = rows + spare_rows
        return cls(torch.empty(size, dtype=torch.int64, device=device),
                   *(torch.empty(size, width, dtype=torch.bfloat16, device=device)
                     for width in (shape.hidden, shape.width)))

    @staticmethod
    def planned_bytes(shape: ExpertShape, rows: int, spare_rows: int) -> int:
        """Bytes that ``allocate`` will take."""
        return (rows + spare_rows) * (2 * (shape.width + shape.hidden) + NUMBER_BYTES)

    def rows_for(self, inputs: Tensor, plan: RowPlan) -> tuple[Tensor, Tensor | None]:
        """What gate and up read: rows, and the number of each sorted row among them (None: they are sorted)."""
        number_rows(plan, self.numbers)
        return inputs.contiguous(), self.numbers


def given(part: Tensor | None, packed: Tensor) -> Tensor:
    """A tensor that the form may lack; its kernel never reads the one that stands in."""
    return packed if part is None else part


def run_gate_up(buffers: PieceBuffers, table: TileTable, weights: Weights | GroupedWeights, tile: Tile, shape: ExpertShape,
                setting: ClampedGate, rows_in: Tensor, numbers: Tensor | None) -> None:
    """``rows_in`` -> middle. Without ``numbers`` the rows must lie sorted."""
    tile.check(2, True, shape.width, shape.hidden)
    if weights.turn != "none" and tile.cols != 256:
        raise ValueError("turned weights need 256 columns in the gate and up tile")
    if isinstance(weights, GroupedWeights):
        weights.run_gate_up(kernels(weights.form).gate_up_walk, tile, table, shape, {
            "rows_in": rows_in, "numbers": numbers, "middle": buffers.middle, "slope": setting.slope,
            "limit": setting.limit, "WIDTH": shape.width, "HIDDEN": shape.hidden, "TURN": TURNS[weights.turn]})
        return
    blocks = table.expert.numel() * (shape.hidden // tile.cols)
    key, packed, scales = for_kernel(weights.form, weights.gate_up, weights.gate_up_blocks)
    launch(kernels(key).gate_up, blocks, rows_in, numbers, packed, given(scales, packed),
           given(weights.gate_up_levels, packed), weights.gate_up_scale, buffers.middle, table.expert, table.first, table.count, setting.slope, setting.limit,
           WIDTH=shape.width, HIDDEN=shape.hidden, TURN=TURNS[weights.turn],
           BM=tile.rows, BN=tile.cols, BK=tile.inner, num_warps=tile.warps, num_stages=tile.stages)


def run_down(buffers: PieceBuffers, table: TileTable, weights: Weights | GroupedWeights, tile: Tile,
             shape: ExpertShape) -> None:
    """middle -> results."""
    tile.check(2, False, shape.hidden, shape.width)
    if isinstance(weights, GroupedWeights):
        weights.run_down(kernels(weights.form).down_walk, tile, table, shape, {
            "middle": buffers.middle, "rows_out": buffers.results, "WIDTH": shape.width, "HIDDEN": shape.hidden})
        return
    blocks = table.expert.numel() * (shape.width // tile.cols)
    key, packed, scales = for_kernel(weights.form, weights.down, weights.down_blocks)
    launch(kernels(key).down, blocks, buffers.middle, packed, given(scales, packed),
           given(weights.down_levels, packed), weights.down_scale, buffers.results,
           table.expert, table.first, table.count,
           WIDTH=shape.width, HIDDEN=shape.hidden,
           BM=tile.rows, BN=tile.cols, BK=tile.inner, num_warps=tile.warps, num_stages=tile.stages)


def run_add_up(results: Tensor, plan: RowPlan, share: Tensor, out: Tensor) -> None:
    """Weigh a token's results and add them in FP32 in rank order into ``out [heads, tokens, width]``."""
    inputs, chosen = plan.position.shape
    launch(kernels("bf16").add_up, -(-inputs // SUM_TILE), results, plan.position, share, out, inputs,
           WIDTH=out.shape[-1], CHOSEN=chosen, BT=SUM_TILE, num_warps=8)


def number_rows(plan: RowPlan, numbers: Tensor) -> None:
    """Write the input row of each sorted row, and the guard: row 0 in every spare place behind them."""
    rows = plan.source.numel()
    numbers[:rows].copy_(plan.source)
    numbers[rows:].fill_(0)


def run_piece(inputs: Tensor, choice: Tensor, share: Tensor, weights: Weights | GroupedWeights, buffers: PieceBuffers,
              out: Tensor, gate_up_tile: Tile | None = None, down_tile: Tile | None = None,
              *, shape: ExpertShape, setting: ClampedGate,
              after: Callable[[str], None] = lambda stage: None) -> None:
    """One piece: ``inputs [heads, tokens, width]`` BF16 in, ``out`` of the same shape in FP32.

    ``choice`` holds the chosen experts ``[heads, tokens, chosen]`` and
    ``share`` their FP32 weights. Turned weights need inputs turned with the same
    table, which nothing here can check. The call asks for no result of the GPU, so it only waits
    when the driver cannot take more work, which CUDA allows for any call. ``after``
    is called with the name of each stage once its work has been queued, so that a
    caller can time the stages. Without tiles the form's own are taken. ``GroupedWeights`` are
    unpacked a few experts at a time on the way, as part of the two products.
    """
    if isinstance(weights, GroupedWeights):
        if weights.rounds:
            raise ValueError("rounding 4-bit weights to INT8 changes their numbers; only the INT8 kernel does that")
    else:
        refuse_pinned("The BF16 expert kernel", weights.gate_up, weights.down, weights.gate_up_blocks,
                      weights.down_blocks, weights.gate_up_levels, weights.down_levels)
    usual = layout.tiles_bf16(weights.form)
    gate_up_tile, down_tile = gate_up_tile or usual[0], down_tile or usual[1]
    check_piece(inputs, choice, share, out, weights, shape)
    check_room(buffers, choice.numel(), max(gate_up_tile.rows, down_tile.rows), shape)
    plan = layout.order_rows(choice, shape.experts_per_head)
    after("sort")
    rows, experts = plan.source.numel(), plan.offsets.numel() - 1
    rows_in, numbers = buffers.rows_for(inputs, plan)
    after("gather")
    table = layout.tile_table(plan.offsets, gate_up_tile.rows, layout.tile_bound(rows, experts, gate_up_tile.rows))
    run_gate_up(buffers, table, weights, gate_up_tile, shape, setting, rows_in, numbers)
    after("gate_up")
    if down_tile.rows != gate_up_tile.rows:
        table = layout.tile_table(plan.offsets, down_tile.rows, layout.tile_bound(rows, experts, down_tile.rows))
    run_down(buffers, table, weights, down_tile, shape)
    after("down")
    run_add_up(buffers.results, plan, share, out)
    after("add_up")


_SHAPES = ("rows read by number and sorted by expert; 512 in, 2 x 2048 gate and up, 512 out; any load, empty "
           "experts included")
_ARITHMETIC = "BF16 products, FP32 sums, clamped gate in FP32, middle and results in BF16, token sums in FP32"


def _settings(form: str) -> dict[str, int | float | str | bool]:
    gate_up, down = layout.tiles_bf16(form)
    return {"gate_up_tile": gate_up.label(), "down_tile": down.label(), "sum_tile": SUM_TILE, "heads_per_piece": 1,
            "chosen": 8, "enable_fp_fusion": FUSE_ROUNDING}


CARD_PASS = KernelCard(
    name="experts-bf16-pass",
    part="experts",
    shapes=_SHAPES,
    formats=("bf16 in GPU memory", "fp4 with fp8 block scales, widened there first",
             "turned int8, turned back there first"),
    arithmetic=_ARITHMETIC,
    twin="plain.piece_plain",
    row_multiple=0,
    turn=FILE_TURN,
    settings=_settings("bf16"),
)
CARD_INSIDE = KernelCard(
    name="experts-bf16-inside",
    part="experts",
    shapes=_SHAPES,
    formats=("fp4 with fp8 block scales", "turned int8", "w4a8 with level tables, turned"),
    arithmetic=_ARITHMETIC,
    twin="plain.piece_plain",
    row_multiple=0,
    turn=FILE_TURN,
    settings={**_settings("fp4"), "gate_up_tile_turned": layout.tiles_bf16("int8")[0].label()},
    rereads_weights=True,
)
CARD_GROUPS = KernelCard(
    name="experts-bf16-groups",
    part="experts",
    shapes=_SHAPES,
    formats=("fp4 with fp8 block scales, widened a few experts at a time", "turned int8, turned back the same way"),
    arithmetic=_ARITHMETIC,
    twin="plain.piece_plain",
    row_multiple=0,
    turn=FILE_TURN,
    # How many experts a group has changes the time and not the bytes, so it is no setting of the card.
    settings=_settings("bf16"),
)
