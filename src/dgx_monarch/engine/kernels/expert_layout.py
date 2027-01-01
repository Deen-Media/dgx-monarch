"""Where every row and every block of an expert piece goes, in plain functions.

The Triton kernels repeat this arithmetic in their own language. CPU tests run
it here and check that every result cell is written once and only once.

A piece is a fixed number of whole routing heads. Its rows are (token, rank)
pairs sorted by expert; within an expert they keep head, token and rank order.
Every expert starts its own first row tile. So the block that computes a row,
and its place inside that block, depend only on the rows of the same expert.
They do not depend on other experts, on the number of heads in the piece, or on
which Spark runs it. That is what equal bytes on one and two Sparks rest on.

How the tile sizes were chosen (sizes of one expert, 512 in, 2 x 2,048 hidden):

* Weights: 4 MiB gate and up plus 2 MiB down in BF16, half of that in INT8, a
  little over a quarter in 4-bit. The chip's shared cache has 24 MiB.
* Blocks run expert by expert, all column tiles of a row tile before the next
  row tile. The mean expert has 961 rows at 540p and 2,267 at 720p for 6 s.
  With tiles of 128 rows and 2 x 64 columns that is 256 and 576 blocks, more
  than the chip's 48 units, so at most two experts are open at once. At 720p
  they need 2 x (4 MiB weights + 2.2 MiB inputs) = 12.4 MiB. Each weight is then
  read from memory once. The results, 4 KiB a row, only pass through.
* One very large expert changes nothing: its weights stay, and a row tile's
  input of 128 KiB is shared by the blocks that run side by side.
* Within a block, loaded bytes per result count. A tile of R rows and C columns
  needs 2 x R x C operations for (R + C) x 2 bytes at each step: 64 operations a
  byte for 128 x 128, 43 for 64 x 128. At 69 TFLOPS that is 1.1 and 1.6 TB/s
  from the cache. This chip's cache speed is not known to us, so both are timed.
* Shared memory for one block is 101,376 bytes. To read ahead, Triton keeps one
  copy of the loaded tiles for each pipeline stage but the last. Compiled for this
  chip, 128 x 128 x 64 in BF16 takes 65,536 bytes with 3 stages and 98,304 with 4.
* The running sums stay in registers: R x C values of 4 bytes over the block's
  threads. At 128 a thread the turned kernels spill with 8 warps and do not with
  16. ``benchmark/engine/compile_kernels.py`` shows both figures without a GPU.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

SHARED_MEMORY_BYTES = 101_376
THREADS_PER_WARP = 32


@dataclass(frozen=True)
class ExpertShape:
    """Sizes of the experts of one layer on one Spark."""

    width: int = 512
    hidden: int = 2048
    experts_per_head: int = 256
    chosen: int = 8
    heads: int = 8

    def rows(self, tokens: int, heads: int | None = None) -> int:
        """Routed rows of ``heads`` heads (all of this Spark's by default)."""
        return tokens * self.chosen * (self.heads if heads is None else heads)

    @property
    def flop_per_row(self) -> int:
        """Operations of the three products for one row: 6.291 million at the standard sizes."""
        return 2 * 3 * self.width * self.hidden


@dataclass(frozen=True)
class Tile:
    """One block's work: ``rows`` by ``cols`` results, ``inner`` inputs at each step."""

    rows: int
    cols: int
    inner: int
    stages: int
    warps: int

    def stage_bytes(self, value_bytes: int, paired: bool) -> int:
        """Bytes loaded at each step. A ``paired`` tile has ``cols`` gate and ``cols`` up columns."""
        return value_bytes * self.inner * (self.rows + self.cols * (2 if paired else 1))

    def shared_bytes(self, value_bytes: int, paired: bool) -> int:
        """Shared memory for reading ahead: a copy for each stage but the last.

        Weights that are widened in registers need less than this.
        """
        return max(self.stages - 1, 1) * self.stage_bytes(value_bytes, paired)

    def sums_per_thread(self, paired: bool) -> float:
        """Running sums that each thread holds in registers."""
        return self.rows * self.cols * (2 if paired else 1) / (self.warps * THREADS_PER_WARP)

    def blocks_on_a_unit(self, value_bytes: int, paired: bool) -> int:
        """How many blocks of this tile one of the chip's units can hold at once: two, or one.

        Each may take half of the unit's shared memory and half of its 65,536 registers, which is 128 a
        thread with 8 warps. Registers are not looked at here, and the INT8 kernel for down takes more.
        That is no fault: this is a guide for how many blocks to start, and blocks that find no room wait.
        """
        return 2 if 2 * self.shared_bytes(value_bytes, paired) <= SHARED_MEMORY_BYTES and self.warps <= 8 else 1

    def check(self, value_bytes: int, paired: bool, inner: int, cols: int) -> None:
        """Refuse a tile that does not divide the sizes or cannot fit in shared memory."""
        if inner % self.inner or cols % self.cols:
            raise ValueError(f"{self} does not divide {inner} inputs and {cols} columns")
        if self.shared_bytes(value_bytes, paired) > SHARED_MEMORY_BYTES:
            raise ValueError(f"{self} needs {self.shared_bytes(value_bytes, paired)} bytes of shared memory")

    def label(self) -> str:
        """A short name for records."""
        return f"{self.rows}x{self.cols}x{self.inner}s{self.stages}w{self.warps}"


@dataclass(frozen=True)
class RowPlan:
    """Sorted rows of a piece.

    ``source[r]`` is the input row (head x tokens + token) of sorted row r,
    ``position[i, k]`` the sorted row of input row i at rank k, and
    ``offsets[e]`` the first sorted row of expert e, with the row count at the end.
    """

    source: Tensor
    position: Tensor
    offsets: Tensor


@dataclass(frozen=True)
class TileTable:
    """Expert, first sorted row and row count of each row tile; spare tiles have a count of 0.

    ``start[e]`` is the first tile of expert e, with the number of used tiles at the end.
    """

    expert: Tensor
    first: Tensor
    count: Tensor
    start: Tensor


def order_rows(choice: Tensor, experts_per_head: int) -> RowPlan:
    """Sort the rows of ``choice [heads, tokens, chosen]`` by expert, keeping their order within one.

    Runs on the tensor's device and never waits for the GPU.
    """
    heads, tokens, chosen = choice.shape
    first_expert = torch.arange(heads, device=choice.device, dtype=torch.int32)[:, None, None] * experts_per_head
    keys = (choice.to(torch.int32) + first_expert).reshape(-1)
    ordered, order = torch.sort(keys, stable=True)
    position = torch.empty_like(order)
    position.scatter_(0, order, torch.arange(order.numel(), device=order.device))
    edges = torch.arange(heads * experts_per_head + 1, device=choice.device, dtype=torch.int32)
    offsets = torch.searchsorted(ordered, edges)
    return RowPlan(source=order // chosen, position=position.reshape(heads * tokens, chosen), offsets=offsets)


def tile_bound(rows: int, experts: int, tile_rows: int) -> int:
    """The most row tiles any load can need, so the grid is known without asking the GPU.

    Each expert wastes less than one tile, whatever the load.
    """
    return rows // tile_rows + experts


def tile_table(offsets: Tensor, tile_rows: int, tiles: int) -> TileTable:
    """Split each expert's rows into tiles that start at the expert's first row."""
    counts = offsets[1:] - offsets[:-1]
    before = torch.zeros_like(offsets)
    before[1:] = torch.cumsum((counts + tile_rows - 1) // tile_rows, dim=0)
    number = torch.arange(tiles, device=offsets.device, dtype=before.dtype)
    expert = torch.searchsorted(before, number, right=True) - 1
    expert = expert.clamp(max=counts.numel() - 1)
    first = offsets[expert] + (number - before[expert]) * tile_rows
    count = (offsets[expert + 1] - first).clamp(min=0, max=tile_rows)
    return TileTable(expert=expert.to(torch.int32), first=first.to(torch.int64), count=count.to(torch.int32),
                     start=before.to(torch.int64))


def block_place(block: int, columns: int, tile_cols: int) -> tuple[int, int]:
    """Row tile and first column of a block; all column tiles of a row tile come first."""
    column_tiles = columns // tile_cols
    return block // column_tiles, (block % column_tiles) * tile_cols


def expert_groups(experts: int, size: int) -> list[tuple[int, int]]:
    """First and last-plus-one expert of each group of ``size`` experts; the last group may be smaller."""
    if size < 1:
        raise ValueError("a group needs at least one expert")
    return [(first, min(first + size, experts)) for first in range(0, experts, size)]


def walk(walker: int, walkers: int, start: int, stop: int, column_tiles: int) -> list[tuple[int, int]]:
    """The row tile and column tile of each block's work that one walker does, in order.

    ``start`` and ``stop`` are the row tiles of a group. Only the GPU knows them, so the CPU starts
    the same number of walkers for every group, and each takes every ``walkers``-th piece of work.
    """
    return [(start + number // column_tiles, number % column_tiles)
            for number in range(walker, (stop - start) * column_tiles, walkers)]


def weight_cell(expert: int, row: int, step: int, rows: int, width: int) -> int:
    """Cell number of a weight in ``[experts, rows, width]``."""
    return (expert * rows + row) * width + step


def cut_rows(total: int, multiple: int = 128, share: float = 0.5) -> int:
    """Rows of the first Spark: the multiple nearest to its share of the total."""
    return min(total, round(total * share / multiple) * multiple)


# Half the inputs at each step. A tile then takes half the shared memory and few enough
# registers that two blocks of 256 threads fit on one of the chip's units.
GATE_UP_HALF_STEP = Tile(128, 64, 32, 4, 8)
GATE_UP_HALF_STEP_TURNED = Tile(32, 256, 32, 3, 8)
DOWN_HALF_STEP = Tile(128, 128, 32, 4, 8)

# Candidates to time, in the order in which they were thought of. "Turned" gate and up tiles need
# 256 columns, because a turn mixes 256 hidden values and must happen inside one block.
GATE_UP_BF16 = (Tile(128, 64, 64, 4, 8), Tile(128, 64, 64, 3, 8), Tile(64, 64, 64, 4, 8), Tile(128, 128, 32, 4, 8),
                GATE_UP_HALF_STEP)
GATE_UP_BF16_TURNED = (Tile(64, 256, 32, 3, 16), GATE_UP_HALF_STEP_TURNED)
DOWN_BF16 = (Tile(128, 128, 64, 4, 8), Tile(128, 128, 64, 3, 8), Tile(64, 128, 64, 4, 8), Tile(128, 256, 32, 4, 8),
             DOWN_HALF_STEP)
GATE_UP_INT8 = (Tile(128, 64, 64, 4, 8), Tile(128, 128, 64, 3, 8), Tile(64, 128, 64, 4, 8), Tile(128, 128, 32, 4, 8),
                GATE_UP_HALF_STEP)
GATE_UP_INT8_TURNED = (Tile(64, 256, 32, 3, 16), GATE_UP_HALF_STEP_TURNED, Tile(64, 256, 64, 3, 16))
DOWN_INT8 = (Tile(128, 128, 64, 4, 8), Tile(64, 128, 64, 4, 8), Tile(128, 256, 64, 3, 16), DOWN_HALF_STEP)

# The gate and up tile and the down tile of each form, by the form in which the kernel itself reads the
# weights. Measured once on a Spark and fixed here: nothing chooses a tile by timing when the engine runs,
# because another tile may round in another order. The half step made gate and up of BF16 weights more
# than a fifth quicker and gave the same bytes. It gained nothing for down, for turned INT8 and in the
# INT8 kernels, so those keep their first tile. So do 4-bit codes read inside, which were not timed with it.
TILES_BF16 = {"bf16": (GATE_UP_HALF_STEP, DOWN_BF16[0]), "fp4": (GATE_UP_BF16[0], DOWN_BF16[0]),
              "int8": (GATE_UP_BF16_TURNED[0], DOWN_BF16[0]), "w4a8": (GATE_UP_BF16_TURNED[0], DOWN_BF16[0])}


def tiles_bf16(form: str) -> tuple[Tile, Tile]:
    """The tiles of the BF16 kernels for weights that they read as ``form``."""
    return TILES_BF16[form]


def tiles_int8(turn: str) -> tuple[Tile, Tile]:
    """The tiles of the INT8 kernels for weights turned with the table ``turn``, or with ``none``."""
    return (GATE_UP_INT8 if turn == "none" else GATE_UP_INT8_TURNED)[0], DOWN_INT8[0]
