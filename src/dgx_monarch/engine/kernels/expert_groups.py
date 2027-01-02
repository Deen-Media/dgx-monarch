"""The packed weights of a few experts at a time: unpack them, multiply their rows, and use the memory again.

A pass over the weights of a whole routing head writes 1.5 GiB of BF16, and the
products read all of it back from memory. Here the GPU unpacks a small group of
experts into a buffer that fits into its 24 MiB of cache, multiplies the rows of
these experts, and unpacks the next group into the same buffer. Two experts take
8 MiB for gate and up in BF16, and four take 8 MiB for down. Each packed byte is
read once, so the slots may be of any kind, pinned ones included.

Tiles, rows in a tile and the order of the sums are those of the kernels that read
the whole unpacked weights, so the bytes of the result are the same.

How the blocks find their work. Only the GPU knows how many rows an expert has, and
the CPU must not wait for that number. The tile table lists the row tiles expert by
expert without a gap, and ``TileTable.start`` says where each expert begins. So the
work of a group is one range of numbers, which every block reads from the table. The
CPU starts a fixed number of walkers, as many as fit on the chip at once. Walker w
takes piece w of the range, then w + walkers, and so on to the end (``walk`` in
``expert_layout.py``). Starting a block for every spare tile of the piece instead
would cost thousands of blocks for each group that do nothing. Which block computes
a tile has no influence on its bytes. A group without rows is an empty range.

Two buffers. With one, the units stand still while the last blocks of a group
finish and while the next group is unpacked. With two, every other group runs on a
second stream with a buffer of its own, and the GPU may run both streams side by
side. It is free not to, so nothing here relies on it.

Why no group can be overwritten while a block still reads it. A buffer belongs to
one stream for good. What fills it and what reads it are queued on that stream only,
and a stream runs its work in the order in which it was queued. So the unpacking of
group n + 2 starts when the product of group n, the last reader of this buffer, has
ended. Events are needed at two places only. The second stream first waits for all
that the caller had queued (the rows, the tile table), and the caller's stream waits
for the second one at the end of each half. So ``down`` finds the whole middle
result, a slot is not given back too early, and memory that torch frees afterwards on
the caller's stream is no longer in use.

Time of the CPU. A layer of 2,048 experts in groups of two and of four has 1,536 groups and so 3,072 starts.
``Bound`` prepares them, so that a start passes two or three numbers.
"""
from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch
from torch import Tensor

from .expert_layout import ExpertShape, Tile, TileTable, expert_groups
from .packing import SCALED_CODES, TURN_FACTOR
from .triton_parts import Bound
from .unpack import Pass, opening

if TYPE_CHECKING:
    from .experts_bf16 import Weights

UNITS = 48  # of the Spark's GPU


@dataclass(frozen=True)
class Grouping:
    """Experts unpacked at a time for gate and up and for down, and the number of small buffers."""

    gate_up: int = 2
    down: int = 4
    buffers: int = 1

    def __post_init__(self) -> None:
        if min(self.gate_up, self.down) < 1:
            raise ValueError("a group needs at least one expert")
        if self.buffers not in (1, 2):
            raise ValueError("there can be one buffer or two")

    def values(self, shape: ExpertShape) -> int:
        """Weights that one buffer holds: the larger of the two kinds of group."""
        return max(2 * self.gate_up, self.down) * shape.width * shape.hidden

    def launches(self, experts: int) -> int:
        """Kernels started for the weights and products of this many experts."""
        return 2 * (len(expert_groups(experts, self.gate_up)) + len(expert_groups(experts, self.down)))

    def label(self) -> str:
        """A short name for records."""
        return f"{self.gate_up} and {self.down} experts, {self.buffers} buffer{'s' if self.buffers > 1 else ''}"


def _callers_stream(space: Tensor) -> Any:
    return torch.cuda.current_stream(space.device) if space.is_cuda else None


@dataclass
class GroupRoom:
    """The small buffers, allocated once and used for every piece, each with the stream it belongs to.

    The first buffer belongs to the caller's stream, whichever that is at the time, and ``side``
    holds the stream of the second. ``scales`` are the output scales of gate and up and of down for
    weights that are rounded as they are unpacked, one for each output row of a piece.
    """

    grouping: Grouping
    spaces: tuple[Tensor, ...]
    side: tuple[Any, ...] = ()
    scales: tuple[Tensor, Tensor] | None = None

    @classmethod
    def allocate(cls, grouping: Grouping, shape: ExpertShape, experts: int, kind: torch.dtype,
                 device: torch.device | str, rounds: bool = False) -> GroupRoom:
        """Room for pieces of ``experts`` experts, unpacked as ``kind``."""
        if kind not in (torch.bfloat16, torch.int8):
            raise ValueError("weights are unpacked as BF16 or as INT8")
        spaces = tuple(torch.empty(grouping.values(shape), dtype=kind, device=device)
                       for _ in range(grouping.buffers))
        # Without a GPU both buffers are used in turn all the same, one group after the other.
        side = tuple(torch.cuda.Stream(space.device) for space in spaces[1:] if space.is_cuda)
        scales = (torch.empty(experts, 2 * shape.hidden, device=device),
                  torch.empty(experts, shape.width, device=device)) if rounds else None
        return cls(grouping, spaces, side, scales)

    @staticmethod
    def planned_bytes(grouping: Grouping, shape: ExpertShape, experts: int, kind: torch.dtype,
                      rounds: bool = False) -> int:
        """Bytes that ``allocate`` will take."""
        scales = 4 * experts * (2 * shape.hidden + shape.width) if rounds else 0
        return grouping.buffers * grouping.values(shape) * kind.itemsize + scales

    @property
    def kind(self) -> torch.dtype:
        """The type in which the products read the weights."""
        return self.spaces[0].dtype

    @contextmanager
    def streams(self) -> Iterator[tuple[Any, ...]]:
        """The stream of each buffer. The side stream starts after the caller's work, and the caller waits for it."""
        mine = _callers_stream(self.spaces[0])
        for stream in self.side:
            stream.wait_stream(mine)
        try:
            yield (mine, *self.side) if self.side else (mine,) * len(self.spaces)
        finally:
            for stream in self.side:
                mine.wait_stream(stream)


@dataclass(frozen=True)
class GroupedWeights:
    """The packed weights of a piece and the room to unpack them in, in place of weights that the kernels read whole.

    In BF16 room turned INT8 is turned back, so it must get inputs that are not turned. In INT8
    room whole numbers stay as they are, and turned ones need turned inputs.
    """

    packed: Weights
    room: GroupRoom

    def __post_init__(self) -> None:
        wide = self.room.kind == torch.bfloat16
        if self.packed.form == "bf16":
            raise ValueError("BF16 weights need no unpacking")
        if self.packed.form == "w4a8" and wide:
            raise ValueError("weights with a level table are unpacked as INT8")
        if self.rounds and self.room.scales is None:
            raise ValueError("4-bit weights that become INT8 need room for their new scales")

    @property
    def rounds(self) -> bool:
        """Whether the unpacking rounds the weights, which makes other numbers of them."""
        return self.packed.form in SCALED_CODES and self.room.kind == torch.int8

    @property
    def form(self) -> str:
        """The form in which the products read the weights."""
        return "bf16" if self.room.kind == torch.bfloat16 else "int8"

    @property
    def turn(self) -> str:
        """The turn that is left in the weights when the products read them."""
        return "none" if self.form == "bf16" else self.packed.turn

    def check_room(self, shape: ExpertShape, experts: int) -> None:
        """Refuse room that was made for other experts, or new scales for another number of them."""
        if any(space.numel() < self.room.grouping.values(shape) for space in self.room.spaces):
            raise ValueError("the room for a group was made for experts of another size")
        if self.rounds and self.room.scales is not None:
            sizes = [tuple(scale.shape) for scale in self.room.scales]
            if sizes != [(experts, 2 * shape.hidden), (experts, shape.width)]:
                raise ValueError("the room was made for pieces of another size")

    def run_gate_up(self, kernel: Any, tile: Tile, table: TileTable, shape: ExpertShape,
                    arguments: dict[str, Any]) -> None:
        """Unpack and multiply every group of gate and up with the walking kernel."""
        packed = self.packed
        self._run(kernel, tile, table, True, self.room.grouping.gate_up, (2 * shape.hidden, shape.width),
                  (packed.gate_up, packed.gate_up_blocks, packed.gate_up_levels, packed.gate_up_scale), arguments)

    def run_down(self, kernel: Any, tile: Tile, table: TileTable, shape: ExpertShape,
                 arguments: dict[str, Any]) -> None:
        """The same for down."""
        packed = self.packed
        self._run(kernel, tile, table, False, self.room.grouping.down, (shape.width, shape.hidden),
                  (packed.down, packed.down_blocks, packed.down_levels, packed.down_scale), arguments)

    def opening(self, weights: Tensor, blocks: Tensor | None, levels: Tensor | None, scale: Tensor, place: Tensor,
                new_scale: Tensor) -> Pass:
        """The pass that fills one small buffer. A measurement may put another one in its place."""
        return opening(self.packed.form, weights, blocks, levels, self.packed.turn, scale, place, new_scale)

    def _run(self, kernel: Any, tile: Tile, table: TileTable, paired: bool, size: int, matrix: tuple[int, int],
             parts: tuple[Tensor, Tensor | None, Tensor | None, Tensor], arguments: dict[str, Any]) -> None:
        weights, blocks, levels, scale = parts
        rows, width = matrix
        experts = weights.shape[0]
        if table.start.numel() != experts + 1:
            raise ValueError(f"the rows belong to {table.start.numel() - 1} experts and the weights to {experts}")
        new_scale = scale
        if self.rounds and self.room.scales is not None:
            new_scale = self.room.scales[0 if paired else 1]
        elif self.turn != self.packed.turn:
            new_scale = scale * TURN_FACTOR
        walkers = UNITS * tile.blocks_on_a_unit(self.room.kind.itemsize, paired)
        given = {**arguments, "out_scale": new_scale, "tile_expert": table.expert, "tile_first": table.first,
                 "tile_count": table.count, "tile_start": table.start, "BM": tile.rows, "BN": tile.cols,
                 "BK": tile.inner}
        lanes = []
        for space in self.room.spaces:
            place = space[:size * rows * width].view(size * rows, width)
            unpacking = self.opening(weights, blocks, levels, scale, place, new_scale)
            product = Bound(kernel, ("group_first", "group_end"), {**given, "weights": place},
                            num_warps=tile.warps, num_stages=tile.stages)
            lanes.append((unpacking, unpacking.bound(), product))
        with self.room.streams() as streams:
            for number, (first, end) in enumerate(expert_groups(experts, size)):
                unpacking, unpack, product = lanes[number % len(lanes)]
                stream = streams[number % len(lanes)]
                unpack(unpacking.blocks((end - first) * rows), first * rows, stream=stream)
                product(walkers, first, end, stream=stream)
