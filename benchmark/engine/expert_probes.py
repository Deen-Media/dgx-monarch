"""The probes of A11: an expert layer with a part of its memory traffic taken away.

Nothing here gives a result that may be used. The numbers are wrong on purpose;
only the time says something.
"""
from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace

import torch
from torch import Tensor

from dgx_monarch.engine.kernels import expert_layout as layout
from dgx_monarch.engine.kernels import experts_bf16, unpack
from dgx_monarch.engine.kernels.expert_layout import ExpertShape, TileTable
from dgx_monarch.engine.kernels.experts_bf16 import PieceBuffers, Weights
from dgx_monarch.engine.kernels.plain import ClampedGate

from . import kernel_cases as cases
from . import loads, probe_kernels
from .expert_layer import Layer, LayerCase

SHARED_EXPERTS = 2
MIB = 1 << 20
KEPT_MIDDLE_BYTES = 4 * MIB


def point_at(table: TileTable, experts: int) -> TileTable:
    """The same tiles with only the first ``experts`` experts behind them."""
    return replace(table, expert=table.expert % experts)


class SharedExperts(Layer):
    """A ``bf16`` layer in which every tile uses the same two experts, so that their weights stay in the cache.

    With ``wrapped`` the last product also reads the middle result from the same 4 MiB.
    """

    def __init__(self, case: LayerCase, device: str, wrapped: bool) -> None:
        if case.form != "bf16":
            raise ValueError("this probe is made for the bf16 form")
        super().__init__(case, device)
        self._wrapped = wrapped
        self._kept_rows = KEPT_MIDDLE_BYTES // (2 * case.shape.hidden)
        self._two = self.packed.part(0, SHARED_EXPERTS).inside()

    def run_bf16(self, given: tuple[Tensor, Tensor, Tensor], packed: cases.PackedHeads, out: Tensor,
                 after: Callable[[str], None]) -> None:
        """The steps of ``experts_bf16.run_piece`` in the same order, with other tables."""
        inputs, choice, share = given
        buffers, shape = self.buffers, self.case.shape
        if buffers is None:
            raise ValueError("this probe runs on the BF16 kernels")
        after("unpack")
        plan = layout.order_rows(choice, shape.experts_per_head)
        after("sort")
        rows, experts = plan.source.numel(), plan.offsets.numel() - 1

        def table(tile_rows: int) -> TileTable:
            made = layout.tile_table(plan.offsets, tile_rows, layout.tile_bound(rows, experts, tile_rows))
            return point_at(made, SHARED_EXPERTS)

        rows_in, numbers = buffers.rows_for(inputs, plan)
        after("gather")
        tiles = table(self.gate_up_tile.rows)
        experts_bf16.run_gate_up(buffers, tiles, self._two, self.gate_up_tile, shape, ClampedGate(), rows_in, numbers)
        after("gate_up")
        if self.down_tile.rows != self.gate_up_tile.rows:
            tiles = table(self.down_tile.rows)
        if self._wrapped:
            probe_kernels.run_down_wrapped(buffers, tiles, self._two, self.down_tile, shape, self._kept_rows)
        else:
            experts_bf16.run_down(buffers, tiles, self._two, self.down_tile, shape)
        after("down")
        experts_bf16.run_add_up(buffers.results, plan, share, out)
        after("add_up")


@dataclass(frozen=True)
class Spent:
    """What one pass took: on the GPU, and on the CPU to queue it.

    ``kept_ahead`` says that the GPU never ran out of queued work. Without that the
    GPU time holds waiting for the CPU and says nothing about memory.
    """

    gpu_ms: float
    queue_ms: float
    kept_ahead: bool


Batch = Sequence[Callable[[], object]]


class HeldQueue:
    """Times many small launches on the GPU alone.

    Triton may need longer to start a kernel than the kernel needs to run. So the GPU first
    gets large products to work on, the launches are queued behind them, and only the time
    from the end of the products to the end of the launches counts.
    """

    def __init__(self, device: str) -> None:
        self._square = torch.full((4096, 4096), 1e-3, device=device)
        self._product = torch.empty_like(self._square)
        self.rounds = 8

    def __call__(self, batch: Batch) -> Spent:
        """Queue and time one batch. It must be small enough for the driver's queue."""
        before, after = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        for _ in range(self.rounds):
            torch.mm(self._square, self._square, out=self._product)
        before.record()
        start = time.perf_counter()
        for start_kernel in batch:
            start_kernel()
        after.record()
        queue_ms = (time.perf_counter() - start) * 1000.0
        ahead = not before.query()
        torch.cuda.synchronize()
        return Spent(before.elapsed_time(after), queue_ms, ahead)


class UnpackGroups:
    """The 4-bit unpack pass of a whole layer, two experts a launch, always into the same 8 MiB.

    If written data stays in the chip's cache until it is overwritten, almost nothing goes out
    to memory. ``reads`` follow each launch: 10 MiB of other memory, another place each time.
    """

    GROUP = 2
    READ_BYTES = 10 * MIB
    OTHER_BYTES = 1000 * MIB
    LAUNCHES_AT_ONCE = 256

    def __init__(self, seed: int, device: str, clock: Callable[[Batch], Spent],
                 shape: ExpertShape = ExpertShape()) -> None:
        self._clock = clock
        experts = shape.heads * shape.experts_per_head
        packed = cases.packed_heads("fp4", shape, shape.heads, seed + 1, device)
        if packed.gate_up_blocks is None or packed.down_blocks is None:
            raise ValueError("4-bit weights without block scales")
        self.place = torch.empty(self.GROUP * 2 * shape.hidden * shape.width, dtype=torch.bfloat16, device=device)
        self.unpacks: list[Callable[[], object]] = []
        for codes, blocks, rows, width in ((packed.gate_up, packed.gate_up_blocks, 2 * shape.hidden, shape.width),
                                           (packed.down, packed.down_blocks, shape.width, shape.hidden)):
            out = self.place[:self.GROUP * rows * width].view(self.GROUP, rows, width)
            for first in range(0, experts, self.GROUP):
                group = slice(first, first + self.GROUP)
                self.unpacks.append(self._unpack(codes[group], blocks[group], out))
        other = torch.zeros(self.OTHER_BYTES // 4, device=device)
        cell = torch.empty((), device=device)
        parts = other.split(self.READ_BYTES // 4)
        self.reads = [self._read(parts[number % len(parts)], cell) for number in range(len(self.unpacks))]

    @staticmethod
    def _unpack(codes: Tensor, blocks: Tensor, out: Tensor) -> Callable[[], object]:
        return lambda: unpack.widen(codes, blocks, out)

    @staticmethod
    def _read(part: Tensor, cell: Tensor) -> Callable[[], object]:
        return lambda: torch.sum(part, dim=0, out=cell)

    @staticmethod
    def planned_bytes(shape: ExpertShape = ExpertShape()) -> int:
        """Packed weights, the small buffer, the other memory and the products that hold the queue."""
        return (cases.packed_bytes("fp4", shape, shape.heads) + UnpackGroups.GROUP * 4 * shape.hidden * shape.width
                + UnpackGroups.OTHER_BYTES + 2 * 4096 * 4096 * 4)

    def __call__(self, unpacks: bool, reads: bool) -> Spent:
        """One pass over the whole layer with either kind of work or both, in turn."""
        kinds = ([self.unpacks] if unpacks else []) + ([self.reads] if reads else [])
        work = [launch for step in zip(*kinds, strict=True) for launch in step]
        size = self.LAUNCHES_AT_ONCE
        spent = [self._clock(work[first:first + size]) for first in range(0, len(work), size)]
        return Spent(sum(part.gpu_ms for part in spent), sum(part.queue_ms for part in spent),
                     all(part.kept_ahead for part in spent))


class GateUpAlone:
    """Gate and up of a layer by itself, with any number of made-up inputs, for the second session.

    One head of BF16 experts and rows is made and used for all eight. With ``summed`` the block
    ends in one small sum instead of the scales, the activation and the store.
    """

    def __init__(self, width: int, tokens: int, seed: int, device: str, summed: bool,
                 shape: ExpertShape = ExpertShape()) -> None:
        self.shape = shape = replace(shape, width=width)
        self.tile = layout.GATE_UP_BF16[0]
        choice = loads.make_choice("even", 1, tokens, shape.experts_per_head, shape.chosen, seed + 2, device)
        plan = layout.order_rows(choice, shape.experts_per_head)
        rows, experts = plan.source.numel(), shape.experts_per_head
        self.table = layout.tile_table(plan.offsets, self.tile.rows,
                                       layout.tile_bound(rows, experts, self.tile.rows))
        source = torch.Generator(device).manual_seed(seed)

        def normal(*size: int) -> Tensor:
            return torch.randn(*size, generator=source, dtype=torch.bfloat16, device=device)

        scales = torch.full((experts, 2 * shape.hidden), width**-0.5, device=device)
        none = torch.empty(0, device=device)
        self.weights = Weights("bf16", normal(experts, 2 * shape.hidden, width), scales, none, none)
        size = rows + self.tile.rows
        self.rows = normal(size, width)
        self.buffers = PieceBuffers(numbers=none, middle=torch.empty(
            0 if summed else size, shape.hidden, dtype=torch.bfloat16, device=device), results=none)
        blocks = self.table.expert.numel() * (shape.hidden // self.tile.cols)
        self.sums = torch.zeros(blocks, device=device) if summed else None

    @staticmethod
    def planned_bytes(width: int, tokens: int, shape: ExpertShape = ExpertShape()) -> int:
        """Weights and inputs of one head and its middle result."""
        rows = shape.rows(tokens, 1) + 128
        return 2 * (shape.experts_per_head * 2 * shape.hidden * width + rows * (width + shape.hidden)) + rows * 48

    @property
    def steps(self) -> int:
        """Times a block goes round its loop."""
        return self.shape.width // self.tile.inner

    def blocks(self) -> int:
        """Blocks of a whole layer that have rows."""
        return int((self.table.count > 0).sum()) * (self.shape.hidden // self.tile.cols) * self.shape.heads

    def __call__(self) -> None:
        """Run a layer's worth of gate and up."""
        for _ in range(self.shape.heads):
            if self.sums is None:
                experts_bf16.run_gate_up(self.buffers, self.table, self.weights, self.tile, self.shape,
                                         ClampedGate(), self.rows, None)
            else:
                probe_kernels.run_gate_up_summed(self.rows, self.table, self.weights, self.tile, self.shape,
                                                 self.sums)
