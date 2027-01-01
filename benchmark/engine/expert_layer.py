"""All experts of one layer on one Spark, in pieces of whole heads, for A5, A6 and A9 to A12.

One call does what the engine will do in a layer: route, sort, gather, unpack
where the form asks for it, both products and the sum. The router is made up
(one product and a top 8) and its answer is thrown away: the experts that are
used come from ``loads.py``, so that the load is known.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from itertools import pairwise
from typing import Any

import torch
from torch import Tensor

from dgx_monarch.engine.kernels import expert_layout as layout
from dgx_monarch.engine.kernels import experts_bf16, experts_int8, packing, unpack
from dgx_monarch.engine.kernels.expert_groups import GroupedWeights, Grouping, GroupRoom
from dgx_monarch.engine.kernels.expert_layout import ExpertShape, Tile
from dgx_monarch.engine.weights.buffers import HostBuffer, pinned_refusal

from . import gathered_rows, loads
from . import kernel_cases as cases
from .layer_path import route

# Name of each form: the packed kind in memory, and whether the INT8 kernel runs it.
FORMS: dict[str, tuple[str, bool]] = {
    "bf16": ("bf16", False),
    "fp4-pass": ("fp4", False),
    "fp4-inside": ("fp4", False),
    "nvfp4-pass": (cases.PUBLISHED, False),
    "nvfp4-inside": (cases.PUBLISHED, False),
    "int8-pass": ("int8", False),
    "int8-inside": ("int8", False),
    "w4a8-pass": ("w4a8", False),
    "w4a8-inside": ("w4a8", False),
    "fast": ("int8", True),
    "fast-turned": ("int8", True),
    "fast-from-fp4": ("fp4", True),
    "fast-w4a8-pass": ("w4a8", True),
    "fast-w4a8-inside": ("w4a8", True),
}
ROUTER_ROWS = 4096
# Bytes for each weight of a piece that a separate pass writes.
UNPACKED_BYTES = {"fp4-pass": 2, "nvfp4-pass": 2, "int8-pass": 2, "fast-from-fp4": 1, "w4a8-pass": 1, "fast-w4a8-pass": 1}
# The forms whose weights can be unpacked a few experts at a time, and the type the products then read. Two of them
# need no unpacking and are copied: that brings the bytes of a slot into GPU memory, each of them once.
GROUPED = {"fp4-pass": torch.bfloat16, "nvfp4-pass": torch.bfloat16, "int8-pass": torch.bfloat16,
           "int8-inside": torch.int8, "w4a8-pass": torch.int8,
           "fast": torch.int8, "fast-turned": torch.int8, "fast-from-fp4": torch.int8, "fast-w4a8-pass": torch.int8}
ON_GPU = "gpu"  # where torch keeps its GPU memory; the other places are the kinds of a drive slot


@dataclass(frozen=True)
class LayerCase:
    """One setting of a layer run.

    With ``gathered`` gate and up read a sorted copy of the rows, as they did before the engine read
    rows by number. ``weights_in`` is where the packed weights lie: in the
    GPU's own memory, or in one of the kinds of memory that the engine's drive slots use. With
    ``groups`` the weights are unpacked a few experts at a time instead of a whole piece.
    """

    form: str
    tokens: int
    heads_per_piece: int
    load: str
    seed: int
    gate_up_tile: Tile | None = None
    down_tile: Tile | None = None
    shape: ExpertShape = cases.EXPERTS
    gathered: bool = False
    weights_in: str = ON_GPU
    groups: Grouping | None = None

    def __post_init__(self) -> None:
        if self.form not in FORMS:
            raise ValueError(f"unknown form {self.form!r}")
        if self.shape.heads % self.heads_per_piece:
            raise ValueError("the pieces must divide the heads")
        if self.groups is not None and self.form not in GROUPED:
            raise ValueError(f"the form {self.form} has no separate unpacking; there are {', '.join(GROUPED)}")
        if self.weights_in == "pinned" and self.form not in UNPACKED_BYTES and self.groups is None:
            raise pinned_refusal(f"The form {self.form}")

    @property
    def kind(self) -> str:
        """How the weights lie in memory."""
        return FORMS[self.form][0]

    @property
    def fast(self) -> bool:
        """Whether the INT8 kernel runs this form."""
        return FORMS[self.form][1]

    @property
    def turns_inputs(self) -> bool:
        """Whether the turn of the weight file is moved to the inputs."""
        return self.form in ("int8-inside", "fast-turned") or self.kind == "w4a8"

    @property
    def sign_table(self) -> str:
        """The sign table the packed weights are turned with, or ``none``."""
        return packing.FILE_TURN if self.turns_inputs or self.form == "int8-pass" else "none"

    @property
    def tiles(self) -> tuple[Tile, Tile]:
        """Gate and up tile and down tile: the given ones, or those the engine uses for the form."""
        usual = layout.tiles_int8(self.sign_table) if self.fast else layout.tiles_bf16(self.read_as)
        return self.gate_up_tile or usual[0], self.down_tile or usual[1]

    @property
    def read_as(self) -> str:
        """The form in which the product kernels themselves read the weights, after a separate pass if there is one."""
        return {"fp4-pass": "bf16", "nvfp4-pass": "bf16", "int8-pass": "bf16", "w4a8-pass": "int8"}.get(self.form, self.kind)

    @property
    def rows(self) -> int:
        """Routed rows of the whole layer."""
        return self.shape.rows(self.tokens)

    def settings(self) -> dict[str, Any]:
        """What the record says."""
        gate_up, down = self.tiles
        return {"form": self.form, "tokens": self.tokens, "rows": self.rows, "load": self.load,
                "heads_per_piece": self.heads_per_piece, "gate_up_tile": gate_up.label(), "down_tile": down.label(),
                "sign_table": self.sign_table, "rows_read": "gathered" if self.gathered else "by number",
                "weights_in": self.weights_in, "groups": None if self.groups is None else vars(self.groups)}

    def room(self, experts: int, device: str) -> GroupRoom | None:
        """The small buffers for pieces of ``experts`` experts, or None for a form that is unpacked as a whole."""
        if self.groups is None:
            return None
        return GroupRoom.allocate(self.groups, self.shape, experts, GROUPED[self.form], device,
                                  rounds=self.form == "fast-from-fp4")

    def memory(self) -> dict[str, int]:
        """Bytes of every buffer, so that the plan and the record agree."""
        shape, spare = self.shape, max(tile.rows for tile in self.tiles)
        rows, values = shape.rows(self.tokens, self.heads_per_piece), shape.heads * self.tokens * shape.width
        experts = self.heads_per_piece * shape.experts_per_head
        expert_values = experts * 3 * shape.width * shape.hidden
        piece = (experts_int8.Int8Buffers.planned_bytes(shape, self.tokens, self.heads_per_piece, spare,
                                                        self.tiles[0].cols) if self.fast
                 else experts_bf16.PieceBuffers.planned_bytes(shape, rows, spare))
        if self.gathered:
            piece += gathered_rows.copy_bytes(rows + spare, shape.width, self.fast)
        wide = UNPACKED_BYTES.get(self.form, 0) * expert_values
        if self.groups is not None:
            wide = GroupRoom.planned_bytes(self.groups, shape, experts, GROUPED[self.form],
                                           rounds=self.form == "fast-from-fp4")
        return {"weights": cases.packed_bytes(self.kind, shape, shape.heads), "inputs": values * 2,
                "results": values * 4, "turned inputs": values * 2 if self.turns_inputs else 0,
                "choice and share": shape.heads * self.tokens * shape.chosen * 8, "piece": piece, "unpacked": wide,
                "sorting": rows * 48}


class Layer:
    """Buffers and weights of one ``LayerCase``; call it to run the layer once."""

    def __init__(self, case: LayerCase, device: str) -> None:
        self.case = case
        self.slots: list[HostBuffer] = []
        try:
            self._allocate(device)
        except BaseException:  # nobody gets this layer, so nobody else can close it
            cases.free_unfinished(self.slots, device)
            raise

    def _allocate(self, device: str) -> None:
        case, shape = self.case, self.case.shape
        self.gate_up_tile, self.down_tile = case.tiles
        spare = max(self.gate_up_tile.rows, self.down_tile.rows)
        experts = case.heads_per_piece * shape.experts_per_head
        self.packed = cases.packed_heads(case.kind, shape, shape.heads, case.seed + 1, device)
        if case.weights_in != ON_GPU:
            self.packed, self.slots = cases.in_slots(self.packed, case.weights_in, device)
        self.inputs = cases.expert_inputs(shape, shape.heads, case.tokens, case.seed, device)
        self.turned = torch.empty_like(self.inputs) if case.turns_inputs else None
        self.choice = loads.make_choice(case.load, shape.heads, case.tokens, shape.experts_per_head, shape.chosen,
                                        case.seed + 2, device)
        self.share = loads.make_share(self.choice, case.seed + 3)
        source = torch.Generator(device).manual_seed(case.seed + 4)
        self.router = torch.randn(shape.width, shape.experts_per_head, generator=source, dtype=torch.bfloat16,
                                  device=device)
        self.out = torch.empty(shape.heads, case.tokens, shape.width, dtype=torch.float32, device=device)
        self.buffers: experts_bf16.PieceBuffers | None = None
        self.whole_buffers: experts_int8.Int8Buffers | None = None
        self.wide: cases.WideBuffers | None = None
        self.rounded: experts_int8.Int8Weights | None = None
        if case.fast:
            self.whole_buffers = experts_int8.Int8Buffers.allocate(shape, case.tokens, case.heads_per_piece, spare,
                                                                   self.gate_up_tile.cols, device)
            if case.gathered:
                self.whole_buffers = gathered_rows.GatheredInt8(self.whole_buffers)
        else:
            self.buffers = experts_bf16.PieceBuffers.allocate(shape, shape.rows(case.tokens, case.heads_per_piece),
                                                              spare, device)
            if case.gathered:
                self.buffers = gathered_rows.GatheredPiece(self.buffers)
        self.room = case.room(experts, device)
        if case.form.endswith("-pass") and self.room is None:
            self.wide = cases.WideBuffers.allocate(case.kind, shape, experts, device)
        if case.form == "fast-from-fp4" and self.room is None:
            gate_rows, down_rows = (experts, 2 * shape.hidden), (experts, shape.width)
            self.rounded = experts_int8.Int8Weights(
                torch.empty(*gate_rows, shape.width, dtype=torch.int8, device=device),
                torch.empty(gate_rows, device=device),
                torch.empty(*down_rows, shape.hidden, dtype=torch.int8, device=device),
                torch.empty(down_rows, device=device), turn="none")

    def written(self) -> tuple[Tensor, ...]:
        """Every buffer that a run fills: working memory and the result."""
        held = [self.out, self.turned]
        for group in (self.buffers, self.whole_buffers, self.wide, self.rounded):
            if group is not None:
                held += [value for value in vars(group).values() if isinstance(value, Tensor)]
        if self.room is not None:
            held += [*self.room.spaces, *(self.room.scales or ())]
        return tuple(tensor for tensor in held if tensor is not None)

    def _grouped(self, packed: cases.PackedHeads, room: GroupRoom) -> GroupedWeights:
        return GroupedWeights(replace(packed.inside(), turn=self.case.sign_table), room)

    def _whole_weights(self, packed: cases.PackedHeads) -> experts_int8.Int8Weights | GroupedWeights:
        """INT8 weights of a piece, rounded from 4-bit first if the form asks for it."""
        if self.room is not None:
            return self._grouped(packed, self.room)
        if self.rounded is None:
            return packed.whole(self.case.sign_table)
        if packed.gate_up_blocks is None or packed.down_blocks is None:
            raise ValueError("4-bit weights without block scales")
        unpack.round_fp4(packed.kind, packed.gate_up, packed.gate_up_blocks, packed.gate_up_scale,
                         self.rounded.gate_up, self.rounded.gate_up_scale)
        unpack.round_fp4(packed.kind, packed.down, packed.down_blocks, packed.down_scale, self.rounded.down,
                         self.rounded.down_scale)
        return self.rounded

    def close(self) -> None:
        """Give slots back. Call it after the GPU has finished; the layer cannot run again."""
        for slot in self.slots:
            slot.free()
        self.slots = []

    def run_bf16(self, given: tuple[Tensor, Tensor, Tensor], packed: cases.PackedHeads, out: Tensor,
                 after: Callable[[str], None]) -> None:
        """One piece through the BF16 kernels; the probes of A11 put their own steps in its place."""
        if self.buffers is None:
            raise ValueError("this form runs on the INT8 kernels")
        weights = packed.inside() if self.room is None else self._grouped(packed, self.room)
        after("unpack")
        experts_bf16.run_piece(*given, weights, self.buffers, out, self.gate_up_tile, self.down_tile,
                               shape=self.case.shape, setting=cases.GATE, after=after)

    def __call__(self, after: Callable[[str], None] = lambda stage: None) -> Tensor:
        """Run every piece and return the FP32 results ``[heads, tokens, width]``."""
        shape = self.case.shape
        for head in range(shape.heads):
            route(self.inputs[head], self.router, shape.chosen, ROUTER_ROWS)
        after("route")
        inputs = self.inputs
        if self.turned is not None:
            inputs = unpack.turn_inputs(self.inputs, self.turned)
            after("turn_inputs")
        for first in range(0, shape.heads, self.case.heads_per_piece):
            self.piece(first, inputs, after)
        return self.out

    def piece(self, first: int, inputs: Tensor, after: Callable[[str], None] = lambda stage: None) -> None:
        """Run the piece that starts with the head ``first``. Turned weights need the turned inputs."""
        case, shape = self.case, self.case.shape
        heads = slice(first, first + case.heads_per_piece)
        packed = self.packed.part(first * shape.experts_per_head, case.heads_per_piece * shape.experts_per_head)
        given = inputs[heads], self.choice[heads], self.share[heads]
        if self.wide is not None:
            packed = self.wide.fill(packed)
        if self.whole_buffers is not None:
            whole = self._whole_weights(packed)
            after("unpack")
            experts_int8.run_piece(*given, whole, self.whole_buffers, self.out[heads], self.gate_up_tile,
                                   self.down_tile, shape=shape, setting=cases.GATE, after=after)
        else:
            self.run_bf16(given, packed, self.out[heads], after)


def stage_times(layer: Layer) -> dict[str, float]:
    """Milliseconds of each stage in one run, from GPU events, so that nothing waits in between."""
    marks = [("start", torch.cuda.Event(enable_timing=True))]
    marks[0][1].record()

    def after(stage: str) -> None:
        event = torch.cuda.Event(enable_timing=True)
        event.record()
        marks.append((stage, event))

    layer(after)
    torch.cuda.synchronize()
    spent: dict[str, float] = {}
    for (_, before), (stage, event) in pairwise(marks):
        spent[stage] = spent.get(stage, 0.0) + before.elapsed_time(event)
    return spent


def half_step(case: LayerCase) -> LayerCase:
    """The case with the tiles that take half as many inputs a step, so that two blocks fit on one unit."""
    gate_up = layout.GATE_UP_HALF_STEP_TURNED if case.turns_inputs else layout.GATE_UP_HALF_STEP
    return replace(case, gate_up_tile=gate_up, down_tile=layout.DOWN_HALF_STEP)


def tile_lists(case: LayerCase) -> tuple[tuple[Tile, ...], tuple[Tile, ...]]:
    """Every gate and up tile and every down tile that the case's kernels can be timed with."""
    if case.fast:
        return layout.GATE_UP_INT8_TURNED if case.turns_inputs else layout.GATE_UP_INT8, layout.DOWN_INT8
    return layout.GATE_UP_BF16_TURNED if case.turns_inputs else layout.GATE_UP_BF16, layout.DOWN_BF16


def first_form(case: LayerCase) -> LayerCase:
    """The case as A5 and A6 timed it first: the first tile of each list, and a sorted copy of the rows."""
    gates, downs = tile_lists(case)
    return replace(case, gate_up_tile=gates[0], down_tile=downs[0], gathered=True)


def candidates(case: LayerCase) -> list[LayerCase]:
    """The case with every gate and up tile, then with every other down tile, one changed at a time."""
    gates, downs = tile_lists(case)
    return [replace(case, gate_up_tile=tile) for tile in gates] + [
        replace(case, down_tile=tile) for tile in downs if tile != case.tiles[1]]
