"""All experts of one layer on one Spark, in pieces of whole heads, for A5, A6, A9 and A10.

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
from dgx_monarch.engine.kernels.expert_layout import ExpertShape, Tile

from . import kernel_cases as cases
from . import loads
from .layer_path import route

# Name of each form: the packed kind in memory, and whether the INT8 kernel runs it.
FORMS: dict[str, tuple[str, bool]] = {
    "bf16": ("bf16", False),
    "fp4-pass": ("fp4", False),
    "fp4-inside": ("fp4", False),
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
UNPACKED_BYTES = {"fp4-pass": 2, "int8-pass": 2, "fast-from-fp4": 1, "w4a8-pass": 1, "fast-w4a8-pass": 1}


@dataclass(frozen=True)
class LayerCase:
    """One setting of a layer run."""

    form: str
    tokens: int
    heads_per_piece: int
    load: str
    seed: int
    gate_up_tile: Tile | None = None
    down_tile: Tile | None = None
    shape: ExpertShape = cases.EXPERTS

    def __post_init__(self) -> None:
        if self.form not in FORMS:
            raise ValueError(f"unknown form {self.form!r}")
        if self.shape.heads % self.heads_per_piece:
            raise ValueError("the pieces must divide the heads")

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
        """Gate and up tile and down tile: the given ones, or the first candidates."""
        if self.fast:
            first: tuple[Tile, ...] = layout.GATE_UP_INT8_TURNED if self.turns_inputs else layout.GATE_UP_INT8
            return self.gate_up_tile or first[0], self.down_tile or layout.DOWN_INT8[0]
        first = layout.GATE_UP_BF16_TURNED if self.turns_inputs else layout.GATE_UP_BF16
        return self.gate_up_tile or first[0], self.down_tile or layout.DOWN_BF16[0]

    @property
    def rows(self) -> int:
        """Routed rows of the whole layer."""
        return self.shape.rows(self.tokens)

    def settings(self) -> dict[str, Any]:
        """What the record says."""
        gate_up, down = self.tiles
        return {"form": self.form, "tokens": self.tokens, "rows": self.rows, "load": self.load,
                "heads_per_piece": self.heads_per_piece, "gate_up_tile": gate_up.label(), "down_tile": down.label(),
                "sign_table": self.sign_table}

    def memory(self) -> dict[str, int]:
        """Bytes of every buffer, so that the plan and the record agree."""
        shape, spare = self.shape, max(tile.rows for tile in self.tiles)
        rows, values = shape.rows(self.tokens, self.heads_per_piece), shape.heads * self.tokens * shape.width
        experts = self.heads_per_piece * shape.experts_per_head
        expert_values = experts * 3 * shape.width * shape.hidden
        piece = (experts_int8.Int8Buffers.planned_bytes(shape, self.tokens, self.heads_per_piece, spare,
                                                        self.tiles[0].cols) if self.fast
                 else experts_bf16.PieceBuffers.planned_bytes(shape, rows, spare))
        wide = UNPACKED_BYTES.get(self.form, 0) * expert_values
        return {"weights": cases.packed_bytes(self.kind, shape, shape.heads), "inputs": values * 2,
                "results": values * 4, "turned inputs": values * 2 if self.turns_inputs else 0,
                "choice and share": shape.heads * self.tokens * shape.chosen * 8, "piece": piece, "unpacked": wide,
                "sorting": rows * 48}


class Layer:
    """Buffers and weights of one ``LayerCase``; call it to run the layer once."""

    def __init__(self, case: LayerCase, device: str) -> None:
        shape = case.shape
        self.case = case
        self.gate_up_tile, self.down_tile = case.tiles
        spare = max(self.gate_up_tile.rows, self.down_tile.rows)
        experts = case.heads_per_piece * shape.experts_per_head
        self.packed = cases.packed_heads(case.kind, shape, shape.heads, case.seed + 1, device)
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
        else:
            self.buffers = experts_bf16.PieceBuffers.allocate(shape, shape.rows(case.tokens, case.heads_per_piece),
                                                              spare, device)
        if case.form.endswith("-pass"):
            self.wide = cases.WideBuffers.allocate(case.kind, shape, experts, device)
        if case.form == "fast-from-fp4":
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
        return tuple(tensor for tensor in held if tensor is not None)

    def _whole_weights(self, packed: cases.PackedHeads) -> experts_int8.Int8Weights:
        """INT8 weights of a piece, rounded from 4-bit first if the form asks for it."""
        if self.rounded is None:
            return packed.whole(self.case.sign_table)
        if packed.gate_up_blocks is None or packed.down_blocks is None:
            raise ValueError("4-bit weights without block scales")
        unpack.round_fp4(packed.gate_up, packed.gate_up_blocks, self.rounded.gate_up, self.rounded.gate_up_scale)
        unpack.round_fp4(packed.down, packed.down_blocks, self.rounded.down, self.rounded.down_scale)
        return self.rounded

    def __call__(self, after: Callable[[str], None] = lambda stage: None) -> Tensor:
        """Run every piece and return the FP32 results ``[heads, tokens, width]``."""
        case, shape = self.case, self.case.shape
        for head in range(shape.heads):
            route(self.inputs[head], self.router, shape.chosen, ROUTER_ROWS)
        after("route")
        inputs = self.inputs
        if self.turned is not None:
            inputs = unpack.turn_inputs(self.inputs, self.turned)
            after("turn_inputs")
        for first in range(0, shape.heads, case.heads_per_piece):
            heads = slice(first, first + case.heads_per_piece)
            packed = self.packed.part(first * shape.experts_per_head, case.heads_per_piece * shape.experts_per_head)
            given = inputs[heads], self.choice[heads], self.share[heads]
            tiles = self.gate_up_tile, self.down_tile
            if self.wide is not None:
                packed = self.wide.fill(packed)
            if self.whole_buffers is not None:
                whole = self._whole_weights(packed)
                after("unpack")
                experts_int8.run_piece(*given, whole, self.whole_buffers, self.out[heads], *tiles, shape=shape,
                                       setting=cases.GATE, after=after)
            elif self.buffers is not None:
                weights = packed.inside()
                after("unpack")
                experts_bf16.run_piece(*given, weights, self.buffers, self.out[heads], *tiles, shape=shape,
                                       setting=cases.GATE, after=after)
        return self.out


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


def candidates(case: LayerCase) -> list[LayerCase]:
    """The case with every gate and up tile, then with every down tile, one changed at a time."""
    gates: tuple[Tile, ...]
    downs: tuple[Tile, ...]
    if case.fast:
        gates = layout.GATE_UP_INT8_TURNED if case.turns_inputs else layout.GATE_UP_INT8
        downs = layout.DOWN_INT8
    else:
        gates = layout.GATE_UP_BF16_TURNED if case.turns_inputs else layout.GATE_UP_BF16
        downs = layout.DOWN_BF16
    return [replace(case, gate_up_tile=tile) for tile in gates] + [replace(case, down_tile=tile) for tile in downs[1:]]
