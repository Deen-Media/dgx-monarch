"""The kernels the Layer Rig can run, by the name on their card.

The engine's own kernels are here, with the cards and tiles of the engine, so that the
rig times what the product runs. Beside them are stand-ins that need nothing
but torch: right in shape and arithmetic, not meant to be quick. With them the
rig can run before a kernel is ready. Another kernel joins by a table of its own:

    KERNELS = {"my-experts": RigKernel(CARD, build)}      # --table my.module:KERNELS

``build(shape, heads, device)`` is called once, allocates what the kernel needs for
pieces of ``heads`` heads, and returns the function the rig calls:

    attention(query [R, Hq, D], key [S, Hk, D], value [S, Hk, D], sink [Hq]) -> [R, Hq, D], BF16
    experts(inputs [h, S, W], choice [h, S, top], share [h, S, top], packed) -> [h, S, W], FP32
    streams: a ``StreamKernel``, the pass between two sublayers and the way to balance its tables

``packed`` is a ``PackedHeads``: the piece's experts as they lie in a slot. An
experts function may return the same buffer at every call.
"""
from __future__ import annotations

import functools
import importlib
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor

from dgx_monarch.engine.kernels import (
    attention_bf16,
    attention_int8,
    expert_layout,
    experts_bf16,
    experts_int8,
    streams,
    unpack,
)
from dgx_monarch.engine.kernels.card import KernelCard, card_table
from dgx_monarch.engine.kernels.expert_groups import GroupedWeights, Grouping, GroupRoom
from dgx_monarch.engine.kernels.expert_layout import ExpertShape
from dgx_monarch.engine.kernels.packing import widen_fp4
from dgx_monarch.engine.kernels.plain import attention_plain, clamped_gate, piece_plain

from . import stream_cases
from .kernel_cases import GATE, PackedHeads, WideBuffers
from .shapes import RigShape

ROWS_PER_PRODUCT = 8192  # keeps the stand-in's middle result small for an expert with very many rows
Kernel = Any  # a function, or a ``StreamKernel`` for the streams
Build = Callable[[RigShape, int, torch.device], Kernel]


@dataclass(frozen=True)
class RigKernel:
    """A card and the function that makes the kernel ready for a shape."""

    card: KernelCard
    build: Build


def expert_shape(shape: RigShape) -> ExpertShape:
    """Return the sizes of one Spark's experts in the kernels' own form."""
    return ExpertShape(width=shape.expert_width, hidden=shape.expert_hidden, experts_per_head=shape.experts_per_head,
                       chosen=shape.chosen, heads=shape.heads_each)


def result_scales(shape: RigShape, device: torch.device) -> tuple[Tensor, Tensor]:
    """Return FP32 output scales that keep random weights at a sensible size.

    INT8 files carry such scales, and the rig reads those bytes too. But random
    bytes are no usable FP32 numbers, so the kernels are given these instead.
    """
    value = 5e-4 if shape.weights == "int8" else 1e-4
    return (torch.full((shape.experts, 2 * shape.expert_hidden), value, device=device),
            torch.full((shape.experts, shape.expert_width), value, device=device))


def layer_weights(shape: RigShape, data: Tensor, scales: tuple[Tensor, Tensor]) -> PackedHeads:
    """View one layer's bytes as the experts of all heads of this Spark. Nothing is copied."""
    parts, start = {}, 0
    for name, size in shape.weight_parts.items():
        parts[name] = data[start:start + size]
        start += size
    gate_rows = (shape.experts, 2 * shape.expert_hidden)
    down_rows = (shape.experts, shape.expert_width)
    if shape.weights == "int8":
        return PackedHeads("int8", parts["gate_up"].view(torch.int8).view(*gate_rows, shape.expert_width),
                           parts["down"].view(torch.int8).view(*down_rows, shape.expert_hidden), *scales, None, None)
    return PackedHeads("fp4", parts["gate_up"].view(*gate_rows, shape.expert_width // 2),
                       parts["down"].view(*down_rows, shape.expert_hidden // 2), *scales,
                       parts["gate_up_scale"].view(*gate_rows, -1), parts["down_scale"].view(*down_rows, -1))


def _widened(packed: PackedHeads, expert: int) -> tuple[Tensor, Tensor]:
    if packed.gate_up_blocks is None or packed.down_blocks is None:
        return packed.gate_up[expert].to(torch.bfloat16), packed.down[expert].to(torch.bfloat16)
    return (widen_fp4(packed.gate_up[expert], packed.gate_up_blocks[expert]),
            widen_fp4(packed.down[expert], packed.down_blocks[expert]))


def _stand_in_experts(shape: RigShape, piece: int, device: torch.device) -> Kernel:
    def experts(inputs: Tensor, choice: Tensor, share: Tensor, packed: PackedHeads) -> Tensor:
        heads, tokens, chosen = choice.shape
        total = torch.zeros(inputs.shape, dtype=torch.float32, device=device)
        for head in range(heads):
            order = torch.argsort(choice[head].reshape(-1), stable=True)
            counts = torch.bincount(choice[head].reshape(-1), minlength=shape.experts_per_head).tolist()
            sorted_rows = inputs[head][order // chosen]
            ranked = torch.empty((tokens * chosen, inputs.shape[-1]), dtype=torch.bfloat16, device=device)
            start = 0
            for number, count in enumerate(counts):
                if not count:
                    continue
                expert = head * shape.experts_per_head + number
                gate_up, down = _widened(packed, expert)
                for first in range(start, start + count, ROWS_PER_PRODUCT):
                    cut = slice(first, min(first + ROWS_PER_PRODUCT, start + count))
                    wide = (sorted_rows[cut] @ gate_up.T) * packed.gate_up_scale[expert]
                    gate, up = wide.chunk(2, dim=-1)
                    middle = clamped_gate(gate, up, GATE).to(torch.bfloat16)
                    ranked[order[cut]] = ((middle @ down.T) * packed.down_scale[expert]).to(torch.bfloat16)
                start += count
            for rank in range(chosen):  # in a fixed order, in FP32
                total[head] += ranked.view(tokens, chosen, -1)[:, rank].float().mul_(share[head, :, rank, None])
        return total

    return experts


def _plain_experts(shape: RigShape, piece: int, device: torch.device) -> Kernel:
    def experts(inputs: Tensor, choice: Tensor, share: Tensor, packed: PackedHeads) -> Tensor:
        pairs = [_widened(packed, expert) for expert in range(packed.gate_up.shape[0])]
        gate_up = torch.stack([pair[0] for pair in pairs]).float() * packed.gate_up_scale[..., None]
        down = torch.stack([pair[1] for pair in pairs]).float() * packed.down_scale[..., None]
        return piece_plain(inputs, choice, share, gate_up, down, GATE)

    return experts


def _experts_bf16(first_widen: bool) -> Build:
    """The BF16 kernel with the tiles that the engine uses for the form in which it reads the weights."""
    def build(shape: RigShape, piece: int, device: torch.device) -> Kernel:
        sizes = expert_shape(shape)
        turned = shape.weights == "int8" and not first_widen
        spare = max(tile.rows for tile in expert_layout.tiles_bf16("bf16" if first_widen else shape.weights))
        buffers = experts_bf16.PieceBuffers.allocate(sizes, sizes.rows(shape.tokens, piece), spare, device)
        out = torch.empty((piece, shape.tokens, sizes.width), dtype=torch.float32, device=device)
        inputs_turned = torch.empty((piece, shape.tokens, sizes.width), dtype=torch.bfloat16, device=device)
        experts_held = piece * sizes.experts_per_head
        wide = WideBuffers.allocate(shape.weights, sizes, experts_held, str(device)) if first_widen else None

        def experts(inputs: Tensor, choice: Tensor, share: Tensor, packed: PackedHeads) -> Tensor:
            weights = (packed if wide is None else wide.fill(packed)).inside()
            given = unpack.turn_inputs(inputs, inputs_turned, experts_bf16.CARD_INSIDE.turn) if turned else inputs
            experts_bf16.run_piece(given, choice, share, weights, buffers, out, shape=sizes, setting=GATE)
            return out

        return experts

    return build


def _experts_bf16_groups(grouping: Grouping) -> Build:
    """The BF16 kernel on weights that are unpacked a few experts at a time. Turned INT8 is turned back there."""
    def build(shape: RigShape, piece: int, device: torch.device) -> Kernel:
        sizes = expert_shape(shape)
        spare = max(tile.rows for tile in expert_layout.tiles_bf16("bf16"))
        buffers = experts_bf16.PieceBuffers.allocate(sizes, sizes.rows(shape.tokens, piece), spare, device)
        room = GroupRoom.allocate(grouping, sizes, piece * sizes.experts_per_head, torch.bfloat16, device)
        out = torch.empty((piece, shape.tokens, sizes.width), dtype=torch.float32, device=device)

        def experts(inputs: Tensor, choice: Tensor, share: Tensor, packed: PackedHeads) -> Tensor:
            experts_bf16.run_piece(inputs, choice, share, GroupedWeights(packed.inside(), room), buffers, out,
                                   shape=sizes, setting=GATE)
            return out

        return experts

    return build


def _experts_int8_turned(shape: RigShape, piece: int, device: torch.device, grouping: Grouping | None = None
                         ) -> Kernel:
    if shape.weights != "int8":
        raise ValueError("the INT8 experts need a shape with INT8 weights")
    sizes, table = expert_shape(shape), experts_int8.CARD_TURNED.turn
    gate_tile, down_tile = expert_layout.tiles_int8(table)
    buffers = experts_int8.Int8Buffers.allocate(sizes, shape.tokens, piece, max(gate_tile.rows, down_tile.rows),
                                                gate_tile.cols, device)
    out = torch.empty((piece, shape.tokens, sizes.width), dtype=torch.float32, device=device)
    turned = torch.empty((piece, shape.tokens, sizes.width), dtype=torch.bfloat16, device=device)
    room = None if grouping is None else GroupRoom.allocate(grouping, sizes, piece * sizes.experts_per_head,
                                                            torch.int8, device)

    def experts(inputs: Tensor, choice: Tensor, share: Tensor, packed: PackedHeads) -> Tensor:
        weights = packed.whole(table) if room is None else GroupedWeights(packed.inside(), room)
        experts_int8.run_piece(unpack.turn_inputs(inputs, turned, table), choice, share, weights, buffers, out,
                               shape=sizes, setting=GATE)
        return out

    return experts


def _experts_int8_groups(grouping: Grouping) -> Build:
    return functools.partial(_experts_int8_turned, grouping=grouping)


def _attention(attend: Callable[..., tuple[Tensor, Tensor]]) -> Build:
    def build(shape: RigShape, piece: int, device: torch.device) -> Kernel:
        return lambda query, key, value, sink: attend(query, key, value, sink)[0]

    return build


def _streams(name: str) -> Build:
    return lambda shape, piece, device: stream_cases.KERNELS[name]


def _plain_attention(query: Tensor, key: Tensor, value: Tensor, sink: Tensor) -> tuple[Tensor, Tensor]:
    result, log_sum = attention_plain(query, key, value, sink)
    return result.to(torch.bfloat16), log_sum


def _card(name: str, part: str, arithmetic: str, twin: str) -> KernelCard:
    return KernelCard(name=name, part=part, shapes="the sizes of the rig's shape", formats=("int8", "fp4"),
                      arithmetic=arithmetic, twin=twin, row_multiple=0, settings={})


# The kernels that unpack a few experts at a time, and how to build one for other groups than the usual ones.
GROUPED = {experts_bf16.CARD_GROUPS.name: _experts_bf16_groups,
           experts_int8.CARD_TURNED_GROUPS.name: _experts_int8_groups}
KERNELS = {kernel.card.name: kernel for kernel in (
    RigKernel(attention_bf16.CARD, _attention(attention_bf16.attend)),
    RigKernel(attention_int8.CARD, _attention(attention_int8.attend)),
    RigKernel(experts_bf16.CARD_INSIDE, _experts_bf16(first_widen=False)),
    RigKernel(experts_bf16.CARD_PASS, _experts_bf16(first_widen=True)),
    RigKernel(experts_bf16.CARD_GROUPS, _experts_bf16_groups(Grouping())),
    RigKernel(experts_int8.CARD_TURNED, _experts_int8_turned),
    RigKernel(experts_int8.CARD_TURNED_GROUPS, _experts_int8_groups(Grouping())),
    RigKernel(_card("standin-experts", "experts", "BF16, two torch products per expert, INT8 not turned back",
                    "plain.piece_plain"), _stand_in_experts),
    RigKernel(_card("plain-attention", "attention", "FP32, for small sizes only", "plain.attention_plain"),
              _attention(_plain_attention)),
    RigKernel(_card("plain-experts", "experts", "FP32, for small sizes only", "plain.piece_plain"), _plain_experts),
    *(RigKernel(card, _streams(card.name)) for card in streams.CARDS.values()),
    RigKernel(_card("standin-streams", "streams", "FP32 torch products, state in BF16", "streams_plain.cross_plain"),
              _streams("standin-streams")),
    RigKernel(_card("plain-streams", "streams", "FP32, for small sizes only", "streams_plain.cross_plain"),
              _streams("plain-streams")),
)}


def kernel_table(extra: list[str] | None = None) -> dict[str, RigKernel]:
    """Return the kernels above and those of every ``module:name`` in ``extra``, by card name."""
    kernels = list(KERNELS.values())
    for place in extra or []:
        module, _, name = place.partition(":")
        if not name:
            raise ValueError(f"a table is given as module:name, not {place!r}")
        kernels.extend(getattr(importlib.import_module(module), name).values())
    card_table(kernel.card for kernel in kernels)  # refuses two cards of one name
    return {kernel.card.name: kernel for kernel in kernels}


def pick(table: Mapping[str, RigKernel], name: str, part: str) -> RigKernel:
    """Return the kernel of that name; refuse one that does another part's work."""
    kernel = table.get(name)
    if kernel is None or kernel.card.part != part:
        known = ", ".join(sorted(other for other, found in table.items() if found.card.part == part))
        raise ValueError(f"{name!r} is no kernel for {part}; there are {known}")
    return kernel


def regrouped(kernel: RigKernel, grouping: Grouping) -> RigKernel:
    """The same kernel with other groups of experts."""
    make = GROUPED.get(kernel.card.name)
    if make is None:
        raise ValueError(f"{kernel.card.name!r} does not unpack in groups; there are {', '.join(GROUPED)}")
    return RigKernel(kernel.card, make(grouping))
