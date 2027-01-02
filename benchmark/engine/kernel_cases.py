"""Sizes and random inputs of the kernel experiments."""
from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import dataclass

import torch
from torch import Tensor

from dgx_monarch.engine.formats.nvfp4 import place
from dgx_monarch.engine.kernels import experts_bf16, experts_int8, packing, unpack
from dgx_monarch.engine.kernels.expert_layout import ExpertShape
from dgx_monarch.engine.kernels.plain import ClampedGate
from dgx_monarch.engine.weights.buffers import HostBuffer

from .shapes import half_of

QUERY_HEADS, KEY_HEADS, HEAD_SIZE = 64, 8, 128
SINKS = (-10.0, 0.0, 10.0)
# The experts that are measured. The kernels have no sizes of their own.
EXPERTS = ExpertShape(width=512, hidden=2048, experts_per_head=256, chosen=8, heads=8)
GATE = ClampedGate(slope=1.702, limit=7.0)


@dataclass(frozen=True)
class Clip:
    """Token count of a clip size and the plan's cut between two Sparks.

    ``judged`` says whether the plan has marks for the time and memory of this size. The
    others are reported without a mark. Equal bytes are asked of every size.
    """

    name: str
    tokens: int
    first_rows: int
    judged: bool = True

    @property
    def weights(self) -> str:
        """The weight form the plan uses at this size: 4-bit at 540p, INT8 above."""
        return "fp4" if self.tokens <= MOST_540P_TOKENS else "int8"


MOST_540P_TOKENS = 57_617
# The sizes at 25 frames a second come first. They have no marks until the first results are in.
CLIPS = {clip.name: clip for clip in (
    Clip("540p-25fps", 57_617, 28_800, judged=False),
    Clip("720p-25fps", 115_473, 57_728, judged=False),
    Clip("540p", 30_737, 15_360),
    Clip("720p6s", 72_547, 36_352),
    Clip("720p8s", 94_302, 47_232),
)}
HEADLINE = ("540p-25fps", "720p-25fps")
COMPARISON = ("720p6s", "540p")


def size_options(parser: argparse.ArgumentParser, usual: Sequence[str]) -> None:
    """Add the two ways to name the sizes of an experiment."""
    parser.add_argument("--clips", nargs="+", choices=tuple(CLIPS), help=f"sizes by name (default {' '.join(usual)})")
    parser.add_argument("--tokens", nargs="+", type=int, help="sizes by token count, instead of or beside --clips")
    parser.set_defaults(usual_clips=tuple(usual))


def chosen_clips(args: argparse.Namespace) -> list[Clip]:
    """Return the sizes the options name, in their order; a known token count keeps its name and marks."""
    known = {clip.tokens: clip for clip in CLIPS.values()}
    names = args.clips or (() if args.tokens else args.usual_clips)
    counted = [known.get(count) or Clip(f"{count}-tokens", count, half_of(count), judged=False)
               for count in args.tokens or ()]
    return list(dict.fromkeys([*(CLIPS[name] for name in names), *counted]))


@dataclass(frozen=True)
class AttentionInputs:
    """Random inputs of one attention call."""

    query: Tensor
    key: Tensor
    value: Tensor
    sink: Tensor

    def rows(self, start: int, stop: int) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """The arguments of a call with only some query rows."""
        return self.query[start:stop], self.key, self.value, self.sink


def attention_inputs(rows: int, keys: int, seed: int, device: str, query_heads: int = QUERY_HEADS,
                     key_heads: int = KEY_HEADS) -> AttentionInputs:
    """Normal random numbers in BF16, and sinks that run from minus 10 to 10 over the query heads."""
    source = torch.Generator(device).manual_seed(seed)

    def normal(*size: int) -> Tensor:
        return torch.randn(*size, generator=source, dtype=torch.bfloat16, device=device)

    return AttentionInputs(query=normal(rows, query_heads, HEAD_SIZE), key=normal(keys, key_heads, HEAD_SIZE),
                           value=normal(keys, key_heads, HEAD_SIZE),
                           sink=torch.linspace(SINKS[0], SINKS[-1], query_heads, device=device))


def attention_bytes(rows: int, keys: int) -> int:
    """Memory of the inputs, the kernel's own output and ours."""
    return 2 * HEAD_SIZE * (3 * rows * QUERY_HEADS + 2 * keys * KEY_HEADS) + 4 * QUERY_HEADS * rows


def expert_inputs(shape: ExpertShape, heads: int, tokens: int, seed: int, device: str) -> Tensor:
    """BF16 inputs ``[heads, tokens, width]``."""
    source = torch.Generator(device).manual_seed(seed)
    return torch.randn(heads, tokens, shape.width, generator=source, dtype=torch.bfloat16, device=device)


def dense_experts(shape: ExpertShape, experts: int, seed: int, device: str) -> tuple[Tensor, Tensor]:
    """FP32 weights for a few experts, sized so that gate and up pass the clamps now and then."""
    source = torch.Generator(device).manual_seed(seed)
    gate_up = torch.randn(experts, 2 * shape.hidden, shape.width, generator=source, device=device)
    down = torch.randn(experts, shape.width, shape.hidden, generator=source, device=device)
    return gate_up * 3.0 * shape.width**-0.5, down * shape.hidden**-0.5


# What the experiments call each weight form and how it is unpacked.
FORMS = ("bf16", "fp4-inside", "fp4-pass", "int8-inside", "int8-pass", "w4a8-inside", "w4a8-pass", "nvfp4-inside",
         "nvfp4-pass")
PUBLISHED = "nvfp4_tiled"  # the byte order of the forms named nvfp4
TURNED_KINDS = ("int8", "w4a8")


def pack_fp4(weights: Tensor) -> tuple[Tensor, Tensor]:
    """4-bit codes and block scales near dense weights: the nearest code under a scale from the block's peak.

    A plain rounding for made-up weights, not a way to make a good 4-bit file.
    """
    blocks = weights.float().unflatten(-1, (-1, packing.SCALE_GROUP))
    table = packing.fp8_from_formula(torch.arange(127, device=weights.device))
    wanted = blocks.abs().amax(dim=-1) / packing.FP4_MAGNITUDES[-1]
    raw = torch.searchsorted(table, wanted).clamp(1, 126).to(torch.uint8)
    levels = torch.tensor(packing.FP4_MAGNITUDES, device=weights.device)
    size = blocks.abs() / table[raw.long()][..., None]
    codes = torch.bucketize(size, (levels[1:] + levels[:-1]) / 2).to(torch.uint8)
    codes = torch.where(blocks < 0, codes | 8, codes).flatten(-2)
    return packing.join_codes(codes), raw


def to_published(codes: Tensor, blocks: Tensor) -> tuple[Tensor, Tensor]:
    """Codes and block scales ``[E, N, ..]`` of the form ``fp4`` in the order of a published file: halves swapped, scales
    in tiles."""
    places = place(*blocks.shape[1:]).to(blocks.device).flatten()
    tiled = torch.empty_like(blocks)
    tiled.flatten(1)[:, places] = blocks.flatten(1)
    return (codes << 4) | (codes >> 4), tiled


def from_published(codes: Tensor, tiled: Tensor) -> tuple[Tensor, Tensor]:
    """The way back: the same numbers in the form ``fp4``."""
    places = place(*tiled.shape[1:]).to(tiled.device)
    return (codes << 4) | (codes >> 4), tiled.flatten(1)[:, places]


def level_tables(count: int, device: torch.device | str) -> tuple[Tensor, Tensor]:
    """Sixteen uneven levels in rising order, and ``count`` tables that hold them in different orders.

    Table t has level r at code r + t, so that a kernel that takes another matrix's table gives other numbers.
    """
    even = torch.linspace(-1.0, 1.0, packing.LEVELS, device=device)
    levels = 4.0 * even * (1.0 + even.abs())
    code, table = torch.arange(packing.LEVELS, device=device), torch.arange(count, device=device)
    return levels, levels[(code - table[:, None]) % packing.LEVELS]


def pack_levels(weights: Tensor, tables: int) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Codes, block scales, level tables and row scales near dense weights ``[E, N, K]``, ``tables`` for each expert.

    Like ``pack_fp4`` a plain rounding for made-up weights. The turn comes first, as in a real file.
    """
    turned = packing.turn(weights)
    scale = turned.abs().amax(dim=-1) / packing.INT8_LIMIT
    blocks = (turned / scale[..., None]).unflatten(-1, (-1, packing.SCALE_GROUP))
    levels, in_order = level_tables(weights.shape[0] * tables, weights.device)
    sizes = packing.fp8_from_formula(torch.arange(127, device=weights.device))
    raw = torch.searchsorted(sizes, blocks.abs().amax(dim=-1) / levels[-1]).clamp(1, 126).to(torch.uint8)
    rank = torch.bucketize(blocks / sizes[raw.long()][..., None], (levels[1:] + levels[:-1]) / 2).flatten(-2)
    table = torch.arange(in_order.shape[0], device=weights.device).repeat_interleave(weights.shape[1] // tables)
    codes = (rank + table.view(*weights.shape[:2], 1)) % packing.LEVELS
    return packing.join_codes(codes), raw, in_order.view(weights.shape[0], tables, packing.LEVELS), scale


def weights_from_dense(form: str, gate_up: Tensor, down: Tensor) -> experts_bf16.Weights:
    """Made-up experts in one of the forms the BF16 kernel reads; ``-pass`` forms come out already widened."""
    if form == "bf16":
        return experts_bf16.Weights("bf16", gate_up.to(torch.bfloat16), ones_for(gate_up), down.to(torch.bfloat16),
                                    ones_for(down))
    if form.startswith(("fp4", "nvfp4")):
        (gate_codes, gate_blocks), (down_codes, down_blocks) = pack_fp4(gate_up), pack_fp4(down)
        if form.endswith("-pass"):
            return experts_bf16.Weights("bf16", packing.widen_fp4(gate_codes, gate_blocks), ones_for(gate_up),
                                        packing.widen_fp4(down_codes, down_blocks), ones_for(down))
        if form == "nvfp4-inside":
            (gate_codes, gate_blocks), (down_codes, down_blocks) = (to_published(gate_codes, gate_blocks),
                                                                    to_published(down_codes, down_blocks))
        return experts_bf16.Weights(PUBLISHED if form == "nvfp4-inside" else "fp4", gate_codes, ones_for(gate_up), down_codes, ones_for(down),
                                    gate_blocks, down_blocks)
    if form.startswith("w4a8"):
        gate_codes, gate_blocks, gate_levels, gate_scale = pack_levels(gate_up, 2)
        down_codes, down_blocks, down_levels, down_scale = pack_levels(down, 1)
        if form == "w4a8-pass":
            return experts_bf16.Weights("int8", packing.whole_from_levels(gate_codes, gate_blocks, gate_levels),
                                        gate_scale, packing.whole_from_levels(down_codes, down_blocks, down_levels),
                                        down_scale, turn=packing.FILE_TURN)
        return experts_bf16.Weights("w4a8", gate_codes, gate_scale, down_codes, down_scale, gate_blocks, down_blocks,
                                    gate_levels, down_levels, turn=packing.FILE_TURN)
    (gate_whole, gate_scale), (down_whole, down_scale) = packing.turned_int8(gate_up), packing.turned_int8(down)
    if form == "int8-pass":
        gate_wide, gate_out = packing.turn_back(gate_whole, gate_scale)
        down_wide, down_out = packing.turn_back(down_whole, down_scale)
        return experts_bf16.Weights("bf16", gate_wide, gate_out, down_wide, down_out)
    return experts_bf16.Weights("int8", gate_whole, gate_scale, down_whole, down_scale, turn=packing.FILE_TURN)


def whole_from_dense(form: str, gate_up: Tensor, down: Tensor) -> experts_int8.Int8Weights:
    """Made-up experts in one of the forms the INT8 kernel reads."""
    if form.startswith("fast-w4a8"):
        made = weights_from_dense(form.removeprefix("fast-"), gate_up, down)
        return experts_int8.Int8Weights(made.gate_up, made.gate_up_scale, made.down, made.down_scale, made.turn,
                                        made.gate_up_blocks, made.down_blocks, made.gate_up_levels, made.down_levels)
    turn = packing.FILE_TURN if form == "fast-turned" else "none"
    return experts_int8.Int8Weights(*packing.turned_int8(gate_up, turn), *packing.turned_int8(down, turn), turn)


def ones_for(weights: Tensor) -> Tensor:
    """Output scales of 1, one for each weight row."""
    return torch.ones(weights.shape[:-1], dtype=torch.float32, device=weights.device)


@dataclass
class PackedHeads:
    """The experts of all heads of one Spark as they lie in memory, with random content of the right size."""

    kind: str
    gate_up: Tensor
    down: Tensor
    gate_up_scale: Tensor
    down_scale: Tensor
    gate_up_blocks: Tensor | None = None
    down_blocks: Tensor | None = None
    gate_up_levels: Tensor | None = None
    down_levels: Tensor | None = None

    @property
    def tensors(self) -> dict[str, Tensor]:
        """The tensors this kind has, by name."""
        return {name: value for name, value in vars(self).items() if isinstance(value, Tensor)}

    def part(self, first: int, count: int) -> PackedHeads:
        """The experts ``first`` to ``first + count``."""
        cut = {name: value[first:first + count] for name, value in self.tensors.items()}
        return PackedHeads(self.kind, **cut)

    def inside(self) -> experts_bf16.Weights:
        """For the BF16 kernel that widens by itself."""
        return experts_bf16.Weights(self.kind, turn=packing.FILE_TURN if self.kind in TURNED_KINDS else "none",
                                    **self.tensors)

    def whole(self, turn: str) -> experts_int8.Int8Weights:
        """For the INT8 kernel, as weights turned with the table ``turn``."""
        return experts_int8.Int8Weights(turn=turn, **self.tensors)


def packed_heads(kind: str, shape: ExpertShape, heads: int, seed: int, device: str) -> PackedHeads:
    """Random experts for ``heads`` heads. The numbers are noise; only their size and type matter for time."""
    source = torch.Generator(device).manual_seed(seed)
    experts = heads * shape.experts_per_head
    gate_rows, down_rows = (experts, 2 * shape.hidden), (experts, shape.width)
    # 74 is the spread of even INT8 noise, 39 that of the levels times the block scales below.
    scaled = kind in packing.SCALED_CODES
    scale = {"int8": 3.0 / 74.0, "w4a8": 3.0 / 39.0}.get(kind, 1.0)
    gate_scale = torch.full(gate_rows, scale * (1.0 if scaled else shape.width**-0.5), device=device)
    down_scale = torch.full(down_rows, scale * (1.0 if scaled else shape.hidden**-0.5), device=device)
    blocks: list[Tensor | None] = [None, None]
    levels: list[Tensor | None] = [None, None]
    if kind == "bf16":
        made = [torch.randn(*size, generator=source, dtype=torch.bfloat16, device=device)
                for size in ((*gate_rows, shape.width), (*down_rows, shape.hidden))]
    elif kind == "int8":
        made = [torch.randint(-127, 128, size, generator=source, dtype=torch.int8, device=device)
                for size in ((*gate_rows, shape.width), (*down_rows, shape.hidden))]
    else:
        made = [torch.randint(0, 256, size, generator=source, dtype=torch.uint8, device=device)
                for size in ((*gate_rows, shape.width // 2), (*down_rows, shape.hidden // 2))]
        # FP4: scales from 2**-6 to just under 2**-5. Level table: from 4 to 16. No special values.
        least, most = (72, 89) if kind == "w4a8" else (8, 16)
        blocks = [torch.randint(least, most, (*rows, width // packing.SCALE_GROUP), generator=source,
                                dtype=torch.uint8, device=device)
                  for rows, width in ((gate_rows, shape.width), (down_rows, shape.hidden))]
        if kind == "w4a8":
            levels = [level_tables(experts * each, device)[1].view(experts, each, packing.LEVELS) for each in (2, 1)]
    return PackedHeads(kind, made[0], made[1], gate_scale, down_scale, *blocks, *levels)


def in_slots(packed: PackedHeads, memory: str, device: str) -> tuple[PackedHeads, list[HostBuffer]]:
    """Copy packed weights into the memory the drive slots are made of. Free the buffers after the last use.

    If one cannot be had or filled, those before it are freed here, because the caller never gets them.
    The output scales stay where they are, because the engine does not take them from a slot either.
    """
    slots: list[HostBuffer] = []

    def moved(tensor: Tensor) -> Tensor:
        slots.append(HostBuffer(tensor.numel() * tensor.element_size(), memory))
        place = slots[-1].tensor(device).view(tensor.dtype).view(tensor.shape)
        return place.copy_(tensor)

    try:
        return PackedHeads(packed.kind, **{name: value if name in ("gate_up_scale", "down_scale") else moved(value)
                                           for name, value in packed.tensors.items()}), slots
    except BaseException:
        free_unfinished(slots, device)
        raise


def free_unfinished(slots: Sequence[HostBuffer], device: str) -> None:
    """Free slots after an error in the setup. The GPU may still be copying into them, so it is waited for first."""
    if device.startswith("cuda") and torch.cuda.is_initialized():
        torch.cuda.synchronize(device)
    for slot in slots:
        slot.free()


def packed_bytes(kind: str, shape: ExpertShape, heads: int) -> int:
    """Bytes that ``packed_heads`` takes."""
    values = heads * shape.experts_per_head * 3 * shape.width * shape.hidden
    scales = heads * shape.experts_per_head * (2 * shape.hidden + shape.width) * 4
    coded = 0.5 + 1 / packing.SCALE_GROUP  # a byte for two values, and a byte for each group
    levels = heads * shape.experts_per_head * 3 * packing.LEVELS * 4 if kind == "w4a8" else 0
    return round(values * {"bf16": 2.0, "int8": 1.0}.get(kind, coded)) + scales + levels


@dataclass
class WideBuffers:
    """Room for the experts of one piece, written by the separate unpacking pass: BF16, or INT8 for level tables."""

    gate_up: Tensor
    down: Tensor

    @classmethod
    def allocate(cls, kind: str, shape: ExpertShape, experts: int, device: str) -> WideBuffers:
        """Room for ``experts`` experts of 6 MiB in BF16 or 3 MiB in INT8, for weights packed as ``kind``."""
        dtype = torch.int8 if kind == "w4a8" else torch.bfloat16
        return cls(torch.empty(experts, 2 * shape.hidden, shape.width, dtype=dtype, device=device),
                   torch.empty(experts, shape.width, shape.hidden, dtype=dtype, device=device))

    def fill(self, packed: PackedHeads) -> PackedHeads:
        """Unpack a piece's experts here, on the GPU. They come out as ``bf16``, or as turned ``int8``."""
        gate_scale, down_scale = packed.gate_up_scale, packed.down_scale
        if packed.kind == "int8":
            gate_scale = unpack.turn_back(packed.gate_up, gate_scale, self.gate_up)
            down_scale = unpack.turn_back(packed.down, down_scale, self.down)
        else:
            unpack.widen(packed.kind, packed.gate_up, packed.gate_up_blocks, self.gate_up, packed.gate_up_levels)
            unpack.widen(packed.kind, packed.down, packed.down_blocks, self.down, packed.down_levels)
        return PackedHeads("int8" if packed.kind == "w4a8" else "bf16", self.gate_up, self.down, gate_scale,
                           down_scale)
