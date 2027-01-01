"""Sizes and random inputs of the kernel experiments."""
from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import dataclass

import torch
from torch import Tensor

from dgx_monarch.engine.kernels import experts_bf16, experts_int8, packing, unpack
from dgx_monarch.engine.kernels.expert_layout import ExpertShape
from dgx_monarch.engine.kernels.triton_parts import BF16, FP4, INT8

from .shapes import half_of

QUERY_HEADS, KEY_HEADS, HEAD_SIZE = 64, 8, 128
SINKS = (-10.0, 0.0, 10.0)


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
FORMS = ("bf16", "fp4-inside", "fp4-pass", "int8-inside", "int8-pass")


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


def weights_from_dense(form: str, gate_up: Tensor, down: Tensor) -> experts_bf16.Weights:
    """Made-up experts in one of the forms the BF16 kernel reads; ``-pass`` forms come out already widened."""
    if form == "bf16":
        return experts_bf16.Weights(BF16, gate_up.to(torch.bfloat16), ones_for(gate_up), down.to(torch.bfloat16),
                                    ones_for(down))
    if form.startswith("fp4"):
        (gate_codes, gate_blocks), (down_codes, down_blocks) = pack_fp4(gate_up), pack_fp4(down)
        if form == "fp4-pass":
            return experts_bf16.Weights(BF16, packing.widen_fp4(gate_codes, gate_blocks), ones_for(gate_up),
                                        packing.widen_fp4(down_codes, down_blocks), ones_for(down))
        return experts_bf16.Weights(FP4, gate_codes, ones_for(gate_up), down_codes, ones_for(down),
                                    gate_blocks, down_blocks)
    (gate_whole, gate_scale), (down_whole, down_scale) = packing.turned_int8(gate_up), packing.turned_int8(down)
    if form == "int8-pass":
        gate_wide, gate_out = packing.turn_back(gate_whole, gate_scale)
        down_wide, down_out = packing.turn_back(down_whole, down_scale)
        return experts_bf16.Weights(BF16, gate_wide, gate_out, down_wide, down_out)
    return experts_bf16.Weights(INT8, gate_whole, gate_scale, down_whole, down_scale, turned=True)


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
    gate_up_blocks: Tensor | None
    down_blocks: Tensor | None

    def part(self, first: int, count: int) -> PackedHeads:
        """The experts ``first`` to ``first + count``."""
        rows = slice(first, first + count)
        return PackedHeads(self.kind, self.gate_up[rows], self.down[rows], self.gate_up_scale[rows],
                           self.down_scale[rows], None if self.gate_up_blocks is None else self.gate_up_blocks[rows],
                           None if self.down_blocks is None else self.down_blocks[rows])

    def inside(self) -> experts_bf16.Weights:
        """For the BF16 kernel that widens by itself."""
        form = {"bf16": BF16, "int8": INT8, "fp4": FP4}[self.kind]
        return experts_bf16.Weights(form, self.gate_up, self.gate_up_scale, self.down, self.down_scale,
                                    self.gate_up_blocks, self.down_blocks, turned=self.kind == "int8")

    def whole(self, turned: bool) -> experts_int8.Int8Weights:
        """For the INT8 kernel."""
        return experts_int8.Int8Weights(self.gate_up, self.gate_up_scale, self.down, self.down_scale, turned)


def packed_heads(kind: str, shape: ExpertShape, heads: int, seed: int, device: str) -> PackedHeads:
    """Random experts for ``heads`` heads. The numbers are noise; only their size and type matter for time."""
    source = torch.Generator(device).manual_seed(seed)
    experts = heads * shape.experts_per_head
    gate_rows, down_rows = (experts, 2 * shape.hidden), (experts, shape.width)
    scale = {"bf16": 1.0, "int8": 3.0 / 74.0, "fp4": 1.0}[kind]  # 74 is the spread of even INT8 noise
    gate_scale = torch.full(gate_rows, scale * (1.0 if kind == "fp4" else shape.width**-0.5), device=device)
    down_scale = torch.full(down_rows, scale * (1.0 if kind == "fp4" else shape.hidden**-0.5), device=device)
    blocks: list[Tensor | None] = [None, None]
    if kind == "bf16":
        made = [torch.randn(*size, generator=source, dtype=torch.bfloat16, device=device)
                for size in ((*gate_rows, shape.width), (*down_rows, shape.hidden))]
    elif kind == "int8":
        made = [torch.randint(-127, 128, size, generator=source, dtype=torch.int8, device=device)
                for size in ((*gate_rows, shape.width), (*down_rows, shape.hidden))]
    else:
        made = [torch.randint(0, 256, size, generator=source, dtype=torch.uint8, device=device)
                for size in ((*gate_rows, shape.width // 2), (*down_rows, shape.hidden // 2))]
        # Scales from 2**-6 to just under 2**-5: results of ordinary size, no special values.
        blocks = [torch.randint(8, 16, (*rows, width // packing.SCALE_GROUP), generator=source, dtype=torch.uint8,
                                device=device)
                  for rows, width in ((gate_rows, shape.width), (down_rows, shape.hidden))]
    return PackedHeads(kind, made[0], made[1], gate_scale, down_scale, blocks[0], blocks[1])


def packed_bytes(kind: str, shape: ExpertShape, heads: int) -> int:
    """Bytes that ``packed_heads`` takes."""
    values = heads * shape.experts_per_head * 3 * shape.width * shape.hidden
    scales = heads * shape.experts_per_head * (2 * shape.hidden + shape.width) * 4
    return round(values * {"bf16": 2.0, "int8": 1.0, "fp4": 0.5 + 1 / packing.SCALE_GROUP}[kind]) + scales


@dataclass
class WideBuffers:
    """BF16 room for the experts of one piece, written by the separate unpacking pass."""

    gate_up: Tensor
    down: Tensor

    @classmethod
    def allocate(cls, shape: ExpertShape, experts: int, device: str) -> WideBuffers:
        """Room for ``experts`` experts of 6 MiB."""
        return cls(torch.empty(experts, 2 * shape.hidden, shape.width, dtype=torch.bfloat16, device=device),
                   torch.empty(experts, shape.width, shape.hidden, dtype=torch.bfloat16, device=device))

    def fill(self, packed: PackedHeads) -> experts_bf16.Weights:
        """Unpack a piece's experts here, on the GPU, and return them as BF16 weights."""
        if packed.kind == "int8":
            gate_scale = unpack.turn_back(packed.gate_up, packed.gate_up_scale, self.gate_up)
            down_scale = unpack.turn_back(packed.down, packed.down_scale, self.down)
            return experts_bf16.Weights(BF16, self.gate_up, gate_scale, self.down, down_scale)
        unpack.widen(packed.gate_up, packed.gate_up_blocks, self.gate_up)
        unpack.widen(packed.down, packed.down_blocks, self.down)
        return experts_bf16.Weights(BF16, self.gate_up, packed.gate_up_scale, self.down, packed.down_scale)
