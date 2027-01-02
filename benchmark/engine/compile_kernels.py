"""Compile every Triton kernel of the engine for the Spark's chip, without a GPU.

Triton turns a kernel into machine code on the CPU, so this finds kernels that do
not compile, do not fit in shared memory or spill registers before anyone asks
for time on a Spark. It says nothing about speed and nothing about results.

    python -m benchmark.engine.compile_kernels [--only experts-int8] [--json FILE]
"""
from __future__ import annotations

import argparse
import contextlib
import io
import itertools
import json
import os
import re
import tempfile
from collections.abc import Iterator
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

from dgx_monarch.engine.kernels import expert_layout as layout
from dgx_monarch.engine.kernels.expert_layout import SHARED_MEMORY_BYTES, Tile
from dgx_monarch.engine.kernels.packing import BYTE_ORDERS, FILE_TURN, TURNS, WORD, ByteOrder

CAPABILITY = 121
TABLE = {"tile_expert": "*i32", "tile_first": "*i64", "tile_count": "*i32"}
SIZES = {"WIDTH": 512, "HIDDEN": 2048}
TURN = TURNS[FILE_TURN]
# The types of weights, block scales and level table in each form. A missing one has the weights' type.
PACKED = {form: {"weights": kind, "block_scales": kind, "levels": "*fp32" if form == "w4a8" else kind}
          for form, kind in (("bf16", "*bf16"), ("int8", "*i8"), ("fp4", "*u8"), ("w4a8", "*u8"))}


@dataclass(frozen=True)
class Build:
    """One kernel with its compile-time values.

    ``loose``: the pointers that are only multiples of 4, not of 16. Triton compiles another kernel for these.
    """

    name: str
    kernel: Any
    types: dict[str, str]
    values: dict[str, int | bool | None]
    warps: int
    stages: int = 3
    loose: tuple[str, ...] = ()
    fused: bool = True  # whether a product and a sum may share one rounding, as the kernel's launch says it


@dataclass(frozen=True)
class Compiled:
    """What the compiler said.

    ``sums_chain``: every tensor core product adds straight into the running sum. Then the chip rounds
    after every 16 columns whatever the step of the loop is.

    ``k_widths``: for each product, how many neighbouring input columns one thread holds. It decides which
    16 columns go into one tensor core product: with 2 they are neighbours, with 4 they are pairs from
    32 columns. BF16 weights from memory get 2, and weights that the kernel widens itself get 4. Two kernels
    give the same bytes for the same weights only if their sums chain and these widths agree.
    """

    name: str
    shared_bytes: int
    registers: int
    spilled_bytes: int
    flushes_small_numbers: bool
    flushing: tuple[str, ...]  # the instructions that take a very small number for zero
    reads_ahead: bool
    sums_chain: bool
    k_widths: tuple[int, ...]
    fused_products: int  # instructions that round a product and a sum only once
    longest_sum: int  # products that the tensor cores add up in one go; each addition loses something


def _tiled(tile: Tile) -> dict[str, int | bool | None]:
    return {"BM": tile.rows, "BN": tile.cols, "BK": tile.inner}


def _bf16_builds() -> Iterator[Build]:
    from dgx_monarch.engine.kernels.experts_bf16 import SUM_TILE, kernels
    gate = {"rows_in": "*bf16", "numbers": "*i64", "out_scale": "*fp32", "middle": "*bf16", "slope": "fp32",
            "limit": "fp32", **TABLE}
    down = {"middle": "*bf16", "out_scale": "*fp32", "rows_out": "*bf16", **TABLE}
    for form, packed in PACKED.items():
        built, turned = kernels(form), form in ("int8", "w4a8")
        for tile in layout.GATE_UP_BF16_TURNED if turned else layout.GATE_UP_BF16:
            yield Build(f"experts-bf16 gate_up {form} {tile.label()}", built.gate_up, {**gate, **packed},
                        {**SIZES, "TURN": TURN if turned else 0, **_tiled(tile)}, tile.warps, tile.stages)
        for tile in layout.DOWN_BF16:
            yield Build(f"experts-bf16 down {form} {tile.label()}", built.down, {**down, **packed},
                        {**SIZES, **_tiled(tile)}, tile.warps, tile.stages)
    yield Build("experts-bf16 add_up", built.add_up,
                {"rows_out": "*bf16", "position": "*i64", "share": "*fp32", "result": "*fp32", "inputs": "i32"},
                {"WIDTH": 512, "CHOSEN": 8, "BT": SUM_TILE}, 8)


def _int8_builds() -> Iterator[Build]:
    from dgx_monarch.engine.kernels.experts_int8 import kernels
    gate = {"rows_in": "*i8", "row_scale": "*fp32", "numbers": "*i64", "out_scale": "*fp32", "middle": "*i8",
            "middle_scale": "*fp32", "slope": "fp32", "limit": "fp32", **TABLE}
    down = {"middle": "*i8", "middle_scale": "*fp32", "out_scale": "*fp32", "rows_out": "*bf16",
            **TABLE}
    for name, form, tiles in (("plain", "int8", layout.GATE_UP_INT8), ("turned", "int8", layout.GATE_UP_INT8_TURNED),
                              ("w4a8", "w4a8", layout.GATE_UP_INT8_TURNED)):
        for tile in tiles:
            yield Build(f"experts-int8 gate_up {name} {tile.label()}", kernels(form).gate_up, {**gate, **PACKED[form]},
                        {**SIZES, "TURN": 0 if name == "plain" else TURN, **_tiled(tile)}, tile.warps, tile.stages)
    for form, chunks in (("int8", (64, 128, 256)), ("w4a8", (256,))):
        for tile in layout.DOWN_INT8:
            for chunk in chunks:
                yield Build(f"experts-int8 down {form} by {chunk} {tile.label()}", kernels(form).down,
                            {**down, **PACKED[form]}, {**SIZES, "CHUNK": chunk, **_tiled(tile)}, tile.warps,
                            tile.stages)
    yield Build("experts-int8 to_int8", kernels("int8").to_int8,
                {"values": "*bf16", "whole": "*i8", "scale": "*fp32", "rows": "i32"}, {"WIDTH": 512, "BT": 16}, 4)


def _walk_builds() -> Iterator[Build]:
    """The products for one group of experts, with the tiles of the engine and the weights as the unpacking leaves them."""
    from dgx_monarch.engine.kernels import experts_bf16, experts_int8
    group = {"tile_start": "*i64", "group_first": "i32", "group_end": "i32", "out_scale": "*fp32", **TABLE}
    gate = {"numbers": "*i64", "slope": "fp32", "limit": "fp32", **group}
    for form, kind in (("bf16", "*bf16"), ("int8", "*i8")):
        built, (gate_up, down) = experts_bf16.kernels(form), layout.tiles_bf16(form)
        half = {"middle": "*bf16", "weights": kind}
        yield Build(f"experts-bf16 walk gate_up {form} {gate_up.label()}", built.gate_up_walk,
                    {**gate, **half, "rows_in": "*bf16"}, {**SIZES, "TURN": TURN if form == "int8" else 0,
                                                          **_tiled(gate_up)}, gate_up.warps, gate_up.stages)
        yield Build(f"experts-bf16 walk down {form} {down.label()}", built.down_walk,
                    {**group, **half, "rows_out": "*bf16"}, {**SIZES, **_tiled(down)}, down.warps, down.stages)
    built = experts_int8.kernels("int8")
    whole = {"middle": "*i8", "middle_scale": "*fp32", "weights": "*i8"}
    for name, turn in (("plain", "none"), ("turned", FILE_TURN)):
        gate_up, down = layout.tiles_int8(turn)
        yield Build(f"experts-int8 walk gate_up {name} {gate_up.label()}", built.gate_up_walk,
                    {**gate, **whole, "rows_in": "*i8", "row_scale": "*fp32"},
                    {**SIZES, "TURN": TURNS[turn], **_tiled(gate_up)}, gate_up.warps, gate_up.stages)
        yield Build(f"experts-int8 walk down by {gate_up.cols} {down.label()}", built.down_walk,
                    {**group, **whole, "rows_out": "*bf16"}, {**SIZES, "CHUNK": gate_up.cols, **_tiled(down)},
                    down.warps, down.stages)


def _unpack_builds() -> Iterator[Build]:
    from dgx_monarch.engine.kernels import unpack
    built = unpack._kernels()
    round_fp4 = unpack._round_kernel("fp4")
    for width in (512, 2048):
        for name, form, kind in (("fp4", "fp4", "*bf16"), ("int8", "int8", "*bf16"), ("w4a8", "w4a8", "*i8"),
                                 ("int8 copied", "int8", "*i8")):
            yield Build(f"unpack widen {name} {width}", unpack._widen_kernel(form),
                        {**PACKED[form], "wide": kind, "start": "i32"},
                        {"WIDTH": width, "LEVEL_ROWS": 512, "BN": unpack.ROW_TILE, "BK": unpack.WIDE_TILE}, 4)
        yield Build(f"unpack turn_back {width}", built.turn_back, {"weights": "*i8", "wide": "*bf16", "start": "i32"},
                    {"WIDTH": width, "TURN": TURN, "BN": unpack.ROW_TILE}, 8)
        yield Build(f"unpack round_fp4 {width}", round_fp4,
                    {"packed": "*u8", "block_scales": "*u8", "factor": "*fp32", "whole": "*i8", "row_scale": "*fp32",
                     "start": "i32"},
                    {"WIDTH": width, "BN": 32 if width <= unpack.NARROW_ROW else 8}, 4)
    yield Build("unpack turn_inputs 512", built.turn_inputs, {"values": "*bf16", "turned": "*bf16", "rows": "i32"},
                {"WIDTH": 512, "TURN": TURN, "BN": 16}, 4)


def _published_builds() -> Iterator[Build]:
    """The kernels for published files, from words at multiples of 16 and, as in a real file, of 4 only."""
    for build in _published_orders():
        yield build
        if "nvfp4_tiled" in build.name:
            yield replace(build, name=f"{build.name} at any word", loose=("weights", "packed", "block_scales", "levels"))


def _published_orders() -> Iterator[Build]:
    """Published 4-bit files as they lie: every order and start for the pass, and the usual order for the others."""
    from dgx_monarch.engine.kernels import unpack
    from dgx_monarch.engine.kernels.experts_bf16 import kernels
    words = {"weights": "*u32", "block_scales": "*u32", "levels": "*u32"}
    half = {"out_scale": "*fp32", "middle": "*bf16", **words, **TABLE}
    for form, start in itertools.product(BYTE_ORDERS, range(WORD)):
        name, key = f"{form} from byte {start}", ByteOrder(*BYTE_ORDERS[form], start, 0)
        for width in (512, 2048):
            yield Build(f"unpack widen {name} {width}", unpack._widen_kernel(key), {**words, "wide": "*bf16", "start": "i32"},
                        {"WIDTH": width, "LEVEL_ROWS": 512, "BN": unpack.ROW_TILE, "BK": unpack.WIDE_TILE}, 4)
        if form != "nvfp4_tiled":
            continue
        for width in (512, 2048):
            yield Build(f"unpack round {name} {width}", unpack._round_kernel(key),
                        {"packed": "*u32", "block_scales": "*u32", "factor": "*fp32", "whole": "*i8",
                         "row_scale": "*fp32", "start": "i32"},
                        {"WIDTH": width, "BN": 32 if width <= unpack.NARROW_ROW else 8}, 4)
        gate_up, down = layout.tiles_bf16(form)
        yield Build(f"experts-bf16 gate_up {name} {gate_up.label()}", kernels(key).gate_up,
                    {**half, "rows_in": "*bf16", "numbers": "*i64", "slope": "fp32", "limit": "fp32"},
                    {**SIZES, "TURN": 0, **_tiled(gate_up)}, gate_up.warps, gate_up.stages)
        yield Build(f"experts-bf16 down {name} {down.label()}", kernels(key).down, {**half, "rows_out": "*bf16"},
                    {**SIZES, **_tiled(down)}, down.warps, down.stages)


def _probe_builds() -> Iterator[Build]:
    from dgx_monarch.engine.kernels.experts_bf16 import kernels as engine_kernels

    from .probe_kernels import kernels
    built, gate, down = kernels(), layout.GATE_UP_BF16[0], layout.DOWN_BF16[0]
    yield Build(f"probe down_wrapped {down.label()}", built.down_wrapped,
                {"middle": "*bf16", "weights": "*bf16", "out_scale": "*fp32", "rows_out": "*bf16",
                 "tile_middle": "*i64", **TABLE}, {**SIZES, **_tiled(down)}, down.warps, down.stages)
    yield Build(f"probe gate_up_summed {gate.label()}", built.gate_up_summed,
                {"rows_in": "*bf16", "weights": "*bf16", "sums": "*fp32", **TABLE}, {**SIZES, **_tiled(gate)},
                gate.warps, gate.stages)
    for width in (1024, 2048):
        yield Build(f"probe gate_up with {width} inputs {gate.label()}", engine_kernels("bf16").gate_up,
                    {"rows_in": "*bf16", **PACKED["bf16"], "out_scale": "*fp32",
                     "middle": "*bf16", "slope": "fp32", "limit": "fp32", **TABLE},
                    {**SIZES, "WIDTH": width, "TURN": 0, "numbers": None, **_tiled(gate)},
                    gate.warps, gate.stages)


def _stream_builds() -> Iterator[Build]:
    """Every tile that A13 times, for a layer with one matrix and for one with a matrix for each class."""
    from dgx_monarch.engine.kernels import streams
    from dgx_monarch.engine.ops import MIXINGS

    from .stream_cases import CLASSES, RECIPE
    built, piece = streams.kernels(), RECIPE.width & -RECIPE.width
    halves, wide, whole = ("state", "answer", "source", "normed"), ("mix", "gains", "bias", "scales", "numbers"), "i32"
    types = {**dict.fromkeys(halves, "*bf16"), **dict.fromkeys((*wide, "matrices", "raw", "tables"), "*fp32"),
             "classes": "*i32", "rows": whole, "rounds": whole, "answer_step": whole, "factor": "fp32", "small": "fp32"}
    sizes = {"WIDTH": RECIPE.width, "STREAMS": RECIPE.streams, "NUMBERS": RECIPE.numbers, "READ_AT": RECIPE.read_at,
             "ROUNDED": RECIPE.rounded, "KEEP": False, "PIECES": RECIPE.width // piece, "PIECE": piece}

    def build(name: str, kernel: Any, warps: int, stages: int = streams.STAGES, **values: int | bool | None) -> Build:
        return Build(f"streams {name}", kernel, types, values, warps, stages=stages, fused=streams.FUSE_ROUNDING)

    for tile in (tile for tiles in streams.TILES.values() for tile in tiles):
        for blocks, write in ((1, True), (CLASSES, True), (1, False)):
            both = {**sizes, "MATRICES": blocks, "SCALES": CLASSES, "WRITE": write, "BM": tile.rows}
            name = f"{'' if write else 'read half of '}{tile.label()}, {blocks} matrices"
            if tile.design == "held":
                yield build(name, built.held, tile.warps, **both, READ=True, GROUP=tile.group)
            else:
                yield build(name, built.swept, tile.warps, tile.stages, **both, AGAIN=tile.design == "again",
                            BK=tile.channels, SLOTS=1 << (RECIPE.numbers - 1).bit_length())
    yield build("write half", built.held, 8, **sizes, MATRICES=1, SCALES=1, WRITE=True, READ=False, BM=1, GROUP=1)
    yield build("gather", built.gather, 8, **sizes, SCALES=CLASSES)
    for form in MIXINGS:  # a test asks for one build by a part of its name, so no name may lie inside another
        yield build(f"balance by {form} only", built.balance, 4, STREAMS=RECIPE.streams, FIRST=1, SHARES=form != "rounds",
                    LARGEST=form == "softmax-rounds", BM=streams.BALANCE_ROWS)


def _small_builds() -> Iterator[Build]:
    """The small passes between the products, in the sizes of a step of 40 layers and in those that A18 times."""
    from dgx_monarch.engine.kernels import route, small_passes, turned_heads
    half, number, whole = "*bf16", "fp32", "i32"
    warps, tile_of, most = small_passes.WARPS, small_passes.tile_of, small_passes.VALUE_TILE
    for hidden in (2048, 16_384):
        yield Build(f"small gated {hidden} values", small_passes.kernels().gate,
                    {**dict.fromkeys(("product", "hidden"), half), **dict.fromkeys(("limit", "slope", "shift"), number)},
                    {"HIDDEN": hidden, "GATE_AT": 0, "UP_AT": hidden, "BN": tile_of(hidden, most)}, warps)
    yield Build("small add_up", small_passes.kernels().add,
                {**dict.fromkeys(("first", "second", "third", "total"), half),
                 **dict.fromkeys(("first_factor", "second_factor", "third_factor"), number)},
                {"BN": tile_of(6144, most)}, warps)
    for heads, scales in itertools.product((8, 64), (1, 3)):
        yield Build(f"small turned {heads} heads, {scales} scales", turned_heads.kernels(),
                    {"heads": half, "scales": "*fp32", "classes": "*i32", "angles": "*fp32", "result": half,
                     "row_step": whole, "small": number},
                    {"HEADS": heads, "WIDTH": 128, "PAIRS": 48, "APART": 48, "SCALES": scales,
                     "BH": tile_of(heads, turned_heads.HEAD_TILE)}, warps)
    # The plan counts the router for one head at a time. One Spark has all 16 heads, which A18 times, and 8 are an even half.
    for heads, on_logit in itertools.product((1, 8, 16), (False, True)):
        yield Build(f"small choose for {heads} heads, bias on the {'logit' if on_logit else 'score'}", route.kernels(),
                    {**dict.fromkeys(("logits", "bias", "shares"), "*fp32"), "experts": "*i32", "factor": number,
                     "floor": number, **dict.fromkeys(("row_step", "head_step", "count"), whole)},
                    {"HEADS": heads, "EXPERTS": 256, "CHOSEN": 8, "ON_LOGIT": on_logit, "BM": route.CHOICE_TILE}, warps)


def builds(only: str = "") -> list[Build]:
    """Every kernel in every size that the experiments offer, filtered by a part of the name."""
    return [build for source in (_bf16_builds, _int8_builds, _walk_builds, _unpack_builds, _published_builds,
                                   _probe_builds, _stream_builds, _small_builds)
            for build in source() if only in build.name]


def aligned(names: list[str], types: dict[str, str], loose: tuple[str, ...] = ()) -> dict[tuple[int], list[tuple[str, int]]]:
    """Say that every pointer but the ``loose`` ones is a multiple of 16 bytes, as Triton finds out for a real tensor.

    Without this the compiler loads byte by byte, never reads ahead, and its
    figures say nothing about the kernel that will run.
    """
    return {(number,): [("tt.divisibility", 16)] for number, name in enumerate(names)
            if types.get(name, "").startswith("*") and name not in loose}


def longest_sum(ptx: str) -> int:
    """The most tensor core products that the text adds into one register before something else is written there.

    One tile of ``K`` channels takes ``K / 16`` of them for each pair of operands. A sum that goes on into the next
    tile shows more.
    """
    added: dict[str, int] = {}
    longest = 0
    for line in ptx.splitlines():
        code = line.partition("//")[0]
        if "mma.sync" in code:
            result, *_, start = (re.findall(r"%r\d+", part) for part in re.findall(r"\{([^}]*)\}", code))
            added.update({new: added.get(old, 0) + 1 for new, old in zip(result, start, strict=True)})
            longest = max(longest, *(added[register] for register in result))
        elif written := re.match(r"\s+(?:@\S+\s+)?[a-z][\w.]*\s+(\{[^}]*\}|%r\d+)", code):
            for register in re.findall(r"%r\d+", written[1]):
                added.pop(register, None)
    return longest


def compile_one(build: Build) -> Compiled:
    """Compile one kernel for the chip and read what the assembler reports."""
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource
    from triton.compiler import compile as triton_compile

    names = build.kernel.arg_names
    signature = {name: "constexpr" if name in build.values else build.types[name] for name in names}
    source = ASTSource(build.kernel, signature, constexprs=dict(build.values), attrs=aligned(names, build.types, build.loose))
    said = io.StringIO()
    before = os.environ.get("TRITON_DUMP_PTXAS_LOG")
    os.environ["TRITON_DUMP_PTXAS_LOG"] = "1"  # the assembler then says what it used
    try:
        with contextlib.redirect_stdout(said):
            done = triton_compile(source, target=GPUTarget("cuda", CAPABILITY, 32),
                                  options={"num_warps": build.warps, "num_stages": build.stages,
                                           "enable_fp_fusion": build.fused})
    finally:
        if before is None:
            del os.environ["TRITON_DUMP_PTXAS_LOG"]
        else:
            os.environ["TRITON_DUMP_PTXAS_LOG"] = before
    text = said.getvalue()

    def number(pattern: str) -> int:
        found = re.findall(pattern, text)
        return max((int(value) for value in found), default=0)

    products = re.findall(r"mma\.sync\S* (\{[^}]*\}), \{[^}]*\}, \{[^}]*\}, (\{[^}]*\});", done.asm["ptx"])
    dots = [set(re.findall(r"kWidth = (\d+)", line)) for line in str(done.asm["ttgir"]).splitlines() if "tt.dot" in line]
    if any(len(widths) != 1 for widths in dots):
        raise ValueError(f"{build.name}: the two sides of a product do not name one width")
    return Compiled(name=build.name, shared_bytes=int(done.metadata.shared),
                    registers=number(r"(\d+) registers"), spilled_bytes=number(r"(\d+) bytes spill"),
                    flushes_small_numbers=".ftz" in done.asm["ptx"],
                    flushing=tuple(sorted(set(re.findall(r"[a-z]\w*[\w.:]*\.ftz[\w.]*", done.asm["ptx"])))),
                    reads_ahead="cp.async" in done.asm["ptx"],
                    sums_chain=bool(products) and all(result == start for result, start in products),
                    k_widths=tuple(int(widths.pop()) for widths in dots),
                    fused_products=len(re.findall(r"\b(?:fma|mad)\.\S*f32", done.asm["ptx"])),
                    longest_sum=longest_sum(done.asm["ptx"]))


def main(argv: list[str] | None = None) -> int:
    """Compile and print one line for each kernel; 1 if any fails or needs too much shared memory."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--only", default="", help="only kernels whose name contains this text")
    parser.add_argument("--json", type=Path, help="also write the result here")
    args = parser.parse_args(argv)
    results, failed = [], 0
    with tempfile.TemporaryDirectory(prefix="engine-kernels-") as folder:
        os.environ["TRITON_CACHE_DIR"] = folder
        for build in builds(args.only):
            try:
                result = compile_one(build)
            except Exception as error:
                failed += 1
                print(f"FAILED {build.name}: {type(error).__name__}: {str(error)[:600]}", flush=True)
                continue
            fits = result.shared_bytes <= SHARED_MEMORY_BYTES
            failed += not fits
            results.append(asdict(result))
            print(f"{'ok' if fits else 'TOO BIG':7} {result.name:52} shared {result.shared_bytes:7} "
                  f"registers {result.registers:4} spilled {result.spilled_bytes:6}"
                  f"{' reads ahead' if result.reads_ahead else ''}"
                  f"{f' k widths {list(result.k_widths)}' if result.k_widths else ''}"
                  f"{' FLUSHES' if result.flushes_small_numbers else ''}", flush=True)
    if args.json:
        args.json.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
