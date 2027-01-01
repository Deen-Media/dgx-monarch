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
    reads_ahead: bool
    sums_chain: bool
    k_widths: tuple[int, ...]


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


def builds(only: str = "") -> list[Build]:
    """Every kernel in every size that the experiments offer, filtered by a part of the name."""
    return [build for source in (_bf16_builds, _int8_builds, _walk_builds, _unpack_builds, _published_builds,
                                   _probe_builds)
            for build in source() if only in build.name]


def aligned(names: list[str], types: dict[str, str], loose: tuple[str, ...] = ()) -> dict[tuple[int], list[tuple[str, int]]]:
    """Say that every pointer but the ``loose`` ones is a multiple of 16 bytes, as Triton finds out for a real tensor.

    Without this the compiler loads byte by byte, never reads ahead, and its
    figures say nothing about the kernel that will run.
    """
    return {(number,): [("tt.divisibility", 16)] for number, name in enumerate(names)
            if types.get(name, "").startswith("*") and name not in loose}


def compile_one(build: Build) -> Compiled:
    """Compile one kernel for the chip and read what the assembler reports."""
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource
    from triton.compiler import compile as triton_compile

    from dgx_monarch.engine.kernels.triton_parts import FUSE_ROUNDING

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
                                           "enable_fp_fusion": FUSE_ROUNDING})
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
                    reads_ahead="cp.async" in done.asm["ptx"],
                    sums_chain=bool(products) and all(result == start for result, start in products),
                    k_widths=tuple(int(widths.pop()) for widths in dots))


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
