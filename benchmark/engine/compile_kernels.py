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
import json
import os
import re
import tempfile
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from dgx_monarch.engine.kernels import expert_layout as layout
from dgx_monarch.engine.kernels.expert_layout import SHARED_MEMORY_BYTES, Tile

CAPABILITY = 121
TABLE = {"tile_expert": "*i32", "tile_first": "*i64", "tile_count": "*i32"}
SIZES = {"WIDTH": 512, "HIDDEN": 2048}


@dataclass(frozen=True)
class Build:
    """One kernel with its compile-time values."""

    name: str
    kernel: Any
    types: dict[str, str]
    values: dict[str, int | bool]
    warps: int
    stages: int = 3


@dataclass(frozen=True)
class Compiled:
    """What the compiler said."""

    name: str
    shared_bytes: int
    registers: int
    spilled_bytes: int
    flushes_small_numbers: bool
    reads_ahead: bool


def _tiled(tile: Tile) -> dict[str, int | bool]:
    return {"BM": tile.rows, "BN": tile.cols, "BK": tile.inner}


def _bf16_builds() -> Iterator[Build]:
    from dgx_monarch.engine.kernels.experts_bf16 import SUM_TILE, kernels
    from dgx_monarch.engine.kernels.triton_parts import BF16, FP4, INT8
    built = kernels()
    weight = {BF16: "*bf16", INT8: "*i8", FP4: "*u8"}
    names = {BF16: "bf16", INT8: "int8", FP4: "fp4"}
    gate = {"rows_in": "*bf16", "out_scale": "*fp32", "middle": "*bf16", "slope": "fp32", "limit": "fp32", **TABLE}
    down = {"middle": "*bf16", "out_scale": "*fp32", "rows_out": "*bf16", **TABLE}
    for form, kind in weight.items():
        turned = form == INT8
        for tile in layout.GATE_UP_BF16_TURNED if turned else layout.GATE_UP_BF16:
            yield Build(f"experts-bf16 gate_up {names[form]} {tile.label()}", built.gate_up,
                        {**gate, "weights": kind, "block_scales": kind},
                        {**SIZES, "FORM": form, "TURN": turned, **_tiled(tile)}, tile.warps, tile.stages)
        for tile in layout.DOWN_BF16:
            yield Build(f"experts-bf16 down {names[form]} {tile.label()}", built.down,
                        {**down, "weights": kind, "block_scales": kind},
                        {**SIZES, "FORM": form, **_tiled(tile)}, tile.warps, tile.stages)
    yield Build("experts-bf16 add_up", built.add_up,
                {"rows_out": "*bf16", "position": "*i64", "share": "*fp32", "result": "*fp32", "inputs": "i32"},
                {"WIDTH": 512, "CHOSEN": 8, "BT": SUM_TILE}, 8)


def _int8_builds() -> Iterator[Build]:
    from dgx_monarch.engine.kernels.experts_int8 import kernels
    built = kernels()
    gate = {"rows_in": "*i8", "row_scale": "*fp32", "weights": "*i8", "out_scale": "*fp32", "middle": "*i8",
            "middle_scale": "*fp32", "slope": "fp32", "limit": "fp32", **TABLE}
    down = {"middle": "*i8", "middle_scale": "*fp32", "weights": "*i8", "out_scale": "*fp32", "rows_out": "*bf16",
            **TABLE}
    for turned, tiles in ((False, layout.GATE_UP_INT8), (True, layout.GATE_UP_INT8_TURNED)):
        for tile in tiles:
            yield Build(f"experts-int8 gate_up {'turned' if turned else 'plain'} {tile.label()}", built.gate_up, gate,
                        {**SIZES, "TURN": turned, **_tiled(tile)}, tile.warps, tile.stages)
    for tile in layout.DOWN_INT8:
        for chunk in (64, 128, 256):
            yield Build(f"experts-int8 down by {chunk} {tile.label()}", built.down, down,
                        {**SIZES, "CHUNK": chunk, **_tiled(tile)}, tile.warps, tile.stages)
    yield Build("experts-int8 to_int8", built.to_int8,
                {"values": "*bf16", "whole": "*i8", "scale": "*fp32", "rows": "i32"}, {"WIDTH": 512, "BT": 16}, 4)


def _unpack_builds() -> Iterator[Build]:
    from dgx_monarch.engine.kernels import unpack
    built = unpack._kernels()
    for width in (512, 2048):
        for form, kind in ((unpack.FP4, "*u8"), (unpack.INT8, "*i8")):
            yield Build(f"unpack widen {kind[1:]} {width}", built.widen,
                        {"weights": kind, "block_scales": kind, "wide": "*bf16"},
                        {"WIDTH": width, "FORM": form, "BN": unpack.ROW_TILE, "BK": 256}, 4)
        yield Build(f"unpack turn_back {width}", built.turn_back, {"weights": "*i8", "wide": "*bf16"},
                    {"WIDTH": width, "BN": unpack.ROW_TILE}, 8)
        yield Build(f"unpack round_fp4 {width}", built.round_fp4,
                    {"packed": "*u8", "block_scales": "*u8", "whole": "*i8", "row_scale": "*fp32"},
                    {"WIDTH": width, "BN": 32 if width == 512 else 8}, 4)
    yield Build("unpack turn_inputs 512", built.turn_inputs, {"values": "*bf16", "turned": "*bf16", "rows": "i32"},
                {"WIDTH": 512, "BN": 16}, 4)


def builds(only: str = "") -> list[Build]:
    """Every kernel in every size that the experiments offer, filtered by a part of the name."""
    return [build for source in (_bf16_builds, _int8_builds, _unpack_builds) for build in source()
            if only in build.name]


def aligned(names: list[str], types: dict[str, str]) -> dict[tuple[int], list[tuple[str, int]]]:
    """Say that every pointer is a multiple of 16 bytes, as Triton finds out by itself for a real tensor.

    Without this the compiler loads byte by byte, never reads ahead, and its
    figures say nothing about the kernel that will run.
    """
    return {(number,): [("tt.divisibility", 16)] for number, name in enumerate(names)
            if types.get(name, "").startswith("*")}


def compile_one(build: Build) -> Compiled:
    """Compile one kernel for the chip and read what the assembler reports."""
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource
    from triton.compiler import compile as triton_compile

    from dgx_monarch.engine.kernels.triton_parts import FUSE_ROUNDING

    names = build.kernel.arg_names
    signature = {name: "constexpr" if name in build.values else build.types[name] for name in names}
    source = ASTSource(build.kernel, signature, constexprs=dict(build.values), attrs=aligned(names, build.types))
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

    return Compiled(name=build.name, shared_bytes=int(done.metadata.shared),
                    registers=number(r"(\d+) registers"), spilled_bytes=number(r"(\d+) bytes spill"),
                    flushes_small_numbers=".ftz" in done.asm["ptx"],
                    reads_ahead="cp.async" in done.asm["ptx"])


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
                  f"{' FLUSHES' if result.flushes_small_numbers else ''}", flush=True)
    if args.json:
        args.json.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
