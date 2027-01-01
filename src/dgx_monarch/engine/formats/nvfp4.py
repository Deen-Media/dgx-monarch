"""NVFP4 in its three byte orders: 4-bit numbers, FP8 scales per 16 inputs, one factor per matrix.

The same format name stands for two different layouts, so the order of the
halves of a byte and the order of the scales are read from the file (S-FMT-4).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace

import torch

from .cards import Form, FormatCard, Plane, Proof
from .checks import check_planes, marker_keys, matrix_shape, need, only_parts, pick, same, whole_groups
from .number_types import e2m1, e4m3, nibbles, to_bf16
from .reader import Landing, Planes, Reader, Stored
from .refusals import refuse_damaged, refuse_unclear

GROUP = 16
LAYOUT, PLAIN_LAYOUT = "tela_nvfp4_layout", "row_major_low_even"
PARTS_SAY = {"format": "rba_sm120_nvfp4_v1", "scale_layout": "cute_32x4x4_swizzled", "gain": "1024.0"}
GAIN = 1024.0
TILED_ORDER = "tiles of 128 rows x 64 inputs, each expert alone"

TILED = FormatCard(
    name="nvfp4_tiled",
    version=1,
    signs_in_file=f"marker format nvfp4 without group_size, and no file text {LAYOUT}",
    planes={"weight": Plane("U8", "[.., OUT, IN / 2]", "even column in the high four bits"),
            "weight_scale": Plane("F8_E4M3", "[.., OUT, IN / 16]", TILED_ORDER),
            "weight_scale_2": Plane("F32", "[..]")},
    levels="E2M1: 0, 0.5, 1, 1.5, 2, 3, 4, 6 and a sign bit",
    scales="FP8 E4M3 per 16 inputs x one FP32 number per matrix or expert",
    landing=Form.BF16_ROW,
    landing_exact=True,
    grain="128 x 64, one tile of scales",
    bytes_per_expert="OUT x IN / 2 + OUT x IN / 16 + 4",
    rules=("S-FMT-21", "S-NV-1", "S-NV-3", "S-NV-4", "S-NV-5", "S-NV-6", "S-NV-7", "S-NV-8"),
    sources=("headers and markers of the files", "model card of the set", "comfy-kitchen, Apache-2.0",
             "public cuDNN documentation"),
    golden="byte 3A holds 1.5 and then -1. The scale of row 33, inputs 80 to 95 of 128 stands at place 533",
    proof=Proof.REAL_BYTES,
    proof_record="2026-12-31: six experts of layers 2, 20 and 36 of two sets and one dense matrix. Error against "
                 "the original 9.3 to 9.5 percent, in the calibrated set 9.0 to 10.2. The nearest other reading "
                 "is a group edge one column off, 1.3 times worse or more, pull 0.01 at most. Plain scale order "
                 "35 to 74, low half first 141 or more.",
)
PLAIN = replace(
    TILED,
    name="nvfp4_plain",
    signs_in_file=f"marker format nvfp4 with group_size 16, and the file text {LAYOUT} {PLAIN_LAYOUT}",
    planes={"weight": Plane("U8", "[.., OUT, IN / 2]", "even column in the low four bits"),
            "weight_scale": Plane("F8_E4M3", "[.., OUT, IN / 16]"),
            "weight_scale_2": Plane("F32", "[..]")},
    grain="1 x 16",
    rules=("S-FMT-22", "S-NV-3", "S-NV-5"),
    sources=("headers, markers and text of the files",),
    golden="byte 3A holds -1 and then 1.5",
    proof_record="2026-12-31: six experts of layers 2, 20 and 36. Error against the original 9.3 to 9.5 percent. "
                 "The nearest other reading is a group edge one column off, 1.3 times worse or more, pull 0.01 at "
                 "most. Tiled scale order 35 or more, high half first 141 or more.",
)
PARTS = replace(
    TILED,
    name="nvfp4_parts",
    signs_in_file="file text format rba_sm120_nvfp4_v1 with scale_layout cute_32x4x4_swizzled and gain 1024.0",
    planes={"qweight": Plane("U8", "[512, OUT, IN / 2]", "even column in the low four bits"),
            "scales_swizzled": Plane("U8", "[512, OUT x IN / 16]", TILED_ORDER)},
    scales="FP8 E4M3 per 16 inputs / 1024",
    bytes_per_expert="OUT x IN / 2 + OUT x IN / 16",
    rules=("S-FMT-23", "S-FMT-2", "S-NV-3", "S-NV-5", "S-NV-6"),
    sources=("headers and text of the files", "model card of the set"),
    golden="byte 3A holds -1 and then 1.5, and scale byte 78 stands for 1 / 4",
    proof_record="2026-12-31: six experts of layers 2, 20 and 36. Error against the original 8.2 to 8.3 percent, "
                 "the number on the maker's card. The nearest other reading is a group edge one column off, 1.6 "
                 "times worse or more, pull 0.01 at most. Plain scale order 43 to 77, high half first 141 or "
                 "more.",
)


def place(outputs: int, blocks: int) -> torch.Tensor:
    """Where the scale of each row and block of 16 inputs stands in the tiled order (S-NV-6)."""
    if outputs % 128 or blocks % 4:
        refuse_damaged("weight_scale", "whole tiles of 128 rows x 64 inputs", f"{outputs} rows x {16 * blocks} inputs")
    row, block = torch.arange(outputs)[:, None], torch.arange(blocks)[None, :]
    return (512 * (row // 128 * (blocks // 4) + block // 4)
            + 16 * (row % 32) + 4 * (row % 128 // 32) + block % 4)


def whole_tiles(stored: Stored, outputs: int, inputs: int) -> None:
    """The tiled order has a place only for the scales of whole tiles."""
    if outputs % 128 or inputs % 64:
        refuse_damaged(stored.name, "whole tiles of 128 rows x 64 inputs", f"{outputs} rows x {inputs} inputs",
                       file=stored.file)


def _layout(stored: Stored) -> str:
    """The layout of a matrix with the marker format nvfp4, or nothing for another format."""
    if (stored.marker or {}).get("format") != "nvfp4":
        return ""
    only_parts(stored, ("weight", "weight_scale", "weight_scale_2"))
    marker_keys(stored, ("group_size",))
    shape = matrix_shape(stored, "weight", ("U8",))
    whole_groups(stored, 2 * shape[-1], GROUP)
    need(stored, "weight_scale", ("F8_E4M3",), (*shape[:-1], 2 * shape[-1] // GROUP))
    need(stored, "weight_scale_2", ("F32",), shape[:-2])
    signs = (stored.metadata.get(LAYOUT), (stored.marker or {}).get("group_size"))
    if signs == (None, None):
        whole_tiles(stored, shape[-2], 2 * shape[-1])
        return "tiled"
    if same(signs, (PLAIN_LAYOUT, GROUP)):
        return "plain"
    refuse_unclear(
        stored.name, [f"`{TILED.name}` ({TILED.signs_in_file})", f"`{PLAIN.name}` ({PLAIN.signs_in_file})"],
        f"Found {LAYOUT} {signs[0]} and group_size {signs[1]}, which fit neither.", file=stored.file)


def _is_part(stored: Stored) -> bool:
    if stored.metadata.get("format") != PARTS_SAY["format"] or "qweight" not in stored.parts:
        return False
    found = {key: stored.metadata.get(key) for key in PARTS_SAY}
    if found != PARTS_SAY:
        refuse_damaged(stored.name, f"the file text {PARTS_SAY}", f"{found}", file=stored.file)
    only_parts(stored, ("qweight", "scales_swizzled"), marked=False)
    shape = matrix_shape(stored, "qweight", ("U8",))
    if len(shape) != 3:
        refuse_damaged(stored.name, "a part of a bank [experts, OUT, IN / 2]", f"{list(shape)}", file=stored.file)
    experts, outputs, half = shape
    whole_tiles(stored, outputs, 2 * half)
    need(stored, "scales_swizzled", ("U8",), (experts, outputs * 2 * half // GROUP))
    return True


def _land(raw: torch.Tensor, first: str, scales: torch.Tensor, factor: torch.Tensor) -> Landing:
    """Code x scale is exact in BF16. The factor becomes the scale of every row."""
    numbers = e2m1(nibbles(raw, first), "weight") * scales.repeat_interleave(GROUP, dim=-1)
    return Landing(Form.BF16_ROW, to_bf16(numbers), factor[:, None, None].repeat(1, raw.shape[1], 1))


def _untiled(flat: torch.Tensor, raw: torch.Tensor) -> torch.Tensor:
    return flat[:, place(raw.shape[1], 2 * raw.shape[-1] // GROUP)]


def matches_tiled(stored: Stored) -> bool:
    """The marker alone."""
    return _layout(stored) == "tiled"


def matches_plain(stored: Stored) -> bool:
    """The marker with a group size, and the file text that names the plain order."""
    return _layout(stored) == "plain"


def slow_tiled(planes: Planes, experts: Sequence[int]) -> Landing:
    """High half first, scales in tiles."""
    check_planes(planes, experts, matches_tiled, "weight", fp8=("weight_scale",), marker={"format": "nvfp4"})
    raw, scales = pick(planes, "weight", experts), pick(planes, "weight_scale", experts)
    return _land(raw, "high", _untiled(e4m3(scales, "weight_scale").flatten(1), raw),
                 pick(planes, "weight_scale_2", experts))


def slow_plain(planes: Planes, experts: Sequence[int]) -> Landing:
    """Low half first, scales in row order."""
    check_planes(planes, experts, matches_plain, "weight", fp8=("weight_scale",),
                 marker={"format": "nvfp4", "group_size": GROUP}, metadata={LAYOUT: PLAIN_LAYOUT})
    raw, scales = pick(planes, "weight", experts), pick(planes, "weight_scale", experts)
    return _land(raw, "low", e4m3(scales, "weight_scale"), pick(planes, "weight_scale_2", experts))


def slow_parts(planes: Planes, experts: Sequence[int]) -> Landing:
    """Low half first, scales in tiles, and a fixed factor. ``experts`` count inside the part of 512."""
    check_planes(planes, experts, _is_part, "qweight", metadata=PARTS_SAY)
    raw, scales = pick(planes, "qweight", experts), pick(planes, "scales_swizzled", experts)
    return _land(raw, "low", _untiled(e4m3(scales, "scales_swizzled"), raw), torch.full((len(raw),), 1 / GAIN))


READERS = (Reader(TILED, matches_tiled, slow_tiled),
           Reader(PLAIN, matches_plain, slow_plain),
           Reader(PARTS, _is_part, slow_parts))
