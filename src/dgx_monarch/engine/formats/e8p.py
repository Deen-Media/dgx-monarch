"""Groups of eight weights from a table of 256 positive rows, with one sign bit for each weight."""

from __future__ import annotations

from collections.abc import Sequence

import torch

from .cards import Form, FormatCard, Plane, Proof
from .checks import (
    TURN,
    count_of,
    marker_keys,
    matrix_shape,
    must_turn,
    need,
    only_parts,
    pick,
    row_scale,
    whole_groups,
)
from .number_types import e4m3
from .reader import Landing, Planes, Reader, Stored
from .refusals import refuse_damaged

MARK = "quip_e8p_2bit"
GROUP = 64
POINT = 8

CARD = FormatCard(
    name="e8p",
    version=1,
    signs_in_file=f"marker format {MARK} with group_size 64 and a turn in groups of 256",
    planes={"weight_idx": Plane("U8", "[.., OUT, IN / 8]", "one row number of the table for 8 inputs"),
            "weight_signs": Plane("U8", "[.., OUT, IN / 8]", "input c has bit c mod 8, counted from the lowest"),
            "weight_codebook_e8p": Plane("F32", "[256, 8]", "one table for the matrix or bank"),
            "weight_s_rel": Plane("F8_E4M3", "[.., OUT, IN / 64]"),
            "weight_s_channel": Plane("F32", "[.., OUT]")},
    levels="a table value, which is positive, and minus it where the sign bit is 1. No parity and no shift",
    scales="FP8 E4M3 per 64 inputs, times one FP32 number per row. No rounding to whole numbers",
    landing=Form.BF16_ROW,
    landing_exact=False,
    grain="1 x 8, and 1 x 256 to undo the turn",
    bytes_per_expert="OUT x IN / 4 + OUT x IN / 64 + 4 x OUT",
    rules=("S-FMT-54", "S-NV-5", "S-I8-4", "S-I8-5"),
    sources=("headers, markers and quantization.json of the files",),
    turn_in="regular 256",
    golden="table row 1 to 8 with sign byte 05 gives -1, 2, -3, 4, 5, 6, 7, 8",
    proof=Proof.REAL_BYTES,
    proof_record="2026-12-31, set Q13, six experts of layers 2, 20 and 36: 30.5 to 30.6 percent. The original, "
                 "encoded again, gives every sign and every table row (100.00 percent). Nearest other readings: "
                 "the scales of the next row 30.7 to 59, small scales of the next group 32.7 to 33.0, rounded to "
                 "whole numbers 48. The pull rules them out (0.02 at most).",
)


def matches(stored: Stored) -> bool:
    """The marker names the format. Its groups, the parts and the shapes must agree."""
    marker = stored.marker or {}
    if marker.get("format") != MARK:
        return False
    only_parts(stored, tuple(CARD.planes))
    marker_keys(stored, ("group_size", "convrot", "convrot_groupsize"))
    must_turn(stored)
    if marker.get("group_size") != GROUP:
        refuse_damaged(stored.name, f"groups of {GROUP}", f"group_size {marker.get('group_size')}", file=stored.file)
    shape = matrix_shape(stored, "weight_idx", ("U8",))
    whole_groups(stored, shape[-1] * POINT, TURN[1])
    need(stored, "weight_signs", ("U8",), shape)
    need(stored, "weight_codebook_e8p", ("F32",), (256, POINT))
    need(stored, "weight_s_rel", ("F8_E4M3",), (*shape[:-1], shape[-1] * POINT // GROUP))
    need(stored, "weight_s_channel", ("F32",), shape[:-1])
    return True


def slow(planes: Planes, experts: Sequence[int]) -> Landing:
    """Table row, signs, then the FP8 scale. The scale of the row is left to the tail."""
    index, sign = pick(planes, "weight_idx", experts), pick(planes, "weight_signs", experts)
    table = planes["weight_codebook_e8p"]
    if index.dtype != torch.uint8 or sign.dtype != torch.uint8 or index.ndim != 3 or sign.shape != index.shape:
        refuse_damaged("weight_idx", "two planes of bytes [experts, OUT, IN / 8]",
                       f"{list(index.shape)}, {list(sign.shape)}")
    if table.dtype != torch.float32 or table.shape != (256, POINT):
        refuse_damaged("weight_codebook_e8p", f"FP32 [256, {POINT}]", f"{table.dtype} {list(table.shape)}")
    count_of(~(torch.isfinite(table) & (table >= 0)), "weight_codebook_e8p", "finite numbers from 0 up", "others")
    size = table[index.long()]
    minus = torch.stack([sign // 2**place % 2 for place in range(POINT)], dim=-1)
    value = torch.where(minus == 1, -size, size).flatten(-2)
    relative = e4m3(pick(planes, "weight_s_rel", experts), "weight_s_rel")
    if relative.shape != (*value.shape[:2], value.shape[2] // GROUP):
        refuse_damaged("weight_s_rel", f"one for {GROUP} inputs", f"{list(relative.shape)}")
    numbers = value * relative[..., torch.arange(value.shape[2]) // GROUP]
    return Landing(Form.BF16_ROW, numbers, row_scale(planes, "weight_s_channel", experts, value.shape[1]), turn_in=TURN)


READERS = (Reader(CARD, matches, slow),)
