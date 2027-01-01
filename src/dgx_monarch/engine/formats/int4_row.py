"""INT4 with one scale per row and the regular turn of 256."""

from __future__ import annotations

from collections.abc import Sequence

import torch

from .cards import Form, FormatCard, Plane, Proof
from .checks import (
    TURN,
    TURNED,
    check_planes,
    marker_keys,
    matrix_shape,
    must_turn,
    need,
    only_parts,
    pick,
    row_scale,
    whole_groups,
)
from .number_types import nibbles
from .reader import Landing, Planes, Reader, Stored

MARK = "convrot_w4a4"

CARD = FormatCard(
    name="int4_row",
    version=1,
    signs_in_file=f"marker format {MARK} with groups of 256",
    planes={"weight": Plane("I8", "[.., OUT, IN / 2]", "even column in the low four bits"),
            "weight_scale": Plane("F32", "[.., OUT]")},
    levels="whole number, two's complement, -8 to 7",
    scales="one FP32 number per row, multiplied. quant_group_size in the marker concerns the activations",
    landing=Form.INT8_ROW,
    landing_exact=True,
    grain="1 x 2, and 1 x 256 to undo the turn",
    bytes_per_expert="OUT x IN / 2 + 4 x OUT",
    rules=("S-FMT-27", "S-I8-4", "S-I8-5"),
    sources=("headers and markers of the files", "model card of the set", "comfy-kitchen, Apache-2.0"),
    turn_in="regular 256",
    golden="byte F1 holds 1 and then -1, byte 78 holds -8 and then 7",
    proof=Proof.REAL_BYTES,
    proof_record="2026-12-31: six experts of layers 2, 20 and 36 and one dense matrix. Error against the "
                 "original: gate and up 13.4 to 13.5 percent, down 14.9 to 15.2, dense 15.0. The scales of the "
                 "next row give 19 or more (pull 0.02 at most), every other reading 48 or more. How the maker "
                 "rounded is not known: nearest rounding gives 99.5 percent of the codes.",
)


def matches(stored: Stored) -> bool:
    """The marker names the format. Its other entries and the shapes must agree."""
    if (stored.marker or {}).get("format") != MARK:
        return False
    only_parts(stored, ("weight", "weight_scale"))
    marker_keys(stored, ("convrot", "convrot_groupsize", "quant_group_size"))
    must_turn(stored)
    shape = matrix_shape(stored, "weight", ("I8", "U8"))
    need(stored, "weight_scale", ("F32",), shape[:-1])
    whole_groups(stored, 2 * shape[-1], TURN[1])
    return True


def slow(planes: Planes, experts: Sequence[int]) -> Landing:
    """Split each byte, give the codes their sign, and leave scale and turn to the tail."""
    check_planes(planes, experts, matches, "weight", marker={"format": MARK, **TURNED})
    raw = pick(planes, "weight", experts)
    code = nibbles(raw, "low").to(torch.int16)
    signed = torch.where(code >= 8, code - 16, code).to(torch.int8)
    return Landing(Form.INT8_ROW, signed, row_scale(planes, "weight_scale", experts, raw.shape[1]), turn_in=TURN)


READERS = (Reader(CARD, matches, slow),)
