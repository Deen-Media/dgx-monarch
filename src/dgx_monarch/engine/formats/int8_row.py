"""INT8 with one scale per row, with or without the regular turn of 256."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace

import torch

from .cards import Form, FormatCard, Plane, Proof
from .checks import (
    TURN,
    TURNED,
    check_planes,
    count_of,
    marker_keys,
    matrix_shape,
    need,
    only_parts,
    pick,
    row_scale,
    turn_of_marker,
    whole_groups,
)
from .reader import Landing, Planes, Reader, Stored
from .refusals import refuse_unclear

MARK = "int8_tensorwise"
# One publisher writes no marker and says this in the file's own text.
SAYS_TURNED = "rotated and stored in 8 bits"

CARD = FormatCard(
    name="int8_row",
    version=1,
    signs_in_file=f"marker format {MARK} with convrot true and groups of 256, or the file text says "
                  f"'{SAYS_TURNED}'",
    planes={"weight": Plane("I8", "[.., OUT, IN]"), "weight_scale": Plane("F32", "[.., OUT] or [.., OUT, 1]")},
    levels="the whole number itself, -127 to 127",
    scales="one FP32 number per row, multiplied",
    landing=Form.INT8_ROW,
    landing_exact=True,
    grain="1 x 1, and 1 x 256 to undo the turn",
    bytes_per_expert="OUT x IN + 4 x OUT",
    rules=("S-FMT-13", "S-I8-1", "S-I8-2", "S-I8-3", "S-I8-4", "S-I8-5"),
    sources=("headers and markers of the files", "model card of the set"),
    turn_in="regular 256",
    golden="code 2 alone in column 0 with scale 8 gives 1 or -1 in all 256 columns, -1 in column 3",
    proof=Proof.REAL_BYTES,
    proof_record="2026-12-31: six experts of layers 2, 20 and 36 and one dense matrix. Error against the "
                 "original: gate and up 0.74 to 0.75 percent, down 0.82 to 0.84, dense 0.83. Numbers one step "
                 "higher 2.7 or more, scales of the next row 12 or more. Without the turn 136 to 137, with "
                 "another table 141. A calibrated dense matrix has 1.3, and one from a file without a marker "
                 "0.83.",
)
FLAT = replace(
    CARD,
    name="int8_row_unturned",
    signs_in_file=f"marker format {MARK} with convrot false",
    grain="1 x 1",
    rules=("S-FMT-13", "S-I8-1", "S-I8-2", "S-I8-3"),
    turn_in="none",
    golden="codes 2 and -3 with scale 0.5 are 1 and -1.5",
    proof=Proof.ARITHMETIC,
    proof_record="",
    open_point="No transformer matrix is stored this way, so no original was compared.",
)


def _turned(stored: Stored) -> bool | None:
    """Whether the matrix is turned, or None if this is another format."""
    marked = stored.marker is not None
    if marked and (stored.marker or {}).get("format") != MARK:
        return None
    if not marked and {name: part.dtype for name, part in stored.parts.items()} != {
            "weight": "I8", "weight_scale": "F32"}:
        return None
    only_parts(stored, ("weight", "weight_scale"))
    marker_keys(stored, ("convrot", "convrot_groupsize"))
    shape = matrix_shape(stored, "weight", ("I8",))
    scale = stored.parts["weight_scale"].shape
    need(stored, "weight_scale", ("F32",), shape[:-1] if len(scale) < len(shape) else (*shape[:-1], 1))
    says = turn_of_marker(stored)
    if says is None and not marked and any(SAYS_TURNED in text for text in stored.metadata.values()):
        says = True
    if says is None:
        refuse_unclear(stored.name, [f"`{CARD.name}` (turned in groups of 256)", f"`{FLAT.name}` (not turned)"],
                       "A marker with `convrot` true or false would decide.", file=stored.file)
    if says:
        whole_groups(stored, shape[-1], TURN[1])
    return says


def matches(stored: Stored) -> bool:
    """Turned, by the marker or by the text of the file."""
    return _turned(stored) is True


def matches_flat(stored: Stored) -> bool:
    """Not turned, by the marker."""
    return _turned(stored) is False


def _read(planes: Planes, experts: Sequence[int]) -> tuple[torch.Tensor, torch.Tensor]:
    codes = pick(planes, "weight", experts)
    count_of(codes == -128, "weight", "codes from -127 to 127", "codes of -128")
    return codes, row_scale(planes, "weight_scale", experts, codes.shape[1])


def slow(planes: Planes, experts: Sequence[int]) -> Landing:
    """The stored numbers and scales, and the turn that is still to be undone."""
    check_planes(planes, experts, matches, "weight", marker={"format": MARK, **TURNED})
    codes, scale = _read(planes, experts)
    return Landing(Form.INT8_ROW, codes, scale, turn_in=TURN)


def slow_flat(planes: Planes, experts: Sequence[int]) -> Landing:
    """The same without a turn."""
    check_planes(planes, experts, matches_flat, "weight", marker={"format": MARK, "convrot": False})
    return Landing(Form.INT8_ROW, *_read(planes, experts))


READERS = (Reader(CARD, matches, slow), Reader(FLAT, matches_flat, slow_flat))
