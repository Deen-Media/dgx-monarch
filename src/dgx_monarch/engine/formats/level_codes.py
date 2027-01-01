"""Packed codes of 3, 4, 5 and 6 bits that become INT8 numbers: W3A8, W4A8, W5A8, W6A8.

One contract for all four. A code chooses a level, the level times a relative
scale is rounded to a whole number, and one scale per row does the rest. The
rounding belongs to the format: these files are made for INT8 arithmetic.
"""

from __future__ import annotations

from collections.abc import Sequence
from functools import partial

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

GROUP = 16
# Largest share of the numbers of one expert that the limit may cut. Good files: 0.3 percent at most. The bad one: 7 or more. Ours.
BEYOND = 0.02
MARKS = {3: "w3a8_int8", 4: "asym_w4a8_int8", 5: "w5a8_int8", 6: "w6a8_int8"}
# Widths of the planes of a row, lowest bits of the code first (S-FMT-16).
WIDTHS = {3: (2, 1), 4: (4,), 5: (4, 1), 6: (4, 2)}
PROOFS = {
    3: "2026-12-31: six experts of layers 2, 20 and 36 of two sets and one dense matrix. Error 14.9 to "
                 "15.0 percent, calibrated 15.1 to 17.4. Encoding the original again gives every stored code of "
                 "the set that is not calibrated, and fewer without the rounding or the limit. In the calibrated "
                 "set the pull shows both steps (0.17 at most). Numbers one step higher are 1.01 times worse or "
                 "more, a group edge one column off 1.1 times, both with a pull of 0.02 at most. Scales in tiles "
                 "39 or more, other bit orders 92 or more.",
    4: "2026-12-31: six experts of layers 2, 20 and 36 of four sets and one dense matrix of three. "
                 "Error 7.3 percent, calibrated 7.3 to 8.4. Encoding the original again gives every stored code "
                 "in two sets and 98.6 percent without the rounding. In a third set it gives 99.7 percent, which "
                 "is too few to show the rounding there. Numbers one step higher are 1.04 times worse or more, a "
                 "group edge one column off 1.3 times, both with a pull of 0.01 at most. Scales in tiles 36 or "
                 "more. A fifth set with the same marker was made without rounding and limit: 20 percent if it is "
                 "read by this rule, 7.1 without. It is refused.",
    6: "2026-12-31: one dense matrix of layer 2. Error 2.06 percent. Encoding the original again gives "
                 "99.98 percent of the stored codes, 99.97 without the limit and 94.1 without the rounding. "
                 "Numbers one step higher 3.5, a group edge one column off 8.6, scales in tiles 36. No other bit "
                 "order is free of code 0. No expert bank with 6 bits is known.",
}
OPEN = {5: "No published file with 5 bits is known, so the marker name and the reading were never met."}


def field(plane: torch.Tensor, column: torch.Tensor, width: int) -> torch.Tensor:
    """The ``width`` bits of each column. The first column of a byte is in its lowest bits."""
    each = 8 // width
    byte = plane.to(torch.int32) & 255
    return byte[..., column // each] // 2 ** (width * (column % each)) % 2**width


def codes(raw: torch.Tensor, bits: int) -> torch.Tensor:
    """The codes of each row from its one or two planes, 0 to 2^bits - 1."""
    if raw.dtype not in (torch.int8, torch.uint8) or raw.shape[-1] * 8 % bits:
        refuse_damaged("weight", f"bytes with {bits} bits a weight", f"{raw.dtype} {list(raw.shape)}")
    column = torch.arange(raw.shape[-1] * 8 // bits)
    out, start, place = torch.zeros(*raw.shape[:-1], len(column), dtype=torch.int32), 0, 1
    for width in WIDTHS[bits]:
        size = len(column) * width // 8
        out += place * field(raw[..., start:start + size], column, width)
        start, place = start + size, place * 2**width
    return out


def levels(code: torch.Tensor, bits: int, table: torch.Tensor | None) -> torch.Tensor:
    """The level of each code: from the table in the file, or code minus the middle (S-FMT-17)."""
    if bits >= 5:
        count_of(code == 0, "weight", "no code 0", "codes of 0")
        return (code - 2 ** (bits - 1)).to(torch.float32)
    if table is None:
        refuse_damaged("weight_codebook", f"a table of {2**bits} levels", "nothing")
    if table.dtype != torch.float32 or table.shape != (2**bits,) or not bool(torch.isfinite(table).all()):
        refuse_damaged("weight_codebook", f"{2**bits} finite FP32 levels", f"{table.dtype} {list(table.shape)}")
    return table[code.long()]


def products(planes: Planes, experts: Sequence[int], bits: int) -> torch.Tensor:
    """Level x relative scale of each weight, before it is made a whole number."""
    raw = pick(planes, "weight", experts)
    code = codes(raw, bits)
    relative = e4m3(pick(planes, "weight_s_rel", experts), "weight_s_rel")
    if relative.shape != (*code.shape[:2], code.shape[2] // GROUP):
        refuse_damaged("weight_s_rel", f"one for {GROUP} inputs", f"{list(relative.shape)}")
    column = torch.arange(code.shape[2])
    return levels(code, bits, planes.get("weight_codebook")) * relative[..., column // GROUP]


def slow(planes: Planes, experts: Sequence[int], bits: int) -> Landing:
    """The products rounded to the nearest whole number, ties to even, -127 to 127 (S-FMT-18).

    One published set has this marker but was made without the limit. Read here,
    its largest weights would be cut, so it is refused. Each expert is asked
    alone, so the answer does not depend on which experts a rank reads together.
    """
    whole = products(planes, experts, bits).round()
    beyond = float((whole.abs() > 127).float().mean(dim=(1, 2)).max())
    if beyond > BEYOND:
        refuse_damaged("weight", f"at most {BEYOND:.0%} of the numbers beyond 127", f"{beyond:.1%}, so the file was "
                       "not made for INT8 numbers")
    return Landing(Form.INT8_ROW, whole.clamp(-127, 127).to(torch.int8),
                   row_scale(planes, "weight_s_channel", experts, whole.shape[1]), turn_in=TURN)


def matches(stored: Stored, bits: int) -> bool:
    """The marker names the format. Its groups, its turn and the shapes must agree."""
    marker = stored.marker or {}
    if marker.get("format") != MARKS[bits]:
        return False
    table = ("weight_codebook",) if bits < 5 else ()
    only_parts(stored, ("weight", "weight_s_rel", "weight_s_channel", *table))
    marker_keys(stored, ("convrot", "convrot_groupsize", "group_size"))
    must_turn(stored)
    if marker.get("group_size") != GROUP:
        refuse_damaged(stored.name, f"groups of {GROUP}", f"group_size {marker.get('group_size')}", file=stored.file)
    shape = matrix_shape(stored, "weight", ("I8", "U8"))
    whole_groups(stored, shape[-1] * 8, bits)
    inputs = shape[-1] * 8 // bits
    whole_groups(stored, inputs, TURN[1])
    need(stored, "weight_s_rel", ("F8_E4M3",), (*shape[:-1], inputs // GROUP))
    need(stored, "weight_s_channel", ("F32",), shape[:-1])
    if table:
        need(stored, "weight_codebook", ("F32",), (2**bits,))
    return True


def _card(bits: int) -> FormatCard:
    orders = {4: "even column in the low four bits", 2: "four columns a byte, first column lowest",
              1: "eight columns a byte, first column lowest"}
    table = {"weight_codebook": Plane("F32", f"[{2**bits}], one for the matrix or bank")} if bits < 5 else {}
    golden = {
        3: "low bytes E4 and 1B with top byte F0 give the codes 0, 1, 2, 3, 7, 6, 5, 4",
        4: "byte 21 holds code 1 and then code 2",
        5: "low byte 21 with top bits 2 gives the codes 1 and 18, which are the levels -15 and 2",
        6: "low byte 21 with top bits 9 gives the codes 17 and 34, which are the levels -15 and 2",
    }[bits]
    return FormatCard(
        name=f"w{bits}a8",
        version=1,
        signs_in_file=f"marker format {MARKS[bits]} with group_size 16 and a turn in groups of 256",
        planes={"weight": Plane("I8", f"[.., OUT, {bits} x IN / 8]", "; then ".join(
                    f"{width} bits: {orders[width]}" for width in WIDTHS[bits])),
                "weight_s_rel": Plane("F8_E4M3", "[.., OUT, IN / 16]"),
                "weight_s_channel": Plane("F32", "[.., OUT]"), **table},
        levels="table in the file, no default" if bits < 5 else f"code - {2 ** (bits - 1)}, and code 0 is refused",
        scales="FP8 E4M3 per 16 inputs, rounding, then one FP32 number per row",
        rounding="level x FP8 scale to the nearest whole number, ties to even, limited to -127 to 127",
        landing=Form.INT8_ROW,
        landing_exact=True,
        grain="1 x 16, and 1 x 256 to undo the turn",
        bytes_per_expert=f"{bits} x OUT x IN / 8 + OUT x IN / 16 + 4 x OUT",
        rules=("S-FMT-16", "S-FMT-17", "S-FMT-18", "S-FMT-19", "S-NV-5", "S-I8-4", "S-I8-5"),
        sources=("headers and markers of the files", "comfy-kitchen, Apache-2.0"),
        turn_in="regular 256",
        golden=golden,
        proof=Proof.REAL_BYTES if bits in PROOFS else Proof.ARITHMETIC,
        proof_record=PROOFS.get(bits, ""),
        open_point="" if bits in PROOFS else OPEN[bits],
    )


READERS = tuple(Reader(_card(bits), partial(matches, bits=bits), partial(slow, bits=bits)) for bits in MARKS)
