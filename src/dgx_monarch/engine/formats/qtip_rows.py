"""Trellis codes along the row, 2 or 1.5 bits a weight: markers qtip_tcq_2bit and qtip_tcq_15bit.

A row is one path. It starts at 0 and is never reset, not at a group of 64 and
not at a turn group of 256. Each step brings a symbol of 4 or 3 bits and gives
two weights:

    window = (window x 2^bits + symbol) mod 1024
    pair   = table[window]
"""

from __future__ import annotations

from collections.abc import Sequence
from functools import partial

import torch

from .cards import Form, FormatCard, Plane, Proof
from .checks import TURN, count_of, marker_keys, matrix_shape, must_turn, need, only_parts, pick, whole_groups
from .number_types import e4m3
from .reader import Landing, Planes, Reader, Stored
from .refusals import refuse_damaged

GROUP = 64
WINDOW = 1024
# Bits of a symbol, by the name of the format. A symbol gives two weights.
SYMBOL = {"qtip_2bit": 4, "qtip_15bit": 3}
MARKS = {"qtip_2bit": "qtip_tcq_2bit", "qtip_15bit": "qtip_tcq_15bit"}
PARTS = ("weight", "weight_codebook_qtip", "weight_s_rel", "weight_s_channel")
PROOFS = {
    "qtip_2bit": "2026-12-31, two writers: sets Q10b, Q10c, Q32, Q33 and M3 (gate and up 33.4 to 36.8 percent, "
                 "down 33.3 to 33.6) and both versions of Q30 (28.5 to 33.3), samples of layers 2, 20 and 36. "
                 "Other bit orders 138 and more, no turn 132, rounding to whole numbers 40 and more. Close to it "
                 "are readings that differ only at an edge (a start at every 256 inputs, a circle over the row: "
                 "1.01 to 1.14 times) and the scales of the next row (1.003 times). The pull rules all of them out "
                 "(0.03 at most).",
    "qtip_15bit": "2026-12-31, sets Q10c and Q33, two experts of layer 20 each: gate and up 47.6 to 47.9 percent, "
                 "down 45.8. Other bit orders and windows 137 and more. Readings that differ only at an edge, and "
                 "the scales of the next row, are as close as 1.002 times, and the pull rules them out (0.03 at "
                 "most).",
}


def symbols(raw: torch.Tensor, bits: int) -> torch.Tensor:
    """The symbols of each row, in the order of the steps.

    4 bits: the low half of a byte, then its high half. 3 bits: a row is one
    string of bits, each byte from its highest bit to its lowest, and the first
    bit of a symbol is its highest.
    """
    if raw.dtype != torch.uint8 or raw.shape[-1] * 8 % bits:
        refuse_damaged("weight", f"bytes that hold whole symbols of {bits} bits", f"{raw.dtype} {list(raw.shape)}")
    byte = raw.to(torch.int64)
    if bits == 4:
        return torch.stack([byte % 16, byte // 16], dim=-1).flatten(-2)
    string = torch.stack([byte // 2**place % 2 for place in range(7, -1, -1)], dim=-1).flatten(-2)
    first, second, third = string.unflatten(-1, (-1, 3)).unbind(-1)
    return 4 * first + 2 * second + third


def windows(symbol: torch.Tensor, bits: int) -> torch.Tensor:
    """The window of every step, one step after the other from 0 at the start of the row."""
    window = torch.zeros(symbol.shape[:-1], dtype=torch.int64)
    steps = []
    for step in range(symbol.shape[-1]):
        window = (window * 2**bits + symbol[..., step]) % WINDOW
        steps.append(window)
    return torch.stack(steps, dim=-1)


def matches(stored: Stored, name: str) -> bool:
    """The marker names the format. Its numbers, the parts and the shapes must agree."""
    marker, bits = stored.marker or {}, SYMBOL[name]
    if marker.get("format") != MARKS[name]:
        return False
    only_parts(stored, PARTS)
    says = {"group_size": GROUP, "trellis_l": 10, "trellis_s": WINDOW // 2**bits, "trellis_v": 2,
            "trellis_r": bits / 2}
    marker_keys(stored, (*says, "convrot", "convrot_groupsize"))
    found = {key: marker.get(key) for key in says}
    if found != says:
        refuse_damaged(stored.name, f"a marker with {says}", f"{found}", file=stored.file)
    must_turn(stored)
    shape = matrix_shape(stored, "weight", ("U8",))
    whole_groups(stored, shape[-1] * 8, bits * GROUP // 2)
    inputs = shape[-1] * 16 // bits
    whole_groups(stored, inputs, TURN[1])
    need(stored, "weight_codebook_qtip", ("F32",), (WINDOW, 2))
    need(stored, "weight_s_rel", ("F8_E4M3",), (*shape[:-1], inputs // GROUP))
    need(stored, "weight_s_channel", ("F32", "F16"), shape[:-1])
    return True


def slow(planes: Planes, experts: Sequence[int], name: str) -> Landing:
    """Table value x FP8 scale of its 64 inputs, with the scale of the row left to the tail."""
    raw, table = pick(planes, "weight", experts), planes["weight_codebook_qtip"]
    if table.dtype != torch.float32 or table.shape != (WINDOW, 2):
        refuse_damaged("weight_codebook_qtip", f"FP32 [{WINDOW}, 2]", f"{table.dtype} {list(table.shape)}")
    count_of(~torch.isfinite(table), "weight_codebook_qtip", "finite numbers", "others")
    step = windows(symbols(raw, SYMBOL[name]), SYMBOL[name])
    value = table[step].flatten(-2)
    relative = e4m3(pick(planes, "weight_s_rel", experts), "weight_s_rel")
    if relative.shape != (*value.shape[:2], value.shape[2] // GROUP):
        refuse_damaged("weight_s_rel", f"one for {GROUP} inputs", f"{list(relative.shape)}")
    channel = pick(planes, "weight_s_channel", experts)
    if channel.dtype not in (torch.float32, torch.float16) or channel.shape != value.shape[:2]:
        refuse_damaged("weight_s_channel", f"FP32 or FP16 {list(value.shape[:2])}",
                       f"{channel.dtype} {list(channel.shape)}")
    count_of(~torch.isfinite(channel), "weight_s_channel", "finite scales", "others")
    numbers = value * relative[..., torch.arange(value.shape[2]) // GROUP]
    return Landing(Form.BF16_ROW, numbers, channel.to(torch.float32)[..., None], turn_in=TURN)


def _card(name: str) -> FormatCard:
    bits = SYMBOL[name]
    order = {4: "symbols of 4 bits, the low half of a byte first",
             3: "symbols of 3 bits in one string, highest bit of a byte first"}[bits]
    return FormatCard(
        name=name,
        version=1,
        signs_in_file=f"marker format {MARKS[name]} with group_size 64, trellis_l 10 and a turn in groups of 256",
        planes={"weight": Plane("U8", f"[.., OUT, {bits} x IN / 16]", order),
                "weight_codebook_qtip": Plane("F32", "[1024, 2]", "one table for the matrix or bank"),
                "weight_s_rel": Plane("F8_E4M3", "[.., OUT, IN / 64]"),
                "weight_s_channel": Plane("F32 or F16", "[.., OUT]")},
        levels=f"two table values a step. The window is the last 10 bits of the row: window x {2**bits} + symbol, "
               "mod 1024, from 0 at the start of the row, with no reset inside the row",
        scales="FP8 E4M3 per 64 inputs, times one number per row. No rounding to whole numbers",
        landing=Form.BF16_ROW,
        landing_exact=False,
        grain="1 x IN, because the window runs along the whole row",
        bytes_per_expert=f"{bits} x OUT x IN / 16 + OUT x IN / 64 + 4 (or 2) x OUT",
        rules=("S-FMT-32", "S-NV-5", "S-I8-4", "S-I8-5"),
        sources=("headers and markers of the files", "QTIP paper, arXiv 2406.11235"),
        turn_in="regular 256",
        golden={4: "bytes 21 43 give the symbols 1, 2, 3, 4 and the windows 1, 18, 291, 564",
                3: "bytes 29 CB B8 give the symbols 1, 2, 3, 4, 5, 6, 7, 0 and start with the windows 1, 10, 83"}[bits],
        proof=Proof.REAL_BYTES if name in PROOFS else Proof.NONE,
        proof_record=PROOFS.get(name, ""),
        open_point="" if name in PROOFS else "not yet run.",
    )


READERS = tuple(Reader(_card(name), partial(matches, name=name), partial(slow, name=name)) for name in SYMBOL)
