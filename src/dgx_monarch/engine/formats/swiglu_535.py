"""SwiGLU 5-3-5: five bits for gate, three for up, five for down (S-FMT-36).

Two layouts under one card. Gate and up share a byte. Down has a plane of low
4-bit parts and a plane of top bits.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch

from .cards import Form, FormatCard, Plane, Proof
from .packing import fields
from .reader import Landing, Planes, Reader, Stored
from .refusals import damaged

GATE_UP, DOWN = "swiglu_53_convrot", "lm5_bp_convrot"

CARD = FormatCard(
    name="swiglu_535",
    version=1,
    signs_in_file=f"marker format {GATE_UP} or {DOWN}",
    planes={
        "weight": Plane("U8", "gate and up [.., 2048, 512]; down [.., 512, 1024]",
                        "gate in the low five bits, up in the high three; down: even column in the low four bits"),
        "weight_hi": Plane("U8", "down only, [.., 512, 256]", "top bit of column c at bit c mod 8"),
        "weight_lut5": Plane("I8", "[32]"),
        "weight_lut3": Plane("I8", "gate and up only, [8]"),
        "weight_scale": Plane("F32", "[.., OUT]", "gate rows, then up rows"),
    },
    levels="I8 tables of 32 and 8 entries in the file",
    scales="one FP32 number per output row",
    landing=Form.INT8_ROW,
    landing_exact=True,
    grain="one row",
    bytes_per_expert="1,703,936 and 18,432 of scales",
    turn_in="regular 256",
    rules=("S-FMT-36", "S-FMT-5"),
    sources=("headers, markers and card of the files",),
    golden="byte 61 is gate code 1 and up code 3",
    proof=Proof.REAL_BYTES,
    proof_record="2026-12-31: six experts of layers 2, 20 and 36. Gate 5.18 to 5.20 percent, up 18.4 to 18.5, "
                 "down 5.23 to 5.28. Another bit order or scale order: 33 or more. Numbers one step higher are as "
                 "close as 1.004 times, and the pull rules them out (0.02 at most).",
)


def matches(stored: Stored) -> bool:
    """Decided by the marker. The shapes must then fit."""
    marker = stored.marker or {}
    named = marker.get("format")
    if named not in (GATE_UP, DOWN):
        return False
    shape = {name: part.shape for name, part in stored.parts.items()}
    weight = shape.get("weight", ())
    lead, last = weight[:-2], weight[-2:]
    want = ({"weight_scale": (*lead, 2 * last[0]), "weight_lut5": (32,), "weight_lut3": (8,)} if named == GATE_UP else
            {"weight_scale": (*lead, last[0]), "weight_lut5": (32,), "weight_hi": (*lead, last[0], last[1] // 4)}
            ) if len(last) == 2 else {"weight": "[.., rows, bytes]"}
    wrong = {name: shape.get(name) for name, size in want.items() if shape.get(name) != size}
    if wrong or not marker.get("convrot") or marker.get("convrot_groupsize") != 256:
        raise damaged(stored.name, f"{want} and a turn of 256", f"{wrong}, {dict(marker)}", file=stored.file)
    return True


def slow(planes: Planes, experts: Sequence[int]) -> Landing:
    """Code to table value. The value is already the INT8 number."""
    chosen = list(experts)
    weight, lut5 = planes["weight"][chosen], planes["weight_lut5"]
    if "weight_hi" in planes:
        code = fields(weight, 4) + 16 * fields(planes["weight_hi"][chosen], 1)
        numbers = lut5[code.long()]
    else:
        gate, up = weight & 31, weight >> 5
        numbers = torch.cat([lut5[gate.long()], planes["weight_lut3"][up.long()]], dim=1)
    return Landing(Form.INT8_ROW, numbers, planes["weight_scale"][chosen].float()[..., None], turn_in=("regular", 256))


READERS = (Reader(CARD, matches, slow),)
