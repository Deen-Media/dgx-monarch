"""Nested trellis: experts in 1 bit, in 2 bits, and 2 more bits that make 4 (S-FMT-31).

The code runs down a column of the matrix. The level is the caller's choice: it
hands over the planes of one level, and a level whose planes are missing is an
error, never a quiet step down to another.
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence

import torch

from .cards import Form, FormatCard, Plane, Proof
from .packing import windows, word_bits
from .reader import Landing, Planes, Reader, Stored
from .refusals import refuse_damaged

WINDOW, STRIP, RESTART = 12, 16, 512
# Gate and up come first in the codes of an expert, then down.
SHAPES = {4096: (0, 4096, 512), 512: (4096 * 512, 512, 2048)}
# SHA-256 of the rule text in the file header that this reader was written from.
RULES = {
    "1": ("3aa892a279f09a1f385e9e7e0cc115dd1f0228642af2f8c64406f17f39cad83b",),
    "2": ("0ba06a3455d899b33743555bac25118b1ec5c6a80bf5ab89f7594190e389296d",),
    "4": ("f62369293eae4c3ac58c718f1470b7cbfb693093e30d8f027b8f350434aa9fb0",
          "fa8e92ff1db1db0a15b2077011c2f0a9aa6ca84509d2d312509c6d1496caae0c"),
}

CARD = FormatCard(
    name="nested_trellis",
    version=1,
    signs_in_file="metadata text decode or decode_Nbit with a known hash, and a tensor scale_Nbit",
    planes={
        "codes_1bit": Plane("U8", "[EXPERTS, 393216]", "strips of 16 rows, in a strip column after column"),
        "codes_2bit": Plane("U8", "[EXPERTS, 786432]", "same, two words a column, first word on top"),
        "codes_4bit": Plane("U8", "[EXPERTS, 786432]", "the second 2-bit stream, as codes_2bit"),
        "table_1bit, table_2bit": Plane("I8", "[4096]"),
        "table_4bit": Plane("I16", "[2, 4096]", "first for codes_2bit, second for codes_4bit"),
        "scale_Nbit": Plane("F32", "[EXPERTS, OUT]"),
        "mix_4bit": Plane("U8", "[EXPERTS, OUT]"),
    },
    levels="I8 and I16 tables in the file, one for all layers",
    scales="one FP32 number per output row and level",
    landing=Form.INT8_ROW,
    landing_exact=True,
    grain="512 rows of one column",
    bytes_per_expert="393,216 in 1 bit, 786,432 in 2 bits, 1,572,864 in 4 bits",
    turn_in="regular 256",
    rules=("S-FMT-31", "S-FMT-5"),
    sources=("rule text in the file header",),
    rounding="4 bits: to whole numbers, half up, limited to 127",
    golden="1 bit, row 0 set and the rest 0: rows 0 to 11 read entries 1, 2, 4 .. 2048, row 12 reads 0",
    proof=Proof.REAL_BYTES,
    proof_record="2026-12-31: six experts of layers 2, 20 and 36, gate, up and down in three levels: 49 of 54 "
                 "parts are accepted. 4 bits 10.2 to 18.0 percent, 2 bits 31.5 to 36.7, 1 bit 54.5 to 61.7. A "
                 "window that runs on over 512 rows is the nearest other order, and the pull rules it and all "
                 "others out (0.22 at most where the error does not). Five of six down parts in 1 bit are NOT "
                 "accepted: 64.8 to 70.7 percent, best factor 0.74 to 0.80. No other reading explains them "
                 "either, and in every level the factor falls with the square of the error, as it does in the "
                 "accepted parts.",
)


# Type and shape of the planes of a level, without the experts. Codes hold gate and up, then down.
STORED = {
    "codes_1bit": (torch.uint8, (393216,)), "codes_2bit": (torch.uint8, (786432,)), "codes_4bit": (torch.uint8, (786432,)),
    "table_1bit": (torch.int8, (4096,)), "table_2bit": (torch.int8, (4096,)), "table_4bit": (torch.int16, (2, 4096)),
}


def _level(names: Sequence[str]) -> list[str]:
    return [level for level in ("1", "2", "4") if f"scale_{level}bit" in names]


def matches(stored: Stored) -> bool:
    """A scale_Nbit and a rule text. The text must be the one we know."""
    levels = _level(list(stored.parts))
    if not levels:
        return False
    for level in levels:
        text = stored.metadata.get(f"decode_{level}bit") or stored.metadata.get("decode")
        if text is None:
            return False
        found = hashlib.sha256(text.encode()).hexdigest()
        if found not in RULES[level]:
            refuse_damaged(stored.name, f"the known rule text for {level} bit", f"another text, {found[:12]}",
                           file=stored.file)
        scale = stored.parts[f"scale_{level}bit"]
        if scale.dtype != "F32" or len(scale.shape) != 2 or scale.shape[1] not in SHAPES:
            refuse_damaged(stored.name, "a scale [EXPERTS, 4096 or 512]", f"{list(scale.shape)}", file=stored.file)
    return True


def column_windows(raw: torch.Tensor, rows: int, columns: int, bits: int) -> torch.Tensor:
    """The window of every weight, [experts, rows, columns]."""
    pairs = raw.unflatten(1, (rows // STRIP, columns, bits, 2)).to(torch.int64)
    words = pairs[..., 0] + 256 * pairs[..., 1]
    strips = word_bits(words, 16)  # [experts, strips, columns, 16 x bits], first row on top
    stream = strips.transpose(1, 2).flatten(2).unflatten(2, (rows // RESTART, RESTART * bits))
    # Zeros in front: every 512 rows the window starts empty.
    stream = torch.cat([torch.zeros(*stream.shape[:-1], WINDOW, dtype=torch.uint8), stream], dim=-1)
    starts = (torch.arange(RESTART) + 1) * bits
    return windows(stream, starts, WINDOW, first="high").flatten(2).transpose(1, 2)


def slow(planes: Planes, experts: Sequence[int]) -> Landing:
    """One level of gate and up, or of down. The length of the scale tells which matrix it is."""
    levels, chosen = _level(list(planes)), list(experts)
    if len(levels) != 1:
        raise ValueError(f"give the planes of one level, not of {levels or 'none'}")
    level = levels[0]
    needed = {"1": ("codes_1bit", "table_1bit"), "2": ("codes_2bit", "table_2bit"),
              "4": ("codes_2bit", "codes_4bit", "table_4bit", "mix_4bit")}[level]
    missing = [name for name in needed if name not in planes]
    if missing:
        refuse_damaged(f"{level} bit experts", ", ".join(needed), f"without {', '.join(missing)}")
    for name in needed:
        if name in STORED:
            kind, size = STORED[name]
            shape = planes[name].shape[1:] if name.startswith("codes") else planes[name].shape
            if planes[name].dtype != kind or shape != size:
                refuse_damaged(name, f"{kind} {list(size)}", f"{planes[name].dtype} {list(shape)}")
    scale = planes[f"scale_{level}bit"][chosen]
    if level == "4" and (planes["mix_4bit"].dtype != torch.uint8 or planes["mix_4bit"][chosen].shape != scale.shape):
        refuse_damaged("mix_4bit", f"bytes {list(scale.shape)}",
                       f"{planes['mix_4bit'].dtype} {list(planes['mix_4bit'][chosen].shape)}")
    first, rows, columns = SHAPES[scale.shape[1]]

    def seen(name: str, bits: int) -> torch.Tensor:
        start = first * bits // 8
        return column_windows(planes[name][chosen, start:start + rows * columns * bits // 8], rows, columns, bits)

    if level == "4":
        table = planes["table_4bit"].to(torch.int64)
        base, extra = table[0][seen("codes_2bit", 2)], table[1][seen("codes_4bit", 2)]
        mix = planes["mix_4bit"][chosen].to(torch.int64)[..., None]
        numbers = ((base * 128 + extra * mix + 4096) >> 13).clamp(-127, 127).to(torch.int8)
    else:
        numbers = planes[f"table_{level}bit"][seen(f"codes_{level}bit", int(level))]
    return Landing(Form.INT8_ROW, numbers, scale[..., None], turn_in=("regular", 256))


READERS = (Reader(CARD, matches, slow),)
