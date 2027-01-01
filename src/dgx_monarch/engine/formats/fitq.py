"""FITQ 2.0: tiles of 16 x 16 weights behind a hashed window (S-FMT-43 to 48).

Two cards. ``fitq`` has one code for a whole bank or matrix, named in its
marker. ``fitq_per_expert`` has a code for each expert, and blocks by code.

Table and formulas follow the FITQ 2.0 format text by Morrowmake, CC BY 4.0,
with its decoder statements under Apache-2.0.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from typing import NamedTuple

import torch

from .cards import Form, FormatCard, Plane, Proof
from .checks import (
    as_stored,
    check_experts,
    check_planes,
    is_factor,
    marker_keys,
    need,
    only_parts,
    own_marker,
    pick,
    same,
)
from .packing import json_of, windows, word_bits
from .reader import Landing, Planes, Reader, Stored
from .refusals import refuse_damaged

TILE, VALUES = 16, 256
# Codes, row scales and signs of an expert bank, and of a dense matrix, with their types.
PARTS = (("streams", "s_row", "sign_in"), ("weight", "weight_scale", "weight_sign_in"))
TYPES = ("I32", "F32", "I32")
# Entries of the marker. ``kind`` names the sort of matrix and changes nothing.
ENTRIES = ("version", "code", "unit", "rot_in", "rot_out", "in_features", "out_features", "kind")
K0 = (0xA4B0A0D3, 0x56A38BFB, 0x67BC822D, 0xED744423)
K1 = (0xCA260199, 0xE0A3BAE7, 0x30541CA5, 0x6764AA37)


class Code(NamedTuple):
    """One line of the code table. ``unit`` is the default, used only where the file has none."""

    values: int
    window: int
    step: int
    fine: int
    coarse_factor: int
    fine_factor: int
    centre: float
    family: str
    unit: float

    @property
    def coarse_words(self) -> int:
        """Words of 32 bits that form the circle of a tile."""
        return -(-VALUES // self.values * self.step // 32)

    @property
    def words(self) -> int:
        """All words of a tile."""
        return self.coarse_words + VALUES * self.fine // 32


CODES = {
    "fq0p5": Code(16, 32, 8, 0, 1, 0, 1.5, "linear", 0.7529288530349731),
    "fq0p75": Code(16, 32, 12, 0, 1, 0, 1.0, "ternary", 1.28297448),
    "fq1": Code(8, 32, 8, 0, 1, 0, 7.5, "U4", 0.20955482125282288),
    "fq1p25": Code(8, 32, 10, 0, 1, 0, 15.0, "Q2", 0.1490979939699173),
    "fq1p5": Code(8, 32, 12, 0, 1, 0, 15.0, "Q2", 0.15032513),
    "fq1p75": Code(4, 32, 7, 0, 1, 0, 15.0, "Q2", 0.16106264),
    "fq2": Code(4, 32, 8, 0, 1, 0, 22.5, "Q3", 0.1252448558807373),
    "fq2p5": Code(4, 32, 10, 0, 1, 0, 22.5, "Q3", 0.13025465607643127),
    "fq3": Code(4, 32, 8, 1, 1, 8, 19.0, "Q2", 0.14904827),
    "fq3p5": Code(4, 24, 6, 2, 1, 4, 21.0, "Q2", 0.14546478),
    "fq4": Code(4, 32, 8, 2, 1, 4, 28.5, "Q3", 0.12019884),
    "fq4p5": Code(4, 32, 10, 2, 1, 4, 28.5, "Q3", 0.12347698956727982),
    "fq5": Code(4, 32, 8, 3, 4, 7, 114.5, "Q3", 0.03301749),
    "fq5p5": Code(4, 24, 6, 4, 3, 4, 97.5, "Q3", 0.03854005),
    "fq6": Code(4, 32, 8, 4, 3, 4, 120.0, "Q4", 0.0354977548122406),
}
# The signs are stored once for a head of so many experts.
PER_HEAD = 256
# The number in the byte code of an expert is the place in this list. The metadata repeats it.
PER_EXPERT = ("fq1", "fq1p75", "fq2", "fq2p5", "fq3", "fq3p5", "fq4", "fq4p5")


def coarse_values(window: torch.Tensor, family: str) -> torch.Tensor:
    """Window numbers [.., steps] to values [.., steps, V] (S-FMT-44). Step t uses pair t mod 4 of the keys."""
    phase = torch.arange(window.shape[-1]) % 4
    hashed = [_times(window, torch.tensor(key)[phase]) for key in (K0, K1)]
    a, b = (torch.stack([h >> 8 * lane & 255 for lane in range(4)], dim=-1) for h in hashed)
    if family == "linear":
        return torch.cat([a >> 2 * group & 3 for group in range(4)], dim=-1)
    if family == "ternary":
        return torch.cat([torch.tensor([0, 1, 1, 2])[a >> 2 * group & 3] for group in range(4)], dim=-1)
    if family == "U4":
        return torch.cat([a & 15, a >> 4], dim=-1)
    sum_a, sum_b = (a & 15) + (a >> 4), (b & 15) + (b >> 4)
    # Q2 has a second group of four only where a step gives eight values; decode_tiles cuts it.
    return {"Q2": torch.cat([sum_a, sum_b], dim=-1), "Q3": sum_a + (b & 15), "Q4": sum_a + sum_b}[family]


def _times(window: torch.Tensor, key: torch.Tensor) -> torch.Tensor:
    """Product modulo 2^32, in two halves so that 64 bits are enough."""
    return ((window & 0xFFFF) * key + (((window >> 16) * key & 0xFFFF) << 16)) & 0xFFFFFFFF


def fine_values(words: torch.Tensor, bits: int) -> torch.Tensor:
    """Fine words [.., n] to values [.., 64, 4], one byte lane a value (S-FMT-45)."""
    lanes = torch.stack([words >> 8 * lane & 255 for lane in range(4)], dim=-1)  # [.., n, 4]
    if bits != 3:
        steps = 8 // bits
        return torch.stack([lanes >> bits * s & (1 << bits) - 1 for s in range(steps)], dim=-2).flatten(-3, -2)
    u0, u1, u2 = lanes.unflatten(-2, (-1, 3)).unbind(-2)
    eight = [u >> shift & 7 for u in (u0, u1, u2) for shift in (0, 3)]
    eight += [u0 >> 6 | (u1 >> 6 & 1) << 2, u1 >> 7 | (u2 >> 6) << 1]
    return torch.stack(eight, dim=-2).flatten(-3, -2)


def decode_tiles(streams: torch.Tensor, name: str) -> torch.Tensor:
    """Words [experts, OUT / 16, IN / 16 x W] to the whole numbers q [experts, OUT, IN].

    Output blocks come first, then input blocks, then the words of one tile.
    """
    code = CODES[name]
    tiles = (streams.to(torch.int64) & 0xFFFFFFFF).unflatten(2, (-1, code.words))
    count = VALUES // code.values
    circle = word_bits(tiles[..., :code.coarse_words], 32)[..., :count * code.step]
    starts = (torch.arange(count) + 1) * code.step - code.window
    coarse = coarse_values(windows(circle, starts, code.window, first="high"), code.family)[..., :code.values]
    q = code.coarse_factor * coarse
    if code.fine:
        q = q + code.fine_factor * fine_values(tiles[..., code.coarse_words:], code.fine)
    # [experts, out blocks, in blocks, 16 outputs, 16 inputs]
    return q.flatten(-2).unflatten(-1, (TILE, TILE)).transpose(2, 3).flatten(3, 4).flatten(1, 2)


def signs(words: torch.Tensor) -> torch.Tensor:
    """Sign words [.., n] to plus and minus 1, [.., 32 n]. Lowest bit first, a set bit is minus."""
    wide = words.to(torch.int64)
    bits = torch.stack([wide >> place & 1 for place in range(32)], dim=-1).flatten(-2)
    return 1 - 2 * bits.to(torch.float32)


def land(streams: torch.Tensor, name: str, unit: float, s_row: torch.Tensor, sign_in: torch.Tensor) -> Landing:
    """Shared end of both cards. ``s_row`` [experts, OUT], ``sign_in`` [1 or experts, IN / 32] words."""
    code, factor = CODES[name], signs(sign_in)
    centred = 2 * decode_tiles(streams, name) - int(2 * code.centre)  # twice the value, always whole
    columns = centred.shape[2]
    turn = ("sylvester", turn_size(columns))
    if code.centre == int(code.centre):
        centred, step = centred // 2, 1.0
    else:
        step = 0.5
    scale = (torch.tensor(unit * step, dtype=torch.float32) * s_row.to(torch.float32))[..., None]
    if name in ("fq5", "fq5p5"):  # twice the value reaches 229 and 195, too much for INT8
        return Landing(Form.BF16_ROW, centred.to(torch.float32), scale, turn_in=turn, input_factor=factor)
    return Landing(Form.INT8_ROW, centred.to(torch.int8), scale, turn_in=turn, input_factor=factor)


CARD = FormatCard(
    name="fitq",
    version=1,
    signs_in_file="marker format fitq2, version 2.0",
    planes={
        "streams or weight": Plane("I32", "[EXPERTS, OUT / 16, IN / 16 x W], dense without EXPERTS",
                                   "output blocks first, the W words of a tile together"),
        "s_row or weight_scale": Plane("F32", "[EXPERTS, OUT]"),
        "sign_in or weight_sign_in": Plane("I32", "[IN / 32], one for a head", "lowest bit first"),
    },
    levels="a hash of the window gives whole numbers q; the table of codes holds the centre",
    scales="one FP32 number per output row, times the unit in the marker",
    landing=Form.INT8_ROW,
    landing_exact=False,
    rounding="the landing multiplies the unit with the row scale first. The rule text has (q - centre) x unit first, so the "
             "last bit in FP32 may differ: 25 to 33 percent of the turned weights, by 2.2e-7 at most",
    grain="one tile of 16 x 16",
    bytes_per_expert="bits x 393,216 and 18,432 of scales",
    turn_in="Sylvester 512 for 512 inputs, else 1024, then one sign per input",
    rules=("S-FMT-43", "S-FMT-44", "S-FMT-45", "S-FMT-46", "S-FMT-47"),
    sources=("FITQ 2.0 format text, CC BY 4.0", "headers and markers of the files"),
    golden="window 1 at step 0 of fq2 gives q 25, 11, 17, 24",
    proof=Proof.REAL_BYTES,
    proof_record="2026-12-31: six experts of layers 2, 20 and 36 of two sets, and eight dense matrices. 2.5 bits "
                 "25.4 to 26.3 percent, 2 bits 32.4 to 43.1, 1.25 bits 52.0 to 62.9, 1 bit 62.4 to 63.5, dense "
                 "2.7 to 8.8 at 6 to 4 bits. Other orders of words, tiles and signs 133 or more. Scales of the "
                 "next row and numbers one step higher are as close as 1.001 times, and the pull rules them out "
                 "(0.07 at most). Two parts of the 1.35 bit set are NOT accepted: one down part (65.9, best "
                 "factor 0.77) and one up part (62.4, bend 0.102).",
)

CARD_PER_EXPERT = replace(
    CARD,
    name="fitq_per_expert",
    signs_in_file="metadata format expert-bits-v1 after the word of the model, with the list of codes",
    planes={
        "code": Plane("U8", "[4096]", "place in the list of codes"),
        "fq..": Plane("I32", "[n, OUT / 16, IN / 16 x W]", "one block a code for the layer, by rising expert number"),
        "s_row": Plane("F32", "[4096, OUT]"),
        "sign_in": Plane("I32", "[16, IN / 32]", "one row a head"),
    },
    scales="one FP32 number per output row, times the default unit of the code. The file holds no unit",
    bytes_per_expert="393,216 to 1,769,472 and 18,432 of scales",
    rules=(*CARD.rules, "S-FMT-48"),
    proof_record="2026-12-31: six experts of layers 2, 20 and 36, and one expert of each code: 4.5 bits 6.4 to "
                 "7.8 percent, 4 bits 9.2 to 10.9, 3.5 bits 12.9 to 14.4, 3 bits 17.4 to 20.7, 2 bits 33.2 to "
                 "42.8, 1.75 bits 40.9 to 49.2, 1 bit 64.6 for gate and up. Other orders of words, tiles and "
                 "signs 136 or more. Scales of the next row and numbers one step higher are as close as 1.001 "
                 "times, and the pull rules them out (0.12 at most). The down part in 1 bit is NOT accepted: 71.7 "
                 "percent, best factor 0.76.",
)


def turn_size(inputs: int) -> int:
    """The length of the turn over so many inputs (S-FMT-46)."""
    return 512 if inputs == 512 else 1024


def matches(stored: Stored) -> bool:
    """The marker names format, code and turn. Parts, types and shapes must fit."""
    marker = stored.marker or {}
    if marker.get("format") != "fitq2":
        return False
    names = PARTS[1] if "weight" in stored.parts else PARTS[0]
    only_parts(stored, names)
    marker_keys(stored, ENTRIES)
    streams, scale, sign = (need(stored, name, (kind,)).shape for name, kind in zip(names, TYPES, strict=True))
    code, unit = marker.get("code"), marker.get("unit")
    if not isinstance(code, str) or code not in CODES or marker.get("version") != "2.0":
        refuse_damaged(stored.name, "a known code and version 2.0", f"{dict(marker)}", file=stored.file)
    if len(scale) not in (1, 2) or len(sign) != 1:
        refuse_damaged(stored.name, "scales [EXPERTS, OUT] or [OUT], and signs [IN / 32]", f"{list(scale)}, {list(sign)}",
                       file=stored.file)
    lead, rows, inputs = scale[:-1], scale[-1], 32 * sign[-1]
    turn = turn_size(inputs)
    want = (*lead, rows // TILE, inputs // TILE * CODES[code].words)
    told = {"num_experts": lead[0] if lead else None, "out_features": rows, "in_features": inputs}
    if (streams != want or 0 in want or rows % TILE or inputs % turn
            or any(name in marker and not same(marker[name], size) for name, size in told.items())):
        refuse_damaged(stored.name, f"streams {list(want)} with whole tiles and whole turns of {turn}",
                       f"streams {list(streams)}, scales {list(scale)}, signs {list(sign)}, {dict(marker)}",
                       file=stored.file)
    if not same(marker.get("rot_out"), 1) or not same(marker.get("rot_in"), turn) or not is_factor(unit):
        refuse_damaged(stored.name, f"a turn of {turn} over inputs only, and a unit above 0 that FP32 holds", f"{dict(marker)}",
                       file=stored.file)
    return True


def slow(planes: Planes, experts: Sequence[int]) -> Landing:
    """One bank of a head, or a dense matrix with a leading axis of 1."""
    streams, s_row, sign = PARTS[1] if "weight" in planes else PARTS[0]
    marker = own_marker(planes, streams)
    check_planes(planes, experts, matches, streams, marker=marker)
    return land(pick(planes, streams, experts), marker["code"], marker["unit"], pick(planes, s_row, experts),
                planes[sign].reshape(1, -1))


def matches_per_expert(stored: Stored) -> bool:
    """The metadata names the form, and its list of codes must be the one we know."""
    if stored.own_format(stored.metadata.get("format")) != "expert-bits-v1" or "code" not in stored.parts:
        return False
    listed = json_of(stored.metadata.get("codes", "[]"), f"{stored.name}: codes in the metadata", stored.file)
    if not same(listed, PER_EXPERT):
        refuse_damaged(stored.name, f"the list of codes {', '.join(PER_EXPERT)}", f"{listed}", file=stored.file)
    if _experts_fit(stored) % PER_HEAD:
        refuse_damaged(stored.name, f"whole heads of {PER_HEAD} experts", f"{stored.parts['code'].shape[0]} experts",
                       file=stored.file)
    return True


def _experts_fit(stored: Stored) -> int:
    """One code, one row of scales and one slot for each expert, and signs for each head. Returns the experts."""
    blocks = [name for name in stored.parts if name in PER_EXPERT]
    only_parts(stored, ("code", "s_row", "sign_in", *blocks), marked=False)
    code, scale, sign = (need(stored, name, (kind,)).shape for name, kind in (
        ("code", "U8"), ("s_row", "F32"), ("sign_in", "I32")))
    slots = {name: need(stored, name, ("I32",)).shape for name in blocks}
    good = len(code) == 1 and len(scale) == len(sign) == 2 and all(len(size) == 3 for size in slots.values())
    if good:
        (count,), (scales, rows), (heads, words) = code, scale, sign
        good = (count == scales == sum(size[0] for size in slots.values()) and heads == -(-count // PER_HEAD)
                and rows >= TILE and not rows % TILE and words > 0 and not 32 * words % turn_size(32 * words)
                and all(size[1:] == (rows // TILE, 32 * words // TILE * CODES[name].words) for name, size in slots.items()))
    if not good:
        refuse_damaged(stored.name, "one slot an expert, signs for each head, whole tiles of 16 and whole turns",
                       f"{ {name: part.shape for name, part in stored.parts.items()} }", file=stored.file)
    return code[0]


def slot_of(code: torch.Tensor, expert: int) -> tuple[str, int]:
    """The code of an expert and its place in the block of that code."""
    return PER_EXPERT[int(code[expert])], int((code[:expert] == code[expert]).sum())


def check_slots(planes: Planes) -> None:
    """The block of each code must hold exactly the experts with that code, or a slot is another expert or none.

    The whole table is counted, whatever experts are asked for, so every rank finds the same fault.
    """
    counted = torch.bincount(planes["code"].long(), minlength=len(PER_EXPERT)).tolist()
    found = [len(planes[name]) if name in planes else 0 for name in PER_EXPERT]
    if counted != found:
        refuse_damaged("code", f"as many experts of each code as its block holds, {found}", f"{counted}")


def slow_per_expert(planes: Planes, experts: Sequence[int]) -> Landing:
    """Each expert from the block of its own code, with the signs of its head and the default unit.

    The planes of fewer experts than a head, with their own slots and the signs
    of that head, are a small file of the same kind.
    """
    check_experts(experts, _experts_fit(as_stored(planes)))
    check_slots(planes)
    landings = []
    for expert in experts:
        name, slot = slot_of(planes["code"], expert)
        landings.append(land(planes[name][slot:slot + 1], name, CODES[name].unit, planes["s_row"][[expert]],
                             planes["sign_in"][[expert // PER_HEAD]]))
    first = landings[0]
    return Landing(first.form, torch.cat([x.numbers for x in landings]), torch.cat([x.scale for x in landings]),
                   turn_in=first.turn_in,
                   input_factor=torch.cat([x.input_factor for x in landings if x.input_factor is not None]))


READERS = (Reader(CARD, matches, slow), Reader(CARD_PER_EXPERT, matches_per_expert, slow_per_expert))
