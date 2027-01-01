"""EXL3: windows into a circle of bits, a formula instead of a table, and two turns (S-FMT-38 to S-FMT-42)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import NoReturn

import torch

from .cards import Form, FormatCard, Plane, Proof
from .checks import check_planes, only_parts, pick
from .reader import Landing, Part, Planes, Reader, Stored
from .refusals import refuse_damaged, refuse_unproven

SIDE = 16
TILE = SIDE * SIDE
TURN = ("sylvester", 128)
WORD = 1 << 32
MCG = 0xCBAC1FED
# The format has no more bits a weight than this. With more, windows of 16 bits would leave some unread.
MOST_BITS = 8

CARD = FormatCard(
    name="exl3",
    version=1,
    signs_in_file="tensors X.trellis, X.suh and X.svh, with X.mcg for the second formula",
    planes={
        "trellis": Plane("I16", "[experts, IN / 16, OUT / 16, 16 K]", "tiles of 16 inputs by 16 outputs, K bits a weight"),
        "suh": Plane("F16", "[experts, IN]"),
        "svh": Plane("F16", "[experts, OUT]"),
        "mcg": Plane("I32", "[]", "only for the second formula, one number for the whole bank"),
    },
    levels="a window of 16 bits, multiplied and masked; its two halves are FP16 numbers that are added",
    scales="none",
    landing=Form.BF16_ROW,
    landing_exact=False,
    grain="16 x 16, by two turns 128 x 128",
    bytes_per_expert="K / 8 x OUT x IN, plus 2 x (OUT + IN)",
    rules=("S-FMT-38", "S-FMT-39", "S-FMT-40", "S-FMT-41", "S-FMT-42"),
    sources=("EXL3 source, MIT", "file headers"),
    rounding="the sum of the two halves to FP16, then once to BF16",
    turn_in="sylvester 128",
    turn_out="sylvester 128",
    input_scale="suh after the turn over the inputs; svh after the turn over the outputs",
    golden="window 0 is 0.768066 (no marker) or 1.843750 (mcg), before the rounding to FP16",
    proof=Proof.REAL_BYTES,
    proof_record="2026-12-31: six experts of layers 2, 20 and 36 in three weight sets. Error in percent at 2 bits "
                 "29.6 to 29.7, 3 bits 13.3 to 15.7, 4 bits 6.8 to 7.0, 6 bits 1.79 to 1.81, 7 bits 0.94 to 0.95. "
                 "Twelve other readings (formula, word order, window, tile, turns, place and neighbour of the "
                 "factors) give 130 or more. Both formulas are covered: mcg in one set, the one without a marker "
                 "in two. The last bit of a weight depends on the order of the turns and factors, so equality "
                 "with other programs is not claimed.",
)


def windows(trellis: torch.Tensor) -> torch.Tensor:
    """The 256 windows of each tile, from I16 [.., 16 K] to [.., 256] (S-FMT-39)."""
    bits_a_weight = trellis.shape[-1] // SIDE
    words = trellis.to(torch.int64) & 0xFFFF
    numbers = words[..., 0::2] + (words[..., 1::2] << 16)
    x = torch.arange(TILE * bits_a_weight)
    circle = numbers[..., x // 32] >> (31 - x % 32) & 1
    last = (torch.arange(TILE) + 1) * bits_a_weight - 1
    out = torch.zeros(*trellis.shape[:-1], TILE, dtype=torch.int64)
    for back in range(16):  # the last bit of a window is its lowest
        out += circle[..., (last - back) % len(x)] << back
    return out


def value(window: torch.Tensor, kind: str) -> torch.Tensor:
    """The number of each window in FP32, before the rounding to FP16 (S-FMT-40)."""
    if kind == "mul1":
        x = window * 0x83DCD12D % WORD
        total = (x & 255) + (x >> 8 & 255) + (x >> 16 & 255) + (x >> 24)
        return (1024 + total) * 0.00676727294921875 - 10.3828125
    x = (window * MCG if kind == "mcg" else window * 89226354 + 64248484) % WORD
    x = (x & 0x8FFF8FFF) ^ 0x3B603B60
    low, high = (half.to(torch.uint16).view(torch.float16).to(torch.float32) for half in (x & 0xFFFF, x >> 16))
    return low + high


def place(weight: int) -> tuple[int, int]:
    """Input row and output column of a weight in its tile (S-FMT-41)."""
    t, j = weight // 8, weight % 8
    row = 2 * (t % 4) + (0, 1, 8, 9)[j % 4]
    return row, t // 4 + (8 if j >= 4 else 0)


def matches(stored: Stored) -> bool:
    """A trellis with both scale vectors. What the metadata says must agree."""
    trellis = stored.parts.get("trellis")
    if trellis is None or trellis.dtype != "I16" or "suh" not in stored.parts or "svh" not in stored.parts:
        return False

    def refuse(expected: str, found: str) -> NoReturn:
        refuse_damaged(stored.name, expected, found, file=stored.file)

    only_parts(stored, {"trellis", "suh", "svh", *({"mcg", "mul1"} & set(stored.parts))}, marked=False)
    if {"mcg", "mul1"} <= set(stored.parts):
        refuse("trellis, suh, svh and at most one marker", str(sorted(stored.parts)))
    if "mul1" in stored.parts:
        refuse_unproven(CARD.name, "No sample with the third formula (mul1) was ever compared.")
    if stored.parts.get("mcg", Part("I32", ())) != Part("I32", ()):
        refuse("mcg as one I32 number", str(stored.parts["mcg"]))
    if len(trellis.shape) != 4 or 0 in trellis.shape or trellis.shape[3] % SIDE or trellis.shape[3] > SIDE * MOST_BITS:
        refuse(f"a trellis [experts, IN / 16, OUT / 16, 16 K] with K from 1 to {MOST_BITS}", str(list(trellis.shape)))
    experts, rows, columns, size = trellis.shape
    for name, length in (("suh", rows * SIDE), ("svh", columns * SIDE)):
        part = stored.parts[name]
        if part.dtype != "F16" or part.shape != (experts, length) or length % TURN[1]:
            refuse(f"{name} as F16 [{experts}, {length}] in groups of {TURN[1]}", f"{part.dtype} {list(part.shape)}")
    short = stored.name.rpartition(".")[2]
    formula = "mcg" if "mcg" in stored.parts else "default"
    said = {
        "K": (stored.metadata.get(f"{short}_K"), str(size // SIDE)),
        "mcg": (stored.metadata.get(f"{short}_mcg"), str(formula == "mcg")),
        "mul1": (stored.metadata.get(f"{short}_mul1"), "False"),
        "codebook": (stored.metadata.get("tela_exl3_codebook"), formula),
    }
    for name, (text, seen) in said.items():
        if text is not None and text != seen:
            refuse(f"{name} = {text}, as the metadata says", seen)
    return True


def slow(planes: Planes, experts: Sequence[int]) -> Landing:
    """Windows to numbers, each to its place. The two turns stay for the shared tail."""
    check_planes(planes, experts, matches, "trellis", axes=4)
    kind = "default"
    if "mcg" in planes:
        kind, marker = "mcg", int(planes["mcg"]) % WORD
        if marker != MCG:
            refuse_damaged("mcg", hex(MCG), hex(marker))
    trellis = pick(planes, "trellis", experts)
    count, rows, columns, _ = trellis.shape
    numbers = value(windows(trellis), kind).to(torch.float16).to(torch.float32)
    tiles = torch.empty(count, rows, columns, SIDE, SIDE)
    for weight in range(TILE):
        row, column = place(weight)
        tiles[..., row, column] = numbers[..., weight]
    matrix = tiles.permute(0, 1, 3, 2, 4).reshape(count, rows * SIDE, columns * SIDE)  # [experts, IN, OUT]
    factors = {name: pick(planes, name, experts).to(torch.float32) for name in ("suh", "svh")}
    return Landing(Form.BF16_ROW, matrix.mT, torch.ones(count, columns * SIDE, 1),
                   TURN, factors["suh"], TURN, factors["svh"])


READERS = (Reader(CARD, matches, slow),)
