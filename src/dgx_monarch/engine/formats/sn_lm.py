"""SN-LM: 5, 4, 3 or 2 bits by tier of hidden neurons, each through a level table (S-FMT-35).

The hidden neurons of every expert are sorted, so the restored rows of gate and
up and the columns of down stand in another order than in the original. The
output of the expert is the same (S-FMT-7).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch

from .cards import Form, FormatCard, Plane, Proof
from .checks import (
    TURN,
    check_planes,
    count_in,
    counts_in,
    marker_keys,
    must_turn,
    need,
    only_parts,
    own_marker,
    pick,
    same,
)
from .packing import fields
from .reader import Landing, Planes, Reader, Stored
from .refusals import refuse_damaged

GATE_UP, DOWN = "sn_lm_gate_up", "sn_lm_down"
# First entry of the table for a code of so many bits.
TABLE = {5: 0, 4: 32, 3: 48, 2: 56}
PAIRS = ((5, 4), (4, 3), (3, 2), (5, 3))
# Entries of the marker. ``cluster`` and ``f_full`` say how the maker chose the tiers and change nothing.
ENTRIES = ("convrot", "convrot_groupsize", "tier_widths", "tier_bits", "k_dim", "n_dim", "f_active", "f_full",
           "bytes_per_expert", "cluster", "interleave_block")

CARD = FormatCard(
    name="sn_lm",
    version=1,
    signs_in_file=f"marker format {GATE_UP} or {DOWN}",
    planes={
        "weight": Plane("U8", "[EXPERTS, bytes of one expert]", "tier after tier, each in planes, first value low"),
        "weight_luts": Plane("I8", "[64]", "32 entries for 5 bits, 16 for 4, 8 for 3, 4 for 2, 4 unused"),
        "weight_scale": Plane("F16", "gate and up [EXPERTS, 2 F]; down [EXPERTS, tiers, OUT]", "gate rows, then up"),
    },
    levels="I8 table in the file",
    scales="gate and up: one FP16 number per row; down: one per row and tier",
    landing=Form.INT8_GROUP,
    landing_exact=True,
    grain="one row of a tier",
    bytes_per_expert="by the marker, 1,540,096 or 1,703,936",
    turn_in="regular 256, for down inside each tier",
    rules=("S-FMT-35", "S-FMT-7", "S-FMT-5"),
    sources=("headers, markers and card of the files",),
    golden="5 and 4 bits: byte 21 with top bit 1 is gate code 17 and up code 2",
    proof=Proof.REAL_BYTES,
    proof_record="2026-12-31: six experts of layers 2, 20 and 36, neurons in the order that the card states. 5 "
                 "bits 4.94 to 5.01 percent, 4 bits 9.59 to 9.68, 3 bits 18.4 to 18.5, 2 bits 34.0 to 34.2. Other "
                 "bit orders 94 or more. Numbers one step higher are as close as 1.0004 times, and the pull rules "
                 "them out (0.08 at most).",
)


def check_interleave(stored: Stored, name: str) -> None:
    """The order of the neurons inside a tier was proven for steps of one turn only."""
    found = (stored.marker or {}).get(name, TURN[1])
    if not same(found, TURN[1]):
        refuse_damaged(stored.name, f"{name} {TURN[1]}", f"{found!r}", file=stored.file)


def _count(widths: Sequence[int], bits: Sequence[Any], rows: int, gate_up: bool) -> int:
    """Bytes of one expert. ``rows`` is the inputs of gate and up, or the outputs of down."""
    return sum(width * rows * (sum(b) if gate_up else b) // 8 for width, b in zip(widths, bits, strict=True))


def matches(stored: Stored) -> bool:
    """Decided by the marker. Its byte count must follow from its tiers."""
    marker = stored.marker or {}
    named = marker.get("format")
    if named not in (GATE_UP, DOWN):
        return False
    gate_up = named == GATE_UP
    only_parts(stored, ("weight", "weight_luts", "weight_scale"))
    weight, luts, scale = (need(stored, name, (kind,)).shape for name, kind in (
        ("weight", "U8"), ("weight_luts", "I8"), ("weight_scale", "F16")))
    must_turn(stored, said=True)
    marker_keys(stored, ENTRIES)
    check_interleave(stored, "interleave_block")
    widths, bits = counts_in(stored, "tier_widths"), marker.get("tier_bits")
    rows, count = count_in(stored, "k_dim" if gate_up else "n_dim"), count_in(stored, "num_experts")
    choices = PAIRS if gate_up else (5, 4, 3)
    if (not isinstance(bits, list) or len(bits) != len(widths)
            or not all(any(same(own, choice) for choice in choices) for own in bits)):
        refuse_damaged(stored.name, f"bits for each of {len(widths)} tiers, from {list(choices)}", f"{bits!r}",
                       file=stored.file)
    size = _count(widths, bits, rows, gate_up)
    want_scale = (count, 2 * sum(widths)) if gate_up else (count, len(widths), rows)
    whole = rows % 256 == 0 if gate_up else not any(width % 512 for width in widths)
    good = (weight == (count, size) and size == count_in(stored, "bytes_per_expert") and whole
            and scale == want_scale and luts == (64,) and sum(widths) == count_in(stored, "f_active"))
    if not good:
        refuse_damaged(stored.name, f"{size} bytes an expert, scales {list(want_scale)} and whole turns of 256",
                       f"{ {n: p.shape for n, p in stored.parts.items()} }, {dict(marker)}", file=stored.file)
    return True


class _Cursor:
    """Takes the planes of one tier after another."""

    def __init__(self, raw: torch.Tensor) -> None:
        self.raw, self.at = raw, 0

    def take(self, rows: int, width: int) -> torch.Tensor:
        """The next plane, [experts, rows, width] bytes."""
        part = self.raw[:, self.at:self.at + rows * width]
        self.at += rows * width
        return part.unflatten(1, (rows, width))


def _gate_up_tier(cursor: _Cursor, width: int, columns: int, pair: tuple[int, int]) -> tuple[torch.Tensor, torch.Tensor]:
    if pair == (5, 4):
        both = cursor.take(width, columns)
        return (both & 15) + 16 * fields(cursor.take(width, columns // 8), 1), both >> 4
    if pair == (4, 3):
        gate = fields(cursor.take(width, columns // 2), 4)
        low = fields(cursor.take(width, columns // 4), 2)
        return gate, low + 4 * fields(cursor.take(width, columns // 8), 1)
    if pair == (3, 2):
        both = fields(cursor.take(width, columns // 2), 4)
        return (both & 3) + 4 * fields(cursor.take(width, columns // 8), 1), both >> 2
    both = cursor.take(width, columns)
    return both & 31, both >> 5


def _down_tier(cursor: _Cursor, rows: int, width: int, bits: int) -> torch.Tensor:
    if bits == 3:
        low = fields(cursor.take(rows, width // 4), 2)
        return low + 4 * fields(cursor.take(rows, width // 8), 1)
    low = fields(cursor.take(rows, width // 2), 4)
    return low + 16 * fields(cursor.take(rows, width // 8), 1) if bits == 5 else low


def slow(planes: Planes, experts: Sequence[int]) -> Landing:
    """Codes to table values, tier by tier, in the order of the file."""
    marker = own_marker(planes, "weight")
    check_planes(planes, experts, matches, "weight", axes=2, marker=marker)
    raw, luts = pick(planes, "weight", experts), planes["weight_luts"]
    scale = pick(planes, "weight_scale", experts).to(torch.float32)
    widths, cursor = marker["tier_widths"], _Cursor(raw)

    def level(code: torch.Tensor, bits: int) -> torch.Tensor:
        return luts[code.long() + TABLE[bits]]

    if marker["format"] == GATE_UP:
        gates, ups = [], []
        for width, pair in zip(widths, marker["tier_bits"], strict=True):
            gate, up = _gate_up_tier(cursor, width, marker["k_dim"], tuple(pair))
            gates.append(level(gate, pair[0]))
            ups.append(level(up, pair[1]))
        numbers, form, scale = torch.cat(gates + ups, dim=1), Form.INT8_ROW, scale[..., None]
    else:
        numbers = torch.cat([level(_down_tier(cursor, marker["n_dim"], width, bits), bits)
                             for width, bits in zip(widths, marker["tier_bits"], strict=True)], dim=2)
        form, scale = Form.INT8_GROUP, tier_scales(scale, widths)
    if cursor.at != raw.shape[1]:
        refuse_damaged("weight", f"{cursor.at} bytes an expert", f"{raw.shape[1]}")
    return Landing(form, numbers, scale, turn_in=TURN)


def tier_scales(scale: torch.Tensor, widths: Sequence[int]) -> torch.Tensor:
    """[experts, tiers, OUT] to [experts, OUT, groups of 512 inputs]. A wide tier repeats its scale."""
    if any(width % 512 for width in widths):
        refuse_damaged("weight_scale", "tiers of whole groups of 512", f"{list(widths)}")
    return scale.mT.repeat_interleave(torch.tensor([width // 512 for width in widths]), dim=2)


READERS = (Reader(CARD, matches, slow),)
