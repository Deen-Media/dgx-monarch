"""SN-QTIP: a 12-bit window over circular blocks of 256 weights, by tier of neurons (S-FMT-30).

Whole rates give one weight a step, half rates two. The hidden neurons of every
expert are sorted as in SN-LM.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import torch

from .cards import Form, FormatCard, Plane, Proof
from .checks import need, only_parts
from .packing import fields, marker_of, windows
from .reader import Landing, Planes, Reader, Stored
from .refusals import refuse_damaged
from .sn_lm import tier_scales

BLOCK, WINDOW = 256, 12
TYPES = {"weight": "U8", "weight_lut_v1": "I8", "weight_lut_v2": "I8", "weight_scale": "F32"}

CARD = FormatCard(
    name="sn_qtip",
    version=1,
    signs_in_file="marker format sn_qtip_l12",
    planes={
        "weight": Plane("U8", "[EXPERTS, bytes of one expert]", "tiers at the offsets of the marker, lowest bit first"),
        "weight_lut_v1": Plane("I8", "[4096]", "one weight a step, whole rates"),
        "weight_lut_v2": Plane("I8", "[4096, 2]", "two weights a step, half rates"),
        "weight_scale": Plane("F32", "gate and up [EXPERTS, 2 F]; down [EXPERTS, tiers, OUT]", "gate rows, then up"),
    },
    levels="two I8 tables in the file",
    scales="gate and up: one FP32 number per row; down: one per row and tier",
    landing=Form.INT8_GROUP,
    landing_exact=True,
    grain="one block of 256 weights",
    bytes_per_expert="by the marker, 786,432 to 1,302,528",
    turn_in="regular 256, for down inside each tier",
    rules=("S-FMT-30", "S-FMT-7", "S-FMT-5"),
    sources=("headers, markers and cards of the files",),
    golden="rate 2, only bit 0 set: weight 0 reads entry 1024 and weight 5 reads entry 1",
    proof=Proof.REAL_BYTES,
    proof_record="2026-12-31: six experts of layers 2, 20 and 36 of two sets. Q4: 3.5 bits 10.5 percent, 3 bits "
                 "13.9, 2.5 bits 19.7, 2 bits 27.1, 1.5 bits 37.8 to 37.9. Q5, calibrated: 3 bits 16.7 to 25.2, "
                 "2.5 bits 23.2 to 28.4, 2 bits 31.6 to 34.9, 1.5 bits 44.8 to 45.5. Other bit orders 97 or more. "
                 "Scales of the next group and numbers one step higher are as close as 1.001 times, so the pull "
                 "decides (0.18 at most where the error does not). Seven parts lie a little outside the estimated "
                 "bands.",
)


def matches(stored: Stored) -> bool:
    """Decided by the marker. Window, block, turn and byte counts must fit."""
    marker = stored.marker or {}
    if marker.get("format") != "sn_qtip_l12":
        return False
    only_parts(stored, TYPES)
    for name, kind in TYPES.items():
        need(stored, name, (kind,))
    fixed = {"L": WINDOW, "block_size": BLOCK, "tail_biting": True, "convrot": True, "convrot_groupsize": 256}
    wrong = {key: marker.get(key) for key, value in fixed.items() if marker.get(key) != value}
    count, widths, role = marker["num_experts"], marker["tier_widths"], marker.get("role")
    if role not in ("gate_up", "down"):
        refuse_damaged(stored.name, "role gate_up or down", f"{role}", file=stored.file)
    size, at = 0, []
    for part, tiers in _parts(marker):
        at += [(part, offset) for offset, *_ in tiers]
        for offset, width, rate, row_bytes in tiers:
            inner, rows = (marker["k_dim"], width) if role == "gate_up" else (width, marker["n_dim"])
            if offset != size or row_bytes * 8 != inner * rate:
                wrong[f"{part} at {offset}"] = (size, inner * rate / 8)
            if inner % (BLOCK if role == "gate_up" else 2 * BLOCK):  # down has one scale for 512 inputs
                wrong[f"inputs of {part} at {offset}"] = inner
            size += rows * row_bytes
    shape = {name: part.shape for name, part in stored.parts.items()}
    want = {"weight": (count, marker["bytes_per_expert"]), "weight_lut_v1": (4096,), "weight_lut_v2": (4096, 2),
            "weight_scale": (count, 2 * sum(widths)) if role == "gate_up" else (count, len(widths), marker["n_dim"])}
    wrong.update({name: shape.get(name) for name, value in want.items() if shape.get(name) != value})
    if wrong or size != marker["bytes_per_expert"] or sum(widths) != marker["f_active"]:
        refuse_damaged(stored.name, f"{want} and a marker that adds up", f"{wrong}, {size} bytes", file=stored.file)
    return True


def _parts(marker: Mapping[str, Any]) -> list[tuple[str, list[tuple[int, int, float, int]]]]:
    """For each part its tiers: offset, width, rate, bytes of a row."""
    names = ("gate", "up") if marker["role"] == "gate_up" else ("down",)
    return [(name, list(zip(marker[f"tier_offsets_{name}"], marker["tier_widths"], marker[f"tier_rates_{name}"],
                            marker[f"row_bytes_{name}"], strict=True))) for name in names]


def blocks(raw: torch.Tensor, rate: float, lut_v1: torch.Tensor, lut_v2: torch.Tensor) -> torch.Tensor:
    """Bytes [.., row bytes] to table values [.., inputs]. Each 32 x rate bytes are one circle."""
    whole = float(rate).is_integer()
    size, step = int(BLOCK * rate), int(rate if whole else 2 * rate)
    bits = fields(raw.unflatten(-1, (-1, size // 8)), 1)
    starts = (torch.arange(size // step) + 1) * step - WINDOW
    seen = windows(bits, starts, WINDOW, first="low")
    return lut_v1[seen].flatten(-2) if whole else lut_v2[seen].flatten(-3)


def slow(planes: Planes, experts: Sequence[int]) -> Landing:
    """Window to table value, tier by tier, at the offsets of the marker."""
    marker, chosen = marker_of(planes), list(experts)
    raw, scale = planes["weight"][chosen], planes["weight_scale"][chosen].to(torch.float32)
    gate_up, found = marker["role"] == "gate_up", []
    for _, tiers in _parts(marker):
        for offset, width, rate, row_bytes in tiers:
            rows = width if gate_up else marker["n_dim"]
            tier = raw[:, offset:offset + rows * row_bytes].unflatten(1, (rows, row_bytes))
            found.append(blocks(tier, rate, planes["weight_lut_v1"], planes["weight_lut_v2"]))
    if gate_up:
        return Landing(Form.INT8_ROW, torch.cat(found, dim=1), scale[..., None], turn_in=("regular", 256))
    return Landing(Form.INT8_GROUP, torch.cat(found, dim=2), tier_scales(scale, marker["tier_widths"]),
                   turn_in=("regular", 256))


READERS = (Reader(CARD, matches, slow),)
