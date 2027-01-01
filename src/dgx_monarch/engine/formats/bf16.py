"""BF16 as it is stored: the original weights, and dense parts that were left alone."""

from __future__ import annotations

from collections.abc import Sequence

import torch

from .cards import Form, FormatCard, Plane, Proof
from .reader import Landing, Planes, Reader, Stored
from .refusals import refuse_damaged

CARD = FormatCard(
    name="bf16",
    version=1,
    signs_in_file="no marker, one tensor of type BF16 with the shape [.., OUT, IN]",
    planes={"weight": Plane("BF16", "[.., OUT, IN]")},
    levels="the number itself",
    scales="none",
    landing=Form.BF16_ROW,
    landing_exact=True,
    grain="1 x 1",
    bytes_per_expert="2 x OUT x IN",
    rules=("S-FMT-10",),
    sources=("headers of the original files",),
    golden="bytes 80 3F are 1, C0 BF are -1.5",
    proof=Proof.REAL_BYTES,
    proof_record="2026-12-31: six experts of layers 2, 20 and 36 and one dense matrix. The separately published "
                 "INT8 file, restored, differs from them by 0.74 to 0.84 percent, and by 137 without its turn.",
)


def matches(stored: Stored) -> bool:
    """A lone BF16 tensor. A marker or any scale beside it means another format."""
    weight = stored.parts.get("weight")
    if weight is None or weight.dtype != "BF16" or stored.marker is not None or len(stored.parts) != 1:
        return False
    if len(weight.shape) not in (2, 3) or 0 in weight.shape:
        refuse_damaged(stored.name, "a matrix, or a bank of matrices", f"shape {list(weight.shape)}", file=stored.file)
    return True


def slow(planes: Planes, experts: Sequence[int]) -> Landing:
    """The stored numbers with a row scale of 1."""
    weight = planes["weight"][list(experts)]
    if weight.dtype != torch.bfloat16 or weight.ndim != 3:
        refuse_damaged("weight", "BF16 [experts, OUT, IN]", f"{weight.dtype} {list(weight.shape)}")
    return Landing(Form.BF16_ROW, weight, torch.ones(*weight.shape[:2], 1))


READERS = (Reader(CARD, matches, slow),)
