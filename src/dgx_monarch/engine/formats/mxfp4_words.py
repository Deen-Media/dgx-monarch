"""MXFP4 as the MLX library packs it: eight 4-bit numbers a word, a power of two per 32 inputs."""

from __future__ import annotations

from collections.abc import Sequence

import torch

from .cards import Form, FormatCard, Plane, Proof
from .checks import matrix_shape, need, only_parts, pick, whole_groups
from .number_types import e2m1, e8m0
from .reader import Landing, Planes, Reader, Stored
from .refusals import refuse_damaged

GROUP = 32
SAYS = {"quant_mode": "mxfp4", "quant_bits": "4", "quant_group_size": str(GROUP)}

CARD = FormatCard(
    name="mxfp4_words",
    version=1,
    signs_in_file="file text quant_mode mxfp4, quant_bits 4, quant_group_size 32, and the parts weight and scales",
    planes={"weight": Plane("U32", "[.., OUT, IN / 8]", "first column in the lowest four bits of the word"),
            "scales": Plane("U8", "[.., OUT, IN / 32]")},
    levels="E2M1: 0, 0.5, 1, 1.5, 2, 3, 4, 6 and a sign bit",
    scales="E8M0, a power of two per 32 inputs, multiplied",
    landing=Form.BF16_ROW,
    landing_exact=True,
    grain="1 x 32",
    bytes_per_expert="OUT x IN / 2 + OUT x IN / 32",
    rules=("S-FMT-25", "S-FMT-26", "S-NV-3"),
    sources=("headers of the files", "public MLX documentation, MIT"),
    golden="word 76543210 gives 0, 0.5, 1, 1.5, 2, 3, 4, 6, and scale byte 126 halves them",
    proof=Proof.REAL_BYTES,
    proof_record="2026-12-31: six experts of layers 2, 20 and 36. The original, written again by nearest rounding "
                 "with the smallest power of two that keeps 32 weights within 6, gives every stored code and "
                 "every stored scale. Error gate and up 11.6 to 11.8 percent, down 11.8 to 12.8. The nearest "
                 "other reading is a group edge one column off, 1.17 times worse or more, pull 0.01 at most. "
                 "Other orders have 52 or more.",
)


def matches(stored: Stored) -> bool:
    """The file text names the mode. Unquantized matrices of the same file have other parts."""
    if stored.metadata.get("quant_mode") != SAYS["quant_mode"] or "scales" not in stored.parts:
        return False
    only_parts(stored, ("weight", "scales"))
    found = {key: stored.metadata.get(key) for key in SAYS}
    if found != SAYS:
        refuse_damaged(stored.name, f"the file text {SAYS}", f"{found}", file=stored.file)
    shape = matrix_shape(stored, "weight", ("U32",))
    whole_groups(stored, 8 * shape[-1], GROUP)
    need(stored, "scales", ("U8",), (*shape[:-1], 8 * shape[-1] // GROUP))
    return True


def slow(planes: Planes, experts: Sequence[int]) -> Landing:
    """Column c is in word floor(c / 8), at 4 x (c mod 8) bits from the bottom. Its scale is floor(c / 32)."""
    words, scales = pick(planes, "weight", experts).to(torch.int64), pick(planes, "scales", experts)
    column = torch.arange(8 * words.shape[-1])
    if scales.shape != (*words.shape[:2], len(column) // GROUP):
        refuse_damaged("scales", f"one for {GROUP} inputs", f"{list(scales.shape)}")
    code = words[..., column // 8] // 16 ** (column % 8) % 16
    exact = e2m1(code.to(torch.uint8), "weight") * e8m0(scales, "scales")[..., column // GROUP]
    numbers = exact.to(torch.bfloat16)
    if not torch.equal(numbers.to(torch.float32), exact) or not bool(torch.isfinite(exact).all()):
        refuse_damaged("scales", "products that BF16 can hold", "a scale that is too large or too small")
    return Landing(Form.BF16_ROW, numbers, torch.ones(*numbers.shape[:2], 1))


READERS = (Reader(CARD, matches, slow),)
