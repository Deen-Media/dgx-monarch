"""FP8 E4M3 with one scale per row and no turn."""

from __future__ import annotations

from collections.abc import Sequence

from .cards import Form, FormatCard, Plane, Proof
from .checks import check_planes, matrix_shape, need, only_parts, pick, row_scale
from .number_types import e4m3, to_bf16
from .reader import Landing, Planes, Reader, Stored

CARD = FormatCard(
    name="fp8_row",
    version=1,
    signs_in_file="no marker, a tensor of type F8_E4M3 with an FP32 scale [.., OUT, 1] beside it",
    planes={"weight": Plane("F8_E4M3", "[.., OUT, IN]"), "weight_scale": Plane("F32", "[.., OUT, 1]")},
    levels="the FP8 number E4M3, finite form",
    scales="one FP32 number per row, multiplied",
    landing=Form.BF16_ROW,
    landing_exact=True,
    grain="1 x 1",
    bytes_per_expert="OUT x IN + 4 x OUT",
    rules=("S-FMT-15", "S-NV-5"),
    sources=("headers of the files", "the public definition of the type E4M3"),
    golden="bytes 38 and BC with scale 0.5 are 0.5 and -0.75",
    proof=Proof.REAL_BYTES,
    proof_record="2026-12-31: six experts of layers 2, 20 and 36 and one dense matrix. Error against the "
                 "original: 2.63 to 2.65 percent in all parts. Scales of the next row 15 or more, exponents one "
                 "lower 50, and far more with E5M2 or a scale that divides. How the maker rounded is not known: "
                 "nearest rounding gives 99.6 percent of the codes.",
)


def matches(stored: Stored) -> bool:
    """An FP8 tensor with a row scale and nothing else."""
    weight = stored.parts.get("weight")
    if weight is None or weight.dtype != "F8_E4M3" or stored.marker is not None:
        return False
    only_parts(stored, ("weight", "weight_scale"), marked=False)
    shape = matrix_shape(stored, "weight", ("F8_E4M3",))
    need(stored, "weight_scale", ("F32",), (*shape[:-1], 1))
    return True


def slow(planes: Planes, experts: Sequence[int]) -> Landing:
    """Each byte as its FP8 number. BF16 holds all of them exactly."""
    check_planes(planes, experts, matches, "weight", fp8=("weight",))
    raw = pick(planes, "weight", experts)
    numbers = to_bf16(e4m3(raw, "weight"))
    return Landing(Form.BF16_ROW, numbers, row_scale(planes, "weight_scale", experts, raw.shape[1]))


READERS = (Reader(CARD, matches, slow),)
