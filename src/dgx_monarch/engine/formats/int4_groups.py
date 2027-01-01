"""INT4 with one BF16 scale per 64 inputs: with a zero point, or with a factor per input.

Two layouts of two writers. Both keep the group axis before the row axis, and
both put the even column in the low four bits. Neither has a turn.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch

from .cards import Form, FormatCard, Plane, Proof
from .checks import OWN, as_stored, check_planes, count_of, need, only_parts, pick, same, whole_groups
from .number_types import nibbles
from .reader import Landing, Planes, Reader, Stored
from .refusals import refuse_damaged

GROUP = 64
PER_HEAD = 256
SMOOTH_FORMAT = "int4.s4-g64-v1"
SMOOTH_KEYS = {"banks", "format", "mse_fit", "rank", "smooth", "smooth_alpha"}

ZERO_POINT = FormatCard(
    name="int4_zero_point",
    version=1,
    signs_in_file="the three parts _q, _s and _z of a bank, with 16 heads on the first axis and no marker",
    planes={"weight_q": Plane("U8", "[16, 256 x OUT, IN / 2]",
                              "row = expert x OUT + out, even column in the low four bits. In the gate and up bank "
                              "the rows alternate: gate 0, up 0, gate 1, up 1"),
            "weight_s": Plane("BF16", "[16, IN / 64, 256 x OUT]", "group before row"),
            "weight_z": Plane("U8", "[16, IN / 64, 256 x OUT]", "group before row")},
    levels="code from 0 to 15 minus the zero point of its group",
    scales="one BF16 number per row and 64 inputs, multiplied",
    landing=Form.INT8_GROUP,
    landing_exact=True,
    grain="1 x 64",
    bytes_per_expert="OUT x IN / 2 + 3 x OUT x IN / 64",
    rules=("S-FMT-2", "S-FMT-28"),
    sources=("headers of the files",),
    golden="byte 2F with zero point 8 and scale 0.5 gives 3.5 and then -3",
    proof=Proof.REAL_BYTES,
    proof_record="2026-12-31, set Q21, six experts of layers 2, 20 and 36: gate and up 9.4 to 9.9 percent, down "
                 "9.9 to 11.1. Every other reading has more than twice that: scales of the next group or row 21 "
                 "or more, 8 in place of the zero point 37.6 or more, high bits first or gate rows first 140. The "
                 "original, encoded again, gives 91 to 97 percent of the codes.",
)

SMOOTH = FormatCard(
    name="int4_smooth",
    version=1,
    signs_in_file=f"manifest format {SMOOTH_FORMAT} after the word of the model, with rank 0, and the parts q and scale, with inv if smooth is true",
    planes={"q": Plane("U8", "[experts, IN / 64, OUT, 32]", "group before row, even column in the low four bits"),
            "scale": Plane("BF16", "[experts, IN / 64, OUT]", "group before row"),
            "inv": Plane("BF16", "[experts, IN]", "only when the manifest says smooth")},
    levels="whole number, two's complement, -8 to 7",
    scales="one BF16 number per row and 64 inputs, multiplied",
    input_scale="one BF16 number per input and expert, multiplied",
    landing=Form.INT8_GROUP,
    landing_exact=True,
    grain="1 x 64",
    bytes_per_expert="OUT x IN / 2 + 2 x OUT x IN / 64 + 2 x IN",
    rules=("S-FMT-2", "S-FMT-29"),
    sources=("headers and manifest of the files", "model cards of the set"),
    golden="byte F1 with scale 0.5 gives 0.5 and then -0.5, and an input factor of 2 doubles its column",
    proof=Proof.REAL_BYTES,
    proof_record="2026-12-31, set Q19a and its first version, six experts of layers 2, 20 and 36 each. The "
                 "original, divided by inv and encoded again with the stored scales, gives every code (100.00 "
                 "percent). Gate and up 9.8 to 10.8 percent, down 10.9 to 12.9 without inv and 11.2 to 23.3 with "
                 "it, because strong factors spread the error. Nearest other reading: the factors of the next "
                 "input, 1.7 times worse or more, pull 0.04 at most. High bits first 142 to 194.",
)


def _scales(raw: torch.Tensor, name: str) -> torch.Tensor:
    """BF16 numbers [experts, groups, OUT] in FP32, as [experts, OUT, groups]."""
    count_of(~torch.isfinite(raw), name, "finite scales", "that are not finite numbers")
    return raw.to(torch.float32).transpose(1, 2)


def by_expert(planes: Planes) -> dict[str, torch.Tensor]:
    """The stored planes of whole heads, cut so that the experts are on the first axis.

    Row number = expert x OUT + out inside a head, so expert ``e`` of head ``h``
    comes to place 256 x h + e.
    """
    for name, axis in (("weight_q", 1), ("weight_s", 2), ("weight_z", 2)):
        if name not in planes or planes[name].ndim != 3 or planes[name].shape[axis] % PER_HEAD:
            refuse_damaged(name, f"three axes, with rows for {PER_HEAD} experts a head",
                           f"{list(planes[name].shape) if name in planes else 'nothing'}")
    return {
        "weight_q": planes["weight_q"].unflatten(1, (PER_HEAD, -1)).flatten(0, 1),
        **{name: planes[name].unflatten(2, (PER_HEAD, -1)).transpose(1, 2).flatten(0, 1)
           for name in ("weight_s", "weight_z")},
    }


def _fit_zero_point(stored: Stored) -> int:
    """Types and shapes [heads or experts, rows, IN / 2] and [.., IN / 64, rows]. Returns the rows."""
    only_parts(stored, ("weight_q", "weight_s", "weight_z"), marked=False)
    shape = need(stored, "weight_q", ("U8",)).shape
    if len(shape) != 3 or 0 in shape:
        refuse_damaged(f"{stored.name}.weight_q", "codes on three axes", f"{list(shape)}", file=stored.file)
    whole_groups(stored, 2 * shape[2], GROUP)
    groups = (shape[0], 2 * shape[2] // GROUP, shape[1])
    need(stored, "weight_s", ("BF16",), groups)
    need(stored, "weight_z", ("U8",), groups)
    return shape[1]


def _even_rows(stored: Stored, outputs: int) -> None:
    """Gate and up rows alternate, so the bank with more rows than inputs has as many of both."""
    if outputs > 2 * stored.parts["weight_q"].shape[2] and outputs % 2:
        refuse_damaged(stored.name, "as many gate rows as up rows", f"{outputs} rows", file=stored.file)


def matches_zero_point(stored: Stored) -> bool:
    """Nothing names this format, so the three parts and all their shapes must fit."""
    if stored.marker is not None or not {"weight_q", "weight_s", "weight_z"} <= set(stored.parts):
        return False
    rows = _fit_zero_point(stored)
    if rows % PER_HEAD:
        refuse_damaged(stored.name, "codes [heads, 256 x OUT, IN / 2]", f"{rows} rows a head", file=stored.file)
    _even_rows(stored, rows // PER_HEAD)
    return True


def slow_zero_point(planes: Planes, experts: Sequence[int]) -> Landing:
    """(code - zero point) x scale. Takes the planes of ``by_expert``. Gate rows come out first."""
    stored = as_stored(planes)
    _even_rows(stored, _fit_zero_point(stored))
    raw, zero = pick(planes, "weight_q", experts), pick(planes, "weight_z", experts)
    outputs, inputs = raw.shape[1], 2 * raw.shape[2]
    count_of(zero > 15, "weight_z", "zero points from 0 to 15", "above 15")
    scale = _scales(pick(planes, "weight_s", experts), "weight_s")
    group = torch.arange(inputs) // GROUP
    code = nibbles(raw, "low").to(torch.int8) - zero.transpose(1, 2).to(torch.int8)[:, :, group]
    if outputs > inputs:
        # Only the gate and up bank has more rows than inputs. Its even rows are gate, its odd rows up.
        order = torch.cat([torch.arange(0, outputs, 2), torch.arange(1, outputs, 2)])
        code, scale = code[:, order], scale[:, order]
    return Landing(Form.INT8_GROUP, code, scale.contiguous())


def matches_smooth(stored: Stored) -> bool:
    """The manifest names the format and says whether there are input factors."""
    manifest = stored.manifest or {}
    if stored.own_format(manifest.get("format")) != SMOOTH_FORMAT:
        return False
    extra = sorted(set(manifest) - SMOOTH_KEYS)
    if extra or not same(manifest.get("rank"), 0) or not isinstance(manifest.get("smooth"), bool):
        refuse_damaged(stored.name, "a manifest with rank 0, smooth true or false, and known entries only",
                       f"rank {manifest.get('rank')}, smooth {manifest.get('smooth')}, unknown {extra}",
                       file=stored.file)
    only_parts(stored, ("q", "scale", "inv") if manifest["smooth"] else ("q", "scale"), marked=False)
    shape = need(stored, "q", ("U8",)).shape
    if len(shape) != 4 or 0 in shape or shape[3] * 2 != GROUP:
        refuse_damaged(stored.name, "codes [experts, IN / 64, OUT, 32]", f"{list(shape)}", file=stored.file)
    need(stored, "scale", ("BF16",), shape[:3])
    if manifest["smooth"]:
        need(stored, "inv", ("BF16",), (shape[0], shape[1] * GROUP))
    return True


def slow_smooth(planes: Planes, experts: Sequence[int]) -> Landing:
    """Signed code x scale of its group x factor of its input. Without ``inv`` there is no factor."""
    check_planes(planes, experts, matches_smooth, "q", axes=4, model=OWN,
                 manifest={"format": f"{OWN}-{SMOOTH_FORMAT}", "rank": 0, "smooth": "inv" in planes})
    raw = pick(planes, "q", experts)
    code = nibbles(raw, "low").to(torch.int8)
    signed = torch.where(code >= 8, code - 16, code).transpose(1, 2).flatten(2)
    factor = None
    if "inv" in planes:
        factor = pick(planes, "inv", experts)
        count_of(~torch.isfinite(factor) | (factor == 0), "inv", "finite factors other than 0", "others")
        factor = factor.to(torch.float32)
    scale = _scales(pick(planes, "scale", experts), "scale")
    return Landing(Form.INT8_GROUP, signed.contiguous(), scale.contiguous(), input_factor=factor)


READERS = (Reader(ZERO_POINT, matches_zero_point, slow_zero_point), Reader(SMOOTH, matches_smooth, slow_smooth))
