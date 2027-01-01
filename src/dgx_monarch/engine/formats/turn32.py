"""Two 4-bit floating formats with the Sylvester turn of 32 and a factor per input.

One writer makes both. The gate and up bank has a factor per input that belongs
to the head, the down bank has none. The factor comes after the turn back.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch

from .cards import Form, FormatCard, Plane, Proof
from .checks import count_of, need, only_parts, pick, whole_groups
from .number_types import e2m1, e4m3, e8m0, nibbles
from .reader import Landing, Planes, Reader, Stored
from .refusals import refuse_damaged

TURN32 = ("sylvester", 32)
MX_FORMAT, NV_FORMAT = "mxfp4-h32-g32-v1", "nvfp4-h32-g16-v1"
# The entries of the manifest that the rule explains, with the one value it was proven for.
SAYS = {"hadamard": 32, "smooth_gu": "head025", "smooth_dn": "none"}
RECORD = {
    "mxfp4_turn32": "2026-12-31, set Q19b, six experts of layers 2, 20 and 36: 11.3 to 11.8 percent. Nearest other "
                 "reading for gate and up: the factor before the turn, 12.9 to 16.1 (pull 0.02 at most). Equal "
                 "codes say the same: the original, encoded again, gives 99.2 percent of them with the factor "
                 "after the turn and 73 to 85 before it. For down, numbers one step higher 24, the halves of sw "
                 "exchanged 29 to 39.",
    "nvfp4_turn32": "2026-12-31, set Q19c, six experts of layers 2, 20 and 36: 9.5 to 9.6 percent. Nearest other "
                 "reading for gate and up: the factor before the turn, 11.2 to 14.8 (pull 0.01 at most). Equal "
                 "codes say the same: the original, encoded again, gives 99.3 percent of them with the factor "
                 "after the turn and 71 to 84 before it. For down, numbers one step higher 20, tiled scales 35 to "
                 "37.",
}


def _card(name: str, signs: str, planes: dict[str, Plane], scales: str, grain: str, size: str,
          golden: str) -> FormatCard:
    """What both formats share."""
    return FormatCard(
        name=name,
        version=1,
        signs_in_file=signs,
        planes={**planes, "inv": Plane("BF16", "[1, IN]", "only in the files of the gate and up bank")},
        levels="E2M1: 0, 0.5, 1, 1.5, 2, 3, 4, 6 and a sign bit. The landing holds them doubled, as whole numbers",
        scales=scales,
        landing=Form.INT8_GROUP,
        landing_exact=True,
        grain=grain,
        bytes_per_expert=size,
        rules=("S-FMT-2", "S-FMT-5", "S-FMT-37", "S-NV-3"),
        sources=("headers and manifest of the files",),
        turn_in="sylvester 32",
        input_scale="one BF16 number per input and head, multiplied after the turn back",
        golden=golden,
        proof=Proof.REAL_BYTES,
        proof_record=RECORD[name],
    )


MX = _card(
    "mxfp4_turn32",
    signs=f"manifest format {MX_FORMAT} after the word of the model, and the parts qw and sw",
    planes={"qw": Plane("U8", "[experts, IN, OUT / 2]", "input before row, even row in the low four bits"),
            "sw": Plane("U8", "[experts, IN / 64, OUT, 2]", "the last axis holds the first and second 32 inputs")},
    scales="E8M0, a power of two per row and 32 inputs, multiplied",
    grain="2 x 32",
    size="OUT x IN / 2 + OUT x IN / 32",
    golden="byte A2 at input 0 gives 1 in row 0 and -1 in row 1; scale byte 126 halves them",
)

NV = _card(
    "nvfp4_turn32",
    signs=f"manifest format {NV_FORMAT} after the word of the model, and the parts q, scale and global_scale",
    planes={"q": Plane("U8", "[experts, OUT, IN / 2]", "even column in the low four bits"),
            "scale": Plane("U8", "[experts, OUT, IN / 16]", "plain row order, FP8 E4M3 although typed U8"),
            "global_scale": Plane("F32", "[experts]")},
    scales="FP8 E4M3 per row and 16 inputs, times one FP32 number per expert",
    grain="1 x 32",
    size="OUT x IN / 2 + OUT x IN / 16 + 4",
    golden="byte A2 gives 1 and then -1, before scales and turn",
)


def _matches(stored: Stored, form: str, block: int, parts: tuple[str, ...]) -> tuple[int, ...] | None:
    """Manifest and parts. Returns the shape of the codes, or None for another format."""
    manifest = stored.manifest or {}
    if stored.own_format(manifest.get("format")) != form:
        return None
    says = {**SAYS, "block_size": block}
    found = {key: value for key, value in manifest.items() if key not in ("format", "banks")}
    if found != says:
        refuse_damaged(stored.name, f"a manifest with {says}", f"{found}", file=stored.file)
    only_parts(stored, (*parts, "inv") if "inv" in stored.parts else parts)
    shape = need(stored, parts[0], ("U8",)).shape
    if len(shape) != 3 or 0 in shape:
        refuse_damaged(f"{stored.name}.{parts[0]}", "codes on three axes", f"{list(shape)}", file=stored.file)
    return shape


def _needs_factor(stored: Stored, outputs: int, inputs: int) -> None:
    """Gate and up, the bank with more rows than inputs, has the factor. Down has none."""
    whole_groups(stored, inputs, TURN32[1])
    if ("inv" in stored.parts) != (outputs > inputs):
        refuse_damaged(stored.name, "input factors in the gate and up bank and only there",
                       f"{'some' if 'inv' in stored.parts else 'none'} with {outputs} rows and {inputs} inputs",
                       file=stored.file)
    if "inv" in stored.parts:
        need(stored, "inv", ("BF16",), (1, inputs))


def matches_mx(stored: Stored) -> bool:
    """The manifest names the format. Settings, parts and shapes must agree."""
    shape = _matches(stored, MX_FORMAT, 32, ("qw", "sw"))
    if shape is None:
        return False
    whole_groups(stored, shape[1], 64)
    need(stored, "sw", ("U8",), (shape[0], shape[1] // 64, 2 * shape[2], 2))
    _needs_factor(stored, 2 * shape[2], shape[1])
    return True


def matches_nv(stored: Stored) -> bool:
    """The manifest names the format. Settings, parts and shapes must agree."""
    shape = _matches(stored, NV_FORMAT, 16, ("q", "scale", "global_scale"))
    if shape is None:
        return False
    need(stored, "scale", ("U8",), (shape[0], shape[1], shape[2] // 8))
    need(stored, "global_scale", ("F32",), shape[:1])
    _needs_factor(stored, shape[1], 2 * shape[2])
    return True


def _landing(planes: Planes, code: torch.Tensor, scale: torch.Tensor) -> Landing:
    """Twice the code value as a whole number, half the scale, the turn of 32, the factor of the head."""
    factor = None
    if "inv" in planes:
        factor = planes["inv"]
        if factor.dtype != torch.bfloat16 or factor.shape != (1, code.shape[2]):
            refuse_damaged("inv", f"BF16 [1, {code.shape[2]}]", f"{factor.dtype} {list(factor.shape)}")
        count_of(~torch.isfinite(factor) | (factor == 0), "inv", "finite factors other than 0", "others")
        factor = factor.to(torch.float32)
    elif code.shape[1] > code.shape[2]:
        refuse_damaged("inv", "the input factors of the gate and up bank", "nothing")
    whole = (2 * e2m1(code)).to(torch.int8)
    return Landing(Form.INT8_GROUP, whole, scale / 2, turn_in=TURN32, input_factor=factor)


def slow_mx(planes: Planes, experts: Sequence[int]) -> Landing:
    """Byte [input, r] holds rows 2 r (low) and 2 r + 1 (high). Scale [pair, row, half] covers 32 inputs."""
    raw, small = pick(planes, "qw", experts), pick(planes, "sw", experts)
    if raw.dtype != torch.uint8 or raw.ndim != 3:
        refuse_damaged("qw", "bytes [experts, IN, OUT / 2]", f"{raw.dtype} {list(raw.shape)}")
    count, inputs, outputs = raw.shape[0], raw.shape[1], 2 * raw.shape[2]
    if small.shape != (count, inputs // 64, outputs, 2):
        refuse_damaged("sw", f"{[count, inputs // 64, outputs, 2]}", f"{list(small.shape)}")
    code = nibbles(raw, "low").transpose(1, 2)
    scale = e8m0(small, "sw").transpose(1, 2).flatten(2)
    return _landing(planes, code, scale)


def slow_nv(planes: Planes, experts: Sequence[int]) -> Landing:
    """Code value x FP8 scale of its 16 inputs x the number of the expert."""
    raw, small = pick(planes, "q", experts), pick(planes, "scale", experts)
    whole = pick(planes, "global_scale", experts)
    if raw.dtype != torch.uint8 or raw.ndim != 3:
        refuse_damaged("q", "bytes [experts, OUT, IN / 2]", f"{raw.dtype} {list(raw.shape)}")
    if small.shape != (*raw.shape[:2], raw.shape[2] // 8):
        refuse_damaged("scale", "one for 16 inputs", f"{list(small.shape)}")
    if whole.dtype != torch.float32 or whole.shape != raw.shape[:1] or not bool(torch.isfinite(whole).all()):
        refuse_damaged("global_scale", "one finite FP32 number per expert", f"{whole.dtype} {list(whole.shape)}")
    return _landing(planes, nibbles(raw, "low"), e4m3(small, "scale") * whole[:, None, None])


READERS = (Reader(MX, matches_mx, slow_mx), Reader(NV, matches_nv, slow_nv))
