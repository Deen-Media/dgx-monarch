"""INT8 with one scale per output and a factor per input that undoes a smoothing.

Expert banks are stored with the input axis first, dense matrices with the
output axis first. The names differ too, so ``gather`` brings them together.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import torch

from .cards import Form, FormatCard, Plane, Proof
from .checks import matrix_shape, need, only_parts, pick
from .reader import Landing, Part, Planes, Reader, Stored
from .refusals import refuse_damaged

NAMES = ("qweight", "weight_scale", "inverse_smooth")
# The three tensors of each expert bank, by what follows the name of the expert module.
BANKS: Mapping[str, tuple[str, str, str]] = {
    "gate": ("W_gate", "scale_gate", "inverse_smooth_gateup"),
    "up": ("W_up", "scale_up", "inverse_smooth_gateup"),
    "down": ("W_down", "scale_down", "inverse_smooth_down"),
}

CARD = FormatCard(
    name="int8_smooth",
    version=1,
    signs_in_file="no marker, I8 numbers with an FP32 scale per output and an FP32 inverse_smooth per input",
    planes={"qweight": Plane("I8", "experts [EXPERTS, IN, OUT], dense [1 or 3, OUT, IN]"),
            "weight_scale": Plane("F32", "[.., OUT]"), "inverse_smooth": Plane("F32", "[.., IN]")},
    levels="the whole number itself",
    scales="one FP32 number per output, multiplied",
    landing=Form.INT8_ROW,
    landing_exact=True,
    grain="1 x 1",
    bytes_per_expert="OUT x IN + 4 x OUT + 4 x IN",
    rules=("S-FMT-14",),
    sources=("headers of the files",),
    input_scale="multiplied by inverse_smooth, one factor per input and expert",
    golden="code 2 with scale 0.5 and inverse_smooth 3 is 3",
    proof=Proof.REAL_BYTES,
    proof_record="2026-12-31: six experts of layers 2, 20 and 36 and one dense matrix. Error against the "
                 "original: gate and up 0.78 to 0.81 percent, down 1.0 to 1.8, dense 1.1. Numbers one step higher "
                 "2.7 or more, factors of the next input 11 or more, the other axis first above 140, and without "
                 "the factor or divided by it above 700.",
)


def gather(name: str, tensors: Mapping[str, Any], which: str, **more: Any) -> Stored:
    """The bank ``gate``, ``up`` or ``down`` of the expert module ``name``, with the part names of a dense matrix."""
    full = [f"{name}.{rest}" for rest in BANKS[which]]
    parts = {part: Part(tensors[key].dtype, tuple(tensors[key].shape))
             for part, key in zip(NAMES, full, strict=True) if key in tensors}
    return Stored(full[0], parts, **more)


def inputs_first(codes: Sequence[int], scale: Sequence[int], smooth: Sequence[int], name: str = "qweight",
                 file: str = "") -> bool:
    """Which axis holds the inputs, from the lengths. Equal lengths cannot be told apart."""
    count, first, second = codes
    if tuple(scale) != (count, second) or tuple(smooth) != (count, first):
        if tuple(scale) != (count, first) or tuple(smooth) != (count, second):
            refuse_damaged(name, "a scale for each output and a factor for each input",
                           f"codes {list(codes)}, scale {list(scale)}, inverse_smooth {list(smooth)}", file=file)
        return False
    if first == second:
        refuse_damaged(name, "two axes of different length", f"{list(codes)}, so the input axis is not clear",
                       file=file)
    return True


def matches(stored: Stored) -> bool:
    """The factor per input is the sign of this format."""
    if "inverse_smooth" not in stored.parts or "qweight" not in stored.parts or stored.marker is not None:
        return False
    only_parts(stored, NAMES)
    shape = matrix_shape(stored, "qweight", ("I8",))
    if len(shape) != 3:
        refuse_damaged(stored.name, "a bank of matrices", f"{list(shape)}", file=stored.file)
    inputs_first(shape, need(stored, "weight_scale", ("F32",)).shape, need(stored, "inverse_smooth", ("F32",)).shape,
                 stored.name, stored.file)
    return True


def slow(planes: Planes, experts: Sequence[int]) -> Landing:
    """weight(out, in) = code x scale(out) x inverse_smooth(in)."""
    code, scale, smooth = (pick(planes, name, experts) for name in NAMES)
    if code.dtype != torch.int8 or scale.dtype != torch.float32 or smooth.dtype != torch.float32:
        refuse_damaged("qweight", "I8 numbers with FP32 factors", f"{code.dtype}, {scale.dtype}, {smooth.dtype}")
    if not bool(torch.isfinite(scale).all() and torch.isfinite(smooth).all()):
        refuse_damaged("inverse_smooth", "finite factors", "a factor that is not a finite number")
    if inputs_first(code.shape, scale.shape, smooth.shape):
        code = code.mT
    return Landing(Form.INT8_ROW, code, scale[:, :, None], input_factor=smooth)


READERS = (Reader(CARD, matches, slow),)
