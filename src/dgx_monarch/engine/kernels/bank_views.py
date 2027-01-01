"""From the byte views of an expert bank to what the expert kernels take, without a copy.

The planes stay where the drive put them, each with the start that it has in its
file. The kernels read them there, in the byte order of the file
(``packing.ByteOrder``). Only the factors become new tensors: a file has one for each
expert, and the kernels want one for each output row.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace

import torch

from .card import KernelCard
from .experts_bf16 import CARD_GROUPS, CARD_INSIDE, CARD_PASS, Weights
from .experts_int8 import Int8Weights
from .packing import BYTE_ORDERS, SCALE_GROUP, words_around

PLANES = ("gate_up", "gate_up_scale", "down", "down_scale")
FACTORS = ("gate_up", "down")


def _card(card: KernelCard, way: str) -> KernelCard:
    """A published file read in place. It needs a record of its own: the order of the bytes is a part of the kernel."""
    return replace(card, name=f"{card.name}-in-place", turn="none",
                   formats=(f"published fp4 with fp8 block scales in tiles, from any start, {way}",),
                   settings={name: value for name, value in card.settings.items() if name != "gate_up_tile_turned"})


CARD_GROUPS_IN_PLACE = _card(CARD_GROUPS, "widened a few experts at a time")
CARD_PASS_IN_PLACE = _card(CARD_PASS, "widened in GPU memory first")
CARD_INSIDE_IN_PLACE = _card(CARD_INSIDE, "widened in the product kernel")


def _named(given: Mapping[str, torch.Tensor], names: tuple[str, ...], what: str) -> None:
    if set(given) != set(names):
        raise ValueError(f"a 4-bit bank has the {what} {', '.join(names)}, not {', '.join(sorted(given)) or 'none'}")


def _own(plane: torch.Tensor, name: str, experts: int, heads: int, head: int) -> torch.Tensor:
    """The bytes of one head in a plane ``[experts of all heads, rows, bytes]``."""
    if plane.ndim != 3 or plane.element_size() != 1 or plane.shape[0] != heads * experts:
        raise ValueError(f"{name} must be bytes of {heads * experts} experts, [experts, rows, bytes], not "
                         f"{tuple(plane.shape)} of {plane.dtype}")
    own = plane[head * experts:(head + 1) * experts]
    words_around(own)  # refuses what the kernels could only read by leaving the memory of the slot
    return own


def weights_of(
    form: str, planes: Mapping[str, torch.Tensor], factors: Mapping[str, torch.Tensor], head: int
) -> Weights | Int8Weights:
    """Return one head's weights. ``form`` is a name of the kernels' tiles, and ``head`` counts within the planes.

    ``planes`` and ``factors`` are those of ``ExpertBank``: bytes ``[experts of all heads, rows, bytes]`` and FP32
    ``[heads, experts]``. An unknown form is refused. So is one that needs more than these, such as a sign table.
    """
    if form not in BYTE_ORDERS:
        raise ValueError(f"a bank in the form {form!r} cannot be read in place; there are {', '.join(BYTE_ORDERS)}. "
                         "Use the plain maths for it")
    _named(planes, PLANES, "planes")
    _named(factors, FACTORS, "factors")
    heads, experts = factors["gate_up"].shape if factors["gate_up"].ndim == 2 else (0, 0)
    if not 0 <= head < heads:
        raise ValueError(f"head {head} is not among the {heads} heads of these factors")
    own = {name: _own(planes[name], name, experts, heads, head) for name in PLANES}
    rows = {}
    for name in FACTORS:
        factor, codes, blocks = factors[name], own[name], own[f"{name}_scale"]
        if tuple(factor.shape) != (heads, experts) or factor.dtype != torch.float32:
            raise ValueError(f"the factors of {name} must be FP32 [{heads}, {experts}], not {tuple(factor.shape)} "
                             f"of {factor.dtype}")
        if blocks.shape[1:] != (codes.shape[1], 2 * codes.shape[2] // SCALE_GROUP):
            raise ValueError(f"{name}_scale needs one byte for {SCALE_GROUP} codes of {name}, not {tuple(blocks.shape)}")
        rows[name] = factor[head][:, None].repeat(1, codes.shape[1]).to(codes.device)
    return Weights(form, own["gate_up"], rows["gate_up"], own["down"], rows["down"], own["gate_up_scale"],
                   own["down_scale"])
