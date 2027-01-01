"""The checks of a whole weight file, before the first pass."""
from __future__ import annotations

import torch

from ...ops import half_speeds
from ..shapes import Shapes, check_shapes
from ..weights import NamedTensors
from .sizes import Kind, SoundSizes, decoder_stages, encoder_stages, stored_shapes


def check_file(shapes: Shapes, weights: NamedTensors, sizes: SoundSizes) -> None:
    """Refuse a file whose names, shapes or fixed values are not those of this sound coder."""
    check_shapes(shapes, stored_shapes(sizes), "sound coder")
    check_fixed_values(weights, sizes)


def check_fixed_values(weights: NamedTensors, sizes: SoundSizes) -> None:
    """Refuse weights with other values where the part relies on fixed ones and never reads them.

    These are the offsets of the norms, all zero; the turning speeds; and the
    second name of each snake that a residual unit uses twice.
    """
    for at in range(sizes.depth):
        for part in ("pre_norm", "ff_norm"):
            name = f"transformers.layers.{at}.{part}.beta"
            if weights[name].any():
                raise ValueError(f"{name} is not zero, and this part has no offset in its norms")
    name = "transformers.rotary_pos_emb.inv_freq"
    speeds = half_speeds(sizes.head // 2, sizes.turn_base, torch.device("cpu"))
    # Another machine may round the power in its last bit.
    if not torch.allclose(weights[name].cpu().float(), speeds, rtol=2**-22, atol=0):
        raise ValueError(f"{name} holds other turning speeds than those of this part")
    for stage in (*encoder_stages(sizes), *decoder_stages(sizes)):
        if stage.kind is Kind.UNIT:
            for number in ("alpha", "beta"):
                if not torch.equal(weights[f"{stage.name}.layers.0.{number}"], weights[f"{stage.name}.layers.2.{number}"]):
                    raise ValueError(f"the two snakes of {stage.name} differ in {number}, and this part uses one for both")
