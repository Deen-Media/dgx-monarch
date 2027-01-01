"""From the byte views of an expert bank to what the expert kernels take, without a copy."""
from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING

from ..unbuilt import NotBuiltYet

if TYPE_CHECKING:
    import torch

    from .experts_bf16 import Weights
    from .experts_int8 import Int8Weights


def weights_of(
    form: str, planes: Mapping[str, torch.Tensor], factors: Mapping[str, torch.Tensor], head: int
) -> Weights | Int8Weights:
    """Return one head's weights. ``form`` is a name of the kernels' tiles, and ``head`` counts within the planes.

    ``planes`` and ``factors`` are those of ``ExpertBank``. An unknown form is refused.
    """
    raise NotBuiltYet("reading a bank as it lies in its file", "Published form",
                      "the expert kernels take planes that packing.py has put in order")
