"""From the kernels that a plan names to the maths of one clip."""
from __future__ import annotations

from collections.abc import Sequence

import torch

from ..api.plan import KernelChoice
from ..unbuilt import NotBuiltYet
from .contract import Maths, MathsSizes


def maths_of(
    kernels: Sequence[KernelChoice], sizes: MathsSizes, device: torch.device, measuring: bool = False
) -> Maths:
    """Return maths that runs every operation with the kernel that ``kernels`` names for it.

    There is one choice for each name in ``OPERATIONS``, and ``PLAIN`` is valid
    for all of them. A kernel whose card has no record is refused, except with
    ``measuring``, which is how a card gets its first record.
    """
    raise NotBuiltYet("the choice between plain and fast maths", "Fast maths",
                      "open the clip with plain_maths of maths/plain.py, which runs every operation")
