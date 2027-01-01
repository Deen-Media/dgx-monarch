"""Plain maths: every operation of ``Maths`` on the slow functions of ``ops``."""
from __future__ import annotations

from ..unbuilt import NotBuiltYet
from .contract import Maths, MathsSizes


def plain_maths(sizes: MathsSizes) -> Maths:
    """Return the maths that every kernel is held against. It builds no kernel and keeps today's bytes."""
    raise NotBuiltYet("plain maths behind the contract", "Plain maths, and the model on the contract",
                      "a model calls the functions of engine/ops")
