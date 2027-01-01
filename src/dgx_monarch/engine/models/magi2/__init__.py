"""MAGI-2: a mixture of experts that makes video with sound. Its network, slow and plain, and its sampler.

Rule numbers such as S-ATT-7 in this folder are those of the project's own
specification of the model. The sheets, the sizes, the prompt rows, the open
choices and planning.py need no torch. ``Magi2Clip`` and ``forward`` load it
when they are first asked for.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Any

from .sheet import Magi2Sheet
from .sizes import Magi2Job
from .tensors import TensorFacts, tensor_table

if TYPE_CHECKING:
    from .clip import ClipInputs as ClipInputs
    from .clip import Magi2Clip as Magi2Clip
    from .network import forward as forward

__all__ = ["ClipInputs", "Magi2Clip", "Magi2Job", "Magi2Sheet", "TensorFacts", "forward", "tensor_table"]


def __getattr__(name: str) -> Any:
    if name == "forward":
        from .network import forward

        return forward
    if name in ("ClipInputs", "Magi2Clip"):
        from . import clip

        return getattr(clip, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
