"""Driver preflight for cfg2 with two models that carry different sampling nodes.

What a model samples with when it has no node is not known here: the Workers
compare that after the load, before the first step (actor/effective_sampling.py).
"""
from __future__ import annotations

from typing import Any

from .. import split_sampling
from ..refusal import RefusalClass, refusal


def preflight_split_models(model: Any, topo: Any, uncond: Any) -> None:
    """Refuse two models with different sampling nodes, one model a rank, before either loads."""
    if uncond is None or int(getattr(topo, "cfg", 1)) <= 1:
        return
    from ..adapters import DUAL_MODEL_CFG_FAMILIES
    from ..adapters.base import UnsupportedModelError
    from .model_patch_preflight import _shift_target, _sniffed_family

    if (split_sampling.nodes_differ(_shift_target(model)[1], _shift_target(uncond)[1])
            and _sniffed_family(model) in DUAL_MODEL_CFG_FAMILIES):
        raise UnsupportedModelError(refusal(RefusalClass.PHYSICS, split_sampling.REFUSAL))
