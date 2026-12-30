"""Two models on cfg2, one on each rank, that sample with different settings.

The driver refuses where both models have a sampling node (nodes/split_models_preflight.py),
the Workers for the rest, once both models are loaded (actor/effective_sampling.py).
"""
from __future__ import annotations

from .model_sampling import normalize_model_sampling

REFUSAL = (
    "cfg2 runs one of this render's two models on each rank, and each rank's sampler steps by its own "
    "model's sampling settings. The two models sample with different settings here (the kind, the shift, "
    "the multiplier, the timesteps or the noise scale), so the ranks would part between steps and the "
    "picture would not be the one that one GPU gives. Use topology uly2, which gives that picture. Or put "
    "the same model sampling node with the same values on both models instead; that can change the picture.")


def nodes_differ(primary: object | None, second: object | None) -> bool:
    """Whether both models carry a sampling node and the two nodes say different things."""
    wires = [normalize_model_sampling(value) for value in (primary, second)]
    return None not in wires and wires[0] != wires[1]
