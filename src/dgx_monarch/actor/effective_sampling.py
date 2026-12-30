"""Whether the two models of a cfg2 render sample with the same settings.

On cfg2 with two models each rank holds one of them, and ComfyUI's sampler reads
the schedule object of the model it was given (``percent_to_sigma``, the first
sigma's offset, the noise scale). On one GPU that is the conditional model's for
both predictions. Where the two objects differ, the ranks' latents part between
steps and the picture is no longer one GPU's, with nothing to show for it: the
last step ends on the gathered prediction, equal on both ranks.

The driver refuses two different nodes before the load (``nodes/model_patch_preflight.py``).
What a model samples with when it has no node is known only once it is loaded, so
each rank notes a digest of the object its render will use, and the ranks compare
them once, inside the readiness exchange (``rank_readiness.exchange_ready``).
"""
from __future__ import annotations

import hashlib
import threading
from collections.abc import Callable
from typing import Any

import torch

from .. import split_sampling
from ..refusal import RefusalClass, refusal

_WORDS, _BITS = 9, 29  # 256 bits in parts that an int32 holds, negated too

# The digest this rank noted for the next exchange, taken by it: render
# lifetime, per thread.
_NOTED = threading.local()


def settings(sampling: Any) -> list[tuple[str, Any]]:
    """What a ``model_sampling`` object computes with: its ComfyUI classes, numbers and tables.

    ComfyUI builds the object's own class inside a function, one for a model and
    another for a node, so the classes it is made of name the kind instead. A
    node that repeats the model's own values reads the same as no node.
    """
    kinds = [f"{c.__module__}.{c.__qualname__}" for c in type(sampling).__mro__ if "<locals>" not in c.__qualname__]
    found: list[tuple[str, Any]] = [("kind", kinds)]
    values = {**vars(sampling), **getattr(sampling, "_buffers", {}), **getattr(sampling, "_modules", {})}
    for name, value in sorted(values.items()):
        if name.startswith("_") or name == "training":
            continue
        if isinstance(value, torch.Tensor):
            table = value.detach().to("cpu", torch.float64)
            found.append((name, (tuple(table.shape), hashlib.sha256(table.contiguous().numpy().tobytes()).hexdigest())))
        elif isinstance(value, torch.nn.Module):
            found.append((name, settings(value)))
        elif value is None or isinstance(value, bool | str):
            found.append((name, value))
        elif isinstance(value, int | float):
            found.append((name, float(value)))
        else:
            found.append((name, type(value).__qualname__))
    return found


def note(render_clone: Callable[[Any, Any], Any], patcher: Any, sampling: Any) -> None:
    """Note what this rank's model samples with, for the exchange that follows its load.

    ``render_clone`` builds the patcher that the sampler gets from the model and its node's values.
    """
    read = settings(render_clone(patcher, sampling).get_model_object("model_sampling"))
    _NOTED.digest = hashlib.sha256(repr(read).encode()).hexdigest()


def take() -> str | None:
    """This rank's noted digest, forgotten once read; None on every render but a cfg2 one of two models."""
    digest, _NOTED.digest = getattr(_NOTED, "digest", None), None
    return digest


def agree(digest: str | None) -> None:
    """Refuse, class P, on both ranks alike when their models sample with different settings."""
    if digest is None:
        return
    from ..adapters.base import UnsupportedModelError
    from . import partial_load_guard

    value = int(digest, 16)
    parts = [(value >> (index * _BITS)) & ((1 << _BITS) - 1) for index in range(_WORDS)]
    lowest = partial_load_guard.all_ranks_min([word for part in parts for word in (part, -part)])
    if any(low != -negated for low, negated in zip(lowest[::2], lowest[1::2], strict=True)):
        raise UnsupportedModelError(refusal(RefusalClass.PHYSICS, split_sampling.REFUSAL))
