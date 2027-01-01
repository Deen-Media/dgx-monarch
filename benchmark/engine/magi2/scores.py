"""The marks of one answer against its target: the score of chapter 1.4 of the specification, and what explains it.

A score is the sum of (answer - target) squared over the sum of target squared. An answer of zero has exactly 1, a
perfect one 0, and one with the sign turned 4. All sums are FP64. A mark that cannot be worked out is None.
"""
from __future__ import annotations

from typing import Any

import torch

QUARTERS = 4


def marks(answer: torch.Tensor, target: torch.Tensor) -> dict[str, Any]:
    """Return the marks over all values of two tensors of one shape."""
    if answer.shape != target.shape:
        raise ValueError(f"the answer {tuple(answer.shape)} does not fit the target {tuple(target.shape)}")
    wide, wanted = answer.double(), target.double()
    of_target, of_answer, both = (float((a * b).sum()) for a, b in ((wanted, wanted), (wide, wide), (wide, wanted)))
    if of_target == 0:
        raise ValueError("the target is zero everywhere")
    if not bool(torch.isfinite(wide).all()):
        return {"score": None, "cosine": None, "size": None, "best_factor": None, "score_at_best_factor": None}
    factor = both / of_answer if of_answer else None
    return {
        "score": float((wide - wanted).square().sum()) / of_target,
        "cosine": both / (of_answer * of_target) ** 0.5 if of_answer else None,
        "size": (of_answer / of_target) ** 0.5,
        "best_factor": factor,
        "score_at_best_factor": float((factor * wide - wanted).square().sum()) / of_target if factor is not None else 1.0,
    }


def stream_marks(
    answer: torch.Tensor, clean: torch.Tensor, noise: torch.Tensor, parts: int
) -> dict[str, Any]:
    """Return the marks of one stream, [rows, channels], whole and cut up.

    ``parts`` are equal runs of rows: the slices of a picture, or as many stretches of the sound. The cosines with
    clean and noise show what an answer is made of when it does not fit.
    """
    target = noise - clean
    return {
        **marks(answer, target),
        "by_slice": [marks(*pair)["score"] for pair in _cut(answer, target, parts, 0)],
        "by_quarter_of_channels": [marks(*pair)["score"] for pair in _cut(answer, target, QUARTERS, 1)],
        "cosine_with_clean": marks(answer, clean)["cosine"],
        "cosine_with_noise": marks(answer, noise)["cosine"],
    }


def plain_controls(given: torch.Tensor, clean: torch.Tensor, noise: torch.Tensor) -> dict[str, float | None]:
    """Return what answers without any network score against the same target.

    The last one is the mark to beat: the noisy input itself, times the best single factor. A network that only
    passes its input on reaches it, so a score under 1 means nothing until it is also under this one.
    """
    target = noise - clean
    return {
        "zero": marks(torch.zeros_like(target), target)["score"],
        "sign_turned": marks(-target, target)["score"],
        "input_at_best_factor": marks(given, target)["score_at_best_factor"],
    }


def spread_of_rows(loads: torch.Tensor) -> dict[str, Any]:
    """Say how evenly rows went over the experts; ``loads`` counts rows, [heads, experts].

    ``evenness`` is the entropy over its largest value: 1 for equal loads, 0 when one expert took everything. ``fullest``
    is the largest load over the mean one.
    """
    counts = loads.double()
    shares = counts / counts.sum(dim=1, keepdim=True).clamp(min=1)
    even = -torch.special.xlogy(shares, shares).sum(dim=1) / torch.log(torch.tensor(float(counts.shape[1])))
    fullest = counts.amax(dim=1) / counts.mean(dim=1).clamp(min=1e-300)
    idle = (counts == 0).sum(dim=1)
    return {
        "evenness": float(even.mean()), "evenness_of_worst_head": float(even.min()),
        "fullest": float(fullest.mean()), "fullest_of_worst_head": float(fullest.max()),
        "idle_experts": float(idle.double().mean()), "idle_experts_of_worst_head": int(idle.max()),
        "rows": int(loads.sum()),
    }


def _cut(answer: torch.Tensor, target: torch.Tensor, parts: int, dim: int) -> list[tuple[torch.Tensor, torch.Tensor]]:
    return list(zip(answer.tensor_split(parts, dim), target.tensor_split(parts, dim), strict=True))
