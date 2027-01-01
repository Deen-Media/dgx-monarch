"""Choosing experts: the k highest scores of each row, with a fixed rule for ties."""
from __future__ import annotations

from collections.abc import Callable

import torch

from .blocks import in_blocks


def top_k_experts(scores: torch.Tensor, k: int) -> torch.Tensor:
    """Return the ``k`` best experts per row, best first, shape [rows, k].

    Equal scores go to the lower expert number, always. ``torch.topk`` gives no
    such promise, so this is a stable sort.
    """
    if not 1 <= k <= scores.shape[-1]:
        raise ValueError(f"cannot choose {k} of {scores.shape[-1]} experts")
    if not bool(torch.isfinite(scores).all()):
        raise ValueError("a routing score is not a finite number")
    order = torch.sort(scores, dim=-1, descending=True, stable=True).indices
    return order[..., :k]


def share_weights(scores: torch.Tensor, experts: torch.Tensor) -> torch.Tensor:
    """Return how much each chosen expert counts, in FP32: a softmax over the chosen scores only."""
    chosen = torch.gather(scores.float(), -1, experts)
    return in_blocks(lambda block: torch.softmax(block, dim=-1), chosen)


def route(rows: torch.Tensor, router: torch.Tensor, k: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Score, choose and weigh the experts of every head; return the experts and their shares.

    Shapes: rows [rows, heads, width], router [heads, experts, width], both
    results [rows, heads, k]. Each head runs alone, so its bytes do not depend
    on how many heads this process holds.
    """
    if router.dim() != 3 or rows.shape[1:] != (router.shape[0], router.shape[2]):
        raise ValueError(f"rows {tuple(rows.shape)} do not fit a router of {tuple(router.shape)}")
    experts = torch.zeros((*rows.shape[:2], k), dtype=torch.int64, device=rows.device)
    shares = torch.zeros((*rows.shape[:2], k), dtype=torch.float32, device=rows.device)
    for head in range(router.shape[0]):
        scores = in_blocks(_scores(router[head]), rows[:, head].float())
        experts[:, head] = top_k_experts(scores, k)
        shares[:, head] = share_weights(scores, experts[:, head])
    return experts, shares


def _scores(router: torch.Tensor) -> Callable[[torch.Tensor], torch.Tensor]:
    """The score product of one head, in FP32."""
    turned = router.float().T.contiguous()
    return lambda block: block @ turned
