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


def route(
    rows: torch.Tensor, router: torch.Tensor, k: int, *, mark_lost: bool = False
) -> tuple[torch.Tensor, torch.Tensor]:
    """Score, choose and weigh the experts of every head; return the experts and their shares.

    Shapes: rows [rows, heads, width], router [heads, experts, width], both
    results [rows, heads, k]. Each head runs alone, so its bytes do not depend
    on how many heads this process holds.

    A head with a score that is not finite has no best experts for that row. It is
    refused, or with ``mark_lost`` it gets the experts 0, 1, 2 and so on, and shares
    that are not numbers.
    """
    if router.dim() != 3 or rows.shape[1:] != (router.shape[0], router.shape[2]):
        raise ValueError(f"rows {tuple(rows.shape)} do not fit a router of {tuple(router.shape)}")
    experts = torch.zeros((*rows.shape[:2], k), dtype=torch.int64, device=rows.device)
    shares = torch.zeros((*rows.shape[:2], k), dtype=torch.float32, device=rows.device)
    for head in range(router.shape[0]):
        scores = in_blocks(_scores(router[head]), rows[:, head].float())
        experts[:, head], lost = _best(scores, k, mark_lost)
        shares[:, head] = share_weights(scores, experts[:, head]).masked_fill(lost, torch.nan)
    return experts, shares


def _best(scores: torch.Tensor, k: int, mark_lost: bool) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the best experts of each row, and which rows have none, [rows, 1]. Without ``mark_lost`` such a row raises."""
    lost = ~torch.isfinite(scores).all(dim=-1, keepdim=True)
    return top_k_experts(scores.masked_fill(lost, 0.0) if mark_lost else scores, k), lost


def route_by_logistic(
    rows: torch.Tensor, router: torch.Tensor, bias: torch.Tensor, k: int, factor: float, floor: float, bias_on_logit: bool,
    *, mark_lost: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Score every expert alone with the logistic function; return the chosen experts and their shares.

    Shapes: rows [rows, heads, width], router [heads, experts, width], bias
    [heads, experts], both results [rows, heads, k]. The bias steers the choice
    only. It is added to the score, or to the logit before the logistic function
    when ``bias_on_logit``. A share is ``factor`` times the expert's score
    without bias, divided by the sum of the chosen scores or by ``floor`` when
    that is larger. Scores are FP32. Each head runs alone, as in ``route``.

    A score plus its bias that is not finite is treated as in ``route``.
    """
    if router.dim() != 3 or rows.shape[1:] != (router.shape[0], router.shape[2]) or bias.shape != router.shape[:2]:
        raise ValueError(f"rows {tuple(rows.shape)}, a router of {tuple(router.shape)} and a bias of "
                         f"{tuple(bias.shape)} do not fit together")
    experts = torch.zeros((*rows.shape[:2], k), dtype=torch.int64, device=rows.device)
    shares = torch.zeros((*rows.shape[:2], k), dtype=torch.float32, device=rows.device)

    def weigh(chosen: torch.Tensor) -> torch.Tensor:
        return factor * chosen / chosen.sum(dim=-1, keepdim=True).clamp(min=floor)

    for head in range(router.shape[0]):
        logits = in_blocks(_scores(router[head]), rows[:, head].float())
        scores = in_blocks(torch.sigmoid, logits)
        experts[:, head], lost = _best((logits if bias_on_logit else scores) + bias[head].float(), k, mark_lost)
        shares[:, head] = in_blocks(weigh, torch.gather(scores, -1, experts[:, head])).masked_fill(lost, torch.nan)
    return experts, shares


def _scores(router: torch.Tensor) -> Callable[[torch.Tensor], torch.Tensor]:
    """The score product of one head, in FP32."""
    turned = router.float().T.contiguous()
    return lambda block: block @ turned
