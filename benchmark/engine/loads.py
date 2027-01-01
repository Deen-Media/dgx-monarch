"""Random choices of experts with a known imbalance.

``even``    every expert gets the same number of rows, give or take one
``uneven``  in each head one expert gets 31 times the mean, eight get nothing, eight get
            one row, and the rest share what is left with an uneven random popularity
"""
from __future__ import annotations

import torch
from torch import Tensor

LOADS = ("even", "uneven")
HOT_FACTOR = 31
EMPTY, SINGLE = 8, 8


def make_choice(kind: str, heads: int, tokens: int, experts: int, chosen: int, seed: int,
                device: str | torch.device = "cpu") -> Tensor:
    """Return ``[heads, tokens, chosen]`` expert numbers, INT32, different from each other for each token."""
    if kind not in LOADS:
        raise ValueError(f"a load is one of {', '.join(LOADS)}, not {kind!r}")
    source = torch.Generator(device).manual_seed(seed)
    make = _even if kind == "even" else _uneven
    return torch.stack([make(tokens, experts, chosen, source) for _ in range(heads)])


def make_share(choice: Tensor, seed: int) -> Tensor:
    """Return positive FP32 shares that add up to one for each token."""
    source = torch.Generator(choice.device).manual_seed(seed)
    return torch.softmax(torch.randn(choice.shape, generator=source, device=choice.device), dim=-1)


def rows_per_expert(choice: Tensor, experts: int) -> Tensor:
    """Return ``[heads, experts]`` row counts."""
    return torch.stack([torch.bincount(head.reshape(-1), minlength=experts) for head in choice])


def _even(tokens: int, experts: int, chosen: int, source: torch.Generator) -> Tensor:
    device = source.device
    names = torch.randperm(experts, generator=source, device=device)
    order = torch.randperm(tokens, generator=source, device=device)
    return names[(order[:, None] * chosen + torch.arange(chosen, device=device)) % experts].to(torch.int32)


def _uneven(tokens: int, experts: int, chosen: int, source: torch.Generator) -> Tensor:
    device, usual = source.device, experts - 1 - EMPTY - SINGLE
    hot_rows = round(HOT_FACTOR * tokens * chosen / experts)
    if usual < chosen or chosen < 2 or hot_rows > tokens or tokens < SINGLE:
        raise ValueError("these sizes leave no room for an uneven load")
    names = torch.randperm(experts, generator=source, device=device)
    popularity = torch.randn(usual, generator=source, device=device)
    noise = torch.rand((tokens, usual), generator=source, device=device).clamp_(1e-20, 1 - 1e-7)
    picks = (popularity - torch.log(-torch.log(noise))).topk(chosen, dim=1).indices
    places = torch.randperm(tokens, generator=source, device=device)
    picks[places[:hot_rows], 0] = usual  # the hot expert
    picks[places[:SINGLE], chosen - 1] = usual + 1 + torch.arange(SINGLE, device=device)
    return names[picks].to(torch.int32)
