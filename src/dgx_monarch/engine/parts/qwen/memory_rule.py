"""The memory of linear attention: fade, correct, read, one row after the other.

``by_rows`` is the definition. ``by_blocks`` gives the same numbers up to
rounding and is the one to use. Both work in FP32 on [rows, heads, width], and
a memory is [heads, key width, value width].
"""
from __future__ import annotations

from typing import NamedTuple

import torch


class Asked(NamedTuple):
    """What the rows bring, one entry for each value head."""

    query: torch.Tensor  # [rows, heads, key width], from ``unit``
    key: torch.Tensor  # [rows, heads, key width], from ``unit``
    value: torch.Tensor  # [rows, heads, value width]
    log_decay: torch.Tensor  # [rows, heads], never above 0
    strength: torch.Tensor  # [rows, heads], between 0 and 1


def unit(rows: torch.Tensor, eps: float) -> torch.Tensor:
    """Bring each row to length 1; the sum of the squares counts, not their mean."""
    rows = rows.float()
    return rows * torch.rsqrt(rows.square().sum(dim=-1, keepdim=True) + eps)


def unit_query(rows: torch.Tensor, eps: float) -> torch.Tensor:
    """Length 1, then divided by the square root of the width. Keys do not get the second step."""
    return unit(rows, eps) / rows.shape[-1] ** 0.5


def by_rows(asked: Asked, memory: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the answers [rows, heads, value width] and the memory after the last row."""
    answers = []
    for query, key, value, log_decay, strength in zip(*asked, strict=True):
        memory = memory * log_decay.exp()[:, None, None]
        known = (key[:, None] @ memory)[:, 0]
        memory = memory + key[:, :, None] * (strength[:, None] * (value - known))[:, None]
        answers.append((query[:, None] @ memory)[:, 0])
    return torch.stack(answers) if answers else asked.value.new_zeros(asked.value.shape), memory


def by_blocks(asked: Asked, memory: torch.Tensor, block: int) -> tuple[torch.Tensor, torch.Tensor]:
    """The same with ``block`` neighbouring rows at a time.

    Inside a block the rows' corrections depend on each other through a
    triangular system. Only what is read from and added to the memory has to
    wait for the block before.
    """
    count = asked.query.shape[0]
    if count == 0:
        return asked.value.new_zeros(asked.value.shape), memory
    query, key, value = (_blocks(part, block) for part in asked[:3])
    log_decay, strength = (_blocks(part[..., None], block)[..., 0] for part in asked[3:])
    total = log_decay.cumsum(dim=-1)
    # Above the diagonal the exponent would be positive and could overflow, so it is cut off before exp.
    fade = (total[..., :, None] - total[..., None, :]).tril().exp().tril()
    fade_start = total.exp()
    system = strength[..., None] * (key @ key.mT) * fade
    right = torch.cat([strength[..., None] * value, (strength * fade_start)[..., None] * key], dim=-1)
    solved = torch.linalg.solve_triangular(system, right, upper=False, unitriangular=True)
    del system, right
    wanted, known = solved.split([value.shape[-1], key.shape[-1]], dim=-1)
    near = (query @ key.mT) * fade
    left = key * fade[..., -1, :, None]
    answers = torch.empty_like(value)
    for at in range(value.shape[1]):
        written = wanted[:, at] - known[:, at] @ memory
        answers[:, at] = fade_start[:, at, :, None] * (query[:, at] @ memory) + near[:, at] @ written
        memory = fade_start[:, at, -1, None, None] * memory + left[:, at].mT @ written
    return answers.flatten(1, 2)[:, :count].transpose(0, 1), memory


def _blocks(rows: torch.Tensor, block: int) -> torch.Tensor:
    """Turn [rows, heads, width] into [heads, blocks, block, width], filled up with rows of zero.

    A row of zeros keeps the memory and writes nothing, so it changes no other row.
    """
    count, heads, width = rows.shape
    blocks = -(-count // block)
    full = rows.new_zeros((heads, blocks * block, width))
    full[:, :count] = rows.transpose(0, 1)
    return full.view(heads, blocks, block, width)
