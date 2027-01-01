"""Small agreements between ranks, each made from one exchange of short notes."""
from __future__ import annotations

import torch

from .base import Link


def any_rank(link: Link, flag: bool) -> bool:
    """Return True on every rank when at least one rank says True."""
    return any(note == b"1" for note in link.gather_notes(b"1" if flag else b"0"))


def add_up(link: Link, count: int) -> int:
    """Return the sum of every rank's count."""
    return sum(int(note) for note in link.gather_notes(str(count).encode()))


def same_on_all(link: Link, data: bytes) -> bool:
    """Return whether every rank holds the same bytes."""
    return all(note == data for note in link.gather_notes(data))


def from_first(link: Link, tensor: torch.Tensor) -> torch.Tensor:
    """Return rank 0's tensor on every rank; the others pass one of the same shape and dtype."""
    held = tensor[None] if link.rank == 0 else tensor.new_empty((0, *tensor.shape))
    return link.gather_rows(held, (1,) + (0,) * (link.world - 1))[0]
