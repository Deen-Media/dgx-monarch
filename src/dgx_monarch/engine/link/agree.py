"""Small agreements between ranks, each made from one exchange of short notes."""
from __future__ import annotations

import json
from collections.abc import Mapping

import torch

from .base import Link, LinkError


def any_rank(link: Link, flag: bool, error: BaseException | None, failed: str) -> bool:
    """Return True on every rank when at least one rank says True.

    When a rank brings an ``error`` instead, every rank stops and none is left
    waiting: that rank raises its own error, also when the others can no longer
    be told, and the others a ``LinkError`` that names the rank and says what
    ``failed``.
    """
    try:
        notes = link.gather_notes(b"failed" if error is not None else b"1" if flag else b"0")
    finally:
        if error is not None:
            raise error
    if b"failed" in notes:
        raise LinkError(f"rank {notes.index(b'failed')} {failed}")
    return b"1" in notes


def add_up(link: Link, counts: Mapping[str, int]) -> dict[str, int]:
    """Return the sum over all ranks of each named count, in the order of the first rank that has the name."""
    found: dict[str, int] = {}
    for note in link.gather_notes(json.dumps(counts).encode()):
        for name, count in json.loads(note).items():
            found[name] = found.get(name, 0) + count
    return found


def same_on_all(link: Link, data: bytes) -> bool:
    """Return whether every rank holds the same bytes."""
    return all(note == data for note in link.gather_notes(data))


def from_first(link: Link, tensor: torch.Tensor) -> torch.Tensor:
    """Return rank 0's tensor on every rank; the others pass one of the same shape and dtype."""
    held = tensor[None] if link.rank == 0 else tensor.new_empty((0, *tensor.shape))
    return link.gather_rows(held, (1,) + (0,) * (link.world - 1))[0]
