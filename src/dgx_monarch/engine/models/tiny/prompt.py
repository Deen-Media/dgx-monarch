"""Tiny's prompt layout: one row per UTF-8 byte, with nothing added."""
from __future__ import annotations

import torch


def text_ids(text: str) -> torch.Tensor:
    """Return the byte values of the text."""
    return torch.tensor(list(text.encode()), dtype=torch.int64)
