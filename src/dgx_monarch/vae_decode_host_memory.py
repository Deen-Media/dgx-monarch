"""How the split VAE decode copies a tensor from the GPU into host memory.

On GB10 a device-to-host copy into freshly allocated pageable memory runs at
about 0.1 GB/s until the CPU has touched the pages. Every copy here therefore
goes into pages that the CPU has written before. The launcher and the Worker
loop set ``MIMALLOC_PURGE_DELAY=0``, which gives freed host memory back at
once, so in a Worker each new tensor is made of new pages. The launcher also
sets ``MIMALLOC_PURGE_DECOMMITS=0``. In the driver a new tensor can then get
pages it has had before, and a copy into those runs at about 0.4 GB/s, still
ten times slower than into pages in use.
"""
from __future__ import annotations

from collections.abc import Callable
from typing import Any


def pretouched_cpu(tensor: Any) -> Any:
    """Copy ``tensor`` into host memory that is zero-filled from the CPU first. The copy is exact."""
    import torch

    out = torch.empty(tuple(tensor.shape), dtype=tensor.dtype, device="cpu")
    out.zero_()
    out.copy_(tensor)
    return out


def in_host_memory(tensor: Any) -> Any:
    """``tensor`` itself when it is in host memory, else ``pretouched_cpu``'s copy of it."""
    return tensor if tensor.device.type == "cpu" else pretouched_cpu(tensor)


def in_host_memory_in_turn() -> Callable[[Any], Any]:
    """``in_host_memory`` for many rows of one dtype. One buffer takes each copy, so a row holds until the next is read."""
    buffer: Any = None

    def read(row: Any) -> Any:
        nonlocal buffer
        if row.device.type == "cpu":
            return row
        if buffer is None or buffer.numel() < row.numel():
            buffer = pretouched_cpu(row)
            return buffer
        return buffer[:row.numel()].copy_(row)

    return read
