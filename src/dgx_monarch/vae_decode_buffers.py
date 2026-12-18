"""Compare the small nonpersistent buffers omitted by state_dict, on every census."""

from __future__ import annotations

import hashlib
from typing import Any

from .vae_decode_code import NoCensus

# Each buffer fits a single bounded transfer, including expanded and strided
# views. Charge repeated registrations too. Validate the whole plan first.
_CHUNK = 64 * 1024
_TOTAL = 2 * 1024 * 1024
_COUNT = 256


def _index(held: dict[int, tuple[int, Any]], obj: Any) -> int:
    # Keep strong references until all aliases have been assigned. Never
    # send an address, or use it to infer the contents of a tensor.
    return held.setdefault(id(obj), (len(held), obj))[0]


def _fits(shape: tuple[int, ...], stride: tuple[int, ...], offset: int, width: int, size: int) -> bool:
    """Check the last reachable byte with unbounded integer arithmetic before a copy."""
    if not all(shape):
        return True  # No element is read, regardless of offset.
    last = offset + sum((n - 1) * step for n, step in zip(shape, stride, strict=True))
    return (last + 1) * width <= size


def _read(tensor: Any, size: int) -> bytes:
    import torch

    # Clone only the validated logical view, never its whole backing storage.
    # Viewing bytes before the host copy also handles bfloat16 without a cast.
    view = tensor.detach().clone(memory_format=torch.contiguous_format)
    raw = view.reshape(-1).view(torch.uint8).cpu().numpy().tobytes()
    if len(raw) != size:
        raise NoCensus("a decoder buffer did not yield the expected number of bytes")
    return raw


def proof(entries: list[tuple[int, str, str, Any]]) -> str:
    """Frame each registration and its logical bytes in module traversal order."""
    import torch
    from torch.overrides import _get_current_function_mode_stack
    from torch.utils._python_dispatch import _get_current_dispatch_mode_stack

    if (len(entries) > _COUNT or _get_current_function_mode_stack() or _get_current_dispatch_mode_stack()):
        raise NoCensus("too many decoder buffers or an active tensor override")
    objects: dict[int, tuple[int, Any]] = {}
    storages: dict[int, tuple[int, Any]] = {}
    remaining = _TOTAL
    plan: list[tuple[Any, Any, int]] = []
    for index, path, name, value in entries:
        position = (index, path, name)
        if value is None:
            plan.append(((position, None), None, 0))
            continue
        if (type(value) is not torch.Tensor or value.layout is not torch.strided or value.is_nested
                or value.device.type not in ("cpu", "cuda") or value.is_quantized or value.is_conj()
                or value.is_neg() or vars(value)):
            raise NoCensus("an unsupported nonpersistent decoder buffer cannot be compared")
        shape, stride = tuple(value.shape), tuple(value.stride())
        if (len(shape) > 8 or any(type(n) is not int or n > _CHUNK for n in shape)
                or any(type(n) is not int or n < 0 for n in stride)):
            raise NoCensus("a nonpersistent decoder buffer has an unsupported shape or stride")
        offset = value.storage_offset()
        width = value.element_size()
        if type(offset) is not int or offset < 0 or type(width) is not int or width <= 0:
            raise NoCensus("a decoder buffer has an unsupported offset or element size")
        size = value.numel() * width
        remaining -= size
        if size > _CHUNK or remaining < 0:
            raise NoCensus("nonpersistent decoder buffers exceed the comparison budget")
        storage = value.untyped_storage()
        if type(storage) is not torch.UntypedStorage:
            raise NoCensus("a decoder buffer has unsupported storage")
        if not _fits(shape, stride, offset, width, storage.nbytes()):
            raise NoCensus("a decoder buffer view extends beyond its storage")
        obj = _index(objects, value)
        base = _index(storages, storage)
        metadata = (position, "torch.Tensor", obj, base, str(value.dtype), shape,
                    "strided", stride, offset, size)
        plan.append((metadata, value, size))

    digest = hashlib.sha256()
    for metadata, value, size in plan:
        digest.update(ascii(metadata).encode() + b"\0")
        if size:
            digest.update(_read(value, size))
    return digest.hexdigest()
