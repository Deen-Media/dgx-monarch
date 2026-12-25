"""Measure backing allocations without keeping their tensors alive."""

from __future__ import annotations

import math
import weakref
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any


def dimensions(shape: Any, *, scalar: bool = False) -> tuple[int, ...]:
    if (not isinstance(shape, (tuple, list)) or (not shape and not scalar)
            or any(type(dim) is not int or dim <= 0 for dim in shape)):
        raise ValueError("invalid component shape")
    return tuple(shape)


@dataclass(frozen=True, eq=False)
class Span:
    device: str
    start: int
    end: int
    pointer: int
    size: int
    view: weakref.ReferenceType
    backing: int | weakref.ReferenceType

    def matches(self, tensor: Any) -> bool:
        if tensor is None:
            return False
        storage = tensor.untyped_storage()
        if self.view() is not tensor:
            return False
        current = measure(tensor)
        if isinstance(self.backing, int):
            if self.backing != current.backing:
                return False
        elif self.backing() is not storage:
            return False
        return (self.device == current.device and self.start == current.start
                and self.end == current.end and self.pointer == current.pointer
                and self.size == current.size)


def measure(tensor: Any, *, scalar: bool = False) -> Span:
    """Account for the allocation but limit replacement to the actual view."""
    storage = tensor.untyped_storage()
    start = storage.data_ptr()
    extent = storage.nbytes()
    pointer = tensor.data_ptr()
    width = tensor.element_size()
    count = tensor.numel()
    offset = tensor.storage_offset()
    if (any(type(value) is not int or value <= 0 for value in (start, extent, pointer, width, count))
            or type(offset) is not int or offset < 0 or pointer != start + offset * width
            or not tensor.is_contiguous() or math.prod(dimensions(tensor.shape, scalar=scalar)) != count
            or (offset + count) * width > extent):
        raise ValueError("unproved component storage")
    device = getattr(tensor, "device", None)
    if getattr(storage, "device", device) != device:
        raise ValueError("inconsistent component device")
    # A tensor can change backing in place. Python storage wrappers can also
    # change while the underlying storage stays the same.
    identity = getattr(storage, "_cdata", None)
    if identity is None:
        identity = weakref.ref(storage)
    elif type(identity) is not int or identity <= 0:
        raise ValueError("invalid storage identity")
    return Span(str(device), start, start + extent, pointer, count * width, weakref.ref(tensor), identity)


def _ordered(spans: Iterable[Span]) -> list[Span]:
    return sorted(spans, key=lambda span: (span.device, span.start))


def retained_bytes(spans: Iterable[Span]) -> int:
    """Count intersecting allocations once, including storage behind offset views."""
    total = end = 0
    device = None
    for span in _ordered(spans):
        if device != span.device:
            device, end = span.device, 0
        total += max(0, span.end - max(end, span.start))
        end = max(end, span.end)
    return total


def independent(spans: Iterable[Span]) -> set[Span]:
    """Keep only allocations intersecting neither an earlier nor a later span."""
    ordered = _ordered(spans)
    result = set()
    end = 0
    device = None
    for index, span in enumerate(ordered):
        if device != span.device:
            device, end = span.device, 0
        if span.start >= end:
            following = ordered[index + 1] if index + 1 < len(ordered) else None
            if following is None or following.device != device or following.start >= span.end:
                result.add(span)
        end = max(end, span.end)
    return result
