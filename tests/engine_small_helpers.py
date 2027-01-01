"""The interpreter with what the small kernels need besides, for the tests that import ``small_kernels``.

The chip may return any of several equal largest places unless a kernel asks for the
leftmost. The interpreter always returns the leftmost, which would hide a kernel that
forgot to ask. Here it returns the last one then.
"""
from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import pytest
import torch

from dgx_monarch.engine.kernels import route, small_passes, turned_heads
from engine_interpreter_helpers import interpreted  # noqa: F401 (the fixture below stands on it)

BUILT = (small_passes.kernels, turned_heads.kernels, route.kernels)


@pytest.fixture(autouse=True)
def small_kernels(interpreted: None, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:  # noqa: F811
    """Build the small kernels for the interpreter, which has no device library, and forget them afterwards."""
    import numpy as np
    import triton.language as tl
    from triton.language.extra import libdevice
    from triton.runtime import interpreter

    def by_numpy(function: Any) -> Any:
        def run(value: Any) -> Any:
            with np.errstate(all="ignore"):
                found = function(value.handle.data).astype(np.float32)
            return tl.tensor(interpreter.TensorHandle(found, tl.float32), value.type)
        return run

    reduce = interpreter.ReduceOps.apply_impl

    def last_when_free(self: Any, given: Any) -> Any:
        if self.combine_fn is not tl.standard._argmax_combine_tie_break_fast:
            return reduce(self, given)
        value, places = (part.handle.data for part in given)
        turned = np.flip(value, self.axis)
        place = np.expand_dims(value.shape[self.axis] - 1 - np.argmax(turned, axis=self.axis), self.axis)
        found = [np.take_along_axis(part, place, self.axis) for part in (value, np.broadcast_to(places, value.shape))]
        return tuple(self.to_tensor(part if self.keep_dims else part.squeeze(self.axis), one.dtype)
                     for part, one in zip(found, given, strict=True))

    monkeypatch.setattr(interpreter.ReduceOps, "apply_impl", last_when_free)
    for name in ("exp", "cos", "sin"):
        monkeypatch.setattr(libdevice, name, by_numpy(getattr(np, name)))
    for build in BUILT:
        build.cache_clear()
    yield
    for build in BUILT:
        build.cache_clear()


def watch_memory(patch: pytest.MonkeyPatch, *given: torch.Tensor) -> None:
    """Refuse every load that leaves ``given``, and every store that leaves the tensors made from here on.

    Each tensor is looked at with its steps, so the gaps between its rows are outside too.
    """
    import numpy as np
    from triton.runtime import interpreter

    def places(tensor: torch.Tensor) -> Any:
        cells = torch.zeros(tensor.shape, dtype=torch.int64)
        for dim, step in enumerate(tensor.stride()):
            shape = [-1 if at == dim else 1 for at in range(tensor.dim())]
            cells = cells + (torch.arange(tensor.shape[dim]) * step * tensor.element_size()).view(shape)
        return (cells + tensor.data_ptr()).flatten().numpy()

    readable = np.concatenate([places(tensor) for tensor in given])
    made: list[torch.Tensor] = []
    empty, builder = torch.empty, interpreter.InterpreterBuilder
    load, store = builder.create_masked_load, builder.create_masked_store

    def new(*size: Any, **options: Any) -> torch.Tensor:
        made.append(empty(*size, **options))
        return made[-1]

    def look(pointers: Any, mask: Any, allowed: Any, what: str) -> None:
        if not np.isin(pointers.data[mask.data.astype(bool)], allowed).all():
            raise IndexError(f"a {what} left the tensors")

    def checked_load(self: Any, pointers: Any, mask: Any, *rest: Any) -> Any:
        look(pointers, mask, readable, "load")
        return load(self, pointers, mask, *rest)

    def checked_store(self: Any, pointers: Any, value: Any, mask: Any, *rest: Any) -> Any:
        look(pointers, mask, np.concatenate([places(tensor) for tensor in made]), "store")
        return store(self, pointers, value, mask, *rest)

    patch.setattr(torch, "empty", new)
    patch.setattr(builder, "create_masked_load", checked_load)
    patch.setattr(builder, "create_masked_store", checked_store)
