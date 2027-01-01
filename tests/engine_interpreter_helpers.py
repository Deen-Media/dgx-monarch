"""Triton's own interpreter, with the repairs that let it run the engine's kernels line by line on the CPU.

A test file that imports the fixture ``interpreted`` runs every test in it. ``interpret`` is for other kernels.
Importing this file needs no Triton, so the plain tests beside them run without it.
"""
from __future__ import annotations

from collections.abc import Iterator, Sequence
from typing import Any

import pytest
import torch
from benchmark.engine import probe_kernels

from dgx_monarch.engine.kernels import experts_bf16, experts_int8, triton_parts, unpack

BUILT = (triton_parts.parts, unpack._kernels, unpack._widen_kernel, unpack._round_kernel, experts_bf16.kernels, experts_int8.kernels,
         probe_kernels.kernels)


def checked_numbers(number_rows: Any) -> Any:
    """``number_rows``, with a look at what it wrote. The interpreter loads from any address, and a wild one would end
    the whole test process without a word. New memory is often zero, which would pass for row 0, so it is filled first."""
    def checked(plan: Any, numbers: torch.Tensor) -> None:
        numbers.fill_(-1)
        number_rows(plan, numbers)
        wild = (numbers < 0) | (numbers >= max(len(plan.position), 1))
        assert not wild.any(), f"{int(wild.sum())} places of the row numbers hold no number of an input row"

    return checked


def interpret(monkeypatch: pytest.MonkeyPatch, built: Sequence[Any]) -> Iterator[None]:
    """Make the cached functions in ``built`` build their kernels for the interpreter, and forget those afterwards."""
    import numpy as np
    import triton.language as tl
    from triton.language.extra import libdevice
    from triton.runtime import interpreter, jit

    original = interpreter.InterpreterBuilder.create_dot

    def widened(bits: Any) -> Any:
        # A BF16 is the upper half of an FP32. Triton 3.9 rebuilds it from its parts here and gets the numbers
        # below 1.2e-38 wrong; the chip's code shifts the bits, as this does.
        return (bits.astype(np.uint32) << 16).view(np.float32)

    def create_dot(self: Any, a: Any, b: Any, d: Any, *rest: Any) -> Any:
        # Triton 3.9 keeps BF16 as 16-bit patterns and would multiply the patterns.
        if a.dtype.scalar == tl.bfloat16:
            first, second = widened(a.data), widened(b.data)
            return interpreter.TensorHandle(np.matmul(first, second) + d.data, d.dtype.scalar)
        return original(self, a, b, d, *rest)

    def rebuild(self: Any, tree: Any) -> Any:
        # Triton 3.9 rebuilds a kernel without the names it closes over; the real compiler does look them up.
        closed = {name: cell.cell_contents for name, cell in
                  zip(self.fn.__code__.co_freevars, self.fn.__closure__ or (), strict=True)}
        made: dict[str, Any] = dict(self.kwargs)
        names = {**vars(interpreter), **self.fn.__globals__, **closed}
        exec(compile(tree, self.filename, "exec", dont_inherit=True), names, made)  # noqa: S102 (our own kernels)
        return made[self.fn.__name__]

    def call_part(self: Any, *args: Any, **options: Any) -> Any:
        # Also for Triton's own parts, such as the sum of a tile: they were built before the switch below was set.
        part = interpreter.InterpretedFunction(self.fn).rewrite()
        scope = interpreter._patch_lang(part)
        try:
            return part(*args, **options)
        finally:
            scope.restore()

    cast = interpreter.InterpreterBuilder.cast_impl

    def round_to_nearest(self: Any, value: Any, to: Any) -> Any:
        # Triton 3.9 cuts the lower bits off here; the chip's instruction rounds to the nearest.
        # It also takes a whole number for the bits of a BF16.
        if to.scalar == tl.bfloat16 and value.dtype.scalar in (tl.float32, tl.int8):
            near = torch.from_numpy(np.array(value.data, dtype=np.float32)).to(torch.bfloat16)
            return interpreter.TensorHandle(near.view(torch.uint16).numpy(), to.scalar)
        if to.scalar == tl.float32 and value.dtype.scalar == tl.bfloat16:
            return interpreter.TensorHandle(widened(np.ascontiguousarray(value.data)), to.scalar)
        return cast(self, value, to)

    def by_numpy(function: Any) -> Any:  # the interpreter has no device library
        def run(value: Any) -> Any:
            with np.errstate(all="ignore"):
                found = function(value.handle.data).astype(np.float32)
            return tl.tensor(interpreter.TensorHandle(found, tl.float32), value.type)
        return run

    monkeypatch.setenv("TRITON_INTERPRET", "1")
    monkeypatch.setattr(interpreter.FunctionRewriter, "_compile_and_exec", rebuild)
    monkeypatch.setattr(interpreter.InterpretedFunction, "__call__", call_part)
    monkeypatch.setattr(jit.JITFunction, "__call__", call_part)
    monkeypatch.setattr(interpreter.InterpreterBuilder, "cast_impl", round_to_nearest)
    monkeypatch.setattr(interpreter.InterpreterBuilder, "create_dot", create_dot)
    monkeypatch.setattr(libdevice, "rint", by_numpy(np.rint))
    monkeypatch.setattr(libdevice, "exp", by_numpy(np.exp))
    for build in built:
        build.cache_clear()
    yield
    for build in built:
        build.cache_clear()


@pytest.fixture(autouse=True)
def interpreted(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Build the kernels of the experts for the interpreter, and forget them afterwards."""
    for module in (experts_bf16, experts_int8):
        monkeypatch.setattr(module, "number_rows", checked_numbers(module.number_rows))
    yield from interpret(monkeypatch, BUILT)


def only_inside(patch: pytest.MonkeyPatch, kind: torch.dtype, *tensors: torch.Tensor) -> None:
    """Refuse every load of this type that leaves these tensors, before it is made."""
    import triton.language as tl
    from triton.runtime import interpreter

    wanted = {torch.bfloat16: tl.bfloat16, torch.int8: tl.int8, torch.float32: tl.float32}[kind]
    original = interpreter.InterpreterBuilder.create_masked_load
    places = [(tensor.data_ptr(), tensor.data_ptr() + tensor.numel() * tensor.element_size()) for tensor in tensors]

    def load(self: Any, pointers: Any, mask: Any, *rest: Any) -> Any:
        if pointers.get_element_ty() == wanted:
            used = pointers.data[mask.data.astype(bool)]
            inside = sum(((used >= first) & (used < last)).astype(int) for first, last in places)
            if (inside == 0).any():
                raise IndexError("a load left the buffers")
        return original(self, pointers, mask, *rest)

    patch.setattr(interpreter.InterpreterBuilder, "create_masked_load", load)
