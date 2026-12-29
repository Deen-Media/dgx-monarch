"""Wan's fused norm at one GPU's rows on every rank (DESIGN.md, the parity rule).

Stock's ``modulate`` (comfy/ldm/wan/model.py) normalizes a stream with torch's own norm,
and from 16 Mi elements up with comfy-kitchen's fused AdaLN, which rounds a few values
another way. A rank holds a part of the stream, so a stream that reaches the limit whole
and not in parts takes the fused call on one GPU and torch's on every rank: Wan 2.2 5B at
1280x704 and 41 frames holds 28 Mi elements, 14 Mi a rank on two, and read a small
difference there on 2026-12-27, where 121 frames, past the limit in parts too, read
equal bytes.

In that range alone a rank's call is filled with zero rows to one GPU's count
(``flux3_adaln_parity.at_stock_rows``): each filled tensor stays under the limit times the
sequence-parallel world, 64 MiB in bf16 on two, and is freed before the attention. Both
calls are row-local, so the rank keeps one GPU's bits for its own rows.
"""
from __future__ import annotations

import functools
import inspect
import threading
import types
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any

import torch

from ..log import get_logger
from .flux3_adaln_parity import at_stock_rows, loads_global, route_global

log = get_logger(__name__)

MODULATE_GLOBAL = "modulate"
REPEAT_GLOBAL = "repeat_e"
# The elements from which stock's modulate runs the fused call, as its own code says it.
FUSED_FROM = 16 * 1024 * 1024
_PARAMETERS = ("x", "norm", "shift", "scale")


class _Stream(threading.local):
    """The split of the block loop this thread is in, for every model's bound blocks.

    Plain numbers, so a compiled block is compiled once and not again at every step.
    """

    parts = 1          # the ranks a stream is cut over
    rows: int | None = None    # its rows on one GPU, where pad rows fill the last part

    def whole(self, rows: int) -> int:
        """One GPU's rows for a stream of which this rank holds ``rows``."""
        return rows * self.parts if self.rows is None else min(rows * self.parts, self.rows)


_STREAM = _Stream()


@contextmanager
def one_gpus_rows(parts: int, rows: int | None = None) -> Iterator[None]:
    """Run one block loop whose streams are cut over ``parts`` ranks, ``rows`` rows in all."""
    saved = _STREAM.parts, _STREAM.rows
    _STREAM.parts, _STREAM.rows = parts, rows
    try:
        yield
    finally:
        _STREAM.parts, _STREAM.rows = saved


@functools.cache  # one log line a process, however many blocks ask
def known(modulate: Any) -> bool:
    """Whether ``modulate`` is stock's of this release: its arguments and its limit."""
    if not isinstance(modulate, types.FunctionType):
        return False
    if (tuple(inspect.signature(modulate).parameters) == _PARAMETERS
            and FUSED_FROM in modulate.__code__.co_consts):
        return True
    log.warning("Wan's modulate in this ComfyUI is not the one this release knows, so each rank "
                "runs it at its own rows; at some sizes a render can differ slightly from one GPU's")
    return False


def _filled(values: torch.Tensor, rows: int) -> torch.Tensor:
    call = values.new_zeros(values.shape[0], rows, *values.shape[2:])
    call[:, :values.shape[1]].copy_(values)
    return call


def at_one_gpus_rows(modulate: Callable, repeat: Callable) -> Callable:
    """Stock's ``modulate``, launched at one GPU's rows where only those reach the limit.

    ``repeat`` gives a rank its own rows of a table with one row a frame; the rows filled
    in belong to no frame, so the table is spread first and filled like the stream.
    """

    def filled(x, norm, shift, scale):
        whole = _STREAM.whole(x.shape[1])
        if not x.numel() < FUSED_FROM <= x.shape[0] * whole * x.shape[2]:
            return modulate(x, norm, shift, scale)

        def table(values):
            values = repeat(values, x)
            return values if values.shape[1] == 1 else _filled(values, whole)

        shift, scale = table(shift), table(scale)
        return at_stock_rows(lambda call: modulate(call, norm, shift, scale), x, whole)

    return filled


def bind_methods(blocks: Any) -> None:
    """Bind every method of these blocks that calls ``modulate`` itself (Wan-Animate 2's)."""
    for block in blocks:
        for name, method in inspect.getmembers(type(block), inspect.isfunction):
            if not (loads_global(method, MODULATE_GLOBAL)
                    and known(method.__globals__.get(MODULATE_GLOBAL))):
                continue
            routed = route_global(method, MODULATE_GLOBAL,
                                  functools.partial(at_one_gpus_rows, repeat=method.__globals__[REPEAT_GLOBAL]))
            setattr(block, name, types.MethodType(routed, block))
