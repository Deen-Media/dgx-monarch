"""Wan's per-frame timestep modulation on one sequence-parallel rank.

Wan 2.2 with a start image gives each latent frame its own timestep. Stock keeps
that modulation one row a frame and, inside the block, repeats one parameter at a
time over the tokens (``repeat_e`` in comfy/ldm/wan/model.py). A rank's share of
the tokens can begin and end inside a frame, so it keeps the same frame rows and
an index from its own rows to them, and the block's own code repeats through that
index. A modulation row is six hidden rows: one a token of the whole clip would
hold 0.94 GiB on every rank for Wan 2.2 5B at 1280x704 and 121 frames.
"""
from __future__ import annotations

import functools
import threading
import types
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from typing import Any

import torch

from . import wan_norm_parity
from .base import shard_seq
from .flux3_adaln_parity import loads_global
from .wan_norm_parity import MODULATE_GLOBAL, REPEAT_GLOBAL

# A forward's frame count, and the frame each of this rank's rows belongs to.
RankRows = tuple[int, torch.Tensor]


class _Reading(threading.local):
    """The rows of the block loop this thread is in, for every model's bound blocks."""

    rows: RankRows | None = None


_READING = _Reading()


class FrameRows:
    """One model's blocks, bound to read frame rows by the rank's own rows.

    ``bound`` is False where a block's forward does not repeat through its module's
    ``repeat_e``, or other code of the block does so too. Such a block gets one row a
    token of the rank's share, which any form of the block reads right.
    """

    def __init__(self, blocks: Iterable[Any]) -> None:
        blocks = list(blocks)
        forwards = {type(block): getattr(type(block), "forward", None) for block in blocks}
        routes = {cls: route for cls, forward in forwards.items()
                  if (route := _routed(forward)) is not None}
        self.bound = (len(routes) == len(forwards)
                      and not _repeats_elsewhere(blocks, forwards.values()))
        if self.bound:
            for block in blocks:
                block.forward = types.MethodType(routes[type(block)], block)

    def share(self, e0: torch.Tensor, x: torch.Tensor) -> tuple[torch.Tensor, RankRows | None]:
        """The modulation this rank hands its blocks, and the rows ``reading`` takes.

        ``x`` is the whole stream, before its shard. Stock's own repeat over it says
        which frame each token reads; a pad row reads the first frame, and the
        attention and the gather drop it. One row is a broadcast value and stays whole.
        """
        frames = e0.shape[1]
        if frames == 1:
            return e0, None
        from comfy.ldm.wan.model import repeat_e

        tokens = repeat_e(torch.arange(frames, device=e0.device).view(1, frames, 1), x)
        index = shard_seq(tokens, dim=1)[0].flatten()
        return (e0, (frames, index)) if self.bound else (e0.index_select(1, index), None)

    @staticmethod
    @contextmanager
    def reading(rows: RankRows | None) -> Iterator[None]:
        """Run one block loop on ``rows``; an outer loop's come back afterwards."""
        saved, _READING.rows = _READING.rows, rows
        try:
            yield
        finally:
            _READING.rows = saved


def _ranked(stock: Callable) -> Callable:
    """``repeat_e`` over the rank's rows while a block loop reads them, else ``stock``."""

    def repeat_e(e, x):
        rows = _READING.rows
        if rows is None or e.size(1) != rows[0]:
            return stock(e, x)
        return e.index_select(1, rows[1])

    return repeat_e


def _repeats_elsewhere(blocks: Iterable[Any], forwards: Iterable[Any]) -> bool:
    """Whether code of the blocks beside ``forwards`` reaches their ``repeat_e``.

    Only a forward gets the copied names. Another method, or a part of the block, that
    repeats through the module, itself or through a helper, would spread the whole
    clip's frames over the rank's rows and raise nothing.
    """
    forwards = set(forwards)
    stock = {forward.__globals__[REPEAT_GLOBAL] for forward in forwards}
    classes = {cls for block in blocks for part in block.modules() for cls in type(part).__mro__}
    queue = [getattr(value, "__func__", value) for cls in classes for value in vars(cls).values()]
    seen = set(forwards)
    while queue:
        function = queue.pop()
        if not isinstance(function, types.FunctionType) or function in seen:
            continue
        if function in stock:
            return True
        seen.add(function)
        codes = [function.__code__]
        for code in codes:    # grows by the functions written inside each one
            codes += [inner for inner in code.co_consts if isinstance(inner, types.CodeType)]
            queue += [function.__globals__.get(name) for name in code.co_names]
    return False


@functools.cache
def _routed(forward: Any) -> Callable | None:
    """Stock's ``forward`` over a copy of its module's names, with ``repeat_e`` ranked.

    The module's other plain functions are copied onto the same names, so a helper
    such as ``modulate`` repeats the same way; the module itself never changes. None
    where ``forward`` does not read a ``repeat_e`` of its own module.

    torch.compile keeps what it compiled on a function's code object and names it in
    the globals it compiled under. So a copy has code of its own: on stock's, it and
    stock's own block would run each other's entries and not find those names. And one
    copy serves every model of the process, or each load would compile the blocks again.
    """
    if not loads_global(forward, REPEAT_GLOBAL):
        return None
    module: dict[str, Any] = forward.__globals__
    stock = module.get(REPEAT_GLOBAL)
    if not isinstance(stock, types.FunctionType) or stock.__globals__ is not module:
        return None
    names = dict(module)

    def copy(function: types.FunctionType) -> types.FunctionType:
        twin = types.FunctionType(function.__code__.replace(), names, function.__name__,
                                  function.__defaults__, function.__closure__)
        twin.__kwdefaults__ = function.__kwdefaults__
        return twin

    names.update({name: copy(value) for name, value in module.items()
                  if isinstance(value, types.FunctionType) and value.__globals__ is module})
    names[REPEAT_GLOBAL] = _ranked(stock)
    if loads_global(forward, MODULATE_GLOBAL) and wan_norm_parity.known(module.get(MODULATE_GLOBAL)):
        names[MODULATE_GLOBAL] = wan_norm_parity.at_one_gpus_rows(
            names[MODULATE_GLOBAL], names[REPEAT_GLOBAL])
    return copy(forward)
