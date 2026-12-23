"""The threads that carry one split decode's units to the Workers and back.

``pumps`` is a method of ``vae_decode_route._Route``, kept here for that
file's size. Each remote rank gets one thread, which claims units from the
board and waits for their replies.
"""
from __future__ import annotations

import contextvars
import functools
import math
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any

from .vae_decode_schedule import UnitBoard, pump

_JOIN_S = 5.0


def unit_board(shapes: list[tuple[int, ...]], dtype: Any) -> UnitBoard:
    """A board whose budget charges each unit the bytes of its expected reply."""
    import torch

    from .vae_decode_remote import REPLY_BUDGET_BYTES
    size = torch.empty((), dtype=dtype).element_size()
    return UnitBoard(len(shapes), unit_bytes=[math.prod(shape) * size for shape in shapes],
                     budget_bytes=REPLY_BUDGET_BYTES)


def unit_wait_s() -> float:
    from .vae_decode_remote import FIRST_UNIT_TIMEOUT_S
    return FIRST_UNIT_TIMEOUT_S + 60.0


@contextmanager
def pumps(self: Any, board: UnitBoard, kind: str, inputs: Any, output_dtype: Any,
          expected: Callable[[int], tuple[int | None, ...]], reply_dtype: Any,
          source: dict[str, Any]) -> Iterator[None]:
    """Run one pump per usable rank while the block runs. A rank whose fleet is gone gets none."""
    from . import vae_decode_remote as remote
    from .vae_decode_census import digest, remember_difference
    base = remote.request_base(kind, source, self.env, output_dtype)
    base["census"], sent = dict(self.census), digest(self.census)
    differs = functools.partial(remember_difference, self.vae, sent)
    send = remote.sender(self.handle, self.token, base, inputs)
    wait = remote.waiter(self.handle)
    threads = []
    for rank in self.ranks:
        if rank in self._retired:
            continue
        try:
            bound = remote.address(self.handle, rank, base["context"])
        except Exception as exc:
            self.note(f"rank {rank} could not be asked for a unit ({type(exc).__name__}: {exc})")
            self._retired.add(rank)
            continue
        accept = remote.acceptor(reply_dtype, expected, census=sent, differs=differs, **bound)
        thread = threading.Thread(
            target=contextvars.copy_context().run,
            args=(pump, board, rank, send, wait),
            kwargs={"first_timeout_s": remote.FIRST_UNIT_TIMEOUT_S, "unit_timeout_s": remote.UNIT_TIMEOUT_S,
                    "accept": accept, "unwrap": lambda reply: reply["output"]},
            name=f"dgxm-vae-decode-rank{rank}", daemon=True)
        thread.start()
        threads.append(thread)
    try:
        yield
    finally:
        board.close()
        for thread in threads:
            thread.join(timeout=_JOIN_S)
        self._retired |= self.record.absorb(board.stats)
