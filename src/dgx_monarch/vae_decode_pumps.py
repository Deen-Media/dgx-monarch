"""The threads that carry one split decode's units to the Workers and back.

``pumps`` and ``kept`` are methods of ``vae_decode_route._Route``, kept here
for that file's size. Each remote rank gets one thread, which claims units from the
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

from .vae_decode_h3_tiles import FIELD as H3_TILES
from .vae_decode_piece import Piece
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
          source: dict[str, Any], tiles: list[int] | None = None) -> Iterator[None]:
    """Run one pump per usable rank while the block runs. A rank whose fleet is gone gets none.

    Each rank first decodes the test piece this driver decoded (vae_decode_piece.py).
    ``tiles``, for MiniMax H3 only, goes out with every unit (vae_decode_h3_tiles.largest_groups).
    """
    from . import vae_decode_remote as remote
    from .vae_decode_census import digest, remember_difference
    base = remote.request_base(kind, source, self.env, output_dtype)
    base["census"], sent = dict(self.census), digest(self.census)
    differs = functools.partial(remember_difference, self.vae, sent)
    if tiles is not None:
        base[H3_TILES] = tiles
    send = remote.sender(self.handle, self.token, base, inputs)
    wait = remote.waiter(self.handle)
    bound = {}
    found = None if self._before is None else self._before.difference()
    if found is not None:  # since an earlier pass, and a rank still has what the digest of the weights spoke of
        self.note(f"{found.what} earlier in this decode, {found.why}")
    for rank in self.ranks if found is None else ():
        if rank in self._retired:
            continue
        try:
            bound[rank] = remote.address(self.handle, rank, base["context"])
        except Exception as exc:
            self.note(f"rank {rank} could not be asked for a unit ({type(exc).__name__}: {exc})")
            self._retired.add(rank)
    threads = []
    try:
        piece = Piece(self, kind, inputs, expected) if bound else None
        if piece is not None and piece.output is not None:
            ask = remote.sender(self.handle, self.token, {**base, "piece": True, "output_dtype": None, **piece.tiles},
                                {piece.unit: piece.latent})
            for rank, address in bound.items():
                accept = remote.acceptor(reply_dtype, expected, census=sent, differs=differs, **address)
                accept_piece = remote.acceptor(piece.output.dtype, piece.shape, census=sent, differs=differs, **address)
                checked = piece.first(board, send, ask, wait, accept_piece, remote.FIRST_UNIT_TIMEOUT_S)
                thread = threading.Thread(
                    target=contextvars.copy_context().run,
                    args=(pump, board, rank, checked, wait),
                    kwargs={"first_timeout_s": remote.FIRST_UNIT_TIMEOUT_S, "unit_timeout_s": remote.UNIT_TIMEOUT_S,
                            "accept": accept, "unwrap": lambda reply: reply["output"]},
                    name=f"dgxm-vae-decode-rank{rank}", daemon=True)
                thread.start()
                threads.append(thread)
        yield
    except BaseException as exc:
        if not _failed(self, board, exc):
            raise
    finally:
        board.close()
        for thread in threads:
            thread.join(timeout=_JOIN_S)
        self._retired |= self.record.absorb(board.stats)


def _failed(self: Any, board: UnitBoard, exc: BaseException) -> bool:
    """After a pass that ended with an error: whether this driver has to repeat it alone before the error may count.

    When memory runs out, ComfyUI loads its weights again and starts over in tiles, so nothing here may keep their old
    memory. The tiles split like a first pass, unless the decoder is no longer the one that the ranks have. ComfyUI
    alone starts them from the decoder as its own failed pass left it. A driver that decoded a part of the units has
    another one when the decoder changes itself, so it decodes that pass again from the decoder as it was before.
    """
    state, self._before, self._weighed_source = self._before, None, None
    shared = any(board.stats.remote.values())
    found = state.give_back() if shared else state.difference()
    if found is None:
        return False
    self._retired.update(self.ranks)
    self.note(f"{found.what} in a pass that ended with an error, {found.why}")
    self._again = found if found.given_back and isinstance(exc, Exception) else None  # a cancel is no Exception
    return self._again is not None


def kept(self: Any, kind: str, original: Any, function: Any, board: Any) -> bool:
    """Whether this driver is still as it was when it sent its code, asked before a rank's unit is in the image."""
    if not any(board.stats.remote.values()):
        return True
    found, self._again = self._again or self._before.give_back(), None  # what a unit decoded here did
    if found is not None:
        why = f"{found.what} while the decode ran, so this driver decodes every unit again"
    elif (refused := self._refused(kind, original, function)) is not None:
        why = f"this driver's decoder changed while the decode ran, so it decodes every unit again ({refused})"
    else:
        return True
    self.record.disown(board.stats, why)
    return False
