"""The link between machines: tensors over NCCL, notes over the store in which the ranks met.

What can hang when another rank is lost, for how long, and what the caller sees:

- A note, and the start: the host waits for the other rank. A rank that ended in
  good order without its note, and the end of rank 0, which holds the store, show
  within a second or two. A rank that was killed or stands still shows after
  ``silent_s``, and one that lives and does not come after ``timeout_s``. The call
  raises ``LinkError`` with the rank and the number of the note. Only when it is rank 0
  that stands still, or its machine that lost its power, does the call not come back,
  because the store is there. Then ``gone`` is called, after ``silent_s`` too.
- A tensor: on a GPU nothing waits on the host, so neither the start of an exchange
  nor ``wait`` notices a loss. The host hangs later, inside CUDA, where nobody can
  wake it. So ``gone`` is called on another thread, after ``silent_s`` for a lost
  rank, after a minute for one that closed its link in good order, and after
  ``timeout_s`` for an exchange that does not end.
- Ranks that started different exchanges: NCCL may pair them without a word, and the
  bytes are wrong. Every note carries the order of the exchanges so far, so all ranks
  raise ``LinkError`` at the next note.
- Every later call, and every later ``wait``, raises ``LinkError`` at once.
"""
from __future__ import annotations

import hashlib
import threading
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import AbstractContextManager, contextmanager

import torch
import torch.distributed as dist

from ..pending import Pending
from .base import Link, LinkError
from .nccl import ROUTE, CableError, NcclLink
from .peers import SILENT_S

SOON_S, LATER_S = 0.0005, 0.005  # how long a rank rests between two looks for a note, at first and in the end
ORDER_BYTES = 16


class _Arriving:
    """An exchange of the cable whose faults are those of a ``Link``."""

    def __init__(self, exchange: Pending, guard: Callable[[], AbstractContextManager[None]]) -> None:
        self._exchange, self._guard = exchange, guard

    def wait(self) -> torch.Tensor:
        """Make the current stream wait and return what arrived. On a GPU the host goes on at once."""
        with self._guard():
            return self._exchange.wait()


class CableLink(Link):
    """A ``Link`` whose started exchanges run beside the GPU's other work.

    Everything travels as bytes, so any number type arrives unchanged and nothing
    is rounded. What was handed to an exchange may not be changed before its
    ``wait``; the link keeps the buffers alive for as long as they are in use.
    ``received_bytes`` counts the rows and heads of other ranks, and not the filling
    that evens out unequal parts on the way. All calls come from the thread that
    opened the link, because every rank has to make them in the same order.
    """

    def __init__(self, rank: int, world: int, address: str, port: int, *, gone: Callable[[LinkError], None],
                 timeout_s: float = 300.0, meet_s: float | None = None, silent_s: float = SILENT_S,
                 route: str = ROUTE, backend: str = "nccl", settings: Mapping[str, str] | None = None) -> None:
        """Join ``world`` ranks at a port that rank 0 opens on ``address``, its address on the cable.

        ``timeout_s`` is the limit of one note and of one exchange. An exchange counts
        from its start, and the host runs ahead of the GPU, so the limit must be longer
        than all work that can be queued before it. ``meet_s`` is the limit for the
        start, the same if it is not given.

        ``gone`` hears on another thread, at most once, that the link is lost while the
        main thread may hang inside CUDA. It has to write down what shall be kept and
        then end the process with ``os._exit``. It must neither wait for the main thread,
        nor touch the GPU, nor close this link. It stays silent once a call has raised
        for the loss, but the two can come at almost the same time, so whatever handles
        them takes the first one and holds up the second.

        ``route`` is the way of a gather, one of ``nccl.ROUTES``. Every way gives the same
        bytes. ``gloo`` as ``backend`` is for tests on a CPU.
        """
        super().__init__(rank, world)
        self._thread = threading.get_ident()
        self._timeout_s = timeout_s
        self._notes = 0
        self._started, self._order = 0, bytes(ORDER_BYTES)
        with self._named_failure():
            self._cable = NcclLink(rank, world, address, port, timeout_s=timeout_s, meet_s=meet_s, route=route,
                                   settings=settings, backend=backend, silent_s=silent_s,
                                   gone=lambda reason: gone(LinkError(f"rank {rank} lost the others: {reason}")))
            try:
                self._store = self._cable.client("notes")
            except BaseException:
                self._cable.close()
                raise

    def start_gather(self, mine: torch.Tensor, rows: Sequence[int]) -> Pending:
        """Start ``gather_rows`` and return at once."""
        self._check_thread()
        self.check_world(rows)
        with self._named_failure():
            exchange = self._cable.start_gather(mine, rows)
        self._note_order("gather", rows, (), mine.dtype, mine.shape[1:])
        self._count(mine, (sum(rows) - rows[self.rank], *mine.shape[1:]))
        return _Arriving(exchange, self._named_failure)

    def start_swap(self, mine: torch.Tensor, rows: Sequence[int], heads: Sequence[int], back: bool = False) -> Pending:
        """Start ``swap_heads`` and return at once."""
        self._check_thread()
        self.check_world(rows)
        self.check_world(heads)
        with self._named_failure():
            exchange = self._cable.start_swap(mine, rows, heads, back)
        self._note_order("swap back" if back else "swap", rows, heads, mine.dtype, mine.shape[2:])
        others = ((rows[self.rank], sum(heads) - heads[self.rank]) if back
                  else (sum(rows) - rows[self.rank], heads[self.rank]))
        self._count(mine, (*others, *mine.shape[2:]))
        return _Arriving(exchange, self._named_failure)

    def gather_notes(self, mine: bytes) -> list[bytes]:
        """Return every rank's note in rank order. It does not touch the GPU and waits for nothing on it.

        It refuses ranks that have not started the same exchanges since the link was opened.
        """
        self._check_thread()
        self._notes += 1
        number, until = self._notes, time.monotonic() + self._timeout_s
        with self._named_failure():
            if self._cable.lost is not None:
                raise CableError(f"the link was lost before note {number}: {self._cable.lost}")
            try:
                sent = self._started.to_bytes(8, "big") + self._order + mine
                self._store.set(_key(number, self.rank), sent)  # type: ignore[arg-type]  # torch takes bytes too
                notes = [sent if rank == self.rank else self._note_of(rank, number, until) for rank in range(self.world)]
                # A rank sends this note only after it has read all earlier ones, so nobody needs my last one any more.
                if number > 1:
                    self._store.delete_key(_key(number - 1, self.rank))
            except (CableError, dist.DistError) as error:
                self._cable.lose(f"note {number} failed: {error}")
                if isinstance(error, CableError):
                    raise
                raise CableError(f"lost the exchange with the other ranks in note {number}, because the store of "
                                 f"rank 0 does not answer: {error}") from error
            self._check_order(number, notes)
        return [note[8 + ORDER_BYTES:] for note in notes]

    def close(self) -> None:
        """Leave the group and close the port. Call it when the GPU is done, or when the clip has failed.

        It gives an exchange that is still on its way a few seconds. After that and after a loss NCCL's own
        group is left alone, since ending it can hang. Write the record first, then close,
        then end the process with ``os._exit``.
        """
        self._cable.close()
        vars(self).pop("_store", None)

    def _gather(self, mine: torch.Tensor, rows: Sequence[int]) -> torch.Tensor:
        return self.start_gather(mine, rows).wait()

    def _swap(self, mine: torch.Tensor, rows: Sequence[int], heads: Sequence[int], back: bool) -> torch.Tensor:
        return self.start_swap(mine, rows, heads, back).wait()

    def _note_of(self, rank: int, number: int, until: float) -> bytes:
        """Wait for one note, and ask in between whether it can still come.

        It looks by itself, because torch writes a warning each time its own wait for a key runs out.
        """
        key, rest, ended = _key(number, rank), SOON_S, False
        while not self._store.check([key]):
            if self._cable.lost is not None:
                raise CableError(f"lost the exchange with rank {rank} in note {number}: {self._cable.lost}")
            if ended:  # it had ended before this look, so a last note would have been there
                raise CableError(f"lost the exchange with rank {rank}, which ended without note {number}")
            if time.monotonic() >= until:
                raise CableError(f"lost the exchange with rank {rank}, which sent no note {number} within "
                                 f"{self._timeout_s:g} s")
            time.sleep(rest)
            rest = min(2 * rest, LATER_S)
            ended = self._cable.has_ended(rank)
        return self._store.get(key)

    def _note_order(self, kind: str, rows: Sequence[int], heads: Sequence[int], dtype: torch.dtype,
                    values: Sequence[int]) -> None:
        """Add an exchange to the order that goes out with every note."""
        self._started += 1
        what = f"{kind} {[*map(int, rows)]} {[*map(int, heads)]} {dtype} {[*values]}".encode()
        self._order = hashlib.sha256(self._order + what).digest()[:ORDER_BYTES]

    def _check_order(self, number: int, notes: Sequence[bytes]) -> None:
        """Refuse ranks out of step: NCCL would pair their exchanges all the same, and bring wrong bytes."""
        if len({note[:8 + ORDER_BYTES] for note in notes}) > 1:
            counts = ", ".join(str(int.from_bytes(note[:8], "big")) for note in notes)
            self._cable.lose(f"the ranks were out of step at note {number}")
            raise CableError(f"the ranks did not start the same exchanges before note {number}; they started {counts}, "
                             "in rank order. One of them failed on its way or left an exchange out, also one in which it "
                             "has nothing to send or to get. What arrived since the note before cannot be used")

    def _count(self, like: torch.Tensor, shape: Sequence[int]) -> None:
        """Add a tensor of this shape to the bytes that came from other ranks."""
        self.received_bytes += torch.Size(shape).numel() * like.element_size()

    def _check_thread(self) -> None:
        if threading.get_ident() != self._thread:
            raise LinkError(f"rank {self.rank}: only the thread that opened the link may start an exchange, because "
                            "every rank has to start them in the same order; call it from there")

    @contextmanager
    def _named_failure(self) -> Iterator[None]:
        """Turn a fault of the cable into a ``LinkError`` with this rank's number."""
        try:
            yield
        except (CableError, dist.DistError) as error:
            raise LinkError(f"rank {self.rank}: {error}") from error


def _key(number: int, rank: int) -> str:
    return f"{number}/{rank}"
