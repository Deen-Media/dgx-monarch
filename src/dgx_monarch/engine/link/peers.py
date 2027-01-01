"""Notice when another rank is gone, and wait for all ranks at one point.

A rank that is killed says nothing. The others would then sit in an exchange, with
their memory and their GPU, until NCCL's own time limit. So each rank counts a
number up in the shared store on a thread of its own and watches the numbers of
the others. A rank that ends in good order says so first.

A call to the store has no time limit of its own. When the machine with rank 0
stands still or loses its power, such a call never comes back. So the watch says
when it is in one, and another thread has to look at that.
"""
from __future__ import annotations

import sys
import threading
import time
from collections.abc import Callable
from typing import Any

EVERY_S = 1.0
SILENT_S = 30.0  # longer than any single call that keeps Python's other threads waiting
ENDED_S = 60.0  # how much longer than another rank one may need for its last records
ANSWER_S = 10.0  # how long the end of a rank waits for a store that may not answer any more


class PeerWatch:
    """Calls ``gone`` with a reason, once, when another rank has fallen silent or ended long ago.

    ``store`` is a client of its own for this thread. It needs only ``add``, which
    returns the new number at once and so never blocks on a missing key.
    """

    def __init__(self, store: Any, rank: int, world: int, gone: Callable[[str], None], *, every_s: float = EVERY_S,
                 silent_s: float = SILENT_S, ended_s: float = ENDED_S) -> None:
        self._store, self._rank, self._gone = store, rank, gone
        self._others = [other for other in range(world) if other != rank]
        self._every_s, self._silent_s, self._ended_s = every_s, silent_s, ended_s
        self._over = threading.Event()
        self._looks = 0
        self.asking: int | None = None  # the number of the look that waits for the store, None between two looks
        self._thread = threading.Thread(target=self._run, name="engine-peer-watch", daemon=True)

    def start(self) -> None:
        """Begin to count and to watch."""
        self._thread.start()

    def stop(self) -> None:
        """Tell the others that this rank ends in good order, and stop watching. A dead store cannot hold it up."""
        if self._over.is_set():
            return
        self._over.set()
        last = threading.Thread(target=self._say_goodbye, name="engine-peer-goodbye", daemon=True)
        last.start()
        last.join(timeout=ANSWER_S)
        if last.is_alive():
            print("the other ranks could not be told of the end: the store of rank 0 does not answer", file=sys.stderr)

    def _say_goodbye(self) -> None:
        self._thread.join()
        try:
            self._store.add(f"ended/{self._rank}", 1)
            # Rank 0 holds the store. It stays a moment, so that the others can read this.
            until = time.monotonic() + (3 * self._every_s if self._rank == 0 else 0.0)
            while time.monotonic() < until and not all(self._store.add(f"ended/{other}", 0) for other in self._others):
                time.sleep(0.05)
        except Exception as error:
            print(f"the other ranks could not be told of the end: {error}", file=sys.stderr)

    def _run(self) -> None:
        now = time.monotonic()
        beats = dict.fromkeys(self._others, 0)
        seen = dict.fromkeys(self._others, now)
        ended: dict[int, float] = {}
        while not self._over.wait(self._every_s):
            reason = None
            self._looks += 1
            self.asking = self._looks
            try:
                self._store.add(f"alive/{self._rank}", 1)
                for other in self._others:
                    now, beat = time.monotonic(), self._store.add(f"alive/{other}", 0)
                    if beat != beats[other]:
                        beats[other], seen[other] = beat, now
                    if self._store.add(f"ended/{other}", 0):
                        if now - ended.setdefault(other, now) > self._ended_s:
                            reason = f"rank {other} ended {self._ended_s:.0f} s ago"
                    elif now - seen[other] > self._silent_s:
                        reason = f"rank {other} has been silent for {self._silent_s:.0f} s"
                self.asking = None
            except Exception as error:
                self.asking = None
                # Rank 0 holds the store: it is gone, or it ended in good order and this rank has to follow soon.
                if 0 not in ended:
                    reason = f"the store of rank 0 is gone: {error}"
                elif self._over.wait(self._ended_s):
                    return
                else:
                    reason = f"rank 0 ended {self._ended_s:.0f} s ago"
            if reason is not None and not self._over.is_set():
                self._gone(reason)
                return


def meet(store: Any, name: str, world: int, timeout_s: float) -> None:
    """Wait until every rank has called this with the same new ``name``. It does not touch the GPU."""
    until, arrived = time.monotonic() + timeout_s, store.add(f"meet/{name}", 1)
    if arrived > world:
        raise ValueError(f"{name!r} was met before, so nobody would wait there; every meeting needs a name of its own")
    while arrived < world:
        if time.monotonic() >= until:
            raise TimeoutError(f"{arrived} of {world} ranks came to {name!r} within {timeout_s:.0f} s")
        time.sleep(0.05)
        arrived = store.add(f"meet/{name}", 0)
