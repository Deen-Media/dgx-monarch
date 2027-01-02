"""A link between ranks that are threads of one process. It notes every call, and watches what was handed to it."""
from __future__ import annotations

import threading
from collections.abc import Callable, Sequence
from typing import Any

import torch

from dgx_monarch.engine.link import Link, LinkError, part_range

WAIT_S = 60


class Meeting:
    """Where the ranks meet: call number n of each rank belongs to number n of the others."""

    def __init__(self, world: int) -> None:
        self.world = world
        self._here = threading.Condition()
        self._calls: dict[int, dict[int, Any]] = {}
        self._gone: set[int] = set()

    def meet(self, rank: int, number: int, mine: Any) -> list[Any]:
        """Return what every rank brought to this call. A rank that has gone never comes."""
        with self._here:
            brought = self._calls.setdefault(number, {})
            brought[rank] = mine
            self._here.notify_all()
            self._here.wait_for(lambda: len(brought) == self.world or self._gone - brought.keys(), WAIT_S)
            if len(brought) < self.world:
                raise LinkError(f"rank {rank} lost the others")
            self._calls.pop(number - 1, None)
            return [brought[other] for other in range(self.world)]

    def leave(self, rank: int) -> None:
        with self._here:
            self._gone.add(rank)
            self._here.notify_all()


class ThreadLink(Link):
    """Carries everything through memory.

    ``calls`` says what was exchanged, in the same words on every rank.
    ``events`` says when an exchange began and when somebody waited for it. Its
    input may not change in between, and nothing may be left behind unwaited.
    """

    def __init__(self, rank: int, meeting: Meeting) -> None:
        super().__init__(rank, meeting.world)
        self._meeting = meeting
        self.calls: list[str] = []
        self.events: list[str] = []
        self.on_their_way = 0

    def _meet(self, call: str, mine: Any) -> list[Any]:
        """Hand in a call and its data; return the data of all ranks. Another call on another rank is a fault."""
        self.calls.append(call)
        found = self._meeting.meet(self.rank, len(self.calls), (call, mine))
        assert {other for other, _ in found} == {call}, "the ranks make different calls"
        return [data for _, data in found]

    def gather_notes(self, mine: bytes) -> list[bytes]:
        return self._meet("note", mine)

    def _gather(self, mine: torch.Tensor, rows: Sequence[int]) -> torch.Tensor:
        return torch.cat(self._meet(f"rows {mine.dtype} {tuple(mine.shape[1:])} {tuple(rows)}", mine))

    def _swap(self, mine: torch.Tensor, rows: Sequence[int], heads: Sequence[int], back: bool) -> torch.Tensor:
        way = "from heads" if back else "to heads"
        found = self._meet(f"{way} {mine.dtype} {tuple(mine.shape[2:])} {tuple(rows)} {tuple(heads)}", mine)
        if back:
            return torch.cat([each[part_range(rows, self.rank)] for each in found], dim=1)
        return torch.cat([each[:, part_range(heads, self.rank)] for each in found])

    def start_gather(self, mine: torch.Tensor, rows: Sequence[int]) -> Started:
        return Started(self, "rows", mine, self.gather_rows(mine, rows))

    def start_swap(self, mine: torch.Tensor, rows: Sequence[int], heads: Sequence[int], back: bool = False) -> Started:
        return Started(self, "from heads" if back else "to heads", mine, self.swap_heads(mine, rows, heads, back))


class Started:
    """A ``Pending`` that gives its result only when somebody waits, and then looks whether its input is still the same."""

    def __init__(self, link: ThreadLink, name: str, mine: torch.Tensor, result: torch.Tensor) -> None:
        self._link, self._name, self._mine, self._before, self._result = link, name, mine, mine.clone(), result
        self._over = False
        link.events.append(f"start {name}")
        link.on_their_way += 1

    def wait(self) -> torch.Tensor:
        if not self._over:
            assert torch.equal(self._mine, self._before), f"an input of '{self._name}' changed before the wait"
            self._over = True
            self._link.events.append(f"wait {self._name}")
            self._link.on_their_way -= 1
        return self._result


def on_threads(world: int, run: Callable[[ThreadLink], Any]) -> tuple[list[Any], list[ThreadLink]]:
    """Call ``run`` once for each rank. Return what each gave or raised, and the links."""
    meeting = Meeting(world)
    links = [ThreadLink(rank, meeting) for rank in range(world)]
    found: list[Any] = [None] * world

    def one(link: ThreadLink) -> None:
        try:
            found[link.rank] = run(link)
        except Exception as error:
            found[link.rank] = error
        finally:
            meeting.leave(link.rank)

    ranks = [threading.Thread(target=one, args=(link,)) for link in links]
    for rank in ranks:
        rank.start()
    for rank in ranks:
        rank.join()
    return found, links
