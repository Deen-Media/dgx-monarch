"""An exchange on its way: who waits for it, and how long its buffers stay alive.

A ``lane`` ends the exchanges of a link. On a GPU that is a stream of its own, so
the wait for NCCL and the last copies run beside the caller's work, and what the
caller waits for is one event. With gloo on a CPU there is no stream.
"""
from __future__ import annotations

from collections.abc import Callable, Sequence
from contextlib import AbstractContextManager
from dataclasses import dataclass
from typing import Any, Protocol

import torch


class Event(Protocol):
    """Passes when an exchange is over. A ``torch.cuda.Event`` is one."""

    def wait(self) -> None:
        """Make the current stream wait for it."""
        ...

    def query(self) -> bool:
        """Say whether it has passed, without waiting."""
        ...


class Lane(Protocol):
    """Where the exchanges of a link end."""

    def here(self) -> object:
        """Return the stream that is current for the caller."""
        ...

    def after(self, works: Sequence[Any], finish: Callable[[], None]) -> Event:
        """Return the event that passes when ``works`` are done and ``finish`` has run."""
        ...

    def used_here(self, tensor: torch.Tensor) -> None:
        """Say that the current stream uses a tensor that may belong to another one."""
        ...


class _HostEvent:
    """The event of an exchange on the CPU. There is no stream, so here ``wait`` holds up the caller."""

    def __init__(self, works: Sequence[Any], finish: Callable[[], None]) -> None:
        self._works, self._finish = list(works), finish
        self._over = False

    def wait(self) -> None:
        if self._over:
            return
        for work in self._works:
            work.wait()
        with torch.inference_mode():  # the buffers may come from there, also when the caller has left it
            self._finish()
        self._over = True

    def query(self) -> bool:
        return self._over or all(work.is_completed() for work in self._works)


class HostLane:
    """Ends exchanges on the CPU, for gloo."""

    def here(self) -> object:
        """Return the same for every caller: a CPU has no streams."""
        return None

    def after(self, works: Sequence[Any], finish: Callable[[], None]) -> Event:
        """Return the event; ``finish`` runs in its first ``wait``."""
        return _HostEvent(works, finish)

    def used_here(self, tensor: torch.Tensor) -> None:
        """Do nothing: memory of a CPU belongs to no stream."""


class StreamLane:
    """Ends exchanges on a GPU stream of its own."""

    def __init__(self, device: torch.device) -> None:
        self._device, self._side = device, torch.cuda.Stream(device)

    def here(self) -> object:
        """Return the current stream."""
        return torch.cuda.current_stream(self._device)

    def after(self, works: Sequence[Any], finish: Callable[[], None]) -> Event:
        """Return the event. All of it is queued now, and the host waits for nothing."""
        # New buffers may lie where the caller's stream is still at work, so the side stream first lets it catch up.
        self._side.wait_stream(torch.cuda.current_stream(self._device))
        with torch.cuda.stream(self._side):
            for work in works:
                work.wait()
            finish()
        return self._side.record_event()

    def used_here(self, tensor: torch.Tensor) -> None:
        """Keep the memory from its own stream until the current one is done with it. Costs nothing if they are the same."""
        if tensor.device.type == self._device.type:
            tensor.record_stream(torch.cuda.current_stream(self._device))


@dataclass
class OnItsWay:
    """What the link remembers of an exchange: its name, the buffers it still needs, and since when it runs."""

    what: str
    held: tuple[torch.Tensor, ...]
    since: float
    limit_s: float
    event: Event | None = None  # None until torch has taken the work

    def passed(self) -> bool:
        """Say whether it is over, without waiting."""
        return self.event is not None and self.event.query()


class Exchange:
    """A ``Pending``. What was handed to the exchange may not be changed before ``wait``.

    The buffers belong to the stream on which the exchange was started. Once that
    stream waits, whatever gets their memory next comes behind the exchange, so they
    are let go there. After a wait on another stream only, or none, the link keeps
    them until the event has passed. An input that was made on another stream, and a
    result that is used on one, are marked for torch, so their memory is not given
    out again before the stream that uses them is done.
    """

    def __init__(self, state: OnItsWay, event: Event, lane: Lane, guard: Callable[[str], AbstractContextManager[None]],
                 result: torch.Tensor, home: torch.device) -> None:
        """Hold the ``result``, which goes back to ``home``. ``guard`` turns what torch raises into the link's error."""
        self._state, self._event, self._lane, self._guard = state, event, lane, guard
        self._result, self._home, self._stream = result, home, lane.here()

    def wait(self) -> torch.Tensor:
        """Make the current stream wait, and return what arrived. It may be asked again, also on another stream.

        The host waits only when the input lay on the CPU, because the result goes back there.
        """
        with self._guard(self._state.what):
            self._event.wait()
            if self._lane.here() == self._stream:
                self._state.held = ()
            else:
                self._lane.used_here(self._result)
            if self._result.device.type != self._home.type:
                self._result = self._result.to(self._home)
        return self._result
