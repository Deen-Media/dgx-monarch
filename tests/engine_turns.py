"""Threads that run one at a time, in an order that a number decides.

Real threads show a fault in their order once in a million runs. Here every
lock, wait and, by chance, every line of the watched files may hand the turn to
another thread, so a few thousand short runs meet orders that a busy machine
never shows, and the same number gives the same order again. Time stands still
while anybody can run. When nobody can and no wait has an end, that is a
deadlock, and the run says who waits where.
"""
from __future__ import annotations

import random
import sys
import threading
import time
import traceback
from collections.abc import Callable
from types import SimpleNamespace
from typing import Any


class Stuck(BaseException):
    """Every thread waits for another one."""


class _Thread:
    """A real thread that runs only while it has the turn."""

    def __init__(self, turns: Turns, target: Callable[..., Any], args: tuple = (), name: str = "", daemon: bool = True) -> None:
        self.turns, self.name, self.go = turns, name, threading.Semaphore(0)
        self.look: Callable[[], bool] = lambda: True
        self.until: float | None = None
        self.done = False
        self.target, self.args = target, args
        self.real = threading.Thread(target=self._run, name=f"turns-{name}", daemon=daemon)

    def start(self) -> None:
        self.turns.threads.append(self)
        self.real.start()
        self.turns.pause()

    def join(self, timeout: float | None = None) -> None:
        self.turns.wait(lambda: self.done, timeout)

    def _run(self) -> None:
        self.go.acquire()
        sys.settrace(self.turns.trace)
        try:
            self.target(*self.args)
        except Stuck:
            pass
        except BaseException as error:
            self.turns.broken.append(f"{self.name}: {type(error).__name__}: {error}")
        finally:
            sys.settrace(None)
            self.done = True
            self.turns.threads.remove(self)
            self.turns.hand_on()


class _Condition:
    """The same as ``threading.Condition`` with its usual lock, which one thread may take several times."""

    def __init__(self, turns: Turns) -> None:
        self.turns, self.owner, self.depth, self.waiting = turns, None, 0, []

    def __enter__(self) -> None:
        self._get(1)

    def __exit__(self, *_: object) -> None:
        self.depth -= 1
        if not self.depth:
            self.owner = None
        self.turns.pause()

    def _get(self, depth: int) -> None:
        me = self.turns.now_running
        self.turns.wait(lambda: self.owner in (None, me))
        self.owner = me
        self.depth += depth

    def wait(self, timeout: float | None = None) -> bool:
        assert self.owner is self.turns.now_running, "waits without the lock"
        depth, self.depth, self.owner = self.depth, 0, None
        ticket = [False]
        self.waiting.append(ticket)
        try:
            self.turns.wait(lambda: ticket[0], timeout)
        finally:
            self.waiting = [each for each in self.waiting if each is not ticket]
            self._get(depth)
        return ticket[0]

    def wait_for(self, look: Callable[[], bool]) -> None:
        while not look():
            self.wait()

    def notify_all(self) -> None:
        assert self.owner is self.turns.now_running, "notifies without the lock"
        for ticket in self.waiting:
            ticket[0] = True


class _Event:
    def __init__(self, turns: Turns) -> None:
        self.turns, self.is_on = turns, False

    def is_set(self) -> bool:
        return self.is_on

    def set(self) -> None:
        self.is_on = True
        self.turns.pause()


class Turns:
    """One run. ``often`` is the chance that a line of a watched file hands the turn on."""

    def __init__(self, number: int, often: float, *watched: Any) -> None:
        self.random, self.often, self.clock = random.Random(number), often, 0.0  # noqa: S311 - only the order
        self.files = {module.__file__ for module in watched}
        self.broken: list[str] = []
        self.stuck: str | None = None
        self.now_running = _Thread(self, lambda: None, name="caller")
        self.threads = [self.now_running]
        self.threading = SimpleNamespace(
            Condition=lambda: _Condition(self), Event=lambda: _Event(self),
            Thread=lambda **options: _Thread(self, **options))
        self.time = SimpleNamespace(
            monotonic=lambda: self.clock, time_ns=time.time_ns, clock_gettime_ns=time.clock_gettime_ns, sleep=time.sleep)

    def trace(self, frame: Any, event: str, _: Any) -> Any:
        if event == "call":
            return self.trace if frame.f_code.co_filename in self.files else None
        if event == "line" and self.random.random() < self.often:
            self.pause()
        return self.trace

    def pause(self) -> None:
        """Let another thread run, or go on."""
        self.wait(lambda: True)

    def wait(self, look: Callable[[], bool], timeout: float | None = None) -> None:
        """Give the turn away until ``look`` is true or the time is over."""
        me = self.now_running
        me.look, me.until = look, None if timeout is None else self.clock + timeout
        if self.stuck is None:
            following = self._choose()
            if following is not me:
                self._give(following)
                me.go.acquire()
        if self.stuck is not None:
            raise Stuck(self.stuck)

    def hand_on(self) -> None:
        """Give the turn away for good."""
        if self.threads:
            self._give(self._choose())

    def _give(self, following: _Thread) -> None:
        self.now_running = following
        following.go.release()

    def _choose(self) -> _Thread:
        ready = [each for each in self.threads if each.look()
                 or (each.until is not None and each.until <= self.clock)]
        if ready:
            return self.random.choice(ready)
        ends = [each for each in self.threads if each.until is not None]
        if ends:
            first = min(ends, key=lambda each: each.until or 0.0)
            self.clock = first.until or 0.0
            return first
        frames = sys._current_frames()
        self.stuck = "nobody can go on:\n" + "\n".join(
            f"{each.name}\n" + "".join(traceback.format_stack(frames[each.real.ident or threading.main_thread().ident])[-5:])
            for each in self.threads if (each.real.ident or threading.main_thread().ident) in frames)
        return self.threads[0]

    def __enter__(self) -> Turns:
        self._before = sys.gettrace()
        sys.settrace(self.trace)
        return self

    def __exit__(self, *_: object) -> None:
        sys.settrace(self._before)
