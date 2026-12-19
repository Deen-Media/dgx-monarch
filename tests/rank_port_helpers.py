"""A port for a test's ranks, picked again when another process takes it first.

A test picks a free port by binding port 0 and closing that socket; rank 0
binds the port later, in its own process. In between, any other process on
the machine may take it, and rank 0 then fails with EADDRINUSE: a whole suite
went red that way on port 45697. ``run_ranks`` starts every rank again on a
new port when a rank lost the port; ``with_free_port`` does the same for a
store this process binds itself. Any other failure ends the test as before.
"""
from __future__ import annotations

import signal
import socket
import subprocess
import threading
import time
from collections.abc import Callable, Sequence
from typing import TypeVar

ATTEMPTS = 3
_T = TypeVar("_T")
_SIGKILL_CODE = -signal.SIGKILL if hasattr(signal, "SIGKILL") else None


def free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def lost_the_port(text: str) -> bool:
    """Whether an error says the port was taken (torch's TCPStore, Python's socket)."""
    lowered = text.lower()
    return "eaddrinuse" in lowered or "address already in use" in lowered


def _reap_all(
    ranks: Sequence[subprocess.Popen[str]],
    watchers: Sequence[threading.Thread] = (),
) -> set[int]:
    """Kill every live child, settle single-reader watchers, reap any un-watched process, and verify none survived.

    Returns the set of rank indices that were still running and killed by cleanup.
    """
    errors: list[tuple[int, str]] = []
    killed_by_us: set[int] = set()
    for index, process in enumerate(ranks):
        try:
            if process.poll() is None:
                killed_by_us.add(index)
                process.kill()
        except Exception as exc:
            errors.append((index, f"kill: {type(exc).__name__}: {exc}"))

    join_deadline = time.monotonic() + 30.0
    for watcher in watchers:
        watcher.join(timeout=max(0.0, join_deadline - time.monotonic()))
    alive_watchers = [index for index, watcher in enumerate(watchers) if watcher.is_alive()]

    watched_count = len(watchers)
    for index, process in enumerate(ranks):
        if index < watched_count:
            try:
                process.wait(timeout=10)
            except Exception as wait_exc:
                errors.append((index, f"wait: {type(wait_exc).__name__}: {wait_exc}"))
        else:
            try:
                process.communicate(timeout=30)
            except Exception as comm_exc:
                try:
                    process.wait(timeout=10)
                except Exception as wait_exc:
                    errors.append(
                        (index, f"reap: {type(comm_exc).__name__}/{type(wait_exc).__name__}: {wait_exc}")
                    )

    still_alive = [index for index, process in enumerate(ranks) if process.poll() is None]
    if still_alive or alive_watchers or errors:
        raise RuntimeError(
            f"failed to reap child rank(s): alive={still_alive}, watchers={alive_watchers}, errors={errors!r}"
        )
    return killed_by_us


def _select_failure(
    finished: dict[int, tuple[str, str, int | None]],
    *,
    ignore_indices: frozenset[int] | set[int] = frozenset(),
) -> tuple[int, int, str] | None:
    """Pick a non-zero rank exit; any unrelated failure takes precedence over a bind conflict.

    Only a cleanup-attributable SIGKILL exit for a rank in ``ignore_indices`` is suppressed;
    positive exits (even with empty stderr) and other signals are always preserved.
    """
    nonzero = [
        (index, code, err)
        for index, (_out, err, code) in sorted(finished.items())
        if code is not None
        and code != 0
        and not (index in ignore_indices and _SIGKILL_CODE is not None and code == _SIGKILL_CODE)
    ]
    if not nonzero:
        return None
    for entry in nonzero:
        if entry[1] < 0 or not lost_the_port(entry[2]):
            return entry
    return nonzero[0]


def _watch_rank(
    idx: int,
    proc: subprocess.Popen[str],
    deadline: float,
    cond: threading.Condition,
    finished: dict[int, tuple[str, str, int | None]],
    exc_by_rank: dict[int, BaseException],
) -> None:
    try:
        remaining = max(0.0, deadline - time.monotonic())
        out, err = proc.communicate(timeout=remaining)
        with cond:
            finished[idx] = (out, err, proc.returncode)
            cond.notify_all()
    except BaseException as exc:
        with cond:
            exc_by_rank[idx] = exc
            cond.notify_all()


def run_ranks(argv_for: Callable[[str], Sequence[Sequence[str]]], *, env: dict[str, str],
              timeout: float) -> list[str]:
    """Each rank's stdout, in rank order; a rank that fails for another reason fails the test.

    ``argv_for`` gets the port as text and returns one command line per rank.
    Ranks are collected concurrently so a late-rank failure or bind loss is
    never hidden behind an earlier hanging rank. Every owned child is killed
    and verified reaped before raising or retrying on a new port.
    """
    for attempt in range(ATTEMPTS):
        ranks: list[subprocess.Popen[str]] = []
        outputs: list[str] = []
        failure: tuple[int, int, str] | None = None
        raised_exc: BaseException | None = None
        watchers: list[threading.Thread] = []
        cond = threading.Condition()
        finished: dict[int, tuple[str, str, int | None]] = {}
        exc_by_rank: dict[int, BaseException] = {}
        killed_by_us: set[int] = set()
        try:
            for argv in argv_for(str(free_port())):
                ranks.append(subprocess.Popen(
                    list(argv), env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                ))
            deadline = time.monotonic() + timeout

            for idx, proc in enumerate(ranks):
                t = threading.Thread(
                    target=_watch_rank,
                    args=(idx, proc, deadline, cond, finished, exc_by_rank),
                    name=f"rank-watch-{idx}",
                    daemon=True,
                )
                t.start()
                watchers.append(t)

            with cond:
                while True:
                    failure = _select_failure(finished)
                    if failure is not None:
                        break
                    non_timeout = [
                        exc_by_rank[i] for i in sorted(exc_by_rank)
                        if not isinstance(exc_by_rank[i], subprocess.TimeoutExpired)
                    ]
                    if non_timeout:
                        raised_exc = non_timeout[0]
                        break
                    if len(finished) == len(ranks):
                        outputs = [finished[i][0] for i in range(len(ranks))]
                        break
                    if len(finished) + len(exc_by_rank) == len(ranks):
                        raised_exc = exc_by_rank[min(exc_by_rank)]
                        break
                    remaining = deadline - time.monotonic()
                    if remaining <= 0.0:
                        if exc_by_rank:
                            raised_exc = exc_by_rank[min(exc_by_rank)]
                        else:
                            raised_exc = subprocess.TimeoutExpired("rank", timeout)
                        break
                    cond.wait(timeout=min(0.25, remaining))
        finally:
            killed_by_us = _reap_all(ranks, watchers)
        non_timeout_settled = [
            exc_by_rank[i] for i in sorted(exc_by_rank)
            if not isinstance(exc_by_rank[i], subprocess.TimeoutExpired)
        ]
        if non_timeout_settled:
            raise non_timeout_settled[0]
        reconciled = dict(finished)
        for idx, proc in enumerate(ranks):
            if idx not in reconciled and proc.returncode is not None:
                reconciled[idx] = ("", "", proc.returncode)
        settled = _select_failure(reconciled, ignore_indices=killed_by_us)
        if settled is not None:
            failure = settled
        if failure is None and raised_exc is not None:
            raise raised_exc
        if failure is None:
            return outputs
        index, code, err = failure
        if not (code > 0 and lost_the_port(err) and attempt + 1 < ATTEMPTS):
            raise AssertionError(f"rank {index} exited {code}: {err[-3000:]}")
    raise AssertionError("unreachable")


def with_free_port(bind: Callable[[int], _T]) -> tuple[int, _T]:
    """Call ``bind`` with a free port, and again with a new one while the port was lost."""
    for attempt in range(ATTEMPTS):
        port = free_port()
        try:
            return port, bind(port)
        except RuntimeError as exc:
            if not lost_the_port(str(exc)) or attempt + 1 == ATTEMPTS:
                raise
    raise AssertionError("unreachable")
