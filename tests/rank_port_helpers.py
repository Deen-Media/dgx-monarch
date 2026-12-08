"""A port for a test's ranks, picked again when another process takes it first.

A test picks a free port by binding port 0 and closing that socket; rank 0
binds the port later, in its own process. In between, any other process on
the machine may take it, and rank 0 then fails with EADDRINUSE: a whole suite
went red that way on port 45697. ``run_ranks`` starts every rank again on a
new port when a rank lost the port; ``with_free_port`` does the same for a
store this process binds itself. Any other failure ends the test as before.
"""
from __future__ import annotations

import socket
import subprocess
from collections.abc import Callable, Sequence
from typing import TypeVar

ATTEMPTS = 3
_T = TypeVar("_T")


def free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def lost_the_port(text: str) -> bool:
    """Whether an error says the port was taken (torch's TCPStore, Python's socket)."""
    lowered = text.lower()
    return "eaddrinuse" in lowered or "address already in use" in lowered


def run_ranks(argv_for: Callable[[str], Sequence[Sequence[str]]], *, env: dict[str, str],
              timeout: float) -> list[str]:
    """Each rank's stdout, in rank order; a rank that fails for another reason fails the test.

    ``argv_for`` gets the port as text and returns one command line per rank.
    A rank that fails ends the wait at once: the others are killed, and on a
    lost port every rank starts again on a new one.
    """
    for attempt in range(ATTEMPTS):
        ranks = [subprocess.Popen(list(argv), env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
                 for argv in argv_for(str(free_port()))]
        outputs: list[str] = []
        failure: tuple[int, int, str] | None = None
        try:
            for index, process in enumerate(ranks):
                out, err = process.communicate(timeout=timeout)  # a rank left waiting in a collective ends here
                if process.returncode != 0:
                    failure = (index, process.returncode, err)
                    break
                outputs.append(out)
        finally:
            for process in ranks:
                if process.poll() is None:
                    process.kill()
                    process.communicate()
        if failure is None:
            return outputs
        index, code, err = failure
        if not (lost_the_port(err) and attempt + 1 < ATTEMPTS):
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
