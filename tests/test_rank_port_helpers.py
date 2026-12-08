"""A rank set or a store whose port another process took starts again on a new port."""
from __future__ import annotations

import socket
import sys
import time

import pytest

import rank_port_helpers

_BIND = "import socket, sys; s = socket.socket(); s.bind(('127.0.0.1', int(sys.argv[1]))); print('bound')"


def test_ranks_start_again_on_a_new_port_when_one_lost_theirs(monkeypatch):
    with socket.socket() as taken:
        taken.bind(("127.0.0.1", 0))
        taken.listen(1)
        ports = [taken.getsockname()[1], rank_port_helpers.free_port()]
        monkeypatch.setattr(rank_port_helpers, "free_port", lambda: ports.pop(0))
        outputs = rank_port_helpers.run_ranks(
            lambda port: [[sys.executable, "-c", _BIND, port]], env={"PATH": "/usr/bin:/bin"}, timeout=60)
    assert outputs == ["bound\n"] and ports == []


def test_a_rank_that_fails_otherwise_fails_the_test_at_once_and_ends_the_others():
    """One attempt only: starting again on any failure would let a flaky real fault pass later."""
    started = time.monotonic()
    attempts: list[str] = []

    def ranks_on(port: str) -> list[list[str]]:
        attempts.append(port)
        return [[sys.executable, "-c", "import sys; sys.stderr.write('no port problem'); sys.exit(3)"],
                [sys.executable, "-c", "import time; time.sleep(60)"]]

    with pytest.raises(AssertionError, match="rank 0 exited 3: no port problem"):
        rank_port_helpers.run_ranks(ranks_on, env={"PATH": "/usr/bin:/bin"}, timeout=60)
    assert len(attempts) == 1
    assert time.monotonic() - started < 30


def test_a_port_lost_on_every_attempt_fails_the_test(monkeypatch):
    with socket.socket() as taken:
        taken.bind(("127.0.0.1", 0))
        taken.listen(1)
        monkeypatch.setattr(rank_port_helpers, "free_port", lambda: taken.getsockname()[1])
        with pytest.raises(AssertionError, match=r"(?s)rank 0 exited 1: .*Address already in use"):
            rank_port_helpers.run_ranks(
                lambda port: [[sys.executable, "-c", _BIND, port]], env={"PATH": "/usr/bin:/bin"}, timeout=60)


def test_a_store_this_process_binds_takes_a_new_port_when_its_first_is_lost():
    tried: list[int] = []

    def bind(port: int) -> str:
        tried.append(port)
        if len(tried) == 1:
            raise RuntimeError("The server socket has failed to listen ... name: EADDRINUSE")
        return "store"

    port, store = rank_port_helpers.with_free_port(bind)
    assert store == "store" and port == tried[1] and len(tried) == 2


def test_a_store_that_fails_otherwise_binds_once():
    """Any other error ends the test on its one attempt."""
    tried: list[int] = []

    def bind(port: int) -> str:
        tried.append(port)
        raise RuntimeError("other")

    with pytest.raises(RuntimeError, match="other"):
        rank_port_helpers.with_free_port(bind)
    assert len(tried) == 1
