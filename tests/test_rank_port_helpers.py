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


@pytest.mark.parametrize("fail_on", [1, 2], ids=["second-launch", "last-launch"])
def test_run_ranks_reaps_earlier_children_when_a_later_launch_fails(monkeypatch, fail_on):
    """A Popen error on rank 1 or the last rank must kill and reap every started child before raising."""
    import subprocess

    started: list[object] = []

    class FakeProc:
        def __init__(self, idx: int) -> None:
            self.idx = idx
            self.returncode: int | None = None
            self.killed = False
            self.communicated = 0

        def poll(self) -> int | None:
            return self.returncode

        def kill(self) -> None:
            self.killed = True
            self.returncode = -9

        def communicate(self, timeout: float | None = None) -> tuple[str, str]:
            self.communicated += 1
            if self.returncode is None:
                self.returncode = 0
            return "", ""

        def wait(self, timeout: float | None = None) -> int:
            return self.returncode or 0

    def fake_popen(argv, **_kwargs):
        idx = len(started)
        if idx == fail_on:
            raise BlockingIOError(11, "Resource temporarily unavailable")
        proc = FakeProc(idx)
        started.append(proc)
        return proc

    monkeypatch.setattr(subprocess, "Popen", fake_popen)
    with pytest.raises(BlockingIOError):
        rank_port_helpers.run_ranks(
            lambda port: [["rank", str(i), port] for i in range(3)],
            env={"PATH": "/usr/bin:/bin"},
            timeout=10.0,
        )
    assert len(started) == fail_on
    assert all(proc.killed and proc.communicated >= 1 and proc.returncode == -9 for proc in started)


@pytest.mark.parametrize("failure_kind", ("timeout", "oserror"))
def test_run_ranks_reaps_all_children_on_communicate_error_and_timeout(monkeypatch, failure_kind):
    """Both a TimeoutExpired and an unexpected communicate error reap every started rank."""
    import subprocess

    failure_exc: BaseException = (
        subprocess.TimeoutExpired(["rank"], 1.0) if failure_kind == "timeout" else OSError("pipe broken")
    )
    started: list[object] = []
    deadlines: list[float] = []

    import threading

    class FakeProc:
        def __init__(self, idx: int) -> None:
            self.idx = idx
            self.returncode: int | None = None
            self.killed = False
            self.reaped = False
            self.unblock = threading.Event()

        def poll(self) -> int | None:
            return self.returncode

        def kill(self) -> None:
            self.killed = True
            self.returncode = -9
            self.unblock.set()

        def communicate(self, timeout: float | None = None) -> tuple[str, str]:
            if not self.killed:
                if timeout is not None:
                    deadlines.append(timeout)
                if self.idx == 0:
                    raise failure_exc
                self.unblock.wait(timeout=timeout if timeout is not None else 5.0)
                if not self.killed:
                    raise subprocess.TimeoutExpired(["rank", str(self.idx)], timeout or 0.0)
            self.reaped = True
            return "", ""

        def wait(self, timeout: float | None = None) -> int:
            self.reaped = True
            return self.returncode or 0

    def fake_popen(argv, **_kw):
        proc = FakeProc(len(started))
        started.append(proc)
        return proc

    monkeypatch.setattr(subprocess, "Popen", fake_popen)
    with pytest.raises(type(failure_exc)):
        rank_port_helpers.run_ranks(
            lambda port: [["rank", str(i), port] for i in range(3)],
            env={"PATH": "/usr/bin:/bin"},
            timeout=5.0,
        )
    assert len(started) == 3
    assert all(proc.killed and proc.reaped for proc in started)
    assert deadlines and deadlines[0] <= 5.0


def test_run_ranks_reaps_every_peer_before_retrying_a_lost_port(monkeypatch):
    """Before starting the second attempt on a new port, every child from attempt 0 is killed and reaped."""
    import subprocess
    import threading

    attempts: list[list[object]] = []
    active_at_launch: list[int] = []

    class FakeProc:
        def __init__(self, attempt_idx: int, rank_idx: int) -> None:
            self.attempt_idx = attempt_idx
            self.rank_idx = rank_idx
            self.returncode: int | None = None
            self.killed = False
            self.reaped = False
            self.unblock = threading.Event()

        def poll(self) -> int | None:
            return self.returncode

        def kill(self) -> None:
            self.killed = True
            self.returncode = -9
            self.unblock.set()

        def communicate(self, timeout: float | None = None) -> tuple[str, str]:
            if self.killed:
                self.reaped = True
                return "", ""
            if self.attempt_idx == 0 and self.rank_idx == 0:
                self.returncode = 1
                self.reaped = True
                return "", "OSError: [Errno 98] Address already in use"
            if self.attempt_idx == 0 and self.rank_idx == 1:
                self.unblock.wait(timeout=timeout if timeout is not None else 5.0)
                self.reaped = True
                return "", ""
            self.returncode = 0
            self.reaped = True
            return f"ok-{self.rank_idx}\n", ""

        def wait(self, timeout: float | None = None) -> int:
            self.reaped = True
            return self.returncode or 0

    current_attempt = [-1]

    def argv_for(port: str) -> list[list[str]]:
        current_attempt[0] += 1
        attempts.append([])
        return [["rank", str(i), port] for i in range(2)]

    def fake_popen(_argv, **_kw):
        if current_attempt[0] > 0:
            still_alive = sum(1 for proc in attempts[0] if not proc.reaped or proc.poll() is None)
            active_at_launch.append(still_alive)
        proc = FakeProc(current_attempt[0], len(attempts[-1]))
        attempts[-1].append(proc)
        return proc

    monkeypatch.setattr(subprocess, "Popen", fake_popen)
    outputs = rank_port_helpers.run_ranks(argv_for, env={"PATH": "/usr/bin:/bin"}, timeout=5.0)
    assert outputs == ["ok-0\n", "ok-1\n"]
    assert len(attempts) == 2
    assert attempts[0][1].killed and attempts[0][1].reaped
    assert active_at_launch == [0, 0]


def test_pad_rows_run_ranks_aborts_barrier_and_names_live_rank_on_timeout():
    """A rank blocked outside the barrier leaves its peer waiting; the helper aborts the barrier,
    propagates bounded cleanup and names the live rank explicitly."""
    import threading
    from types import SimpleNamespace

    import pad_rows_comfy_helpers

    release = threading.Event()
    peer_unblocked = threading.Event()
    started = threading.Event()
    barrier = threading.Barrier(2)
    harness = SimpleNamespace(fabric=SimpleNamespace(barrier=barrier))

    def worker(rank: int):
        if rank == 0:
            started.set()
            release.wait(timeout=10.0)
            return "late"
        started.wait(timeout=5.0)
        try:
            barrier.wait(timeout=10.0)
        except threading.BrokenBarrierError:
            peer_unblocked.set()
            raise
        return "unreachable"

    try:
        with pytest.raises(AssertionError, match=r"rank thread\(s\) did not finish.*: \[0\]$") as raised:
            pad_rows_comfy_helpers.run_ranks(harness, [0, 1], worker, timeout_s=0.15)
        assert peer_unblocked.wait(timeout=2.0), "waiting peer was not unblocked by barrier abort"
        assert "did not finish" in str(raised.value)
    finally:
        release.set()


def test_pad_rows_run_ranks_propagates_first_non_barrier_error():
    """A real rank error must propagate instead of being masked by a peer's BrokenBarrierError."""
    import threading
    from types import SimpleNamespace

    import pad_rows_comfy_helpers

    entered_barrier = threading.Event()
    barrier = threading.Barrier(2)
    harness = SimpleNamespace(fabric=SimpleNamespace(barrier=barrier))

    def worker(rank: int):
        if rank == 0:
            entered_barrier.set()
            barrier.wait(timeout=5.0)
            return "peer"
        assert entered_barrier.wait(timeout=5.0)
        raise ValueError("rank 1 boom")

    with pytest.raises(ValueError, match="rank 1 boom"):
        pad_rows_comfy_helpers.run_ranks(harness, [0, 1], worker, timeout_s=5.0)


def test_run_ranks_captures_late_rank_bind_loss_and_unrelated_error_while_rank0_hangs(monkeypatch):
    """A hanging rank 0 must not hide rank 1's EADDRINUSE retry or unrelated stderr failure."""
    import subprocess
    import threading

    # Case 1: rank 0 hangs while rank 1 exits with EADDRINUSE -> retries immediately and succeeds.
    attempt_idx = [-1]
    killed_rank0 = threading.Event()
    procs_by_attempt: list[list[object]] = []

    class FakeLateBindProc:
        def __init__(self, att: int, idx: int) -> None:
            self.att = att
            self.idx = idx
            self.returncode: int | None = None
            self.killed = False
            self.unblock = threading.Event()

        def poll(self) -> int | None:
            return self.returncode

        def kill(self) -> None:
            self.killed = True
            self.returncode = -9
            if self.att == 0 and self.idx == 0:
                killed_rank0.set()
            self.unblock.set()

        def communicate(self, timeout: float | None = None) -> tuple[str, str]:
            if self.att == 0 and self.idx == 0:
                self.unblock.wait(timeout=timeout if timeout is not None else 5.0)
                if not self.killed:
                    raise subprocess.TimeoutExpired(["rank", "0"], timeout or 0.0)
                return "", ""
            if self.att == 0 and self.idx == 1:
                self.returncode = 1
                return "", "RuntimeError: EADDRINUSE on late rank 1"
            self.returncode = 0
            return f"ok-{self.idx}\n", ""

        def wait(self, timeout: float | None = None) -> int:
            return self.returncode or 0

    def argv_for(port: str) -> list[list[str]]:
        attempt_idx[0] += 1
        procs_by_attempt.append([])
        return [["rank", str(i), port] for i in range(2)]

    def fake_popen(_argv, **_kw):
        proc = FakeLateBindProc(attempt_idx[0], len(procs_by_attempt[-1]))
        procs_by_attempt[-1].append(proc)
        return proc

    monkeypatch.setattr(subprocess, "Popen", fake_popen)
    outputs = rank_port_helpers.run_ranks(argv_for, env={"PATH": "/usr/bin:/bin"}, timeout=10.0)
    assert outputs == ["ok-0\n", "ok-1\n"]
    assert len(procs_by_attempt) == 2
    assert killed_rank0.is_set()

    # Case 2: rank 0 hangs while rank 1 exits with an unrelated error -> surfaces rank 1 stderr.
    unrel_procs: list[object] = []

    class FakeLateUnrelatedProc:
        def __init__(self, idx: int) -> None:
            self.idx = idx
            self.returncode: int | None = None
            self.killed = False
            self.unblock = threading.Event()

        def poll(self) -> int | None:
            return self.returncode

        def kill(self) -> None:
            self.killed = True
            self.returncode = -9
            self.unblock.set()

        def communicate(self, timeout: float | None = None) -> tuple[str, str]:
            if self.idx == 0:
                self.unblock.wait(timeout=timeout if timeout is not None else 5.0)
                if not self.killed:
                    raise subprocess.TimeoutExpired(["rank", "0"], timeout or 0.0)
                return "", ""
            self.returncode = 7
            return "", "late rank 1 exploded with distinct stderr"

        def wait(self, timeout: float | None = None) -> int:
            return self.returncode or 0

    monkeypatch.setattr(
        subprocess, "Popen",
        lambda _argv, **_kw: unrel_procs.append(FakeLateUnrelatedProc(len(unrel_procs))) or unrel_procs[-1],
    )
    with pytest.raises(AssertionError, match=r"rank 1 exited 7.*distinct stderr"):
        rank_port_helpers.run_ranks(
            lambda port: [["rank", str(i), port] for i in range(2)],
            env={"PATH": "/usr/bin:/bin"},
            timeout=10.0,
        )
    assert unrel_procs[0].killed


def test_run_ranks_refuses_retry_when_cleanup_leaves_unreaped_child(monkeypatch):
    """If killing and reaping a peer fails, run_ranks raises instead of starting a retry attempt."""
    import subprocess

    attempts_seen = 0

    class StuckUnreapableProc:
        def __init__(self, idx: int) -> None:
            self.idx = idx
            self.returncode: int | None = None

        def poll(self) -> int | None:
            return self.returncode

        def kill(self) -> None:
            if self.idx == 1:
                raise PermissionError("cannot kill peer")
            self.returncode = -9

        def communicate(self, timeout: float | None = None) -> tuple[str, str]:
            if self.idx == 0:
                self.returncode = 1
                return "", "EADDRINUSE"
            raise subprocess.TimeoutExpired(["rank", "1"], timeout or 0.0)

        def wait(self, timeout: float | None = None) -> int:
            raise subprocess.TimeoutExpired(["rank", "1"], timeout or 0.0)

    def argv_for(port: str) -> list[list[str]]:
        nonlocal attempts_seen
        attempts_seen += 1
        return [["rank", str(i), port] for i in range(2)]

    spawn_idx = [0]

    def fake_popen(_argv, **_kw):
        idx = spawn_idx[0]
        spawn_idx[0] += 1
        return StuckUnreapableProc(idx)

    monkeypatch.setattr(subprocess, "Popen", fake_popen)
    with pytest.raises(RuntimeError, match="failed to reap child rank"):
        rank_port_helpers.run_ranks(argv_for, env={"PATH": "/usr/bin:/bin"}, timeout=0.2)
    assert attempts_seen == 1


def test_run_ranks_does_not_retry_when_unrelated_failure_occurs_beside_bind_loss(monkeypatch):
    """If rank 0 fails with a real error while rank 1 reports EADDRINUSE simultaneously,
    the unrelated failure wins and no retry conceals it."""
    import subprocess
    import threading

    attempts_seen = 0
    both_ready = threading.Barrier(2)

    class SimultaneousFailProc:
        def __init__(self, idx: int) -> None:
            self.idx = idx
            self.returncode: int | None = None

        def poll(self) -> int | None:
            return self.returncode

        def kill(self) -> None:
            self.returncode = -9

        def communicate(self, timeout: float | None = None) -> tuple[str, str]:
            self.returncode = 1
            both_ready.wait(timeout=5.0)
            if self.idx == 0:
                return "", "AssertionError: genuine rank 0 failure"
            return "", "RuntimeError: EADDRINUSE on rank 1"

        def wait(self, timeout: float | None = None) -> int:
            return self.returncode or 0

    def argv_for(port: str) -> list[list[str]]:
        nonlocal attempts_seen
        attempts_seen += 1
        return [["rank", str(i), port] for i in range(2)]

    spawn_idx = [0]

    def fake_popen(_argv, **_kw):
        idx = spawn_idx[0]
        spawn_idx[0] += 1
        return SimultaneousFailProc(idx)

    monkeypatch.setattr(subprocess, "Popen", fake_popen)
    with pytest.raises(AssertionError, match="genuine rank 0 failure"):
        rank_port_helpers.run_ranks(argv_for, env={"PATH": "/usr/bin:/bin"}, timeout=5.0)
    assert attempts_seen == 1


def test_pad_rows_run_ranks_does_not_mask_live_rank_behind_expected_error():
    """An expected error on rank 0 must not hide a rank 1 thread that stays alive past the deadline."""
    import threading
    from types import SimpleNamespace

    import pad_rows_comfy_helpers

    release = threading.Event()
    entered = threading.Event()
    barrier = threading.Barrier(2)
    harness = SimpleNamespace(fabric=SimpleNamespace(barrier=barrier))

    def worker(rank: int):
        if rank == 1:
            entered.set()
            release.wait(timeout=10.0)
            return "stuck"
        assert entered.wait(timeout=5.0)
        raise ValueError("expected rank 0 error")

    try:
        with pytest.raises(AssertionError, match=r"rank thread\(s\) did not finish.*: \[1\]$") as raised:
            pad_rows_comfy_helpers.run_ranks(harness, [0, 1], worker, timeout_s=0.15)
        assert isinstance(raised.value.__cause__, ValueError)
        assert "expected rank 0 error" in str(raised.value.__cause__)
    finally:
        release.set()


@pytest.mark.parametrize("exit_code,peer_stderr", [
    (7, ""),
    (-6, ""),
    (-6, "RuntimeError: EADDRINUSE before abort"),
])
def test_run_ranks_preserves_peer_exit_between_poll_and_kill(monkeypatch, exit_code, peer_stderr):
    """If a peer exits with a positive code or non-SIGKILL signal between poll() and kill()
    (even with bind-marker stderr on a signal crash), cleanup does not suppress it or allow retry."""
    import subprocess
    import threading

    attempts_seen = 0
    release_rank1 = threading.Event()

    class RaceExitProc:
        def __init__(self, idx: int) -> None:
            self.idx = idx
            self.returncode: int | None = None

        def poll(self) -> int | None:
            return self.returncode

        def kill(self) -> None:
            # Simulate rank 1 having exited on its own with exit_code right as kill() fires.
            if self.idx == 1 and self.returncode is None:
                self.returncode = exit_code
                release_rank1.set()

        def communicate(self, timeout: float | None = None) -> tuple[str, str]:
            if self.idx == 0:
                self.returncode = 1
                return "", "RuntimeError: EADDRINUSE on rank 0"
            release_rank1.wait(timeout=5.0)
            return "", peer_stderr

        def wait(self, timeout: float | None = None) -> int:
            return self.returncode or 0

    def argv_for(port: str) -> list[list[str]]:
        nonlocal attempts_seen
        attempts_seen += 1
        return [["rank", str(i), port] for i in range(2)]

    spawn_idx = [0]

    def fake_popen(_argv, **_kw):
        idx = spawn_idx[0]
        spawn_idx[0] += 1
        return RaceExitProc(idx)

    monkeypatch.setattr(subprocess, "Popen", fake_popen)
    with pytest.raises(AssertionError, match=rf"rank 1 exited {exit_code}:"):
        rank_port_helpers.run_ranks(argv_for, env={"PATH": "/usr/bin:/bin"}, timeout=5.0)
    assert attempts_seen == 1


def test_run_ranks_reconciles_nonzero_exit_after_watcher_timeout(monkeypatch):
    """If a rank watcher hits TimeoutExpired (e.g. inherited pipe) while the child itself exited
    nonzero, post-reap reconciliation catches the exit and refuses bind-loss retry."""
    import subprocess

    attempts_seen = 0

    class TimedOutWatcherNonzeroProc:
        def __init__(self, idx: int) -> None:
            self.idx = idx
            self.returncode: int | None = None

        def poll(self) -> int | None:
            return self.returncode

        def kill(self) -> None:
            if self.idx == 1 and self.returncode is None:
                self.returncode = 2

        def communicate(self, timeout: float | None = None) -> tuple[str, str]:
            if self.idx == 0:
                self.returncode = 1
                return "", "RuntimeError: EADDRINUSE on rank 0"
            self.returncode = 2
            raise subprocess.TimeoutExpired(["rank", "1"], timeout or 0.0)

        def wait(self, timeout: float | None = None) -> int:
            return self.returncode or 0

    def argv_for(port: str) -> list[list[str]]:
        nonlocal attempts_seen
        attempts_seen += 1
        return [["rank", str(i), port] for i in range(2)]

    spawn_idx = [0]

    def fake_popen(_argv, **_kw):
        idx = spawn_idx[0]
        spawn_idx[0] += 1
        return TimedOutWatcherNonzeroProc(idx)

    monkeypatch.setattr(subprocess, "Popen", fake_popen)
    with pytest.raises(AssertionError, match=r"rank 1 exited 2:"):
        rank_port_helpers.run_ranks(argv_for, env={"PATH": "/usr/bin:/bin"}, timeout=0.5)
    assert attempts_seen == 1


def test_pad_rows_run_ranks_cleans_up_started_threads_on_partial_start_failure(monkeypatch):
    """If Thread.start() raises for a later rank, the barrier is aborted and earlier threads join cleanly."""
    import threading
    from types import SimpleNamespace

    import pad_rows_comfy_helpers

    rank0_entered = threading.Event()
    rank0_done = threading.Event()
    started_threads: list[threading.Thread] = []
    barrier = threading.Barrier(2)
    harness = SimpleNamespace(fabric=SimpleNamespace(barrier=barrier))

    def worker(rank: int):
        assert rank == 0
        rank0_entered.set()
        try:
            barrier.wait(timeout=10.0)
        finally:
            rank0_done.set()

    real_start = threading.Thread.start

    def fail_second_start(self):
        if self.name == "rank-1":
            assert rank0_entered.wait(timeout=5.0)
            raise RuntimeError("cannot start rank-1 thread")
        started_threads.append(self)
        return real_start(self)

    monkeypatch.setattr(threading.Thread, "start", fail_second_start)
    with pytest.raises(RuntimeError, match="cannot start rank-1 thread"):
        pad_rows_comfy_helpers.run_ranks(harness, [0, 1], worker, timeout_s=5.0)
    assert barrier.broken
    assert rank0_done.is_set()
    assert len(started_threads) == 1 and not started_threads[0].is_alive()
