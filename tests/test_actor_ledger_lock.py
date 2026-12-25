"""The actor ledger's writer lock: a read, the holder check and the write are one step.

Two Worker loops that start together must not both find the loop record free.
Each test below writes a ledger under ``tmp_path``; none starts a Worker loop.
"""
from __future__ import annotations

import fcntl
import json
import os
import stat
import subprocess
import sys
import threading
from pathlib import Path

import pytest

from dgx_monarch import worker_proc_id
from dgx_monarch.cli import actor_ledger, actor_ledger_lock

ADDRESS_A = "tcp://192.0.2.1:26600"
ADDRESS_B = "tcp://192.0.2.2:26600"
SRC = str(Path(actor_ledger.__file__).resolve().parents[2])


@pytest.fixture(autouse=True)
def _each_test_starts_with_no_missed_lock(monkeypatch):
    monkeypatch.setattr(actor_ledger_lock, "_MISSED", set())


@pytest.fixture
def warned(monkeypatch):
    lines: list[str] = []
    monkeypatch.setattr(actor_ledger_lock.log, "warning", lambda text, *args: lines.append(text % args))
    return lines


def _ledger(home: Path) -> Path:
    return home / actor_ledger.LEDGER_REL


def _hold(home: Path) -> int:
    """Take the writer lock as another writer would, through a descriptor of its own."""
    _ledger(home).parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(actor_ledger_lock.lock_path(str(_ledger(home))), os.O_RDWR | os.O_CREAT, 0o600)
    fcntl.flock(fd, fcntl.LOCK_EX)
    return fd


def test_two_publishers_that_start_together_cannot_both_find_the_record_free(monkeypatch, tmp_path):
    """Each publisher stops inside its first read until the other reads too, or half a second passes.

    With the lock the second cannot enter its read while the first is between
    its read and its write, so the two never meet there, the second reads the
    first's record, and exactly one holds the record. The first also stops at
    its replace: no other publisher may read while that write is pending.
    """
    monkeypatch.setattr(actor_ledger_lock, "LOCK_WAIT_S", 60.0)
    real_read, real_replace = actor_ledger.read_ledger, os.replace
    both_reading = threading.Barrier(2)
    another_reads = threading.Event()
    parked: list[str] = []
    met: list[str] = []
    first_reads: dict[str, int | None] = {}
    writing: list[str] = []
    read_during_a_write: list[str] = []

    def reading(*args, **kwargs):
        me = threading.current_thread().name
        first = me not in parked
        if first:
            parked.append(me)
            if len(parked) == 2:
                another_reads.set()
            if writing:
                read_during_a_write.append(me)
            try:
                both_reading.wait(timeout=0.5)
                met.append(me)
            except threading.BrokenBarrierError:
                pass
        ledger = real_read(*args, **kwargs)
        if first:
            first_reads[me] = (ledger["loop"] or {}).get("pid")
        return ledger

    def replacing(source, target):
        writing.append(threading.current_thread().name)
        another_reads.wait(0.5)
        try:
            return real_replace(source, target)
        finally:
            writing.clear()

    monkeypatch.setattr(actor_ledger, "read_ledger", reading)
    monkeypatch.setattr(os, "replace", replacing)
    pids = {"a": os.getpid(), "b": os.getppid()}  # two live processes stand for two loops
    published: dict[str, bool] = {}

    def publish(name: str, address: str) -> None:
        published[name] = actor_ledger.publish_loop(
            address, proc_id=f"{name * 16}", loop_pid=pids[name], home=str(tmp_path))

    threads = [threading.Thread(target=publish, args=pair, name=pair[0])
               for pair in (("a", ADDRESS_A), ("b", ADDRESS_B))]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(120)
    assert not any(thread.is_alive() for thread in threads)

    assert met == []  # never two publishers between the read and the write
    assert read_during_a_write == []
    winner, loser = parked
    assert first_reads == {winner: None, loser: pids[winner]}
    assert published == {winner: True, loser: False}
    assert json.loads(_ledger(tmp_path).read_text())["loop"]["pid"] == pids[winner]


_PUBLISHER = """
import sys
from dgx_monarch import worker_proc_id
from dgx_monarch.cli import actor_ledger
for line in sys.stdin:
    done = actor_ledger.publish_loop(sys.argv[1], proc_id=worker_proc_id.current(), home=line.strip())
    print(int(done), flush=True)
"""


def test_two_real_processes_publishing_together_leave_one_holder(tmp_path):
    """Two processes publish into one home at the same moment, thirty homes in a row."""
    script = tmp_path / "publisher.py"
    script.write_text(_PUBLISHER, encoding="utf-8")
    loops = [subprocess.Popen([sys.executable, str(script), address], stdin=subprocess.PIPE,
                              stdout=subprocess.PIPE, text=True, env={**os.environ, "PYTHONPATH": SRC})
             for address in (ADDRESS_A, ADDRESS_B)]
    try:
        for round_ in range(30):
            home = tmp_path / f"home-{round_}"
            for loop in loops:
                loop.stdin.write(f"{home}\n")
            for loop in loops:
                loop.stdin.flush()
            answers = [loop.stdout.readline().strip() for loop in loops]
            assert sorted(answers) == ["0", "1"], (round_, answers)
            holder = loops[answers.index("1")]
            assert json.loads(_ledger(home).read_text())["loop"]["pid"] == holder.pid
    finally:
        for loop in loops:
            loop.kill()
            loop.wait()


def test_a_publisher_whose_wait_runs_out_changes_nothing_and_says_so_once(monkeypatch, tmp_path, warned):
    monkeypatch.setattr(actor_ledger_lock, "LOCK_WAIT_S", 0.0)
    assert actor_ledger.publish_loop(ADDRESS_A, proc_id=worker_proc_id.current(), home=str(tmp_path))
    before = _ledger(tmp_path).read_bytes()
    mark = _ledger(tmp_path).stat().st_mtime_ns
    other = _hold(tmp_path)
    try:
        # A later start of this loop serves a new id; a tick long after is due a heartbeat write.
        assert actor_ledger.publish_loop(ADDRESS_A, proc_id="f" * 16, home=str(tmp_path)) is False
        kept = actor_ledger.tick(ADDRESS_A, home=str(tmp_path), proc_id="f" * 16, now=10.0 ** 10)
        actor_ledger.prune_dead_rows(str(_ledger(tmp_path)))
        assert kept["loop"]["proc_id"] != "f" * 16
        assert _ledger(tmp_path).read_bytes() == before and _ledger(tmp_path).stat().st_mtime_ns == mark
        assert len(warned) == 1 and "another writer holds it" in warned[0]
    finally:
        os.close(other)
    assert actor_ledger.publish_loop(ADDRESS_A, proc_id="f" * 16, home=str(tmp_path)) is True
    assert len(warned) == 1
    other = _hold(tmp_path)
    try:
        actor_ledger.tick(ADDRESS_A, home=str(tmp_path), proc_id="e" * 16)
    finally:
        os.close(other)
    assert len(warned) == 2  # a new miss after a write that took the lock is said again


def test_a_prune_that_cannot_take_the_lock_removes_no_row(monkeypatch, tmp_path):
    monkeypatch.setattr(actor_ledger_lock, "LOCK_WAIT_S", 0.0)
    path = str(_ledger(tmp_path))
    ledger = actor_ledger.read_ledger(path)
    ledger["actors"] = [{"pid": 2 ** 22 + 7, "starttime": 1, "address": ADDRESS_A, "loop_pid": 0,
                         "loop_starttime": 0, "marker": "cmdline", "first_seen": 1.0, "last_seen": 1.0,
                         "orphan_since": None}]
    assert actor_ledger.write_ledger(ledger, path)
    other = _hold(tmp_path)
    try:
        actor_ledger.prune_dead_rows(path)
        assert len(actor_ledger.read_ledger(path)["actors"]) == 1
    finally:
        os.close(other)
    actor_ledger.prune_dead_rows(path)
    assert actor_ledger.read_ledger(path)["actors"] == []


@pytest.mark.parametrize("park", ["read", "write"], ids=["at-its-read", "at-its-write"])
def test_a_publish_during_a_prune_waits_for_its_write_and_keeps_the_record(monkeypatch, tmp_path, park):
    """A sweep's prune stops while a new loop publishes: just after its read, or as it enters its write.

    The ledger names a loop that has exited and the row of an exited actor, so
    the prune has a row to remove and the new loop may take the record. The
    prune holds the lock from before its read until after its write, so the
    publish meets the lock, waits for the prune's write and then takes the
    record. A prune that read before it took the lock, or left the lock
    before it wrote, would let the publish land first and would then write
    the exited loop back over it. The prune goes on only once the publish has
    met the lock or ended, so no timing decides the order.
    """
    monkeypatch.setattr(actor_ledger_lock, "LOCK_WAIT_S", 60.0)
    path = str(_ledger(tmp_path))
    gone = 2 ** 22 + 7  # above the largest pid Linux hands out: no process has it
    ledger = actor_ledger.read_ledger(path)
    ledger["loop"] = {"pid": gone, "starttime": 1, "address": ADDRESS_A, "proc_id": "a" * 16}
    ledger["actors"] = [{"pid": gone + 1, "starttime": 1, "address": ADDRESS_A, "loop_pid": gone,
                         "loop_starttime": 1, "marker": "cmdline", "first_seen": 1.0, "last_seen": 1.0,
                         "orphan_since": None}]
    assert actor_ledger.write_ledger(ledger, path)
    real_read, real_write, real_flock = actor_ledger.read_ledger, actor_ledger.write_ledger, fcntl.flock
    prune_parked = threading.Event()
    publisher_moved = threading.Event()  # the publish met the held lock, or it ended
    met_the_lock: list[str] = []
    prune_waited_out: list[str] = []

    def park_the_prune_once() -> None:
        if threading.current_thread().name == "prune" and not prune_parked.is_set():
            prune_parked.set()
            if not publisher_moved.wait(60):
                prune_waited_out.append("prune")

    def reading(*args, **kwargs):
        read = real_read(*args, **kwargs)
        park_the_prune_once()
        return read

    def writing(*args, **kwargs):
        park_the_prune_once()
        return real_write(*args, **kwargs)

    def flocking(fd, operation):
        try:
            return real_flock(fd, operation)
        except BlockingIOError:
            if threading.current_thread().name == "publisher":
                met_the_lock.append("publisher")
                publisher_moved.set()
            raise

    if park == "read":
        monkeypatch.setattr(actor_ledger, "read_ledger", reading)
    else:
        monkeypatch.setattr(actor_ledger, "write_ledger", writing)
    monkeypatch.setattr(fcntl, "flock", flocking)
    published: dict[str, bool] = {}

    def publish() -> None:
        try:
            published["new"] = actor_ledger.publish_loop(ADDRESS_B, proc_id="b" * 16, path=path)
        finally:
            publisher_moved.set()

    prune = threading.Thread(target=actor_ledger.prune_dead_rows, args=(path,), name="prune")
    prune.start()
    assert prune_parked.wait(60)
    publisher = threading.Thread(target=publish, name="publisher")
    publisher.start()
    for thread in (prune, publisher):
        thread.join(120)
    assert not any(thread.is_alive() for thread in (prune, publisher))

    record = json.loads(_ledger(tmp_path).read_text())
    # The loop the record names, beside what the publish read: never the exited loop after a True.
    assert (record["loop"]["pid"], published) == (os.getpid(), {"new": True})
    assert record["loop"]["proc_id"] == "b" * 16
    assert all(row["pid"] != gone + 1 for row in record["actors"])
    assert met_the_lock and prune_waited_out == []  # the publish waited on the prune's lock


def test_a_prune_with_no_ledger_creates_nothing_and_says_nothing(tmp_path, warned):
    """A sweep on a host that never ran a loop leaves its home as it found it."""
    home = tmp_path / "home"
    home.mkdir()
    actor_ledger.prune_dead_rows(str(_ledger(home)))
    assert list(home.iterdir()) == [] and warned == []


def test_a_lock_file_that_does_not_open_stops_the_write(monkeypatch, tmp_path, warned):
    assert actor_ledger.publish_loop(ADDRESS_A, proc_id=worker_proc_id.current(), home=str(tmp_path))
    lock = Path(actor_ledger_lock.lock_path(str(_ledger(tmp_path))))
    lock.unlink()
    lock.symlink_to(tmp_path / "elsewhere")  # never followed
    assert actor_ledger.publish_loop(ADDRESS_A, proc_id="f" * 16, home=str(tmp_path)) is False
    assert not (tmp_path / "elsewhere").exists()
    assert len(warned) == 1 and "does not open" in warned[0]


_HOLDER = """
import fcntl, os, sys, time
fd = os.open(sys.argv[1], os.O_RDWR | os.O_CREAT, 0o600)
fcntl.flock(fd, fcntl.LOCK_EX)
print("held", flush=True)
time.sleep(600)
"""


def test_a_killed_holders_lock_does_not_block_the_next_writer(monkeypatch, tmp_path):
    monkeypatch.setattr(actor_ledger_lock, "LOCK_WAIT_S", 0.0)
    _ledger(tmp_path).parent.mkdir(parents=True)
    holder = subprocess.Popen(
        [sys.executable, "-c", _HOLDER, actor_ledger_lock.lock_path(str(_ledger(tmp_path)))],
        stdout=subprocess.PIPE, text=True)
    try:
        assert holder.stdout.readline().strip() == "held"
        assert actor_ledger.publish_loop(ADDRESS_A, proc_id=worker_proc_id.current(), home=str(tmp_path)) is False
        assert not _ledger(tmp_path).exists()
    finally:
        holder.kill()
        holder.wait()
    assert actor_ledger.publish_loop(ADDRESS_A, proc_id=worker_proc_id.current(), home=str(tmp_path)) is True


def test_a_process_forked_while_the_lock_is_held_does_not_keep_it(monkeypatch, tmp_path):
    """A fork shares the open lock file; the writer unlocks it, so the child's copy holds nothing."""
    import signal
    import time
    import warnings

    monkeypatch.setattr(actor_ledger_lock, "LOCK_WAIT_S", 0.0)
    target = str(_ledger(tmp_path))
    child = 0
    try:
        with actor_ledger_lock.writer_lock(target) as held:
            assert held
            with warnings.catch_warnings():  # Python warns of a fork with threads; the copy only sleeps
                warnings.simplefilter("ignore", DeprecationWarning)
                child = os.fork()
            if child == 0:  # the copy: it keeps every descriptor open and does nothing else
                try:
                    time.sleep(600)
                finally:
                    os._exit(0)
        with actor_ledger_lock.writer_lock(target) as again:
            assert again
    finally:
        if child:
            os.kill(child, signal.SIGKILL)
            os.waitpid(child, 0)


def test_the_lock_file_is_private_stays_and_is_no_leftover(tmp_path):
    """Beside the ledger, mode 0600, never removed, and not a temporary file the write sweep judges."""
    value = worker_proc_id.current()
    assert actor_ledger.publish_loop(ADDRESS_A, proc_id=value, home=str(tmp_path))
    folder = _ledger(tmp_path).parent
    lock = folder / "actor-procs.json.lock"
    assert sorted(entry.name for entry in folder.iterdir()) == ["actor-procs.json", lock.name]
    assert stat.S_IMODE(lock.stat().st_mode) == 0o600 and lock.stat().st_size == 0
    inode = lock.stat().st_ino
    actor_ledger.tick(ADDRESS_A, home=str(tmp_path), proc_id=value, now=10.0 ** 10)
    actor_ledger.prune_dead_rows(str(_ledger(tmp_path)))
    assert actor_ledger.sweep_dead_temps(str(_ledger(tmp_path))) == 0
    assert lock.stat().st_ino == inode


def test_a_reader_takes_no_lock(monkeypatch, tmp_path):
    value = worker_proc_id.current()
    assert actor_ledger.publish_loop(ADDRESS_A, proc_id=value, home=str(tmp_path))
    monkeypatch.setattr(fcntl, "flock", lambda *_a: pytest.fail("a reader asked for the lock"))
    assert actor_ledger.read_ledger(home=str(tmp_path))["loop"]["proc_id"] == value


@pytest.mark.parametrize("op", ["prune", "tick"], ids=["prune-dead-rows", "tracker-tick"])
def test_prune_and_tick_hold_one_lock_across_read_and_write(monkeypatch, tmp_path, op):
    """Park prune or tick immediately after its first unlock until a replacement publish finishes.

    No lock contention is needed: with one writer lock spanning read through write,
    the write has already landed before the first unlock, so the replacement loop
    wins and stays on disk. A split-lock mutant that unlocks between read and write
    resumes after publish_loop and overwrites the replacement loop with the stale read.
    """
    path = str(_ledger(tmp_path))
    gone = 2 ** 22 + 7  # above Linux PID_MAX_LIMIT: no live process has it
    initial = actor_ledger.read_ledger(path)
    initial["loop"] = {"pid": gone, "starttime": 1, "address": ADDRESS_A, "proc_id": "a" * 16}
    initial["actors"] = [{
        "pid": gone + 1, "starttime": 1, "address": ADDRESS_A, "loop_pid": gone,
        "loop_starttime": 1, "marker": "cmdline", "first_seen": 1.0, "last_seen": 1.0,
        "orphan_since": None,
    }]
    assert actor_ledger.write_ledger(initial, path)

    real_flock = fcntl.flock
    first_unlock = threading.Event()
    publish_done = threading.Event()
    unlocks: list[str] = []

    def hooked_flock(fd: int, operation: int) -> None:
        real_flock(fd, operation)
        if operation == fcntl.LOCK_UN and threading.current_thread().name == "ledger-worker":
            unlocks.append("unlock")
            if not first_unlock.is_set():
                first_unlock.set()
                assert publish_done.wait(timeout=30.0), "replacement publish never completed"

    monkeypatch.setattr(fcntl, "flock", hooked_flock)
    worker_errors: list[BaseException] = []

    def run_worker() -> None:
        try:
            if op == "prune":
                actor_ledger.prune_dead_rows(path)
            else:
                actor_ledger.tick(ADDRESS_A, loop_pid=gone, path=path, proc_id="a" * 16, now=10.0 ** 10)
        except BaseException as exc:
            worker_errors.append(exc)

    worker = threading.Thread(target=run_worker, name="ledger-worker")
    worker.start()
    try:
        assert first_unlock.wait(timeout=30.0), f"{op} never released its writer lock"
        assert actor_ledger.publish_loop(ADDRESS_B, proc_id="b" * 16, path=path) is True
    finally:
        publish_done.set()
        worker.join(timeout=30.0)

    assert not worker.is_alive() and not worker_errors, worker_errors
    assert len(unlocks) == 1, f"{op} unlocked {len(unlocks)} times instead of holding one lock"
    record = json.loads(_ledger(tmp_path).read_text())
    assert record["loop"]["pid"] == os.getpid()
    assert record["loop"]["proc_id"] == "b" * 16
    assert all(row["pid"] != gone + 1 for row in record["actors"])
