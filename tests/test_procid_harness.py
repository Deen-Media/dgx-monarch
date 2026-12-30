"""Unit tests for the worker proc-id integration harness helpers without spawning real processes."""
from __future__ import annotations

import logging
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

TESTS_DIR = Path(__file__).resolve().parent
if str(TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(TESTS_DIR))

import procid_integration_helper as helper  # noqa: E402
from dgx_monarch import mesh_stop, proc_stops  # noqa: E402


class _FakeProc:
    def __init__(self, pid: int, rc: int | None, stderr_text: str = "", stderr_file=None) -> None:
        self.pid = pid
        self._rc = rc
        self.waited: list[float] = []
        if stderr_file is not None and stderr_text:
            stderr_file.write(stderr_text)
            stderr_file.flush()

    def poll(self) -> int | None:
        return self._rc

    def wait(self, timeout: float | None = None) -> int:
        self.waited.append(float(timeout or 0.0))
        if self._rc is None:
            self._rc = 0
        return self._rc


def _load_loop_module(monkeypatch):
    monkeypatch.setitem(sys.modules, "monarch", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "monarch.actor", SimpleNamespace())
    import importlib

    import test_worker_proc_id_integration as mod

    return importlib.reload(mod)


def test_loop_retries_bounded_bind_conflict_and_preserves_port_floor(tmp_path, monkeypatch):
    mod = _load_loop_module(monkeypatch)
    ports = iter([41001, 41002, 41003])
    monkeypatch.setattr(mod, "_free_port", lambda: next(ports))
    listening: set[tuple[int, int]] = set()
    monkeypatch.setattr(mod, "_owner_listening", lambda pid, p: (pid, p) in listening)
    monkeypatch.setattr(mod.time, "sleep", lambda _s: None)
    monkeypatch.setattr(mod.actor_ledger, "read_ledger", lambda home: {"loop": {"proc_id": f"id-{Path(home).name}"}})

    stopped_ports: list[int] = []

    def record_stop(self):
        stopped_ports.append(self.port)
        self.proc._rc = 0

    monkeypatch.setattr(mod._Loop, "stop", record_stop)
    calls = []

    def fake_popen(cmd, *, env, stdout, stderr, start_new_session):
        port = int(cmd[3].rsplit(":", 1)[1])
        calls.append(port)
        pid = 100 + len(calls)
        if len(calls) <= 2:
            return _FakeProc(pid, 1, f"OSError: [Errno 98] Address already in use on {port}\n", stderr)
        listening.add((pid, port))
        return _FakeProc(pid, None, "", stderr)

    monkeypatch.setattr(mod.subprocess, "Popen", fake_popen)

    loop = mod._Loop(tmp_path / "a")
    assert loop.port == 41003
    assert loop.proc_id == "id-a"
    assert calls == [41001, 41002, 41003]
    assert stopped_ports == [41001, 41002]


def test_loop_stop_kills_a_loop_that_outlives_sigterm_and_waits_for_its_port(monkeypatch):
    mod = _load_loop_module(monkeypatch)
    sent: list[tuple[int, int]] = []

    class _Stubborn(_FakeProc):
        def wait(self, timeout: float | None = None) -> int:
            if sent[-1][1] != signal.SIGKILL:
                raise subprocess.TimeoutExpired("worker loop", timeout or 0.0)
            return super().wait(timeout)

    listening = [False, True, True]  # taken from the end
    monkeypatch.setattr(mod.os, "killpg", lambda pid, sig: sent.append((pid, sig)))
    monkeypatch.setattr(mod, "_listening", lambda _port: listening.pop())
    monkeypatch.setattr(mod.time, "sleep", lambda _s: None)
    loop = mod._Loop.__new__(mod._Loop)
    loop.proc, loop.port = _Stubborn(77, None), 41009

    loop.stop()

    assert sent == [(77, signal.SIGTERM), (77, signal.SIGKILL)]
    assert loop.proc.waited == [10.0] and listening == []


def test_loop_exhausts_bounded_bind_retries_and_reports_stderr(tmp_path, monkeypatch):
    mod = _load_loop_module(monkeypatch)
    ports = iter(range(42000, 42020))
    monkeypatch.setattr(mod, "_free_port", lambda: next(ports))
    monkeypatch.setattr(mod, "_owner_listening", lambda _pid, _p: False)
    monkeypatch.setattr(mod.time, "sleep", lambda _s: None)

    stopped: list[int] = []
    monkeypatch.setattr(mod._Loop, "stop", lambda self: stopped.append(self.port))
    attempts = []

    def fake_popen(cmd, *, env, stdout, stderr, start_new_session):
        port = int(cmd[3].rsplit(":", 1)[1])
        attempts.append(port)
        return _FakeProc(200 + len(attempts), 1, f"bind failed: EADDRINUSE port {port}\n", stderr)

    monkeypatch.setattr(mod.subprocess, "Popen", fake_popen)

    with pytest.raises(AssertionError, match="lost its bind across 5 attempts") as info:
        mod._Loop(tmp_path / "b")
    assert "EADDRINUSE" in str(info.value)
    assert len(attempts) == mod._MAX_BIND_ATTEMPTS
    assert len(stopped) == mod._MAX_BIND_ATTEMPTS + 1  # per-attempt stop plus except cleanup


def test_owner_listening_correlates_loopback_inodes_and_fails_closed(tmp_path, monkeypatch):
    """_owner_listening verifies exact loopback/wildcard inode ownership in /proc and fails closed
    when the child's /proc/<pid>/fd directory is absent or only owns a non-loopback address."""
    mod = _load_loop_module(monkeypatch)
    proc_root = tmp_path / "proc"
    (proc_root / "net").mkdir(parents=True)
    # 44101 = 0xAC45 (competing loopback inode 99999; our pid 501 only owns non-loopback 192.0.2.1 inode 11111).
    # 44102 = 0xAC46 (our pid 502 owns loopback 127.0.0.1 inode 22222).
    (proc_root / "net" / "tcp").write_text(
        "  sl  local_address rem_address   st tx_queue rx_queue tr tm->when retrnsmt   uid  timeout inode\n"
        "   0: 0100007F:AC45 00000000:0000 0A 00000000:00000000 00:00000000 00000000  1000        0 99999 1\n"
        "   1: 010200C0:AC45 00000000:0000 0A 00000000:00000000 00:00000000 00000000  1000        0 11111 1\n"
        "   2: 0100007F:AC46 00000000:0000 0A 00000000:00000000 00:00000000 00000000  1000        0 22222 1\n",
        encoding="utf-8",
    )
    fd501 = proc_root / "501" / "fd"
    fd501.mkdir(parents=True)
    (fd501 / "3").symlink_to("socket:[11111]")
    fd502 = proc_root / "502" / "fd"
    fd502.mkdir(parents=True)
    (fd502 / "3").symlink_to("socket:[22222]")

    monkeypatch.setattr(mod, "_listening", lambda p: p in {44101, 44102})
    # Competing loopback listener + child-owned non-loopback listener on same port must NOT pass.
    assert mod._owner_listening(501, 44101, proc_root=proc_root) is False
    # Missing /proc/<pid>/fd directory must fail closed (False), never True.
    assert mod._owner_listening(999, 44102, proc_root=proc_root) is False
    # Inaccessible /proc/<pid>/fd raising PermissionError on is_dir() must fail closed (False).
    real_is_dir = Path.is_dir

    def deny_fd502(self):
        if self == fd502:
            raise PermissionError("inaccessible proc fd dir")
        return real_is_dir(self)

    monkeypatch.setattr(Path, "is_dir", deny_fd502)
    assert mod._owner_listening(502, 44102, proc_root=proc_root) is False
    monkeypatch.setattr(Path, "is_dir", real_is_dir)
    # Missing /proc/net/tcp table must fail closed (False), never accept an unverified listener.
    missing_proc = tmp_path / "missing_proc"
    missing_proc.mkdir()
    assert mod._owner_listening(502, 44102, proc_root=missing_proc) is False
    # Matching loopback inode owned by child passes.
    assert mod._owner_listening(502, 44102, proc_root=proc_root) is True
    # OSError raised by the initial _listening() probe must fail closed (False).
    monkeypatch.setattr(mod, "_listening", lambda _p: (_ for _ in ()).throw(OSError("socket probe failed")))
    assert mod._owner_listening(502, 44102, proc_root=proc_root) is False


def test_loop_competing_listener_does_not_defeat_bind_retry(tmp_path, monkeypatch):
    """Using real _owner_listening inode correlation, a competing loopback listener on port 44101
    keeps _Loop polling past multiple ticks until our child exits with a bind conflict and retries."""
    mod = _load_loop_module(monkeypatch)
    proc_root = tmp_path / "proc"
    (proc_root / "net").mkdir(parents=True)
    (proc_root / "net" / "tcp").write_text(
        "  sl  local_address rem_address   st tx_queue rx_queue tr tm->when retrnsmt   uid  timeout inode\n"
        "   0: 0100007F:AC45 00000000:0000 0A 00000000:00000000 00:00000000 00000000  1000        0 99999 1\n"
        "   1: 0100007F:AC46 00000000:0000 0A 00000000:00000000 00:00000000 00000000  1000        0 22222 1\n",
        encoding="utf-8",
    )
    (proc_root / "501" / "fd").mkdir(parents=True)
    fd502 = proc_root / "502" / "fd"
    fd502.mkdir(parents=True)
    (fd502 / "3").symlink_to("socket:[22222]")

    ports = iter([44101, 44102])
    monkeypatch.setattr(mod, "_free_port", lambda: next(ports))
    monkeypatch.setattr(mod, "_listening", lambda p: p in {44101, 44102})
    real_owner = mod._owner_listening
    monkeypatch.setattr(mod, "_owner_listening", lambda pid, p: real_owner(pid, p, proc_root=proc_root))
    monkeypatch.setattr(mod.time, "sleep", lambda _s: None)
    monkeypatch.setattr(mod.actor_ledger, "read_ledger", lambda home: {"loop": {"proc_id": "id-owned"}})
    monkeypatch.setattr(mod._Loop, "stop", lambda self: None)

    class _DelayedBindFailProc(_FakeProc):
        def __init__(self, pid: int, stderr_path: Path) -> None:
            super().__init__(pid, None, "", None)
            self._polls = 0
            self._stderr_path = stderr_path

        def poll(self) -> int | None:
            self._polls += 1
            # Delay beyond the readiness double-poll so an always-true ownership predicate would accept port 44101.
            if self._polls >= 5 and self._rc is None:
                self._stderr_path.write_text("OSError: Address already in use\n", encoding="utf-8")
                self._rc = 1
            return self._rc

    attempts: list[int] = []

    def fake_popen(cmd, *, env, stdout, stderr, start_new_session):
        port = int(cmd[3].rsplit(":", 1)[1])
        attempts.append(port)
        pid = 500 + len(attempts)
        if port == 44101:
            return _DelayedBindFailProc(pid, Path(stderr.name))
        return _FakeProc(pid, None, "", stderr)

    monkeypatch.setattr(mod.subprocess, "Popen", fake_popen)
    loop = mod._Loop(tmp_path / "competing")
    assert attempts == [44101, 44102]
    assert loop.port == 44102
    assert loop.proc_id == "id-owned"


def test_loop_rejects_unrelated_startup_error_and_explicit_port_without_retry(tmp_path, monkeypatch):
    mod = _load_loop_module(monkeypatch)
    monkeypatch.setattr(mod, "_free_port", lambda: 43001)
    monkeypatch.setattr(mod, "_owner_listening", lambda _pid, _p: False)
    monkeypatch.setattr(mod.time, "sleep", lambda _s: None)
    monkeypatch.setattr(mod._Loop, "stop", lambda self: None)

    unrelated_calls = []

    def fail_unrelated(cmd, *, env, stdout, stderr, start_new_session):
        unrelated_calls.append(cmd[3])
        return _FakeProc(301, 2, "ModuleNotFoundError: No module named 'broken_dep'\n", stderr)

    monkeypatch.setattr(mod.subprocess, "Popen", fail_unrelated)
    with pytest.raises(AssertionError, match="exited at startup") as info:
        mod._Loop(tmp_path / "u")
    assert "broken_dep" in str(info.value)
    assert len(unrelated_calls) == 1

    fixed_calls = []

    def fail_fixed_bind(cmd, *, env, stdout, stderr, start_new_session):
        fixed_calls.append(cmd[3])
        return _FakeProc(302, 1, "Address already in use\n", stderr)

    monkeypatch.setattr(mod.subprocess, "Popen", fail_fixed_bind)
    with pytest.raises(AssertionError, match="exited at startup"):
        mod._Loop(tmp_path / "f", port=43099)
    assert fixed_calls == ["tcp://127.0.0.1:43099"]


def test_free_port_enforces_40000_floor(monkeypatch):
    mod = _load_loop_module(monkeypatch)
    candidates = iter([26600, 39999, 40000])

    class _Sock:
        def __enter__(self):
            return self

        def __exit__(self, *_a):
            return False

        def bind(self, _addr):
            self._port = next(candidates)

        def getsockname(self):
            return ("127.0.0.1", self._port)

    monkeypatch.setattr(mod.socket, "socket", lambda *_a, **_k: _Sock())
    monkeypatch.setattr(mod, "_listening", lambda _p: False)
    assert mod._free_port() == 40000


class _FakeRecords:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.lines: list[tuple[float, int, str]] = []
        self._watches: list[tuple[str, threading.Event, object]] = []

    def emit(self, level: int, msg: str) -> None:
        to_notify = []
        with self._lock:
            self.lines.append((time.monotonic(), level, msg))
            for text, ev, cb in self._watches:
                if text in msg:
                    ev.set()
                    if cb is not None:
                        to_notify.append(cb)
        for cb in to_notify:
            cb()

    def watch(self, text: str, on_match=None) -> threading.Event:
        ev = threading.Event()
        matched = False
        with self._lock:
            self._watches.append((text, ev, on_match))
            if any(text in entry[2] for entry in self.lines):
                ev.set()
                matched = True
        if matched and on_match is not None:
            on_match()
        return ev

    def errors(self, since: float = 0.0) -> list[str]:
        with self._lock:
            return [line for at, level, line in self.lines if at >= since and level >= 40]

    def naming(self, text: str) -> list[tuple[float, int, str]]:
        with self._lock:
            return [entry for entry in self.lines if text in entry[2]]


class _FakeFuture:
    def get(self, timeout: float | None = None):
        return "stopped"


class _FakeProcs:
    def stop(self, _reason: str):
        return _FakeFuture()


def test_recycle_handshake_observes_overlap_and_releases_cleanly(monkeypatch):
    proc_stops.reset()
    try:
        old_procs, healed_procs = _FakeProcs(), _FakeProcs()
        old_name, healed_name = proc_stops.fresh_name(), proc_stops.fresh_name()
        proc_stops.remember(old_procs, old_name)
        proc_stops.remember(healed_procs, healed_name)
        old_stop = proc_stops.started(old_procs, 60.0)
        proc_stops.left(old_stop, confirmed=False, answered=False)
        old_label = proc_stops.label_prefix(old_name)

        records = _FakeRecords()
        emitted: list[dict] = []
        monkeypatch.setattr(helper, "_say", lambda **kw: emitted.append(kw))
        orig_stop_procs = mesh_stop.stop_procs

        def fake_recycle_detailed():
            # Trigger old report only after stop_procs is actively holding healed's stop.
            def deliver_late_report():
                deadline = time.monotonic() + 5.0
                while time.monotonic() < deadline:
                    if any(s.waiting and s.prefix == proc_stops.label_prefix(healed_name) for s in proc_stops._STOPS):
                        break
                    time.sleep(0.005)
                report_text = f"actor {old_label}abc<0>: error stopping proc mesh"
                assert proc_stops.claim(report_text) is True
                records.emit(logging.INFO, report_text)

            t = threading.Thread(target=deliver_late_report, daemon=True)
            t.start()
            try:
                mesh_stop.stop_procs(healed_procs, "dgx-monarch recycle", 5.0)
            finally:
                t.join(timeout=5.0)
            healed.teardown_complete = True
            return SimpleNamespace(status="recycled")

        old = SimpleNamespace(procs=old_procs)
        healed = SimpleNamespace(
            procs=healed_procs,
            teardown_complete=False,
            replacement_blocked=None,
            recycle_detailed=fake_recycle_detailed,
        )

        result = helper._recycle_beside_a_late_report(
            old, healed, records, report_timeout_s=5.0, enter_timeout_s=5.0, join_timeout_s=5.0,
        )
        assert mesh_stop.stop_procs is orig_stop_procs
        assert result["status"] == "recycled"
        assert result["entered"] is True
        assert result["released"] is True
        assert result["watcher_alive"] is False
        assert result["overlapped"] is True
        assert result["report_levels"] == [logging.INFO]
        assert result["stop_errors"] == []
        assert len(emitted) == 1
    finally:
        proc_stops.reset()


def test_recycle_handshake_bounded_cleanup_on_absent_report_and_exception(monkeypatch):
    proc_stops.reset()
    try:
        old_procs, healed_procs = _FakeProcs(), _FakeProcs()
        proc_stops.remember(old_procs, proc_stops.fresh_name())
        proc_stops.remember(healed_procs, proc_stops.fresh_name())
        records = _FakeRecords()
        monkeypatch.setattr(helper, "_say", lambda **_kw: None)
        orig_stop_procs = mesh_stop.stop_procs

        old = SimpleNamespace(procs=old_procs)
        healed = SimpleNamespace(
            procs=healed_procs,
            teardown_complete=True,
            replacement_blocked=None,
            recycle_detailed=lambda: (
                mesh_stop.stop_procs(healed_procs, "dgx-monarch recycle", 5.0),
                SimpleNamespace(status="recycled"),
            )[1],
        )
        t0 = time.monotonic()
        result = helper._recycle_beside_a_late_report(
            old, healed, records, report_timeout_s=0.15, enter_timeout_s=2.0, join_timeout_s=2.0,
        )
        elapsed = time.monotonic() - t0
        assert mesh_stop.stop_procs is orig_stop_procs
        assert elapsed < 3.0
        assert result["status"] == "recycled"
        assert result["entered"] is True
        assert result["released"] is True
        assert result["watcher_alive"] is False
        assert result["overlapped"] is False
        assert result["report_levels"] == []

        # Immediate recycle exception with default 30s/70s/10s timeouts still wakes and joins the watcher at once.
        failing = SimpleNamespace(
            procs=healed_procs,
            teardown_complete=False,
            replacement_blocked=None,
            recycle_detailed=lambda: (_ for _ in ()).throw(RuntimeError("boom")),
        )
        t_exc = time.monotonic()
        with pytest.raises(RuntimeError, match="boom"):
            helper._recycle_beside_a_late_report(old, failing, records)
        assert time.monotonic() - t_exc < 2.0
        assert mesh_stop.stop_procs is orig_stop_procs
        assert not any(t.name == "dgxm-recycle-overlap" and t.is_alive() for t in threading.enumerate())

        # If recycle returns without entering stop_procs, released stays False (not masked by cleanup).
        noop = SimpleNamespace(
            procs=healed_procs,
            teardown_complete=True,
            replacement_blocked=None,
            recycle_detailed=lambda: SimpleNamespace(status="recycled"),
        )
        noop_res = helper._recycle_beside_a_late_report(
            old, noop, records, report_timeout_s=0.05, enter_timeout_s=30.0, join_timeout_s=5.0,
        )
        assert noop_res["entered"] is False
        assert noop_res["released"] is False
        assert noop_res["watcher_alive"] is False

        # Watcher thread start failure restores mesh_stop.stop_procs without joining an unstarted thread.
        monkeypatch.setattr(
            helper.threading.Thread,
            "start",
            lambda _self: (_ for _ in ()).throw(RuntimeError("can't start new thread")),
        )
        with pytest.raises(RuntimeError, match="can't start new thread"):
            helper._recycle_beside_a_late_report(old, noop, records)
        assert mesh_stop.stop_procs is orig_stop_procs
    finally:
        proc_stops.reset()
