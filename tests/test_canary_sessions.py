"""The canary runner stops every session a smoke script started, however the script ends.

tests/canary/monarch_lost_rank_smoke.py starts two Worker loops, each leading
its own session so that it can kill one by process group. When the script
hangs past its limit, the runner's kill of the script's own group does not
reach those sessions, and a hang in native code runs neither the script's
``finally`` nor a signal handler; the loops and their procs then held their
ports after the canary gave up. These stand-in scripts start a session-leading
child that starts a grandchild of its own, as a loop starts its procs, and
then hang, end on their own deadline, stop the child themselves and exit, or
exit leaving the child running. A group the script's own stop confirmed gone
is not signalled again by anyone, since an unrelated process may take its id.
"""
from __future__ import annotations

import argparse
import importlib.util
import os
import signal
import sys
import textwrap
import time
from pathlib import Path

import pytest

CANARY = Path(__file__).resolve().parent / "canary"

# A loop stand-in: leads its session, starts a grandchild in its group, writes both pids.
_LOOP = (
    "import pathlib, subprocess, sys, time\n"
    "grandchild = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(600)'])\n"
    "pathlib.Path(sys.argv[1]).write_text(f'{grandchild.pid}')\n"
    "time.sleep(600)\n"
)


def _script(tmp_path: Path, ending: str) -> Path:
    """A smoke stand-in that starts one recorded session, then ends as ``ending`` says."""
    script = tmp_path / "standin_smoke.py"
    script.write_text(
        "import pathlib, subprocess, sys, time\n"
        f"sys.path.insert(0, {str(CANARY)!r})\n"
        "import canary_sessions\n"
        f"out = pathlib.Path({str(tmp_path)!r})\n"
        f"child = canary_sessions.start_session([sys.executable, '-c', {_LOOP!r}, str(out / 'grandchild')],\n"
        "                                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)\n"
        "(out / 'child').write_text(f'{child.pid}')\n"
        "while not (out / 'grandchild').exists():\n"
        "    time.sleep(0.05)\n"
        + {"hang": "time.sleep(600)\n",
           "deadline": ("canary_sessions.arm_deadline(lambda: canary_sessions.stop_sessions([child.pid]))\n"
                        "time.sleep(600)\n"),
           "clean": "canary_sessions.stop_sessions([child.pid])\nsys.exit(0)\n",
           "exit": "sys.exit(0)\n"}[ending])
    return script


@pytest.fixture
def runner(monkeypatch):
    monkeypatch.syspath_prepend(str(CANARY))
    spec = importlib.util.spec_from_file_location("monarch_surface_canary_under_test",
                                                  CANARY / "monarch_surface_canary.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _gone(pid: int, wait_s: float = 5.0) -> bool:
    """No such process, or only its zombie, within ``wait_s``."""
    deadline = time.monotonic() + wait_s
    while time.monotonic() < deadline:
        try:
            state = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0]
        except FileNotFoundError:
            return True
        if state == "Z":
            return True
        time.sleep(0.1)
    return False


def _pids(tmp_path: Path) -> list[int]:
    return [int((tmp_path / name).read_text()) for name in ("child", "grandchild")]


@pytest.mark.skipif(not Path("/proc").is_dir(), reason="needs /proc")
def test_a_hung_script_leaves_no_session_it_started(runner, tmp_path):
    """The runner kills the script's group at its limit, then every group it recorded."""
    started = time.monotonic()
    returncode, left = runner._run_smoke(_script(tmp_path, "hang"), tmp_path / "out.json",
                                         dict(os.environ), timeout_s=4.0, deadline_s=60.0)
    assert returncode == "timeout" and left == []
    assert time.monotonic() - started < 20.0
    child, grandchild = _pids(tmp_path)
    assert _gone(child) and _gone(grandchild), (child, grandchild)


@pytest.mark.skipif(not Path("/proc").is_dir(), reason="needs /proc")
def test_the_scripts_own_deadline_ends_it_before_the_runners_limit(runner, tmp_path):
    started = time.monotonic()
    returncode, left = runner._run_smoke(_script(tmp_path, "deadline"), tmp_path / "out.json",
                                         dict(os.environ), timeout_s=30.0, deadline_s=1.5)
    elapsed = time.monotonic() - started
    assert returncode == runner.canary_sessions.DEADLINE_EXIT and left == []
    assert elapsed < 15.0, elapsed  # its own cleanup, long before the 30 s hard kill
    child, grandchild = _pids(tmp_path)
    assert _gone(child) and _gone(grandchild), (child, grandchild)


@pytest.mark.skipif(not Path("/proc").is_dir(), reason="needs /proc")
def test_a_session_left_by_a_script_that_exited_is_stopped_too(runner, tmp_path):
    returncode, left = runner._run_smoke(_script(tmp_path, "exit"), tmp_path / "out.json",
                                         dict(os.environ), timeout_s=30.0)
    assert returncode == 0 and left == []
    child, grandchild = _pids(tmp_path)
    assert _gone(child) and _gone(grandchild), (child, grandchild)


@pytest.mark.skipif(not Path("/proc").is_dir(), reason="needs /proc")
def test_after_a_clean_run_nothing_is_recorded_and_the_runner_signals_no_group(runner, tmp_path, monkeypatch):
    """A group id reused after the script's own confirmed stop must never be hit."""
    signalled: list = []
    real_killpg = os.killpg
    monkeypatch.setattr(os, "killpg", lambda group, sig: signalled.append((group, sig)) or real_killpg(group, sig))
    returncode, left = runner._run_smoke(_script(tmp_path, "clean"), tmp_path / "out.json",
                                         dict(os.environ), timeout_s=30.0)
    assert returncode == 0 and left == []
    assert runner.canary_sessions.recorded(tmp_path / "out.json.sessions") == []
    assert signalled == []
    child, grandchild = _pids(tmp_path)
    assert _gone(child) and _gone(grandchild), (child, grandchild)


@pytest.mark.skipif(not Path("/proc").is_dir(), reason="needs /proc")
def test_a_deadline_stop_also_clears_its_record(runner, tmp_path):
    returncode, left = runner._run_smoke(_script(tmp_path, "deadline"), tmp_path / "out.json",
                                         dict(os.environ), timeout_s=30.0, deadline_s=1.5)
    assert returncode == runner.canary_sessions.DEADLINE_EXIT and left == []
    assert runner.canary_sessions.recorded(tmp_path / "out.json.sessions") == []


@pytest.mark.skipif(not Path("/proc").is_dir(), reason="needs /proc")
def test_a_group_the_script_stopped_is_never_signalled_again(tmp_path, monkeypatch):
    """The lost-rank script stops one loop mid-run, reaps it, then stops every loop at its end."""
    monkeypatch.syspath_prepend(str(CANARY))
    import canary_sessions

    monkeypatch.setattr(canary_sessions, "_stopped", set())
    record = tmp_path / "sessions"
    monkeypatch.setenv(canary_sessions.SESSIONS_ENV, str(record))
    loops = [canary_sessions.start_session([sys.executable, "-c", "import time; time.sleep(600)"])
             for _ in range(2)]
    try:
        assert canary_sessions.recorded(record) == [loop.pid for loop in loops]
        assert canary_sessions.stop_sessions([loops[0].pid]) == []
        loops[0].wait(10)
        assert canary_sessions.recorded(record) == [loops[1].pid]
        signalled: list = []
        real_killpg = os.killpg
        monkeypatch.setattr(os, "killpg", lambda group, sig: signalled.append(group) or real_killpg(group, sig))
        assert canary_sessions.stop_sessions(loop.pid for loop in loops) == []
        assert signalled == [loops[1].pid]
        assert canary_sessions.recorded(record) == []
    finally:
        for loop in loops:
            if loop.poll() is None:
                loop.kill()
            loop.wait(10)


def test_the_runner_gives_each_script_a_deadline_before_its_limit(runner, tmp_path, monkeypatch):
    """The deadline handed on leaves the margin for the script's own cleanup, at every limit in use."""
    assert runner.DEADLINE_MARGIN_S == 30.0
    script = tmp_path / "says_its_deadline.py"
    script.write_text("import os, pathlib, sys\n"
                      f"pathlib.Path(sys.argv[1]).write_text(os.environ[{runner.canary_sessions.DEADLINE_ENV!r}])\n")
    assert runner._run_smoke(script, tmp_path / "out", dict(os.environ), timeout_s=95.0) == (0, [])
    assert float((tmp_path / "out").read_text()) == 65.0

    limits = {}

    def run_smoke(script, output, _env, timeout_s, deadline_s=None):
        assert deadline_s is None  # so the margin above holds for it
        limits[script.name] = timeout_s
        output.write_text("{}")
        return 0, []

    monkeypatch.setattr(runner, "_run_smoke", run_smoke)
    assert runner._cpu_smoke(argparse.Namespace(output=str(tmp_path / "report.json"))) == 0
    assert set(limits) == {"monarch_cpu_smoke.py", "monarch_lost_rank_smoke.py"}
    assert min(limits.values()) > 2 * runner.DEADLINE_MARGIN_S  # most of each limit is the script's own


def test_a_hung_cpu_smoke_ends_by_its_own_deadline_and_cleanup(runner, tmp_path):
    """The real script over a stand-in Monarch whose first call never returns."""
    actor = tmp_path / "monarch" / "actor"
    mesh = tmp_path / "monarch" / "_src" / "actor"
    actor.mkdir(parents=True)
    mesh.mkdir(parents=True)
    (mesh / "proc_mesh.py").write_text("def get_active_proc_meshes():\n    return []\n")
    for package in (tmp_path / "monarch", mesh.parent, mesh):
        (package / "__init__.py").write_text("")
    (actor / "__init__.py").write_text(textwrap.dedent("""
        import os, threading

        class Actor: pass
        class Future: pass

        def endpoint(step): return step
        concurrent_endpoint = endpoint

        def returns_future(step): threading.Event().wait()
        def this_host(): threading.Event().wait()

        class shutdown_context:
            def __init__(self, host_timeout): self.host_timeout = host_timeout
            def get(self, timeout):
                with open(os.environ["CLEANED"], "w") as record: record.write("cleaned")
    """))
    cleaned = tmp_path / "cleaned"
    env = {**os.environ, "PYTHONPATH": str(tmp_path), "CLEANED": str(cleaned)}
    ended = runner._run_smoke(CANARY / "monarch_cpu_smoke.py", tmp_path / "out", env,
                              timeout_s=60.0, deadline_s=1.0)
    assert ended == (runner.canary_sessions.DEADLINE_EXIT, [])
    assert cleaned.read_text() == "cleaned"


def test_nothing_recorded_means_nothing_to_stop(tmp_path):
    sys.path.insert(0, str(CANARY))
    try:
        import canary_sessions
    finally:
        sys.path.remove(str(CANARY))
    assert canary_sessions.recorded(tmp_path / "absent") == []
    assert canary_sessions.stop_groups([]) == []


@pytest.mark.skipif(not Path("/proc").is_dir(), reason="needs /proc")
@pytest.mark.parametrize("stage", ["read", "lock", "write"])
def test_start_session_cleans_unrecorded_child_when_registration_fails(tmp_path, monkeypatch, stage):
    """If session registration fails at lock, read, or write after Popen, the new child group is
    stopped and reaped, earlier recorded sessions remain intact, and no unrelated PID is signalled."""
    import subprocess

    monkeypatch.syspath_prepend(str(CANARY))
    import canary_sessions

    record = tmp_path / "sessions"
    prior_pid = 99999991  # synthetic earlier record; must stay recorded and never be signalled
    record.write_text(f"{prior_pid}\n", encoding="utf-8")
    monkeypatch.setenv(canary_sessions.SESSIONS_ENV, str(record))
    monkeypatch.setattr(canary_sessions, "_stopped", set())

    started: list[subprocess.Popen] = []
    real_popen = subprocess.Popen

    class TrackPopen(real_popen):  # type: ignore[misc, valid-type]
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            started.append(self)

    monkeypatch.setattr(subprocess, "Popen", TrackPopen)
    signalled: list[int] = []
    real_killpg = os.killpg
    monkeypatch.setattr(os, "killpg", lambda grp, sig: signalled.append(grp) or real_killpg(grp, sig))

    if stage == "lock":
        class _FailLock:
            def __enter__(self):
                raise OSError("lock failed")

            def __exit__(self, *_a):
                return False

        monkeypatch.setattr(canary_sessions, "_LOCK", _FailLock())
    elif stage == "read":
        monkeypatch.setattr(canary_sessions, "recorded", lambda _p: (_ for _ in ()).throw(OSError("read failed")))
    else:
        monkeypatch.setattr(canary_sessions, "_write", lambda _p, _g: (_ for _ in ()).throw(OSError("write failed")))

    try:
        with pytest.raises(OSError, match=f"{stage} failed"):
            canary_sessions.start_session([sys.executable, "-c", "import time; time.sleep(600)"])

        assert len(started) == 1
        child = started[0]
        assert child.poll() is not None and _gone(child.pid)
        assert prior_pid not in signalled
        assert set(signalled) <= {child.pid}
        monkeypatch.undo()
        assert canary_sessions.recorded(record) == [prior_pid]
    finally:
        for proc in started:
            if proc.poll() is None:
                try:
                    real_killpg(proc.pid, signal.SIGKILL)
                except OSError:
                    proc.kill()
                proc.wait(timeout=5)


@pytest.mark.skipif(not Path("/proc").is_dir(), reason="needs /proc")
def test_lost_rank_smoke_second_launch_failure_cleans_first_session(tmp_path, monkeypatch):
    """When the second Worker loop fails to start in monarch_lost_rank_smoke, the first started
    loop is stopped and reaped, earlier session records stay intact, and unrelated PIDs are untouched."""
    import subprocess
    from types import SimpleNamespace

    monkeypatch.syspath_prepend(str(CANARY))
    import canary_sessions

    fake_actor = SimpleNamespace(
        attach_to_workers=lambda **_k: None,
        enable_transport=lambda *_a, **_k: None,
        shutdown_context=lambda **_k: SimpleNamespace(get=lambda **_kw: None),
        unhandled_fault_hook=None,
    )
    monkeypatch.setitem(sys.modules, "monarch", SimpleNamespace(actor=fake_actor))
    monkeypatch.setitem(sys.modules, "monarch.actor", fake_actor)

    spec = importlib.util.spec_from_file_location("monarch_lost_rank_smoke_under_test",
                                                  CANARY / "monarch_lost_rank_smoke.py")
    assert spec is not None and spec.loader is not None
    smoke = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(smoke)

    record = tmp_path / "sessions"
    prior_pid = 99999992
    record.write_text(f"{prior_pid}\n", encoding="utf-8")
    monkeypatch.setenv(canary_sessions.SESSIONS_ENV, str(record))
    monkeypatch.setattr(canary_sessions, "_stopped", set())

    started: list[subprocess.Popen] = []
    real_start = canary_sessions.start_session

    def fail_on_second(argv, **kwargs):
        if started:
            raise BlockingIOError(11, "second loop failed to spawn")
        proc = real_start([sys.executable, "-c", "import time; time.sleep(600)"])
        started.append(proc)
        return proc

    signalled: list[int] = []
    real_killpg = os.killpg
    monkeypatch.setattr(os, "killpg", lambda grp, sig: signalled.append(grp) or real_killpg(grp, sig))
    ports = iter([41201, 41202])
    monkeypatch.setattr(smoke, "_free_port", lambda: next(ports))
    monkeypatch.setattr(smoke.canary_sessions, "start_session", fail_on_second)
    monkeypatch.setattr(smoke.canary_sessions, "arm_deadline", lambda _cb: None)

    try:
        with pytest.raises(BlockingIOError, match="second loop failed"):
            smoke.run()

        assert len(started) == 1
        first = started[0]
        assert first.poll() is not None and _gone(first.pid)
        assert prior_pid not in signalled
        assert set(signalled) <= {first.pid}
        assert canary_sessions.recorded(record) == [prior_pid]
    finally:
        for proc in started:
            if proc.poll() is None:
                try:
                    real_killpg(proc.pid, signal.SIGKILL)
                except OSError:
                    proc.kill()
                proc.wait(timeout=5)
