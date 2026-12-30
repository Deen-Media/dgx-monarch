"""A start and an install wait for the old loop to end and for the new one to listen, and say what they saw.

Every script runs in bash against stand-ins on a private PATH and HOME, and the
actor sweep is a stand-in. The loops are real processes, found by their command
line as in use: ``deaf_loop`` is a child of this test that listens on a port of
its own, and the others are started by the scripts and listen nowhere. Where a
script looks for those by address, this run's own process number is in it, so
nothing else on the machine matches; ``box`` ends whichever is left.
"""
from __future__ import annotations

import contextlib
import logging
import os
import re
import signal
import socket
import subprocess
import sys
from pathlib import Path

import pytest

from dgx_monarch.cli import (
    actor_sweep,
    lifecycle,
    lifecycle_generation,
    lifecycle_scripts,
    lifecycle_units,
    loop_lookup,
)
from dgx_monarch.cli.lifecycle_lock import locked_rsync_path
from dgx_monarch.cli.lifecycle_managed import managed_source_probe
from dgx_monarch.config import ClusterConfig, HostConfig

SWEEP_OK = "ACTOR_SWEEP reaped=0 killed=0 left=0 tracked=0 gib=0.0 pids=-"
ADDRESS = "tcp://192.0.2.10:26600"
# A Worker loop that holds its listener and ignores the signal that ends it.
DEAF_LOOP = """
import signal, socket, sys, time
signal.signal(signal.SIGTERM, signal.SIG_IGN)
signal.alarm(120)
held = socket.socket(fileno=int(sys.argv[1]))
print("ready", flush=True)
while True:
    time.sleep(60)
"""
# A Worker loop that never listens, says why in its log and takes two seconds to end.
SLOW_LOOP = """
import signal, sys, time
def end(*_):
    time.sleep(2)
    sys.exit(0)
signal.signal(signal.SIGTERM, end)
signal.alarm(120)
print("the port is held by another program", flush=True)
while True:
    time.sleep(60)
"""
# A Worker loop that never listens and keeps the lock on the record of its Worker, which its
# unit's own start line takes for a moment at each try.
LOCKING_LOOP = """
import fcntl, os, pathlib, signal, time
signal.alarm(120)
held = os.open(pathlib.Path.home() / ".local/state/dgx-monarch/worker-generation.lock", os.O_RDWR)
fcntl.flock(held, fcntl.LOCK_EX)
pathlib.Path.home().joinpath("locked").touch()
while True:
    time.sleep(60)
"""
# A word that a host script prints for its caller alone, such as FAILED_SYSTEMD or ACTOR_SWEEP.
MARKER = re.compile(r"\b[A-Z]+(?:_[A-Z]+)+\b")
# What a start and a stop add when they could not take the lock on the record of the Worker.
LOCK_HINT = ("if this comes back, check on that host what holds ~/.local/state/dgx-monarch/worker-generation.lock, "
             "and its owner and mode (0600)")
# How a host script lists a drop-in of the distribution, and what a person reads.
VENDOR_DROPIN = "NOTE_VENDOR_DROPIN /usr/lib/systemd/user/service.d/10-site.conf"
VENDOR_NOTE = "note: the distribution's drop-in /usr/lib/systemd/user/service.d/10-site.conf also shapes the unit"


def _tool(tools: Path, name: str, body: str) -> None:
    tools.mkdir(exist_ok=True)
    (tools / name).write_text("#!/bin/sh\n" + body, encoding="ascii")
    (tools / name).chmod(0o700)


class Box:
    """One Worker host whose scripts run here, in bash, with this HOME and these tools first on PATH."""

    def __init__(self, root: Path) -> None:
        self.home, self.tools, self.calls = root / "home", root / "bin", root / "calls"
        self.unit = self.home / ".config/systemd/user/dgxm-worker.service"
        self.started, self.looks = root / "started", root / "looks"
        state = self.home / ".local/state/dgx-monarch"
        state.mkdir(parents=True)
        for folder in (self.home, self.home / ".local", self.home / ".local/state", state):
            folder.chmod(0o700)
        self.calls.touch()
        self.looks.touch()
        self.unit_reads("echo active")
        _tool(self.tools, "loginctl", "echo yes\n")
        _tool(self.tools, "journalctl", "echo the last log line\n")
        # cluster.python: Python itself, except that the loop it is asked to run is `loop`.
        self.loop("exit 1")

    def loop(self, body: str) -> None:
        _tool(self.tools, "worker-python", 'case " $* " in *" -m dgx_monarch.cli.worker_loop "*)\n'
              f'  echo $$ >> "{self.started}"\n  {body};;\nesac\nexec "{sys.executable}" "$@"\n')

    def unit_reads(self, answer: str) -> None:
        """A user manager that knows the unit by its file and answers ``is-active`` with ``answer``."""
        _tool(self.tools, "systemctl", f'echo "$*" >> "{self.calls}"\ncase " $* " in\n'
              f'  *" show "*) if [ -f "{self.unit}" ]; then printf "LoadState=loaded\\nFragmentPath={self.unit}\\n'
              'DropInPaths=\\n"\n    else printf "LoadState=not-found\\nFragmentPath=\\nDropInPaths=\\n"; fi;;\n'
              f'  *" is-active "*) {answer};;\nesac\nexit 0\n')

    def no_processes(self) -> None:
        for name in ("pgrep", "pkill"):
            _tool(self.tools, name, "exit 1\n")

    def with_unit(self) -> None:
        self.unit.parent.mkdir(parents=True)
        self.unit.write_text("# dgxm-managed-unit-v1\n[Service]\nExecStart=/bin/true\n", encoding="utf-8")

    def config(self, address: str = ADDRESS, python: str = "") -> ClusterConfig:
        return ClusterConfig(hosts=(HostConfig("worker", address),), transport_security="trusted_fabric",
                             python_bin=python or str(self.tools / "worker-python"))

    def run(self, script: str, timeout: float) -> subprocess.CompletedProcess[str]:
        command = ["bash", "-s"]
        env = {"HOME": str(self.home), "USER": "worker-account", "PATH": f"{self.tools}:/usr/bin:/bin"}
        with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                              env=env, start_new_session=True) as child:
            try:
                stdout, stderr = child.communicate(script, timeout=timeout)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGKILL)  # the script's own children hold the pipes too
                raise
        return subprocess.CompletedProcess(command, child.returncode, stdout, stderr)

    def verbs(self) -> list[str]:
        return [line.split()[1] for line in self.calls.read_text().splitlines() if len(line.split()) > 1]


@pytest.fixture
def box(tmp_path, monkeypatch):
    made = Box(tmp_path)
    monkeypatch.setattr(actor_sweep, "sweep_script", lambda *_a, **_k: f"\necho '{SWEEP_OK}'\n")
    monkeypatch.setattr(actor_sweep, "actors_before_stop_script", lambda *_a, **_k: "\n")
    monkeypatch.setattr(lifecycle, "_is_local", lambda _host: False)
    monkeypatch.setattr(lifecycle, "sync_package", lambda *_a, **_k: True)
    monkeypatch.setattr(lifecycle, "run_on_host", lambda _c, _h, script, timeout=60: made.run(script, 60))
    yield made
    if made.started.exists():
        for pid in made.started.read_text().split():
            with contextlib.suppress(ProcessLookupError):
                os.kill(int(pid), signal.SIGKILL)


@pytest.fixture
def deaf_loop():
    """The address and process of a loop that listens and does not end when it is told to."""
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        sock.listen(1)
        address = f"tcp://127.0.0.1:{sock.getsockname()[1]}"
        child = subprocess.Popen(
            [sys.executable, "-c", DEAF_LOOP, str(sock.fileno()),
             "-m", "dgx_monarch.cli.worker_loop", "--address", address],
            stdout=subprocess.PIPE, text=True, pass_fds=(sock.fileno(),))
    try:
        assert child.stdout is not None and child.stdout.readline() == "ready\n"
        yield address, child
    finally:
        child.kill()
        child.wait(timeout=10)
        child.stdout.close()


def _listener_seen_at_look(monkeypatch, box: Box, number: int) -> None:
    """Replace the reading of the socket table: the new loop owns the listener from look ``number`` on."""
    def shell(_host, _pattern, **_kwargs):
        return (loop_lookup.loop_lookup_shell() + "dgxm_owned_listener_ready() {\n"
                f'  echo look >> "{box.looks}"\n  [ "$(wc -l < "{box.looks}")" -ge {number} ]\n}}\n')

    monkeypatch.setattr(lifecycle_scripts, "owned_listener_probe_shell", shell)
    monkeypatch.setattr(lifecycle_units, "owned_listener_probe_shell", shell, raising=False)


# An old loop that does not end


@pytest.mark.parametrize("command", ["up without a unit", "up with a unit", "install-service"])
def test_an_old_loop_that_keeps_its_listener_is_never_reported_as_the_new_one(
    box, deaf_loop, monkeypatch, capsys, command,
):
    monkeypatch.setattr(loop_lookup, "LOOP_STOP_WAIT_S", 1)
    address, old = deaf_loop
    if command == "up with a unit":
        box.with_unit()
    if command == "install-service":
        assert lifecycle.install_systemd(box.config(address)) is False
    else:
        assert lifecycle.up(box.config(address), sync=False) is False
    output = capsys.readouterr().out
    assert "worker: FAILED (an old Worker loop is still there, so " in output
    assert f"its Worker loop (pid {old.pid}) was told to stop and is still there after 1 s" in output
    assert "worker: up (" not in output and "systemd unit active" not in output
    # Nothing new was started beside it, and it was not killed.
    assert not box.started.exists() and not {"start", "restart"} & set(box.verbs())
    assert old.poll() is None
    if command == "install-service":
        assert "in place and enabled; the unit was told to stop and was not started again" in output


def test_a_verified_updates_start_beside_an_old_loop_is_not_settled(box, deaf_loop, monkeypatch, capsys):
    """It has no generation record of that start, so the update can neither stop nor restore the host."""
    monkeypatch.setattr(loop_lookup, "LOOP_STOP_WAIT_S", 1)
    address, old = deaf_loop
    assert lifecycle.up(box.config(address), sync=False, generation="u-0123456789ab-0123456789abcdef") is None
    assert f"(pid {old.pid})" in capsys.readouterr().out
    assert not box.started.exists()


@pytest.mark.parametrize("command", ["up with a unit", "install-service"])
def test_the_units_own_stop_comes_before_the_signal_to_its_loop(box, monkeypatch, command):
    """systemd then gives the loop the unit's whole stop time; signalled first, it has the ten second wait alone."""
    box.no_processes()
    _tool(box.tools, "pkill", f'echo "a signal" >> "{box.calls}"\nexit 1\n')
    _listener_seen_at_look(monkeypatch, box, 1)
    if command == "up with a unit":
        box.with_unit()
        assert lifecycle.up(box.config(), sync=False) is True
    else:
        assert lifecycle.install_systemd(box.config()) is True
    started = "start" if command == "up with a unit" else "restart"
    assert [verb for verb in box.verbs() if verb in ("stop", "signal", "start", "restart")] == ["stop", "signal", started]


# A new loop that needs time to listen


@pytest.mark.parametrize("command", ["up without a unit", "up with a unit", "install-service"])
def test_a_loop_that_listens_late_is_waited_for(box, monkeypatch, capsys, command):
    box.no_processes()
    box.loop("exec sleep 60")
    _listener_seen_at_look(monkeypatch, box, 3)
    if command == "up with a unit":
        box.with_unit()
    if command == "install-service":
        assert lifecycle.install_systemd(box.config()) is True, capsys.readouterr().out
        assert "worker: systemd unit active" in capsys.readouterr().out
    else:
        assert lifecycle.up(box.config(), sync=False) is True, capsys.readouterr().out
        mode = "systemd" if command == "up with a unit" else "nohup"
        assert f"worker: up ({ADDRESS}, {mode})" in capsys.readouterr().out
    assert len(box.looks.read_text().splitlines()) >= 3


def test_a_start_whose_loop_died_does_not_wait_for_its_listener(box, monkeypatch, capsys):
    """The wait here is longer than the run may take: only the end of the new process can end it."""
    box.no_processes()
    monkeypatch.setattr(lifecycle_scripts, "LISTENER_WAIT_S", 1000, raising=False)
    _listener_seen_at_look(monkeypatch, box, 10_000)
    assert lifecycle.up(box.config(), sync=False) is False
    assert f"worker: FAILED ({ADDRESS}, nohup)" in capsys.readouterr().out


def test_a_failed_start_whose_loop_takes_a_moment_to_end_is_a_plain_failure_with_its_log(
    box, tmp_path, monkeypatch, capsys,
):
    """Its cleanup looked once, half a second after the signal, and called such a start unknown."""
    program = tmp_path / "slow_loop.py"
    program.write_text(SLOW_LOOP, encoding="ascii")
    box.loop(f'exec "{sys.executable}" "{program}" "$@"')
    monkeypatch.setattr(lifecycle_scripts, "LISTENER_WAIT_S", 0)
    # The pid in the port makes the address, by which the loop is found, this run's own.
    address = f"tcp://192.0.2.10:{20000 + os.getpid() % 40000}"
    assert lifecycle.up(box.config(address), sync=False) is False
    output = capsys.readouterr().out
    assert f"worker: FAILED ({address}, nohup)" in output and "UNKNOWN" not in output
    said = [line.strip() for line in output.splitlines()]
    assert said[-3:] == ["the new loop was not seen listening in time, and none was left running",
                         "--- log tail ---", "the port is held by another program"]


def test_a_failed_start_whose_loop_stays_says_so_and_the_next_start_names_that_loop(box, monkeypatch, capsys):
    """Such a start ends unknown: it said only that a marker was missing, not that a loop may be left."""
    monkeypatch.setattr(lifecycle_generation, "_OPERATIONS_RUNNER", lifecycle_generation._OPERATIONS_LIBRARY
                        + "loop_stop_s=1\n" + lifecycle_generation._GENERATION_DISPATCH)
    monkeypatch.setattr(loop_lookup, "LOOP_STOP_WAIT_S", 1)
    monkeypatch.setattr(lifecycle_scripts, "LISTENER_WAIT_S", 0)
    # The shell ignores the signal from its first line on, and so does the program it becomes.
    box.loop(f"trap '' TERM; exec \"{sys.executable}\" -c 'import time; time.sleep(120)' \"$@\"")
    config = box.config(f"tcp://192.0.2.10:{20000 + os.getpid() % 40000}")
    assert lifecycle.up(config, sync=False) is None
    output = capsys.readouterr().out
    assert ("worker: UNKNOWN (the new loop was not seen listening in time, or its start could not be recorded, and a "
            "loop may still be there; finish or stop every other render on these Workers, then run dgxm up again: "
            "it first ends a loop that is left, or names it)\n") in output
    assert not MARKER.search(output)
    [left] = box.started.read_text().split()
    os.kill(int(left), 0)  # still there, and not killed
    assert lifecycle.up(config, sync=False) is False
    assert f"its Worker loop (pid {left}) was told to stop and is still there" in capsys.readouterr().out
    assert box.started.read_text().split() == [left]


def _unit_with_its_loop(box: Box, address: str) -> Path:
    """A user manager with one unit: its start runs the loop of ``box``, its stop signals that loop and reads
    whether it ended, and ``show`` answers only the properties it is asked for. Returns the file of the loop's pid."""
    box.with_unit()
    main = box.home / "main-pid"
    _tool(box.tools, "systemctl", f"""echo "$*" >> "{box.calls}"
main="{main}"; pid=$(cat "$main" 2>/dev/null); state=inactive; sub=dead
if [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null; then state=active; sub=running; else pid=0; fi
case " $* " in
  *" start "*) "{box.tools}/worker-python" -m dgx_monarch.cli.worker_loop --address {address} >/dev/null 2>&1 </dev/null &
    echo $! > "$main";;
  *" stop "*) [ "$pid" = 0 ] || {{ kill "$pid"; sleep 0.3; }};;
  *" is-active "*) echo $state; [ $state = active ] || exit 3;;
  *" show "*) for line in LoadState=loaded "FragmentPath={box.unit}" DropInPaths= ActiveState=$state SubState=$sub MainPID=$pid Job=; do
      case " $* " in *" --property=${{line%%=*}} "*) echo "$line";; esac
    done;;
esac
exit 0
""")
    return main


@pytest.mark.parametrize("ends", [True, False], ids=["the loop ends", "the loop stays"])
def test_a_failed_start_of_a_unit_stops_the_unit_and_says_whether_its_loop_ended(box, monkeypatch, capsys, ends):
    """systemd starts a unit whose loop ended again and again, so only the unit's own stop makes a failure final."""
    monkeypatch.setattr(lifecycle_generation, "_OPERATIONS_RUNNER", lifecycle_generation._OPERATIONS_LIBRARY
                        + "loop_stop_s=1\n" + lifecycle_generation._GENERATION_DISPATCH)
    monkeypatch.setattr(lifecycle_scripts, "LISTENER_WAIT_S", 0)
    # The pid in the port makes the address, by which the loop is found, this run's own.
    address = f"tcp://192.0.2.10:{20000 + os.getpid() % 40000}"
    main = _unit_with_its_loop(box, address)
    box.loop(("" if ends else "trap '' TERM; ") + f"exec \"{sys.executable}\" -c 'import time; time.sleep(120)' \"$@\"")

    assert lifecycle.up(box.config(address), sync=False) is (False if ends else None)
    output = capsys.readouterr().out
    # The stop of the old unit, the start, and the stop that the cleanup sends.
    assert [verb for verb in box.verbs() if verb in ("stop", "start")] == ["stop", "start", "stop"]
    pid = int(main.read_text())
    if ends:
        assert f"worker: FAILED ({address}, systemd)" in output and "UNKNOWN" not in output
        assert "the last log line" in output
        with pytest.raises(ProcessLookupError):
            os.kill(pid, 0)
    else:
        assert "worker: UNKNOWN (the new loop was not seen listening in time" in output and "FAILED" not in output
        os.kill(pid, 0)  # still there, and not killed


def test_a_start_that_cannot_lock_the_record_says_so_and_that_a_loop_may_be_there(box, tmp_path, monkeypatch, capsys):
    """It said only that a marker was missing, also with its new loop alive, as after the first start here."""
    program = tmp_path / "locking_loop.py"
    program.write_text(LOCKING_LOOP, encoding="ascii")
    box.loop(f'exec "{sys.executable}" "{program}" "$@"')
    monkeypatch.setattr(lifecycle_scripts, "LISTENER_WAIT_S", 0)
    monkeypatch.setattr(lifecycle_scripts, "owned_listener_probe_shell", lambda *_a, **_k: (
        loop_lookup.loop_lookup_shell() + "dgxm_owned_listener_ready() {\n"
        f'  while [ ! -e "{box.home}/locked" ]; do sleep 0.1; done\n  return 1\n}}\n'))
    config = box.config(f"tcp://192.0.2.10:{20000 + os.getpid() % 40000}")
    said = ("worker: UNKNOWN (the lock on the record of its Worker (~/.local/state/dgx-monarch/worker-generation) is "
            "held or could not be taken, so the start did not finish, and an old or a new loop may be there; finish or "
            "stop every other render on these Workers, then run dgxm up again: once it has the lock, it first ends a "
            f"loop that is left, or names it; {LOCK_HINT})\n")
    # The first start meets the lock in its cleanup, the second before its first change.
    for _start in range(2):
        assert lifecycle.up(config, sync=False) is None
        output = capsys.readouterr().out
        assert said in output and not MARKER.search(output)
        [left] = box.started.read_text().split()
        os.kill(int(left), 0)  # the loop of the first start, still there
    os.kill(int(left), signal.SIGKILL)  # and with it the lock
    box.loop("exit 1")
    assert lifecycle.up(config, sync=False) is False
    assert "none was left running" in capsys.readouterr().out


def test_a_lock_that_is_refused_every_time_is_named_with_what_to_check(box, capsys):
    """"Run dgxm up again" alone would send the reader in a circle."""
    box.no_processes()
    lock = box.home / ".local/state/dgx-monarch/worker-generation.lock"
    lock.touch()
    lock.chmod(0o640)
    for command, said in (("up", "it first ends a loop that is left, or names it"),
                          ("down", "worker: UNKNOWN (worker generation fence unavailable")):
        assert _commands(box.config())[command]() is None
        output = capsys.readouterr().out
        assert f"{said}; {LOCK_HINT})\n" in output and not MARKER.search(output)
    assert not box.started.exists()
    lock.chmod(0o600)
    assert lifecycle.down(box.config()) is True, capsys.readouterr().out


def test_an_install_whose_unit_runs_and_never_listens_is_not_called_active(box, monkeypatch, capsys):
    box.no_processes()
    monkeypatch.setattr(lifecycle_scripts, "LISTENER_WAIT_S", 0, raising=False)
    _listener_seen_at_look(monkeypatch, box, 10_000)
    assert lifecycle.install_systemd(box.config()) is False
    output = capsys.readouterr().out
    assert "systemd unit active" not in output
    assert f"the unit runs, but no loop of it was seen listening on {ADDRESS}" in output
    assert "it stays enabled and running" in output and "the last log line" in output
    assert "LISTENER=no" in output and not MARKER.search(output)
    assert "restart" in box.verbs()


@pytest.mark.parametrize(("answer", "state", "wait_s"), [
    ("echo activating; exit 3", "activating", 0),  # a loop that ends at once, between two tries of the unit
    ("echo failed; exit 3", "failed", 1000),  # longer than the run may take: only the stopped unit can end the wait
])
def test_an_install_whose_unit_does_not_stay_up_prints_its_state_and_its_log(
    box, monkeypatch, capsys, answer, state, wait_s,
):
    box.no_processes()
    box.unit_reads(answer)
    monkeypatch.setattr(lifecycle_scripts, "LISTENER_WAIT_S", wait_s, raising=False)
    _listener_seen_at_look(monkeypatch, box, 10_000)
    assert lifecycle.install_systemd(box.config()) is False
    output = capsys.readouterr().out
    assert "worker: systemd unit FAILED" in output and "the unit runs" not in output
    assert f"STATE={state}" in output and "LISTENER=no" in output and "the last log line" in output
    assert not MARKER.search(output)


@pytest.mark.parametrize(("listener", "active"), [("LISTENER=yes\n", True), ("LISTENER=no\n", False), ("", False)])
def test_an_install_is_active_only_with_the_listener_proof(monkeypatch, capsys, listener, active):
    answers = iter(("UNIT_ABSENT\n", f"UNIT_RESTARTED\nSTATE=active\n{listener}LINGER=yes\n"))
    monkeypatch.setattr(lifecycle, "_is_local", lambda _host: False)
    monkeypatch.setattr(lifecycle, "sync_package", lambda *_a, **_k: True)
    monkeypatch.setattr(lifecycle, "run_on_host",
                        lambda *_a, **_k: subprocess.CompletedProcess([], 0, next(answers), ""))
    config = ClusterConfig(hosts=(HostConfig("worker", ADDRESS),), transport_security="trusted_fabric")
    assert lifecycle.install_systemd(config) is active
    assert ("systemd unit active" in capsys.readouterr().out) is active


# How long a start may take, and what is said when it takes longer


@pytest.mark.parametrize("command", ["up", "install-service"])
@pytest.mark.parametrize("lost", ["no answer in time", "exit 255"])
def test_a_start_outlasts_every_wait_in_it_and_a_lost_one_is_not_called_failed(monkeypatch, capsys, command, lost):
    limits = []

    def run_on_host(_config, _host, script, timeout=60):
        if not any(f"systemctl --user {verb} dgxm-worker.service" in script for verb in ("start", "restart")):
            return subprocess.CompletedProcess([], 0, "UNIT_ABSENT\n", "")
        limits.append(timeout)
        if lost == "exit 255":
            return subprocess.CompletedProcess([], 255, "", "connection closed")
        raise subprocess.TimeoutExpired("ssh", timeout)

    monkeypatch.setattr(lifecycle, "_is_local", lambda _host: False)
    monkeypatch.setattr(lifecycle, "sync_package", lambda *_a, **_k: True)
    monkeypatch.setattr(lifecycle, "run_on_host", run_on_host)
    config = ClusterConfig(hosts=(HostConfig("worker", ADDRESS),), transport_security="trusted_fabric")
    if command == "up":
        assert lifecycle.up(config, sync=False) is None
    else:
        assert lifecycle.install_systemd(config) is None
    # The old unit's stop, the wait for its loop, the wait for the new listener and the sweep, one after the other;
    # a start also ends a unit whose loop never listened, and waits for that loop.
    [limit] = limits
    stops = 2 if command == "up" else 1
    assert limit >= (stops * (lifecycle_scripts.UNIT_STOP_TIMEOUT_S + loop_lookup.LOOP_STOP_WAIT_S)
                     + getattr(lifecycle_scripts, "LISTENER_WAIT_S", 0) + actor_sweep.SWEEP_TIMEOUT_S + 10)
    output = capsys.readouterr().out
    assert f"(can take up to {limit} s)" in output
    assert "worker: UNKNOWN (" in output and "FAILED" not in output
    if lost == "exit 255":
        assert "lifecycle transport exited 255" in output
    else:
        said = f"did not answer within {limit} s" if command == "up" else f"nothing within {limit} s"
        assert said in output and "transport unavailable" not in output
        assert "may still finish there" in output


def test_a_host_that_never_answers_an_updates_start_leaves_the_next_one_its_time(monkeypatch, capsys):
    """The updater that runs this start can be 1.4.0's, which gives all hosts 180 s together, not 180 s each."""
    hosts = (HostConfig("worker-a", "tcp://192.0.2.2:26600"), HostConfig("worker-b", "tcp://192.0.2.3:26600"))
    spent = []

    def run_on_host(_config, host, _script, timeout=60):
        if host.name == "worker-a":
            spent.append(timeout)
            raise subprocess.TimeoutExpired("ssh", timeout)
        return subprocess.CompletedProcess([], 0, f"START_BEGAN\nSTARTED_SYSTEMD\n{SWEEP_OK}\n", "")

    monkeypatch.setattr(lifecycle, "_is_local", lambda _host: False)
    monkeypatch.setattr(lifecycle, "run_on_host", run_on_host)
    config = ClusterConfig(hosts=hosts, transport_security="trusted_fabric")
    assert lifecycle.up(config, sync=False, generation="u-0123456789ab-0123456789abcdef") is None
    # The update's stop was confirmed before, so no unit and no old loop is left to wait for.
    needs = lifecycle_scripts.LISTENER_WAIT_S + actor_sweep.SWEEP_TIMEOUT_S
    [limit] = spent
    # This host may also have to wait for a loop that never listened; the next one needs time to start its Worker.
    assert needs + loop_lookup.LOOP_STOP_WAIT_S + 10 <= limit <= 180 - needs
    output = capsys.readouterr().out
    assert f"worker-a: UNKNOWN (the start did not answer within {limit} s" in output and "worker-b: up (" in output


# What a script that failed said, in words


@pytest.mark.parametrize(("stdout", "stderr", "mode", "said"), [
    ("START_BEGAN\nCLEARED_FAILED_UNIT\nFAILED_SYSTEMD\nDec 01 10:00:00 worker python[12]: OSError: [Errno 98]\n",
     "", ", systemd",
     ["the new loop was not seen listening in time, and none was left running",
      "Dec 01 10:00:00 worker python[12]: OSError: [Errno 98]"]),
    # The start checks the unit twice, so the drop-in it lists comes twice.
    (f"{VENDOR_DROPIN}\n{VENDOR_DROPIN}\nSTART_BEGAN\nFAILED_SYSTEMD\n", "", ", systemd",
     ["the new loop was not seen listening in time, and none was left running", VENDOR_NOTE]),
    ("START_BEGAN\nFAILED_GENERATION_INVALIDATION\n", "", "",
     ["the record of its Worker (~/.local/state/dgx-monarch/worker-generation) could not be removed, "
      "so no Worker was stopped or started"]),
    ("START_BEGAN\nFAILED_GENERATION_RECORD\n", "a warning of the login shell\n", "",
     ["the new Worker was gone right after its start was recorded, or that record could not be confirmed, "
      "and none was left running", "stderr: a warning of the login shell"]),
], ids=["not-listening", "distribution-drop-in", "record-not-removed", "record-not-confirmed"])
def test_a_failed_start_says_why_in_words(monkeypatch, capsys, stdout, stderr, mode, said):
    monkeypatch.setattr(lifecycle, "_is_local", lambda _host: False)
    monkeypatch.setattr(lifecycle, "run_on_host", lambda *_a, **_k: subprocess.CompletedProcess(
        [], 0, f"{stdout}{SWEEP_OK}\n", stderr))
    config = ClusterConfig(hosts=(HostConfig("worker", ADDRESS),), transport_security="trusted_fabric")
    assert lifecycle.up(config, sync=False) is False
    output = capsys.readouterr().out
    lines = [line.strip() for line in output.splitlines()]
    begin = lines.index(f"worker: FAILED ({ADDRESS}{mode})") + 1
    assert lines[begin:begin + len(said)] == said and not MARKER.search(output)
    assert output.count("drop-in") == said.count(VENDOR_NOTE)


@pytest.mark.parametrize(("code", "stdout", "stderr", "said"), [
    (1, f"UNIT_ABSENT\nUNIT_PUBLISHED\n{VENDOR_DROPIN}\n",
     "Failed to enable unit: Access denied\n",
     ["The new unit file is in place, but the unit was not enabled or started and no loop was stopped.",
      "stderr: Failed to enable unit: Access denied", VENDOR_NOTE]),
    (75, "UNIT_OWNED\nUNKNOWN_GENERATION_FENCE\n", "",
     ["The package there was updated; no unit was changed and no Worker was stopped or started; finish or stop every "
      "other render on these Workers, then rerun dgxm install-service.",
      "the lock on the record of its Worker (~/.local/state/dgx-monarch/worker-generation) is held or could not be "
      "taken, so no Worker was stopped or started"]),
    (1, "UNIT_ABSENT\n", "",
     ["The package there was updated; no unit was changed and no Worker was stopped or started.",
      "the script gave no reason"]),
], ids=["enable-refused", "record-locked", "no-reason"])
def test_an_install_that_ended_early_says_how_far_it_came_in_words(monkeypatch, capsys, code, stdout, stderr, said):
    answers = iter((subprocess.CompletedProcess([], 0, "UNIT_ABSENT\n", ""),
                    subprocess.CompletedProcess([], code, stdout, stderr)))
    monkeypatch.setattr(lifecycle, "_is_local", lambda _host: False)
    monkeypatch.setattr(lifecycle, "sync_package", lambda *_a, **_k: True)
    monkeypatch.setattr(lifecycle, "run_on_host", lambda *_a, **_k: next(answers))
    config = ClusterConfig(hosts=(HostConfig("worker", ADDRESS),), transport_security="trusted_fabric")
    unknown = code == 75  # a script that ends so says that it cannot tell the outcome
    assert lifecycle.install_systemd(config) is (None if unknown else False)
    output = capsys.readouterr().out
    lines = [line.strip() for line in output.splitlines()]
    begin = lines.index("worker: UNKNOWN (the install did not confirm its end: exit 75)" if unknown
                        else "worker: systemd unit FAILED") + 1
    assert lines[begin:begin + len(said)] == said and not MARKER.search(output)


@pytest.mark.parametrize("refused", [True, False])
def test_an_install_whose_restart_systemd_refused_says_that_it_may_still_start(box, monkeypatch, capsys, refused):
    """The unit has Restart=on-failure, so systemd may bring the Worker up seconds later."""
    box.no_processes()
    _listener_seen_at_look(monkeypatch, box, 1)
    if refused:
        tool = box.tools / "systemctl"
        tool.write_text(tool.read_text().replace(
            'case " $* " in\n', 'case " $* " in\n  *" restart "*) echo "Job for dgxm-worker.service failed" >&2; '
            "exit 1;;\n", 1))
    assert lifecycle.install_systemd(box.config()) is not refused
    output = capsys.readouterr().out
    assert "restart" in box.verbs() and not MARKER.search(output)
    if refused:
        assert ("    The new unit file is in place and enabled; systemd did not confirm the restart and may still try "
                "it again, so read `dgxm status` first.\n    stderr: Job for dgxm-worker.service failed\n") in output
        assert "was not started again" not in output
    else:
        assert "worker: systemd unit active" in output


# A script that never ran


def _commands(config: ClusterConfig) -> dict[str, object]:
    return {
        "up": lambda: lifecycle.up(config, sync=False), "down": lambda: lifecycle.down(config),
        "install-service": lambda: lifecycle.install_systemd(config),
        "uninstall": lambda: lifecycle.units_are_removable(config),
    }


@pytest.mark.parametrize("command", ["up", "down", "install-service", "uninstall"])
@pytest.mark.parametrize("fault", ["missing", "not executable", "home is a link"])
def test_a_script_that_never_ran_names_what_kept_it_from_running(box, tmp_path, capsys, command, fault):
    """Through the real lock wrapper: no Python at cluster.python, or a home folder the lock refuses."""
    python = tmp_path / "venv-python"
    if fault == "not executable":
        python.write_text("", encoding="ascii")
        python.chmod(0o600)
    elif fault == "home is a link":
        python = Path(sys.executable)
        real, link = box.home, tmp_path / "linked-home"
        link.symlink_to(real)
        box.home = link
    result = _commands(box.config(python=str(python)))[command]()
    output = capsys.readouterr().out
    assert result is None, output
    assert "worker: UNKNOWN (" in output and "nothing was " in output
    assert "REFUSED_FOREIGN_UNIT" not in output and "no terminal lifecycle marker" not in output
    if fault == "home is a link":
        assert "exit 1" in output and "the home folder of this account is a symbolic link" in output
    else:
        assert "FAILED_WORKER_INTERPRETER: the shell could not run cluster.python there" in output
        assert f"exit {127 if fault == 'missing' else 126}" in output


def test_the_copys_lock_names_a_home_that_is_a_link_too(box, tmp_path):
    link = tmp_path / "linked-home"
    link.symlink_to(box.home)
    box.home = link
    result = box.run(locked_rsync_path(sys.executable, ".local/share/dgx-monarch/src") + " --version", 30)
    assert result.returncode == 1 and "the home folder of this account is a symbolic link" in result.stderr


@pytest.mark.parametrize("began", ["STOP_BEGAN", "START_BEGAN"])
def test_a_script_that_began_is_never_said_to_have_changed_nothing(monkeypatch, capsys, began):
    monkeypatch.setattr(lifecycle, "_is_local", lambda _host: False)
    monkeypatch.setattr(lifecycle, "run_on_host", lambda *_a, **_k: subprocess.CompletedProcess(
        [], 127, f"{began}\n", "bash: line 9: systemctl: command not found"))
    config = ClusterConfig(hosts=(HostConfig("worker", ADDRESS),), transport_security="trusted_fabric")
    assert (lifecycle.down(config) if began == "STOP_BEGAN" else lifecycle.up(config, sync=False)) is None
    output = capsys.readouterr().out
    assert "UNKNOWN (no terminal lifecycle marker, exit 127; stderr: bash: line 9: systemctl" in output
    assert "nothing was" not in output and "cluster.python" not in output


def test_a_real_start_that_began_and_met_no_system_python_blames_no_interpreter(box, monkeypatch, capsys):
    """Its first change runs on the system Python, whose exit 127 is not the one of a missing cluster.python."""
    monkeypatch.setattr(lifecycle_generation, "SYSTEM_PYTHON", "/nonexistent/python3")
    box.no_processes()
    assert lifecycle.up(box.config(), sync=False) is None
    output = capsys.readouterr().out
    assert "UNKNOWN (no terminal lifecycle marker, exit 127; stderr: " in output and "No such file or directory" in output
    assert "nothing was" not in output and "FAILED_WORKER_INTERPRETER" not in output


# A copy that fails after another host got its package


@pytest.mark.parametrize(("ends", "synced", "named"), [
    ([0, 23], False, "worker-a, worker-b"), ([0, 255], None, "worker-a, worker-b"),
    ([0, "timeout"], None, "worker-a, worker-b"), ([0, "no rsync"], False, "worker-a"),
    ([12], False, "worker-a"), (["no rsync"], False, ""),
])
def test_a_restart_whose_copy_fails_names_the_hosts_that_may_hold_the_new_package(
    monkeypatch, capsys, caplog, ends, synced, named,
):
    """Their Workers keep the old code in memory, so a render there would mix two releases."""
    config = ClusterConfig(
        hosts=(HostConfig("worker-a", "tcp://192.0.2.2:26600"), HostConfig("worker-b", "tcp://192.0.2.3:26600")),
        transport_security="trusted_fabric")
    answers = iter(ends)

    def rsync(command, **_kwargs):
        assert command[0] == "rsync"
        end = next(answers)
        if end == "timeout":
            raise subprocess.TimeoutExpired("rsync", 120)
        if end == "no rsync":
            raise FileNotFoundError("rsync")
        return subprocess.CompletedProcess(command, end, "", "no space left on device")

    monkeypatch.setattr(lifecycle, "restart_preflight", lambda *_a: True)
    monkeypatch.setattr(lifecycle, "_is_local", lambda _host: False)
    monkeypatch.setattr(lifecycle, "run_on_host",
                        lambda *_a, **_k: subprocess.CompletedProcess([], 0, "PLAIN\n", ""))
    monkeypatch.setattr(lifecycle, "down", lambda *_a, **_k: pytest.fail("a Worker was stopped"))
    monkeypatch.setattr(lifecycle.subprocess, "run", rsync)
    with caplog.at_level(logging.WARNING):
        assert lifecycle.restart(config) is synced
    output = capsys.readouterr().out
    assert output.rstrip().endswith("restart refused before stopping any Worker service")
    if named:
        assert (f"the package on {named} may now be new or partly new, and a Worker there still runs the old one. "
                "Do not render on an attached mesh") in output
    else:
        assert "the package on" not in output
    # The copy's own warning says it for `up` and install-service too, for the host whose copy was cut.
    cut = ends[-1] != "no rsync"
    assert (f"the package on worker-{'a' if len(ends) == 1 else 'b'} may now be partly new" in caplog.text) is cut


# What an uninstall leaves behind


@pytest.mark.parametrize("linked", [True, False])
def test_an_uninstall_names_the_source_link_it_leaves_and_how_to_remove_it(box, tmp_path, capsys, linked):
    """Without the unit beside it, the next start refuses that link, so the operator needs the command."""
    source = box.home / ".local/share/dgx-monarch/src"
    checkout = tmp_path / "checkout"
    checkout.mkdir()
    source.parent.mkdir(parents=True)
    if linked:
        source.symlink_to(checkout)
    else:
        source.mkdir()
    box.with_unit()
    _tool(box.tools, "systemctl", f'case " $* " in *" show "*) if [ -f "{box.unit}" ]; then\n'
          f'  printf "LoadState=loaded\\nFragmentPath={box.unit}\\nDropInPaths=\\n"\n'
          '  else printf "LoadState=not-found\\nFragmentPath=\\nDropInPaths=\\n"; fi;;\n'
          '  *" is-active "*) echo inactive; exit 4;; esac\nexit 0\n')
    config = box.config()
    assert lifecycle.uninstall_systemd(config) is True, capsys.readouterr().out
    assert not box.unit.exists() and source.is_symlink() is linked
    told = "rm ~/.local/share/dgx-monarch/src"
    assert (told in capsys.readouterr().out) is linked

    probe = box.run(managed_source_probe(config, config.hosts[0]), 30)
    assert ("FAILED_SOURCE_LAYOUT" in probe.stdout) is linked
    if linked:
        assert box.run(told, 30).returncode == 0 and checkout.is_dir()
        assert box.run(managed_source_probe(config, config.hosts[0]), 30).stdout.split() == ["PLAIN"]
