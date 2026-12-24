"""A stop and a start wait for the old Worker loop to end, and never kill one that does not.

The old loop is a real child process of this test. It listens on an address
nothing else uses, and the real pgrep and pkill, which match that address
alone, find it and tell it to stop. A start runs a small real loop in place of
the Worker. The actor sweep is a stand-in, so no other process is looked at or
signalled.
"""
from __future__ import annotations

import contextlib
import os
import shlex
import shutil
import signal
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from dgx_monarch.cli import (
    actor_sweep,
    lifecycle,
    lifecycle_scripts,
    loop_lookup,
    update_worker_lifecycle,
)
from dgx_monarch.cli.worker_health import _proc_listener_target
from dgx_monarch.config import ClusterConfig, HostConfig
from test_lifecycle_process_checks import _manager, _no_sweep, _private_home, _tool, _unit

pytestmark = pytest.mark.skipif(shutil.which("pgrep") is None or shutil.which("pkill") is None, reason="needs procps")

# IP_FREEBIND (15) binds an address no interface has, as the documentation addresses are.
LOOP = """
import signal, socket, sys, time
how, address = sys.argv[1], sys.argv[sys.argv.index("--address") + 1]
listener = socket.socket()
listener.setsockopt(socket.IPPROTO_IP, 15, 1)
listener.bind(("192.0.2.77", int(address.rpartition(":")[2])))
listener.listen(1)
if how == "slow":
    def end(*_):
        time.sleep(2)
        sys.exit(0)
    signal.signal(signal.SIGTERM, end)
elif how == "deaf":
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
signal.alarm(120)
print("ready", flush=True)
while True:
    time.sleep(60)
"""
OWN_UNIT = "# dgxm-managed-unit-v1\n[Service]\nExecStart=/bin/true\n"


@pytest.fixture
def loops(tmp_path, monkeypatch):
    """``start(how)`` runs one old loop; the commands under test run against ``config``."""
    home, timeouts = _private_home(tmp_path), []

    def run_on_host(_config, _host, script, timeout=60):
        timeouts.append(timeout)
        return subprocess.run(
            ["bash", "-s"], input=script, capture_output=True, text=True, timeout=timeout,
            env={"HOME": str(home), "USER": "operator", "PATH": f"{tmp_path / 'bin'}:/usr/bin:/bin"})

    _no_sweep(monkeypatch)
    monkeypatch.setattr(lifecycle, "_is_local", lambda _host: False)
    monkeypatch.setattr(lifecycle, "locked_script", lambda _python, script, **_kwargs: script)
    monkeypatch.setattr(lifecycle, "sync_package", lambda *_a: True)
    monkeypatch.setattr(lifecycle, "run_on_host", run_on_host)
    # The pid in the port makes the address this run's own.
    host = HostConfig("worker", f"tcp://192.0.2.77:{20000 + os.getpid() % 40000}")
    # The interpreter of the Worker: a loop runs the small one, a check the real interpreter.
    _tool(tmp_path / "bin", "worker-python",
          'case " $* " in *" -m dgx_monarch.cli.worker_loop "*) '
          f'exec {shlex.quote(sys.executable)} -c {shlex.quote(LOOP)} new "$@";; esac\n'
          f'exec {shlex.quote(sys.executable)} "$@"\n')
    config = ClusterConfig(hosts=(host,), transport_security="trusted_fabric",
                           python_bin=str(tmp_path / "bin" / "worker-python"))
    started: list[subprocess.Popen] = []

    def start(how: str) -> subprocess.Popen:
        child = subprocess.Popen(
            [sys.executable, "-c", LOOP, how, "-m", "dgx_monarch.cli.worker_loop", "--address", host.address],
            stdout=subprocess.PIPE, text=True)
        started.append(child)
        assert child.stdout is not None and child.stdout.readline() == "ready\n"
        if how == "suspended":
            child.send_signal(signal.SIGSTOP)
        return child

    def pids(at: HostConfig = host) -> list[int]:
        found = subprocess.run(["pgrep", "-f", "--", f"--address {at.address}( |$)"], capture_output=True, text=True)
        return [int(pid) for pid in found.stdout.split()]

    def listening(at: HostConfig = host) -> bool:
        table, endpoint = _proc_listener_target(at.address)
        rows = [line.split() for line in Path(table).read_text().splitlines()]
        return any(row[1] == endpoint and row[3] == "0A" for row in rows)

    def with_unit(on_stop: str = ":") -> Path:
        """Give the host a Worker unit and a user manager that answers; returns the record of its calls.

        ``on_stop`` is what the manager does to the unit's own processes when it is told to stop the unit;
        a restart starts a new loop.
        """
        unit = _unit(home, OWN_UNIT)
        new = f"worker-python -m dgx_monarch.cli.worker_loop --address {host.address} >/dev/null 2>&1 </dev/null &"
        tools, calls = _manager(tmp_path, f"LoadState=loaded\\nFragmentPath={unit}\\nDropInPaths=\\n")
        manager = tools / "systemctl"
        manager.write_text(manager.read_text().replace(
            'case " $* " in\n', f'case " $* " in *" stop "*) {on_stop};; *" restart "*) {new} :;; esac\ncase " $* " in\n', 1))
        _tool(tools, "loginctl", "echo yes\n")
        _tool(tools, "journalctl", "exit 0\n")
        for name in ("pgrep", "pkill"):
            (tools / name).unlink()
        return calls

    yield SimpleNamespace(start=start, config=config, pids=pids, listening=listening, with_unit=with_unit,
                          timeouts=timeouts)
    for child in started:
        with contextlib.suppress(ProcessLookupError):
            child.send_signal(signal.SIGCONT)
            child.kill()
        child.wait(timeout=10)
        child.stdout.close()
    for pid in pids():  # the loop a start under test left running
        with contextlib.suppress(ProcessLookupError):
            os.kill(pid, signal.SIGKILL)


def _wait_one_second(monkeypatch) -> None:
    assert loop_lookup.LOOP_STOP_WAIT_S == lifecycle_scripts.LOOP_STOP_WAIT_S == 10
    for module in (loop_lookup, lifecycle_scripts):
        monkeypatch.setattr(module, "LOOP_STOP_WAIT_S", 1)


def _still_there(output: str, loop: subprocess.Popen) -> None:
    """The one line about the old loop names it, says nothing was killed and gives the next step."""
    [note] = [line for line in output.splitlines() if str(loop.pid) in line]
    assert note.startswith(f"    worker: its Worker loop (pid {loop.pid}) was told to stop and is still there after 1 s. ")
    assert "Nothing was killed" in note and "Once it is gone, run dgxm restart, or dgxm down" in note
    assert "LOOP_STILL_THERE" not in output
    time.sleep(0.5)  # a killed process needs a moment to be gone
    assert loop.poll() is None


def test_a_stop_waits_for_a_loop_that_needs_two_seconds_to_end(loops, capsys):
    loop, began = loops.start("slow"), time.monotonic()
    assert lifecycle.down(loops.config) is True, capsys.readouterr().out
    # It went on once the loop was gone, and did not sit out the whole wait.
    assert time.monotonic() - began < loop_lookup.LOOP_STOP_WAIT_S - 1
    assert loop.wait(timeout=5) == 0
    assert "worker: down" in capsys.readouterr().out


@pytest.mark.parametrize("how", ["deaf", "suspended"])
def test_a_loop_that_does_not_end_is_named_and_not_killed(loops, monkeypatch, capsys, how):
    _wait_one_second(monkeypatch)
    loop, began = loops.start(how), time.monotonic()
    assert lifecycle.down(loops.config) is False
    assert time.monotonic() - began >= 1
    output = capsys.readouterr().out
    assert "worker: FAILED (host reported a stop failure)" in output and "worker: down" not in output
    _still_there(output, loop)

    # The advice for a suspended one is right: it then ends by the signal it already got.
    if how == "suspended":
        loop.send_signal(signal.SIGCONT)
        assert loop.wait(timeout=10) == -signal.SIGTERM
        assert lifecycle.down(loops.config) is True


def test_a_start_waits_for_the_old_loop_and_only_the_new_one_holds_the_port(loops, capsys):
    """The old loop still listened after half a second, so the start took it for the new one, which could not bind."""
    old, began = loops.start("slow"), time.monotonic()
    assert lifecycle.up(loops.config, sync=False) is True, capsys.readouterr().out
    assert time.monotonic() - began < loop_lookup.LOOP_STOP_WAIT_S - 1
    assert old.wait(timeout=5) == 0
    [new] = loops.pids()
    assert new != old.pid and loops.listening()
    output = capsys.readouterr().out
    assert f"worker: up ({loops.config.hosts[0].address}, nohup)" in output
    assert loops.timeouts == [lifecycle_scripts.START_RUN_TIMEOUT_S]
    assert output.startswith(f"  worker: starting the Worker (can take up to {lifecycle_scripts.START_RUN_TIMEOUT_S} s)\n")


@pytest.mark.parametrize("by", ["nohup", "systemd"])
@pytest.mark.parametrize("how", ["deaf", "suspended"])
def test_a_start_starts_nothing_beside_an_old_loop_that_does_not_end(loops, monkeypatch, capsys, how, by):
    _wait_one_second(monkeypatch)
    calls = loops.with_unit() if by == "systemd" else None
    old, began = loops.start(how), time.monotonic()
    assert lifecycle.up(loops.config, sync=False) is False
    assert time.monotonic() - began >= 1
    output = capsys.readouterr().out
    assert "worker: up" not in output
    unit = "; systemd was told to stop its unit" if by == "systemd" else ""
    assert f"  worker: FAILED (an old Worker loop is still there, so no new one was started{unit})\n" in output
    assert "actor sweep" not in output  # the start ended before it, so no sweep failed
    _still_there(output, old)
    assert loops.pids() == [old.pid]
    if calls is not None:
        words = calls.read_text().split()
        assert "stop" in words and "start" not in words

    # Once it is gone, the next start goes through.
    if how == "suspended" and by == "nohup":
        old.send_signal(signal.SIGCONT)
        assert old.wait(timeout=10) == -signal.SIGTERM
        assert lifecycle.up(loops.config, sync=False) is True, capsys.readouterr().out
        assert loops.listening() and old.pid not in loops.pids()


def test_an_install_starts_its_unit_once_the_old_loop_is_gone(loops, capsys):
    calls = loops.with_unit()
    old, began = loops.start("slow"), time.monotonic()
    assert lifecycle.install_systemd(loops.config) is True, capsys.readouterr().out
    assert 2 <= time.monotonic() - began < loop_lookup.LOOP_STOP_WAIT_S - 1
    assert old.wait(timeout=5) == 0 and "restart" in calls.read_text().split()
    bound = lifecycle_scripts.INSTALL_RUN_TIMEOUT_S
    assert loops.timeouts[-1] == bound
    assert f"  worker: installing the unit and starting it (can take up to {bound} s)\n" in capsys.readouterr().out


def test_a_second_install_moves_the_running_unit_to_its_new_address(loops, tmp_path, capsys):
    """No loop search for the new address finds the old loop, so only the manager can end it.

    This manager keeps what it started: a start changes nothing while the unit
    runs, a stop ends its loop, and only then does a start read the unit file.
    """
    calls = loops.with_unit()
    unit = tmp_path / "home/.config/systemd/user/dgxm-worker.service"
    loop, tools = tmp_path / "loop-pid", tmp_path / "bin"
    recorded = (tools / "systemctl").read_text().replace("*) worker-python ", "*) : worker-python ")
    _tool(tools, "recorded-systemctl", recorded.split("\n", 1)[1])
    _tool(tools, "systemctl", f"""
case " $* " in *" stop "*|*" restart "*)
  if [ -s "{loop}" ]; then
    kill "$(cat "{loop}")" 2>/dev/null
    while kill -0 "$(cat "{loop}")" 2>/dev/null; do sleep 0.05; done
    rm -f "{loop}"
  fi;; esac
case " $* " in *" start "*|*" restart "*)
  if [ ! -s "{loop}" ]; then
    address=$(grep '^ExecStart=' "{unit}" | grep -o 'tcp://[0-9.]*:[0-9]*' | head -n 1)
    worker-python -m dgx_monarch.cli.worker_loop --address "$address" >/dev/null 2>&1 </dev/null &
    echo $! > "{loop}"
  fi;; esac
exec recorded-systemctl "$@"
""")
    [first] = loops.config.hosts
    host, _, port = first.address.rpartition(":")
    second = replace(first, address=f"{host}:{int(port) + 1}")
    moved = replace(loops.config, hosts=(second,))
    try:
        assert lifecycle.install_systemd(loops.config) is True, capsys.readouterr().out
        old = int(loop.read_text())
        assert loops.listening(first) and not loops.listening(second)

        assert lifecycle.install_systemd(moved) is True, capsys.readouterr().out
        assert "worker: systemd unit active" in capsys.readouterr().out
        assert int(loop.read_text()) != old and not loops.pids(first)
        assert loops.listening(second) and not loops.listening(first)
        assert second.address in unit.read_text() and first.address not in unit.read_text()
        assert calls.read_text().split().count("restart") == 2

        # The same address once more replaces the loop and leaves one of everything.
        before = int(loop.read_text())
        assert lifecycle.install_systemd(moved) is True, capsys.readouterr().out
        assert loops.pids(second) == [int(loop.read_text())] != [before]
        assert loops.listening(second) and not loops.pids(first)
        assert [path.name for path in unit.parent.iterdir() if path.is_file()] == [unit.name]
    finally:
        for pid in loops.pids(second):
            os.kill(pid, signal.SIGKILL)


def test_an_install_leaves_the_units_own_stuck_loop_to_systemd(loops, monkeypatch, capsys):
    """systemd kills a unit's own loop after the unit's stop time, as in a start; only one outside it is waited for."""
    _wait_one_second(monkeypatch)
    old = loops.start("deaf")
    calls = loops.with_unit(on_stop=f"kill -KILL {old.pid}")
    assert lifecycle.install_systemd(loops.config) is True, capsys.readouterr().out
    words = calls.read_text().split()
    assert words.index("stop") < words.index("restart")
    assert old.wait(timeout=5) == -signal.SIGKILL


def test_an_install_starts_no_unit_beside_an_old_loop_that_does_not_end(loops, monkeypatch, capsys):
    _wait_one_second(monkeypatch)
    calls = loops.with_unit()
    old = loops.start("deaf")
    assert lifecycle.install_systemd(loops.config) is False
    output = capsys.readouterr().out
    assert "worker: FAILED (an old Worker loop is still there, so the unit was not started)" in output
    assert "in place and enabled; the unit was told to stop and was not started again." in output
    _still_there(output, old)
    assert "enable" in calls.read_text().split() and "restart" not in calls.read_text().split()


@pytest.mark.parametrize(("lost", "line"), [
    (subprocess.TimeoutExpired("ssh", 285), "the start did not answer within 285 s; it may "
     "still finish there, so read dgxm status before you start it again"),
    (OSError("no ssh here"), "lifecycle transport unavailable"),
], ids=["no-answer-in-time", "no-transport"])
def test_a_start_without_an_answer_says_what_it_may_have_done(loops, monkeypatch, capsys, lost, line):
    def run_on_host(*_a, **_k):
        raise lost

    monkeypatch.setattr(lifecycle, "run_on_host", run_on_host)
    assert lifecycle.up(loops.config, sync=False) is None
    assert f"  worker: UNKNOWN ({line})\n" in capsys.readouterr().out


def test_a_start_inside_an_update_that_gets_no_answer_leaves_time_for_the_next_host(loops, monkeypatch, capsys):
    """An update gives the starts of all hosts one limit together, so one lost host must not use it up."""
    asked = []

    def run_on_host(_config, host, _script, timeout=30):
        asked.append((host.name, timeout))
        if host.name == "worker":
            raise subprocess.TimeoutExpired(["ssh", "worker"], timeout)
        return subprocess.CompletedProcess([], 0, "STARTED_NOHUP\n", "")

    monkeypatch.setattr(lifecycle, "run_on_host", run_on_host)
    config = replace(loops.config, hosts=(*loops.config.hosts, HostConfig("worker-b", "tcp://192.0.2.78:26600")))
    assert lifecycle.up(config, sync=False, generation="u-0123456789ab-0123456789abcdef") is None
    assert asked == [("worker", 75), ("worker-b", 75)]
    output = capsys.readouterr().out
    assert "  worker: starting the Worker (can take up to 75 s)\n" in output
    assert "  worker: UNKNOWN (the start did not answer within 75 s; it may still finish there, " in output


def test_the_starts_of_all_hosts_fit_into_the_limit_an_update_gives_them():
    one = lifecycle_scripts.start_run_timeout_s("u-0123456789ab-0123456789abcdef")
    # An update that starts from an earlier release has that release's limit, 180 s for all hosts.
    assert 2 * one + 30 <= 180
    # The start sweeps the actors, and may first wait for a new loop to listen and then to end.
    assert one >= actor_sweep.SWEEP_TIMEOUT_S + lifecycle_scripts.LISTENER_WAIT_S + loop_lookup.LOOP_STOP_WAIT_S + 10
    for hosts in (1, 2, 3, 8):
        assert update_worker_lifecycle.start_child_timeout_s(hosts) >= max(180, hosts * one + 30)


def test_a_stop_run_and_a_start_run_leave_time_for_every_wait_in_them():
    # A start also ends a new loop that never listened, which an install leaves to systemd.
    waits = (lifecycle_scripts.UNIT_STOP_TIMEOUT_S, loop_lookup.LOOP_STOP_WAIT_S, actor_sweep.SWEEP_TIMEOUT_S)
    looks = 2 * (actor_sweep.BEFORE_STOP_TIMEOUT_S + 1)
    assert lifecycle_scripts.STOP_RUN_TIMEOUT_S >= sum(waits) + looks + 10
    assert lifecycle_scripts.INSTALL_RUN_TIMEOUT_S >= sum(waits) + lifecycle_scripts.LISTENER_WAIT_S + 30
    assert lifecycle_scripts.START_RUN_TIMEOUT_S >= lifecycle_scripts.INSTALL_RUN_TIMEOUT_S + sum(waits[:2])


@pytest.mark.parametrize("line", ["LOOP_STILL_THERE", "LOOP_STILL_THERE 12;reboot", "LOOP_STILL_THEREX 12", ""])
def test_only_a_line_with_pids_is_read_as_a_loop_that_is_still_there(line):
    assert loop_lookup.loop_notes(line) == []
