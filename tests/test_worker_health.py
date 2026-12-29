"""Worker-loop health checks that never open the Monarch socket."""
from __future__ import annotations

import socket
import subprocess

import pytest

from dgx_monarch.cli import lifecycle
from dgx_monarch.cli.worker_health import (
    _proc_listener_target,
    passive_worker_health,
    worker_service_row,
)
from dgx_monarch.config import ClusterConfig, HostConfig


def _config(address: str = "tcp://192.0.2.2:26600") -> tuple[ClusterConfig, HostConfig]:
    host = HostConfig(name="worker", address=address)
    return ClusterConfig(hosts=(host,)), host


def test_proc_listener_target_encodes_ipv4_kernel_format():
    assert _proc_listener_target("tcp://192.0.2.2:26600") == (
        "/proc/net/tcp",
        "020200C0:67E8",
    )


def test_proc_listener_target_encodes_ipv6_kernel_format():
    assert _proc_listener_target("tcp://[2001:db8::2]:26600") == (
        "/proc/net/tcp6",
        "B80D0120000000000000000002000000:67E8",
    )


@pytest.mark.parametrize(
    ("process", "listener", "owner", "expected"),
    [
        ("running", "listening", "loop", True),
        ("running", "not_listening", "other", False),
        ("stopped", "listening", "other", False),
        ("stopped", "not_listening", "other", False),
        # A proc table this host could not read is not a definite answer: one
        # observed half up and the other unknown leaves the pair unknown.
        ("running", "unknown", "unknown", None),
        # A loop runs and the port listens, but the listener is another
        # process's: the loop cannot serve, which is a definite failure.
        ("running", "listening", "other", False),
        # Whose listener it is could not be read: no verdict either way.
        ("running", "listening", "unknown", None),
        ("running", "listening", None, None),
    ],
)
def test_passive_health_requires_process_listener_agreement(
    process: str,
    listener: str,
    owner: str | None,
    expected: bool | None,
):
    config, host = _config()
    owner_line = "" if owner is None else f"OWNER={owner}\n"

    def runner(*_args, **_kwargs):
        return subprocess.CompletedProcess(
            [], 0, f"MODE=nohup\nPROCESS={process}\nLISTENER={listener}\n{owner_line}", ""
        )

    health = passive_worker_health(config, host, runner=runner)
    assert health["healthy"] is expected


def test_passive_health_never_opens_the_monarch_socket(monkeypatch):
    config, host = _config("tcp://[2001:db8::2]:26600")
    scripts = []
    monkeypatch.setattr(
        socket,
        "create_connection",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("Monarch worker sockets are not readiness probes")
        ),
    )

    def runner(_config, _host, script, timeout=30):
        scripts.append((script, timeout))
        return subprocess.CompletedProcess(
            [], 0, "MODE=systemd\nPROCESS=running\nLISTENER=listening\nOWNER=loop\n", ""
        )

    assert passive_worker_health(config, host, runner=runner)["healthy"]
    assert "/proc/net/tcp6" in scripts[0][0]
    assert 'pgrep -u "$DGXM_ACCOUNT_UID" -f --' in scripts[0][0]
    assert scripts[0][0].count("echo PROCESS=running") == 1
    assert "elif [ $? -eq 1 ]; then" in scripts[0][0]
    assert "echo PROCESS=unknown" in scripts[0][0]
    # The ownership proof only reads descriptor links; nothing connects.
    for connector in ("/dev/tcp", "/dev/udp", "nc ", "ncat", "socat", "curl", "python"):
        assert connector not in scripts[0][0]


def test_passive_health_reports_failed_host_execution_as_unknown():
    config, host = _config()

    def runner(*_args, **_kwargs):
        return subprocess.CompletedProcess([], 255, "", "ssh failed")

    assert passive_worker_health(config, host, runner=runner) == {
        "running": None,
        "listening": None,
        "owner": None,
        "healthy": None,
        "mode": "unknown",
        "error": "host command exited 255",
    }


def _fleet(count: int = 3) -> tuple[ClusterConfig, tuple[HostConfig, ...]]:
    hosts = tuple(
        HostConfig(name=f"worker-{index}", address=f"tcp://192.0.2.{index}:26600")
        for index in range(1, count + 1)
    )
    return ClusterConfig(hosts=hosts), hosts


def test_a_timed_out_fleet_pass_reports_nothing_dead():
    """Timeouts and the unprobed remainder are unknown, never unhealthy.

    A host in `dead` authorizes a Worker service restart during attach, so a
    fleet-wide SSH stall must not read as a dead fleet.
    """
    from dgx_monarch.cli.worker_health import passive_unhealthy_workers

    config, hosts = _fleet()
    now = [0.0]
    timeouts: list[float] = []

    def runner(_config, _host, _script, timeout):
        timeouts.append(timeout)
        now[0] += timeout
        raise subprocess.TimeoutExpired("worker health", timeout)

    health = passive_unhealthy_workers(
        config,
        runner=runner,
        deadline=5.0,
        per_host_timeout=3.0,
        clock=lambda: now[0],
    )

    # One fleet-wide budget: two probes fit and the third never runs.
    assert timeouts == [3.0, 2.0]
    assert now[0] == 5.0
    assert health.dead == ()
    assert health.unobserved == tuple(host.address for host in hosts)


def test_an_observed_stopped_loop_is_the_only_thing_that_lands_in_dead():
    """Definite-dead and unobserved reach the caller as separate collections."""
    from dgx_monarch.cli.worker_health import passive_unhealthy_workers

    config, hosts = _fleet()
    answers = {
        hosts[0].address: "MODE=nohup\nPROCESS=stopped\nLISTENER=not_listening\n",
        hosts[1].address: "MODE=systemd\nPROCESS=running\nLISTENER=listening\nOWNER=loop\n",
    }

    def runner(_config, host, _script, timeout=30):
        stdout = answers.get(host.address)
        if stdout is None:
            return subprocess.CompletedProcess([], 255, "", "ssh failed")
        return subprocess.CompletedProcess([], 0, stdout, "")

    health = passive_unhealthy_workers(
        config, runner=runner, deadline=5.0, clock=lambda: 0.0)

    assert health.dead == (hosts[0].address,)
    assert health.unobserved == (hosts[2].address,)


def test_lifecycle_status_does_not_raw_connect_to_worker(monkeypatch, capsys):
    config, _host = _config()
    monkeypatch.setattr(
        socket,
        "create_connection",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("status must use passive worker health")
        ),
    )
    monkeypatch.setattr(
        lifecycle,
        "passive_worker_health",
        lambda *_args, **_kwargs: {
            "running": False,
            "listening": True,
            "healthy": False,
            "mode": "nohup",
        },
    )

    assert lifecycle.status(config) == [{
        "host": "worker",
        "loop": "stopped",
        "port": "open",
        "address": "tcp://192.0.2.2:26600",
        "mode": "nohup",
    }]
    assert "worker_service=STOPPED listener=open" in capsys.readouterr().out


def test_a_blind_host_probe_warns_instead_of_failing_the_doctor_row():
    """Unknown evidence must not read as a definite worker failure.

    Doctor's exit code is a verified update's authority to restore the prior
    release. A flaky SSH hop that never reached the host proves nothing about
    the loop, so it must not trigger that rollback.
    """
    config, host = _config()

    def timed_out(*_args, **_kwargs):
        raise subprocess.TimeoutExpired("ssh", 30)

    blind = passive_worker_health(config, host, runner=timed_out)
    status, name, detail, reason, critical = worker_service_row(
        "w1", host.address, blind)
    # Critical: a host this run could not reach makes the whole run
    # inconclusive, unlike an advisory local probe that could not run.
    assert (status, reason, critical) == ("WARN", "unobserved", True)
    assert name == "w1 worker service"
    assert "process=unknown listener=unknown" in detail

    def exited_255(*_args, **_kwargs):
        return subprocess.CompletedProcess([], 255, "", "ssh failed")

    assert worker_service_row("w1", host.address, passive_worker_health(
        config, host, runner=exited_255))[::3] == ("WARN", "unobserved")


def test_an_observed_stopped_loop_is_still_a_definite_failure():
    """The tri-state must not soften a loop the host reported as down."""
    config, host = _config()

    def stopped(*_args, **_kwargs):
        return subprocess.CompletedProcess(
            [], 0, "MODE=nohup\nPROCESS=stopped\nLISTENER=not_listening\n", "")

    health = passive_worker_health(config, host, runner=stopped)
    status, _name, detail, reason, critical = worker_service_row(
        "w1", host.address, health)
    assert (status, reason, critical) == ("FAIL", "", False)
    assert "process=stopped listener=not listening" in detail

    def healthy(*_args, **_kwargs):
        return subprocess.CompletedProcess(
            [], 0, "MODE=systemd\nPROCESS=running\nLISTENER=listening\nOWNER=loop\n", "")

    assert worker_service_row("w1", host.address, passive_worker_health(
        config, host, runner=healthy))[::3] == ("ok", "")


def _emitted_script(config, host) -> str:
    captured: list[str] = []

    def runner(_config, _host, script, timeout=30):
        captured.append(script)
        return subprocess.CompletedProcess([], 0, "MODE=nohup\n", "")

    passive_worker_health(config, host, runner=runner)
    return captured[0]


@pytest.mark.parametrize(
    ("pgrep_exit", "expected"),
    [(0, "PROCESS=running"), (1, "PROCESS=stopped"), (2, "PROCESS=unknown"),
     (3, "PROCESS=unknown"), (127, "PROCESS=unknown")],
)
def test_the_remote_script_maps_a_pgrep_fault_to_unknown(
    tmp_path, pgrep_exit: int, expected: str,
):
    """Run the real script text against a pgrep that exits each way.

    `pgrep` exits 1 for no match and 2 or 3 for a fault. Never write
    `&& running || stopped`: it reports every fault as a stopped loop, which is
    the evidence an auto-heal restart reads.
    """
    config, host = _config()
    stub = tmp_path / "pgrep"
    stub.write_text(f"#!/bin/sh\nexit {pgrep_exit}\n")
    stub.chmod(0o755)
    result = subprocess.run(
        ["/bin/sh", "-c", _emitted_script(config, host)],
        capture_output=True, text=True, timeout=30,
        env={"PATH": f"{tmp_path}:/usr/bin:/bin", "HOME": str(tmp_path)},
    )
    assert expected in result.stdout, result.stdout


def test_an_unknown_process_line_parses_as_no_answer():
    config, host = _config()

    def runner(*_args, **_kwargs):
        return subprocess.CompletedProcess(
            [], 0, "MODE=nohup\nPROCESS=unknown\nLISTENER=listening\n", "")

    health = passive_worker_health(config, host, runner=runner)
    assert health["running"] is None
    assert health["healthy"] is not True


@pytest.mark.parametrize('address', ['tcp://192.0.2.11:26600', 'tcp://[2001:db8::11]:26600'])
@pytest.mark.parametrize('native', [False, True])
def test_generated_policy_argv_is_visible_to_health_and_generation(address, native):
    import re
    import shlex

    from dgx_monarch.cli.lifecycle_scripts import worker_loop_args
    from dgx_monarch.cli.worker_health import loop_regex

    host = HostConfig(name='worker', address=address)
    config = ClusterConfig(hosts=(host,), rdma_latent_return=native)
    command = '/host/python ' + ' '.join(shlex.split(worker_loop_args(host, config)))
    pattern = loop_regex(host)
    assert re.search(pattern, command)
    # procps uses POSIX extended regex, while generation uses Python regex.
    assert subprocess.run(['grep', '-E', pattern], input=command, text=True,
                          capture_output=True).returncode == 0
    assert re.search(pattern, '/host/python ' + ' '.join(shlex.split(worker_loop_args(host))))
    for suffix in (' --foreign', ' --native-rdma --native-rdma', '==='):
        assert re.search(pattern, command + suffix) is None


def test_partial_policy_arguments_never_claim_worker_ownership():
    import re

    from dgx_monarch.cli.worker_health import loop_pattern, loop_regex

    host = HostConfig(name='worker', address='tcp://192.0.2.11:26600')
    base = '/host/python -m ' + loop_pattern(host)
    for suffix in (' --runtime-policy', ' --native-rdma', ' --runtime-policy x===',
                   ' --runtime-policy x/y', ' --runtime-policy x --foreign'):
        assert re.search(loop_regex(host), base + suffix) is None


def _reply(process: str, listener: str):
    def runner(*_args, **_kwargs):
        return subprocess.CompletedProcess(
            [], 0, f"MODE=systemd\nPROCESS={process}\nLISTENER={listener}\n", "")
    return runner


@pytest.mark.parametrize(("process", "listener"), [
    ("unknown", "listening"),     # pgrep faulted while the port listens
    ("running", "unknown"),       # the loop runs and the table was unreadable
])
def test_a_host_that_answered_without_a_verdict_is_unobserved_through_to_the_update(
    process: str, listener: str,
):
    """The transport worked, but the host observed neither half definitely.

    The doctor row must say unobserved and stay critical, doctor must exit 75,
    and the verified update must keep the target instead of restoring the prior
    release.
    """
    from dgx_monarch.cli import probe_certainty
    from dgx_monarch.cli.update_transaction import UpdateRequest, execute_verified_update
    from dgx_monarch.cli.update_worker_lifecycle import operation_from_exit
    from test_update_transaction import FakeOps

    config, host = _config()
    health = passive_worker_health(config, host, runner=_reply(process, listener))
    assert health["healthy"] is None and health["error"] is None
    row = worker_service_row("w1", host.address, health)
    assert row[0] == "WARN" and row[3:] == ("unobserved", True)

    rows = [probe_certainty.probe_row(*row)]
    failures = sum(1 for item in rows if item["status"] == probe_certainty.FAIL)
    code = probe_certainty.exit_code(rows, failures)
    assert code == probe_certainty.UNKNOWN_EXIT

    ops = FakeOps()
    ops.doctor_result = operation_from_exit(code)
    result = execute_verified_update(UpdateRequest(assume_yes=True), ops)
    assert result.code == "doctor_unknown"
    assert "compensate" not in ops.events
    assert ops.events.count("start_no_sync") == 1


def _script_stdout(tmp_path, config, host, *, pgrep_exit: int, awk_exit: int | None) -> str:
    """Run the real emitted script; ``awk_exit`` None keeps the system awk."""
    bindir = tmp_path / "bin"
    bindir.mkdir(exist_ok=True)
    pgrep = bindir / "pgrep"
    pgrep.write_text(f"#!/bin/sh\nexit {pgrep_exit}\n")
    pgrep.chmod(0o755)
    if awk_exit is not None:
        awk = bindir / "awk"
        awk.write_text(f"#!/bin/sh\necho 'awk: fatal: cannot run' >&2\nexit {awk_exit}\n")
        awk.chmod(0o755)
    result = subprocess.run(
        ["/bin/sh", "-c", _emitted_script(config, host)],
        capture_output=True, text=True, timeout=30,
        env={"PATH": f"{bindir}:/usr/bin:/bin", "HOME": str(tmp_path)},
    )
    assert result.returncode == 0, result.stderr
    return result.stdout


@pytest.mark.parametrize("awk_exit", [1, 2, 126, 127])
def test_a_listener_probe_that_failed_is_unknown_not_a_closed_port(tmp_path, awk_exit: int):
    """A missing or faulting awk observed nothing about the port.

    It must not turn a running loop into a definite failure in the doctor row,
    nor land the host in the fleet's dead list, which authorizes a restart.
    """
    from dgx_monarch.cli.worker_health import passive_unhealthy_workers

    config, host = _config()
    stdout = _script_stdout(tmp_path, config, host, pgrep_exit=0, awk_exit=awk_exit)
    assert "LISTENER=unknown" in stdout, stdout

    def runner(*_args, **_kwargs):
        return subprocess.CompletedProcess([], 0, stdout, "")

    row = worker_service_row("w1", host.address, passive_worker_health(config, host, runner=runner))
    assert row[0] == "WARN" and row[3:] == ("unobserved", True)
    fleet = passive_unhealthy_workers(config, runner=runner, deadline=float("inf"))
    assert fleet.dead == () and fleet.unobserved == (host.address,)


def test_a_listener_table_without_the_endpoint_is_still_an_observed_closed_port(tmp_path):
    """The real awk read the whole table and found no LISTEN row: that is an answer."""
    from dgx_monarch.cli.worker_health import passive_unhealthy_workers

    config, host = _config()
    stdout = _script_stdout(tmp_path, config, host, pgrep_exit=0, awk_exit=None)
    assert "LISTENER=not_listening" in stdout, stdout

    def runner(*_args, **_kwargs):
        return subprocess.CompletedProcess([], 0, stdout, "")

    row = worker_service_row("w1", host.address, passive_worker_health(config, host, runner=runner))
    assert row[0] == "FAIL" and row[3:] == ("", False)
    fleet = passive_unhealthy_workers(config, runner=runner, deadline=float("inf"))
    assert fleet.dead == (host.address,) and fleet.unobserved == ()


_BY_RUNTIME_DIR = 'if [ -n "${XDG_RUNTIME_DIR:-}" ]; then echo %s; exit %d; fi\nexit 1\n'
_STRAY = "systemd, STRAY nohup loop; run dgxm down then up"
_ACTIVATING = 'case " $* " in *" --property=SubState "*) echo %s; exit 0;; esac\necho activating\nexit 3\n'


@pytest.mark.parametrize(
    ("runtime_dir", "given_xdg", "systemctl", "pgrep_exit", "unit_state", "mode"),
    [
        # No bus and no runtime folder: unknown, never the advice to stop and start.
        (False, None, "exit 1\n", 0, "unknown", "systemd, unit state unknown"),
        # A plain ssh shell sets no XDG_RUNTIME_DIR; the account's own folder answers.
        (True, None, _BY_RUNTIME_DIR % ("active", 0), 0, "active", "systemd"),
        (True, None, _BY_RUNTIME_DIR % ("inactive", 3), 0, "inactive", _STRAY),
        (True, None, _BY_RUNTIME_DIR % ("inactive", 3), 1, "inactive", "systemd"),
        # A folder the shell was given is not replaced by another one, even by one whose manager would answer.
        (True, "/nonexistent/runtime", 'case "$XDG_RUNTIME_DIR" in */run-user/*) echo inactive; exit 3;; esac\nexit 1\n',
         0, "unknown", "systemd, unit state unknown"),
        (False, "/custom/runtime", "echo failed\nexit 3\n", 0, "failed", _STRAY),
        # A unit that is starting has a loop on the way: not stray.
        (False, "/custom/runtime", "echo activating\nexit 3\n", 0, "activating", "systemd"),
        (False, "/custom/runtime", _ACTIVATING % "start", 0, "activating", "systemd"),
        # One that waits for its next try does not run: a loop that holds its port is what it fails on.
        (False, "/custom/runtime", _ACTIVATING % "auto-restart", 0, "auto-restart", _STRAY),
        (False, "/custom/runtime", _ACTIVATING % "auto-restart-queued", 0, "auto-restart", _STRAY),
        (False, "/custom/runtime", _ACTIVATING % "auto-restart", 1, "auto-restart", "systemd"),
        (True, None, _BY_RUNTIME_DIR % ("$(case \"$*\" in *SubState*) echo auto-restart;; *) echo activating;; esac)", 3),
         0, "auto-restart", _STRAY),
    ],
)
def test_a_loop_is_stray_only_when_the_manager_says_the_unit_does_not_run(
    tmp_path, monkeypatch, runtime_dir, given_xdg, systemctl, pgrep_exit, unit_state, mode,
):
    import os

    from dgx_monarch.cli import worker_health

    runtime_root = tmp_path / "run-user"
    if runtime_dir:
        (runtime_root / str(os.getuid())).mkdir(parents=True)
    monkeypatch.setattr(worker_health, "_RUNTIME_USER_ROOT", str(runtime_root), raising=False)
    home = tmp_path / "home"
    unit = home / ".config/systemd/user/dgxm-worker.service"
    unit.parent.mkdir(parents=True)
    unit.write_text("[Service]\nExecStart=/bin/true\n", encoding="utf-8")
    bindir = tmp_path / "bin"
    bindir.mkdir()
    for name, body in (("pgrep", f"exit {pgrep_exit}\n"), ("awk", "echo listening\n"), ("systemctl", systemctl)):
        (bindir / name).write_text(f"#!/bin/sh\n{body}", encoding="utf-8")
        (bindir / name).chmod(0o755)
    env = {"PATH": f"{bindir}:/usr/bin:/bin", "HOME": str(home)}
    if given_xdg is not None:
        env["XDG_RUNTIME_DIR"] = given_xdg
    config, host = _config()
    printed: list[str] = []

    def runner(_config, _host, script, timeout=30):
        # The listener's owner is not under test; the unit-state shell runs as generated.
        marker = 'UNIT="$HOME/.config/systemd/user/'
        script = script.replace(marker, "dgxm_owned_listener_ready() { return 0; }\n" + marker)
        done = subprocess.run(["/bin/sh", "-c", script], capture_output=True, text=True, timeout=timeout, env=env)
        printed.append(done.stdout)
        return done

    health = passive_worker_health(config, host, runner=runner)
    assert health["mode"] == mode
    assert f"UNIT_STATE={unit_state}" in printed[0].splitlines()
    assert health["running"] is (pgrep_exit == 0) and health["healthy"] is (pgrep_exit == 0)
