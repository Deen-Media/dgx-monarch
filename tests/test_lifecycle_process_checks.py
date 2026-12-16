"""Lifecycle scripts read this account's Worker loops one way, and never read a failed lookup as "none".

Every script runs here against stand-in ``pgrep``, ``pkill`` and ``systemctl``
on a private PATH and HOME, with the actor sweep replaced by a fixed summary
line, so nothing here can signal or stop a real process.
"""
from __future__ import annotations

import os
import socket
import subprocess
import sys
from pathlib import Path

import pytest

from dgx_monarch.cli import actor_sweep, lifecycle
from dgx_monarch.cli.lifecycle_generation import (
    _GENERATION_LIBRARY,
    _OPERATIONS_LIBRARY,
    require_generation_shell,
)
from dgx_monarch.cli.lifecycle_systemd import MANAGER_VIEW_UNKNOWN_DETAIL
from dgx_monarch.cli.loop_lookup import FOREIGN_ACCOUNT_LOOP, LOOKUP_UNKNOWN
from dgx_monarch.cli.worker_health import _proc_listener_target, passive_worker_health
from dgx_monarch.config import ClusterConfig, HostConfig

SWEEP_OK = "ACTOR_SWEEP reaped=0 killed=0 left=0 tracked=0 gib=0.0 pids=-"
GENERATION = "u-0123456789ab-0123456789abcdef"


def _private_home(tmp_path: Path) -> Path:
    """A HOME whose state folders are private whatever the test root's parents are."""
    home = tmp_path / "home"
    state = home / ".local" / "state" / "dgx-monarch"
    state.mkdir(parents=True)
    for directory in (home, home / ".local", home / ".local/state", state):
        directory.chmod(0o700)
    return home


def _tool(directory: Path, name: str, body: str) -> None:
    directory.mkdir(exist_ok=True)
    path = directory / name
    path.write_text("#!/bin/sh\n" + body, encoding="ascii")
    path.chmod(0o700)


def _fleet(python_bin: str = "python3") -> tuple[ClusterConfig, HostConfig]:
    host = HostConfig("worker", "tcp://192.0.2.10:26600")
    return ClusterConfig(hosts=(host,), transport_security="trusted_fabric", python_bin=python_bin), host


def _run_scripts_here(monkeypatch, home: Path, tools: Path, calls: Path) -> None:
    """Run each lifecycle script in bash with stand-ins; systemctl only records its call."""
    monkeypatch.setattr(lifecycle, "_is_local", lambda _host: False)
    monkeypatch.setattr(lifecycle, "locked_script", lambda _python, script, **_kwargs: script)
    monkeypatch.setattr(actor_sweep, "sweep_script", lambda *_a, **_k: f"\necho '{SWEEP_OK}'\n")

    def run_host(_config, _host, script, timeout=60):
        functions = f'systemctl() {{ echo "systemctl $*" >> "{calls}"; return 0; }}\n'
        # On stdin, as the real runner sends it: a start script is too long
        # to pass safely as one argument.
        return subprocess.run(
            ["bash", "-s"], input=functions + script, capture_output=True, text=True, timeout=timeout,
            env={"HOME": str(home), "PATH": f"{tools}:/usr/bin:/bin"},
        )

    monkeypatch.setattr(lifecycle, "run_on_host", run_host)


@pytest.mark.parametrize("fault", [2, 3])
def test_a_stop_whose_loop_lookup_fails_is_unknown_not_down(monkeypatch, tmp_path, capsys, fault):
    home = _private_home(tmp_path)
    tools = tmp_path / "bin"
    _tool(tools, "pkill", "exit 1\n")
    _tool(tools, "pgrep", f"exit {fault}\n")
    _run_scripts_here(monkeypatch, home, tools, tmp_path / "calls")
    config, _host = _fleet()

    assert lifecycle.down(config) is None
    output = capsys.readouterr().out
    assert "UNKNOWN (the Worker loop lookup failed there" in output
    assert "worker: down" not in output


def test_a_stop_whose_signal_fails_is_unknown_not_down(monkeypatch, tmp_path, capsys):
    home = _private_home(tmp_path)
    tools = tmp_path / "bin"
    _tool(tools, "pkill", "exit 3\n")
    _tool(tools, "pgrep", "exit 1\n")
    _run_scripts_here(monkeypatch, home, tools, tmp_path / "calls")
    config, _host = _fleet()

    assert lifecycle.down(config) is None
    assert "UNKNOWN (the Worker loop lookup failed there" in capsys.readouterr().out


def test_another_accounts_loop_does_not_fail_this_accounts_stop(monkeypatch, tmp_path, capsys):
    """Only the account filter decides: pgrep answers a pid only when asked for every account."""
    home = _private_home(tmp_path)
    tools = tmp_path / "bin"
    _tool(tools, "pkill", 'case " $* " in *" -u "*) exit 1;; esac\nexit 0\n')
    _tool(tools, "pgrep", 'case " $* " in *" -u "*) exit 1;; esac\necho 4242\n')
    _run_scripts_here(monkeypatch, home, tools, tmp_path / "calls")
    config, _host = _fleet()

    assert lifecycle.down(config) is True
    assert "worker: down" in capsys.readouterr().out


def test_a_stop_whose_first_lookup_fails_changes_nothing(monkeypatch, tmp_path, capsys):
    """The lookup runs before the unit stop and the generation change, so a fault refuses first."""
    home = _private_home(tmp_path)
    unit = _unit(home, "# dgxm-managed-unit-v1\n[Service]\nExecStart=/bin/true\n")
    marker = home / ".local/state/dgx-monarch/worker-generation"
    marker.write_text("prior-authority\n", encoding="ascii")
    tools, calls = _manager(tmp_path, f"LoadState=loaded\\nFragmentPath={unit}\\nDropInPaths=\\n")
    _tool(tools, "pgrep", "exit 3\n")
    _stop_here(monkeypatch, home, tools)
    config, _host = _fleet()
    began: list[HostConfig] = []

    assert lifecycle.down(config, stopped=began) is None
    assert "UNKNOWN (the Worker loop lookup failed there" in capsys.readouterr().out
    assert "stop" not in (calls.read_text() if calls.exists() else "").split()
    assert marker.read_text(encoding="ascii") == "prior-authority\n"
    assert began == []


def test_a_stop_that_began_and_then_lost_its_lookup_is_one_a_restart_starts_again(monkeypatch, tmp_path):
    home = _private_home(tmp_path)
    unit = _unit(home, "# dgxm-managed-unit-v1\n[Service]\nExecStart=/bin/true\n")
    tools, calls = _manager(tmp_path, f"LoadState=loaded\\nFragmentPath={unit}\\nDropInPaths=\\n")
    count = tmp_path / "pgrep-calls"
    _tool(tools, "pgrep", f'printf x >> "{count}"\n[ "$(wc -c < "{count}")" -le 1 ] && exit 1\nexit 3\n')
    _stop_here(monkeypatch, home, tools)
    config, host = _fleet()
    began: list[HostConfig] = []

    assert lifecycle.down(config, stopped=began) is None
    assert "stop" in calls.read_text().split()
    assert began == [host]


def test_a_generation_bound_stop_refuses_when_the_lookup_fails(tmp_path):
    """A 0:0 marker (a quarantined start) must not match a lookup that failed."""
    home = _private_home(tmp_path)
    boot_id = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
    (home / ".local/state/dgx-monarch/worker-generation").write_text(
        f"DGXM_WORKER_GENERATION_V1\n{GENERATION}\n{boot_id}\n0:0\n", encoding="ascii")
    tools = tmp_path / "bin"
    _tool(tools, "pgrep", "exit 3\n")

    result = subprocess.run(
        ["bash", "-c", require_generation_shell(GENERATION, "exact-pattern")],
        capture_output=True, text=True, env={"HOME": str(home), "PATH": f"{tools}:/usr/bin:/bin"},
    )

    assert result.returncode == 75
    assert LOOKUP_UNKNOWN in result.stdout.splitlines()


def test_a_start_refuses_another_accounts_loop_before_it_stops_anything(monkeypatch, tmp_path, capsys):
    """Pid 1 belongs to another account (root, on a usual machine), so it stands in for another
    account's loop on this address."""
    init_uid = next(line.split()[2] for line in Path("/proc/1/status").read_text().splitlines()
                    if line.startswith("Uid:"))
    if init_uid == str(os.geteuid()):
        pytest.skip("pid 1 runs under this test's own account here")
    home = _private_home(tmp_path)
    tools = tmp_path / "bin"
    _tool(tools, "pkill", "exit 1\n")
    _tool(tools, "pgrep", 'case " $* " in *" -u "*) exit 1;; esac\necho 1\n')
    calls = tmp_path / "calls"
    _run_scripts_here(monkeypatch, home, tools, calls)
    config, _host = _fleet(sys.executable)

    assert lifecycle.up(config, sync=False) is False
    output = capsys.readouterr().out
    assert f"{FOREIGN_ACCOUNT_LOOP}: another account runs a Worker loop on this address" in output
    assert f"(process 1 uid {init_uid})" in output
    assert not calls.exists()


def _unit(home: Path, text: str) -> Path:
    unit = home / ".config/systemd/user/dgxm-worker.service"
    unit.parent.mkdir(parents=True, exist_ok=True)
    unit.write_text(text, encoding="utf-8")
    return unit


def _manager(tmp_path: Path, show: str) -> tuple[Path, Path]:
    """A stand-in systemctl whose ``show`` answers ``show`` and that records every call."""
    tools = tmp_path / "bin"
    calls = tmp_path / "calls"
    _tool(tools, "systemctl", f'echo "$*" >> "{calls}"\ncase " $* " in *" show "*) printf "{show}";; esac\nexit 0\n')
    _tool(tools, "pkill", "exit 1\n")
    _tool(tools, "pgrep", "exit 1\n")
    return tools, calls


def _stop_here(monkeypatch, home: Path, tools: Path) -> None:
    monkeypatch.setattr(lifecycle, "_is_local", lambda _host: False)
    monkeypatch.setattr(lifecycle, "locked_script", lambda _python, script, **_kwargs: script)
    monkeypatch.setattr(actor_sweep, "sweep_script", lambda *_a, **_k: f"\necho '{SWEEP_OK}'\n")
    monkeypatch.setattr(lifecycle, "run_on_host", lambda _c, _h, script, timeout=60: subprocess.run(
        ["bash", "-s"], input=script, capture_output=True, text=True, timeout=timeout,
        env={"HOME": str(home), "PATH": f"{tools}:/usr/bin:/bin"}))


@pytest.mark.parametrize("head", ["# dgxm-managed-unit-v1\n", "# dgxm-setup-token=s-0123456789abcdef ordinal=1 "
                                  "source=" + "0" * 64 + "\n", "# dgxm-update-token=" + GENERATION + "\n"])
def test_a_stop_acts_on_a_unit_any_release_wrote(monkeypatch, tmp_path, head):
    home = _private_home(tmp_path)
    unit = _unit(home, head + "[Service]\nExecStart=/bin/true\n")
    tools, calls = _manager(tmp_path, f"LoadState=loaded\\nFragmentPath={unit}\\nDropInPaths=\\n")
    _stop_here(monkeypatch, home, tools)
    config, _host = _fleet()

    assert lifecycle.down(config) is True
    assert "--user stop dgxm-worker.service" in calls.read_text()


@pytest.mark.parametrize(("text", "show", "refusal"), [
    ("[Service]\nExecStart=/usr/bin/another-program\n", "", "REFUSED_FOREIGN_UNIT"),
    ("# dgxm-managed-unit-v1\n[Service]\nExecStart=/bin/true\n",
     "LoadState=loaded\\nFragmentPath=/elsewhere/dgxm-worker.service\\nDropInPaths=\\n",
     "REFUSED_FOREIGN_FRAGMENT (systemd runs dgxm-worker.service from /elsewhere/dgxm-worker.service"),
], ids=["unit-no-release-wrote", "manager-runs-another-file"])
def test_a_stop_refuses_a_unit_it_cannot_show_is_its_own_before_any_change(
    monkeypatch, tmp_path, capsys, text, show, refusal,
):
    home = _private_home(tmp_path)
    _unit(home, text)
    marker = home / ".local/state/dgx-monarch/worker-generation"
    marker.write_text("prior-authority\n", encoding="ascii")
    tools, calls = _manager(tmp_path, show)
    _stop_here(monkeypatch, home, tools)
    config, _host = _fleet()

    assert lifecycle.down(config) is False
    output = capsys.readouterr().out
    assert f"worker: FAILED {refusal}" in output and "systemctl --user stop dgxm-worker.service" in output
    assert "stop" not in (calls.read_text() if calls.exists() else "").split()
    assert marker.read_text(encoding="ascii") == "prior-authority\n"


@pytest.mark.parametrize(("unit_text", "dropin", "kind"), [
    ("# dgxm-managed-unit-v1\n[Service]\nExecStart=/bin/true\n", None, "PLAIN"),
    ("[Service]\nExecStart=/usr/bin/another-program\n", None, "FAILED_SOURCE_LAYOUT"),
    ("# dgxm-managed-unit-v1\n[Service]\nExecStart=/bin/true\n", ".config/systemd/user/service.d", "FAILED_SOURCE_LAYOUT"),
    ("# dgxm-managed-unit-v1\n[Service]\nExecStart=/bin/true\n", ".local/share/systemd/user/dgxm-worker.service.d",
     "FAILED_SOURCE_LAYOUT"),
    # An empty drop-in folder, as the head of the pair has, holds no override.
    ("# dgxm-managed-unit-v1\n[Service]\nExecStart=/bin/true\n", "empty:.config/systemd/user/dgxm-worker.service.d",
     "PLAIN"),
], ids=["marked", "unit-no-release-wrote", "shared-drop-in", "own-drop-in", "empty-own-folder"])
def test_a_plain_start_takes_only_a_unit_some_release_wrote_and_no_drop_in(tmp_path, unit_text, dropin, kind):
    from dgx_monarch.cli.lifecycle_managed import managed_source_probe, probe_kind, probe_refusal

    home = _private_home(tmp_path)
    (home / ".local/share/dgx-monarch/src").mkdir(parents=True)
    _unit(home, unit_text)
    if dropin is not None and dropin.startswith("empty:"):
        (home / dropin.removeprefix("empty:")).mkdir(parents=True)
    elif dropin is not None:
        (home / dropin).mkdir(parents=True)
        (home / dropin / "override.conf").write_text("[Service]\nExecStart=\nExecStart=/bin/false\n")
    config, host = _fleet(sys.executable)
    result = subprocess.run(["bash", "-s"], input=managed_source_probe(config, host), capture_output=True,
                            text=True, env={"HOME": str(home), "PATH": "/usr/bin:/bin",
                                            "XDG_RUNTIME_DIR": str(tmp_path / "no-runtime")})

    assert probe_kind(result) == kind
    if kind != "PLAIN":
        # Every refusal names what it found.
        named = f"~/{dropin}/override.conf" if dropin else "~/.config/systemd/user/dgxm-worker.service"
        assert f"found: {named}" in probe_refusal("worker", kind, result)


@pytest.mark.parametrize("folder", [".config/systemd/user/service.d", ".config/systemd/user/dgxm-worker.service.d",
                                    ".config/systemd/user/dgxm-.service.d", ".local/share/systemd/user/service.d"])
def test_a_start_with_no_unit_reads_no_drop_in(tmp_path, folder):
    """A Worker started without a unit (the nohup form) never reads a drop-in, so none refuses its start.

    The usual way here: dgxm uninstall leaves a drop-in behind, then a plain dgxm up.
    """
    from dgx_monarch.cli.lifecycle_managed import managed_source_probe, probe_kind

    home = _private_home(tmp_path)
    (home / ".local/share/dgx-monarch/src").mkdir(parents=True)
    (home / folder).mkdir(parents=True)
    (home / folder / "10-env.conf").write_text("[Service]\nEnvironment=FOO=1\n")
    config, host = _fleet(sys.executable)
    result = subprocess.run(["bash", "-s"], input=managed_source_probe(config, host), capture_output=True,
                            text=True, env={"HOME": str(home), "PATH": "/usr/bin:/bin",
                                            "XDG_RUNTIME_DIR": str(tmp_path / "no-runtime")})

    assert probe_kind(result) == "PLAIN", result.stdout


@pytest.mark.parametrize("empty", [False, True], ids=["drop-in", "empty-folder"])
@pytest.mark.parametrize("with_unit", [False, True], ids=["no-unit", "unit"])
def test_a_stop_is_never_refused_for_a_drop_in(monkeypatch, tmp_path, capsys, with_unit, empty):
    """A drop-in shapes a start, not a stop: neither the nohup form nor a unit is kept from stopping.

    The empty folder is the head's own layout: an empty dgxm-worker.service.d.
    """
    home = _private_home(tmp_path)
    for folder in (".config/systemd/user/service.d", ".config/systemd/user/dgxm-worker.service.d"):
        (home / folder).mkdir(parents=True)
        if not empty:
            (home / folder / "10-env.conf").write_text("[Service]\nEnvironment=FOO=1\n")
    show = ""
    if with_unit:
        unit = _unit(home, "# dgxm-managed-unit-v1\n[Service]\nExecStart=/bin/true\n")
        listed = "" if empty else "/etc/systemd/user/service.d/x.conf"
        show = f"LoadState=loaded\\nFragmentPath={unit}\\nDropInPaths={listed}\\n"
    tools, _calls = _manager(tmp_path, show)
    _stop_here(monkeypatch, home, tools)
    config, _host = _fleet()

    assert lifecycle.down(config) is True
    assert "worker: down" in capsys.readouterr().out


def test_install_refuses_another_accounts_loop_before_any_change(monkeypatch, tmp_path, capsys):
    """Install stops a nohup loop and restarts the unit, so it checks what a start checks first."""
    init_uid = next(line.split()[2] for line in Path("/proc/1/status").read_text().splitlines()
                    if line.startswith("Uid:"))
    if init_uid == str(os.geteuid()):
        pytest.skip("pid 1 runs under this test's own account here")
    home = _private_home(tmp_path)
    tools, calls = _manager(tmp_path, "LoadState=not-found\\nFragmentPath=\\nDropInPaths=\\n")
    _tool(tools, "pgrep", 'case " $* " in *" -u "*) exit 1;; esac\necho 1\n')
    _install_here(monkeypatch, home, tools)
    config, _host = _fleet()

    assert lifecycle.install_systemd(config) is False
    assert "another account runs a Worker loop on this address" in capsys.readouterr().out
    assert not (home / ".config/systemd/user/dgxm-worker.service").exists()
    assert "restart" not in calls.read_text().split()


def test_install_notes_a_drop_in_the_distribution_ships_and_goes_on(monkeypatch, tmp_path, capsys):
    home = _private_home(tmp_path)
    tools, calls = _manager(tmp_path, "LoadState=not-found\\nFragmentPath=\\n"
                                      "DropInPaths=/usr/lib/systemd/user/service.d/10-timeout-abort.conf\\n")
    _install_here(monkeypatch, home, tools)
    config, _host = _fleet()

    lifecycle.install_systemd(config)
    assert "REFUSED_FOREIGN_DROPIN" not in capsys.readouterr().out
    assert "restart" in calls.read_text().split()


def test_restart_refuses_before_any_stop_what_its_start_would_refuse(monkeypatch, tmp_path, capsys):
    """A drop-in the manager lists outside the scanned folders: restart stops nothing, names it, returns False.

    One set_property drop-in under user.control (no root needed) and one under
    /etc: the start would refuse both after the stop, so the restart refuses first.
    """
    home = _private_home(tmp_path)
    unit = _unit(home, "# dgxm-managed-unit-v1\n[Service]\nExecStart=/bin/true\n")
    control = home / ".config/systemd/user.control/dgxm-worker.service.d/50-MemoryMax.conf"
    control.parent.mkdir(parents=True)
    control.write_text("[Service]\nMemoryMax=1G\n", encoding="ascii")
    listed = f"{control} /etc/systemd/user/service.d/10-site.conf"
    tools, calls = _manager(tmp_path, f"LoadState=loaded\\nFragmentPath={unit}\\nDropInPaths={listed}\\n")
    _stop_here(monkeypatch, home, tools)
    config, _host = _fleet(sys.executable)

    assert lifecycle.restart(config, sync=False) is False
    out = capsys.readouterr().out
    assert "REFUSED_FOREIGN_DROPIN" in out
    # S5: this account's file gets its command; the one it does not own, its owner.
    assert f"remove it with: rm -- {control}; " in out
    assert ("only the machine's administrator can remove /etc/systemd/user/service.d/10-site.conf, "
            "which this account does not own. Then run systemctl --user daemon-reload and rerun") in out
    assert out.rstrip().endswith("restart refused before stopping any Worker service")
    words = calls.read_text().split()
    assert "stop" not in words and "start" not in words


def _unanswering_manager(tmp_path: Path, unit: Path, fault: str) -> tuple[Path, Path]:
    """A stand-in systemctl that answers as a working manager does, except where ``fault`` says.

    ``reload``: every daemon-reload fails. ``second-reload``: the first answers and every later one
    fails. ``show``: show fails. ``show-empty``: show exits 0 and prints no property.
    """
    tools = tmp_path / "bin"
    calls = tmp_path / "calls"
    reloaded = tmp_path / "reloaded"
    _tool(tools, "systemctl", f'echo "$*" >> "{calls}"\ncase " $* " in\n'
          f'  *" daemon-reload "*) case {fault} in reload) exit 1;; second-reload) [ -f "{reloaded}" ] && exit 1;; esac\n'
          f'    : > "{reloaded}";;\n'
          f'  *" show "*) case {fault} in show) exit 1;; show-empty) exit 0;; esac\n'
          f'    printf "LoadState=loaded\\nFragmentPath={unit}\\nDropInPaths=\\n";;\n'
          'esac\nexit 0\n')
    _tool(tools, "pkill", "exit 1\n")
    _tool(tools, "pgrep", "exit 1\n")
    return tools, calls


@pytest.mark.parametrize("fault", ["reload", "second-reload", "show", "show-empty"])
def test_a_start_whose_manager_does_not_answer_is_unknown_and_stops_nothing(monkeypatch, tmp_path, capsys, fault):
    """A failed reload or a show without its properties says nothing about the unit the manager would run."""
    home = _private_home(tmp_path)
    unit = _unit(home, "# dgxm-managed-unit-v1\n[Service]\nExecStart=/bin/true\n")
    tools, calls = _unanswering_manager(tmp_path, unit, fault)
    _stop_here(monkeypatch, home, tools)
    config, _host = _fleet(sys.executable)

    assert lifecycle.up(config, sync=False) is None
    assert f"worker: UNKNOWN ({MANAGER_VIEW_UNKNOWN_DETAIL})" in capsys.readouterr().out
    words = calls.read_text().split()
    assert "stop" not in words and "start" not in words
    assert words.count("daemon-reload") == (2 if fault == "second-reload" else 1)


@pytest.mark.parametrize("fault", ["show", "show-empty"])
def test_a_stop_whose_manager_does_not_answer_is_unknown_and_stops_nothing(monkeypatch, tmp_path, capsys, fault):
    home = _private_home(tmp_path)
    unit = _unit(home, "# dgxm-managed-unit-v1\n[Service]\nExecStart=/bin/true\n")
    marker = home / ".local/state/dgx-monarch/worker-generation"
    marker.write_text("prior-authority\n", encoding="ascii")
    tools, calls = _unanswering_manager(tmp_path, unit, fault)
    _stop_here(monkeypatch, home, tools)
    config, _host = _fleet()

    assert lifecycle.down(config) is None
    assert f"worker: UNKNOWN ({MANAGER_VIEW_UNKNOWN_DETAIL})" in capsys.readouterr().out
    assert "stop" not in calls.read_text().split()
    assert marker.read_text(encoding="ascii") == "prior-authority\n"


@pytest.mark.parametrize("fault", ["reload", "show", "show-empty"])
def test_restart_whose_manager_does_not_answer_stops_nothing(monkeypatch, tmp_path, capsys, fault):
    home = _private_home(tmp_path)
    unit = _unit(home, "# dgxm-managed-unit-v1\n[Service]\nExecStart=/bin/true\n")
    tools, calls = _unanswering_manager(tmp_path, unit, fault)
    _stop_here(monkeypatch, home, tools)
    config, _host = _fleet(sys.executable)

    assert lifecycle.restart(config, sync=False) is False
    out = capsys.readouterr().out
    assert f"worker: UNKNOWN ({MANAGER_VIEW_UNKNOWN_DETAIL})" in out
    assert out.rstrip().endswith("restart refused before stopping any Worker service")
    words = calls.read_text().split()
    assert "stop" not in words and "start" not in words


def test_down_clears_a_unit_its_stop_left_failed(monkeypatch, tmp_path, capsys):
    """A stop that ran into the unit's stop timeout leaves it failed (leg 2); down clears it and says so."""
    from dgx_monarch.cli.loop_lookup import CLEARED_FAILED_DETAIL

    home = _private_home(tmp_path)
    unit = _unit(home, "# dgxm-managed-unit-v1\n[Service]\nExecStart=/bin/true\n")
    tools, calls = _manager(tmp_path, "")
    flag = tmp_path / "stopped"
    _tool(tools, "systemctl", f'echo "$*" >> "{calls}"\ncase " $* " in\n'
          f'  *" --value "*) if [ -e "{flag}" ]; then echo failed; else echo active; fi;;\n'
          f'  *" show "*) printf "LoadState=loaded\\nFragmentPath={unit}\\nDropInPaths=\\n";;\n'
          f'  *" stop "*) : > "{flag}";;\n'
          '  *" is-active "*) echo failed; exit 3;;\nesac\nexit 0\n')
    _stop_here(monkeypatch, home, tools)
    config, _host = _fleet()

    assert lifecycle.down(config) is True
    assert "--user reset-failed dgxm-worker.service" in calls.read_text().splitlines()
    out = capsys.readouterr().out
    assert "worker: down" in out and CLEARED_FAILED_DETAIL in out


def _restart_with_one_stop(monkeypatch, stop):
    """Restart two hosts whose preflight passes; the first host's stop run ends as ``stop`` says."""
    from dgx_monarch.cli.lifecycle_scripts import STOP_RUN_TIMEOUT_S

    first, second = HostConfig("worker", "tcp://192.0.2.10:26600"), HostConfig("worker-b", "tcp://192.0.2.11:26600")
    config = ClusterConfig(hosts=(first, second), transport_security="trusted_fabric")
    timeouts: list[int] = []
    started: list[tuple[str, ...]] = []

    def run_host(_config, host, _script, timeout=60):
        timeouts.append(timeout)
        if host is first:
            return stop(timeout)
        return subprocess.CompletedProcess([], 255, "", "")

    monkeypatch.setattr(lifecycle, "_is_local", lambda _host: False)
    monkeypatch.setattr(lifecycle, "restart_preflight", lambda *_a: True)
    monkeypatch.setattr(lifecycle, "run_on_host", run_host)
    monkeypatch.setattr(lifecycle, "up", lambda _config, *, sync, only=None: started.append(
        tuple(sorted(only)) if only is not None else ("all",)) or True)
    monkeypatch.setattr(lifecycle.time, "sleep", lambda _s: None)
    assert lifecycle.restart(config, sync=False) is None
    assert timeouts == [STOP_RUN_TIMEOUT_S, STOP_RUN_TIMEOUT_S]
    return started


def _timed_out(output):
    def stop(timeout):
        raise subprocess.TimeoutExpired("ssh", timeout, output=output)
    return stop


@pytest.mark.parametrize(("stop", "again"), [
    (lambda _t: subprocess.CompletedProcess([], 255, "STOP_BEGAN\n", ""), True),
    (lambda _t: subprocess.CompletedProcess([], 255, "", ""), False),
    (_timed_out(b"STOP_BEGAN\n"), True),
    (_timed_out(None), True),
    (_timed_out(b""), False),
], ids=["exit-255-after-it-began", "exit-255-before", "timeout-after-it-began", "timeout-nothing-read",
        "timeout-before"])
def test_restart_starts_again_every_host_whose_stop_began_whatever_its_end(monkeypatch, capsys, stop, again):
    started = _restart_with_one_stop(monkeypatch, stop)
    out = capsys.readouterr().out
    if again:
        assert started == [("tcp://192.0.2.10:26600",)]
        assert "starting again the Worker services it stopped or began to stop (worker)" in out
    else:
        assert started == [] and "starting again" not in out


def test_each_host_says_before_its_stop_how_long_it_can_take(monkeypatch, capsys):
    """The hosts stop one after the other; each says so before its wait, not after it."""
    from dgx_monarch.cli.lifecycle_scripts import STOP_RUN_TIMEOUT_S

    first, second = HostConfig("worker", "tcp://192.0.2.10:26600"), HostConfig("worker-b", "tcp://192.0.2.11:26600")
    config = ClusterConfig(hosts=(first, second), transport_security="trusted_fabric")
    printed_before_run: list[str] = []

    def run_host(_config, host, _script, timeout=60):
        printed_before_run.append(capsys.readouterr().out)
        return subprocess.CompletedProcess([], 0, "STOP_BEGAN\nDONE_NOHUP\n", "")

    monkeypatch.setattr(lifecycle, "_is_local", lambda _host: False)
    monkeypatch.setattr(lifecycle, "run_on_host", run_host)
    monkeypatch.setattr(actor_sweep, "report_result", lambda *_a: True)

    assert lifecycle.down(config) is True
    line = "stopping the Worker (can take up to {} s)"
    assert printed_before_run[0] == f"  worker: {line.format(STOP_RUN_TIMEOUT_S)}\n"
    assert printed_before_run[1] == f"  worker: down\n  worker-b: {line.format(STOP_RUN_TIMEOUT_S)}\n"
    assert capsys.readouterr().out == "  worker-b: down\n"


def test_a_stop_run_outlasts_every_unit_stop_timeout_and_the_sweep():
    """The legacy unit sets no TimeoutStopSec (systemd's 90 s applies); the others set less."""
    import importlib
    import inspect
    import re

    from dgx_monarch.cli.lifecycle_scripts import STOP_RUN_TIMEOUT_S, UNIT_STOP_TIMEOUT_S
    from dgx_monarch.cli.lifecycle_systemd import systemd_worker_unit

    config, host = _fleet()
    assert "TimeoutStopSec" not in systemd_worker_unit(config, host, marked=False, local=False)
    # Every other unit writer: the hardened unit, guided setup, the verified update and its library.
    writers = ("lifecycle_hardened", "setup_services_platform", "update_installation", "lifecycle_managed")
    texts = [inspect.getsource(importlib.import_module(f"dgx_monarch.cli.{name}")) for name in writers]
    set_values = [int(value) for text in texts for value in re.findall(r"TimeoutStopSec=(\d+)", text)]
    assert set_values and max(set_values) <= UNIT_STOP_TIMEOUT_S == 90
    assert STOP_RUN_TIMEOUT_S > UNIT_STOP_TIMEOUT_S + actor_sweep.SWEEP_TIMEOUT_S


@pytest.mark.parametrize("synced", [False, None])
def test_restart_copies_the_package_before_any_stop(monkeypatch, capsys, synced):
    """A copy that fails or goes unobserved stops nothing; the start that follows a stop copies nothing."""
    events: list[str] = []
    monkeypatch.setattr(lifecycle, "restart_preflight", lambda *_a: True)
    monkeypatch.setattr(lifecycle, "sync_package", lambda *_a: events.append("sync") or synced)
    monkeypatch.setattr(lifecycle, "down", lambda _config, **_kwargs: events.append("down") or True)
    monkeypatch.setattr(lifecycle, "up", lambda _config, *, sync, **_kwargs: events.append(f"up:{sync}") or True)
    config, _host = _fleet()

    assert lifecycle.restart(config, sync=True) is synced
    assert events == ["sync"]
    assert capsys.readouterr().out.rstrip().endswith("restart refused before stopping any Worker service")


def test_up_checks_before_it_copies_the_package(monkeypatch, tmp_path, capsys):
    """A remote host whose start will refuse never gets the new package under its running Worker."""
    home = _private_home(tmp_path)
    unit = _unit(home, "# dgxm-managed-unit-v1\n[Service]\nExecStart=/bin/true\n")
    tools, calls = _manager(tmp_path, f"LoadState=loaded\\nFragmentPath={unit}\\n"
                                      "DropInPaths=/etc/systemd/user/service.d/10-site.conf\\n")
    _stop_here(monkeypatch, home, tools)
    copies: list[list[str]] = []
    real_run = subprocess.run

    def run(args, *rest, **kwargs):
        if isinstance(args, (list, tuple)) and os.path.basename(str(args[0])) == "rsync":
            copies.append(list(args))
            return subprocess.CompletedProcess(args, 0, "", "")
        return real_run(args, *rest, **kwargs)

    monkeypatch.setattr(subprocess, "run", run)
    config, _host = _fleet(sys.executable)

    assert lifecycle.up(config, sync=True) is False
    assert copies == []
    out = capsys.readouterr().out
    assert "worker: REFUSED_FOREIGN_DROPIN" in out
    assert "worker: nothing was copied, stopped or started there" in out
    words = calls.read_text().split()
    assert "stop" not in words and "start" not in words and "restart" not in words


def test_a_refused_start_leaves_the_generation_marker_as_it_was(monkeypatch, tmp_path):
    home = _private_home(tmp_path)
    unit = _unit(home, "# dgxm-managed-unit-v1\n[Service]\nExecStart=/bin/true\n")
    marker = home / ".local/state/dgx-monarch/worker-generation"
    marker.write_text("prior-authority\n", encoding="ascii")
    tools, _calls = _manager(tmp_path, f"LoadState=loaded\\nFragmentPath={unit}\\n"
                                       "DropInPaths=/etc/systemd/user/service.d/10-site.conf\\n")
    _stop_here(monkeypatch, home, tools)
    config, _host = _fleet(sys.executable)

    assert lifecycle.up(config, sync=False) is False
    assert marker.read_text(encoding="ascii") == "prior-authority\n"


def test_a_restart_whose_start_fails_after_a_full_stop_says_what_it_did(monkeypatch, capsys):
    """Every line states what the command recorded: here every stop finished and the start did not."""
    monkeypatch.setattr(lifecycle, "restart_preflight", lambda *_a: True)
    monkeypatch.setattr(lifecycle, "down", lambda _config, **_kwargs: True)
    monkeypatch.setattr(lifecycle, "up", lambda _config, **_kwargs: False)
    monkeypatch.setattr(lifecycle.time, "sleep", lambda _s: None)
    config, _host = _fleet()

    assert lifecycle.restart(config, sync=False) is False
    assert "every Worker service above was stopped, and the start did not finish" in capsys.readouterr().out


def test_a_start_notes_a_drop_in_the_distribution_ships_and_goes_on(monkeypatch, tmp_path, capsys):
    """A vendor drop-in under /usr/lib is no leftover and cannot be removed by this account: a note, no refusal."""
    home = _private_home(tmp_path)
    unit = _unit(home, "# dgxm-managed-unit-v1\n[Service]\nExecStart=/bin/true\n")
    tools, calls = _manager(tmp_path, f"LoadState=loaded\\nFragmentPath={unit}\\n"
                                      "DropInPaths=/usr/lib/systemd/user/service.d/10-timeout-abort.conf\\n")
    _stop_here(monkeypatch, home, tools)
    config, _host = _fleet(sys.executable)

    lifecycle.up(config, sync=False)
    assert "REFUSED_FOREIGN_DROPIN" not in capsys.readouterr().out
    assert "start" in calls.read_text().split()


def test_a_start_refuses_a_drop_in_the_manager_lists_before_it_stops_anything(monkeypatch, tmp_path, capsys):
    """A drop-in in a folder this account cannot write still shapes the Worker; the manager names it."""
    home = _private_home(tmp_path)
    unit = _unit(home, "# dgxm-managed-unit-v1\n[Service]\nExecStart=/bin/true\n")
    tools, calls = _manager(
        tmp_path, f"LoadState=loaded\\nFragmentPath={unit}\\nDropInPaths=/etc/systemd/user/service.d/x.conf\\n")
    _stop_here(monkeypatch, home, tools)
    config, _host = _fleet(sys.executable)

    assert lifecycle.up(config, sync=False) is False
    assert "REFUSED_FOREIGN_DROPIN" in capsys.readouterr().out
    assert "stop" not in calls.read_text().split() and "start" not in calls.read_text().split()


def _install_here(monkeypatch, home: Path, tools: Path) -> None:
    from dgx_monarch.cli import lifecycle_units

    _stop_here(monkeypatch, home, tools)
    monkeypatch.setattr(lifecycle, "sync_package", lambda *_a: True)
    assert lifecycle.install_systemd is lifecycle_units.install_systemd


def test_install_refuses_a_unit_the_manager_runs_from_another_file_before_any_change(monkeypatch, tmp_path, capsys):
    """A redirected config folder: the manager runs a different file than the one checked by path."""
    home = _private_home(tmp_path)
    tools, calls = _manager(tmp_path, "LoadState=loaded\\nFragmentPath=/elsewhere/dgxm-worker.service\\n")
    _install_here(monkeypatch, home, tools)
    config, _host = _fleet()

    assert lifecycle.install_systemd(config) is False
    assert "REFUSED_FOREIGN_FRAGMENT" in capsys.readouterr().out
    assert not (home / ".config/systemd/user/dgxm-worker.service").exists()
    assert calls.read_text().split().count("show") == 1


def test_install_checks_the_manager_again_after_the_reload_and_starts_nothing(monkeypatch, tmp_path, capsys):
    """A drop-in only the manager sees after the reload stops the install before any loop changes."""
    home = _private_home(tmp_path)
    tools = tmp_path / "bin"
    calls = tmp_path / "calls"
    reloaded = tmp_path / "reloaded"
    unit = home / ".config/systemd/user/dgxm-worker.service"
    _tool(tools, "systemctl", f'echo "$*" >> "{calls}"\n'
          f'case " $* " in *" daemon-reload "*) : > "{reloaded}";; *" show "*)\n'
          f'  if [ -f "{reloaded}" ]; then printf "LoadState=loaded\\nFragmentPath={unit}\\n'
          'DropInPaths=/etc/systemd/user/service.d/x.conf\\n"\n'
          '  else printf "LoadState=not-found\\nFragmentPath=\\nDropInPaths=\\n"; fi;; esac\nexit 0\n')
    _tool(tools, "pkill", "exit 1\n")
    _tool(tools, "pgrep", "exit 1\n")
    _install_here(monkeypatch, home, tools)
    config, _host = _fleet()

    assert lifecycle.install_systemd(config) is False
    output = capsys.readouterr().out
    assert "REFUSED_FOREIGN_DROPIN" in output and "/etc/systemd/user/service.d/x.conf" in output
    assert "in place but was not enabled or started" in output
    words = calls.read_text().split()
    assert "enable" not in words and "restart" not in words


def test_install_whose_reload_after_publishing_fails_says_the_unit_is_in_place_and_starts_nothing(
    monkeypatch, tmp_path, capsys,
):
    """The manager that took the start checks' reloads refuses the one that would read the new file."""
    home = _private_home(tmp_path)
    tools = tmp_path / "bin"
    calls = tmp_path / "calls"
    unit = home / ".config/systemd/user/dgxm-worker.service"
    _tool(tools, "systemctl", f'echo "$*" >> "{calls}"\n'
          f'case " $* " in *" daemon-reload "*) [ -f "{unit}" ] && exit 1;; *" show "*)\n'
          '  printf "LoadState=not-found\\nFragmentPath=\\nDropInPaths=\\n";; esac\nexit 0\n')
    _tool(tools, "pkill", "exit 1\n")
    _tool(tools, "pgrep", "exit 1\n")
    _install_here(monkeypatch, home, tools)
    config, _host = _fleet()

    assert lifecycle.install_systemd(config) is False
    output = capsys.readouterr().out
    assert f"FAILED ({MANAGER_VIEW_UNKNOWN_DETAIL})" in output
    assert "The new unit file is in place, but the unit was not enabled or started" in output
    assert unit.is_file()
    words = calls.read_text().split()
    assert "enable" not in words and "restart" not in words


@pytest.mark.parametrize("command", ["up", "down", "restart", "status", "install_systemd",
                                     "units_are_removable", "reap"])
def test_every_command_refuses_a_local_host_that_names_another_account(monkeypatch, capsys, command):
    """One account per Worker host: a local entry naming another SSH user would act on or report the wrong Worker."""
    host = HostConfig("localhost", "tcp://127.0.0.1:26600", ssh_user="someone-else")
    config = ClusterConfig(hosts=(host,), transport_security="trusted_fabric")
    touched: list[object] = []
    monkeypatch.setattr(lifecycle, "run_on_host", lambda *a, **k: touched.append(a) or pytest.fail("host work"))
    monkeypatch.setattr(lifecycle, "sync_package", lambda *a: touched.append(a) or pytest.fail("sync"))
    monkeypatch.setattr(actor_sweep.actor_reaper, "run_sweep", lambda **_k: pytest.fail("local sweep"))

    if command == "reap":
        assert actor_sweep.reap_command(config) is False
    elif command == "status":
        assert lifecycle.status(config) == []
    elif command == "up":
        assert lifecycle.up(config, sync=False) is False
    elif command == "restart":
        assert lifecycle.restart(config, sync=False) is False
    else:
        assert getattr(lifecycle, command)(config) is False
    assert "names SSH user someone-else" in capsys.readouterr().out
    assert touched == []


def test_the_account_sentence_names_only_a_local_entry_with_another_user():
    """Doctor shows the same sentence as a FAIL row; a remote entry or the caller's own name is fine."""
    import pwd

    from dgx_monarch.cli.lifecycle_host import local_other_account

    me = pwd.getpwuid(os.geteuid()).pw_name
    other = ClusterConfig(hosts=(HostConfig("localhost", "tcp://127.0.0.1:26600", ssh_user="someone-else"),))
    mine = ClusterConfig(hosts=(HostConfig("localhost", "tcp://127.0.0.1:26600", ssh_user=me),))
    assert "names SSH user someone-else" in (local_other_account(other) or "")
    assert local_other_account(mine) is None
    assert local_other_account(ClusterConfig(hosts=(HostConfig("localhost", "tcp://127.0.0.1:26600"),))) is None


class _Listener:
    """A child that holds a loopback LISTEN socket; the test terminates it."""

    def __init__(self) -> None:
        self.process = subprocess.Popen(
            [sys.executable, "-c",
             "import socket,sys;s=socket.socket();s.bind(('127.0.0.1',0));s.listen();"
             "print(s.getsockname()[1],flush=True);sys.stdin.read()"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
        self.port = int(self.process.stdout.readline())

    def close(self) -> None:
        self.process.stdin.close()
        self.process.terminate()
        self.process.wait(timeout=10)


@pytest.fixture
def listener():
    held = _Listener()
    try:
        yield held
    finally:
        held.close()


def _passive(tmp_path: Path, address: str, pid: int, *, foreign_lookup_fails: bool = False) -> dict:
    tools = tmp_path / "bin"
    # The foreign-loop lookup is the one pgrep call without -u.
    _tool(tools, "pgrep", f'case "$1" in -u) ;; *) exit 3;; esac\necho {pid}\n' if foreign_lookup_fails
          else f"echo {pid}\n")
    host = HostConfig("worker", address)
    config = ClusterConfig(hosts=(host,))

    def runner(_config, _host, script, timeout=30):
        return subprocess.run(
            ["bash", "-c", script], capture_output=True, text=True, timeout=timeout,
            env={"HOME": str(tmp_path), "PATH": f"{tools}:/usr/bin:/bin"},
        )

    return passive_worker_health(config, host, runner=runner)


def test_a_port_held_by_another_process_is_not_a_healthy_worker(tmp_path, listener):
    """The loop the lookup names runs, the port listens, but the listener is not the loop's."""
    loop = subprocess.Popen([sys.executable, "-c", "import sys;sys.stdin.read()"], stdin=subprocess.PIPE)
    try:
        health = _passive(tmp_path, f"tcp://127.0.0.1:{listener.port}", loop.pid)
    finally:
        loop.stdin.close()
        loop.wait(timeout=10)

    assert (health["running"], health["listening"], health["owner"]) == (True, True, False)
    assert health["healthy"] is False
    assert "not this Worker loop" in health["mode"]


def test_a_loop_that_owns_its_listener_is_healthy(tmp_path, listener):
    health = _passive(tmp_path, f"tcp://127.0.0.1:{listener.port}", listener.process.pid)

    assert (health["running"], health["listening"], health["owner"]) == (True, True, True)
    assert health["healthy"] is True
    assert "another account" not in health["mode"]


def test_a_health_read_says_when_another_accounts_loop_cannot_be_ruled_out(tmp_path, listener):
    """The start paths refuse when the other-account lookup fails; a health read says so in words."""
    health = _passive(tmp_path, f"tcp://127.0.0.1:{listener.port}", listener.process.pid,
                      foreign_lookup_fails=True)

    assert (health["running"], health["listening"], health["owner"]) == (True, True, True)
    assert "whether another account runs a loop on this address could not be read" in health["mode"]


def _library(monkeypatch, tmp_path: Path, source: str) -> dict:
    monkeypatch.setenv("HOME", str(_private_home(tmp_path)))
    api: dict = {}
    exec(compile(source, "<dgxm-generation>", "exec"), api)  # noqa: S102
    return api


class _OneClosedDescriptor:
    """``os`` for the helper, with one descriptor closed between the listing and its read."""

    def __init__(self, closed: str) -> None:
        self._closed = closed

    def readlink(self, path):
        if str(path).endswith("/" + self._closed):
            raise FileNotFoundError(path)
        return os.readlink(path)

    def __getattr__(self, name):
        return getattr(os, name)


@pytest.mark.parametrize(("source", "owned"), [(_OPERATIONS_LIBRARY, True), (_GENERATION_LIBRARY, False)],
                         ids=["operations", "frozen"])
def test_a_descriptor_closed_during_the_read_leaves_the_listener_owned(monkeypatch, tmp_path, source, owned):
    """The frozen unit helper keeps its old reading; the operations read the fixed one."""
    api = _library(monkeypatch, tmp_path, source)
    server = socket.socket()
    server.bind(("127.0.0.1", 0))
    server.listen()
    other = os.open(os.devnull, os.O_RDONLY)
    try:
        api["os"] = _OneClosedDescriptor(str(other))
        table, endpoint = _proc_listener_target(f"tcp://127.0.0.1:{server.getsockname()[1]}")
        assert api["owns_listener"](str(os.getpid()), table, endpoint) is owned
    finally:
        os.close(other)
        server.close()


def _function_source(program: str, name: str) -> str:
    start = program.index(f"\ndef {name}(") + 1
    end = program.index("\ndef ", start)
    return program[start:end] + "\n"


@pytest.mark.parametrize("reader", ["activation", "probe"])
def test_setups_listener_readers_skip_a_descriptor_closed_during_the_read(reader):
    """Guided setup's two listener readers keep a live listener owned through a closed descriptor."""
    from dgx_monarch.cli import setup_services_activation_scripts as activation

    server = socket.socket()
    server.bind(("127.0.0.1", 0))
    server.listen()
    other = os.open(os.devnull, os.O_RDONLY)
    address = f"tcp://127.0.0.1:{server.getsockname()[1]}"
    try:
        if reader == "activation":
            program = activation.build_activate_script(
                "python3", "s-" + "c" * 16, 1, "d" * 64, "[Unit]\n", address, start_service=True)
            source = _function_source(program, "endpoint_listener") + _function_source(program, "fd_sockets")
            call = "endpoint_listener"
        else:
            program = activation._header("s-" + "c" * 16, 1, "d" * 64, lock=False)
            source = _function_source(program, "listener")
            call = "listener"
        api: dict = {"address": address, "data": {"address": address}}
        exec("import ipaddress,os,pathlib\n" + source, api)  # noqa: S102
        api["os"] = _OneClosedDescriptor(str(other))
        assert api[call](os.getpid()) is True
    finally:
        os.close(other)
        server.close()


class _Systemd:
    """``subprocess`` for the helper: a unit whose stop leaves it in one state, and pkill."""

    DEVNULL = subprocess.DEVNULL
    TimeoutExpired = subprocess.TimeoutExpired

    def __init__(self, after_stop: str) -> None:
        self.state = "active"
        self.after_stop = after_stop
        self.calls: list[list[str]] = []

    def run(self, argv, **_kwargs):
        self.calls.append(list(argv))
        stdout = ""
        if argv[:3] == ["systemctl", "--user", "stop"]:
            self.state = self.after_stop
        elif argv[:3] == ["systemctl", "--user", "reset-failed"]:
            self.state = "inactive"
        elif argv[:3] == ["systemctl", "--user", "show"]:
            sub = {"failed": "failed", "inactive": "dead"}.get(self.state, "running")
            stdout = f"ActiveState={self.state}\nSubState={sub}\nMainPID=0\nJob=\n"
        return subprocess.CompletedProcess(argv, 1 if argv[0] == "pkill" else 0, stdout, "")


@pytest.mark.parametrize("after_stop", ["failed", "inactive"])
def test_a_failed_start_is_settled_whether_its_stop_leaves_the_unit_failed_or_inactive(
    monkeypatch, tmp_path, capsys, after_stop,
):
    """Both answers systemd can give after a stop settle the start; only failed needs clearing."""
    api = _library(monkeypatch, tmp_path, _OPERATIONS_LIBRARY)
    systemd = _Systemd(after_stop)
    api["subprocess"] = systemd
    api["time"] = type("Clock", (), {"sleep": staticmethod(lambda _s: None)})
    pattern = "dgxm-test-no-such-loop-" + os.urandom(8).hex()

    assert api["quiesce"]("systemd", pattern, "dgxm-worker.service", "-") is True
    resets = [call for call in systemd.calls if call[:3] == ["systemctl", "--user", "reset-failed"]]
    assert len(resets) == (1 if after_stop == "failed" else 0)
    assert ("CLEARED_FAILED_UNIT" in capsys.readouterr().out) is (after_stop == "failed")
    kill = next(call for call in systemd.calls if call[0] == "pkill")
    assert kill[:3] == ["pkill", "-u", str(os.geteuid())]


def test_the_frozen_helper_still_reads_a_failed_unit_as_unsettled(monkeypatch, tmp_path):
    """What the fix changes: the unit's own helper never cleared a failed state."""
    api = _library(monkeypatch, tmp_path, _GENERATION_LIBRARY)
    api["subprocess"] = _Systemd("failed")
    api["time"] = type("Clock", (), {"sleep": staticmethod(lambda _s: None)})

    assert api["quiesce"]("systemd", "dgxm-test-no-such-loop", "dgxm-worker.service", "-") is False
