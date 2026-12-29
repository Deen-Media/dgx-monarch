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
import time
from pathlib import Path

import pytest

from dgx_monarch.cli import actor_sweep, lifecycle, lifecycle_units
from dgx_monarch.cli.lifecycle_generation import (
    _GENERATION_LIBRARY,
    _OPERATIONS_LIBRARY,
    require_generation_shell,
)
from dgx_monarch.cli.lifecycle_systemd import (
    MANAGER_VIEW_UNKNOWN,
    MANAGER_VIEW_UNKNOWN_DETAIL,
    unit_remove_script,
)
from dgx_monarch.cli.loop_lookup import FOREIGN_ACCOUNT_LOOP, LOOKUP_UNKNOWN, loop_lookup_shell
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


def _no_sweep(monkeypatch) -> None:
    """No script here reads or signals this machine's processes: a stop names no actor and the sweep is a stand-in."""
    monkeypatch.setattr(actor_sweep, "sweep_script", lambda *_a, **_k: f"\necho '{SWEEP_OK}'\n")
    monkeypatch.setattr(actor_sweep, "actors_before_stop_script", lambda *_a, **_k: "\n", raising=False)


def _run_scripts_here(monkeypatch, home: Path, tools: Path, calls: Path) -> None:
    """Run each lifecycle script in bash with stand-ins; systemctl only records its call."""
    monkeypatch.setattr(lifecycle, "_is_local", lambda _host: False)
    monkeypatch.setattr(lifecycle, "locked_script", lambda _python, script, **_kwargs: script)
    _no_sweep(monkeypatch)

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


def _manager(tmp_path: Path, show: str, *, is_active: str | None = None) -> tuple[Path, Path]:
    """A stand-in systemctl that records every call and answers as a working manager does.

    ``show`` prints, of the text ``show``, the properties the call asks for, and
    every other line as it stands. ``is-active`` says inactive (exit 3) until a
    start or a restart, and active until a stop, or runs ``is_active`` instead.
    """
    tools = tmp_path / "bin"
    calls = tmp_path / "calls"
    state = tmp_path / "unit-state"
    state_answer = is_active or f'if [ -e "{state}" ]; then echo active; else echo inactive; exit 3; fi'
    _tool(tools, "systemctl", f'echo "$*" >> "{calls}"\ncase " $* " in\n'
          f'  *" show "*) printf "{show}" | while IFS= read -r line; do\n'
          '      case "$line" in LoadState=*|FragmentPath=*|DropInPaths=*)\n'
          '        case " $* " in *" --property=${line%%=*} "*) ;; *) continue;; esac;;\n'
          '      esac\n'
          '      printf "%s\\n" "$line"\n'
          '    done;;\n'
          f'  *" is-active "*) {state_answer};;\n'
          f'  *" start "*|*" restart "*) : > "{state}";;\n'
          f'  *" stop "*) rm -f -- "{state}";;\n'
          'esac\nexit 0\n')
    _tool(tools, "pkill", "exit 1\n")
    _tool(tools, "pgrep", "exit 1\n")
    return tools, calls


def _stop_here(monkeypatch, home: Path, tools: Path) -> None:
    monkeypatch.setattr(lifecycle, "_is_local", lambda _host: False)
    monkeypatch.setattr(lifecycle, "locked_script", lambda _python, script, **_kwargs: script)
    _no_sweep(monkeypatch)
    monkeypatch.setattr(lifecycle, "run_on_host", lambda _c, _h, script, timeout=60: subprocess.run(
        ["bash", "-s"], input=script, capture_output=True, text=True, timeout=timeout,
        env={"HOME": str(home), "USER": "operator", "PATH": f"{tools}:/usr/bin:/bin"}))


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
    assert f"worker: FAILED {refusal}" in output and "its Worker was left as it was" in output
    way = "; if that unit is yours, stop it with systemctl --user stop dgxm-worker.service"
    # Where the manager runs another file, the refusal itself says what to do with that file.
    more = (", or remove the file, finish or stop every other render on these Workers, "
            "then run dgxm install-service") if refusal == "REFUSED_FOREIGN_UNIT" else ""
    assert f"    worker: its Worker was left as it was{way}{more}\n" in output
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
    unit = home / ".config/systemd/user/dgxm-worker.service"
    tools, calls = _manager(tmp_path, "")
    _tool(tools, "systemctl", f'echo "$*" >> "{calls}"\ncase " $* " in *" show "*)\n'
          f'  if [ -f "{unit}" ]; then printf "LoadState=loaded\\nFragmentPath={unit}\\n"\n'
          '  else printf "LoadState=not-found\\nFragmentPath=\\n"; fi\n'
          '  printf "DropInPaths=/usr/lib/systemd/user/service.d/10-timeout-abort.conf\\n";; esac\nexit 0\n')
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

    assert lifecycle.restart(config, sync=False) is None
    out = capsys.readouterr().out
    assert f"worker: UNKNOWN ({MANAGER_VIEW_UNKNOWN_DETAIL})" in out
    assert out.rstrip().endswith("restart refused before stopping any Worker service")
    words = calls.read_text().split()
    assert "stop" not in words and "start" not in words


@pytest.mark.parametrize(("is_active", "outcome"), [
    ("exit 1", None), ("echo active", False), ("echo deactivating; exit 3", False), ("echo inactive; exit 3", True),
], ids=["no-answer", "active", "still-stopping", "stopped"])
def test_a_stop_reports_down_only_when_the_manager_says_the_unit_stopped(
    monkeypatch, tmp_path, capsys, is_active, outcome,
):
    """No answer after the stop is unknown, and any state but a stopped one is a unit that still runs."""
    home = _private_home(tmp_path)
    unit = _unit(home, "# dgxm-managed-unit-v1\n[Service]\nExecStart=/bin/true\n")
    tools, calls = _manager(tmp_path, f"LoadState=loaded\\nFragmentPath={unit}\\nDropInPaths=\\n",
                            is_active=is_active)
    _stop_here(monkeypatch, home, tools)
    config, _host = _fleet()

    assert lifecycle.down(config) is outcome
    output = capsys.readouterr().out
    assert ("worker: down" in output) is (outcome is True)
    assert (MANAGER_VIEW_UNKNOWN_DETAIL in output) is (outcome is None)
    assert "stop" in calls.read_text().split()


def test_a_start_whose_unit_state_cannot_be_read_is_unknown_and_not_undone(monkeypatch, tmp_path, capsys):
    """The unit may run: a start that cannot read its state neither reports it nor stops it again."""
    home = _private_home(tmp_path)
    unit = _unit(home, "# dgxm-managed-unit-v1\n[Service]\nExecStart=/bin/true\n")
    tools, calls = _manager(tmp_path, f"LoadState=loaded\\nFragmentPath={unit}\\nDropInPaths=\\n", is_active="exit 1")
    _stop_here(monkeypatch, home, tools)
    config, _host = _fleet(sys.executable)

    assert lifecycle.up(config, sync=False) is None
    assert f"worker: UNKNOWN ({MANAGER_VIEW_UNKNOWN_DETAIL})" in capsys.readouterr().out
    words = calls.read_text().split()
    assert words.count("start") == 1 and words.count("stop") == 1


@pytest.mark.parametrize("command", ["up", "down"])
@pytest.mark.parametrize("answer", [
    "LoadState=loaded\\nFragmentPath={unit}\\n",
    "LoadState=loaded\\nFragmentPath={unit}\\nDropInPaths=\\nDropInPaths=\\n",
    "LoadState=loaded\\nLoadState=loaded\\nFragmentPath={unit}\\nDropInPaths=\\n",
    "LoadState=not-found\\nFragmentPath={unit}\\nDropInPaths=\\n",
    "LoadState=loaded\\nFragmentPath=\\nDropInPaths=\\n",
    "LoadState=bogus\\nFragmentPath={unit}\\nDropInPaths=\\n",
    "LoadState=loaded\\nFragmentPath={unit}\\nUnexpected=1\\nDropInPaths=\\n",
], ids=["no-drop-in-line", "two-drop-in-lines", "two-load-lines", "not-found-with-a-file", "loaded-without-a-file",
        "unknown-load-state", "unasked-line"])
def test_an_incomplete_or_contradictory_manager_answer_is_unknown_and_changes_nothing(
    monkeypatch, tmp_path, capsys, command, answer,
):
    home = _private_home(tmp_path)
    unit = _unit(home, "# dgxm-managed-unit-v1\n[Service]\nExecStart=/bin/true\n")
    marker = home / ".local/state/dgx-monarch/worker-generation"
    marker.write_text("prior-authority\n", encoding="ascii")
    tools, calls = _manager(tmp_path, answer.format(unit=unit))
    _stop_here(monkeypatch, home, tools)
    config, _host = _fleet(sys.executable)

    assert (lifecycle.up(config, sync=False) if command == "up" else lifecycle.down(config)) is None
    assert f"worker: UNKNOWN ({MANAGER_VIEW_UNKNOWN_DETAIL})" in capsys.readouterr().out
    words = calls.read_text().split()
    assert "stop" not in words and "start" not in words
    assert marker.read_text(encoding="ascii") == "prior-authority\n"


@pytest.mark.parametrize("listed", ["relative/path.conf", "[unprintable]",
                                    "/usr/lib/systemd/user/service.d/10-timeout-abort.conf [unprintable]"])
def test_a_start_whose_manager_lists_a_drop_in_it_cannot_name_is_unknown(monkeypatch, tmp_path, capsys, listed):
    """A drop-in whose path the answer does not carry cannot be told from one that is allowed."""
    home = _private_home(tmp_path)
    unit = _unit(home, "# dgxm-managed-unit-v1\n[Service]\nExecStart=/bin/true\n")
    tools, calls = _manager(tmp_path, f"LoadState=loaded\\nFragmentPath={unit}\\nDropInPaths={listed}\\n")
    _stop_here(monkeypatch, home, tools)
    config, _host = _fleet(sys.executable)

    assert lifecycle.up(config, sync=False) is None
    assert f"worker: UNKNOWN ({MANAGER_VIEW_UNKNOWN_DETAIL})" in capsys.readouterr().out
    words = calls.read_text().split()
    assert "stop" not in words and "start" not in words


def test_a_drop_in_path_is_read_as_text_and_never_as_a_file_pattern(monkeypatch, tmp_path, capsys):
    home = _private_home(tmp_path)
    unit = _unit(home, "# dgxm-managed-unit-v1\n[Service]\nExecStart=/bin/true\n")
    folder = tmp_path / "dropins"
    folder.mkdir()
    for name in ("z1.conf", "z2.conf"):
        (folder / name).write_text("[Service]\n", encoding="ascii")
    tools, calls = _manager(tmp_path, f"LoadState=loaded\\nFragmentPath={unit}\\nDropInPaths={folder}/z*.conf\\n")
    _stop_here(monkeypatch, home, tools)
    config, _host = _fleet(sys.executable)

    assert lifecycle.up(config, sync=False) is False
    output = capsys.readouterr().out
    assert f"{folder}/z*.conf" in output
    assert "z1.conf" not in output and "z2.conf" not in output
    words = calls.read_text().split()
    assert "stop" not in words and "start" not in words


@pytest.mark.parametrize("command", ["up", "down", "install"])
@pytest.mark.parametrize(("load", "fragment"), [
    ("bad-setting", "/etc/systemd/user/dgxm-worker.service"), ("error", "/etc/systemd/user/dgxm-worker.service"),
    ("stub", "/etc/systemd/user/dgxm-worker.service"), ("masked", "/dev/null"),
])
def test_another_unit_file_is_refused_whatever_its_load_state(monkeypatch, tmp_path, capsys, command, load, fragment):
    """The manager would run that file, or none, whether or not it could load it."""
    home = _private_home(tmp_path)
    text = "# dgxm-managed-unit-v1\n[Service]\nExecStart=/bin/true\n"
    unit = _unit(home, text)
    tools, calls = _manager(tmp_path, f"LoadState={load}\\nFragmentPath={fragment}\\nDropInPaths=\\n")
    _install_here(monkeypatch, home, tools)
    config, _host = _fleet(sys.executable)

    run = {"up": lambda: lifecycle.up(config, sync=False), "down": lambda: lifecycle.down(config),
           "install": lambda: lifecycle.install_systemd(config)}[command]
    assert run() is False
    output = capsys.readouterr().out
    assert "REFUSED_FOREIGN_FRAGMENT" in output
    assert ("systemctl --user unmask dgxm-worker.service" in output) is (load == "masked")
    # A mask leaves one next step, the refusal's own: the loop may run outside systemd.
    assert ("if that unit is yours, stop it with" in output) is (command == "down" and load != "masked")
    assert (": its Worker was left as it was\n" in output) is (command == "down" and load == "masked")
    assert not {"stop", "start", "enable", "restart"} & set(calls.read_text().split())
    assert unit.read_text(encoding="utf-8") == text


@pytest.mark.parametrize(("command", "outcome"), [("down", True), ("up", None)])
def test_our_own_unit_that_the_manager_could_not_load_can_be_stopped_but_not_started(
    monkeypatch, tmp_path, command, outcome,
):
    """A start would stop the loop that runs and then fail; a stop still ends it."""
    home = _private_home(tmp_path)
    unit = _unit(home, "# dgxm-managed-unit-v1\n[Service]\nExecStart=not-absolute\n")
    tools, calls = _manager(tmp_path, f"LoadState=bad-setting\\nFragmentPath={unit}\\nDropInPaths=\\n")
    _stop_here(monkeypatch, home, tools)
    config, _host = _fleet(sys.executable)

    assert (lifecycle.up(config, sync=False) if command == "up" else lifecycle.down(config)) is outcome
    assert ("stop" in calls.read_text().split()) is (command == "down")


@pytest.mark.parametrize(("said", "reason"), [
    ("Failed to stop dgxm-worker.service: Unit has a bad unit file setting.\\nSee user logs for details.\\n",
     "Failed to stop dgxm-worker.service: Unit has a bad unit file setting. See user logs for details."),
    ("", "it gave no reason"),
], ids=["with-a-reason", "without-one"])
def test_a_stop_that_systemd_refuses_prints_the_reason_and_the_two_next_steps(
    monkeypatch, tmp_path, capsys, said, reason,
):
    home = _private_home(tmp_path)
    unit = _unit(home, "# dgxm-managed-unit-v1\n[Service]\nRestart=always\n")
    tools, _calls = _manager(tmp_path, f"LoadState=bad-setting\\nFragmentPath={unit}\\nDropInPaths=\\n")
    manager = (tools / "systemctl").read_text()
    _tool(tools, "systemctl", f'case " $* " in *" stop "*) printf "{said}" >&2; exit 1;; esac\n' + manager)
    _stop_here(monkeypatch, home, tools)
    config, _host = _fleet()

    assert lifecycle.down(config) is False
    assert capsys.readouterr().out.endswith(
        "  worker: FAILED (host reported a stop failure)\n"
        f"    worker: systemctl --user stop dgxm-worker.service failed: {reason}\n"
        "    worker: systemctl --user status dgxm-worker.service on that host says why; to write the "
        "unit anew, finish or stop every other render on these Workers, then run dgxm install-service\n")


@pytest.mark.parametrize("command", ["up", "restart", "down", "install", "first-install", "remove"])
def test_a_unit_file_the_manager_does_not_read_is_refused_before_any_worker_is_stopped(
    monkeypatch, tmp_path, capsys, command,
):
    """A redirected config folder: our file is there, the manager knows no such unit, and a loop runs.

    A start would end that loop and then have nothing to start.
    """
    home = _private_home(tmp_path)
    unit = home / ".config/systemd/user/dgxm-worker.service"
    if command != "first-install":
        _unit(home, "# dgxm-managed-unit-v1\n[Service]\nExecStart=/bin/true\n")
    tools, calls = _manager(tmp_path, "LoadState=not-found\\nFragmentPath=\\nDropInPaths=\\n")
    _tool(tools, "pkill", f'echo pkill >> "{calls}"\nexit 0\n')
    _install_here(monkeypatch, home, tools)
    config, _host = _fleet(sys.executable)

    if command == "remove":
        result = _remove_unit(home, tools)
        assert result.returncode == 1 and "REFUSED_FOREIGN_FRAGMENT not-read" in result.stdout.splitlines()
    else:
        run = {"up": lambda: lifecycle.up(config, sync=False), "down": lambda: lifecycle.down(config),
               "restart": lambda: lifecycle.restart(config, sync=False)}.get(
                   command, lambda: lifecycle.install_systemd(config))
        assert run() is False
        output = capsys.readouterr().out
        assert "the user manager does not read ~/.config/systemd/user/dgxm-worker.service" in output
        assert "XDG_CONFIG_HOME" in output
        assert ("its Worker was left as it was; systemctl --user stop dgxm-worker.service ends it only when "
                "systemd started it\n" in output) is (command == "down")
        assert ("The new unit file is in place, but the unit was not enabled or started" in output) is (
            command == "first-install")
    assert not {"stop", "start", "enable", "disable", "restart", "pkill"} & set(calls.read_text().split())
    assert unit.is_file()


@pytest.mark.parametrize("command", ["down", "install", "uninstall"])
def test_a_masked_unit_is_named_as_masked_where_the_mask_is_the_link_systemctl_makes(
    monkeypatch, tmp_path, capsys, command,
):
    """``systemctl --user mask`` on a host with no unit file links its path to /dev/null."""
    home = _private_home(tmp_path)
    unit = _unit(home, "")
    unit.unlink()
    unit.symlink_to("/dev/null")
    tools, calls = _manager(tmp_path, "LoadState=masked\\nFragmentPath=/dev/null\\nDropInPaths=\\n")
    _install_here(monkeypatch, home, tools)
    config, _host = _fleet(sys.executable)

    run = {"down": lifecycle.down, "install": lifecycle.install_systemd,
           "uninstall": lifecycle.units_are_removable}[command]
    assert run(config) is False
    output = capsys.readouterr().out
    assert "is masked" in output and "systemctl --user unmask dgxm-worker.service" in output
    assert "REFUSED_FOREIGN_UNIT" not in output
    assert not calls.exists() or not {"stop", "start", "enable", "restart"} & set(calls.read_text().split())
    assert unit.is_symlink()


OWN_UNIT = "# dgxm-managed-unit-v1\n[Service]\nExecStart=/bin/true\n"


def _two_hosts(monkeypatch, tmp_path, second: str, *, unit_there: bool = True) -> tuple[ClusterConfig, dict[str, Path]]:
    """Two hosts, each with its own home, unit and manager: ``one`` is healthy, ``second`` is what ``two`` shows.

    Returns the config and each host's folder, which holds its ``home`` and the ``calls`` its manager got.
    """
    folders = {name: tmp_path / name for name in ("one", "two")}
    for name, folder in folders.items():
        folder.mkdir()
        unit = _unit(_private_home(folder), OWN_UNIT)
        _manager(folder, f"LoadState=loaded\\nFragmentPath={unit}\\nDropInPaths=\\n" if name == "one"
                 else second.replace("UNIT", str(unit)))
        if name == "two" and not unit_there:
            unit.unlink()
    _stop_here(monkeypatch, folders["one"] / "home", folders["one"] / "bin")
    monkeypatch.setattr(lifecycle, "run_on_host", lambda _c, host, script, timeout=60: subprocess.run(
        ["bash", "-s"], input=script, capture_output=True, text=True, timeout=timeout,
        env={"HOME": str(folders[host.name] / "home"), "USER": "operator",
             "PATH": f"{folders[host.name] / 'bin'}:/usr/bin:/bin"}))
    hosts = (HostConfig("one", "tcp://192.0.2.10:26600"), HostConfig("two", "tcp://192.0.2.11:26600"))
    return ClusterConfig(hosts=hosts, transport_security="trusted_fabric", python_bin=sys.executable), folders


def _touched(folder: Path) -> set[str]:
    """What the manager of one host was told to do, apart from the questions it was asked."""
    calls = folder / "calls"
    return {"stop", "start", "restart", "enable", "disable"} & set(calls.read_text().split() if calls.exists() else ())


NOT_THE_UNIT_IT_RUNS = {
    "another-file": ("LoadState=loaded\\nFragmentPath=/elsewhere/dgxm-worker.service\\nDropInPaths=\\n",
                     "systemd runs dgxm-worker.service from /elsewhere/dgxm-worker.service"),
    "masked": ("LoadState=masked\\nFragmentPath=/dev/null\\nDropInPaths=\\n", "dgxm-worker.service is masked"),
    "folder-not-read": ("LoadState=not-found\\nFragmentPath=\\nDropInPaths=\\n", "the user manager does not read"),
}


@pytest.mark.parametrize("command", ["uninstall", "restart"])
@pytest.mark.parametrize("case", NOT_THE_UNIT_IT_RUNS)
def test_a_unit_refused_on_the_second_host_stops_no_worker_on_the_first(monkeypatch, tmp_path, capsys, case, command):
    """Both ask every host before the first stop, so neither leaves a pair half stopped."""
    from dgx_monarch.cli.main import _uninstall_cluster

    shows, says = NOT_THE_UNIT_IT_RUNS[case]
    config, folders = _two_hosts(monkeypatch, tmp_path, shows)
    result = _uninstall_cluster(config, None, None) if command == "uninstall" else lifecycle.restart(config, sync=False)
    assert result is False
    output = capsys.readouterr().out
    assert "two: REFUSED_FOREIGN_FRAGMENT" in output and says in output and "one:" not in output
    for folder in folders.values():
        assert _touched(folder) == set()
        assert (folder / "home/.config/systemd/user/dgxm-worker.service").read_text(encoding="utf-8") == OWN_UNIT


def test_a_stop_takes_one_host_after_the_other_so_a_refusal_on_the_second_comes_after_the_first(
    monkeypatch, tmp_path, capsys,
):
    config, folders = _two_hosts(monkeypatch, tmp_path, NOT_THE_UNIT_IT_RUNS["another-file"][0])
    assert lifecycle.down(config) is False
    output = capsys.readouterr().out
    assert "  one: down\n" in output and "  two: FAILED REFUSED_FOREIGN_FRAGMENT" in output
    assert "    two: its Worker was left as it was" in output
    assert "stop" in _touched(folders["one"]) and _touched(folders["two"]) == set()


def test_an_uninstall_whose_second_manager_does_not_answer_is_unknown_and_stops_nothing(monkeypatch, tmp_path, capsys):
    from dgx_monarch.cli.main import _uninstall_cluster

    config, folders = _two_hosts(monkeypatch, tmp_path, "")
    assert _uninstall_cluster(config, None, None) is None
    assert f"  two: UNKNOWN ({MANAGER_VIEW_UNKNOWN_DETAIL}); nothing was changed there\n" == capsys.readouterr().out
    assert _touched(folders["one"]) == _touched(folders["two"]) == set()


@pytest.mark.parametrize(("second", "unit_there"), [
    ("LoadState=loaded\\nFragmentPath=UNIT\\nDropInPaths=\\n", True),
    ("LoadState=bad-setting\\nFragmentPath=UNIT\\nDropInPaths=\\n", True),
    ("LoadState=loaded\\nFragmentPath=UNIT\\nDropInPaths=/etc/systemd/user/dgxm-worker.service.d/mine.conf\\n", True),
    ("", False),
], ids=["healthy", "unit-that-does-not-load", "with-a-drop-in", "no-unit-and-no-manager"])
def test_an_uninstall_goes_through_wherever_a_stop_does(monkeypatch, tmp_path, capsys, second, unit_there):
    """The first check refuses nothing that the stop and the removal after it can handle."""
    from dgx_monarch.cli.main import _uninstall_cluster

    config, folders = _two_hosts(monkeypatch, tmp_path, second, unit_there=unit_there)
    assert _uninstall_cluster(config, None, None) is True, capsys.readouterr().out
    output = capsys.readouterr().out
    for name, folder in folders.items():
        assert f"  {name}: down\n" in output and f"  {name}: unit removed\n" in output
        assert not (folder / "home/.config/systemd/user/dgxm-worker.service").exists()
        assert _touched(folder) == ({"stop", "disable"} if name == "one" or unit_there else set())


def test_a_start_checks_the_unit_again_after_its_own_reload(monkeypatch, tmp_path, capsys):
    """The reload just before the start can change the file the manager runs."""
    home = _private_home(tmp_path)
    unit = _unit(home, "# dgxm-managed-unit-v1\n[Service]\nExecStart=/bin/true\n")
    marker = home / ".local/state/dgx-monarch/worker-generation"
    marker.write_text("prior-authority\n", encoding="ascii")
    tools, calls = _manager(tmp_path, "")
    reloads = tmp_path / "reloads"
    _tool(tools, "systemctl", f'echo "$*" >> "{calls}"\ncase " $* " in\n'
          f'  *" daemon-reload "*) echo reload >> "{reloads}";;\n'
          f'  *" show "*) if [ "$(grep -c reload "{reloads}")" -ge 2 ]; then file=/elsewhere/dgxm-worker.service\n'
          f'    else file={unit}; fi\n'
          '    printf "LoadState=loaded\\nFragmentPath=$file\\nDropInPaths=\\n";;\nesac\nexit 0\n')
    _stop_here(monkeypatch, home, tools)
    config, _host = _fleet(sys.executable)

    assert lifecycle.up(config, sync=False) is False
    output = capsys.readouterr().out
    assert "REFUSED_FOREIGN_FRAGMENT" in output and "/elsewhere/dgxm-worker.service" in output
    words = calls.read_text().split()
    assert "stop" not in words and "start" not in words
    assert marker.read_text(encoding="ascii") == "prior-authority\n"


def _remove_unit(home: Path, tools: Path) -> subprocess.CompletedProcess:
    return subprocess.run(["bash", "-s"], input=unit_remove_script("# no legacy unit here\n"), capture_output=True,
                          text=True, env={"HOME": str(home), "PATH": f"{tools}:/usr/bin:/bin"})


def test_a_removal_whose_result_the_manager_does_not_confirm_is_unknown(tmp_path):
    """The unit may still run: a manager that stops answering is not a unit that stopped."""
    home = _private_home(tmp_path)
    unit = _unit(home, "# dgxm-managed-unit-v1\n[Service]\nExecStart=/bin/true\n")
    tools, calls = _manager(tmp_path, f"LoadState=loaded\\nFragmentPath={unit}\\nDropInPaths=\\n", is_active="exit 1")

    result = _remove_unit(home, tools)
    assert result.returncode == 75 and MANAGER_VIEW_UNKNOWN in result.stdout.splitlines()
    assert "disable" in calls.read_text().split()


def test_a_removal_whose_reload_the_manager_does_not_answer_is_unknown(tmp_path):
    """The file is gone by then, so nothing failed to be removed: what the manager still runs is not known."""
    home = _private_home(tmp_path)
    unit = _unit(home, "# dgxm-managed-unit-v1\n[Service]\nExecStart=/bin/true\n")
    tools, calls = _manager(tmp_path, "")
    _tool(tools, "systemctl", f'echo "$*" >> "{calls}"\ncase " $* " in\n'
          f'  *" show "*) printf "LoadState=loaded\\nFragmentPath={unit}\\nDropInPaths=\\n";;\n'
          '  *" daemon-reload "*) exit 1;;\nesac\nexit 0\n')

    result = _remove_unit(home, tools)
    assert result.returncode == 75 and MANAGER_VIEW_UNKNOWN in result.stdout.splitlines()
    assert not unit.exists()


def test_a_removal_whose_unit_still_runs_is_not_done(tmp_path):
    home = _private_home(tmp_path)
    unit = _unit(home, "# dgxm-managed-unit-v1\n[Service]\nExecStart=/bin/true\n")
    tools, _calls = _manager(tmp_path, f"LoadState=loaded\\nFragmentPath={unit}\\nDropInPaths=\\n",
                             is_active="echo active")

    result = _remove_unit(home, tools)
    assert result.returncode == 1 and "FAILED_STILL_PRESENT" in result.stdout.splitlines()
    assert "DONE" not in result.stdout.splitlines()


def test_a_removal_reads_the_manager_before_it_changes_anything(tmp_path):
    home = _private_home(tmp_path)
    unit = _unit(home, "# dgxm-managed-unit-v1\n[Service]\nExecStart=/bin/true\n")
    marker = home / ".local/state/dgx-monarch/worker-generation"
    marker.write_text("prior-authority\n", encoding="ascii")
    tools, calls = _manager(tmp_path, "LoadState=loaded\\nFragmentPath=/elsewhere/dgxm-worker.service\\nDropInPaths=\\n")

    result = _remove_unit(home, tools)
    assert result.returncode == 1 and "REFUSED_FOREIGN_FRAGMENT /elsewhere/dgxm-worker.service" in result.stdout
    assert unit.is_file() and "disable" not in calls.read_text().split()
    assert marker.read_text(encoding="ascii") == "prior-authority\n"


def test_a_removal_with_no_unit_needs_no_manager(tmp_path):
    """A host that ran the Worker without a unit may have no user manager at all."""
    home = _private_home(tmp_path)
    tools, _calls = _manager(tmp_path, "")
    _tool(tools, "systemctl", "exit 1\n")

    result = _remove_unit(home, tools)
    assert result.returncode == 0, result.stdout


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
    (lambda _t: subprocess.CompletedProcess([], 1, "STOP_BEGAN\nLOOP_STILL_THERE 12\nFAILED_NOHUP_ACTIVE\n", ""), False),
    (lambda _t: subprocess.CompletedProcess([], 1, "STOP_BEGAN\nLOOP_STILL_THERE 12\nFAILED_STRAY_ACTIVE\n", ""), False),
], ids=["exit-255-after-it-began", "exit-255-before", "timeout-after-it-began", "timeout-nothing-read",
        "timeout-before", "its-loop-is-still-there", "unit-stopped-beside-a-stray-loop"])
def test_restart_starts_again_every_host_whose_stop_began_unless_its_old_loop_did_not_end(
    monkeypatch, capsys, stop, again,
):
    started = _restart_with_one_stop(monkeypatch, stop)
    out = capsys.readouterr().out
    if again:
        assert started == [("tcp://192.0.2.10:26600",)]
        # It names the hosts and promises nothing about one that is left out.
        assert "starting again the Worker services it stopped or began to stop (worker)\n" in out
    else:
        assert started == [] and "starting again" not in out


def test_a_stop_that_waits_for_the_lock_outlives_its_caller_and_the_line_says_so(monkeypatch, capsys, tmp_path):
    """The caller's time is up while another command holds the lock; the script has all its text and runs later."""
    from dgx_monarch.cli.lifecycle_lock import lifecycle_lock_source

    holder = subprocess.Popen(
        [sys.executable, "-I", "-c", lifecycle_lock_source()
         + "import sys\nfd=acquire_lifecycle_lock(sys.argv[1])\nprint('HELD',flush=True)\nsys.stdin.read()\n", str(tmp_path)],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    try:
        assert holder.stdout.readline() == "HELD\n"
        monkeypatch.setattr(lifecycle, "build_stop_script", lambda *_a, **_k: 'touch "$HOME/stopped"')

        def run_host(_config, _host, script, timeout=60):
            return subprocess.run(["bash", "-s"], input=script, capture_output=True, text=True, timeout=1,
                                  env={"HOME": str(tmp_path), "PATH": "/usr/bin:/bin"})

        monkeypatch.setattr(lifecycle, "run_on_host", run_host)
        host = HostConfig("worker", "tcp://192.0.2.10:26600")
        config = ClusterConfig(hosts=(host,), transport_security="trusted_fabric", python_bin=sys.executable)
        assert lifecycle.down(config) is None
        out = capsys.readouterr().out
        assert "may still do so once another Worker command there ends" in out
        assert not (tmp_path / "stopped").exists()
    finally:
        holder.communicate("")
    until = time.monotonic() + 20
    while not (tmp_path / "stopped").exists() and time.monotonic() < until:
        time.sleep(0.05)
    assert (tmp_path / "stopped").exists()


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
    monkeypatch.setattr(lifecycle, "sync_package", lambda *_a, **_k: events.append("sync") or synced)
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


def test_a_start_goes_on_past_a_drop_in_the_distribution_ships(monkeypatch, tmp_path, capsys):
    """A vendor drop-in under /usr/lib is no leftover and cannot be removed by this account: no refusal."""
    home = _private_home(tmp_path)
    unit = _unit(home, "# dgxm-managed-unit-v1\n[Service]\nExecStart=/bin/true\n")
    # Never active, so the start does not wait for a listener that this test has none of.
    tools, calls = _manager(tmp_path, f"LoadState=loaded\\nFragmentPath={unit}\\n"
                                      "DropInPaths=/usr/lib/systemd/user/service.d/10-timeout-abort.conf\\n",
                            is_active="exit 1")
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
    tools, calls = _manager(tmp_path, "LoadState=loaded\\nFragmentPath=/elsewhere/dgxm-worker.service\\nDropInPaths=\\n")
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
    assert "The new unit file is in place, but the unit was not enabled or started" in output
    words = calls.read_text().split()
    assert "enable" not in words and "restart" not in words


def test_install_checks_the_manager_again_after_the_enable_and_starts_nothing(monkeypatch, tmp_path, capsys):
    """enable reloads the manager too: what it reads then is checked before a loop is stopped or started."""
    home = _private_home(tmp_path)
    tools = tmp_path / "bin"
    calls = tmp_path / "calls"
    enabled = tmp_path / "enabled"
    unit = home / ".config/systemd/user/dgxm-worker.service"
    _tool(tools, "systemctl", f'echo "$*" >> "{calls}"\n'
          f'case " $* " in *" enable "*) : > "{enabled}";; *" show "*)\n'
          f'  if [ -f "{enabled}" ]; then printf "LoadState=loaded\\nFragmentPath=/elsewhere/dgxm-worker.service\\n'
          'DropInPaths=\\n"\n'
          f'  elif [ -f "{unit}" ]; then printf "LoadState=loaded\\nFragmentPath={unit}\\nDropInPaths=\\n"\n'
          '  else printf "LoadState=not-found\\nFragmentPath=\\nDropInPaths=\\n"; fi;; esac\nexit 0\n')
    _tool(tools, "pkill", f'echo pkill >> "{calls}"\nexit 1\n')
    _tool(tools, "pgrep", "exit 1\n")
    _install_here(monkeypatch, home, tools)
    config, _host = _fleet()

    assert lifecycle.install_systemd(config) is False
    output = capsys.readouterr().out
    assert "REFUSED_FOREIGN_FRAGMENT" in output
    assert "in place and enabled, but the unit was not started and no loop was stopped" in output
    words = calls.read_text().split()
    assert "enable" in words and "restart" not in words and "pkill" not in words


def test_install_repairs_its_own_unit_that_the_manager_could_not_load(monkeypatch, tmp_path):
    """The way out for a unit file damaged by hand: install writes a new one, and the manager loads it."""
    home = _private_home(tmp_path)
    unit = _unit(home, "# dgxm-managed-unit-v1\n[Service]\nExecStart=not-absolute\n")
    tools, calls = _manager(tmp_path, "")
    _tool(tools, "systemctl", f'echo "$*" >> "{calls}"\n'
          'case " $* " in *" show "*)\n'
          f'  if grep -q not-absolute "{unit}"; then load=bad-setting; else load=loaded; fi\n'
          f'  printf "LoadState=$load\\nFragmentPath={unit}\\nDropInPaths=\\n";;\n'
          '  *" is-active "*) echo active;; esac\nexit 0\n')
    _tool(tools, "loginctl", "echo yes\n")
    _install_here(monkeypatch, home, tools)
    monkeypatch.setattr(lifecycle_units, "owned_listener_probe_shell",
                        lambda *_a: loop_lookup_shell() + "dgxm_owned_listener_ready() { return 0; }\n", raising=False)
    config, _host = _fleet()

    assert lifecycle.install_systemd(config) is True
    assert "not-absolute" not in unit.read_text(encoding="utf-8")
    assert "restart" in calls.read_text().split()


def test_an_install_whose_restart_cannot_be_read_back_says_that_the_worker_may_run(monkeypatch, tmp_path, capsys):
    """The restart went through and the manager then gave no answer: that is not a unit that failed."""
    home = _private_home(tmp_path)
    unit = _unit(home, "# dgxm-managed-unit-v1\n[Service]\nExecStart=/bin/true\n")
    tools, calls = _manager(tmp_path, f"LoadState=loaded\\nFragmentPath={unit}\\nDropInPaths=\\n", is_active="exit 1")
    _tool(tools, "loginctl", "echo yes\n")
    _install_here(monkeypatch, home, tools)
    config, _host = _fleet()

    assert lifecycle.install_systemd(config) is None
    output = capsys.readouterr().out
    assert f"worker: UNKNOWN ({MANAGER_VIEW_UNKNOWN_DETAIL})" in output
    assert "the unit was restarted, so its Worker may run" in output
    assert "systemd unit FAILED" not in output and "lingering" not in output
    assert "restart" in calls.read_text().split()


@pytest.mark.parametrize(("printed", "status"), [
    (LOOKUP_UNKNOWN, 75), (FOREIGN_ACCOUNT_LOOP, 1), (MANAGER_VIEW_UNKNOWN, 75), ("REFUSED_FOREIGN_UNIT", 1),
    ("REFUSED_FOREIGN_FRAGMENT /elsewhere/dgxm-worker.service", 1),
    ("REFUSED_FOREIGN_DROPIN /etc/systemd/user/service.d/x.conf", 1),
])
def test_an_install_refused_after_the_copy_never_says_nothing_changed(monkeypatch, capsys, printed, status):
    """The package is replaced before the locked script runs, so its refusal names that change."""
    answers = iter((subprocess.CompletedProcess([], 0, "UNIT_ABSENT\n", ""),
                    subprocess.CompletedProcess([], status, printed + "\n", "")))
    monkeypatch.setattr(lifecycle, "_is_local", lambda _host: False)
    monkeypatch.setattr(lifecycle, "sync_package", lambda *_a: True)
    monkeypatch.setattr(lifecycle, "run_on_host", lambda *_a, **_k: next(answers))
    config, _host = _fleet()

    assert lifecycle.install_systemd(config) is (None if status == 75 else False)
    output = capsys.readouterr().out
    assert ("worker: UNKNOWN (" in output) is (status == 75)
    assert "nothing was changed" not in output.lower() and "no source," not in output
    assert "The package there was updated; no unit was changed and no Worker was stopped or started" in output


@pytest.mark.parametrize(("status", "line"), [
    (1, "The package there is up to date; no unit was changed and no Worker was stopped or started; after the fix, "),
    (255, "The package there is up to date. It may still finish there, so its Worker may run or be stopped; "),
    (None, "The package there is up to date. It may still finish there, so its Worker may run or be stopped; "),
])
def test_an_install_on_the_commands_own_host_never_says_a_package_was_copied(monkeypatch, capsys, status, line):
    """Through the real sync step, which copies nothing there: that Worker runs the package the command runs from."""
    asked = []

    def run_on_host(_config, _host, _script, timeout=30):
        asked.append(timeout)
        if len(asked) == 1:
            return subprocess.CompletedProcess([], 0, "UNIT_ABSENT\n", "")
        if len(asked) == 2:
            return subprocess.CompletedProcess([], 0, "PLAIN\n", "")
        if status is None:
            raise subprocess.TimeoutExpired(["bash"], timeout)
        return subprocess.CompletedProcess([], status, "REFUSED_FOREIGN_UNIT\n" if status == 1 else "", "")

    monkeypatch.setattr(lifecycle, "_is_local", lambda _host: True)
    monkeypatch.setattr(lifecycle, "run_on_host", run_on_host)
    config, _host = _fleet()

    assert lifecycle.install_systemd(config) is (False if status == 1 else None)
    output = capsys.readouterr().out
    assert len(asked) == 3
    assert f"    {line}" in output and "was updated" not in output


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

    assert lifecycle.install_systemd(config) is None
    output = capsys.readouterr().out
    assert f"UNKNOWN ({MANAGER_VIEW_UNKNOWN_DETAIL})" in output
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


_SPACED = "before\nsocket:[98765]\nafter"


@pytest.mark.parametrize(("links", "fault", "status"), [
    ({"3": "socket:[98765]"}, "", 0),
    ({"3": "/spool/socket:[98765]/file"}, "", 1),
    ({"3": "/spool/" + _SPACED}, "", 1),
    ({"3": "/spool/" + _SPACED, "4": "/dev/null"}, "one-read", 1),
    ({"3": "/dev/null", "4": "socket:[98765]"}, "one-read", 0),
    ({"3": "/dev/null", "4": "socket:[98765]"}, "always", 2),
    ({"3": "socket:[98765]"}, "stat", 2),
], ids=["owned", "a-path-holding-the-text", "a-name-with-that-line", "that-name-in-the-second-read",
        "found-in-the-second-read", "an-unreadable-descriptor", "an-unreadable-loop"])
def test_only_a_loops_own_socket_owns_the_listener_and_an_unread_one_is_unknown(tmp_path, links, fault, status):
    """0 owned, 1 not owned, 2 unknown. A file's name can hold any text, a line break included."""
    if fault == "stat" and os.geteuid() == 0:
        pytest.skip("root reads a file whatever its mode")
    from dgx_monarch.cli.lifecycle_host import owned_listener_probe_shell

    proc = tmp_path / "proc"
    (proc / "net").mkdir(parents=True)
    (proc / "net/tcp").write_text(
        "  sl  local_address rem_address st tx_queue rx_queue tr tm->when retrnsmt uid timeout inode\n"
        "   0: 0A0200C0:67E8 00000000:0000 0A 00000000:00000000 00:00000000 00000000 1000 0 98765\n", encoding="ascii")
    loop = proc / "300"
    (loop / "fd").mkdir(parents=True)
    (loop / "stat").write_text("300 (python) S " + " ".join(["0"] * 18 + ["555"]), encoding="ascii")
    for number, target in links.items():
        (loop / "fd" / number).symlink_to(target)
    tools = tmp_path / "bin"
    _tool(tools, "pgrep", "echo 300\n")
    if fault in ("one-read", "always"):
        # Descriptor 4 fails in the read of all of them at once; "always" fails it alone too.
        _tool(tools, "readlink", f'case "$*" in */fd/*/fd/*) ;; *) [ {fault} = always ] || exec /usr/bin/readlink "$@";;\n'
              'esac\nleft=$#; status=0\nwhile [ "$left" -gt 0 ]; do\n  arg=$1; shift; left=$((left-1))\n'
              '  case "$arg" in */fd/4) status=1;; *) set -- "$@" "$arg";; esac\ndone\n'
              '/usr/bin/readlink "$@" 2>/dev/null || status=1\nexit "$status"\n')
    if fault == "stat":
        (loop / "stat").chmod(0)
    host = HostConfig("worker", "tcp://192.0.2.10:26600")
    result = subprocess.run(
        ["bash", "-s"], input=owned_listener_probe_shell(host, "pattern", proc_root=str(proc))
        + "\ndgxm_owned_listener_ready; echo STATUS=$?\n", capture_output=True, text=True,
        env={"HOME": str(tmp_path), "PATH": f"{tools}:/usr/bin:/bin"})
    (loop / "stat").chmod(0o600)

    assert result.stdout.splitlines()[-1:] == [f"STATUS={status}"], result.stderr


def _library(monkeypatch, tmp_path: Path, source: str) -> dict:
    monkeypatch.setenv("HOME", str(_private_home(tmp_path)))
    api: dict = {}
    exec(compile(source, "<dgxm-generation>", "exec", dont_inherit=True), api)  # noqa: S102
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
        source += _function_source(program, "table_rows")
        api: dict = {"address": address, "data": {"address": address}}
        exec(compile("import ipaddress,os,pathlib\n" + source, "<probe>", "exec", dont_inherit=True), api)  # noqa: S102
        api["os"] = _OneClosedDescriptor(str(other))
        assert api[call](os.getpid()) is True
    finally:
        os.close(other)
        server.close()


class _Systemd:
    """``subprocess`` for the helper: a unit whose stop leaves it in one state, and pkill."""

    DEVNULL = subprocess.DEVNULL
    TimeoutExpired = subprocess.TimeoutExpired

    def __init__(self, after_stop: str, fragment: str | None = None) -> None:
        self.state = "active"
        self.after_stop = after_stop
        self.fragment = fragment or str(Path.home() / ".config/systemd/user/dgxm-worker.service")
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
            known = {"ActiveState": self.state, "SubState": sub, "MainPID": "0", "Job": "",
                     "FragmentPath": self.fragment}
            stdout = "".join(f"{key}={value}\n" for key, value in known.items() if f"--property={key}" in argv)
        return subprocess.CompletedProcess(argv, 1 if argv[0] == "pkill" else 0, stdout, "")


class _Clock:
    """``time`` for the helper: a sleep moves the clock and takes no time."""

    def __init__(self) -> None:
        self.now = 0.0

    def monotonic(self) -> float:
        return self.now

    def time_ns(self) -> int:
        return int(self.now * 1e9)

    def sleep(self, seconds: float) -> None:
        self.now += seconds


@pytest.mark.parametrize("after_stop", ["failed", "inactive"])
def test_a_failed_start_is_settled_whether_its_stop_leaves_the_unit_failed_or_inactive(
    monkeypatch, tmp_path, capsys, after_stop,
):
    """Both answers systemd can give after a stop settle the start; only failed needs clearing."""
    api = _library(monkeypatch, tmp_path, _OPERATIONS_LIBRARY)
    systemd = _Systemd(after_stop)
    api["subprocess"] = systemd
    api["time"] = _Clock()
    pattern = "dgxm-test-no-such-loop-" + os.urandom(8).hex()

    assert api["quiesce"]("systemd", pattern, "dgxm-worker.service", "-") is True
    resets = [call for call in systemd.calls if call[:3] == ["systemctl", "--user", "reset-failed"]]
    assert len(resets) == (1 if after_stop == "failed" else 0)
    assert ("CLEARED_FAILED_UNIT" in capsys.readouterr().out) is (after_stop == "failed")
    kill = next(call for call in systemd.calls if call[0] == "pkill")
    assert kill[:3] == ["pkill", "-u", str(os.geteuid())]


@pytest.mark.parametrize("fragment", ["/elsewhere/dgxm-worker.service", "no-answer"])
def test_a_failed_start_stops_nothing_when_the_manager_now_runs_another_unit_file(monkeypatch, tmp_path, fragment):
    """The name can point at another file by the time the start failed: its Worker is not this start's."""
    api = _library(monkeypatch, tmp_path, _OPERATIONS_LIBRARY)
    marker = tmp_path / "home/.local/state/dgx-monarch/worker-generation"
    marker.write_text("prior-authority\n", encoding="ascii")
    systemd = _Systemd("inactive", fragment)
    if fragment == "no-answer":
        answer = systemd.run
        monkeypatch.setattr(systemd, "run", lambda argv, **kwargs: (
            systemd.calls.append(list(argv)) or subprocess.CompletedProcess(argv, 1, "", "")
            if "--property=FragmentPath" in argv else answer(argv, **kwargs)))
    api["subprocess"] = systemd
    api["time"] = _Clock()

    assert api["quiesce"]("systemd", "dgxm-test-no-such-loop", "dgxm-worker.service", GENERATION) is False
    assert not [call for call in systemd.calls if call[0] == "pkill" or call[:3] == ["systemctl", "--user", "stop"]]
    assert marker.read_text(encoding="ascii") == "prior-authority\n"


def test_the_frozen_helper_still_reads_a_failed_unit_as_unsettled(monkeypatch, tmp_path):
    """What the fix changes: the unit's own helper never cleared a failed state."""
    api = _library(monkeypatch, tmp_path, _GENERATION_LIBRARY)
    api["subprocess"] = _Systemd("failed")
    api["time"] = type("Clock", (), {"sleep": staticmethod(lambda _s: None)})

    assert api["quiesce"]("systemd", "dgxm-test-no-such-loop", "dgxm-worker.service", "-") is False


@pytest.mark.parametrize("mode", ["systemd", "nohup"])
@pytest.mark.parametrize(("ends_after_s", "settled"), [(0.0, True), (2.0, True), (9.0, True), (None, False)])
def test_the_cleanup_of_a_failed_start_gives_the_loop_the_time_a_stop_gives_it(
    monkeypatch, tmp_path, mode, ends_after_s, settled,
):
    """A loop that takes a moment to end is a plain failure; one that stays leaves the start unknown."""
    from dgx_monarch.cli.loop_lookup import LOOP_STOP_WAIT_S

    api = _library(monkeypatch, tmp_path, _OPERATIONS_LIBRARY)
    systemd, clock = _Systemd("inactive"), _Clock()
    api["subprocess"], api["time"] = systemd, clock
    api["matching"] = lambda _pattern: [] if ends_after_s is not None and clock.now >= ends_after_s else ["300"]
    marker = tmp_path / "home/.local/state/dgx-monarch/worker-generation"

    assert api["quiesce"](mode, "pattern", "dgxm-worker.service", GENERATION) is settled
    # Only a settled start is recorded as one that left no Worker.
    assert marker.exists() is settled
    assert len([call for call in systemd.calls if call[0] == "pkill"]) == 1
    assert (ends_after_s or 0) <= clock.now <= LOOP_STOP_WAIT_S + 1


def test_a_failed_starts_lookup_that_fails_is_never_read_as_no_loop(monkeypatch, tmp_path):
    api = _library(monkeypatch, tmp_path, _OPERATIONS_LIBRARY)
    api["subprocess"], api["time"] = _Systemd("inactive"), _Clock()
    looks = iter([["300"], None])
    api["matching"] = lambda _pattern: next(looks)

    assert api["quiesce"]("nohup", "pattern", "dgxm-worker.service", "-") is False


def test_the_cleanup_of_a_failed_start_gives_the_unit_its_own_stop_time(monkeypatch, tmp_path):
    """systemd ends a stop at the unit's stop timeout; cut short before that, the stop reads as unknown."""
    from dgx_monarch.cli.lifecycle_scripts import UNIT_STOP_TIMEOUT_S

    api = _library(monkeypatch, tmp_path, _OPERATIONS_LIBRARY)
    systemd = _Systemd("failed")
    answer = systemd.run

    def run(argv, **kwargs):
        if argv[:3] == ["systemctl", "--user", "stop"] and kwargs["timeout"] <= UNIT_STOP_TIMEOUT_S:
            raise subprocess.TimeoutExpired(argv, kwargs["timeout"])
        return answer(argv, **kwargs)

    monkeypatch.setattr(systemd, "run", run)
    api["subprocess"], api["time"] = systemd, _Clock()

    assert api["quiesce"]("systemd", "dgxm-test-no-such-loop", "dgxm-worker.service", "-") is True


@pytest.mark.parametrize(("source", "found"), [(_OPERATIONS_LIBRARY, []), (_GENERATION_LIBRARY, None)],
                         ids=["operations", "frozen"])
def test_a_process_that_ends_while_the_lookup_reads_it_is_gone(monkeypatch, tmp_path, source, found):
    """The kernel answers "no such process" for one that ended between the open and the read, as a stopped loop's do."""
    api = _library(monkeypatch, tmp_path, source)
    real = Path.read_bytes

    def read_bytes(path):
        if path == Path(f"/proc/{os.getpid()}/cmdline"):
            raise ProcessLookupError(3, "No such process")
        return real(path)

    monkeypatch.setattr(Path, "read_bytes", read_bytes)
    assert api["matching"]("dgxm-test-no-such-loop-" + os.urandom(8).hex()) == found
