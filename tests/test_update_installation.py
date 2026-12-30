"""Exact installation migration and recovery without live systemd operations."""
from __future__ import annotations

import ast
import base64
import ctypes
import errno
import hashlib
import io
import json
import mmap
import os
import pwd
import re
import shutil
import stat
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from dgx_monarch.cli import update_installation as install
from dgx_monarch.cli import update_installation_remote as remote
from dgx_monarch.cli import update_retire_remote as retire_remote
from dgx_monarch.cli.lifecycle_systemd import hardened_worker_unit, systemd_worker_unit
from dgx_monarch.cli.update_retirement import _read as _retirement_read
from dgx_monarch.config import ClusterConfig, HostConfig

TOKEN = "u-111111111111-2222222222222222"  # noqa: S105
proof = getattr(retire_remote, "proof", retire_remote)  # what proves a process that refuses inspection


def _no_agent_program():
    raise FileNotFoundError(2, "no ssh-agent here")


@pytest.fixture
def layout(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir(mode=0o700)
    monkeypatch.setattr(Path, "home", lambda: home)
    base = home / ".local/share/dgx-monarch"
    unit = home / ".config/systemd/user/dgxm-worker.service"
    unit.parent.mkdir(parents=True)
    (base / "releases" / TOKEN / "site" / "dgx_monarch").mkdir(parents=True)
    unit.write_bytes(b"original unit\n")
    unit.chmod(0o600)
    external = home / "checkout/src"
    external.mkdir(parents=True)
    (external / "do-not-delete").write_text("original")
    live = base / "src"
    live.symlink_to(external)
    monkeypatch.setattr(remote, "unit_state", lambda _, **_kwargs: {"MainPID": "0", "ActiveState": "inactive", "SubState": "dead", "Job": ""})
    monkeypatch.setattr(remote, "reload", lambda: None)
    # Retirement scans processes; it sees none but those a test starts (see _seen).
    (tmp_path / "proc").mkdir()
    monkeypatch.setattr(retire_remote, "RETIRE_PROC", tmp_path / "proc")
    _shown(1, parent=0, start=1)  # process 1, which only a host that hides processes does not show
    # Nor does it ask this machine's system manager or look at its ssh-agent: neither proves
    # anything unless a test answers for it (see _system and _agent).
    monkeypatch.setattr(proof, "system_unit", lambda _name: {}, raising=False)
    monkeypatch.setattr(proof, "agent_program", _no_agent_program, raising=False)
    monkeypatch.setattr(retire_remote, "SETTLE_S", 0, raising=False)
    snapshot = {"unit": base64.b64encode(unit.read_bytes()).decode(), "live": remote.link_state(live)}
    request = {"operation": "activate", "token": TOKEN, "prior": snapshot, "unit": base64.b64encode(b"new unit\n").decode()}
    return base, unit, external, live, request


def test_external_source_restored_without_modifying_target(layout, capsys):
    base, unit, external, live, request = layout
    remote.main(request)
    assert capsys.readouterr().out.strip() == "ACTIVATED"
    assert unit.read_bytes() == b"new unit\n"
    assert live.resolve() == base / "releases" / TOKEN / "site"
    remote.main({**request, "operation": "compensate"})
    assert capsys.readouterr().out.strip() == "COMPENSATED"
    assert unit.read_bytes() == b"original unit\n"
    assert live.resolve() == external
    assert (external / "do-not-delete").read_text() == "original"


def test_directory_source_restored_after_partial_activation(layout, monkeypatch, capsys):
    base, unit, _, live, request = layout
    live.unlink()
    live.mkdir()
    (live / "prior").write_text("prior")
    request["prior"]["live"] = remote.link_state(live)
    original = remote.durable
    monkeypatch.setattr(remote, "durable", lambda path, data: (_ for _ in ()).throw(OSError("full")) if path == unit else original(path, data))
    remote.main(request)
    assert capsys.readouterr().out.strip() == "ACTIVATION_PROBE_PRIOR"
    assert (base / "backups" / TOKEN / "src/prior").read_text() == "prior"
    monkeypatch.setattr(remote, "durable", original)
    remote.main({**request, "operation": "compensate"})
    assert not live.is_symlink()
    assert (live / "prior").read_text() == "prior"


def test_directory_switch_durably_journals_before_moving_live_tree(layout, monkeypatch, capsys):
    """The record that compensation reads exists before the live source moves."""
    import os

    base, _, _, live, request = layout
    live.unlink()
    live.mkdir()
    request["prior"]["live"] = remote.link_state(live)
    record = base / "transactions" / TOKEN / "installation.json"
    real_rename = os.rename
    seen = []

    def rename(source, destination):
        if Path(source) == live:
            seen.append(record.is_file() and remote.read(record) != b"")
        return real_rename(source, destination)

    monkeypatch.setattr(remote.os, "rename", rename)
    remote.main(request)
    assert capsys.readouterr().out.strip() == "ACTIVATED"
    assert seen == [True]


def test_active_worker_prevents_any_migration(layout, monkeypatch):
    base, unit, external, live, request = layout
    monkeypatch.setattr(remote, "unit_state", lambda _, **_kwargs: {"MainPID": "123", "ActiveState": "active", "SubState": "running", "Job": ""})
    with pytest.raises(ValueError, match="stop"):
        remote.main(request)
    assert live.resolve() == external and unit.read_bytes() == b"original unit\n"
    assert not (base / "transactions").exists()


def test_changed_unit_is_not_overwritten(layout, capsys):
    base, unit, external, live, request = layout
    unit.write_bytes(b"user changed unit")
    remote.main(request)
    assert capsys.readouterr().out.strip() == "ACTIVATION_PROBE_UNKNOWN"
    assert live.resolve() == external and unit.read_bytes() == b"user changed unit"
    assert not (base / "transactions").exists()


def test_recovery_refuses_unknown_unit(layout):
    _, unit, _, _, request = layout
    remote.main(request)
    unit.write_bytes(b"unknown change")
    with pytest.raises(ValueError, match="outside transaction"):
        remote.main({**request, "operation": "compensate"})
    assert unit.read_bytes() == b"unknown change"


def test_finalize_retains_external_source_and_recovery_journal(layout):
    base, unit, external, _, request = layout
    remote.main(request)
    remote.main({**request, "operation": "finalize"})
    assert unit.read_bytes() == b"new unit\n"
    assert (external / "do-not-delete").exists()
    assert (base / "transactions" / TOKEN / "installation.json").is_file()


def test_reservation_refuses_symlink_parent(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setattr(Path, "home", lambda: home)
    base = home / ".local/share/dgx-monarch"
    base.mkdir(parents=True)
    outside = tmp_path / "outside"
    outside.mkdir()
    (base / "releases").symlink_to(outside)
    with pytest.raises(ValueError, match="ownership"):
        remote.main({"operation": "reserve", "token": TOKEN, "reservation": "a" * 32})
    assert not list(outside.iterdir())


def test_hardened_unit_recognition_requires_every_byte(monkeypatch):
    host = HostConfig(name="localhost", address="tcp://127.0.0.1:26600")
    config = ClusterConfig(hosts=[host], python_bin="~/venv/bin/python")
    monkeypatch.setattr(install.lifecycle, "_is_local", lambda _: True)
    snapshot = {"site": "/home/user/repo/src", "site_packages": "/home/user/venv/lib/python3.12/site-packages", "home": "/home/user", "user": "user", "live": {"kind": "absent", "target": ""}}
    unit = hardened_worker_unit(config, host, source=snapshot["site"], site_packages=snapshot["site_packages"], home=snapshot["home"], user=snapshot["user"])
    def set_unit(text):
        snapshot.update(unit=base64.b64encode(text.encode()).decode(), sha256=hashlib.sha256(text.encode()).hexdigest())
    set_unit(unit)
    assert install.recognized_unit(config, host, snapshot)
    set_unit(unit.replace("RestartSec=3", "RestartSec=8"))
    assert not install.recognized_unit(config, host, snapshot)
    set_unit("# dgxm-managed-unit-v1\n" + unit)
    assert not install.recognized_unit(config, host, snapshot)
    snapshot["site"] = "/home/user/.local/share/dgx-monarch/src"
    snapshot["live"] = {"kind": "symlink", "target": f"/home/user/.local/share/dgx-monarch/releases/{TOKEN}/site"}
    set_unit(systemd_worker_unit(config, host, managed_source=True, update_token=TOKEN, site_packages=snapshot["site_packages"]))
    assert install.recognized_unit(config, host, snapshot)


def test_cleanup_refuses_live_release_and_preserves_recovery(layout):
    base, _, external, _, request = layout
    remote.main(request)
    with pytest.raises(ValueError, match="active"):
        remote.main({"operation": "cleanup", "token": TOKEN})
    remote.main({**request, "operation": "compensate"})
    remote.main({"operation": "cleanup", "token": TOKEN})
    assert (base / "transactions" / TOKEN / "installation.json").exists()
    assert (external / "do-not-delete").exists()


def test_cleanup_sees_the_live_release_below_a_linked_folder(tmp_path, monkeypatch):
    """/home may be a link: the live release is still the live release, and its files stay."""
    (tmp_path / "disk/user").mkdir(parents=True)
    (tmp_path / "home").symlink_to(tmp_path / "disk")
    home = tmp_path / "home/user"
    monkeypatch.setattr(Path, "home", lambda: home)
    base = home / ".local/share/dgx-monarch"
    root = base / "releases" / TOKEN
    (root / "site").mkdir(parents=True)
    (root / ".reservation").write_text("a" * 32)
    (base / "src").symlink_to(root / "site")
    with pytest.raises(ValueError, match="still active"):
        remote.main({"operation": "cleanup", "token": TOKEN, "reservation": "a" * 32})
    assert (root / "site").is_dir()


@pytest.mark.parametrize("left", ["link", "file"])
def test_a_link_a_stopped_switch_left_behind_never_blocks_a_later_one(layout, capsys, left):
    """A host that lost power between making the link and moving it into place takes the next update."""
    base, _unit, external, live, request = layout
    stale = base / ".src-update-next"  # the one name every switch used through 1.4.0
    if left == "link":
        stale.symlink_to(base / "releases/u-000000000000-0000000000000000/site")
    else:
        stale.write_text("")
    remote.main(request)
    assert capsys.readouterr().out.strip() == "ACTIVATED"
    assert live.resolve() == base / "releases" / TOKEN / "site"
    remote.main({**request, "operation": "compensate"})
    assert capsys.readouterr().out.strip() == "COMPENSATED"
    assert live.resolve() == external


def test_a_switch_that_fails_leaves_the_old_link_and_no_other(layout, monkeypatch, capsys):
    base, _unit, external, live, request = layout
    real = os.replace

    def refuses_the_link(source, destination):
        if Path(destination) == live:
            raise OSError(errno.EIO, "input/output error")
        return real(source, destination)

    monkeypatch.setattr(remote.os, "replace", refuses_the_link)
    remote.main(request)
    assert capsys.readouterr().out.strip() == "ACTIVATION_PROBE_PRIOR"
    assert live.resolve() == external
    assert [path.name for path in base.iterdir() if path.is_symlink()] == ["src"]


@pytest.mark.parametrize(("fenced", "attempted"), [(False, True), (True, True), (False, False), (True, False)])
def test_legacy_rollback_start_records_real_generation_identity(layout, monkeypatch, tmp_path, fenced, attempted):
    """A started prior Worker is confirmed on every host, one the update never reached included.

    A reached host keeps the start in its journal; an unreached host has no
    journal, and the restore confirms it without making one.
    """
    import os
    import socket
    import subprocess
    import sys
    import time

    from dgx_monarch.cli.lifecycle_generation import _OPERATIONS_LIBRARY, generation_prestart_argv
    from dgx_monarch.cli.update_installation_start import start_restored
    from dgx_monarch.cli.worker_health import _proc_listener_target

    base, unit, _, _, request = layout
    old = b"original unit\n"
    if fenced:
        old += b"ExecStartPre=canonical generation invalidator\n"
        unit.write_bytes(old)
        request["prior"]["unit"] = base64.b64encode(old).decode()
    if attempted:
        remote.main(request)
        remote.main({**request, "operation": "compensate"})
    home = Path.home()
    for path in (home / ".local", home / ".local/state", home / ".local/state/dgx-monarch"):
        path.mkdir(exist_ok=True)
        path.chmod(0o700)
    generation = {}
    exec(compile(_OPERATIONS_LIBRARY, "<operations>", "exec", dont_inherit=True), generation)  # noqa: S102
    socket_reservation = socket.socket()
    socket_reservation.bind(("127.0.0.1", 0))
    port = socket_reservation.getsockname()[1]
    socket_reservation.close()
    address = f"tcp://127.0.0.1:{port}"
    proc_table, endpoint = _proc_listener_target(address)
    ready = tmp_path / "ready"
    pattern = "dgxm-test-owned-prior-" + str(port)
    process = None

    real_run = subprocess.run

    def start_unit(argv, **_kwargs):
        nonlocal process
        assert argv == ["systemctl", "--user", "start", unit.name]
        if fenced:
            prestart = real_run(generation_prestart_argv(), env={**os.environ, "HOME": str(home)}, capture_output=True, text=True)
            assert prestart.returncode == 0, prestart.stdout
        process = subprocess.Popen([sys.executable, "-c", "import socket,time,pathlib,sys;s=socket.socket();s.bind(('127.0.0.1',int(sys.argv[1])));s.listen();pathlib.Path(sys.argv[2]).touch();time.sleep(20)", str(port), str(ready), pattern])
        deadline = time.monotonic() + 5
        while not ready.exists() and time.monotonic() < deadline:
            time.sleep(.02)
        return subprocess.CompletedProcess(argv, 0)

    monkeypatch.setattr(subprocess, "run", start_unit)

    def running_snapshot(*_args):
        assert process is not None
        return {**request["prior"], "pid": str(process.pid), "birth": generation["birth"](str(process.pid))}

    api = {"read": remote.read, "stopped": remote.stopped, "link_state": remote.link_state, "durable": remote.durable, "snapshot": running_snapshot}
    start_request = {"token": TOKEN, "prior": request["prior"], "python_bin": sys.executable, "address": address, "generation": TOKEN, "pattern": pattern, "proc_table": proc_table, "endpoint": endpoint, "attempted": attempted}
    try:
        start_restored(start_request, api, generation)
        assert process is not None
        assert generation["marker_identity"](TOKEN) == (str(process.pid), generation["birth"](str(process.pid)))
        if attempted:
            assert (base / "transactions" / TOKEN / "prior-start.json").exists()
        else:
            assert not (base / "transactions").exists()
        assert unit.read_bytes() == old
    finally:
        if process is not None:
            process.terminate()
            process.wait(timeout=5)
        if generation["fencefd"] >= 0:
            os.close(generation["fencefd"])


def _start_attempt(request, monkeypatch, *, attempted):
    """Run the prior start until its service command, which is refused here."""
    import subprocess

    from dgx_monarch.cli.update_installation_start import start_restored

    calls = []
    def refuse(argv, **_kwargs):
        calls.append(argv)
        return subprocess.CompletedProcess(argv, 1)
    monkeypatch.setattr(subprocess, "run", refuse)
    api = {"read": remote.read, "stopped": remote.stopped, "link_state": remote.link_state, "durable": remote.durable}
    generation = {"matching": lambda _pattern: [], "remove_marker": lambda: True, "fencefd": -1}
    start_request = {"token": TOKEN, "prior": request["prior"], "pattern": "unused", "attempted": attempted}
    with pytest.raises((ValueError, OSError)) as raised:
        start_restored(start_request, api, generation)
    return calls, raised.value


def test_a_host_the_transaction_never_reached_starts_its_prior_installation(layout, monkeypatch):
    base, unit, _, _, request = layout
    calls, error = _start_attempt(request, monkeypatch, attempted=False)
    assert calls == [["systemctl", "--user", "start", unit.name]]
    assert "did not complete" in str(error)
    assert not (base / "transactions").exists()


def test_a_host_the_transaction_reached_needs_its_compensation_to_start(layout, monkeypatch):
    _, _, _, _, request = layout
    calls, _error = _start_attempt(request, monkeypatch, attempted=True)
    assert calls == []
    remote.main(request)
    calls, error = _start_attempt(request, monkeypatch, attempted=False)
    assert calls == [] and "reached" in str(error)


def _restore_after(layout, monkeypatch, first_error):
    """Run the prior start; the first read of the started Worker raises ``first_error``, the second agrees."""
    from dgx_monarch.cli.update_installation_start import start_restored

    _, _, _, _, request = layout
    identity = ("4242", "777")
    reads = []

    def snapshot(*_args):
        reads.append(1)
        if len(reads) == 1:
            raise first_error
        return {**request["prior"], "pid": identity[0], "birth": identity[1]}

    monkeypatch.setattr(subprocess, "run", lambda argv, **_kwargs: subprocess.CompletedProcess(argv, 0))
    api = {**vars(remote), "snapshot": snapshot}
    generation = {"matching": lambda _pattern: [], "remove_marker": lambda: True, "fencefd": -1,
                  "active_identity": lambda *_args: identity, "write_marker": lambda *_args: True}
    start_restored({"token": TOKEN, "prior": request["prior"], "pattern": "unused", "attempted": False,
                    "python_bin": "python3", "address": "tcp://192.0.2.10:26600", "proc_table": "", "endpoint": "",
                    "generation": TOKEN}, api, generation)
    return len(reads)


def test_a_restore_never_waits_out_a_read_that_contradicts_the_installation(layout, monkeypatch, capsys):
    """Another unit file or a drop-in is a changed installation: a later agreeing read does not undo it."""
    with pytest.raises(ValueError, match="unit overrides"):
        _restore_after(layout, monkeypatch, ValueError("unit overrides or stale manager state"))
    assert "STARTED_PRIOR" not in capsys.readouterr().out


@pytest.mark.parametrize("error", ["not-ready", "gone"])
def test_a_restore_reads_a_worker_that_is_not_up_yet_again(layout, monkeypatch, capsys, error):
    waits = remote.NotReady("Worker must be observed running before update") if error == "not-ready" else (
        FileNotFoundError("/proc/4242/cmdline"))
    assert _restore_after(layout, monkeypatch, waits) == 2
    assert "STARTED_PRIOR" in capsys.readouterr().out


@pytest.mark.parametrize(("answer", "ready_later"), [
    ("FragmentPath={unit}\nDropInPaths=\nMainPID=0\nActiveState=activating\nSubState=start\nJob=7\n"
     "NeedDaemonReload=no\nControlGroup=\n", True),
    (None, True),
    ("FragmentPath=/elsewhere/dgxm-worker.service\nDropInPaths=\nMainPID=9\nActiveState=active\nSubState=running\n"
     "Job=\nNeedDaemonReload=no\nControlGroup=/user.slice/x\n", False),
    ("FragmentPath={unit}\nDropInPaths=/etc/systemd/user/service.d/x.conf\nMainPID=9\nActiveState=active\n"
     "SubState=running\nJob=\nNeedDaemonReload=no\nControlGroup=/user.slice/x\n", False),
    ("FragmentPath={unit}\nDropInPaths=\nMainPID=9\nActiveState=active\nSubState=running\nJob=\n"
     "NeedDaemonReload=yes\nControlGroup=/user.slice/x\n", False),
], ids=["starting", "no-answer", "another-file", "drop-in", "stale-manager"])
def test_only_a_worker_that_is_not_up_yet_is_worth_another_read(tmp_path, monkeypatch, answer, ready_later):
    unit = tmp_path / "systemd/user/dgxm-worker.service"
    unit.parent.mkdir(parents=True)
    for folder in (tmp_path, tmp_path / "systemd", unit.parent):
        folder.chmod(0o700)
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path / "run"))
    monkeypatch.setattr(subprocess, "run", lambda argv, **_kwargs: subprocess.CompletedProcess(
        argv, 1 if answer is None else 0, (answer or "").format(unit=unit), ""))

    with pytest.raises(ValueError) as raised:
        remote.snapshot(unit, tmp_path / "src", "python3", "tcp://192.0.2.10:26600")
    assert isinstance(raised.value, remote.NotReady) is ready_later


def test_a_failed_unit_write_leaves_nothing_that_blocks_the_rollback(layout, monkeypatch, capsys):
    import os

    _, unit, external, live, request = layout
    real_fsync = os.fsync
    failures = []

    def full_disk_once(fd):
        if not failures and os.readlink(f"/proc/self/fd/{fd}").startswith(str(unit.parent) + "/"):
            failures.append(fd)
            raise OSError(28, "No space left on device")
        return real_fsync(fd)

    monkeypatch.setattr(remote.os, "fsync", full_disk_once)
    remote.main(request)
    assert capsys.readouterr().out.strip() == "ACTIVATION_PROBE_PRIOR"
    assert failures and sorted(path.name for path in unit.parent.iterdir()) == [unit.name]
    remote.main({**request, "operation": "compensate"})
    assert capsys.readouterr().out.strip() == "COMPENSATED"
    assert unit.read_bytes() == b"original unit\n" and live.resolve() == external
    assert sorted(path.name for path in unit.parent.iterdir()) == [unit.name]
    # A later update writes the same unit again.
    remote.durable(unit, b"next unit\n")
    assert unit.read_bytes() == b"next unit\n"


def test_settle_reads_a_completed_activation_as_switched(layout, capsys):
    base, unit, _, live, request = layout
    remote.main(request)
    assert capsys.readouterr().out.strip() == "ACTIVATED"
    remote.main({**request, "operation": "settle"})
    assert capsys.readouterr().out.strip() == "ACTIVATED"
    assert unit.read_bytes() == b"new unit\n" and live.resolve() == base / "releases" / TOKEN / "site"


def test_a_temporary_left_by_an_earlier_release_is_not_in_the_way(layout, capsys):
    """Earlier releases wrote through a fixed ``.next`` name and could leave it behind."""
    _, unit, external, live, request = layout
    leftover = unit.with_name(unit.name + ".next")
    leftover.write_bytes(b"left by an earlier release\n")
    remote.main(request)
    assert capsys.readouterr().out.strip() == "ACTIVATED"
    remote.main({**request, "operation": "compensate"})
    assert capsys.readouterr().out.strip() == "COMPENSATED"
    assert unit.read_bytes() == b"original unit\n" and live.resolve() == external


def test_settle_finishes_the_reload_a_completed_switch_never_ran(layout, monkeypatch, capsys):
    """A switch cut off after its file changes leaves the manager stale; the readback reloads it."""
    _, _, _, _, request = layout
    remote.main(request)
    assert capsys.readouterr().out.strip() == "ACTIVATED"
    stale = True

    def state(_unit, *, allow_stale=False):
        if stale and not allow_stale:
            raise ValueError("unit overrides or stale manager state")
        return {"MainPID": "0", "ActiveState": "inactive", "SubState": "dead", "Job": ""}

    def reload():
        nonlocal stale
        stale = False

    monkeypatch.setattr(remote, "unit_state", state)
    monkeypatch.setattr(remote, "reload", reload)
    remote.main({**request, "operation": "settle"})
    assert capsys.readouterr().out.strip() == "ACTIVATED"
    assert not stale


def test_settle_reads_a_failed_activation_as_restorable(layout, monkeypatch, capsys):
    _, unit, _, _, request = layout
    original = remote.durable
    monkeypatch.setattr(remote, "durable", lambda path, data, mode=0o600: (_ for _ in ()).throw(OSError("full")) if path == unit else original(path, data, mode))
    remote.main(request)
    assert capsys.readouterr().out.strip() == "ACTIVATION_PROBE_PRIOR"
    monkeypatch.setattr(remote, "durable", original)
    remote.main({**request, "operation": "settle"})
    assert capsys.readouterr().out.strip() == "ACTIVATION_PROBE_PRIOR"


def test_settle_cancels_an_activation_that_never_began(layout, monkeypatch, capsys):
    _, unit, external, live, request = layout
    remote.main({**request, "operation": "settle"})
    assert capsys.readouterr().out.strip() == "ACTIVATION_PROBE_PRIOR"
    # A copy of the activation still queued on the lock finds the mark and changes nothing.
    with pytest.raises(ValueError, match="cancelled"):
        remote.main(request)
    assert unit.read_bytes() == b"original unit\n" and live.resolve() == external
    remote.main({**request, "operation": "compensate"})
    assert capsys.readouterr().out.strip() == "COMPENSATED"
    calls, error = _start_attempt(request, monkeypatch, attempted=True)
    assert calls == [["systemctl", "--user", "start", unit.name]] and "did not complete" in str(error)
    remote.main({"operation": "cleanup", "token": TOKEN})
    assert capsys.readouterr().out.strip() == "CLEANED"


def test_settle_reads_an_unexpected_state_as_unknown(layout, capsys):
    _, unit, _, _, request = layout
    unit.write_bytes(b"someone else's unit\n")
    remote.main({**request, "operation": "settle"})
    assert capsys.readouterr().out.strip() == "ACTIVATION_PROBE_UNKNOWN"
    with pytest.raises(ValueError, match="outside transaction"):
        remote.main({**request, "operation": "compensate"})


PRIOR_TOKEN = "u-aaaaaaaaaaaa-bbbbbbbbbbbbbbbb"  # noqa: S105


def _releases_with_a_prior_slot(layout):
    """The layout, but its live source is the prior release slot, as after an earlier update."""
    base, _, _, live, request = layout
    prior_site = base / "releases" / PRIOR_TOKEN / "site"
    (prior_site / "dgx_monarch").mkdir(parents=True)
    live.unlink()
    live.symlink_to(prior_site)
    request["prior"]["live"] = remote.link_state(live)
    return base, request


def _old_slot(base, name, *, journal=None, closed=False, payload=100):
    """An old slot; ``journal`` names the mark its own transaction holds, ``closed`` closes a setup's."""
    site = base / "releases" / name / "site"
    site.mkdir(parents=True)
    (site / "payload.bin").write_bytes(b"x" * payload)
    if journal is not None:
        folder = base / "transactions" / name
        folder.mkdir(parents=True)
        (folder / "installation.json").write_text("{}")
        if journal:
            (folder / journal).write_bytes(journal.upper().encode() + b"\n")
            (folder / journal).chmod(0o600)  # as the helper's own durable writes leave it
    if closed:
        setup = Path.home() / ".local/state/dgx-monarch/setup" / name
        setup.mkdir(parents=True)
        token, ordinal = name.rsplit("-", 1)
        (setup / "closed.json").write_text(json.dumps({"schema": 1, "token": token, "ordinal": int(ordinal)}))
        (setup / "closed.json").chmod(0o600)
    return site.parent


def _exec_finished(pid: int, entry: bytes | None = None, timeout: float = 10.0) -> None:
    """Wait until a child just started shows its new program's arguments and environment.

    Popen returns when the child's close-on-exec pipe closes, which the kernel
    does before it sets the new image's argument and environment bounds: for a
    moment ``/proc/<pid>/environ`` reads empty, and a scan that reads it then
    sees no PYTHONPATH (an arm64 runner caught one). ``entry`` is a NAME=value
    the environment must hold.
    """
    import time

    own = Path("/proc/self/cmdline").read_bytes()
    deadline = time.monotonic() + timeout
    while True:
        try:
            argv = Path(f"/proc/{pid}/cmdline").read_bytes()
            environ = Path(f"/proc/{pid}/environ").read_bytes().split(b"\0")
        except OSError:
            argv, environ = b"", []
        if argv and argv != own and any(environ) and (entry is None or entry in environ):
            return
        if time.monotonic() > deadline:
            raise AssertionError(f"process {pid} did not show its new program within {timeout} s")
        time.sleep(0.01)


def _seen(*pids: int) -> None:
    """Let retirement's process scan see these processes, and no other process of this machine.

    Each child's exec has finished before the scan can read it.
    """
    for pid in pids:
        if pid != os.getpid():
            _exec_finished(pid)
        (retire_remote.RETIRE_PROC / str(pid)).symlink_to(f"/proc/{pid}", target_is_directory=True)


def _retire_with_reasons(request, capsys) -> list[str]:
    capsys.readouterr()
    retire_remote.retire_installation({**request, "operation": "retire"})
    return capsys.readouterr().out.strip().splitlines()


def _retire(request, capsys) -> list[str]:
    """What one retirement removed and its closing count, without the reasons slots were held for."""
    return [line for line in _retire_with_reasons(request, capsys) if not line.startswith("HELD ")]


def _finalized(request, capsys):
    remote.main(request)
    remote.main({**request, "operation": "finalize"})
    capsys.readouterr()


def test_retire_removes_only_slots_it_can_prove_dead(layout, capsys):
    base, request = _releases_with_a_prior_slot(layout)
    releases = base / "releases"
    finalized = _old_slot(base, "u-cccccccccccc-dddddddddddddddd", journal="finalized")
    compensated = _old_slot(base, "u-dddddddddddd-eeeeeeeeeeeeeeee", journal="compensated")
    closed_setup = _old_slot(base, "s-eeeeeeeeeeeeeeee-2", closed=True)
    open_journal = _old_slot(base, "u-333333333333-4444444444444444", journal="")
    staged = _old_slot(base, "u-222222222222-3333333333333333")  # reserved by another update, no journal
    (staged / ".reservation").write_text("0" * 32)
    open_setup = _old_slot(base, "s-ffffffffffffffff-1")
    (releases / "notes").mkdir()                      # not a slot name
    (releases / "u-ffffffffffff-0000000000000000").symlink_to(finalized)  # a symlink
    _finalized(request, capsys)
    lines = _retire(request, capsys)
    assert sorted(lines[:-1]) == sorted(f"REMOVED {slot.name} 100" for slot in (finalized, compensated, closed_setup))
    assert lines[-1] == "RETIRED 3 0 0"
    assert sorted(path.name for path in releases.iterdir()) == sorted([
        TOKEN, PRIOR_TOKEN, open_journal.name, staged.name, open_setup.name, "notes", "u-ffffffffffff-0000000000000000"])


def test_retire_keeps_a_slot_the_old_unit_named_and_a_folder_it_does_not_own(layout, capsys):
    """A guided-setup unit can name its slot directly; a folder failing the ownership check is never removed."""
    base, request = _releases_with_a_prior_slot(layout)
    setup_slot = _old_slot(base, "s-1111111111111111-1", closed=True)
    request["prior"]["site"] = str(setup_slot / "site")
    shared = _old_slot(base, "u-999999999999-8888888888888888", journal="finalized")
    shared.chmod(0o777)
    try:
        _finalized(request, capsys)
        assert _retire(request, capsys) == ["RETIRED 0 0 0"]
        assert setup_slot.is_dir() and shared.is_dir()
    finally:
        shared.chmod(0o700)


def test_retire_keeps_the_replaced_slot_whatever_spelling_its_old_link_used(layout, capsys, tmp_path):
    """An old link through another spelling of the home still names the slot a rollback needs."""
    base, _, _, live, request = layout
    prior = _old_slot(base, PRIOR_TOKEN, journal="finalized")
    alias = tmp_path / "alias-home"
    alias.symlink_to(Path.home(), target_is_directory=True)
    live.unlink()
    live.symlink_to(str(alias / ".local/share/dgx-monarch/releases" / PRIOR_TOKEN / "site"))
    request["prior"]["live"] = remote.link_state(live)
    _finalized(request, capsys)
    assert _retire(request, capsys) == ["RETIRED 0 0 0"]
    assert prior.is_dir()


def test_retire_refuses_unless_finalize_check_still_holds(layout, capsys):
    base, request = _releases_with_a_prior_slot(layout)
    other = _old_slot(base, "u-cccccccccccc-dddddddddddddddd", journal="finalized")
    remote.main(request)
    with pytest.raises((ValueError, OSError)):
        retire_remote.retire_installation({**request, "operation": "retire"})        # not finalized yet
    remote.main({**request, "operation": "finalize"})
    unit = Path.home() / ".config/systemd/user/dgxm-worker.service"
    finalized_unit = unit.read_bytes()
    unit.write_bytes(b'Environment="PYTHONPATH=%h/.local/share/dgx-monarch/releases/' + other.name.encode() + b'/site"\n')
    with pytest.raises(ValueError, match="not the finalized one"):
        retire_remote.retire_installation({**request, "operation": "retire"})        # the unit changed after finalize
    unit.write_bytes(finalized_unit)
    live = base / "src"
    live.unlink()
    live.symlink_to(other / "site")
    with pytest.raises(ValueError, match="not the finalized one"):
        retire_remote.retire_installation({**request, "operation": "retire"})        # the link moved
    assert other.is_dir()


def test_retire_refuses_while_the_running_worker_imports_from_elsewhere(layout, monkeypatch, capsys):
    base, request = _releases_with_a_prior_slot(layout)
    other = _old_slot(base, "u-cccccccccccc-dddddddddddddddd", journal="finalized")
    _finalized(request, capsys)
    monkeypatch.setattr(retire_remote, "running_source", lambda _unit: str(other / "site"))
    with pytest.raises(ValueError, match="another source"):
        retire_remote.retire_installation({**request, "operation": "retire"})
    assert other.is_dir()
    monkeypatch.setattr(retire_remote, "running_source", lambda _unit: str(base / "src"))
    assert _retire(request, capsys)[-1] == "RETIRED 1 0 0"


def test_a_stop_halfway_leaves_nothing_that_looks_like_a_slot(layout, monkeypatch, capsys):
    """Each slot is renamed out of the slot pattern before removal; the next run removes the leftover first."""
    base, request = _releases_with_a_prior_slot(layout)
    releases = base / "releases"
    first = _old_slot(base, "u-cccccccccccc-dddddddddddddddd", journal="finalized")
    second = _old_slot(base, "u-dddddddddddd-eeeeeeeeeeeeeeee", journal="finalized")
    _finalized(request, capsys)
    real_rmtree = retire_remote.shutil.rmtree

    def killed(path, *args, **kwargs):
        raise KeyboardInterrupt  # the helper is stopped in the middle of a removal

    monkeypatch.setattr(retire_remote.shutil, "rmtree", killed)
    with pytest.raises(KeyboardInterrupt):
        retire_remote.retire_installation({**request, "operation": "retire"})
    names = sorted(path.name for path in releases.iterdir())
    assert first.name not in names and retire_remote.RETIRING + first.name in names and second.name in names
    monkeypatch.setattr(retire_remote.shutil, "rmtree", real_rmtree)
    lines = _retire(request, capsys)
    assert lines == [f"REMOVED {first.name} 100", f"REMOVED {second.name} 100", "RETIRED 2 0 0"]
    assert sorted(path.name for path in releases.iterdir()) == sorted([PRIOR_TOKEN, TOKEN])


def test_a_leftover_that_fails_the_ownership_check_stays(layout, capsys):
    """A renamed leftover is cleared only under the same ownership check as a slot."""
    base, request = _releases_with_a_prior_slot(layout)
    leftover = base / "releases" / (retire_remote.RETIRING + "u-cccccccccccc-dddddddddddddddd")
    (leftover / "site").mkdir(parents=True)
    leftover.chmod(0o777)  # writable by anyone: not provably this user's alone
    try:
        _finalized(request, capsys)
        assert _retire(request, capsys) == ["RETIRED 0 0 0"]
        assert leftover.is_dir()
    finally:
        leftover.chmod(0o700)
    assert _retire(request, capsys) == ["REMOVED u-cccccccccccc-dddddddddddddddd 0", "RETIRED 1 0 0"]


def test_a_slot_that_cannot_be_removed_is_counted_and_the_rest_go_on(layout, monkeypatch, capsys):
    base, request = _releases_with_a_prior_slot(layout)
    stuck = _old_slot(base, "u-000000000000-0000000000000000", journal="finalized")
    later = _old_slot(base, "u-ffffffffffff-ffffffffffffffff", journal="finalized")
    locked = stuck / "site" / "read-only"
    locked.mkdir()
    (locked / "file").write_text("kept")
    locked.chmod(0o555)
    _finalized(request, capsys)
    real_rmtree = retire_remote.shutil.rmtree

    def refuses_one(path, *args, **kwargs):
        if path.name.endswith(stuck.name):
            raise PermissionError(13, "Permission denied")
        return real_rmtree(path, *args, **kwargs)

    monkeypatch.setattr(retire_remote.shutil, "rmtree", refuses_one)
    lines = _retire_with_reasons(request, capsys)
    assert lines == [f"REMOVED {later.name} 100", "HELD failed", "RETIRED 1 1 0"]
    assert not later.exists()
    monkeypatch.setattr(retire_remote.shutil, "rmtree", real_rmtree)
    # The read-only folder inside does not stop the next run.
    assert _retire(request, capsys)[-1] == "RETIRED 1 0 0"


def test_retire_starts_no_removal_after_its_time_budget(layout, monkeypatch, capsys):
    base, request = _releases_with_a_prior_slot(layout)
    slots = [_old_slot(base, f"u-cccccccccccc-{index:016x}", journal="finalized") for index in range(3)]
    _finalized(request, capsys)
    monkeypatch.setattr(retire_remote, "RETIRE_BUDGET_S", -1.0)
    assert _retire(request, capsys) == ["RETIRED 0 0 3"]
    assert all(slot.is_dir() for slot in slots)


@pytest.mark.parametrize("late_scan, renames", [(1, 0), (2, 2)], ids=["before the rename", "after the rename"])
def test_no_removal_starts_when_the_time_budget_ends_during_a_scan(layout, monkeypatch, capsys, late_scan, renames):
    """The clock is read again after the scan: a slot not yet renamed stays, a renamed one gets its name back."""
    _, request, slots = _two_dead_slots(layout, capsys)
    clock, scans, renamed = [1000.0], [], []
    real_scan, real_rename = retire_remote._scan_slots_in_use, os.rename

    def scan(releases):
        scans.append(releases)
        if len(scans) == late_scan:
            clock[0] += retire_remote.RETIRE_BUDGET_S + 1
        return real_scan(releases)

    def rename(source, target):
        renamed.append((Path(source).name, Path(target).name))
        return real_rename(source, target)

    monkeypatch.setattr(retire_remote, "time", SimpleNamespace(monotonic=lambda: clock[0], sleep=time.sleep))
    monkeypatch.setattr(retire_remote, "_scan_slots_in_use", scan)
    monkeypatch.setattr(retire_remote.os, "rename", rename)
    assert _retire_with_reasons(request, capsys) == ["HELD time", "RETIRED 0 0 2"]
    assert len(scans) == late_scan and len(renamed) == renames
    assert renamed[1:] == [(new, old) for old, new in renamed[:1]]
    assert all((slot / "site" / "payload.bin").is_file() for slot in slots)


def test_retire_holds_back_a_slot_a_process_still_uses(layout, capsys):
    """A process working in a slot, or importing from it by PYTHONPATH, keeps it for the next update."""
    base, request = _releases_with_a_prior_slot(layout)
    in_folder = _old_slot(base, "u-cccccccccccc-dddddddddddddddd", journal="finalized")
    on_path = _old_slot(base, "s-eeeeeeeeeeeeeeee-2", closed=True)
    _finalized(request, capsys)
    sleepers: list[subprocess.Popen] = []
    try:  # every wait is inside: one that fails must still stop the children
        sleepers.append(subprocess.Popen(["sleep", "60"], cwd=in_folder / "site"))
        sleepers.append(subprocess.Popen(
            ["sleep", "60"], env={**os.environ, "PYTHONPATH": f"/nowhere:{on_path / 'site'}"}))
        _exec_finished(sleepers[1].pid, f"PYTHONPATH=/nowhere:{on_path / 'site'}".encode())
        _seen(*(sleeper.pid for sleeper in sleepers))
        assert _retire(request, capsys) == ["RETIRED 0 0 2"]
        assert in_folder.is_dir() and on_path.is_dir()
    finally:
        for sleeper in sleepers:
            sleeper.kill()
            sleeper.wait()
    assert _retire(request, capsys)[-1] == "RETIRED 2 0 0"


def test_retire_holds_back_a_slot_with_an_open_or_mapped_file(layout, capsys):
    base, request = _releases_with_a_prior_slot(layout)
    opened = _old_slot(base, "u-cccccccccccc-dddddddddddddddd", journal="finalized")
    mapped = _old_slot(base, "u-dddddddddddd-eeeeeeeeeeeeeeee", journal="finalized")
    _finalized(request, capsys)
    with open(opened / "site" / "payload.bin", "rb") as held:
        reader = subprocess.Popen(["sleep", "60"], stdin=held)  # the file is open only in the child
    # Python's own mmap keeps the file open too, so the C library maps it here, as it does a shared library.
    libc = ctypes.CDLL(None, use_errno=True)
    libc.mmap.restype = ctypes.c_void_p
    libc.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, *[ctypes.c_int] * 3, ctypes.c_long]
    libc.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    view = None
    try:  # the wait is inside: one that fails must still stop the child
        with open(mapped / "site" / "payload.bin", "rb") as source:
            view = libc.mmap(None, 1, mmap.PROT_READ, mmap.MAP_PRIVATE, source.fileno(), 0)
        assert view != ctypes.c_void_p(-1).value, os.strerror(ctypes.get_errno())
        _seen(reader.pid, os.getpid())
        assert _retire(request, capsys) == ["RETIRED 0 0 2"]
    finally:
        reader.kill()
        reader.wait()
        if view not in (None, ctypes.c_void_p(-1).value):
            libc.munmap(view, 1)
    assert _retire(request, capsys)[-1] == "RETIRED 2 0 0"


@pytest.mark.parametrize("named", ["script", "code"])
def test_retire_holds_back_a_slot_only_a_processes_arguments_name(layout, capsys, named):
    """Python closes a script once it has read it, and code given with -c opens nothing.

    So neither working folder, open files, maps nor PYTHONPATH shows the slot
    this process imports from later. The control beside it is the slot no process names.
    """
    _, request, (used, other) = _two_dead_slots(layout, capsys)
    site = used / "site"
    (site / "later.py").write_text("VALUE = 7\n")
    code = ("import sys\nprint('ready', flush=True)\nsys.stdin.readline()\nimport later\nprint(later.VALUE)\n")
    (site / "run.py").write_text(code)
    argv = [str(site / "run.py")] if named == "script" else ["-c", f"import sys\nsys.path.insert(0, {str(site)!r})\n{code}"]
    child = subprocess.Popen([sys.executable, "-B", *argv], cwd="/", stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
                             env={key: value for key, value in os.environ.items() if key != "PYTHONPATH"})
    try:
        assert child.stdout is not None and child.stdout.readline() == "ready\n"
        _seen(child.pid)
        name = Path(f"/proc/{child.pid}/comm").read_text().strip()
        assert _retire_with_reasons(request, capsys) == [
            f"REMOVED {other.name} 100", f"HELD used {child.pid} ({name})", "RETIRED 1 0 1"]
        assert child.communicate("\n", timeout=30)[0] == "7\n"  # what it imports is still there
    finally:
        child.kill()
        child.wait()


def test_a_host_that_hides_processes_keeps_every_slot(layout, capsys):
    """Mounted with hidepid, /proc leaves out the processes this account may not inspect, process 1 among them."""
    _, request, slots = _two_dead_slots(layout, capsys)
    shutil.rmtree(retire_remote.RETIRE_PROC / "1")
    assert _retire_with_reasons(request, capsys) == ["HELD unseen", "RETIRED 0 0 2"]
    assert all(slot.is_dir() for slot in slots)


def test_a_rename_that_fails_says_so(layout, monkeypatch, capsys):
    _, request, slots = _two_dead_slots(layout, capsys)

    def refuses(_source, _target):
        raise PermissionError(13, "Permission denied")

    monkeypatch.setattr(retire_remote.os, "rename", refuses)
    assert _retire_with_reasons(request, capsys) == ["HELD failed", "RETIRED 0 2 0"]
    assert all(slot.is_dir() for slot in slots)


def _stat(folder: Path, *, parent: int = 1, start: int = 5000, state: str = "S", comm: str = "worker (a) b") -> None:
    """``stat`` and ``comm`` as the kernel writes them, readable for every process whoever asks."""
    pid = folder.name
    (folder / "stat").write_text(f"{pid} ({comm}) {state} {parent} {'0 ' * 17}{start} 0 0\n")
    (folder / "comm").write_text(comm + "\n")


def _gated_thread(process: Path, tid: int, argv: bytes = b"") -> Path:
    """One thread of a process that blocks inspection, as ``task/<tid>`` shows it.

    The kernel refuses its fd, maps and environ reads with EACCES, which modes
    of 0 give here. No folder mode can make a cwd link refuse, so the thread
    has none (a read that says its thread ended, which holds nothing). Its
    argument list, which the kernel does not gate, reads.
    """
    if os.geteuid() == 0:
        pytest.skip("root ignores file modes, so no read here refuses as the kernel's inspection check does")
    thread = process / "task" / str(tid)
    thread.mkdir(parents=True)
    _stat(thread)
    (thread / "cmdline").write_bytes(argv)
    for name in ("maps", "environ"):
        (thread / name).write_bytes(b"")
        (thread / name).chmod(0)
    (thread / "fd").mkdir(mode=0)
    return thread


def _guarded(pid: int, argv: list[bytes] | None, *, cwd: Path | None = None, parent: int = 1, start: int = 5000,
             comm: str = "agent", group: str = "/user.slice/user.scope") -> Path:
    """A process of this account, in the scan's proc root, whose cwd, fd, maps and environ reads fail.

    The kernel gates those four reads behind one check that this account's own
    service manager, its helper and an agent that blocks inspection of itself
    refuse, on the process and on each of its threads. The process's own
    entries are of the wrong type, so each of its reads fails, and its one
    thread refuses as the kernel does (``_gated_thread``). ``argv`` is the
    argument list, which the kernel does not gate; None makes that read fail
    too. ``cwd`` makes the process's cwd read answer, to show that what one
    source shows is kept when another fails. Its parent, start time, short name
    and control group read for everyone, as the kernel shows them.
    """
    process = retire_remote.RETIRE_PROC / str(pid)
    process.mkdir()
    _stat(process, parent=parent, start=start, comm=comm)
    (process / "cgroup").write_text(f"0::{group}\n")
    if cwd is None:
        (process / "cwd").write_bytes(b"")
    else:
        (process / "cwd").symlink_to(cwd)
    (process / "fd").write_bytes(b"")
    (process / "maps").mkdir()
    (process / "environ").mkdir()
    if argv is None:
        (process / "cmdline").mkdir()
    else:
        (process / "cmdline").write_bytes(b"".join(arg + b"\0" for arg in argv))
    _gated_thread(process, pid, b"".join(arg + b"\0" for arg in argv or []))
    return process


def _exited_leader(pid: int, tid: int, *, cwd: Path, pythonpath: Path | None = None) -> Path:
    """A process whose leader thread has exited while thread ``tid`` runs on, as the kernel shows it.

    The process's own reads and its leader's ``task/<pid>`` entry answer: cwd
    absent (ENOENT), environ refused, maps, fd and argument list empty. The live
    thread shows its working folder, its environment and an actor's arguments,
    which name no slot.
    """
    process = retire_remote.RETIRE_PROC / str(pid)
    for leader in (process, process / "task" / str(pid)):
        leader.mkdir(parents=True)
        _stat(leader, state="Z")
        (leader / "fd").mkdir()
        (leader / "maps").write_bytes(b"")
        (leader / "cmdline").write_bytes(b"")
        (leader / "environ").write_bytes(b"")
        (leader / "environ").chmod(0)
    live = process / "task" / str(tid)
    live.mkdir()
    _stat(live)
    (live / "cwd").symlink_to(cwd)
    (live / "fd").mkdir()
    (live / "maps").write_bytes(b"")
    (live / "environ").write_bytes(b"PATH=/usr/bin\0" + (b"PYTHONPATH=%s\0" % str(pythonpath).encode() if pythonpath else b""))
    (live / "cmdline").write_bytes(b"python3\0-m\0monarch._src.actor.bootstrap_main\0")
    return process


def _shown(pid: int, *, parent: int, start: int, uid: int = 0) -> None:
    """A process whose files all read, such as root's own: the scan finds nothing of a slot in it."""
    process = retire_remote.RETIRE_PROC / str(pid)
    (process / "fd").mkdir(parents=True)
    (process / "cwd").symlink_to("/")
    for name in ("cmdline", "maps", "environ"):
        (process / name).write_bytes(b"")
    (process / "status").write_text(f"Name:\tsshd\nUid:\t{uid}\t{uid}\t{uid}\t{uid}\n")
    _stat(process, parent=parent, start=start, comm="sshd")


MANAGER, HELPER, SSHD, LOGIN, SESSION = 2682, 2718, 6000, 7000, 7001


def _system(monkeypatch, *, manager=None, ssh=None, helper=None, login_uid=0, login_parent=SSHD, ssh_uid=0,
            ssh_name="ssh.service") -> None:
    """A host with a user manager, its PAM helper and one ssh login, and what its system manager says.

    Numbers and layout are a real host's: the manager's first tick is 793, it
    finished starting 0.25 s later, and its helper started one tick after it.
    ``manager``, ``ssh`` and ``helper`` replace single facts. Distributions name
    the ssh service ``ssh.service`` or ``sshd.service``.
    """
    name = f"user@{os.geteuid()}.service"
    group = f"/user.slice/user-{os.geteuid()}.slice/{name}"
    units = {
        name: {"Id": name, "LoadState": "loaded", "ActiveState": "active", "MainPID": str(MANAGER), "ControlGroup": group,
               "ExecMainStartTimestampMonotonic": "7932869", "ActiveEnterTimestampMonotonic": "8181174", **(manager or {})},
        ssh_name: {"Id": ssh_name, "LoadState": "loaded", "ActiveState": "active", "MainPID": str(SSHD),
                   "ControlGroup": f"/system.slice/{ssh_name}", "ExecMainStartTimestampMonotonic": "19231011",
                   "ActiveEnterTimestampMonotonic": "19239898", **(ssh or {})},
    }
    monkeypatch.setattr(proof, "system_unit", lambda asked: units.get(asked, {}), raising=False)
    _guarded(MANAGER, [b"/usr/lib/systemd/systemd", b"--user"], start=793, comm="systemd", group=group + "/init.scope")
    _guarded(HELPER, [b"(sd-pam)"], **{"parent": MANAGER, "start": 794, "comm": "(sd-pam)",
                                       "group": group + "/init.scope", **(helper or {})})
    _shown(SSHD, parent=1, start=1923, uid=ssh_uid)
    _shown(LOGIN, parent=login_parent, start=90000, uid=login_uid)
    _guarded(SESSION, [b"sshd: user@notty"], parent=LOGIN, start=90010, comm="sshd")


def _two_dead_slots(layout, capsys):
    base, request = _releases_with_a_prior_slot(layout)
    slots = [_old_slot(base, name, journal="finalized")
             for name in ("u-cccccccccccc-dddddddddddddddd", "u-dddddddddddd-eeeeeeeeeeeeeeee")]
    _finalized(request, capsys)
    return base, request, slots


@pytest.mark.parametrize("ssh_name", ["ssh.service", "sshd.service"])
def test_retire_removes_dead_slots_beside_the_service_processes_the_system_vouches_for(layout, monkeypatch, capsys, ssh_name):
    """The user manager, its PAM helper and an ssh login refuse inspection on every host; proven, they hold nothing."""
    _, request, slots = _two_dead_slots(layout, capsys)
    _system(monkeypatch, ssh_name=ssh_name)
    assert _retire(request, capsys) == [*(f"REMOVED {slot.name} 100" for slot in slots), "RETIRED 2 0 0"]


@pytest.mark.parametrize("fault", ["arguments", "another-read-error"])
def test_a_proven_process_that_does_not_read_in_another_way_holds_every_slot(layout, monkeypatch, capsys, fault):
    """The proof answers for the kernel's own refusal alone, not for arguments or files that fail to read."""
    _, request, slots = _two_dead_slots(layout, capsys)
    _system(monkeypatch)
    manager = retire_remote.RETIRE_PROC / str(MANAGER)
    broken = manager / "cmdline" if fault == "arguments" else manager / "task" / str(MANAGER) / "maps"
    broken.unlink()
    broken.mkdir()  # a read of it fails with EISDIR
    assert _retire_with_reasons(request, capsys) == [f"HELD hidden {MANAGER} (systemd)", "RETIRED 0 0 2"]
    assert all(slot.is_dir() for slot in slots)


def test_the_name_of_a_process_reaches_the_terminal_as_plain_text(layout, capsys):
    _, request, _slots = _two_dead_slots(layout, capsys)
    _guarded(8000, [b"agent"], comm="\x1b[31mred")
    lines = _retire_with_reasons(request, capsys)
    assert lines == ["HELD hidden 8000 (??31mred)", "RETIRED 0 0 2"]
    assert "8000 (??31mred)" in _retirement_read("\n".join(lines), 0).held_for[0]


@pytest.mark.parametrize(("argv", "comm"), [
    ([b"ssh-agent", b"-D"], "ssh-agent"),
    ([b"python3", b"{first}/site/run.py"], "python3"),
    ([], "agent"),
    ([b"/usr/lib/openssh/sftp-server"], "sftp-server"),
    ([b"/usr/lib/systemd/systemd", b"--user"], "systemd"),
    ([b"(sd-pam)"], "(sd-pam)"),
    ([b"sshd: user@notty"], "sshd"),
], ids=["names-no-slot", "names-one-slot", "no-arguments", "sftp", "named-like-the-manager", "named-like-the-helper",
        "named-like-a-login"])
def test_a_process_that_refuses_inspection_holds_every_slot_whatever_it_says_of_itself(layout, monkeypatch, capsys, argv, comm):
    """It can have a file of any slot open; neither its arguments nor its name says which."""
    _, request, slots = _two_dead_slots(layout, capsys)
    _system(monkeypatch)
    _guarded(8000, [arg.replace(b"{first}", str(slots[0]).encode()) for arg in argv], comm=comm)
    assert _retire_with_reasons(request, capsys) == [f"HELD hidden 8000 ({comm})", "RETIRED 0 0 2"]
    assert all(slot.is_dir() for slot in slots)


def test_what_an_ssh_login_starts_is_no_login(layout, monkeypatch, capsys):
    """An sftp server can hold a file of an old slot open; its parent is the login, not the ssh service's own child."""
    _, request, slots = _two_dead_slots(layout, capsys)
    _system(monkeypatch)
    _guarded(7002, [b"sshd: user@internal-sftp"], parent=SESSION, start=90020, comm="sshd")
    assert _retire_with_reasons(request, capsys) == ["HELD hidden 7002 (sshd)", "RETIRED 0 0 2"]
    assert all(slot.is_dir() for slot in slots)


GROUP = f"/user.slice/user-{os.geteuid()}.slice/user@{os.geteuid()}.service"


@pytest.mark.parametrize(("change", "holder"), [
    ({"manager": {"MainPID": "4000"}}, MANAGER),
    ({"manager": {"Id": f"user@{os.geteuid() + 1}.service"}}, MANAGER),
    ({"helper": {"parent": 1}}, HELPER),
    ({"helper": {"parent": SESSION}}, HELPER),
    ({"helper": {"group": GROUP + "/app.slice/init.scope"}}, HELPER),
    ({"helper": {"group": GROUP}}, HELPER),
    ({"helper": {"start": 820}}, HELPER),
    ({"helper": {"start": 792}}, HELPER),
    ({"ssh": {"MainPID": "6001"}}, SESSION),
    ({"ssh": {"Id": "other.service"}}, SESSION),
    ({"login_uid": 1000}, SESSION),
    ({"ssh_uid": 1000}, SESSION),
    ({"login_parent": 1}, SESSION),
    ({"login_parent": MANAGER}, SESSION),
], ids=["another-main-process", "another-unit", "orphaned-helper", "helper-of-another", "helper-in-another-group",
        "helper-outside-the-scope", "helper-after-the-start", "helper-before-the-manager", "another-ssh-process",
        "another-ssh-unit", "login-not-root", "ssh-service-not-root", "login-of-a-past-service", "login-of-another-parent"])
def test_one_wrong_fact_leaves_a_process_unproven_and_holds_every_slot(layout, monkeypatch, capsys, change, holder):
    _, request, slots = _two_dead_slots(layout, capsys)
    _system(monkeypatch, **change)
    _shown(4000, parent=1, start=793)  # the main process the changed manager fact names
    lines = _retire_with_reasons(request, capsys)
    assert lines[-1] == "RETIRED 0 0 2" and len(lines) == 2
    # The manager's own unit proves its helper too, so either may be the one named there.
    assert re.match(rf"HELD hidden ({holder}|{HELPER if holder == MANAGER else holder}) \(", lines[0])
    assert all(slot.is_dir() for slot in slots)


@pytest.mark.parametrize("silent", ["manager", "ssh"])
def test_a_service_the_system_manager_does_not_vouch_for_proves_nothing(layout, monkeypatch, capsys, silent):
    _, request, slots = _two_dead_slots(layout, capsys)
    _system(monkeypatch)
    answer = getattr(proof, "system_unit", None)
    monkeypatch.setattr(proof, "system_unit",
                        lambda name: {} if name.startswith("ssh") == (silent == "ssh") else answer(name), raising=False)
    assert _retire(request, capsys) == ["RETIRED 0 0 2"]
    assert all(slot.is_dir() for slot in slots)


def _before_the_second_look(monkeypatch, change) -> None:
    """Run ``change`` once every process has had its first look and before any has its second."""
    proofs, looks = getattr(proof, "proofs", None), []

    def look(proc):
        looks.append(proc)
        if len(looks) == 2:
            change()
        return proofs(proc)

    monkeypatch.setattr(proof, "proofs", look, raising=False)


@pytest.mark.parametrize("pid", [MANAGER, HELPER, LOGIN, SESSION, SSHD])
def test_a_process_replaced_during_the_scan_is_not_proven(layout, monkeypatch, capsys, pid):
    """The proof is taken before and after; a new start time under the same number is another process."""
    _, request, slots = _two_dead_slots(layout, capsys)
    _system(monkeypatch)
    _before_the_second_look(monkeypatch, lambda: _stat(
        retire_remote.RETIRE_PROC / str(pid), start=95000,
        parent={HELPER: MANAGER, LOGIN: SSHD, SESSION: LOGIN}.get(pid, 1)))
    assert _retire(request, capsys) == ["RETIRED 0 0 2"]
    assert all(slot.is_dir() for slot in slots)


ACCOUNT = pwd.getpwuid(os.geteuid())
USER, OWN = ACCOUNT.pw_uid, ACCOUNT.pw_gid
AGENTS = OWN + 7  # the group only the system's ssh-agent gives a process of this account


def _agent(monkeypatch, *, program=None, member=(), status=None, argv=(b"/usr/bin/ssh-agent", b"-D"), parent=1) -> Path:
    """The system's ssh-agent as the kernel shows it, with single facts replaced.

    Ubuntu's program is root's, mode 2755, in a group with no members. It gives
    up the group at once, so only the saved group id still shows it.
    """
    fields = {"st_mode": stat.S_IFREG | 0o2755, "st_uid": 0, "st_gid": AGENTS, **(program or {})}
    monkeypatch.setattr(proof, "agent_program", lambda: SimpleNamespace(**fields), raising=False)
    monkeypatch.setattr(proof, "account_groups", lambda _account: [OWN, OWN + 1, *member], raising=False)
    process = _guarded(8000, list(argv), comm="ssh-agent", parent=parent)
    rows = {"Name": ["ssh-agent"], "Uid": [USER] * 4, "Gid": [OWN, OWN, AGENTS, OWN], "Groups": [OWN, OWN + 1], **(status or {})}
    (process / "status").write_text("".join(
        f"{key}:\t" + "\t".join(map(str, values)) + "\n" for key, values in rows.items() if values is not None))
    return process


@pytest.mark.parametrize("parent", [1, MANAGER, SESSION], ids=["on-its-own", "a-user-service", "a-login-shell"])
def test_the_systems_ssh_agent_holds_nothing_whoever_started_it(layout, monkeypatch, capsys, parent):
    """It refuses inspection for as long as a desktop or a shell keeps it, and needs no file of a slot."""
    _, request, slots = _two_dead_slots(layout, capsys)
    _system(monkeypatch)
    _agent(monkeypatch, parent=parent)
    assert _retire(request, capsys) == [*(f"REMOVED {slot.name} 100" for slot in slots), "RETIRED 2 0 0"]


@pytest.mark.parametrize("change", [
    {"status": {"Gid": [OWN] * 4}},
    {"status": {"Gid": [OWN, OWN, AGENTS + 1, OWN]}},
    {"status": {"Gid": [OWN, AGENTS, AGENTS, AGENTS]}},
    {"status": {"Gid": [AGENTS, OWN, AGENTS, OWN]}},
    {"status": {"Gid": [OWN, OWN, AGENTS, AGENTS]}},
    {"status": {"Uid": [USER, USER, USER + 1, USER]}},
    {"status": {"Uid": [USER + 1, USER, USER, USER]}},
    {"status": {"Name": ["python3"]}},
    {"status": {"Groups": [OWN, AGENTS]}},
    {"status": {"Groups": None}},
    {"status": {"Gid": None}},
    {"status": {"Gid": [OWN, OWN, AGENTS]}},
    {"member": (AGENTS,)},
    {"program": {"st_mode": stat.S_IFLNK | 0o2755}},
    {"program": {"st_uid": USER + 1}},
    {"program": {"st_mode": stat.S_IFREG | 0o755}},
    {"program": {"st_mode": stat.S_IFREG | 0o2745}},
    {"program": {"st_mode": stat.S_IFREG | 0o2775}},
    {"program": {"st_mode": stat.S_IFREG | 0o2757}},
    {"program": {"st_gid": AGENTS + 1}},
], ids=["only-named-so", "saved-group-of-another", "group-in-use", "real-group", "file-group", "saved-user", "real-user",
        "another-name", "process-has-the-group", "no-groups-shown", "no-group-ids-shown", "group-ids-cut-short",
        "account-has-the-group", "program-a-link", "program-not-roots", "program-gives-no-group", "group-cannot-run-it",
        "group-can-write-it", "anyone-can-write-it", "program-of-another-group"])
def test_an_ssh_agent_with_one_wrong_fact_holds_every_slot(layout, monkeypatch, capsys, change):
    _, request, slots = _two_dead_slots(layout, capsys)
    _agent(monkeypatch, **change)
    assert _retire_with_reasons(request, capsys) == ["HELD hidden 8000 (ssh-agent)", "RETIRED 0 0 2"]
    assert all(slot.is_dir() for slot in slots)


@pytest.mark.parametrize("fault", ["no-program", "no-status", "status-twice", "no-account"])
def test_an_ssh_agent_whose_facts_cannot_be_read_holds_every_slot(layout, monkeypatch, capsys, fault):
    _, request, slots = _two_dead_slots(layout, capsys)
    status = _agent(monkeypatch) / "status"
    if fault == "no-program":
        monkeypatch.setattr(proof, "agent_program", _no_agent_program, raising=False)
    elif fault == "no-status":
        status.unlink()
    elif fault == "status-twice":
        status.write_text(status.read_text() * 2)
    else:
        def unknown(uid):
            raise KeyError(f"getpwuid(): uid not found: {uid}")

        monkeypatch.setattr(proof, "pwd", SimpleNamespace(getpwuid=unknown), raising=False)
    assert _retire_with_reasons(request, capsys) == ["HELD hidden 8000 (ssh-agent)", "RETIRED 0 0 2"]
    assert all(slot.is_dir() for slot in slots)


@pytest.mark.parametrize("moment", ["during-a-look", "between-the-looks"])
def test_an_ssh_agent_replaced_during_the_scan_is_not_proven(layout, monkeypatch, capsys, moment):
    _, request, slots = _two_dead_slots(layout, capsys)
    process = _agent(monkeypatch)
    program = getattr(proof, "agent_program", None)

    def replace():
        _stat(process, start=95000, comm="ssh-agent")

    if moment == "between-the-looks":
        _before_the_second_look(monkeypatch, replace)
    else:
        monkeypatch.setattr(proof, "agent_program", lambda: replace() or program(), raising=False)
    assert _retire_with_reasons(request, capsys) == ["HELD hidden 8000 (ssh-agent)", "RETIRED 0 0 2"]
    assert all(slot.is_dir() for slot in slots)


def test_an_ssh_agent_still_holds_a_slot_its_arguments_name(layout, monkeypatch, capsys):
    _, request, (named, other) = _two_dead_slots(layout, capsys)
    _agent(monkeypatch, argv=(b"/usr/bin/ssh-agent", b"-a", str(named / "agent.sock").encode()))
    assert _retire_with_reasons(request, capsys) == [
        f"REMOVED {other.name} 100", "HELD used 8000 (ssh-agent)", "RETIRED 1 0 1"]


def test_the_agent_program_is_read_itself_and_the_groups_come_from_the_group_database(monkeypatch):
    asked = []
    monkeypatch.setattr(proof.os, "lstat", lambda path: asked.append(path) or "the file")
    monkeypatch.setattr(proof.os, "getgrouplist", lambda name, group: asked.append((name, group)) or [group, 103])
    assert (proof.agent_program(), proof.account_groups(ACCOUNT)) == ("the file", [OWN, 103])
    assert asked == ["/usr/bin/ssh-agent", (ACCOUNT.pw_name, OWN)]


@pytest.mark.parametrize("shown", ["arguments", "arguments-through-a-symlink", "working-folder"])
def test_a_proven_process_still_holds_a_slot_it_shows(layout, monkeypatch, capsys, tmp_path, shown):
    _, request, (named, other) = _two_dead_slots(layout, capsys)
    _system(monkeypatch)
    manager = retire_remote.RETIRE_PROC / str(MANAGER)
    if shown == "working-folder":
        (manager / "cwd").unlink()
        (manager / "cwd").symlink_to(named / "site")
    else:
        path = named / "site"
        if shown != "arguments":
            path = tmp_path / "alias"
            path.symlink_to(named / "site")
        (manager / "cmdline").write_bytes(b"systemd\0--source=" + str(path / "run.py").encode() + b"\0")
    assert _retire_with_reasons(request, capsys) == [
        f"REMOVED {other.name} 100", f"HELD used {MANAGER} (systemd)", "RETIRED 1 0 1"]
    assert named.is_dir()


@pytest.mark.parametrize("then", ["gone", "ended", "readable"])
def test_a_process_that_is_only_starting_or_ending_holds_nothing(layout, monkeypatch, capsys, then):
    """The kernel refuses these reads for a moment then; the process is read once more before it counts."""
    _, request, slots = _two_dead_slots(layout, capsys)
    process = _guarded(8000, [b"true"])
    thread = process / "task" / "8000"

    def settles(_seconds):
        if then == "gone":
            process.rename(process.parent / "ended")
        elif then == "ended":
            _stat(thread, state="Z")
        else:
            for name in ("maps", "environ", "fd"):
                (thread / name).chmod(0o700)

    monkeypatch.setattr(retire_remote.time, "sleep", settles)
    assert _retire(request, capsys) == [*(f"REMOVED {slot.name} 100" for slot in slots), "RETIRED 2 0 0"]


SHOWN = {"Id": "ssh.service", "LoadState": "loaded", "ActiveState": "active", "MainPID": "6000",
         "ControlGroup": "/system.slice/ssh.service", "ExecMainStartTimestampMonotonic": "19231011",
         "ActiveEnterTimestampMonotonic": "19239898"}


@pytest.mark.parametrize(("change", "code"), [
    ({}, 0),
    ({}, 1),
    ({"LoadState": "not-found", "ActiveState": "inactive", "MainPID": "0"}, 0),
    ({"ActiveState": "deactivating"}, 0),
    ({"MainPID": "0"}, 0),
    ({"MainPID": ""}, 0),
    ({"MainPID": None}, 0),
    ({"MainPID": "6000\nMainPID=6001"}, 0),
    ({"ExecMainStartTimestampMonotonic": "0"}, 0),
    ({"ActiveEnterTimestampMonotonic": "x"}, 0),
], ids=["complete", "failed", "absent", "stopping", "no-process", "empty", "missing", "twice", "never-started", "malformed"])
def test_only_a_complete_answer_about_an_active_service_vouches_for_anything(tmp_path, monkeypatch, change, code):
    """The host's own ``systemctl show``, asked for exactly these facts of the system manager."""
    fields = {**SHOWN, **change}
    text = "".join(f"{key}={value}\n" for key, value in fields.items() if value is not None)
    asked = []

    def systemctl(command, **options):
        asked.append((command, options["timeout"]))
        return subprocess.CompletedProcess(command, code, text, "")

    monkeypatch.setattr(subprocess, "run", systemctl)
    assert proof.system_unit("ssh.service") == (SHOWN if (change, code) == ({}, 0) else {})
    assert asked == [(["systemctl", "show", "ssh.service", "--no-pager", *(f"--property={key}" for key in SHOWN)], 10)]


@pytest.mark.parametrize("fault", [FileNotFoundError(2, "no systemctl"), subprocess.TimeoutExpired("systemctl", 10)])
def test_a_system_manager_that_does_not_answer_vouches_for_nothing(monkeypatch, fault):
    def systemctl(*_args, **_options):
        raise fault

    monkeypatch.setattr(subprocess, "run", systemctl)
    assert proof.system_unit("ssh.service") == {}


def test_a_live_thread_of_a_process_whose_leader_exited_holds_its_slot(layout, capsys):
    """A dying actor's leader thread exits first: the process's own reads show nothing and its
    arguments name no slot, while a live thread still works in one slot or imports from another."""
    base, request = _releases_with_a_prior_slot(layout)
    working = _old_slot(base, "u-cccccccccccc-dddddddddddddddd", journal="finalized")
    importing = _old_slot(base, "u-dddddddddddd-eeeeeeeeeeeeeeee", journal="finalized")
    dead = _old_slot(base, "u-eeeeeeeeeeee-ffffffffffffffff", journal="finalized")
    _finalized(request, capsys)
    _exited_leader(4242, 4243, cwd=working / "site")
    _exited_leader(4250, 4251, cwd=base, pythonpath=importing / "site")
    assert _retire(request, capsys) == [f"REMOVED {dead.name} 100", "RETIRED 1 0 2"]
    assert working.is_dir() and importing.is_dir()


@pytest.mark.parametrize("fault", ["thread-read", "thread-list", "no-thread-list", "process-stat"])
def test_a_process_its_threads_cannot_place_holds_every_slot(layout, capsys, fault):
    """A read that fails other than by the kernel's inspection check, a thread list that cannot be
    read while the process lives, and a process entry whose own stat fails leave it unplaced."""
    base, request = _releases_with_a_prior_slot(layout)
    slots = [_old_slot(base, f"u-cccccccccccc-{index:016x}", journal="finalized") for index in range(2)]
    _finalized(request, capsys)
    process = retire_remote.RETIRE_PROC / "4242"
    if fault == "process-stat":
        process.symlink_to(process)  # its stat fails with ELOOP, and so does every read through it
    elif fault == "thread-read":
        live = _exited_leader(4242, 4243, cwd=base) / "task" / "4243"
        (live / "maps").unlink()
        (live / "maps").mkdir()  # a read that fails with neither ENOENT nor the inspection check's EACCES
    else:
        _exited_leader(4242, 4243, cwd=base)
        shutil.rmtree(process / "task")
        if fault == "thread-list":
            (process / "task").write_bytes(b"")
    assert _retire(request, capsys) == ["RETIRED 0 0 2"]
    assert all(slot.is_dir() for slot in slots)


def test_a_process_whose_arguments_cannot_be_read_either_holds_every_slot(layout, capsys):
    base, request = _releases_with_a_prior_slot(layout)
    slots = [_old_slot(base, f"u-cccccccccccc-{index:016x}", journal="finalized") for index in range(2)]
    _finalized(request, capsys)
    _guarded(4242, None)
    assert _retire(request, capsys) == ["RETIRED 0 0 2"]
    assert all(slot.is_dir() for slot in slots)


@pytest.mark.parametrize("code", [errno.EACCES, errno.EPERM, errno.EIO], ids=errno.errorcode.get)
@pytest.mark.parametrize("source", ["cwd", "fd", "maps", "environ"])
def test_one_refused_source_holds_every_slot(layout, monkeypatch, capsys, source, code):
    """The other three show no slot and the arguments name one; the refused one can hide any."""
    base, request, slots = _two_dead_slots(layout, capsys)
    process = retire_remote.RETIRE_PROC / "4242"
    task = process / "task" / "4242"
    for folder in (process, task):
        (folder / "fd").mkdir(parents=True)
        (folder / "maps").write_bytes(b"")
        (folder / "environ").write_bytes(b"")
        (folder / "cmdline").write_bytes(b"python3\0" + str(slots[0] / "site" / "run.py").encode() + b"\0")
        (folder / "cwd").symlink_to(base)
        _stat(folder, comm="python3")
    refused = (process / source, task / source)

    def refusing(real):
        def read(path, *args, **kwargs):
            if path in refused:
                raise OSError(code, os.strerror(code))
            return real(path, *args, **kwargs)
        return read

    monkeypatch.setattr(os, "readlink", refusing(os.readlink))
    for name in ("read_bytes", "read_text", "iterdir"):
        monkeypatch.setattr(Path, name, refusing(getattr(Path, name)))
    assert _retire_with_reasons(request, capsys) == ["HELD hidden 4242 (python3)", "RETIRED 0 0 2"]
    assert all(slot.is_dir() for slot in slots)


def _leftover(base: Path, name: str) -> Path:
    folder = base / "releases" / (retire_remote.RETIRING + name)
    (folder / "site").mkdir(parents=True)
    (folder / "site" / "payload.bin").write_bytes(b"x" * 100)
    return folder


@pytest.mark.parametrize("kept", ["current", "replaced", "old-worker", "old-link-into-it", "old-worker-in-it"])
def test_a_leftover_of_a_slot_that_must_stay_is_kept(layout, capsys, kept):
    """A removal cut short leaves a renamed slot; a rollback may still need what is in it."""
    base, _, _, live, request = layout
    name = {"current": TOKEN}.get(kept, "u-cccccccccccc-dddddddddddddddd")
    leftover = _leftover(base, name)
    disposable = _leftover(base, "u-dddddddddddd-eeeeeeeeeeeeeeee")
    if kept == "old-worker":
        request["prior"]["site"] = str(base / "releases" / name / "site")
    elif kept == "old-worker-in-it":
        request["prior"]["site"] = str(leftover / "site")
    elif kept != "current":
        live.unlink()
        live.symlink_to((leftover if kept == "old-link-into-it" else base / "releases" / name) / "site")
        request["prior"]["live"] = remote.link_state(live)
    _finalized(request, capsys)
    assert _retire(request, capsys) == [f"REMOVED {disposable.name[len(retire_remote.RETIRING):]} 100", "RETIRED 1 0 0"]
    assert (leftover / "site" / "payload.bin").is_file()


def test_a_slot_is_never_renamed_over_what_is_left_of_it(layout, capsys):
    """A rename replaces an empty folder without a word, whoever owns it."""
    base, request = _releases_with_a_prior_slot(layout)
    slot = _old_slot(base, "u-cccccccccccc-dddddddddddddddd", journal="finalized")
    leftover = base / "releases" / (retire_remote.RETIRING + slot.name)
    leftover.mkdir()
    leftover.chmod(0o777)  # not provably this user's alone, so it is not cleared first
    _finalized(request, capsys)
    assert _retire_with_reasons(request, capsys) == ["HELD leftover", "RETIRED 0 0 1"]
    assert slot.is_dir() and leftover.is_dir()


@pytest.mark.parametrize("change", ["unit", "link", "journal", "mark", "worker", "worker-unknown"])
def test_a_change_during_the_removals_ends_them(layout, monkeypatch, capsys, change):
    """What finalize proved is proven again before each removal, not once for all of them."""
    base, request, slots = _two_dead_slots(layout, capsys)
    live, journal = base / "src", base / "transactions" / TOKEN
    real_rmtree = retire_remote.shutil.rmtree

    def removes_then_changes(path, *args, **kwargs):
        real_rmtree(path, *args, **kwargs)
        if change == "unit":
            (Path.home() / ".config/systemd/user/dgxm-worker.service").write_bytes(b"another unit\n")
        elif change == "link":
            live.unlink()
            live.symlink_to(slots[1] / "site")
        elif change in ("journal", "mark"):
            (journal / {"journal": "installation.json", "mark": "finalized"}[change]).unlink()
        elif change == "worker":
            monkeypatch.setattr(retire_remote, "running_source", lambda _unit: str(slots[1] / "site"))
        else:
            monkeypatch.setattr(remote, "unit_state", lambda _unit, **_kwargs: {"MainPID": "0", "ActiveState": "activating", "Job": "7"})

    monkeypatch.setattr(retire_remote.shutil, "rmtree", removes_then_changes)
    assert _retire_with_reasons(request, capsys) == [f"REMOVED {slots[0].name} 100", "HELD changed", "RETIRED 1 0 1"]
    assert slots[1].is_dir()


@pytest.mark.parametrize("arrives", ["with-the-first-removal", "with-the-rename"])
def test_a_process_that_arrives_during_the_removals_holds_its_slot(layout, monkeypatch, capsys, arrives):
    """The processes are read again before each removal, and a slot renamed meanwhile gets its name back."""
    _, request, (first, second) = _two_dead_slots(layout, capsys)

    def arrive(folder):
        _shown(8000, parent=1, start=5000)
        (retire_remote.RETIRE_PROC / "8000" / "cwd").unlink()
        (retire_remote.RETIRE_PROC / "8000" / "cwd").symlink_to(folder)

    real_rename, real_rmtree = os.rename, retire_remote.shutil.rmtree

    def rename(source, target):
        real_rename(source, target)
        if arrives == "with-the-rename" and Path(source) == second:
            arrive(target)

    def rmtree(path, *args, **kwargs):
        real_rmtree(path, *args, **kwargs)
        if arrives == "with-the-first-removal":
            arrive(second)

    monkeypatch.setattr(retire_remote.os, "rename", rename)
    monkeypatch.setattr(retire_remote.shutil, "rmtree", rmtree)
    assert _retire_with_reasons(request, capsys) == [
        f"REMOVED {first.name} 100", "HELD used 8000 (sshd)", "RETIRED 1 0 1"]
    assert (second / "site" / "payload.bin").is_file()


@pytest.mark.parametrize(("fields", "stopped"), [
    ({"MainPID": "0", "ActiveState": "inactive", "Job": ""}, True),
    ({"MainPID": "0", "ActiveState": "failed", "Job": ""}, True),
    ({"MainPID": "0", "ActiveState": "activating", "Job": "7"}, False),
    ({"MainPID": "0", "ActiveState": "deactivating", "Job": ""}, False),
    ({"MainPID": "0", "ActiveState": "active", "Job": ""}, False),
    ({"MainPID": "0", "ActiveState": "inactive", "Job": "7"}, False),
    ({"MainPID": "0", "ActiveState": "inactive"}, False),
    ({"MainPID": "0"}, False),
    ({"ActiveState": "inactive", "Job": ""}, False),
    ({"MainPID": "", "ActiveState": "inactive", "Job": ""}, False),
    ({"MainPID": "00", "ActiveState": "inactive", "Job": ""}, False),
    ({"MainPID": "x", "ActiveState": "inactive", "Job": ""}, False),
])
def test_a_worker_is_stopped_only_when_its_manager_says_so(layout, monkeypatch, capsys, fields, stopped):
    """No process number in an answer is no proof that no Worker runs from an old slot."""
    _, request, slots = _two_dead_slots(layout, capsys)
    monkeypatch.setattr(remote, "unit_state", lambda _unit, **_kwargs: dict(fields))
    if stopped:
        assert _retire(request, capsys)[-1] == "RETIRED 2 0 0"
        return
    with pytest.raises(ValueError, match="Worker"):
        retire_remote.retire_installation({**request, "operation": "retire"})
    assert all(slot.is_dir() for slot in slots)


@pytest.mark.parametrize("replaced", ["another-number", "the-same-number"])
def test_a_worker_replaced_while_it_is_read_is_not_confirmed(layout, monkeypatch, capsys, replaced):
    base, request, slots = _two_dead_slots(layout, capsys)
    _shown(4242, parent=1, start=5000)
    process = retire_remote.RETIRE_PROC / "4242"
    (process / "environ").write_bytes(b"PYTHONPATH=" + str(base / "src").encode() + b"\0")
    looks = []

    def state(_unit, **_kwargs):
        looks.append(1)
        if len(looks) > 1 and replaced == "the-same-number":
            _stat(process, start=6000)
        return {"MainPID": "4243" if len(looks) > 1 and replaced == "another-number" else "4242"}

    monkeypatch.setattr(remote, "unit_state", state)
    with pytest.raises(ValueError, match="changed while it was read"):
        retire_remote.retire_installation({**request, "operation": "retire"})
    assert all(slot.is_dir() for slot in slots)


def test_a_hidden_process_costs_one_look_however_many_slots_there_are(layout, monkeypatch, capsys):
    base, request = _releases_with_a_prior_slot(layout)
    slots = [_old_slot(base, f"u-cccccccccccc-{index:016x}", journal="finalized") for index in range(6)]
    _finalized(request, capsys)
    _guarded(4242, [b"ssh-agent"], comm="ssh-agent")
    scans = []
    real = retire_remote._scan_slots_in_use
    monkeypatch.setattr(retire_remote, "_scan_slots_in_use", lambda releases: scans.append(1) or real(releases))
    assert _retire_with_reasons(request, capsys) == ["HELD hidden 4242 (ssh-agent)", "RETIRED 0 0 6"]
    assert len(scans) == 1 and all(slot.is_dir() for slot in slots)


def test_retire_reads_the_running_workers_own_source_path(layout, monkeypatch, capsys):
    base, request = _releases_with_a_prior_slot(layout)
    other = _old_slot(base, "u-cccccccccccc-dddddddddddddddd", journal="finalized")
    _finalized(request, capsys)
    for source, allowed in ((other / "site", False), (base / "src", True)):
        worker = subprocess.Popen(["sleep", "60"], env={"PYTHONPATH": str(source), "PATH": os.defpath})
        try:  # the waits are inside: one that fails must still stop the child
            _exec_finished(worker.pid, f"PYTHONPATH={source}".encode())
            _seen(worker.pid)
            monkeypatch.setattr(remote, "unit_state", lambda _unit, pid=worker.pid, **_kwargs: {"MainPID": str(pid)})
            if allowed:
                assert _retire(request, capsys)[-1] == "RETIRED 1 0 0"
            else:
                with pytest.raises(ValueError, match="another source"):
                    retire_remote.retire_installation({**request, "operation": "retire"})
                assert other.is_dir()
        finally:
            worker.kill()
            worker.wait()


@pytest.mark.parametrize("failing", ["_exec_finished", "_seen"])
@pytest.mark.parametrize("case", [
    "test_retire_holds_back_a_slot_a_process_still_uses",
    "test_retire_holds_back_a_slot_with_an_open_or_mapped_file",
    "test_retire_reads_the_running_workers_own_source_path",
])
def test_a_wait_that_fails_still_stops_the_children(layout, monkeypatch, capsys, case, failing):
    """Each test above waits for its children inside the block that stops them.

    The wait is made to fail; every process the test started has then been
    killed and reaped, none is left to sleep out its minute.
    """
    import inspect

    started: list[subprocess.Popen] = []
    real = subprocess.Popen

    def recording(*args, **kwargs):
        started.append(real(*args, **kwargs))
        return started[-1]

    def fail(*_pids, **_kwargs):
        raise AssertionError("the wait was made to fail")

    monkeypatch.setattr(subprocess, "Popen", recording)
    monkeypatch.setitem(globals(), failing, fail)
    test = globals()[case]
    given = {"layout": layout, "monkeypatch": monkeypatch, "capsys": capsys}
    try:
        with pytest.raises(AssertionError, match="the wait was made to fail"):
            test(**{name: given[name] for name in inspect.signature(test).parameters})
        assert started and all(child.returncode is not None for child in started)
    finally:
        for child in started:  # only where the tested code left one running
            if child.poll() is None:
                child.kill()
                child.wait()


@pytest.mark.parametrize("mark", ["finalized", "compensated"])
@pytest.mark.parametrize("content", [b"", b"FINALIZED", b"COMPENSATED", b"FINALIZED\nCOMPENSATED\n", b"done\n"])
def test_a_journal_mark_with_other_bytes_keeps_its_slot(layout, capsys, mark, content):
    """Only a mark holding exactly FINALIZED or COMPENSATED and a newline proves an update's slot dead."""
    base, request = _releases_with_a_prior_slot(layout)
    slot = _old_slot(base, "u-cccccccccccc-dddddddddddddddd", journal="")
    (base / "transactions" / slot.name / mark).write_bytes(content)
    (base / "transactions" / slot.name / mark).chmod(0o600)
    _finalized(request, capsys)
    assert _retire(request, capsys) == ["RETIRED 0 0 0"]
    assert slot.is_dir()


def test_a_closing_mark_that_is_not_this_setups_keeps_the_slot(layout, capsys):
    base, request = _releases_with_a_prior_slot(layout)
    setup = Path.home() / ".local/state/dgx-monarch/setup"
    slots = {name: _old_slot(base, name) for name in ("s-1111111111111111-1", "s-2222222222222222-1", "s-3333333333333333-2")}
    for name, content in (("s-1111111111111111-1", None), ("s-2222222222222222-1", "{}"),
                          ("s-3333333333333333-2", '{"schema": 1, "token": "s-3333333333333333", "ordinal": 1}')):
        (setup / name).mkdir(parents=True)
        if content is None:
            (setup / name / "closed.json").symlink_to(setup / "nowhere.json")
        else:
            (setup / name / "closed.json").write_text(content)
            (setup / name / "closed.json").chmod(0o600)
    _finalized(request, capsys)
    assert _retire(request, capsys) == ["RETIRED 0 0 0"]
    assert all(slot.is_dir() for slot in slots.values())


def test_retire_keeps_the_slot_an_old_link_named_without_its_site_folder(layout, capsys):
    base, _, _, live, request = layout
    prior = _old_slot(base, PRIOR_TOKEN, journal="finalized")
    live.unlink()
    live.symlink_to(prior)
    request["prior"]["live"] = remote.link_state(live)
    _finalized(request, capsys)
    assert _retire(request, capsys) == ["RETIRED 0 0 0"]
    assert prior.is_dir()


def test_retire_starts_no_removal_once_its_caller_stops_reading(layout, monkeypatch, capsys):
    base, request = _releases_with_a_prior_slot(layout)
    first = _old_slot(base, "u-cccccccccccc-dddddddddddddddd", journal="finalized")
    second = _old_slot(base, "u-dddddddddddd-eeeeeeeeeeeeeeee", journal="finalized")
    _finalized(request, capsys)

    class Gone(io.StringIO):
        def write(self, text):
            raise BrokenPipeError(32, "Broken pipe")  # the connection to the caller closed

    monkeypatch.setattr(sys, "stdout", Gone())
    retire_remote.retire_installation({**request, "operation": "retire"})
    assert not first.exists() and second.is_dir()


def test_retire_refuses_a_request_that_is_not_a_retire_of_an_update_slot(layout, capsys):
    _, request = _releases_with_a_prior_slot(layout)
    _finalized(request, capsys)
    for wrong in ({**request, "operation": "finalize"}, {**request, "operation": "retire", "token": "s-1111111111111111-1"}):
        with pytest.raises(ValueError, match="invalid retire request"):
            retire_remote.retire_installation(wrong)


def test_a_thread_that_exits_during_the_child_scan_is_skipped(tmp_path):
    process = tmp_path / "proc" / "4242"
    (process / "task" / "4242").mkdir(parents=True)
    (process / "task" / "4242" / "children").write_text("")
    (process / "task" / "4243").mkdir()  # the thread exited between the listing and the read
    assert remote.has_child_processes(process) is False
    (process / "task" / "4244").mkdir()
    (process / "task" / "4244" / "children").write_text("5000 ")
    assert remote.has_child_processes(process) is True
    with pytest.raises(FileNotFoundError):
        remote.has_child_processes(tmp_path / "proc" / "4999")


def test_reservation_collision_cleanup_preserves_existing_release(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setattr(Path, "home", lambda: home)
    remote.main({"operation": "reserve", "token": TOKEN, "reservation": "a" * 32})
    with pytest.raises(ValueError, match="another attempt"):
        remote.main({"operation": "cleanup", "token": TOKEN, "reservation": "b" * 32})
    assert (home / ".local/share/dgx-monarch/releases" / TOKEN / "site").is_dir()


def test_local_release_copy_never_uses_ssh_or_rsync(tmp_path, monkeypatch):
    import subprocess

    from dgx_monarch.cli.update_release import ReleaseManager, ReleaseMetadata, ReleaseSlot

    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setattr(Path, "home", lambda: home)
    monkeypatch.setattr(install.lifecycle, "_is_local", lambda _: True)
    host = HostConfig(name="localhost", address="tcp://127.0.0.1:26600")
    config = ClusterConfig(hosts=[host])
    root = tmp_path / "stage"
    (root / "site/dgx_monarch").mkdir(parents=True)
    (root / "site/dgx_monarch/__init__.py").write_text("test source")
    slot = ReleaseSlot(TOKEN, root, root / "site", ReleaseMetadata("1" * 40, "1.0", "0.6.0", "a" * 64, "b" * 64))
    def command(*_args, **_kwargs):
        raise AssertionError("local staging must not call SSH or rsync")
    manager = ReleaseManager(config, command_runner=command, host_runner=lambda *_: subprocess.CompletedProcess([], 0, "RESERVED", ""))
    monkeypatch.setattr(manager, "_host_release_matches", lambda *_: True)
    manager._stage_host(host, slot)
    target = home / ".local/share/dgx-monarch/releases" / TOKEN / "site/dgx_monarch/__init__.py"
    assert target.read_text() == "test source"


def test_stop_refuses_replaced_worker_before_service_command(layout, monkeypatch):
    import subprocess

    _, _, _, _, request = layout
    monkeypatch.setattr(remote, "snapshot", lambda *_: {**request["prior"], "pid": "replacement"})
    def unexpected(*_args, **_kwargs):
        raise AssertionError("replacement Worker must not be stopped")
    monkeypatch.setattr(subprocess, "run", unexpected)
    with pytest.raises(ValueError, match="changed since preflight"):
        remote.main({"operation": "stop", "prior": request["prior"], "python_bin": "/test/python", "address": "tcp://127.0.0.1:26600"})


def test_owned_stop_uses_only_exact_systemd_unit(layout, monkeypatch):
    import subprocess

    _, unit, _, _, request = layout
    monkeypatch.setattr(remote, "snapshot", lambda *_: request["prior"])
    calls = []
    def command(argv, **_kwargs):
        calls.append(argv)
        return subprocess.CompletedProcess(argv, 0)
    monkeypatch.setattr(subprocess, "run", command)
    remote.main({"operation": "stop", "prior": request["prior"], "python_bin": "/test/python", "address": "tcp://127.0.0.1:26600"})
    assert calls == [["systemctl", "--user", "stop", unit.name]]


def test_compensation_restores_unit_after_daemon_reload_failure(layout, monkeypatch, capsys):
    _, unit, _, _, request = layout
    stale = False
    def state(_unit, *, allow_stale=False):
        if stale and not allow_stale:
            raise ValueError("unit overrides or stale manager state")
        return {"MainPID": "0", "ActiveState": "inactive", "SubState": "dead", "Job": ""}
    def failed_reload():
        nonlocal stale
        stale = True
        raise ValueError("unit reload failed")
    monkeypatch.setattr(remote, "unit_state", state)
    monkeypatch.setattr(remote, "reload", failed_reload)
    remote.main(request)
    assert capsys.readouterr().out.strip() == "ACTIVATION_PROBE_PRIOR"
    assert unit.read_bytes() == b"new unit\n"
    def restored_reload():
        nonlocal stale
        assert unit.read_bytes() == b"original unit\n"
        stale = False
    monkeypatch.setattr(remote, "reload", restored_reload)
    remote.main({**request, "operation": "compensate"})
    assert capsys.readouterr().out.strip() == "COMPENSATED"
    assert not stale


@pytest.mark.parametrize("reload_state,allow_stale,accepted", [("yes", True, True), ("yes", False, False), ("no", False, True), ("", True, False), ("unknown", True, False)])
def test_real_unit_state_accepts_stale_only_for_compensation(tmp_path, monkeypatch, reload_state, allow_stale, accepted):
    import subprocess
    unit = tmp_path / "dgxm-worker.service"
    fields = f"FragmentPath={unit}\nDropInPaths=\nNeedDaemonReload={reload_state}\nMainPID=0\nActiveState=inactive\nSubState=dead\nJob=\nControlGroup=\n"
    monkeypatch.setattr(subprocess, "run", lambda *_args, **_kwargs: subprocess.CompletedProcess([], 0, fields, ""))
    if accepted:
        assert remote.unit_state(unit, allow_stale=allow_stale)["NeedDaemonReload"] == reload_state
    else:
        with pytest.raises(ValueError, match="stale manager"):
            remote.unit_state(unit, allow_stale=allow_stale)


@pytest.mark.parametrize(("listed", "accepted"), [
    ("", True),
    ("/usr/lib/systemd/user/service.d/10-timeout-abort.conf", True),
    ("/usr/local/lib/systemd/user/dgxm-worker.service.d/site.conf", True),
    ("/etc/systemd/user/service.d/10-site.conf", False),
    ("/usr/lib/systemd/user/service.d/10-timeout-abort.conf /etc/systemd/user/service.d/10-site.conf", False),
    (None, False),
], ids=["none", "vendor", "local-vendor", "administrator", "vendor-and-administrator", "not-shown"])
def test_the_update_accepts_a_drop_in_the_distribution_ships_and_refuses_any_other(
    tmp_path, monkeypatch, listed, accepted,
):
    """As dgxm up, install-service and guided setup do: one shared tuple of vendor folders."""
    import subprocess

    from dgx_monarch.cli import lifecycle_systemd, setup_services_scripts

    unit = tmp_path / "dgxm-worker.service"
    shown = "" if listed is None else f"DropInPaths={listed}\n"
    fields = f"FragmentPath={unit}\n{shown}NeedDaemonReload=no\nMainPID=0\nActiveState=inactive\nSubState=dead\nJob=\n"
    monkeypatch.setattr(subprocess, "run", lambda *_args, **_kwargs: subprocess.CompletedProcess([], 0, fields, ""))
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path / "no-runtime"))
    if accepted:
        assert remote.unit_state(unit)["DropInPaths"] == listed
    else:
        with pytest.raises(ValueError, match="unit overrides"):
            remote.unit_state(unit)
    assert remote.VENDOR_DROPIN_DIRS == ("/usr/lib/systemd/user/", "/usr/local/lib/systemd/user/")
    assert "/usr/lib/systemd/user/*|/usr/local/lib/systemd/user/*)" in lifecycle_systemd.manager_unit_check_shell(
        refuse_dropins=True)
    assert repr(remote.VENDOR_DROPIN_DIRS) in setup_services_scripts.build_ownership_script(
        sys.executable, "tcp://192.0.2.10:26600", 1, local_source=True)


@pytest.mark.parametrize("after_stop", ["failed", "inactive"])
def test_a_stop_that_left_the_unit_failed_is_cleared_and_confirmed(tmp_path, monkeypatch, after_stop):
    """Whichever state systemd leaves after a stop, a unit with nothing running reads as stopped."""
    import subprocess
    unit = tmp_path / "dgxm-worker.service"
    state = {"active": after_stop}
    calls: list[list[str]] = []

    def run(argv, *_args, **_kwargs):
        calls.append(list(argv))
        if argv[:3] == ["systemctl", "--user", "reset-failed"]:
            state["active"] = "inactive"
            return subprocess.CompletedProcess(argv, 0, "", "")
        sub = "failed" if state["active"] == "failed" else "dead"
        fields = (f"FragmentPath={unit}\nDropInPaths=\nNeedDaemonReload=no\nMainPID=0\n"
                  f"ActiveState={state['active']}\nSubState={sub}\nJob=\nControlGroup=\n")
        return subprocess.CompletedProcess(argv, 0, fields, "")

    monkeypatch.setattr(subprocess, "run", run)
    remote.stopped(unit)
    resets = [call for call in calls if call[:3] == ["systemctl", "--user", "reset-failed"]]
    assert len(resets) == (1 if after_stop == "failed" else 0)


def test_a_failed_unit_that_will_not_clear_is_not_a_confirmed_stop(tmp_path, monkeypatch):
    import subprocess
    unit = tmp_path / "dgxm-worker.service"
    fields = (f"FragmentPath={unit}\nDropInPaths=\nNeedDaemonReload=no\nMainPID=0\n"
              "ActiveState=failed\nSubState=failed\nJob=\nControlGroup=\n")
    monkeypatch.setattr(subprocess, "run", lambda argv, *_a, **_k: subprocess.CompletedProcess(
        argv, 1 if "reset-failed" in argv else 0, fields, ""))
    with pytest.raises(ValueError, match="stays failed"):
        remote.stopped(unit)


def test_hardened_remote_legacy_home_specifier_is_recognized(monkeypatch):
    host = HostConfig(name="peer", address="tcp://192.0.2.10:26600")
    config = ClusterConfig(hosts=[host], python_bin="~/venv/bin/python")
    monkeypatch.setattr(install.lifecycle, "_is_local", lambda _: False)
    site = "/home/user/.local/share/dgx-monarch/src"
    dependencies = "/home/user/venv/lib/python3.12/site-packages"
    unit = hardened_worker_unit(config, host, source="%h/.local/share/dgx-monarch/src", site_packages=dependencies, home="/home/user", user="user") + "\n\n"
    row = {"unit": base64.b64encode(unit.encode()).decode(), "sha256": hashlib.sha256(unit.encode()).hexdigest(), "site": site, "site_packages": dependencies, "home": "/home/user", "user": "user", "live": {"kind": "directory", "target": ""}}
    assert install.recognized_unit(config, host, row)
    unit = unit.replace("KillMode=control-group", "KillMode=process")
    row.update(unit=base64.b64encode(unit.encode()).decode(), sha256=hashlib.sha256(unit.encode()).hexdigest())
    assert not install.recognized_unit(config, host, row)


def _system_python_literals(module) -> int:
    """String constants that hold the path, alone or inside a longer string."""
    tree = ast.parse(Path(module.__file__).read_text(encoding="utf-8"))
    return sum(isinstance(node, ast.Constant) and isinstance(node.value, str)
               and "/usr/bin/python3" in node.value for node in ast.walk(tree))


def _system_python_renders(generation) -> dict[str, str]:
    """The seven system-Python commands, rendered at call time."""
    host = HostConfig(name="peer", address="tcp://192.0.2.10:26600")
    config = ClusterConfig(hosts=[host], python_bin="~/venv/bin/python")
    scripts: list[str] = []

    def run(_config, _host, script, _timeout):
        scripts.append(script)
        raise OSError("transport stand-in")

    assert install.start_prior_installation(config, host, TOKEN, {}, run, "", TOKEN) is install.Certainty.UNKNOWN
    return {
        "prestart": " ".join(generation.generation_prestart_argv()),
        "quarantine": " ".join(generation.generation_quarantine_argv(TOKEN, "pattern", "systemd", "dgxm-worker.service")),
        "invalidate command": generation.invalidate_generation_command_shell(),
        "invalidate shell": generation.invalidate_generation_shell(),
        "installation": install.installation_script({"operation": "snapshot"}),
        "prior start": scripts[0],
        "retire": install.retire_script(config, host, TOKEN, {}),
    }


def test_every_system_python_site_uses_the_one_constant():
    """The seven system-Python commands take their interpreter from SYSTEM_PYTHON."""
    from dgx_monarch.cli import lifecycle_generation as generation

    python = generation.SYSTEM_PYTHON
    assert python == "/usr/bin/python3"
    # The only string literal left is the constant itself; comments do not count.
    assert _system_python_literals(generation) == 1
    assert _system_python_literals(install) == 0
    assert generation.generation_prestart_argv()[0] == python
    assert generation.generation_quarantine_argv(TOKEN, "pattern", "systemd", "dgxm-worker.service")[0] == python
    assert generation.invalidate_generation_command_shell().startswith(python + " -I -S -B -c ")
    assert f"\n{python} -I -S -B -c " in generation.invalidate_generation_shell()
    assert f"\n{python} -I -S -B - <<'DGXM_INSTALLATION'\n" in install.installation_script({"operation": "snapshot"})
    host = HostConfig(name="peer", address="tcp://192.0.2.10:26600")
    config = ClusterConfig(hosts=[host], python_bin="~/venv/bin/python")
    scripts: list[str] = []

    def run(_config, _host, script, _timeout):
        scripts.append(script)
        raise OSError("transport stand-in")

    assert install.start_prior_installation(config, host, TOKEN, {}, run, "", TOKEN) is install.Certainty.UNKNOWN
    assert f"\n{python} -I -S -B - <<'DGXM_PRIOR_START'\n" in scripts[0]
    assert f"\n{python} -I -S -B - <<'DGXM_RETIRE'\n" in install.retire_script(config, host, TOKEN, {})


def test_every_system_python_site_reads_the_constant_when_it_renders(monkeypatch):
    """A site that spells the path inside a longer string renders the same
    bytes as one that reads the constant, so the rendered checks above cannot
    tell them apart. A stand-in value can: each of the seven commands must carry
    it and no copy of the real path."""
    from dgx_monarch.cli import lifecycle_generation as generation

    sentinel = "/opt/sentinel/python3"
    monkeypatch.setattr(generation, "SYSTEM_PYTHON", sentinel)
    monkeypatch.setattr(install, "SYSTEM_PYTHON", sentinel)
    rendered = _system_python_renders(generation)
    assert rendered["prestart"].startswith(sentinel + " -I -S -B -c ")
    assert rendered["quarantine"].startswith(sentinel + " -I -S -B -c ")
    assert rendered["invalidate command"].startswith(sentinel + " -I -S -B -c ")
    assert f"\n{sentinel} -I -S -B -c " in rendered["invalidate shell"]
    assert f"\n{sentinel} -I -S -B - <<'DGXM_INSTALLATION'\n" in rendered["installation"]
    assert f"\n{sentinel} -I -S -B - <<'DGXM_PRIOR_START'\n" in rendered["prior start"]
    assert f"\n{sentinel} -I -S -B - <<'DGXM_RETIRE'\n" in rendered["retire"]
    assert [site for site, text in rendered.items() if "/usr/bin/python3" in text] == []


@pytest.mark.parametrize("module", [retire_remote, proof], ids=["removal", "proof"])
def test_the_shipped_retire_module_is_standard_library_and_python_39(module):
    """It runs on the host's system interpreter inside the installation helper, never in the package."""
    source = Path(module.__file__).read_text(encoding="utf-8")
    tree = ast.parse(source, feature_version=(3, 9))
    roots = {alias.name.split(".")[0] for node in ast.walk(tree) if isinstance(node, ast.Import) for alias in node.names}
    roots |= {node.module.split(".")[0] for node in ast.walk(tree) if isinstance(node, ast.ImportFrom) and node.level == 0 and node.module}
    assert not roots - sys.stdlib_module_names - {"__future__"}
    assert not [node for node in ast.walk(tree) if isinstance(node, ast.ImportFrom) and node.level]


def test_generation_prestart_line_keeps_its_installed_bytes():
    """Installed Worker units carry this exact ExecStartPre= line, and update
    recognizes an installed unit only by its exact bytes (recognized_unit). A
    change to the interpreter or the helper source needs a reviewed migration."""
    from dgx_monarch.cli.lifecycle_generation import systemd_generation_invalidator

    line = systemd_generation_invalidator()
    assert line.startswith('ExecStartPre="/usr/bin/python3" "-I" "-S" "-B" "-c" ')
    assert hashlib.sha256(line.encode()).hexdigest() == (
        "c9f3ffe04811ad4450b116f1aec8c49445580b8877215be085553397799bc077")


def test_prior_start_payload_runs_the_generation_library_without_its_dispatch():
    from dgx_monarch.cli import lifecycle_generation as generation

    assert generation._GENERATION_HELPER == generation._GENERATION_LIBRARY + generation._GENERATION_DISPATCH
    assert generation._GENERATION_DISPATCH.startswith("operation=sys.argv[1]\n")
    assert "sys.argv" not in generation._GENERATION_LIBRARY
    host = HostConfig(name="peer", address="tcp://192.0.2.10:26600")
    config = ClusterConfig(hosts=[host], python_bin="~/venv/bin/python")
    scripts: list[str] = []

    def run(_config, _host, script, _timeout):
        scripts.append(script)
        raise OSError("transport stand-in")

    install.start_prior_installation(config, host, TOKEN, {}, run, "", TOKEN)
    payload = scripts[0].split("<<'DGXM_PRIOR_START'\n", 1)[1].rsplit("DGXM_PRIOR_START\n", 1)[0]
    compile(payload, "prior-start", "exec", dont_inherit=True)
    # The frozen library plus the fixes the operations runner applies after it.
    assert generation._OPERATIONS_LIBRARY.startswith(generation._GENERATION_LIBRARY)
    assert "exec(" + repr(generation._OPERATIONS_LIBRARY) + ", generation_api)" in payload
    assert "operation=sys.argv[1]" not in payload
