"""Guided setup takes back the Worker service it started, and says what it refused or had to leave.

The real scripts run against a home folder, a process list and service
commands of their own; no service manager is asked.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path

import pytest

from dgx_monarch.cli import setup_services_platform as platform
from dgx_monarch.cli import setup_services_report as report
from dgx_monarch.cli import setup_services_scripts as scripts
from dgx_monarch.cli.setup_services import (
    ActivitySnapshot,
    ServiceCertainty,
    SetupServiceRequest,
    SetupServiceResult,
    compensate_setup_services,
    execute_setup_services,
)
from dgx_monarch.config import ClusterConfig, HostConfig
from test_setup_services_scripts import (
    TOKEN,
    UPDATE_TOKEN,
    _activate,
    _generation_path,
    _generation_payload,
    _machine,
    _prepare,
    _run,
    _stage,
)

LATER = "s-" + "f" * 16
_LISTEN_WAIT = "deadline=time.monotonic()+20; identity=started_identity()"
Machine = tuple[dict[str, str], str, str, Path]


def _paths(env: dict[str, str]) -> tuple[Path, Path, Path]:
    home = Path(env["HOME"])
    units = home / ".config/systemd/user"
    return units / "dgxm-worker.service", units / "default.target.wants/dgxm-worker.service", (
        home / ".local/share/dgx-monarch/src")


def _front(root: Path, env: dict[str, str], *, start: str = "") -> dict[str, str]:
    """Put a systemctl in front whose start runs ``start`` after the unit's prestart; it also knows disable."""
    front = root / "front"
    front.mkdir()
    usual = shutil.which("systemctl", path=env["PATH"])
    wrapper = front / "systemctl"
    started = f""" *" start "*)
  /usr/bin/flock --nonblock "$HOME/.local/state/dgx-monarch/worker-generation.lock" \\
   /usr/bin/rm -f -- "$HOME/.local/state/dgx-monarch/worker-generation" || exit 1
  {start};;
""" if start else ""
    wrapper.write_text(f"""#!/bin/sh
case " $* " in
{started} *" disable --now "*)
  "{usual}" --user stop dgxm-worker.service
  rm -- "$HOME/.config/systemd/user/default.target.wants/dgxm-worker.service";;
 *) exec "{usual}" "$@";;
esac
""", encoding="utf-8")
    wrapper.chmod(0o700)
    return dict(env, PATH=f"{front}:{env['PATH']}", DGXM_TEST_STATE_FILE=str(root / "manager-state"),
                DGXM_TEST_STOP_COUNT=str(root / "stops"))


# A loop that dies at once, which systemd starts again every three seconds, and one that never listens.
_NEVER_UP = {"crashes": 'printf activating > "$DGXM_TEST_STATE_FILE"', "never-listens": '"$DGXM_TEST_HELPER" start'}


def _request(machine: Machine) -> SetupServiceRequest:
    _env, digest, address, candidate = machine
    config = ClusterConfig(hosts=(HostConfig("node-1", address),), python_bin=sys.executable)
    return SetupServiceRequest(config, candidate, digest, True, True)


def _setup(
    machine: Machine, env: dict[str, str], token: str, *, local: bool,
    before: Callable[[str], None] = lambda _script: None,
) -> SetupServiceResult:
    """One whole service step of ``dgxm setup --apply --install-service --start-worker-service``."""
    request = _request(machine)

    def on_host(_config: object, _host: object, script: str, _timeout: int = 60) -> subprocess.CompletedProcess[str]:
        before(script)
        if "DGXM_TEST_STATE_FILE" in env:
            script = script.replace(_LISTEN_WAIT, _LISTEN_WAIT.replace("+20", "+.5"))
        return _run(script, env)

    def copy(argv: object, **_kwargs: object) -> subprocess.CompletedProcess[str]:
        package = Path(env["HOME"]) / scripts.release_rel(token, 1) / "site/dgx_monarch"
        shutil.copytree(request.source_root, package, dirs_exist_ok=True,
                        ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo"))
        for folder in (package, *(path for path in package.rglob("*") if path.is_dir())):
            folder.chmod(0o700)
        return subprocess.CompletedProcess(["rsync"], 0, "", "")

    return execute_setup_services(request, ops=platform.SystemSetupServiceOps(
        request, command_runner=copy, host_runner=on_host, local_detector=lambda _host: local,
        token_factory=lambda: token, activity_probe=lambda: ActivitySnapshot(False, False, 0)))


def _by_hand(err: str) -> str:
    return "\n".join(line.strip() for line in err.splitlines() if line.startswith("    "))


@pytest.mark.parametrize("local", [False, True], ids=["copied-source", "checkout"])
@pytest.mark.parametrize("failure", sorted(_NEVER_UP))
def test_setup_takes_back_a_worker_that_never_came_up(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], failure: str, local: bool,
) -> None:
    """The start removed the marker, so the unit itself shows whose it is; a second setup then works."""
    machine = _machine(tmp_path, local=local)
    env = machine[0]
    failing = _front(tmp_path, env, start=_NEVER_UP[failure])

    result = _setup(machine, failing, TOKEN, local=local)

    out, err = capsys.readouterr()
    assert (result.code, result.compensated) == ("activation_unknown", True), err
    assert (tmp_path / "stops").read_text() == "x"
    assert not any(os.path.lexists(path) for path in (*_paths(env), _generation_path(env)))
    assert "node-1: the new Worker did not start, or did not listen in time. Setup takes it back." in err
    assert "journalctl --user -u dgxm-worker.service" in err and _by_hand(err) == ""
    assert "node-1" not in out

    again = _setup(machine, env, LATER, local=local)
    assert again.certainty is ServiceCertainty.SUCCEEDED, capsys.readouterr().err
    assert all(os.path.lexists(path) for path in _paths(env))


def _started(root: Path, how: str = "", *, cut: tuple[str, str] | None = None) -> tuple[dict[str, str], str]:
    """A host after the activation asked for the start; ``cut`` ends the script at that place."""
    env, digest, address, _candidate = _prepare(root, local=False)
    env = _front(root, env, start=_NEVER_UP.get(how, ""))
    script = scripts.build_activate_script(
        sys.executable, TOKEN, 1, digest, "[Unit]\nDescription=test\n[Service]\nExecStart=/bin/true\n", address,
        start_service=True)
    if how:
        script = script.replace(_LISTEN_WAIT, _LISTEN_WAIT.replace("+20", "+.5"))
    if cut is not None:
        assert script.count(cut[0]) == 1
        script = script.replace(*cut)
    left = _run(script, env)
    assert left.returncode == (9 if cut else {"crashes": 38, "never-listens": 41, "": 0}[how]), left.stderr
    if not how and (Path(env["DGXM_TEST_PROC"]) / "123").is_dir():
        table, deadline = Path(env["DGXM_TEST_PROC"]) / "net/tcp", time.monotonic() + 10
        while len(table.read_text().splitlines()) < 2 and time.monotonic() < deadline:
            time.sleep(0.02)
    return env, digest


def _crashed(root: Path) -> tuple[dict[str, str], str]:
    """The unit is there, its Worker died at the start, and systemd waits to start it again."""
    env, digest = _started(root, "crashes")
    assert not os.path.lexists(_generation_path(env))
    return env, digest


def _restarted_by_somebody(env: dict[str, str]) -> None:
    """``systemctl --user restart``: the prestart removes the marker, and a healthy Worker listens again."""
    subprocess.run([env["DGXM_TEST_HELPER"], "stop"], env=env, check=True)
    _generation_path(env).unlink(missing_ok=True)
    for step in ("start", "listen"):
        subprocess.run([env["DGXM_TEST_HELPER"], step], env=env, check=True)


def _record(env: dict[str, str]) -> Path:
    return Path(env["HOME"]) / f".local/state/dgx-monarch/setup/{TOKEN}-1/start.json"


def _seen(env: dict[str, str]) -> dict[str, tuple[int, object]]:
    """The unit, both links, the marker and the record, as an undo that touches nothing leaves them."""
    seen: dict[str, tuple[int, object]] = {}
    for path in (*_paths(env), _generation_path(env), _record(env)):
        if os.path.lexists(path):
            value = os.readlink(path) if path.is_symlink() else None if path.is_dir() else path.read_bytes()
            seen[str(path)] = (path.lstat().st_ino, value)
    return seen


def _assert_untouched(root: Path, env: dict[str, str], digest: str) -> None:
    before = _seen(env)
    assert _undo(env, digest) == "UNKNOWN"
    assert _seen(env) == before
    assert not (root / "stops").exists()
    assert not _record(env).with_name("stop-intent.json").exists()


def _undo(env: dict[str, str], digest: str) -> str:
    return _run(scripts.build_compensate_script(sys.executable, TOKEN, 1, digest), env).stdout.strip()


def _again(path: Path) -> None:
    """The same thing once more at the same place, made by somebody else."""
    if path.is_symlink():
        target = os.readlink(path)
        path.unlink()
        path.symlink_to(target)
    else:
        text = path.read_text()
        path.unlink()
        path.write_text(text)


@pytest.mark.parametrize("change", [
    "unit-edited", "unit-again", "unit-linked", "unit-other", "enable-again", "enable-gone", "source-again",
    "source-gone", "not-reloaded", "drop-in", "other-file-loaded", "marker-of-an-update", "marker-garbage",
    "marker-open", "marker-folder", "record-gone", "record-garbage", "record-of-another-run", "record-linked",
])
def test_without_a_marker_anything_not_exactly_as_written_stays_untouched(tmp_path: Path, change: str) -> None:
    env, digest = _crashed(tmp_path)
    unit, enable, source = _paths(env)
    marker, record = _generation_path(env), _record(env)
    what, _, how = change.partition("-")
    path = {"unit": unit, "enable": enable, "source": source, "record": record}.get(what, unit)
    if how == "edited":
        with unit.open("a") as out:
            out.write("# mine\n")
    elif how == "again":
        _again(path)
    elif how == "gone":
        path.unlink()
    elif how == "linked":
        path.rename(tmp_path / "moved")
        path.symlink_to(tmp_path / "moved")
    elif change == "unit-other":
        unit.unlink()
        unit.write_text("[Service]\nExecStart=/bin/false\n")
    elif change == "drop-in":
        env["DGXM_TEST_DROPIN_PATHS"] = "/etc/systemd/user/dgxm-worker.service.d/site.conf"
    elif change == "other-file-loaded":
        env["DGXM_TEST_FRAGMENT"] = "/etc/systemd/user/dgxm-worker.service"
    elif change == "not-reloaded":
        (Path(env["HOME"]) / ".unit-changed-since-load").touch()
    elif change == "marker-folder":
        marker.mkdir()
    elif what == "marker":
        marker.write_text({"of-an-update": _generation_payload(UPDATE_TOKEN, 123, 777), "garbage": "?",
                           "open": _generation_payload(TOKEN, 0, 0)}[how], encoding="ascii")
        marker.chmod(0o644 if how == "open" else 0o600)
    elif change == "record-garbage":
        record.write_text("{")
    else:
        assert change == "record-of-another-run"
        record.write_text(record.read_text().replace(TOKEN, LATER))

    _assert_untouched(tmp_path, env, digest)


@pytest.mark.parametrize("running", [False, True], ids=["installed-only", "started-by-hand"])
def test_an_install_without_a_start_and_without_a_marker_stays_untouched(tmp_path: Path, running: bool) -> None:
    env, digest, _address, _candidate = _stage(tmp_path, start=False, local=False)
    env["DGXM_TEST_STOP_COUNT"] = str(tmp_path / "stops")
    assert not _record(env).exists()
    if running:
        _restarted_by_somebody(env)
    else:
        _generation_path(env).unlink()

    _assert_untouched(tmp_path, env, digest)


def test_a_worker_somebody_restarted_after_its_start_was_proven_keeps_running(tmp_path: Path) -> None:
    """The marker is gone here too, but the loop works and is no longer this run's to stop."""
    env, digest = _started(tmp_path)
    _restarted_by_somebody(env)

    _assert_untouched(tmp_path, env, digest)

    assert (Path(env["DGXM_TEST_PROC"]) / "123").is_dir()


@pytest.mark.parametrize("module", ["dgx_monarch.cli.worker_loop", "http.server"], ids=["loop", "program"])
@pytest.mark.parametrize("when", ["before-setup", "after-the-first-checks"])
def test_a_port_that_is_already_held_is_refused_before_anything_is_installed(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], when: str, module: str,
) -> None:
    """On the ordinary path no unit is there that could retry: setup asks systemd for no start."""
    machine = _machine(tmp_path, local=False)
    env = _front(tmp_path, machine[0], start=f"touch {tmp_path}/asked; false")
    if when == "before-setup":
        _port_held(env, module)

    def held(script: str) -> None:
        if when != "before-setup" and "print('PUBLISHED')" in script:
            _port_held(env, module)

    result = _setup(machine, env, TOKEN, local=False, before=held)

    assert result.code == ("ownership_conflict" if when == "before-setup" else "activation_unknown")
    assert result.compensated is True
    assert not (tmp_path / "asked").exists() and not (tmp_path / "stops").exists()
    assert not any(os.path.lexists(path) for path in _paths(env))
    assert (Path(env["DGXM_TEST_PROC"]) / "88").is_dir()
    if when != "before-setup":
        assert "a program that listens on the Worker's port appeared after the check" in capsys.readouterr().err


_ASKED, _PROVEN = " record_start('asked')\n", " record_start('proven')\n"
_ENDS = {
    "before-the-record": (_ASKED, " raise SystemExit(9)\n"),
    "after-the-record": (_ASKED, _ASKED + " raise SystemExit(9)\n"),
    "after-the-start": (" if row is None or row.returncode: raise SystemExit(36)\n", " raise SystemExit(9)\n"),
    "after-the-proof": (_PROVEN, " raise SystemExit(9)\n"),
    "inside-the-record": (" os.replace(txn/'start.tmp',txn/'start.json')\n",
                          " if state=='proven': raise SystemExit(9)\n os.replace(txn/'start.tmp',txn/'start.json')\n"),
    "before-the-marker": (_PROVEN, _PROVEN + " raise SystemExit(9)\n"),
    "after-the-marker": ("\n if (started_identity()!=identity or",
                         "\n raise SystemExit(9)\n if (started_identity()!=identity or"),
}


@pytest.mark.parametrize("end", list(_ENDS))
def test_an_activation_that_ends_between_two_steps_is_undone_or_left_whole(tmp_path: Path, end: str) -> None:
    """Only a start that is proven but has no marker yet cannot be told from a restart, and stays."""
    env, digest = _started(tmp_path, cut=_ENDS[end])
    if end == "before-the-marker":
        _assert_untouched(tmp_path, env, digest)
        return
    assert _undo(env, digest) == "COMPENSATED"
    assert not (Path(env["DGXM_TEST_PROC"]) / "123").exists()
    assert not any(os.path.lexists(path) for path in (*_paths(env), _generation_path(env)))
    cleaned = _run(scripts.build_cleanup_script(sys.executable, TOKEN, 1, digest), env)
    assert cleaned.stdout.strip() == "CLEANED", cleaned.stderr


@pytest.mark.parametrize("end", ["before-the-marker", "after-the-marker"])
def test_a_restart_after_a_proven_start_is_safe_wherever_the_activation_ended(tmp_path: Path, end: str) -> None:
    env, digest = _started(tmp_path, cut=_ENDS[end])
    _restarted_by_somebody(env)

    _assert_untouched(tmp_path, env, digest)


def _port_held(env: dict[str, str], module: str) -> Path:
    """A process of this account that systemd did not start listens on the Worker's address."""
    proc = Path(env["DGXM_TEST_PROC"])
    by_hand = proc / "88"
    (by_hand / "fd").mkdir(parents=True)
    (by_hand / "fd/7").symlink_to("socket:[43]")
    argv = ["python", "-m", module, "--address", env["DGXM_TEST_ADDRESS"], ""]
    (by_hand / "cmdline").write_bytes("\0".join(argv).encode())
    (by_hand / "environ").write_bytes(b"A=1\0")
    port = int(env["DGXM_TEST_ADDRESS"].rsplit(":", 1)[1])
    (proc / "net/tcp").write_text(f"header\n 0: 0100007F:{port:04X} 00000000:0000 0A 0 0 0 0 0 43\n")
    return by_hand


@pytest.mark.parametrize("other", ["loop", "loop-while-ours-runs", "program"])
def test_without_a_marker_the_unit_stays_while_something_else_holds_the_port(tmp_path: Path, other: str) -> None:
    """It took the port between the last check and the start (the next test): neither side is touched."""
    env, digest = _crashed(tmp_path)
    if other == "loop-while-ours-runs":
        (tmp_path / "manager-state").unlink()
        subprocess.run([env["DGXM_TEST_HELPER"], "start"], env=env, check=True)
    by_hand = _port_held(env, "http.server" if other == "program" else "dgx_monarch.cli.worker_loop")

    _assert_untouched(tmp_path, env, digest)

    assert by_hand.is_dir()


@pytest.mark.parametrize("state", ["restarting", "running", "stopped"])
def test_without_a_marker_the_unit_as_written_goes_in_every_state(tmp_path: Path, state: str) -> None:
    """A drop-in of the distribution itself does not make the unit somebody else's."""
    env, digest = _crashed(tmp_path)
    env["DGXM_TEST_DROPIN_PATHS"] = "/usr/lib/systemd/user/service.d/10-timeout-abort.conf"
    if state != "restarting":
        (tmp_path / "manager-state").unlink()
    if state == "running":
        subprocess.run([env["DGXM_TEST_HELPER"], "start"], env=env, check=True)

    assert _undo(env, digest) == "COMPENSATED"

    assert not (Path(env["DGXM_TEST_PROC"]) / "123").exists()
    assert not any(os.path.lexists(path) for path in _paths(env))
    cleaned = _run(scripts.build_cleanup_script(sys.executable, TOKEN, 1, digest), env)
    assert cleaned.stdout.strip() == "CLEANED", cleaned.stderr


@pytest.mark.parametrize("change", ["marker", "reload"])
def test_without_a_marker_a_change_between_the_two_looks_stops_nothing(tmp_path: Path, change: str) -> None:
    env, digest = _crashed(tmp_path)
    marker = _generation_path(env)
    payload = tmp_path / "payload"
    payload.write_text(_generation_payload(UPDATE_TOKEN, 123, 777), encoding="ascii")
    act = (f"cp -- {payload} {marker}; chmod 600 {marker}" if change == "marker"
           else 'touch "$HOME/.unit-changed-since-load"')
    hook = tmp_path / "show-hook"
    # The third question is the last of the first look, which has read the marker and the reload
    # mark by then: only the look right before the stop can see the change.
    hook.write_text(f'#!/bin/sh\nprintf x >> {tmp_path}/shows\n[ "$(cat {tmp_path}/shows)" != xxx ] || {{ {act}; }}\n')
    hook.chmod(0o700)
    env["DGXM_TEST_SHOW_HOOK"] = str(hook)

    assert _undo(env, digest) == "UNKNOWN"

    assert len((tmp_path / "shows").read_text()) >= 3
    assert not (tmp_path / "stops").exists() and all(os.path.lexists(path) for path in _paths(env))


def test_an_undo_without_a_marker_cut_off_after_its_stop_is_finished_by_the_next(tmp_path: Path) -> None:
    env, digest = _crashed(tmp_path)
    script = scripts.build_compensate_script(sys.executable, TOKEN, 1, digest)
    cut = script.replace("\nworker,actors,any_worker,pid=processes(fields)\n", "\nraise SystemExit(9)\n", 1)
    assert cut != script and _run(cut, env).returncode == 9
    assert all(os.path.lexists(path) for path in _paths(env))

    assert _undo(env, digest) == "COMPENSATED"

    assert (tmp_path / "stops").read_text() == "x"
    assert not any(os.path.lexists(path) for path in _paths(env))


@pytest.mark.parametrize("held", ["for-a-moment", "all-the-time"])
def test_the_undo_waits_only_a_moment_for_the_lock_of_the_marker(tmp_path: Path, held: str) -> None:
    """The prestart of a crashing loop holds it briefly every few seconds; that must not end the undo."""
    env, digest = _crashed(tmp_path)
    lock = Path(env["HOME"]) / ".local/state/dgx-monarch/worker-generation.lock"
    holder = _hold(lock, tmp_path, 1 if held == "for-a-moment" else 60)
    try:
        if held == "for-a-moment":
            assert _undo(env, digest) == "COMPENSATED"
        else:
            _assert_untouched(tmp_path, env, digest)
    finally:
        holder.terminate()
        holder.wait(timeout=10)


@pytest.mark.parametrize("local", [False, True], ids=["copied-source", "checkout"])
def test_what_setup_must_leave_comes_with_the_commands_that_remove_it(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], local: bool,
) -> None:
    machine = _machine(tmp_path, local=local)
    env = machine[0]
    unit, enable, source = _paths(env)
    failing = _front(tmp_path, env, start=_NEVER_UP["crashes"])

    def edited(script: str) -> None:
        if "print('COMPENSATED')" in script:
            with unit.open("a") as out:
                out.write("# mine\n")

    result = _setup(machine, failing, TOKEN, local=local, before=edited)

    err = capsys.readouterr().err
    assert (result.code, result.compensated) == ("activation_unknown", False)
    assert not (tmp_path / "stops").exists() and all(os.path.lexists(path) for path in (unit, enable, source))
    commands = _by_hand(err)
    assert err.count("node-1: setup could not prove") == 1 and len(commands.splitlines()) == 2
    # A second try at the undo ends the same way, and does not say it all again.
    assert compensate_setup_services(_request(machine), result).compensated is False
    assert capsys.readouterr().err == ""

    # On a unit and a link of somebody else the same commands do nothing.
    mine, target = unit.read_text(), os.readlink(source)
    unit.write_text(mine.replace(TOKEN, LATER))
    source.unlink()
    source.symlink_to("releases/else/site")
    subprocess.run(["bash", "-c", commands], env=failing, check=False)
    assert not (tmp_path / "stops").exists() and all(os.path.lexists(path) for path in (unit, enable, source))

    unit.write_text(mine)
    source.unlink()
    source.symlink_to(target)
    assert subprocess.run(["bash", "-c", commands], env=failing, check=False).returncode == 0
    assert (tmp_path / "stops").read_text() == "x"
    assert not any(os.path.lexists(path) for path in (unit, enable, source))
    again = _setup(machine, env, LATER, local=local)
    assert again.certainty is ServiceCertainty.SUCCEEDED, capsys.readouterr().err


def test_an_interrupted_cleanup_still_gives_the_commands_for_what_setup_left(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    machine = _machine(tmp_path, local=False)
    env = machine[0]

    def ended(script: str) -> None:
        if "print('COMPENSATED')" in script:
            with _paths(env)[0].open("a") as out:
                out.write("# mine\n")
        if "return 'CLEANED'" in script:
            raise KeyboardInterrupt

    result = _setup(machine, _front(tmp_path, env, start=_NEVER_UP["crashes"]), TOKEN, local=False, before=ended)

    assert isinstance(result.interruption, KeyboardInterrupt) and result.compensated is False
    err = capsys.readouterr().err
    assert err.count("node-1: setup could not prove") == 1 and len(_by_hand(err).splitlines()) == 2


def _loop_nobody_knows(env: dict[str, str]) -> None:
    """A Worker loop that only the process list shows; systemd did not start it."""
    other = Path(env["DGXM_TEST_PROC"]) / "77"
    other.mkdir()
    (other / "cmdline").write_bytes(b"python\0-m\0dgx_monarch.cli.worker_loop\0")
    (other / "environ").write_bytes(b"A=1\0")


def _hold(lock: Path, root: Path, seconds: int) -> subprocess.Popen[bytes]:
    holder = subprocess.Popen(["flock", "--no-fork", str(lock), "sh", "-c", f"touch {root}/held; exec sleep {seconds}"])
    deadline = time.monotonic() + 10
    while not (root / "held").exists() and time.monotonic() < deadline:
        time.sleep(0.01)
    return holder


def _refusing(root: Path, why: str) -> tuple[Machine, subprocess.Popen[bytes] | None]:
    """A host where the activation must leave for ``why``, all steps before it done."""
    prepared = _prepare(root, local=False)
    env, digest, address, candidate = prepared
    home = Path(env["HOME"])
    txn = home / f".local/state/dgx-monarch/setup/{TOKEN}-1"
    holder = None
    if why == "folder":
        units = home / ".config/systemd/user"
        units.rename(home / "units")
        units.symlink_to(home / "units")
    elif why == "records":
        (txn / "closed.json").write_text("{}")
    elif why in ("busy", "step"):
        lock = home / ".local/state/dgx-monarch/lifecycle.lock" if why == "busy" else txn / "mutation.lock"
        if why == "busy":
            lock.touch(mode=0o600)
        holder = _hold(lock, root, 60)
    elif why == "lock":
        (home / ".local/state/dgx-monarch/lifecycle.lock").mkdir()
    elif why == "manager":
        front = root / "front"
        front.mkdir()
        (front / "systemctl").write_text("#!/bin/sh\nexit 1\n")
        (front / "systemctl").chmod(0o700)
        env = dict(env, PATH=f"{front}:{env['PATH']}")
    elif why == "linger":
        (root / "bin/loginctl").write_text("#!/bin/sh\necho no\n")
    elif why == "present":
        (home / ".local/share/dgx-monarch/src").symlink_to("releases/else/site")
    elif why == "source":
        with (home / scripts.release_rel(TOKEN, 1) / "site/dgx_monarch/__init__.py").open("a") as out:
            out.write("# changed\n")
    elif why == "process":
        _loop_nobody_knows(env)
    elif why == "inspection":
        hidden = Path(env["DGXM_TEST_PROC"]) / "77"
        (hidden / "cmdline").mkdir(parents=True)
    elif why == "marker":
        _generation_path(env).mkdir()
    return (env, digest, address, candidate), holder


@pytest.mark.parametrize(("why", "code"), [
    ("folder", 30), ("records", 32), ("step", 32), ("busy", 32), ("lock", 32), ("manager", 33), ("linger", 33),
    ("present", 33), ("source", 34), ("process", 34), ("inspection", 34), ("marker", 38),
])
def test_an_activation_that_installs_nothing_says_why_and_what_to_do(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], why: str, code: int,
) -> None:
    prepared, holder = _refusing(tmp_path, why)
    try:
        left = _activate(prepared, start=True, local=False)
    finally:
        if holder is not None:
            holder.terminate()
            holder.wait(timeout=10)
    assert left.returncode == code, left.stdout + left.stderr
    assert left.stdout.split()[:2] == ["REFUSED", why]
    unit, enable, source = _paths(prepared[0])
    assert not os.path.lexists(unit) and not os.path.lexists(enable)
    assert os.path.lexists(source) is (why == "present")

    assert report.say_why_not_active("node-1", left) is True
    err = capsys.readouterr().err
    assert err.startswith("  node-1: setup installed no Worker service: ") and err.count("\n") == 1
    assert "rerun setup" in err.lower() and "{" not in err
    if why == "folder":
        assert str(unit.parent) in err


def test_a_folder_name_from_the_host_cannot_steer_the_terminal(capsys: pytest.CaptureFixture[str]) -> None:
    """The path comes from the other host: an escape, a bell or a turned reading direction in it prints as ?."""
    path = "/home/user/a b/\x1b[2J\x9b1m\a\u202e" + "x" * 400
    left = subprocess.CompletedProcess([], 30, f"REFUSED folder 0700 {path}\n", "")

    assert report.say_why_not_active("node-1", left) is True

    err = capsys.readouterr().err
    assert ": /home/user/a b/?[2J?1m??xxx" in err and err.count("x") == 2 * (300 - len("0700 /home/user/a b/?[2J?1m??"))
    assert err.endswith("\n") and err[:-1].isprintable()


def test_every_reason_the_activation_gives_has_its_words() -> None:
    script = scripts.build_activate_script(
        sys.executable, TOKEN, 1, "d" * 64, "[Unit]\n", "tcp://127.0.0.1:28651", start_service=True)
    given = set(re.findall(r"refuse\(\d+,'(\w+)'", script)) | set(re.findall(r" else '(inspection)'\)", script))
    assert given == set(report._REFUSALS)


@pytest.mark.parametrize(("why", "words"), [
    ("linger", 'lingering is not on for this account'), ("process", "a Worker, one of its processes or a program"),
])
def test_a_refusal_keeps_the_outcome_and_installs_nothing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], why: str, words: str,
) -> None:
    """A Worker that appears late is seen when the run's own journal is on disk; the undo removes that."""
    machine = _machine(tmp_path, local=False)
    env = machine[0]
    if why == "linger":
        (tmp_path / "bin/loginctl").write_text("#!/bin/sh\necho no\n")

    def appears(script: str) -> None:
        if why == "process" and "print('PUBLISHED')" in script:
            _loop_nobody_knows(env)

    result = _setup(machine, env, TOKEN, local=False, before=appears)

    out, err = capsys.readouterr()
    assert (result.code, result.certainty, result.compensated) == (
        "activation_unknown", ServiceCertainty.UNKNOWN, True)
    assert f"node-1: setup installed no Worker service: {words}" in err and _by_hand(err) == ""
    assert "node-1" not in out
    assert not any(os.path.lexists(path) for path in (*_paths(env), _generation_path(env), _record(env).parent))


def test_a_refusal_for_somebody_elses_link_gives_no_commands_against_it(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    """The link is there after the last look at the host: it stays, and nothing of this run is left to remove."""
    machine = _machine(tmp_path, local=False)
    source = _paths(machine[0])[2]

    def appears(script: str) -> None:
        if "print('PUBLISHED')" in script:
            source.symlink_to("releases/else/site")

    result = _setup(machine, machine[0], TOKEN, local=False, before=appears)

    err = capsys.readouterr().err
    assert (result.code, result.compensated) == ("activation_unknown", False)
    assert os.readlink(source) == "releases/else/site"
    assert "node-1: setup installed no Worker service: a dgxm-worker.service, its enable link or" in err
    assert _by_hand(err) == "" and "could not prove" not in err
