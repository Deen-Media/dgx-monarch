"""The battery's live state guard: no test writes the operator's Worker, Studio or install state.

The checks below never touch the real folders. Each adds a folder of its own
under tmp_path to the folders the hook refuses, for the length of the check,
reads the refused writes back through ``live_state_guard_writes`` (which clears
them, so the autouse check passes) and confirms nothing reached the folder.
"""
from __future__ import annotations

import contextlib
import json
import os
import subprocess
import sys
import threading
from collections.abc import Iterator
from pathlib import Path

import pytest

from conftest import (
    _OPERATOR_HOME,
    LIVE_STATE_ROOTS,
    REAL_LEDGER,
    REAL_STATE,
    STAND_IN_HOME,
    _entry_mark,
    ledger_names_a_test_process,
    live_state_changes,
    live_state_marks,
)


@contextlib.contextmanager
def _guarded(root: Path) -> Iterator[Path]:
    root.mkdir(parents=True, exist_ok=True)
    LIVE_STATE_ROOTS.append(str(root))
    try:
        yield root
    finally:
        LIVE_STATE_ROOTS.remove(str(root))


def _this_test() -> str:
    return os.environ["PYTEST_CURRENT_TEST"]


def test_the_guarded_folders_are_the_four_of_the_home_the_session_started_with():
    home = _OPERATOR_HOME
    for rel in (".local/state/dgx-monarch", ".config/systemd/user", ".config/dgx-monarch",
                ".local/share/dgx-monarch"):
        assert os.path.join(home, rel) in LIVE_STATE_ROOTS
    assert REAL_STATE == os.path.join(home, ".local/state/dgx-monarch")
    assert REAL_LEDGER == os.path.join(REAL_STATE, "actor-procs.json")


def test_the_session_runs_in_a_private_home_of_its_own():
    """Path.home() is not the operator's: every default under ~ lands in the stand-in."""
    assert Path.home() == Path(STAND_IN_HOME) != Path(_OPERATOR_HOME)
    assert os.path.expanduser("~") == STAND_IN_HOME == os.environ["HOME"]
    info = os.lstat(STAND_IN_HOME)
    assert info.st_uid == os.geteuid() and info.st_mode & 0o077 == 0
    assert not any(name in os.environ for name in
                   ("XDG_CONFIG_HOME", "XDG_STATE_HOME", "XDG_DATA_HOME", "XDG_CACHE_HOME"))
    for rel in (".local/state/dgx-monarch", ".config/systemd/user", ".config/dgx-monarch",
                ".local/share/dgx-monarch"):
        assert not os.path.realpath(Path.home() / rel).startswith(_OPERATOR_HOME + os.sep)
    # A checkout found through the home is the operator's, by a link.
    for name in ("ComfyUI", "monarch-env"):
        real = os.path.join(_OPERATOR_HOME, name)
        if os.path.isdir(real):
            assert os.path.realpath(Path.home() / name) == os.path.realpath(real)
    child = subprocess.run([sys.executable, "-c", "import pathlib; print(pathlib.Path.home())"],
                           capture_output=True, text=True, check=True)
    assert child.stdout.strip() == STAND_IN_HOME


@pytest.mark.parametrize("write", [
    lambda root: (root / "a").write_text("x"),
    lambda root: open(root / "b", "a").close(),
    lambda root: os.close(os.open(root / "c", os.O_CREAT | os.O_WRONLY, 0o600)),
    lambda root: os.mkdir(root / "d"),
    lambda root: os.replace(root.parent / "outside", root / "e"),
    lambda root: os.remove(root / "kept"),
    lambda root: os.chmod(root / "kept", 0o600),
    lambda root: os.symlink("/nonexistent", root / "f"),
], ids=["write_text", "append", "os.open-create", "mkdir", "replace-into", "remove", "chmod", "symlink"])
def test_a_write_in_this_process_is_refused_before_it_happens(tmp_path, live_state_guard_writes, write):
    (tmp_path / "outside").write_text("x")
    (tmp_path / "state" / "kept").parent.mkdir()
    (tmp_path / "state" / "kept").write_text("kept\n")
    (tmp_path / "state" / "kept").chmod(0o644)
    before = sorted(os.listdir(tmp_path / "state"))
    with _guarded(tmp_path / "state") as root, pytest.raises(PermissionError, match="live state"):
        write(root)
    assert sorted(os.listdir(tmp_path / "state")) == before
    assert (tmp_path / "state" / "kept").read_text() == "kept\n"
    assert (tmp_path / "state" / "kept").stat().st_mode & 0o777 == 0o644
    refused = live_state_guard_writes()
    assert len(refused) == 1 and refused[0].startswith(_this_test()), refused


def test_a_read_is_allowed(tmp_path, live_state_guard_writes):
    (tmp_path / "state").mkdir()
    (tmp_path / "state" / "ledger").write_text("{}")
    with _guarded(tmp_path / "state") as root:
        assert (root / "ledger").read_text() == "{}"
        assert os.listdir(root) == ["ledger"]
    assert live_state_guard_writes() == []


def test_a_thread_that_outlives_its_caller_is_refused_and_named(tmp_path, live_state_guard_writes):
    """The measured harm: the ledger tracker, a daemon thread, wrote after HOME came back."""
    errors: list[BaseException] = []

    def tracker() -> None:
        try:
            (tmp_path / "state" / "actor-procs.json").write_text("{}")
        except OSError as exc:
            errors.append(exc)

    with _guarded(tmp_path / "state"):
        thread = threading.Thread(target=tracker, name="dgxm-actor-ledger", daemon=True)
        thread.start()
        thread.join()
    assert len(errors) == 1 and isinstance(errors[0], PermissionError)
    refused = live_state_guard_writes()
    assert len(refused) == 1 and "thread dgxm-actor-ledger" in refused[0]
    assert not (tmp_path / "state" / "actor-procs.json").exists()


def test_a_write_from_another_process_is_found_after_the_fact(tmp_path):
    root = tmp_path / "state"
    (root / "config-locks").mkdir(parents=True)
    (root / "cluster.toml").write_text("x = 1\n")
    marks = live_state_marks([str(root)])
    assert live_state_changes(marks, [str(root)]) == []
    subprocess.run(["sh", "-c", 'touch "$1/new" "$1/config-locks/k.lock"; echo y >> "$1/cluster.toml"', "-",
                    str(root)], check=True)
    assert live_state_changes(marks, [str(root)]) == [
        f"added {root}/new", f"changed {root}", f"changed {root}/cluster.toml", f"changed {root}/config-locks"]


def test_a_folder_another_process_creates_is_found(tmp_path):
    root = tmp_path / "share" / "dgx-monarch"
    marks = live_state_marks([str(root)])
    subprocess.run(["mkdir", "-p", str(root)], check=True)
    assert live_state_changes(marks, [str(root)]) == [f"added {root}"]


def _ledger(path: Path, pid: int) -> None:
    path.write_text(json.dumps({"version": 1, "loop": {"pid": pid, "address": "tcp://127.0.0.1:26600"}}))


def test_a_ledger_that_names_this_process_or_its_child_is_found(tmp_path):
    ledger = tmp_path / "actor-procs.json"
    _ledger(ledger, 1)
    mark = _entry_mark(str(ledger))
    assert ledger_names_a_test_process(str(ledger), mark) is None
    _ledger(ledger, os.getpid())
    assert "this test process" in ledger_names_a_test_process(str(ledger), mark)
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    try:
        _ledger(ledger, child.pid)
        assert "a process this test started" in ledger_names_a_test_process(str(ledger), None)
    finally:
        child.kill()
        child.wait()
    assert "exited during this test" in ledger_names_a_test_process(str(ledger), None)
    # pid 1, alive and no child of this run, is the live Worker's case: not this run's.
    _ledger(ledger, 1)
    assert ledger_names_a_test_process(str(ledger), None) is None
