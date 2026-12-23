"""No command that comes first may leave the Worker lock's folders open to group writes.

Ubuntu gives each account a 0002 umask. The lifecycle lock refuses a group
writable ~/.local, ~/.local/state or ~/.local/state/dgx-monarch, so each case
starts from an empty home under that umask, runs one command's own folder step
and then takes the lock as every Worker command does.
"""
from __future__ import annotations

import ast
import os
import re
import stat
import subprocess
import sys
from pathlib import Path

import pytest

import dgx_monarch
from dgx_monarch.cli import (
    actor_ledger,
    actor_ledger_lock,
    lifecycle,
    lifecycle_managed,
    update_bootstrap,
    update_release_types,
    update_support,
)
from dgx_monarch.cli.lifecycle_lock import locked_script
from dgx_monarch.cli.update_lock import UpdateLock
from dgx_monarch.config import ClusterConfig, HostConfig
from dgx_monarch.studio import store
from dgx_monarch.studio.contracts import StudioError
from dgx_monarch.studio.launch import default_state_dir
from test_comfy_driver_launcher import DESKTOP, _checkout, _fake_python

LOCK_FOLDERS = (".local", ".local/state", ".local/state/dgx-monarch")


@pytest.fixture
def home(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    home.chmod(0o700)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.delenv("XDG_STATE_HOME", raising=False)
    before = os.umask(0o002)
    try:
        yield home
    finally:
        os.umask(before)


def _update_lock(home):
    with UpdateLock(home):
        pass


def _ledger_lock(_home):
    with actor_ledger_lock.writer_lock(actor_ledger.ledger_path()) as held:
        assert held


CREATORS = {
    "Studio's state": lambda home: store.private_directory(default_state_dir()),
    "the update lock": _update_lock,
    "the update worktrees": lambda home: update_support.private_root(
        home / ".local/state/dgx-monarch/update-worktrees"),
    "the update staging": lambda home: update_release_types._private_directory(
        home / ".local/state/dgx-monarch/update-staging"),
    "the update controllers": lambda home: update_bootstrap._private_root(
        home / ".local/state/dgx-monarch/update-controllers"),
    "the actor ledger": lambda home: actor_ledger.write_ledger(actor_ledger.empty_ledger()),
    "the actor ledger's lock": _ledger_lock,
}


def _take_lifecycle_lock():
    return subprocess.run(["bash", "-s"], input=locked_script(sys.executable, "echo OK"),
                          text=True, capture_output=True)


def _assert_private_for_the_worker_lock(home, *expected):
    folders = [home / ".local", *(path for path in (home / ".local").rglob("*") if path.is_dir())]
    modes = {str(path.relative_to(home)): oct(stat.S_IMODE(path.stat().st_mode)) for path in folders}
    assert set(modes) >= set(expected)
    assert set(modes.values()) == {"0o700"}, modes
    locked = _take_lifecycle_lock()
    assert (locked.returncode, locked.stdout) == (0, "OK\n"), locked.stderr


@pytest.mark.parametrize("creator", CREATORS)
def test_the_first_command_in_an_empty_home_leaves_folders_the_worker_lock_takes(home, creator):
    CREATORS[creator](home)
    _assert_private_for_the_worker_lock(home, *LOCK_FOLDERS)


def test_the_desktop_entry_installed_in_an_empty_home_leaves_folders_the_worker_lock_takes(home, tmp_path, monkeypatch):
    monkeypatch.delenv("XDG_DATA_HOME", raising=False)
    installed = subprocess.run(
        [str(DESKTOP), "install", "--comfy-dir", str(_checkout(tmp_path / "ComfyUI")),
         "--python", str(_fake_python(tmp_path / "venv/bin/python"))], text=True, capture_output=True)
    assert installed.returncode == 0, installed.stderr
    _assert_private_for_the_worker_lock(home, ".local/share/applications")


@pytest.mark.parametrize(("page", "variable", "folder"), [
    ("docs/BRANDING.md", "SHOT", ".local/state/dgxm-studio-fixture/screenshot/profile"),
    ("studio/tests/README.md", "SCRATCH", ".local/state/dgxm-studio-fixture"),
])
def test_the_documented_screenshot_folder_leaves_folders_the_worker_lock_takes(home, page, variable, folder):
    text = (Path(__file__).resolve().parent.parent / page).read_text(encoding="utf-8")
    step = re.search(rf"```(?:ba)?sh\n( *{variable}=.*?)```", text, re.DOTALL)
    assert step
    subprocess.run(["bash", "-euc", step[1]], check=True)
    _assert_private_for_the_worker_lock(home, folder)


def test_the_update_controllers_copy_holds_only_private_folders(home):
    source = home / "source"
    (source / "cli" / "deeper").mkdir(parents=True)
    for name in ("__init__.py", "cli/deeper/__init__.py"):  # cli holds no module of its own, so only a parent step makes it
        (source / name).write_text("")
    snapshot, _digest = update_bootstrap._snapshot(source, home / "private", {})
    folders = [snapshot, *(path for path in snapshot.rglob("*") if path.is_dir())]
    assert len(folders) == 4
    assert {stat.S_IMODE(path.stat().st_mode) for path in folders} == {0o700}


def test_no_folder_that_exists_changes_and_a_file_in_the_way_is_refused(home):
    (home / ".local").mkdir(mode=0o755)
    (home / ".local").chmod(0o755)
    store.private_directory(default_state_dir())
    assert stat.S_IMODE((home / ".local").stat().st_mode) == 0o755
    taken = home / "taken"
    taken.write_text("")
    taken.chmod(0o600)
    with pytest.raises(StudioError):
        store.private_directory(taken)


@pytest.mark.parametrize("folder", LOCK_FOLDERS)
def test_the_refusal_of_a_group_writable_folder_names_the_command_that_repairs_it(home, monkeypatch, folder):
    """A home an earlier release or another tool left this way: the text gives the repair, and it works."""
    (home / LOCK_FOLDERS[-1]).mkdir(parents=True)
    for name in LOCK_FOLDERS:
        (home / name).chmod(0o775 if name == folder else 0o700)
    host = HostConfig("worker", "tcp://192.0.2.2:26600")
    config = ClusterConfig(hosts=(host,), python_bin=sys.executable)

    def runner(_config, _host, script, timeout=60):
        return subprocess.run(["bash", "-s"], input=script, text=True, capture_output=True)

    monkeypatch.setattr(lifecycle, "run_on_host", runner)
    result = runner(config, host, locked_script(config.python_bin, "echo OK"))
    kind = lifecycle_managed.probe_kind(result)
    assert kind == "FAILED_LIFECYCLE_LOCK"
    refusal = lifecycle_managed.probe_refusal("worker", kind, result)
    named = re.search(r"run `(chmod [^`]+)`", refusal)
    assert named, refusal
    subprocess.run(["bash", "-c", named[1]], check=True)
    assert _take_lifecycle_lock().stdout == "OK\n"


# The one call whose parents already exist: a stage folder made 0700 just before it.
KNOWN = {("cli/update_driver_pin.py", "artifacts.mkdir")}


def test_no_command_line_or_studio_module_makes_parents_with_the_umasks_mode():
    """Path.mkdir(parents=True) and os.makedirs give their mode to the last folder alone."""
    root = Path(dgx_monarch.__file__).parent
    found = set()
    for folder in ("cli", "studio"):
        for path in sorted((root / folder).rglob("*.py")):
            for node in ast.walk(ast.parse(path.read_text("utf-8"))):
                if not isinstance(node, ast.Call):
                    continue
                name = ast.unparse(node.func)
                parents = any(word.arg == "parents" and not (isinstance(word.value, ast.Constant) and not word.value.value)
                              for word in node.keywords)
                if name.endswith("makedirs") or (name.endswith("mkdir") and parents):
                    found.add((path.relative_to(root).as_posix(), name))
    assert found == KNOWN
