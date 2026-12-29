"""The battery's live state guard: no test writes the operator's Worker, Studio or install state.

The checks below never touch the real folders. Each adds a folder of its own
under tmp_path to the folders the hook refuses, for the length of the check,
reads the refused writes back through ``live_state_guard_writes`` (which clears
them, so the autouse check passes) and confirms nothing reached the folder.
"""
from __future__ import annotations

import contextlib
import errno
import json
import os
import signal
import socket
import sqlite3
import subprocess
import sys
import tempfile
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
    ledger_holder,
    ledger_loop,
    ledger_loop_change,
    ledger_names_a_test_process,
    live_state_changes,
    live_state_marks,
    live_state_notice,
)


@contextlib.contextmanager
def _guarded(root: Path) -> Iterator[Path]:
    root.mkdir(parents=True, exist_ok=True)
    forms = list(dict.fromkeys((str(root), os.path.realpath(root))))  # as written and as resolved
    LIVE_STATE_ROOTS.extend(forms)
    try:
        yield root
    finally:
        for form in forms:
            LIVE_STATE_ROOTS.remove(form)


def _this_test() -> str:
    return os.environ["PYTEST_CURRENT_TEST"]


def test_the_guarded_folders_are_the_four_of_the_home_the_session_started_with():
    home = _OPERATOR_HOME
    for rel in (".local/state/dgx-monarch", ".config/systemd/user", ".config/dgx-monarch",
                ".local/share/dgx-monarch"):
        assert os.path.join(home, rel) in LIVE_STATE_ROOTS
    assert REAL_STATE == os.path.join(home, ".local/state/dgx-monarch")
    assert REAL_LEDGER == os.path.join(REAL_STATE, "actor-procs.json")


def test_the_session_runs_in_a_private_home_of_its_own(tmp_path):
    """Path.home() is not the operator's: every default under ~ lands in the stand-in."""
    assert Path.home() == Path(STAND_IN_HOME) != Path(_OPERATOR_HOME)
    assert os.path.expanduser("~") == STAND_IN_HOME == os.environ["HOME"]
    info = os.lstat(STAND_IN_HOME)
    assert info.st_uid == os.geteuid() and info.st_mode & 0o077 == 0
    assert not any(
        name in os.environ
        for name in (
            "XDG_CONFIG_HOME",
            "XDG_STATE_HOME",
            "XDG_DATA_HOME",
            "XDG_CACHE_HOME",
            "DGXM_CLUSTER_TOML",
        )
    )
    assert os.environ.get("DGXM_FAMILY_MEMO_PATH") == str(tmp_path / "family_memo.json")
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


def test_a_replace_through_a_directory_descriptor_is_refused(tmp_path, live_state_guard_writes):
    """The audit event names the folder only by its descriptor; the guard reads the folder it names."""
    (tmp_path / "outside").write_text("x")
    with _guarded(tmp_path / "state") as root:
        folder = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
        try:
            with pytest.raises(PermissionError, match="live state"):
                os.replace(tmp_path / "outside", "moved", dst_dir_fd=folder)
        finally:
            os.close(folder)
    assert os.listdir(tmp_path / "state") == [] and (tmp_path / "outside").exists()
    refused = live_state_guard_writes()
    assert len(refused) == 1 and f"{tmp_path / 'state' / 'moved'}" in refused[0]


@pytest.mark.parametrize("write", [
    lambda alias: (alias / "file").write_text("y"),
    lambda alias: (alias / "file").open("a"),
    lambda alias: os.truncate(alias / "file", 0),
    lambda alias: os.chmod(alias / "file", 0o600),
    lambda alias: os.utime(alias / "file", (1, 1)),
    lambda alias: (alias / "folder" / "new").write_text("y"),
    lambda alias: os.replace(alias / "outside", alias / "folder" / "kept"),
    lambda alias: os.remove(alias / "folder" / "kept"),
    lambda alias: os.mkdir(alias / "folder" / "made"),
    lambda alias: os.symlink("/nonexistent", alias / "folder" / "link"),
    lambda alias: (alias / "twice").write_text("y"),
    lambda alias: (alias / "folder" / ".." / "state" / "kept").write_text("y"),
    lambda alias: (alias / "near-file").write_text("y"),
    lambda alias: (alias / "near-folder" / "new").write_text("y"),
], ids=["file-write", "file-append", "file-truncate", "file-chmod", "file-utime", "folder-create",
        "folder-replace-into", "folder-remove", "folder-mkdir", "folder-symlink", "alias-of-an-alias",
        "dot-dot-after-the-alias", "relative-file-write", "relative-folder-create"])
def test_a_write_through_an_alias_outside_the_folders_is_refused(tmp_path, live_state_guard_writes, write):
    """A symbolic link in the session's own folder that points into a guarded one.

    ``file`` names a guarded file and ``folder`` the guarded folder;
    ``near-file`` and ``near-folder`` name the same two by relative targets,
    which start from the link's own folder. A write that goes through any of
    them lands in the folder, so it is refused before it happens and charged
    to the test, by the path it lands on.
    """
    state, alias = tmp_path / "state", tmp_path / "own"
    state.mkdir()
    alias.mkdir()
    (state / "kept").write_text("kept\n")
    (state / "kept").chmod(0o644)
    os.utime(state / "kept", (5, 5))
    (alias / "outside").write_text("x")
    (alias / "file").symlink_to(state / "kept")
    (alias / "folder").symlink_to(state, target_is_directory=True)
    (alias / "twice").symlink_to(alias / "file")
    (alias / "near-file").symlink_to(Path("..") / "state" / "kept")
    (alias / "near-folder").symlink_to(Path("..") / "state", target_is_directory=True)
    before = sorted(os.listdir(state))
    with _guarded(state), pytest.raises(PermissionError, match="live state"):
        write(alias)
    assert sorted(os.listdir(state)) == before
    kept = (state / "kept").stat()
    assert ((state / "kept").read_text(), kept.st_mode & 0o777, kept.st_mtime) == ("kept\n", 0o644, 5)
    refused = live_state_guard_writes()
    assert len(refused) == 1 and refused[0].startswith(_this_test()) and f" {state}" in refused[0], refused


def test_an_alias_itself_may_be_removed_renamed_and_made(tmp_path, live_state_guard_writes):
    """Removing, renaming or creating the link acts on the link, which stands outside the folders."""
    state, alias = tmp_path / "state", tmp_path / "own"
    state.mkdir()
    alias.mkdir()
    (state / "kept").write_text("kept\n")
    with _guarded(state):
        (alias / "file").symlink_to(state / "kept")
        (alias / "folder").symlink_to(state, target_is_directory=True)
        os.rename(alias / "file", alias / "renamed")
        os.replace(alias / "folder", alias / "moved")
        os.remove(alias / "renamed")
        os.unlink(alias / "moved")
        (alias / "plain").write_text("a write beside the aliases")
    assert live_state_guard_writes() == []
    assert os.listdir(state) == ["kept"] and (state / "kept").read_text() == "kept\n"
    assert os.listdir(alias) == ["plain"]


def test_an_alias_is_followed_with_functions_bound_before_any_test(tmp_path, monkeypatch, live_state_guard_writes):
    """A test that replaced the os names the walk uses does not blind the guard."""
    state, alias = tmp_path / "state", tmp_path / "own"
    state.mkdir()
    alias.mkdir()
    (alias / "folder").symlink_to(state, target_is_directory=True)

    def refuse(*_args, **_kwargs):
        raise AssertionError("a patched read")

    # The patches end with the block, also when the check fails: pytest's own report reads files.
    with _guarded(state), monkeypatch.context() as patched:
        for name in ("lstat", "readlink", "getcwd"):
            patched.setattr(os, name, refuse)
        patched.setattr(os.path, "realpath", refuse)
        with pytest.raises(PermissionError, match="live state"):
            os.mkdir(alias / "folder" / "made")
    assert os.listdir(state) == [] and len(live_state_guard_writes()) == 1


class _StillWalking(BaseException):
    """Raised by the alarm below. Not an Exception, so the hook's own ``except Exception`` lets it through."""


@pytest.mark.parametrize("write", [
    lambda alias: (alias / "one").write_text("y"),
    lambda alias: os.mkdir(alias / "one" / "made"),
], ids=["through-the-last-name", "through-a-folder"])
def test_a_write_through_two_links_naming_each_other_ends_in_eloop_and_no_hang(
        tmp_path, live_state_guard_writes, write):
    """The walk follows links only up to a bound, as the kernel does.

    Two links that name each other never resolve. The guard gives up, refuses
    nothing, and the kernel's own ELOOP reaches the test. A walk with no bound
    would turn for ever inside the audit hook and hold the whole session, so
    an alarm ends this check after five seconds.
    """
    alias = tmp_path / "own"
    alias.mkdir()
    (alias / "one").symlink_to(alias / "two")
    (alias / "two").symlink_to(alias / "one")

    def still_walking(*_args):
        raise _StillWalking

    hung = False
    previous = signal.signal(signal.SIGALRM, still_walking)
    signal.setitimer(signal.ITIMER_REAL, 5.0)
    try:
        with pytest.raises(OSError) as raised:
            write(alias)
    except _StillWalking:
        hung = True
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)
    assert not hung, "the guard's walk through two links naming each other did not end within five seconds"
    assert raised.value.errno == errno.ELOOP and not isinstance(raised.value, PermissionError), raised.value
    assert live_state_guard_writes() == []
    assert sorted(os.listdir(alias)) == ["one", "two"]
    assert (alias / "one").is_symlink() and (alias / "two").is_symlink()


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


def test_the_live_worker_s_ledger_writes_add_nothing_to_the_notice(tmp_path):
    """The Worker renames a temporary file into its folder every 60 s; only other entries count."""
    root = tmp_path / "state"
    root.mkdir()
    (root / "actor-procs.json").write_text("{}")
    marks = live_state_marks([str(root)], live_writer=str(root))
    (root / "actor-procs.json.lock").touch()  # the writer lock, made by the first write and kept
    for rewrite in range(3):  # the ledger writer's own steps: a temporary file, then a rename over the ledger
        temporary = root / f"actor-procs.json.{os.getpid()}.4242.{rewrite}.tmp"
        temporary.write_text("{}")
        os.replace(temporary, root / "actor-procs.json")
    assert live_state_changes(marks, [str(root)], live_writer=str(root)) == []
    (root / "config-locks").mkdir()
    assert live_state_changes(marks, [str(root)], live_writer=str(root)) == [
        f"added {root}/config-locks", f"changed {root}"]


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
    assert ledger_loop(str(ledger), mark) is None  # not rewritten since
    _ledger(ledger, os.getpid())
    assert ledger_loop(str(ledger), mark) == os.getpid()
    assert "this test process" in ledger_names_a_test_process(os.getpid())
    grandchild = subprocess.Popen(
        [sys.executable, "-c", "import subprocess, sys, time; "
         "p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)']); "
         "print(p.pid, flush=True); time.sleep(30)"], stdout=subprocess.PIPE, text=True)
    loop = None
    try:
        loop = int(grandchild.stdout.readline())
        assert "a process this test started" in ledger_names_a_test_process(grandchild.pid)
        assert "a process this test started" in ledger_names_a_test_process(loop)
    finally:
        if loop is not None:
            with contextlib.suppress(ProcessLookupError):
                os.kill(loop, signal.SIGKILL)
        grandchild.kill()
        grandchild.wait()
    # A loop that has exited, or one that is no descendant (pid 1, as the live
    # Worker's), cannot be tied to this test.
    assert ledger_names_a_test_process(grandchild.pid) is None
    assert ledger_names_a_test_process(1) is None


def test_the_guard_reads_past_a_test_that_patched_open_os_and_path(tmp_path, monkeypatch):
    """Tests patch these names until after the guard's teardown; its own reads must not care."""
    ledger = tmp_path / "actor-procs.json"
    _ledger(ledger, os.getpid())
    (tmp_path / "state").mkdir()

    def refuse(*_args, **_kwargs):
        raise AssertionError("a patched read")

    for name in ("read_bytes", "read_text", "stat", "open"):
        monkeypatch.setattr(Path, name, refuse)
    for name in ("lstat", "listdir", "stat"):
        monkeypatch.setattr(os, name, refuse)
    monkeypatch.setattr("builtins.open", refuse)
    assert ledger_loop(str(ledger), None) == os.getpid()
    assert "this test process" in ledger_names_a_test_process(os.getpid())
    assert live_state_marks([str(tmp_path / "state")])[str(tmp_path / "state")] is not None


def _holder(lock: Path) -> subprocess.Popen:
    """Another process that holds ``lock`` until killed, as a live session holds its folder's."""
    holder = subprocess.Popen(
        [sys.executable, "-c", "import fcntl, os, sys, time; fd = os.open(sys.argv[1], os.O_RDWR); "
         "fcntl.flock(fd, fcntl.LOCK_EX); print('held', flush=True); time.sleep(60)", str(lock)],
        stdout=subprocess.PIPE, text=True)
    assert holder.stdout.readline() == "held\n"
    return holder


def test_a_killed_session_s_folder_goes_by_its_free_lock_and_a_held_one_stays(tmp_path):
    """The lock decides, never the pid in the name: it reads across pid namespaces and needs no /proc."""
    from conftest import _SESSION_LOCK, _STAND_IN_NAME, remove_abandoned_session_folders

    gone = subprocess.run([sys.executable, "-c", "import os; print(os.getpid())"],
                          capture_output=True, text=True, check=True).stdout.strip()
    free_with_a_live_pid = tmp_path / f"dgxm-h{os.getpid()}-aaaaaaaa"   # a killed session's, its pid reused
    held_with_a_dead_pid = tmp_path / f"dgxm-h{gone}-bbbbbbbb"          # a live session in another pid namespace
    without_a_lock = tmp_path / f"dgxm-h{gone}-cccccccc"               # an older session's, or not ours to judge
    target = tmp_path / "checkout"
    for folder in (free_with_a_live_pid, held_with_a_dead_pid, without_a_lock, target):
        folder.mkdir()
    for folder in (free_with_a_live_pid, held_with_a_dead_pid):
        (folder / _SESSION_LOCK).write_text("")
    (free_with_a_live_pid / "ComfyUI").symlink_to(target)  # a link goes; what it names stays
    (tmp_path / "dgxm-h-unrelated").mkdir()
    holder = _holder(held_with_a_dead_pid / _SESSION_LOCK)
    try:
        assert remove_abandoned_session_folders(str(tmp_path), _STAND_IN_NAME) == [str(free_with_a_live_pid)]
    finally:
        holder.kill()
        holder.wait()
    assert held_with_a_dead_pid.exists() and without_a_lock.exists() and target.exists()
    assert (tmp_path / "dgxm-h-unrelated").exists()
    # Its session gone, the held folder's lock is free now, and the next session removes it.
    assert remove_abandoned_session_folders(str(tmp_path), _STAND_IN_NAME) == [str(held_with_a_dead_pid)]


def test_this_session_holds_the_lock_of_its_own_folders():
    """The private HOME and the service guard's folder are this session's while it runs."""
    import fcntl

    from conftest import _SERVICE_GUARD_NAME, _SESSION_LOCK, _STAND_IN_NAME, SERVICE_MANAGER_GUARD_LOG

    guard = SERVICE_MANAGER_GUARD_LOG.parent
    assert _STAND_IN_NAME.fullmatch(os.path.basename(STAND_IN_HOME))
    assert _SERVICE_GUARD_NAME.fullmatch(guard.name)
    for folder in (Path(STAND_IN_HOME), guard):
        fd = os.open(folder / _SESSION_LOCK, os.O_RDWR)
        try:
            with pytest.raises(BlockingIOError):
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        finally:
            os.close(fd)


def test_a_killed_session_s_service_guard_folder_goes_too(tmp_path):
    from conftest import _SERVICE_GUARD_NAME, _SESSION_LOCK, remove_abandoned_session_folders

    left = tmp_path / "dgxm-service-guard-abcdefgh"
    left.mkdir()
    (left / _SESSION_LOCK).write_text("")
    (left / "systemctl").write_text("#!/bin/sh\nexit 97\n")
    unlocked = tmp_path / "dgxm-service-guard-ijklmnop"
    unlocked.mkdir()
    assert remove_abandoned_session_folders(str(tmp_path), _SERVICE_GUARD_NAME) == [str(left)]
    assert unlocked.exists()


def test_a_free_lock_file_in_a_folder_of_another_name_is_never_taken(tmp_path):
    """The name decides which folders are a session's; a lock file alone proves nothing."""
    from conftest import _SERVICE_GUARD_NAME, _SESSION_LOCK, _STAND_IN_NAME, remove_abandoned_session_folders

    names = ("someone-elses", "dgxm-h-notapid-abcdefgh", "dgxm-service-guard-short",
             "dgxm-h1-abcdefgh-kept", "dgxm-service-guard-abcdefgh-kept")  # the last two: the whole name
    for name in names:
        (tmp_path / name).mkdir()
        (tmp_path / name / _SESSION_LOCK).write_text("")
    for pattern in (_STAND_IN_NAME, _SERVICE_GUARD_NAME):
        assert remove_abandoned_session_folders(str(tmp_path), pattern) == []
    assert all((tmp_path / name).exists() for name in names)


def test_a_cleanup_while_a_session_takes_its_lock_never_removes_its_folder(tmp_path, monkeypatch):
    """A cleanup runs in each gap of the take: before the lock, and before the lock file shows its name."""
    import fcntl

    from conftest import (
        _SESSION_LOCK,
        _SESSION_LOCKS,
        _STAND_IN_NAME,
        hold_session_lock,
        remove_abandoned_session_folders,
    )

    folder = tmp_path / "dgxm-h1-abcdefgh"
    folder.mkdir()
    removed: list[str] = []
    real_flock, real_rename = fcntl.flock, os.rename

    def flock(fd, operation):
        if not operation & fcntl.LOCK_NB:  # the session's own take; the cleanup's is non-blocking
            removed.extend(remove_abandoned_session_folders(str(tmp_path), _STAND_IN_NAME))
        return real_flock(fd, operation)

    def rename(source, target, *args, **kwargs):
        removed.extend(remove_abandoned_session_folders(str(tmp_path), _STAND_IN_NAME))
        return real_rename(source, target, *args, **kwargs)

    with monkeypatch.context() as patched:
        patched.setattr(fcntl, "flock", flock)
        patched.setattr(os, "rename", rename)
        hold_session_lock(str(folder))
    try:
        assert removed == [] and (folder / _SESSION_LOCK).exists()
        assert remove_abandoned_session_folders(str(tmp_path), _STAND_IN_NAME) == []  # held now
    finally:
        os.close(_SESSION_LOCKS.pop())  # this test's lock only; the session's own stay held
    assert remove_abandoned_session_folders(str(tmp_path), _STAND_IN_NAME) == [str(folder)]


def test_the_notice_names_each_change_how_often_and_between_which_tests():
    seen = [("t1", "changed /s/config-locks"), ("t2", "added /s/x"), ("t5", "changed /s/config-locks")]
    lines = live_state_notice(seen)
    assert lines[0].startswith("Changes under the operator's live state folders during this run")
    assert "  changed /s/config-locks: 2 time(s), during t1 .. t5" in lines
    assert "  added /s/x: 1 time(s), during t2" in lines
    assert "a child process of those tests did" in lines[-1]
    assert live_state_notice([]) == []


_INNER = '''\
import json, os, subprocess, sys, time
from pathlib import Path

# The inner session's operator home (its own HOME at start), not the private one it runs in.
STATE = Path(os.environ["INNER_OPERATOR_HOME"]) / ".local/state/dgx-monarch"


def test_an_unrelated_change_fails_nothing():
    subprocess.run(["sh", "-c", 'touch "$1/written-by-another-process"', "-", str(STATE)], check=True)


def test_a_ledger_naming_a_child_of_this_test_fails_it():
    # The child must still run when the test ends; the outer test stops it.
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    Path(os.environ["INNER_CHILD_PID_FILE"]).write_text(str(child.pid))
    record = json.dumps({"version": 1, "loop": {"pid": child.pid}})
    subprocess.run(["sh", "-c", 'printf %s "$2" > "$1/actor-procs.json"', "-", str(STATE), record], check=True)


def test_a_write_from_this_process_fails_it():
    try:
        (STATE / "in-process").write_text("x")
    except PermissionError:
        pass
'''


def test_an_inner_run_fails_only_what_is_certainly_its_own_and_notes_the_rest(tmp_path):
    """Both halves through this conftest, with the inner session's home under tmp_path."""
    home = tmp_path / "home"
    (home / ".local/state/dgx-monarch").mkdir(parents=True)
    (tmp_path / "test_inner_live.py").write_text(_INNER, encoding="utf-8")
    tests = Path(__file__).resolve().parent
    child_pid = tmp_path / "child.pid"
    env = {**os.environ, "HOME": str(home), "INNER_OPERATOR_HOME": str(home), "INNER_CHILD_PID_FILE": str(child_pid),
           "PYTHONPATH": os.pathsep.join(filter(None, (
               str(tests), str(tests.parent / "src"), os.environ.get("PYTHONPATH"))))}
    env.pop("PYTEST_ADDOPTS", None)
    try:
        result = subprocess.run(
            [sys.executable, "-m", "pytest", "-p", "conftest", "-p", "no:cacheprovider", "-q", "-rA",
             "--rootdir", str(tmp_path), "--basetemp", str(tmp_path / "inner-tmp"),
             str(tmp_path / "test_inner_live.py")],
            cwd=tmp_path, capture_output=True, text=True, env=env, timeout=600)
    finally:
        if child_pid.exists():  # the inner test's child, which outlived its run
            with contextlib.suppress(ProcessLookupError):
                os.kill(int(child_pid.read_text()), signal.SIGKILL)
    out = result.stdout
    assert result.returncode == 1, out[-3000:] + result.stderr[-2000:]
    assert "PASSED test_inner_live.py::test_an_unrelated_change_fails_nothing" in out
    assert "ERROR test_inner_live.py::test_a_ledger_naming_a_child_of_this_test_fails_it" in out
    assert "a process this test started" in out
    assert "ERROR test_inner_live.py::test_a_write_from_this_process_fails_it" in out
    assert "Changes under the operator's live state folders during this run, charged to no test:" in out
    assert f"added {home}/.local/state/dgx-monarch/written-by-another-process: 1 time(s), during " \
           "test_inner_live.py::test_an_unrelated_change_fails_nothing" in out


def _starttime(pid: int) -> int:
    return int(Path(f"/proc/{pid}/stat").read_text().rpartition(")")[2].split()[19])


def _inner_run(
    tmp_path: Path, source: str, *, ends: int = 1, loop: dict | None = None,
    extra_env: dict[str, str] | None = None,
) -> str:
    """Run ``source`` as a test file through this conftest, the inner session's home under tmp_path.

    ``loop`` is the loop record the inner session's ledger names when it starts.
    """
    home = tmp_path / "home"
    (home / ".local/state/dgx-monarch").mkdir(parents=True)
    if loop is not None:
        (home / ".local/state/dgx-monarch/actor-procs.json").write_text(json.dumps({"version": 1, "loop": loop}))
    (tmp_path / "test_inner_live.py").write_text(source, encoding="utf-8")
    tests = Path(__file__).resolve().parent
    env = {**os.environ, "HOME": str(home), "INNER_OPERATOR_HOME": str(home),
           "PYTHONPATH": os.pathsep.join(filter(None, (
               str(tests), str(tests.parent / "src"), os.environ.get("PYTHONPATH"))))}
    if extra_env:
        env.update(extra_env)
    env.pop("PYTEST_ADDOPTS", None)
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "-p", "conftest", "-p", "no:cacheprovider", "-q", "-rA",
         "--rootdir", str(tmp_path), "--basetemp", str(tmp_path / "inner-tmp"),
         str(tmp_path / "test_inner_live.py")],
        cwd=tmp_path, capture_output=True, text=True, env=env, timeout=600)
    assert result.returncode == ends, result.stdout[-3000:] + result.stderr[-2000:]
    return result.stdout


_INNER_XFAIL = '''\
import logging, os
from pathlib import Path

import pytest

STATE = Path(os.environ["INNER_OPERATOR_HOME"]) / ".local/state/dgx-monarch"
known = pytest.mark.xfail(reason="a test marked as a known failure")


def _write():
    try:
        (STATE / "in-process").write_text("x")
    except PermissionError:
        pass


@pytest.fixture
def broken_teardown():
    yield
    raise RuntimeError("another fixture fails in teardown")


@known
def test_known_failure_that_writes():
    _write()
    raise AssertionError("the known failure")


@known
def test_known_failure_that_writes_and_leaves_logging_changed():
    logging.getLogger("dgx_monarch.inner_probe").setLevel(logging.DEBUG)
    _write()
    raise AssertionError("the known failure")


@known
def test_known_failure_that_writes_beside_a_broken_fixture(broken_teardown):
    _write()
    raise AssertionError("the known failure")


@known
def test_known_failure_that_leaves_logging_changed_beside_a_broken_fixture(broken_teardown):
    logging.getLogger("dgx_monarch.inner_probe_two").setLevel(logging.DEBUG)
    raise AssertionError("the known failure")


@known
def test_known_failure_that_trips_no_guard():
    raise AssertionError("the known failure")


@known
def test_known_failure_with_only_a_broken_fixture(broken_teardown):
    raise AssertionError("the known failure")


def test_that_leaves_logging_and_the_environment_changed():
    logging.getLogger("dgx_monarch.inner_probe_three").setLevel(logging.DEBUG)
    os.environ["DGXM_INNER_PROBE"] = "left behind"
'''


def test_a_verdict_is_kept_for_a_test_marked_as_a_known_failure(tmp_path):
    """xfail covers the body's failure, never a guard's verdict in the teardown.

    The live state verdict alone, with the logging guard's verdict riding on
    it, inside a group of teardown errors, and a logging verdict that rides
    on another fixture's teardown error: each is an error that prints every
    verdict. A known failure that trips no guard stays a known failure, also
    beside a fixture that fails in teardown. The last inner test is no known
    failure: it trips the logging and the environment guard, and both
    verdicts are printed.
    """
    out = _inner_run(tmp_path, _INNER_XFAIL)
    prefix = "test_inner_live.py::test_known_failure_"
    for name in ("that_writes", "that_writes_and_leaves_logging_changed", "that_writes_beside_a_broken_fixture",
                 "that_leaves_logging_changed_beside_a_broken_fixture"):
        assert f"ERROR {prefix}{name}" in out, out[-3000:]
    for name in ("that_trips_no_guard", "with_only_a_broken_fixture"):
        assert f"XFAIL {prefix}{name}" in out and f"ERROR {prefix}{name}" not in out, out[-3000:]
    for name in ("that_writes", "that_writes_and_leaves_logging_changed", "that_writes_beside_a_broken_fixture"):
        assert f"the first: {prefix}{name} (call): open {tmp_path}" in out, out[-3000:]
    for name in ("that_writes_and_leaves_logging_changed", "that_leaves_logging_changed_beside_a_broken_fixture"):
        assert f"{prefix}{name} left process-wide logging changed" in out, out[-3000:]
    # A verdict raised without a traceback prints the verdict a later guard added to it once.
    both = "test_inner_live.py::test_that_leaves_logging_and_the_environment_changed"
    assert f"ERROR {both}" in out and f"{both} left process-wide logging changed" in out
    assert "short test summary info" in out, out[-3000:]
    detail = out.split("short test summary info", 1)[0]
    assert detail.count(f"{both} left process-wide logging changed") == 1, out[-3000:]
    assert "DGXM_INNER_PROBE" in out
    assert "5 errors" in out and "1 passed" in out


def _name_loop(ledger: Path, pid: int, starttime: int | None, **more) -> None:
    """Rewrite the ledger the Worker's way: a temporary file, then a rename over it."""
    loop = {"pid": pid, **({} if starttime is None else {"starttime": starttime}), **more}
    temporary = ledger.with_name(ledger.name + ".rewrite")
    temporary.write_text(json.dumps({"version": 1, "loop": loop}))
    os.replace(temporary, ledger)


def test_the_ledger_is_judged_by_the_loop_it_names(tmp_path):
    """A rewrite that keeps the loop is no change; another loop is, and the line names both."""
    ledger = tmp_path / "actor-procs.json"
    assert ledger_holder(str(ledger)) is None  # no ledger yet
    me, mine, parent = os.getpid(), _starttime(os.getpid()), os.getppid()
    _name_loop(ledger, me, mine)
    before = ledger_holder(str(ledger))
    assert before == (me, mine)
    for beat in range(3):  # the live Worker's heartbeat: a new file each time, the same loop
        _name_loop(ledger, me, mine, written_at=beat)
        assert ledger_loop_change(before, ledger_holder(str(ledger))) is None
    _name_loop(ledger, parent, _starttime(parent))
    assert ledger_loop_change(before, ledger_holder(str(ledger))) == (
        f"the real ledger's loop changed from loop {me} (start {mine}, running) "
        f"to loop {parent} (start {_starttime(parent)}, running)")
    # The same pid with another start time is another process: the recorded loop is gone.
    _name_loop(ledger, me, mine + 1)
    assert ledger_loop_change(before, ledger_holder(str(ledger))) == (
        f"the real ledger's loop changed from loop {me} (start {mine}, running) "
        f"to loop {me} (start {mine + 1}, not running)")
    ledger.write_text("not json")
    assert ledger_loop_change(before, ledger_holder(str(ledger))).endswith("to no loop")
    _name_loop(ledger, me, None)  # a record with no start time is judged by its pid
    assert ledger_holder(str(ledger)) == (me, None)


_INNER_LOOPS = '''\
import json, os, subprocess, sys, time
from pathlib import Path

LEDGER = Path(os.environ["INNER_OPERATOR_HOME"]) / ".local/state/dgx-monarch/actor-procs.json"
HERE = Path(__file__).parent

# Another process, given the operator's home, rewrites the ledger the Worker's way.
REWRITE = """
import json, os, sys
ledger, pid, extra = sys.argv[1], int(sys.argv[2]), sys.argv[3]
pid = pid or os.getpid()
start = int(open(f"/proc/{pid}/stat").read().rpartition(")")[2].split()[19])
with open(ledger + ".rewrite", "w") as handle:
    json.dump({"version": 1, "written_at": extra, "loop": {"pid": pid, "starttime": start}}, handle)
os.replace(ledger + ".rewrite", ledger)
"""

# A process that leaves this session's process tree, waits to be told, names itself, and stays.
DETACHED = """
import os, sys, time
if os.fork():
    os._exit(0)
os.setsid()
null = os.open(os.devnull, os.O_RDWR)
for stream in (0, 1, 2):  # hold no pipe of the session that started it
    os.dup2(null, stream)
here = sys.argv[4]
with open(here + "/detached.pid", "w") as handle:
    handle.write(str(os.getpid()))
while not os.path.exists(here + "/go"):
    time.sleep(0.02)
exec(open(here + "/rewrite.py").read())
open(here + "/done", "w").close()
time.sleep(120)
"""


def _rewrite(pid, extra):
    (HERE / "rewrite.py").write_text(REWRITE)
    subprocess.run([sys.executable, str(HERE / "rewrite.py"), str(LEDGER), str(pid), extra], check=True)


def _wait_for(path):
    deadline = time.monotonic() + 30
    while not path.exists():
        assert time.monotonic() < deadline, f"{path.name} did not appear"
        time.sleep(0.02)


def test_a_heartbeat_keeps_the_loop():
    loop = json.loads(LEDGER.read_text())["loop"]
    for beat in ("1", "2"):
        _rewrite(loop["pid"], beat)


def test_another_process_names_another_live_loop():
    _rewrite(1, "3")


def test_a_process_leaves_the_tree_and_waits():
    (HERE / "rewrite.py").write_text(REWRITE)
    (HERE / "detached.py").write_text(DETACHED)
    subprocess.run([sys.executable, str(HERE / "detached.py"), str(LEDGER), "0", "4", str(HERE)], check=True)
    _wait_for(HERE / "detached.pid")


def test_then_it_names_itself_during_this_test():
    (HERE / "go").touch()
    _wait_for(HERE / "done")


def test_nothing_changes_afterwards():
    pass
'''


def test_a_change_of_the_ledgers_loop_by_another_process_is_listed_once_and_a_heartbeat_is_not(tmp_path):
    """No inner test is charged: the loops named are live and no descendant of the inner session.

    The notice names each change of loop with both loops and the test it
    happened during. The rewrites that keep the loop add no line.
    """
    me, mine, first = os.getpid(), _starttime(os.getpid()), _starttime(1)
    try:
        out = _inner_run(tmp_path, _INNER_LOOPS, ends=0, loop={"pid": me, "starttime": mine})
    finally:
        if (tmp_path / "detached.pid").exists():  # the process that left the inner session's tree
            with contextlib.suppress(ProcessLookupError):
                os.kill(int((tmp_path / "detached.pid").read_text()), signal.SIGKILL)
    assert "5 passed" in out, out[-3000:]
    detached = int((tmp_path / "detached.pid").read_text())
    named = json.loads((tmp_path / "home/.local/state/dgx-monarch/actor-procs.json").read_text())["loop"]
    assert named["pid"] == detached
    prefix = "test_inner_live.py::test_"
    assert out.count("the real ledger's loop changed") == 2, out[-3000:]
    assert (f"  the real ledger's loop changed from loop {me} (start {mine}, running) to loop 1 "
            f"(start {first}, running): 1 time(s), during {prefix}another_process_names_another_live_loop") in out
    assert (f"  the real ledger's loop changed from loop 1 (start {first}, running) to loop {detached} "
            f"(start {named['starttime']}, running): 1 time(s), during {prefix}then_it_names_itself_during_this_test"
            ) in out


def test_sqlite_connect_and_unix_socket_bind_in_guarded_folder_are_refused(tmp_path, live_state_guard_writes):
    """SQLite connections (plain and URI) and Unix domain socket binds are intercepted before creation."""
    with tempfile.TemporaryDirectory(prefix="dgxm-sock-") as short_dir:
        state = Path(short_dir) / "state"
        with _guarded(state):
            with pytest.raises(PermissionError, match="live state"):
                sqlite3.connect(state / "db.sqlite")
            with pytest.raises(PermissionError, match="live state"):
                sqlite3.connect(f"file:{state / 'uri.sqlite'}?mode=rwc", uri=True)
            sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            try:
                with pytest.raises(PermissionError, match="live state"):
                    sock.bind(str(state / "s.sock"))
            finally:
                sock.close()
        assert os.listdir(state) == []
    refused = live_state_guard_writes()
    assert len(refused) == 3, refused
    assert any("sqlite3.connect" in line for line in refused)
    assert any("socket.bind" in line for line in refused)


def test_module_fixture_inherited_paths_leaked_tracker_and_relative_dir_fd_boundaries(tmp_path):
    """Verify module-fixture timing, inherited path cleanup, leaked tracker failure, and dir_fd notice."""
    source = '''\
import os, subprocess, sys, threading, types
from pathlib import Path
import pytest

STATE = Path(os.environ["INNER_OPERATOR_HOME"]) / ".local/state/dgx-monarch"
_STOP = threading.Event()
IMPORT_CLUSTER = os.environ.get("DGXM_CLUSTER_TOML")
IMPORT_MEMO = os.environ.get("DGXM_FAMILY_MEMO_PATH")


@pytest.fixture(scope="module", autouse=True)
def _module_setup_writes():
    try:
        (STATE / "module-in-proc").write_text("x")
    except PermissionError:
        pass
    subprocess.run([sys.executable, "-c",
                    f"from pathlib import Path; Path({str(STATE / 'module-child')!r}).write_text('x')"],
                   check=True)
    yield


def test_inherited_project_path_variables_are_cleared(tmp_path):
    assert IMPORT_CLUSTER is None
    assert IMPORT_MEMO is None
    assert "DGXM_CLUSTER_TOML" not in os.environ
    assert os.environ.get("DGXM_FAMILY_MEMO_PATH") == str(tmp_path / "family_memo.json")


def test_leaked_tracker_thread_fails_teardown():
    thread = threading.Thread(target=lambda: _STOP.wait(30), name="dgxm-actor-ledger", daemon=True)
    thread.start()


def test_relative_dir_fd_open_is_noticed_rather_than_intercepted():
    folder = os.open(STATE, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fd = os.open("rel-dir-fd.txt", os.O_CREAT | os.O_WRONLY, 0o600, dir_fd=folder)
        os.close(fd)
    finally:
        os.close(folder)


@pytest.mark.xfail(reason="known failure with comfy leak")
def test_xfail_comfy_and_env_leak_stays_failed_without_duplicate_notes():
    sys.modules["comfy"] = types.ModuleType("comfy")
    os.environ["DGXM_INNER_COMFY_PROBE"] = "secret-value-not-printed"
    raise AssertionError("known failure")
'''
    out = _inner_run(
        tmp_path, source, ends=1,
        extra_env={
            "DGXM_CLUSTER_TOML": str(tmp_path / "inherited-cluster.toml"),
            "DGXM_FAMILY_MEMO_PATH": str(tmp_path / "inherited-memo.json"),
        },
    )
    assert "PASSED test_inner_live.py::test_inherited_project_path_variables_are_cleared" in out, out[-3000:]
    assert "FAILED test_inner_live.py::test_inherited_project_path_variables_are_cleared" not in out, out[-3000:]
    assert "ERROR test_inner_live.py::test_inherited_project_path_variables_are_cleared" in out, out[-3000:]
    assert "module-in-proc" in out, out[-3000:]
    assert "module-child" in out, out[-3000:]
    assert "ERROR test_inner_live.py::test_leaked_tracker_thread_fails_teardown" in out, out[-3000:]
    assert "dgxm-actor-ledger tracker thread(s) running" in out, out[-3000:]
    assert "PASSED test_inner_live.py::test_relative_dir_fd_open_is_noticed_rather_than_intercepted" in out, out[-3000:]
    assert "rel-dir-fd.txt" in out, out[-3000:]
    assert "ERROR test_inner_live.py::test_xfail_comfy_and_env_leak_stays_failed_without_duplicate_notes" in out, out[-3000:]
    assert "secret-value-not-printed" not in out, out[-3000:]
    assert "short test summary info" in out, out[-3000:]
    detail = out.split("short test summary info", 1)[0]
    assert detail.count("left comfy modules or sys.path changed") == 1, out[-3000:]
    assert "3 passed, 1 xfailed, 3 errors" in out, out[-3000:]


def test_module_fixture_skip_after_caught_write_and_tracker_still_fails_and_isolates_next_test(tmp_path):
    """A module fixture that catches a refused write, starts a tracker, and skips still errors in teardown."""
    source = '''\
import os, threading
from pathlib import Path
import pytest

STATE = Path(os.environ["INNER_OPERATOR_HOME"]) / ".local/state/dgx-monarch"
_STOP = threading.Event()


@pytest.fixture(scope="module")
def _skipping_leaker():
    try:
        (STATE / "caught-before-skip").write_text("x")
    except PermissionError:
        pass
    thread = threading.Thread(target=lambda: _STOP.wait(30), name="dgxm-actor-ledger", daemon=True)
    thread.start()
    pytest.skip("skipped after leaking")


def test_first_skips_in_module_fixture(_skipping_leaker):
    pass


def test_second_clean_test_passes():
    assert True
'''
    out = _inner_run(tmp_path, source, ends=1)
    assert "ERROR test_inner_live.py::test_first_skips_in_module_fixture" in out, out[-3000:]
    assert "caught-before-skip" in out, out[-3000:]
    assert "PASSED test_inner_live.py::test_second_clean_test_passes" in out, out[-3000:]
    assert "1 passed, 1 skipped, 1 error" in out, out[-3000:]
