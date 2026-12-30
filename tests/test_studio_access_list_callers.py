"""Every Studio trust check reads a POSIX access list on the entry it judges.

A file or folder that reads 0664 or 0775 under this account's private group
admits only its owner, unless it carries an access list: then the group bits
show the list's mask and a named entry can let another account write. Each
caller here builds that list with ``os.setxattr`` (no ``setfacl``) on a real
entry, and on the file a link names where the caller follows a link, and must
refuse it; the same entry without a list is admitted.
"""
from __future__ import annotations

import os
import stat
from copy import deepcopy
from pathlib import Path

import pytest

from dgx_monarch.studio import (
    driver_service,
    launch,
    management_update,
    unit,
    unit_paths,
    unit_state,
    update_controller,
)
from dgx_monarch.studio.contracts import StudioError
from test_private_group_access_list import _grant_another_account_write, _private_group_or_skip


def _entry(path: Path, *, folder: bool, listed: bool) -> Path:
    """A 0775 folder or 0664 file of this account's private group, with or without an access list."""
    _private_group_or_skip()
    if folder:
        path.mkdir(exist_ok=True)
    elif not path.exists():
        path.write_text("[studio]\n", encoding="ascii")
    os.chown(path, -1, os.getegid())
    os.chmod(path, 0o775 if folder else 0o664)
    if listed:
        _grant_another_account_write(path)
    return path


LISTED = pytest.mark.parametrize("listed", [True, False], ids=["access-list", "plain"])


def _only_the_fixture_decides(monkeypatch, root: Path) -> None:
    """Describe every folder above the fixture as root's 0755, as the unit tests do."""
    real_stat = os.stat

    def described(entry, *args, **kwargs):
        entry = Path(entry)
        if entry == root or root.is_relative_to(entry):
            return os.stat_result((stat.S_IFDIR | 0o755, 0, 0, 0, 0, 0, 0, 0, 0, 0))
        return real_stat(entry, *args, **kwargs)

    monkeypatch.setattr(unit_paths, "_stat", described)


@LISTED
def test_both_helpers_read_the_list_of_the_entry_a_followed_stat_describes(tmp_path, listed):
    """Given a link and the stat that followed it, the list is read on the file the link names."""
    target = _entry(tmp_path / "python3.12", folder=False, listed=listed)
    link = tmp_path / "python"
    link.symlink_to(target)
    assert driver_service._others_can_write(link.stat(), link) is listed
    assert management_update.writers_trusted(link.stat(), link) is not listed
    # A link's own stat reads 0777: refused before any list is read.
    assert driver_service._others_can_write(link.lstat(), link) is True


@LISTED
@pytest.mark.parametrize("through_link", [False, True], ids=["named", "through-link"])
def test_the_unit_path_walk_refuses_a_listed_entry(tmp_path, monkeypatch, listed, through_link):
    """The interpreter, source and dependency walk: a link is judged as the entry it names."""
    root = tmp_path / "root"
    root.mkdir(mode=0o700)
    shared = _entry(root / "shared", folder=True, listed=False)
    item = _entry(shared / "python", folder=False, listed=listed)
    named = item
    if through_link:
        named = root / "venv-python"
        named.symlink_to(item)
    _only_the_fixture_decides(monkeypatch, root)
    assert (unit_paths._owner_problem(named) is not None) is listed


@LISTED
def test_the_unit_folder_check_refuses_a_listed_folder(tmp_path, listed):
    folder = _entry(tmp_path / "user", folder=True, listed=listed)
    if listed:
        with pytest.raises(SystemExit):
            unit_paths.check_unit_directory(folder, create=False)
    else:
        unit_paths.check_unit_directory(folder, create=False)


@LISTED
def test_reading_the_unit_calls_a_listed_file_foreign(tmp_path, listed):
    path = tmp_path / unit.UNIT_NAME
    path.write_text(unit.UNIT_MARKER + "\n[Service]\n", encoding="ascii")
    _entry(path, folder=False, listed=listed)
    assert unit._read_unit(path)[0] == ("foreign" if listed else "ours")


@LISTED
def test_writing_the_unit_refuses_a_listed_folder(tmp_path, monkeypatch, listed):
    """The folder is judged on the descriptor the write goes through."""
    folder = _entry(tmp_path / "user", folder=True, listed=listed)
    # The path check before the open is the other caller; this one is the descriptor's.
    monkeypatch.setattr(unit, "check_unit_directory", lambda *_a, **_k: None)
    target = folder / unit.UNIT_NAME
    if listed:
        with pytest.raises(SystemExit):
            unit._write(target, unit.UNIT_MARKER + "\n")
        assert not target.exists()
    else:
        unit._write(target, unit.UNIT_MARKER + "\n")
        assert target.read_text(encoding="ascii") == unit.UNIT_MARKER + "\n"


@LISTED
@pytest.mark.parametrize("where", ["folder", "file"])
def test_the_unit_lock_refuses_a_listed_folder_or_file(tmp_path, monkeypatch, listed, where):
    config = tmp_path / "config"
    config.mkdir(mode=0o700)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(config))
    folder = config / "dgx-monarch"
    if where == "folder":
        _entry(folder, folder=True, listed=listed)
    else:
        folder.mkdir(mode=0o700)
        _entry(folder / unit_state.UNIT_LOCK_FILE, folder=False, listed=listed)
    if listed:
        with pytest.raises(SystemExit) as refused:
            with unit_state.unit_lock():
                pytest.fail("the lock was taken")
        assert unit_state.UNIT_LOCK_UNSAFE in str(refused.value)
    else:
        with unit_state.unit_lock():
            pass


@LISTED
def test_studio_refuses_a_listed_cluster_config(tmp_path, listed):
    path = _entry(tmp_path / "cluster.toml", folder=False, listed=listed)
    if listed:
        with pytest.raises(launch.ClusterConfigError):
            launch._read_private_config(path)
    else:
        assert launch._read_private_config(path) == b"[studio]\n"


@LISTED
def test_a_driver_identity_file_with_a_list_is_refused(tmp_path, listed):
    path = _entry(tmp_path / "main.py", folder=False, listed=listed)
    if listed:
        with pytest.raises(StudioError, match="no other user can write"):
            driver_service._record(path, frozenset({os.getuid()}))
    else:
        assert driver_service._record(path, frozenset({os.getuid()}))[1] == b"[studio]\n"


@LISTED
def test_an_update_checkout_named_through_a_link_is_judged_as_its_folder(tmp_path, listed):
    repo = _entry(tmp_path / "checkout", folder=True, listed=listed)
    (repo / "pyproject.toml").write_text('[project]\nname = "dgx-monarch"\n', encoding="ascii")
    (repo / "src" / "dgx_monarch").mkdir(parents=True)
    (repo / "src" / "dgx_monarch" / "__init__.py").write_text("", encoding="ascii")
    link = tmp_path / "linked-checkout"
    link.symlink_to(repo)
    if listed:
        with pytest.raises(StudioError) as refused:
            management_update.checkout_identity(link)
        assert refused.value.code == "update_repository"
    else:
        assert management_update.checkout_identity(link)["inode"] == repo.stat().st_ino


@LISTED
def test_the_update_interpreter_is_judged_as_the_file_its_venv_link_names(tmp_path, listed):
    shared = tmp_path / "shared"
    shared.mkdir(mode=0o700)
    target = _entry(shared / "python3.12", folder=False, listed=listed)
    venv = tmp_path / "venv" / "bin"
    venv.mkdir(parents=True)
    link = venv / "python"
    link.symlink_to(target)
    if listed:
        with pytest.raises(StudioError) as refused:
            update_controller.binding({"config": {"executable": str(link)}})
        assert refused.value.code == "update_interpreter"
    else:
        assert update_controller.binding({"config": {"executable": str(link)}})["resolved"] == str(target)


@LISTED
def test_the_update_interpreters_venv_config_with_a_list_is_refused(tmp_path, listed):
    """The pyvenv.cfg above the interpreter is judged by its own access list, not the interpreter's."""
    venv = tmp_path / "venv"
    (venv / "bin").mkdir(parents=True)
    interpreter = venv / "bin" / "python3"
    interpreter.write_text("#!/bin/sh\n", encoding="ascii")
    interpreter.chmod(0o755)
    config = _entry(venv / "pyvenv.cfg", folder=False, listed=listed)
    if listed:
        with pytest.raises(StudioError, match="environment configuration") as refused:
            update_controller.binding({"config": {"executable": str(interpreter)}})
        assert refused.value.code == "update_interpreter"
    else:
        environment = update_controller.binding({"config": {"executable": str(interpreter)}})["environment"]
        assert [entry["path"] for entry in environment if entry["sha256"]] == [str(config)]


@LISTED
def test_the_driver_interpreter_with_a_list_is_refused(tmp_path, monkeypatch, listed):
    """The driver service's interpreter, named through a link as a venv names it."""
    unit_root = tmp_path / "units"
    unit_root.mkdir()
    unit_file = unit_root / "comfyui.service"
    unit_file.write_text("[Service]\n", encoding="ascii")
    unit_file.chmod(0o644)
    source_root = tmp_path / "ComfyUI"
    source_root.mkdir()
    for name, markers in driver_service._MARKERS.items():
        (source_root / name).write_text("\n".join(markers), encoding="ascii")
        (source_root / name).chmod(0o644)
    target = _entry(tmp_path / "python3.12", folder=False, listed=listed)
    executable = tmp_path / "python3"
    executable.symlink_to(target)
    svc = driver_service.DriverService(unit_file.name)
    svc.owner_roots = (unit_root,)
    argv = [str(executable), str(source_root / "main.py"), "--listen", "127.0.0.1"]
    fields = dict.fromkeys(driver_service._PROPERTIES, "")
    fields.update(
        Id=unit_file.name, LoadState="loaded", Transient="no", NeedDaemonReload="no",
        FragmentPath=str(unit_file),
        ExecStart=f"{{ path={executable} ; argv[]={' '.join(argv)} ; ignore_errors=no ; pid=0 ; }}",
        ActiveState="inactive", SubState="dead", MainPID="0", UnitFileState="disabled",
        Restart="no", KillMode="control-group",
    )
    monkeypatch.setattr(svc, "_show", lambda: deepcopy(fields))
    try:
        svc.inspect()
        refusal = None
    except StudioError as exc:
        refusal = str(exc)
    assert (refusal == "Driver Python interpreter is not owner-controlled.") is listed


@pytest.mark.parametrize("change", ["access list", "write bit", None])
def test_the_interpreter_is_judged_again_right_before_the_update_child_starts(tmp_path, change):
    """A list or a bit granted after the review changes nothing the review recorded: only this second look sees it."""
    venv = tmp_path / "venv" / "bin"
    venv.mkdir(parents=True)
    interpreter = _entry(venv / "python3", folder=False, listed=False)
    interpreter.chmod(0o775)
    reviewed = update_controller.binding({"config": {"executable": str(interpreter)}})
    if change == "access list":
        _grant_another_account_write(interpreter)
    elif change:
        interpreter.chmod(0o777)
    prepared = {"executable": str(interpreter), "controller": reviewed, "path": str(tmp_path / "no-controller")}
    if change:
        with pytest.raises(StudioError, match="owner-controlled") as refused:
            update_controller.run(prepared)
        assert refused.value.code == "update_interpreter"
    else:
        with pytest.raises(FileNotFoundError, match="no-controller"):  # past the checks, at the child's own folder
            update_controller.run(prepared)
