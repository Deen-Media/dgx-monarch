"""Regression tests for Studio driver service couplings/ACLs, artifact ordering, token records, dispatch, and consent JS."""
from __future__ import annotations

import asyncio
import errno
import json
from copy import deepcopy
from itertools import count
from pathlib import Path
from types import SimpleNamespace

import pytest

from dgx_monarch.studio import (
    driver_service,
    history,
    library,
    management_update,
    operations,
    sign_in,
    token_record,
)
from dgx_monarch.studio import store as store_module
from dgx_monarch.studio.contracts import StudioError
from dgx_monarch.studio.store import Store


def test_driver_service_refuses_forward_upholds_coupling(tmp_path, monkeypatch):
    unit_root = tmp_path / "units"
    unit_root.mkdir()
    unit = unit_root / "comfyui.service"
    unit.write_text("[Service]\nExecStart=/python /comfy/main.py\n")
    unit.chmod(0o644)
    source_root = tmp_path / "ComfyUI"
    source_root.mkdir()
    for name, markers in driver_service._MARKERS.items():
        (source_root / name).write_text("\n".join(markers))
        (source_root / name).chmod(0o644)
    executable = tmp_path / "python3"
    executable.write_bytes(b"fake")
    executable.chmod(0o755)
    svc = driver_service.DriverService(unit.name)
    svc.owner_roots = (unit_root,)
    argv = [str(executable), str(source_root / "main.py"), "--listen", "127.0.0.1"]
    fields = dict.fromkeys(driver_service._PROPERTIES, "")
    fields.update(
        Id=unit.name, LoadState="loaded", Transient="no", NeedDaemonReload="no",
        FragmentPath=str(unit),
        ExecStart=f"{{ path={executable} ; argv[]={' '.join(argv)} ; ignore_errors=no ; pid=0 ; }}",
        ActiveState="inactive", SubState="dead", MainPID="0", UnitFileState="disabled",
        Restart="no", KillMode="control-group", Upholds="sidecar.service",
    )
    monkeypatch.setattr(svc, "_show", lambda: deepcopy(fields))
    with pytest.raises(StudioError, match="coupled to another service"):
        svc.inspect()


def test_driver_service_and_management_update_refuse_posix_acl_on_group_writable_file(tmp_path, monkeypatch):
    target = tmp_path / "item"
    target.write_text("ok")
    target.chmod(0o664)
    info = target.stat()
    monkeypatch.setattr(driver_service, "has_access_list", lambda _p: True)
    monkeypatch.setattr(management_update, "has_access_list", lambda _p: True)
    assert driver_service._others_can_write(info, target) is True
    assert management_update.writers_trusted(info, target) is False


def test_artifact_membership_edit_preserves_tied_created_at_order(tmp_path, monkeypatch):
    clock = count(1761151234.5)
    monkeypatch.setattr(store_module, "timestamp", lambda: next(clock))
    st = Store(tmp_path / "state")
    try:
        st.create("projects", {"id": "p1", "revision": 1, "data": {"name": "P1"}})
        for art_id in ("a1", "a2", "a3"):
            st.create("artifacts", {"id": art_id, "job_id": "j1", "kind": "image", "intermediate": False,
                                    "created_at": 1761151234.5, "project_ids": []})
        before = [row["id"] for row in history.page_artifacts(st, {"sort": "newest", "limit": "10"})["items"]]
        assert before == ["a3", "a2", "a1"]

        lib = library.Library(st)
        lib.membership("a1", {"project_ids": ["p1"], "revision": 0})
        after = [row["id"] for row in history.page_artifacts(st, {"sort": "newest", "limit": "10"})["items"]]
        assert after == before
    finally:
        st.close()


def test_write_private_file_uses_exclusive_create_for_fresh_target(tmp_path, monkeypatch):
    state = tmp_path / "state"
    state.mkdir(mode=0o700)
    secrets_dir = tmp_path / "secrets"
    secrets_dir.mkdir(mode=0o700)
    target = secrets_dir / "tok"

    def race_link(src, dst):
        Path(dst).write_text("concurrent-secret\n")
        raise FileExistsError(errno.EEXIST, "File exists", str(dst))

    monkeypatch.setattr(sign_in.os, "link", race_link)
    with pytest.raises(StudioError) as err:
        sign_in.write_private_file(target, "A" * 43 + "\n", state, earlier=token_record.NOTHING, taken=sign_in.TOKEN_FILE_TAKEN)
    assert err.value.code == "token_file"
    assert target.read_text() == "concurrent-secret\n"


def test_private_write_cleans_up_temp_file_on_write_failure(tmp_path, monkeypatch):
    secrets_dir = tmp_path / "secrets"
    secrets_dir.mkdir(mode=0o700)
    target = secrets_dir / "tok"

    def fail_write(_fd, _view):
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(sign_in.os, "write", fail_write)
    with pytest.raises(OSError):
        sign_in.create_private(target, b"secret\n")
    assert list(secrets_dir.iterdir()) == []

    with pytest.raises(OSError):
        sign_in.replace_private(target, b"secret\n")
    assert list(secrets_dir.iterdir()) == []


def test_token_record_preserves_prior_path_when_switching_to_failing_new_target(tmp_path):
    state = tmp_path / "state"
    state.mkdir(mode=0o700)
    dir_a = tmp_path / "a"
    dir_a.mkdir(mode=0o700)
    dir_b = tmp_path / "b"
    dir_b.mkdir(mode=0o700)
    dir_c = tmp_path / "c"
    dir_c.mkdir(mode=0o700)
    path_a = dir_a / "tok-a"
    path_b = dir_b / "tok-b"
    path_c = dir_c / "tok-c"
    token_a = "A" * 43 + "\n"
    token_b = "B" * 43 + "\n"
    token_c = "C" * 43 + "\n"

    token_record.claim(state, path_a, token_a)
    path_a.write_text(token_a)
    path_a.chmod(0o600)

    # Switch to B and simulate a crash before B is written or forgotten, then switch to C.
    token_record.claim(state, path_b, token_b)
    token_record.claim(state, path_c, token_c)
    token_record.forget(state, path_c)

    # Prior target A must remain recorded and replaceable.
    pat = token_record.claim(state, path_a, "D" * 43 + "\n")
    assert pat.fullmatch(token_a) is not None


def _killed_start(state: Path, path: Path, token: str) -> None:
    """A start that recorded path, wrote its token there and was killed before its exit cleanup."""
    token_record.claim(state, path, token)
    path.write_text(token)
    path.chmod(0o600)


def _folder(parent: Path, name: str) -> Path:
    folder = parent / name
    folder.mkdir(mode=0o700)
    return folder


def test_two_killed_starts_at_two_paths_keep_both_files_recorded(tmp_path):
    state = _folder(tmp_path, "state")
    path_a, path_b, path_c = (_folder(tmp_path, name) / "tok" for name in ("a", "b", "c"))
    _killed_start(state, path_a, "A" * 43 + "\n")
    _killed_start(state, path_b, "B" * 43 + "\n")
    token_record.claim(state, path_c, "C" * 43 + "\n")
    token_record.forget(state, path_c)  # C's write failed
    assert token_record.claim(state, path_b, "D" * 43 + "\n").fullmatch("B" * 43 + "\n") is not None
    token_record.forget(state, path_b)
    assert token_record.claim(state, path_a, "E" * 43 + "\n").fullmatch("A" * 43 + "\n") is not None


def test_a_switch_whose_write_fails_restores_the_earlier_record(tmp_path):
    state = _folder(tmp_path, "state")
    path_a, path_b = (_folder(tmp_path, name) / "tok" for name in ("a", "b"))
    _killed_start(state, path_a, "A" * 43 + "\n")
    token_record.claim(state, path_b, "B" * 43 + "\n")
    token_record.forget(state, path_b)
    assert token_record.claim(state, path_a, "C" * 43 + "\n").fullmatch("A" * 43 + "\n") is not None


def test_the_earlier_paths_kept_are_the_newest_four(tmp_path):
    state = _folder(tmp_path, "state")
    paths = [_folder(tmp_path, f"p{index}") / "tok" for index in range(6)]
    tokens = [chr(ord("A") + index) * 43 + "\n" for index in range(6)]
    for path, token in zip(paths, tokens, strict=True):
        _killed_start(state, path, token)
    token_record.claim(state, _folder(tmp_path, "new") / "tok", "Z" * 43 + "\n")
    # The four newest earlier paths stay replaceable; the two oldest fail closed.
    for path, token in zip(paths[:1:-1], tokens[:1:-1], strict=True):
        assert token_record.claim(state, path, "Y" * 43 + "\n").fullmatch(token) is not None
        token_record.forget(state, path)
    for path in paths[:2]:
        assert token_record.claim(state, path, "Y" * 43 + "\n") is token_record.NOTHING


def test_long_earlier_paths_never_make_the_record_too_large_to_read(tmp_path):
    state = _folder(tmp_path, "state")
    paths = []
    for index in range(5):
        folder = tmp_path
        for level in range(4):
            folder = _folder(folder, f"{index}{level}" + "d" * 200)
        paths.append(folder / "tok")
    for index, path in enumerate(paths):
        _killed_start(state, path, chr(ord("A") + index) * 43 + "\n")
    assert len((state / token_record.RECORD_FILE).read_bytes()) <= 4096
    # The newest earlier path is always kept, so the last killed start's file stays replaceable.
    assert token_record.claim(state, paths[-1], "Z" * 43 + "\n").fullmatch("E" * 43 + "\n") is not None
    token_record.forget(state, paths[-1])
    assert token_record.claim(state, paths[-2], "Y" * 43 + "\n").fullmatch("D" * 43 + "\n") is not None


def test_a_record_with_one_earlier_entry_still_reads(tmp_path):
    # The shape an earlier build of this release wrote: "previous" holds one entry, not a list.
    state = _folder(tmp_path, "state")
    path_a, path_b = (_folder(tmp_path, name) / "tok" for name in ("a", "b"))
    for path, token in ((path_a, "A" * 43 + "\n"), (path_b, "B" * 43 + "\n")):
        path.write_text(token)
        path.chmod(0o600)
    digest = token_record._digest
    record = {"path": str(path_b), "sha256": [digest("B" * 43 + "\n")],
              "previous": {"path": str(path_a), "sha256": [digest("A" * 43 + "\n")]}}
    sign_in.replace_private(state / token_record.RECORD_FILE, json.dumps(record).encode("ascii"))
    assert token_record.claim(state, path_a, "C" * 43 + "\n").fullmatch("A" * 43 + "\n") is not None


def test_operations_apply_marks_failed_when_create_task_raises(tmp_path, monkeypatch):
    st = Store(tmp_path / "state")
    try:
        ops = operations.Operations(st, SimpleNamespace(origin="http://127.0.0.1:8188"), allow_management=True)
        plan = ops.preview({"action": "version", "parameters": {}})

        def fail_create_task(coro):
            coro.close()
            raise RuntimeError("event loop closed")

        monkeypatch.setattr(asyncio, "create_task", fail_create_task)
        with pytest.raises(RuntimeError, match="event loop closed"):
            ops.apply(plan["id"], {"digest": plan["digest"], "confirmed": True, "idempotency_key": "k1"})
        rows = [row for row in st.all("operations") if row.get("review_id") == plan["id"]]
        assert len(rows) == 1
        assert rows[0]["state"] == "failed"
        assert rows[0]["receipt"]["error"] == "dispatch_failed"
    finally:
        st.close()


def test_consent_panel_js_binds_always_checked_to_card_id_and_clears_on_dismiss():
    js = Path(__file__).parents[1].joinpath("web/js/dgx_monarch_consent.js").read_text(encoding="utf-8")
    assert "alwaysChecked[card.key].id === card.id" in js
    assert "delete alwaysChecked[card.key];" in js
    assert "for (const [key, entry] of Object.entries(alwaysChecked))" in js
