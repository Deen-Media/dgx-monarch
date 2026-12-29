"""Preserved core links are evidence only, never write/uninstall permission."""
from __future__ import annotations

import os
from types import SimpleNamespace

import pytest

from dgx_monarch.cli import sol_install_payload as payload
from dgx_monarch.cli import sol_install_protected_links as links
from dgx_monarch.cli.sol_install_protected_links import ProtectedLeafError, protected_leaf_fingerprint


def fixture(tmp_path, monkeypatch, name="nvidia-nccl-cu13"):
    site = tmp_path / "venv/site"
    record = "nvidia/nccl/lib/libnccl.so.2"
    logical = site / record
    logical.parent.mkdir(parents=True)
    external = tmp_path / "external/libnccl.so.2"
    external.parent.mkdir()
    external.write_bytes(b"preserved existing core library")
    logical.symlink_to(external)
    distribution = SimpleNamespace(metadata={"Name": name}, files=[record],
                                   locate_file=lambda item: site / item, version="2.0")
    monkeypatch.setattr(payload, "scheme_roots", lambda: {site})
    monkeypatch.setattr(payload, "distribution_inventory", lambda: {name: distribution})
    monkeypatch.setattr(payload, "installed", lambda: {"torch": "2.12.0", name: "2.0"})
    return logical, external, distribution, record


def test_stable_external_core_leaf_hashes_both_identities_and_preserves_collision_paths(tmp_path, monkeypatch):
    logical, external, _, _ = fixture(tmp_path, monkeypatch)
    before_link, before_target = logical.lstat(), external.stat()
    first, target = protected_leaf_fingerprint(logical)
    assert protected_leaf_fingerprint(logical) == (first, external)
    assert target == external
    digest, paths = payload.protected_state()
    assert len(digest) == 64 and paths == {str(logical), str(external)}
    assert payload.preserved_paths(()) == {str(logical), str(external)}
    assert logical.lstat().st_ino == before_link.st_ino
    assert external.stat().st_ino == before_target.st_ino
    assert logical.lstat().st_mode == before_link.st_mode and external.stat().st_mode == before_target.st_mode
    for path in (logical, external):
        with pytest.raises(RuntimeError):
            payload.check_destination(str(path), paths, ())


def _renewed(path, make) -> None:
    """Put a new file or link in ``path``'s place, with an inode of its own."""
    new = path.with_name("renewed")
    make(new)
    new.replace(path)


@pytest.mark.parametrize("change", ["bytes", "same bytes in another file", "the link itself", "its target",
                                    "its spelling"])
def test_the_digest_changes_with_the_link_its_target_and_the_librarys_bytes(tmp_path, monkeypatch, change):
    """The install compares the digest before and after, so each of these must show in it."""
    logical, external, _, _ = fixture(tmp_path, monkeypatch)
    library = external.read_bytes()
    before = protected_leaf_fingerprint(logical)[0], payload.protected_state()[0]
    if change == "bytes":
        kept = external.stat()
        external.write_bytes(library[::-1])   # as many bytes, and the old times below
        os.utime(external, ns=(kept.st_atime_ns, kept.st_mtime_ns))
    elif change == "same bytes in another file":
        _renewed(external, lambda new: new.write_bytes(library))
    elif change == "the link itself":
        _renewed(logical, lambda new: new.symlink_to(external))
    elif change == "its target":
        other = external.with_name("another-library")
        os.link(external, other)
        _renewed(logical, lambda new: new.symlink_to(other))
    else:
        _renewed(logical, lambda new: new.symlink_to(os.path.relpath(external, logical.parent)))
    after = protected_leaf_fingerprint(logical)[0], payload.protected_state()[0]
    assert after[0] != before[0] and after[1] != before[1]


@pytest.mark.parametrize("field", ["logical_path", "link_spelling", "link_identity", "resolved_target",
                                   "target_identity", "target_content_sha256"])
def test_each_field_of_the_record_reaches_the_digest(tmp_path, monkeypatch, field):
    """One change on disk moves several fields at once, so each field is also changed alone."""
    logical, _, _, _ = fixture(tmp_path, monkeypatch)
    before = protected_leaf_fingerprint(logical)[0]
    dumps, seen = links.json.dumps, []

    def changed(record, **options):
        seen.append(set(record))
        return dumps({**record, field: "another"}, **options)

    monkeypatch.setattr(links.json, "dumps", changed)
    assert protected_leaf_fingerprint(logical)[0] != before
    assert field in seen[0]


def test_link_retarget_during_read_refuses(tmp_path, monkeypatch):
    logical, _, _, _ = fixture(tmp_path, monkeypatch)
    other = tmp_path / "other-library"
    other.write_bytes(b"preserved existing core library")
    read = os.read
    changed = False
    def raced(fd, size):
        nonlocal changed
        chunk = read(fd, size)
        if chunk and not changed:
            changed = True
            logical.unlink()
            logical.symlink_to(other)
        return chunk
    monkeypatch.setattr(os, "read", raced)
    with pytest.raises(ProtectedLeafError, match="changed"):
        protected_leaf_fingerprint(logical)


@pytest.mark.parametrize("replacement", [False, True])
def test_target_content_or_inode_change_during_read_refuses(tmp_path, monkeypatch, replacement):
    logical, target, _, _ = fixture(tmp_path, monkeypatch)
    read = os.read
    changed = False
    def raced(fd, size):
        nonlocal changed
        chunk = read(fd, size)
        if chunk and not changed:
            changed = True
            if replacement:
                new = target.with_name("replacement")
                new.write_bytes(target.read_bytes())
                new.replace(target)
            else:
                target.write_bytes(b"changed core library")
        return chunk
    monkeypatch.setattr(os, "read", raced)
    with pytest.raises(ProtectedLeafError, match="changed"):
        protected_leaf_fingerprint(logical)


@pytest.mark.parametrize("kind", ["fifo", "directory"])
def test_special_target_refuses_before_open(tmp_path, monkeypatch, kind):
    logical, target, _, _ = fixture(tmp_path, monkeypatch)
    target.unlink()
    if kind == "fifo":
        os.mkfifo(target)
    else:
        target.mkdir()
    monkeypatch.setattr(os, "open", lambda *args: pytest.fail("special target must not be opened"))
    with pytest.raises(ProtectedLeafError, match="not a regular file"):
        protected_leaf_fingerprint(logical)


def test_ancestor_link_remains_refused(tmp_path, monkeypatch):
    logical, external, distribution, record = fixture(tmp_path, monkeypatch)
    logical.unlink()
    logical.parent.rmdir()
    logical.parent.symlink_to(external.parent, target_is_directory=True)
    with pytest.raises(RuntimeError, match="crosses a symlink"):
        payload.inventory_path(distribution, record, preserved_core_leaf=True)
    with pytest.raises(ProtectedLeafError, match="symlink ancestor"):
        protected_leaf_fingerprint(logical)


def test_changing_and_replacement_core_inventory_never_gain_link_authority(tmp_path, monkeypatch):
    _, _, distribution, record = fixture(tmp_path, monkeypatch)
    with pytest.raises(RuntimeError, match="crosses a symlink"):
        payload.inventory_path(distribution, record)
    with pytest.raises(RuntimeError, match="crosses a symlink"):
        payload.preserved_paths({"nvidia-nccl-cu13"})
    with pytest.raises(RuntimeError, match="crosses a symlink"):
        payload.replacement_paths("nvidia-nccl-cu13")


def test_nonprotected_preserved_distribution_cannot_use_the_exception(tmp_path, monkeypatch):
    _, _, distribution, record = fixture(tmp_path, monkeypatch, "ordinary-extension")
    with pytest.raises(RuntimeError, match="crosses a symlink"):
        payload.inventory_path(distribution, record, preserved_core_leaf=True)
    with pytest.raises(RuntimeError, match="crosses a symlink"):
        payload.preserved_paths(())
