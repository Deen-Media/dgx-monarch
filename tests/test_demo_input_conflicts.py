"""Protect existing input names during demo placement and interrupted upgrades."""

import errno
import os
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path

import pytest

from dgx_monarch import demo_inputs

DRIVE = b"driving marker"
REFERENCE = b"reference marker"
DRIVE_NAME = f"dgxm_scail2_drive_{sha256(DRIVE).hexdigest()}.mp4"
REFERENCE_NAME = f"dgxm_scail2_reference_{sha256(REFERENCE).hexdigest()}.png"


@pytest.fixture
def inputs(tmp_path, monkeypatch, _the_battery_places_no_demo_inputs):
    package = tmp_path / "package"
    target = tmp_path / "inputs"
    package.mkdir()
    target.mkdir()
    (package / DRIVE_NAME).write_bytes(DRIVE)
    (package / REFERENCE_NAME).write_bytes(REFERENCE)
    monkeypatch.setattr(demo_inputs, "SOURCE", package)
    monkeypatch.delenv("DGXM_DEMO_INPUTS", raising=False)
    return target


@pytest.mark.parametrize("kind", ["matching", "edited", "directory", "link", "dangling"])
def test_occupied_demo_name_keeps_its_owner(inputs, kind):
    occupied = inputs / DRIVE_NAME
    other = inputs.parent / "other"
    if kind == "directory":
        occupied.mkdir()
        (occupied / "keep").write_bytes(b"unrelated")
    elif kind in {"link", "dangling"}:
        if kind == "link":
            other.write_bytes(b"unrelated")
        occupied.symlink_to(other)
    else:
        occupied.write_bytes(DRIVE if kind == "matching" else b"custom")
    before = occupied.lstat()

    assert demo_inputs.place_demo_inputs(inputs) == [REFERENCE_NAME]
    assert demo_inputs.place_demo_inputs(inputs) == []
    assert (inputs / REFERENCE_NAME).read_bytes() == REFERENCE
    assert occupied.lstat().st_ino == before.st_ino
    if kind == "directory":
        assert (occupied / "keep").read_bytes() == b"unrelated"
    elif kind in {"link", "dangling"}:
        assert occupied.readlink() == other
        if kind == "link":
            assert other.read_bytes() == b"unrelated"
        else:
            assert not other.exists()
    else:
        assert occupied.read_bytes() == (DRIVE if kind == "matching" else b"custom")


def test_disabled_upgrade_leaves_missing_and_edited_inputs_alone(inputs, monkeypatch):
    edited = inputs / DRIVE_NAME
    edited.write_bytes(b"custom")
    monkeypatch.setenv("DGXM_DEMO_INPUTS", " off ")
    assert demo_inputs.place_demo_inputs(inputs) == []
    assert list(inputs.iterdir()) == [edited]
    assert edited.read_bytes() == b"custom"


@pytest.mark.parametrize("competing_writer", [False, True])
def test_failed_second_close_cleans_only_its_own_copy(inputs, monkeypatch, competing_writer):
    destination = inputs / REFERENCE_NAME
    original_open = Path.open
    writes = []

    @contextmanager
    def interrupted(handle):
        with handle:
            yield handle
        if competing_writer:
            # A second writer claims the public name before cleanup begins.
            if destination.exists():
                destination.rename(inputs.parent / "displaced")
            with original_open(destination, "xb") as replacement:
                replacement.write(b"custom")
        raise OSError("interrupted close")

    def open_file(path, mode="r", *args, **kwargs):
        handle = original_open(path, mode, *args, **kwargs)
        if mode == "xb" and path.is_relative_to(inputs):
            writes.append(path)
            if len(writes) == 2:
                return interrupted(handle)
        return handle

    with monkeypatch.context() as patch:
        patch.setattr(Path, "open", open_file)
        assert demo_inputs.place_demo_inputs(inputs) == [DRIVE_NAME]
    assert len(writes) == 2
    assert (inputs / DRIVE_NAME).read_bytes() == DRIVE
    if competing_writer:
        assert destination.read_bytes() == b"custom"
        assert demo_inputs.place_demo_inputs(inputs) == []
        assert destination.read_bytes() == b"custom"
    else:
        assert not destination.exists()
        assert demo_inputs.place_demo_inputs(inputs) == [REFERENCE_NAME]
        assert destination.read_bytes() == REFERENCE
    assert sorted(path.name for path in inputs.iterdir()) == [DRIVE_NAME, REFERENCE_NAME]


@pytest.mark.parametrize(
    "err",
    # A server can answer "no hard links" as EACCES, or as 524, which has no name in Python.
    [errno.EPERM, errno.EOPNOTSUPP, errno.ENOSYS, errno.EXDEV, errno.EACCES, errno.EMLINK, errno.EIO, 524],
    ids=["EPERM", "EOPNOTSUPP", "ENOSYS", "EXDEV", "EACCES", "EMLINK", "EIO", "524"],
)
def test_no_hardlink_filesystem_falls_back_and_places_every_demo_file(inputs, monkeypatch, err):
    link_calls = 0

    def unsupported_link(src, dst):
        nonlocal link_calls
        link_calls += 1
        raise OSError(err, "hard links unsupported")

    monkeypatch.setattr(os, "link", unsupported_link)
    placed = demo_inputs.place_demo_inputs(inputs)
    assert placed == sorted([DRIVE_NAME, REFERENCE_NAME])
    assert link_calls == 1
    assert (inputs / DRIVE_NAME).read_bytes() == DRIVE
    assert (inputs / REFERENCE_NAME).read_bytes() == REFERENCE
    assert sorted(path.name for path in inputs.iterdir()) == sorted([DRIVE_NAME, REFERENCE_NAME])


@pytest.mark.parametrize(
    "kind",
    ["matching", "edited", "directory", "link", "dangling", "raced", "raced_link", "raced_dangling"],
)
def test_no_hardlink_fallback_never_overwrites_or_follows_existing_entries(inputs, monkeypatch, kind):
    occupied = inputs / DRIVE_NAME
    other = inputs.parent / "other"
    if kind == "directory":
        occupied.mkdir()
        (occupied / "keep").write_bytes(b"unrelated")
    elif kind in {"link", "dangling"}:
        if kind == "link":
            other.write_bytes(b"unrelated")
        occupied.symlink_to(other)
    elif kind == "raced_link":
        other.write_bytes(b"unrelated")
    elif kind in {"matching", "edited"}:
        occupied.write_bytes(DRIVE if kind == "matching" else b"custom")
    before = occupied.lstat() if not kind.startswith("raced") else None

    def unsupported_link(src, dst):
        if Path(dst) == occupied and not os.path.lexists(occupied):
            if kind == "raced":
                occupied.write_bytes(b"raced-owner")
            elif kind in {"raced_link", "raced_dangling"}:
                occupied.symlink_to(other)
        raise PermissionError(errno.EPERM, "Operation not permitted")

    monkeypatch.setattr(os, "link", unsupported_link)
    assert demo_inputs.place_demo_inputs(inputs) == [REFERENCE_NAME]
    assert (inputs / REFERENCE_NAME).read_bytes() == REFERENCE
    assert sorted(path.name for path in inputs.iterdir()) == sorted([DRIVE_NAME, REFERENCE_NAME])
    if before is not None:
        assert occupied.lstat().st_ino == before.st_ino
    if kind == "directory":
        assert (occupied / "keep").read_bytes() == b"unrelated"
    elif kind in {"link", "dangling", "raced_link", "raced_dangling"}:
        assert occupied.readlink() == other
        if kind in {"link", "raced_link"}:
            assert other.read_bytes() == b"unrelated"
        else:
            assert not other.exists()
    elif kind == "raced":
        assert occupied.read_bytes() == b"raced-owner"
    else:
        assert occupied.read_bytes() == (DRIVE if kind == "matching" else b"custom")


@pytest.mark.parametrize("competing_writer", [False, True])
def test_no_hardlink_fallback_write_failure_cleans_only_its_own_inode(
    inputs, monkeypatch, competing_writer,
):
    destination = inputs / REFERENCE_NAME
    real_fdopen = os.fdopen
    fdopen_calls = 0

    class FailingFallbackStream:
        def __init__(self, handle):
            self.handle = handle

        def write(self, data):
            return self.handle.write(data)

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            self.handle.close()
            if competing_writer:
                destination.rename(inputs.parent / "displaced-fallback")
                destination.write_bytes(b"custom-fallback")
            raise OSError(errno.ENOSPC, "No space left on device")

    def fake_fdopen(fd, mode="r", *args, **kwargs):
        nonlocal fdopen_calls
        handle = real_fdopen(fd, mode, *args, **kwargs)
        fdopen_calls += 1
        if fdopen_calls == 2:
            return FailingFallbackStream(handle)
        return handle

    with monkeypatch.context() as patch:
        patch.setattr(os, "link", lambda _src, _dst: (_ for _ in ()).throw(OSError(errno.EOPNOTSUPP, "no link")))
        patch.setattr(os, "fdopen", fake_fdopen)
        assert demo_inputs.place_demo_inputs(inputs) == [DRIVE_NAME]
    assert (inputs / DRIVE_NAME).read_bytes() == DRIVE
    if competing_writer:
        assert destination.read_bytes() == b"custom-fallback"
        assert sorted(path.name for path in inputs.iterdir()) == sorted([DRIVE_NAME, REFERENCE_NAME])
    else:
        assert not destination.exists()
        assert sorted(path.name for path in inputs.iterdir()) == [DRIVE_NAME]


def test_a_folder_that_takes_neither_a_link_nor_a_file_warns_and_leaves_nothing(inputs, monkeypatch):
    logged: list[str] = []
    monkeypatch.setattr(demo_inputs.log, "warning", lambda message, *args: logged.append(message % args))
    monkeypatch.setattr(os, "link", lambda _src, _dst: (_ for _ in ()).throw(OSError(errno.EIO, "link io")))
    monkeypatch.setattr(os, "fdopen", lambda *_args: (_ for _ in ()).throw(OSError(errno.EIO, "disk io")))
    assert demo_inputs.place_demo_inputs(inputs) == []
    assert not any(inputs.iterdir())
    assert len(logged) == 1 and "disk io" in logged[0]


def test_a_failed_fallback_never_deletes_a_file_that_reused_its_inode(inputs, monkeypatch):
    """A rival deletes the failed copy and takes its name. ext4 hands a freed inode number straight
    to the next file, so the copy must still be held open when the two are compared."""
    destination = inputs / DRIVE_NAME
    real_fdopen = os.fdopen
    ours: list[int] = []

    class Interrupted:
        def __init__(self, handle):
            self.handle = handle

        def __enter__(self):
            return self.handle

        def __exit__(self, *exc):
            ours.append(os.fstat(self.handle.fileno()).st_ino)
            self.handle.close()
            destination.unlink()
            destination.write_bytes(b"rival")
            raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(os, "link", lambda _src, _dst: (_ for _ in ()).throw(OSError(errno.EPERM, "no link")))
    monkeypatch.setattr(os, "fdopen", lambda *args: Interrupted(real_fdopen(*args)))
    assert demo_inputs.place_demo_inputs(inputs) == []
    assert destination.read_bytes() == b"rival"
    assert destination.stat().st_ino != ours[0]  # the held inode was not up for reuse
