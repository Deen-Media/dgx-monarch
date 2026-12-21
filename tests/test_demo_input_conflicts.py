"""Protect existing input names during demo placement and interrupted upgrades."""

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
