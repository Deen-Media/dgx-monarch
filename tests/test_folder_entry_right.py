"""A walk to a folder needs only the right to enter the ones above it, not to list them (a /home of mode 0711)."""
from __future__ import annotations

import os
from collections.abc import Iterator
from pathlib import Path

import pytest

from dgx_monarch.cli import launcher, receipt_files, setup_config_parent
from dgx_monarch.studio import interpreter_trust
from dgx_monarch.studio.contracts import StudioError


@pytest.fixture
def own(tmp_path: Path) -> Iterator[Path]:
    """A private folder below one that this account may enter but not list."""
    if os.geteuid() == 0:
        pytest.skip("root may list every folder")
    above = tmp_path / "above"
    folder = above / "own"
    folder.mkdir(parents=True, mode=0o700)
    above.chmod(0o311)
    with pytest.raises(PermissionError):
        os.listdir(above)
    yield folder
    above.chmod(0o700)
    folder.chmod(0o700)


def _interpreter(folder: Path) -> None:
    def refused(message: str) -> StudioError:
        return StudioError("driver", message)

    found, _info = interpreter_trust._walk_trusted_path(
        folder, frozenset({0, os.getuid()}), expect_dir=True, others_can_write=lambda info, _where: False,
        untrusted_error=refused, unavailable_error=refused)
    assert found == folder


def _launcher(folder: Path) -> None:
    descriptor = launcher._parent(folder, create=False)
    assert descriptor is not None
    os.fsync(descriptor)
    os.close(descriptor)


def _config(folder: Path) -> None:
    assert setup_config_parent.config_parent_blocker(folder) is None
    setup_config_parent.prepare_config_parent(folder / "made")
    assert (folder / "made").is_dir()


def _receipt(folder: Path) -> None:
    descriptor = receipt_files.private_parent(folder / "receipts")
    os.fsync(descriptor)
    os.close(descriptor)


WALKS = {"interpreter": _interpreter, "launcher": _launcher, "cluster config": _config, "receipt": _receipt}


@pytest.mark.parametrize("walk", WALKS)
def test_a_folder_that_may_only_be_entered_does_not_stop_the_walk(own: Path, walk: str) -> None:
    WALKS[walk](own)


def test_a_new_folder_below_one_that_may_not_be_listed_is_refused_before_it_is_made(own: Path) -> None:
    """The entry of the new folder is flushed too, and the checks before a run say so."""
    own.chmod(0o300)
    new = own / "new"
    assert setup_config_parent.config_parent_blocker(new) == setup_config_parent.FOLDER_UNUSABLE
    with pytest.raises(OSError, match="may not be listed"):
        setup_config_parent.prepare_config_parent(new)
    for create in (False, True):
        with pytest.raises(OSError, match="may not be listed"):
            receipt_files.private_parent(new, create=create)
    own.chmod(0o700)
    assert list(own.iterdir()) == []


def test_the_folder_written_to_must_still_be_readable(own: Path) -> None:
    """The write ends in a flush of its folder, which needs that right; the refusal comes before any change."""
    own.chmod(0o300)
    assert setup_config_parent.config_parent_blocker(own) == setup_config_parent.FOLDER_UNUSABLE
    with pytest.raises(PermissionError):
        setup_config_parent.prepare_config_parent(own)
    with pytest.raises(PermissionError):
        launcher._parent(own, create=True)
    with pytest.raises(OSError, match="cannot be opened: Permission denied"):
        receipt_files.private_parent(own)
