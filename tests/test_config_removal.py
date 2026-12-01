"""`remove_exact_config` removes only the reviewed config inode."""
from __future__ import annotations

import os
from pathlib import Path

from dgx_monarch.cli import config_removal
from dgx_monarch.cli.setup_config_io import read_snapshot


def _config(tmp_path: Path) -> Path:
    path = tmp_path / "cluster.toml"
    path.write_text("[cluster]\n")
    path.chmod(0o600)
    return path


def test_the_reviewed_config_is_removed(tmp_path: Path) -> None:
    path = _config(tmp_path)
    assert config_removal.remove_exact_config(read_snapshot(path)) is True
    assert not path.exists()


def test_a_file_swapped_in_after_the_check_is_kept(tmp_path: Path, monkeypatch) -> None:
    # The entry the opened directory names at the unlink must be the reviewed
    # inode, not whatever a writer put at the path after the content check.
    path = _config(tmp_path)
    reviewed = read_snapshot(path)

    def check_then_swap(target):
        current = read_snapshot(target)
        replacement = target.with_name("replacement.toml")
        replacement.write_text("[cluster]\n")
        replacement.chmod(0o600)
        os.replace(replacement, target)
        return current

    monkeypatch.setattr(config_removal, "read_snapshot", check_then_swap)
    assert config_removal.remove_exact_config(reviewed) is False
    assert path.exists()
    assert (path.stat().st_dev, path.stat().st_ino) != reviewed.identity


def test_a_changed_file_is_kept(tmp_path: Path) -> None:
    path = _config(tmp_path)
    reviewed = read_snapshot(path)
    path.write_text("[cluster]\n# edited\n")
    assert config_removal.remove_exact_config(reviewed) is False
    assert path.exists()
