"""A git call that only looks leaves the checkout's index as it was, so it never takes the user's index.lock."""
from __future__ import annotations

import importlib.util
import os
import subprocess
from pathlib import Path

import pytest

from dgx_monarch import runtime_provenance
from dgx_monarch.cli import legacy_update, update_bootstrap, update_repository

SPEC = importlib.util.spec_from_file_location(
    "dgxm_read_only_run_matrix", Path(__file__).resolve().parents[1] / "benchmark" / "run_matrix.py")
assert SPEC and SPEC.loader
run_matrix = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(run_matrix)


def _snapshot(repo: Path) -> None:
    def git(*args: str) -> subprocess.CompletedProcess[str]:
        return update_repository.git_command(repo, subprocess.run, *args)

    head = git("rev-parse", "HEAD").stdout.strip()
    assert update_repository.repository_snapshot(head, git).clean


READERS = {
    "snapshot": _snapshot,
    "recovery": lambda repo: update_bootstrap._recovery_git(repo, "status", "--porcelain=v1"),
    "plain update": lambda repo: legacy_update._contract_edited(repo),
    "provenance": lambda repo: runtime_provenance._run_git(repo, "status", "--porcelain=v1"),
    "benchmark report": lambda repo: run_matrix._git_provenance(repo),
}


@pytest.mark.parametrize("name", READERS)
def test_a_read_only_git_call_does_not_rewrite_the_index(tmp_path: Path, name: str):
    contract = tmp_path / "pyproject.toml"
    contract.write_text("[project]\nname = 'x'\n")
    for args in (["init", "-q"], ["add", "."],
                 ["-c", "user.name=t", "-c", "user.email=t@example.invalid", "commit", "-q", "-m", "x"]):
        subprocess.run(["git", "-C", str(tmp_path), *args], check=True, env={**os.environ, "GIT_CONFIG_GLOBAL": os.devnull})
    os.utime(contract, ns=(1, 1))  # the same bytes under another time, as a copy or a touch leaves them
    index = tmp_path / ".git" / "index"
    before = (index.stat().st_ino, index.stat().st_mtime_ns, index.read_bytes())
    READERS[name](tmp_path)
    assert (index.stat().st_ino, index.stat().st_mtime_ns, index.read_bytes()) == before
