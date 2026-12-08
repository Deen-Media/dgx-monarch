"""The real-ComfyUI H3 test files skip only on a ComfyUI older than 0.44.0.

Each case builds a stand-in ComfyUI tree and runs both H3 files against it in a
child pytest, as the comfy canary runs them against a real checkout: a tree
marked below 0.44.0 without the H3 modules skips; a tree of 0.47.0 whose H3
modules import but lack the names fails; a tree whose H3 module imports a
package that is not installed errors on that import; a tree with no readable
version fails rather than skips.
"""
from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from comfy_version_helpers import comfy_version

_REPO = Path(__file__).resolve().parents[1]
_FILES = ("tests/test_h3_context_windows_comfy.py", "tests/test_h3_sigma_shift_comfy.py")


def _tree(root: Path, version: str | None, files: dict[str, str]) -> Path:
    base = {"comfy/options.py": "def enable_args_parsing(enable=True):\n    return None\n",
            "comfy/model_patcher.py": "", "comfy_extras/__init__.py": ""}
    if version is not None:
        base["comfyui_version.py"] = f'# written by the build\n__version__ = "{version}"\n'
    for relative, body in {**base, **files}.items():
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(body, encoding="utf-8")
    return root


def _run(tree: Path, basetemp: Path) -> str:
    """Both H3 files in one child pytest against ``tree``, with skip and error reasons."""
    env = {name: value for name, value in os.environ.items()
           if name not in ("PYTEST_ADDOPTS", "PYTEST_PLUGINS")}
    env.update(COMFYUI_DIR=str(tree), PYTHONDONTWRITEBYTECODE="1")
    completed = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-rsE",
         f"--basetemp={basetemp}", *_FILES],
        cwd=_REPO, env=env, text=True, capture_output=True, timeout=240, check=False)
    return completed.stdout + completed.stderr


def _outcome(out: str) -> str:
    """The child's closing count line, such as ``29 skipped in 2.1s`` or ``29 errors in 2.6s``."""
    counts = re.findall(r"^\d+ (?:passed|failed|skipped|errors?)\b.* in [\d.]+s", out, re.MULTILINE)
    assert counts, out
    return counts[-1]


def test_a_comfyui_below_0_44_without_h3_skips_both_files(tmp_path):
    out = _run(_tree(tmp_path / "below", "0.43.2", {}), tmp_path / "run")
    assert "ComfyUI 0.43.2 predates MiniMax H3 context windows" in out
    assert "ComfyUI 0.43.2 predates the MiniMax H3 nodes" in out
    assert re.fullmatch(r"\d+ skipped in [\d.]+s", _outcome(out)), out


def test_a_supported_comfyui_whose_h3_names_moved_fails_both_files(tmp_path):
    tree = _tree(tmp_path / "renamed", "0.47.0", {
        "comfy_extras/nodes_minimax_h3.py": "def renamed_video_latent_t():\n    return 0\n",
        "comfy_extras/nodes_context_windows.py": "class RenamedNode:\n    pass\n"})
    out = _run(tree, tmp_path / "run")
    assert "ComfyUI 0.47.0 lacks MiniMaxH3ContextWindowsNode or nodes_minimax_h3.video_latent_t" in out
    assert "ComfyUI 0.47.0 lacks nodes_minimax_h3.PH3ImageConditioning" in out
    assert re.fullmatch(r"\d+ errors? in [\d.]+s", _outcome(out)), out


def test_an_import_fault_inside_the_h3_module_errors_and_never_skips(tmp_path):
    tree = _tree(tmp_path / "transitive", "0.47.0", {
        "comfy_extras/nodes_minimax_h3.py": "import a_package_that_is_not_installed\n",
        "comfy_extras/nodes_context_windows.py": "class MiniMaxH3ContextWindowsNode:\n    pass\n"})
    out = _run(tree, tmp_path / "run")
    assert "No module named 'a_package_that_is_not_installed'" in out
    assert "predates" not in out and " lacks " not in out, out
    assert re.fullmatch(r"\d+ errors? in [\d.]+s", _outcome(out)), out


def test_a_comfyui_with_no_readable_version_fails_rather_than_skips(tmp_path):
    out = _run(_tree(tmp_path / "unversioned", None, {}), tmp_path / "run")
    assert "ComfyUI of no readable version lacks MiniMax H3 context windows" in out
    assert re.fullmatch(r"\d+ errors? in [\d.]+s", _outcome(out)), out


@pytest.mark.parametrize(("body", "version"), [
    ('__version__ = "0.47.0"\n', (0, 47, 0)),
    ('# generated\n__version__ = "0.44.0rc1"\n', (0, 44, 0)),
    ('__version__ = "next"\n', None),
    ("__version__ = 47\n", None),
    ("not python (\n", None),
])
def test_comfy_version_reads_the_file_beside_the_comfy_package(tmp_path, body, version):
    (tmp_path / "comfy").mkdir()
    (tmp_path / "comfyui_version.py").write_text(body, encoding="utf-8")
    options = SimpleNamespace(__file__=str(tmp_path / "comfy" / "options.py"))
    assert comfy_version(options) == version
    (tmp_path / "comfyui_version.py").unlink()
    assert comfy_version(options) is None
