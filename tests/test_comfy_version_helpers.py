"""The real-ComfyUI test files skip only on a ComfyUI older than the release that added what they read.

Each case builds a stand-in ComfyUI tree and runs the files against it in a
child pytest, as the comfy canary runs them against a real checkout: a tree
marked below that release without the modules skips; a tree of 0.47.0 whose H3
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

import test_h3_head_form_comfy as head_form_mod
import test_h3_sharded_masked_rows_comfy as masked_rows_mod
import test_h3_sigma_shift_comfy as shift_mod
import test_minimax_h3_image_comfy as h3_image_mod
import test_vae_decode_relief as vae_relief_mod
import test_vae_encode_item as vae_encode_mod
from comfy_version_helpers import comfy_version, stock_module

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


def _run(tree: Path, basetemp: Path, files: tuple[str, ...] = _FILES) -> str:
    """Run real-ComfyUI test files in one child pytest against ``tree``."""
    env = {name: value for name, value in os.environ.items()
           if name not in ("COMFY_DIR", "COMFYUI_DIR", "PYTEST_ADDOPTS", "PYTEST_PLUGINS")}
    env.update(COMFYUI_DIR=str(tree), PYTHONDONTWRITEBYTECODE="1")
    completed = subprocess.run(
        [sys.executable, "-B", "-m", "pytest", "-q", "-p", "no:cacheprovider", "-rsE",
         f"--basetemp={basetemp}", *files],
        cwd=_REPO, env=env, text=True, capture_output=True, timeout=240, check=False)
    return completed.stdout + completed.stderr


def _outcome(out: str) -> str:
    """The child's closing count line, such as ``29 skipped in 2.1s`` or ``29 errors in 2.6s``."""
    counts = re.findall(r"^\d+ (?:passed|failed|skipped|errors?)\b.* in [\d.]+s", out, re.MULTILINE)
    assert counts, out
    return counts[-1]


def test_a_comfyui_below_0_30_without_h3_skips_both_files(tmp_path):
    out = _run(_tree(tmp_path / "below", "0.29.0", {}), tmp_path / "run")
    assert "ComfyUI 0.29.0 predates MiniMax H3 context windows" in out
    assert "(ComfyUI 0.44.0 added it)" in out
    assert "ComfyUI 0.29.0 predates the MiniMax H3 nodes" in out
    assert "(ComfyUI 0.30.0 added it)" in out
    assert re.fullmatch(r"\d+ skipped in [\d.]+s", _outcome(out)), out


def test_a_comfyui_between_0_30_and_0_44_skips_only_what_0_44_added(tmp_path):
    """H3 itself and Skip Layer Guidance are older than 0.43.2, so a tree of that release that
    lacks their modules fails the files that read them; the context windows came later and skip."""
    out = _run(_tree(tmp_path / "between", "0.43.2", _extra_base({})), tmp_path / "run",
               (*_FILES, "tests/test_skip_layer_guidance_comfy.py"))
    assert "ComfyUI 0.43.2 predates MiniMax H3 context windows" in out
    assert "ComfyUI 0.43.2 lacks the MiniMax H3 nodes" in out
    assert "ComfyUI 0.43.2 lacks Skip Layer Guidance" in out
    assert "predates the MiniMax H3 nodes" not in out and "predates Skip Layer Guidance" not in out, out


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
    ('__version__: str = "0.47.0"\n', (0, 47, 0)),
    ('__version__: str = "0.46.0"\n__version__ = "0.47.0"\n', (0, 47, 0)),
    ('__version__ = "0.47.0"\n__version__: str = "0.46.0"\n', (0, 46, 0)),
    ('__version__: str = "0.47.0"\n__version__ = get_version()\n', None),
    ('__version__: str = "0.47.0"\nif True:\n    __version__ = "0.48.0"\n', None),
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


def _gated_import(tmp_path, monkeypatch, version, body=None):
    """``stock_module`` on a tree of ``version`` whose family package holds ``body``, or nothing."""
    package = f"comfy_family_{tmp_path.name}".replace("-", "_").lower()
    (tmp_path / "comfy").mkdir()
    (tmp_path / "comfyui_version.py").write_text(f'__version__ = "{version}"\n', encoding="utf-8")
    if body is not None:
        (tmp_path / f"{package}.py").write_text(body, encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setitem(sys.modules, "comfy.options",
                        SimpleNamespace(__file__=str(tmp_path / "comfy" / "options.py")))
    try:
        return stock_module(package)
    finally:
        sys.modules.pop(package, None)


@pytest.mark.parametrize("version", ["0.45.0", "0.50.0", "next"])
def test_a_stock_module_missing_on_a_supported_comfyui_fails(tmp_path, monkeypatch, version):
    with pytest.raises(pytest.fail.Exception, match=" lacks comfy_family_"):
        _gated_import(tmp_path, monkeypatch, version)


def test_a_stock_module_missing_below_the_oldest_supported_comfyui_skips(tmp_path, monkeypatch):
    with pytest.raises(pytest.skip.Exception, match=r"older than 0\.45\.0, the oldest supported one"):
        _gated_import(tmp_path, monkeypatch, "0.44.0")


def test_a_stock_module_that_is_there_is_returned_or_errors_on_its_own_import(tmp_path, monkeypatch):
    (tmp_path / "there").mkdir()
    (tmp_path / "broken").mkdir()
    assert _gated_import(tmp_path / "there", monkeypatch, "0.50.0", "VALUE = 3\n").VALUE == 3
    with pytest.raises(ModuleNotFoundError, match="a_package_that_is_not_installed"):
        _gated_import(tmp_path / "broken", monkeypatch, "0.50.0", "import a_package_that_is_not_installed\n")


def test_no_test_file_skips_a_stock_module_that_is_missing():
    """``importorskip`` of a ComfyUI module hides a rename; ``stock_module`` reports it. The two
    modules every other import rests on may skip: there no ComfyUI runs on this host. A name
    held in a variable is refused too, since this reads only a name that is written out."""
    allowed = {"comfy.options", "comfy.ops"}
    called = re.compile(r'importorskip\(\s*(?:"(?=comfy\.|comfy_extras))?([A-Za-z_][\w.]*)')
    found = {f"{path.name}: {name}" for path in sorted((_REPO / "tests").rglob("*.py"))
             for name in called.findall(path.read_text(encoding="utf-8")) if name not in allowed}
    assert not found, found


_EXTRA_FILES = (
    "tests/test_p_h3_image_comfy_exactness.py",
    "tests/test_skip_layer_guidance_comfy.py",
    "tests/test_vae_decode_split_comfy.py",
)


def _extra_base(extra_files: dict[str, str]) -> dict[str, str]:
    base = {
        "comfy/sd.py": "class VAE:\n    def decode_tiled_3d(self, *a, **k): pass\n",
        "comfy/utils.py": "def tiled_scale_multidim(*a, **k): pass\n",
    }
    return {**base, **extra_files}


def test_p_h3_slg_and_vae_split_skip_on_an_older_comfyui_and_fail_on_supported_or_unreadable(tmp_path):
    below = _tree(tmp_path / "below_extra", "0.3.43", _extra_base({}))
    out_below = _run(below, tmp_path / "run_below_extra", _EXTRA_FILES)
    assert "ComfyUI 0.3.43 predates p-h3-image" in out_below, out_below
    assert "ComfyUI 0.3.43 predates Skip Layer Guidance" in out_below, out_below
    assert "ComfyUI 0.3.43 predates MiniMax H3 VAE" in out_below, out_below
    assert re.fullmatch(r"\d+ skipped in [\d.]+s", _outcome(out_below)), out_below

    supported_missing = _tree(tmp_path / "sup_extra", "0.47.0", _extra_base({}))
    out_sup = _run(supported_missing, tmp_path / "run_sup_extra", _EXTRA_FILES)
    assert "ComfyUI 0.47.0 lacks p-h3-image" in out_sup, out_sup
    assert "ComfyUI 0.47.0 lacks Skip Layer Guidance" in out_sup, out_sup
    assert "ComfyUI 0.47.0 lacks MiniMax H3 VAE" in out_sup, out_sup
    assert re.fullmatch(r"\d+ errors? in [\d.]+s", _outcome(out_sup)), out_sup

    unversioned = _tree(tmp_path / "unver_extra", None, _extra_base({}))
    out_unver = _run(unversioned, tmp_path / "run_unver_extra", _EXTRA_FILES)
    assert "ComfyUI of no readable version lacks p-h3-image" in out_unver, out_unver
    assert "ComfyUI of no readable version lacks Skip Layer Guidance" in out_unver, out_unver
    assert "ComfyUI of no readable version lacks MiniMax H3 VAE" in out_unver, out_unver
    assert re.fullmatch(r"\d+ errors? in [\d.]+s", _outcome(out_unver)), out_unver


def test_p_h3_slg_and_vae_split_propagate_transitive_import_faults(tmp_path):
    tree = _tree(tmp_path / "transitive_extra", "0.47.0", _extra_base({
        "comfy/ldm/__init__.py": "",
        "comfy/ldm/minimax/__init__.py": "",
        "comfy/ldm/minimax/model.py": "import missing_dep_h3_model\n",
        "comfy/ldm/minimax/vae.py": "import missing_dep_h3_vae\n",
        "comfy_extras/nodes_slg.py": "import missing_dep_slg\n",
    }))
    out = _run(tree, tmp_path / "run_transitive_extra", _EXTRA_FILES)
    assert "No module named 'missing_dep_h3_model'" in out, out
    assert "No module named 'missing_dep_slg'" in out, out
    assert "No module named 'missing_dep_h3_vae'" in out, out
    assert "predates" not in out and " lacks " not in out, out
    assert re.fullmatch(r"\d+ errors? in [\d.]+s", _outcome(out)), out


def test_overlapping_gated_module_transitive_import_faults_error_and_never_skip(tmp_path):
    """A module under one import gate raising ModuleNotFoundError for another gated module must fail, not skip."""
    tree = _tree(tmp_path / "overlap_below", "0.43.2", _extra_base({
        "comfy/ldm/__init__.py": "",
        "comfy/ldm/minimax/__init__.py": "",
        "comfy/ldm/minimax/model.py": "import comfy_extras.nodes_minimax_h3\n",
        "comfy_extras/nodes_context_windows.py": "import comfy_extras.nodes_minimax_h3\n",
    }))
    out = _run(
        tree,
        tmp_path / "run_overlap_below",
        ("tests/test_h3_context_windows_comfy.py", "tests/test_p_h3_image_comfy_exactness.py"),
    )
    assert "No module named 'comfy_extras.nodes_minimax_h3'" in out, out
    assert "predates" not in out and " lacks " not in out, out
    assert re.fullmatch(r"\d+ errors? in [\d.]+s", _outcome(out)), out


@pytest.mark.parametrize(
    ("target_mod", "fixture_name"),
    [
        (shift_mod, "comfy"),
        (head_form_mod, "comfy"),
        (masked_rows_mod, "comfy"),
        (h3_image_mod, "comfy"),
        (vae_relief_mod, "comfy_sd"),
        (vae_encode_mod, "comfy_sd"),
    ],
)
def test_broken_comfy_options_in_default_checkout_errors_instead_of_skipping(
    tmp_path, monkeypatch, target_mod, fixture_name,
):
    """When comfy/options.py exists in an unconfigured checkout, a transitive import error must fail, not skip."""
    broken = _tree(tmp_path / f"broken_options_{target_mod.__name__}", "0.47.0", {
        "comfy/options.py": "import missing_options_dep\n",
    })
    monkeypatch.delenv("COMFY_DIR", raising=False)
    monkeypatch.delenv("COMFYUI_DIR", raising=False)
    monkeypatch.setattr(target_mod, "optional_comfy_dir", lambda: broken)
    gen = getattr(target_mod, fixture_name).__wrapped__()
    try:
        try:
            with pytest.raises(ModuleNotFoundError, match="missing_options_dep"):
                next(gen)
        except pytest.skip.Exception as skipped:
            pytest.fail(f"{target_mod.__name__}.{fixture_name} skipped on broken comfy.options: {skipped}")
    finally:
        gen.close()
