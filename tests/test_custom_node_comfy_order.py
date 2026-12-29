"""A custom node pack that loads in ComfyUI loads in the Worker too (real ComfyUI, CPU).

ComfyUI loads its built-in extra nodes before any custom pack, and a pack may
rely on that: one that imports ``comfy_extras.nodes_latent`` first meets a
circular import inside ComfyUI's own extras (``nodes_latent`` imports
``nodes_post_processing``, which imports back from ``nodes_latent``). The
Worker runs ComfyUI's own loader for the extras before its packs. Each case
runs the Worker's real loader against a real ComfyUI in a child process, so
the 140-odd extras modules and the headless server stub never reach this
pytest process. The ordinary CI job has no ComfyUI, so these cases skip there.

ComfyUI also puts its ``comfy`` folder on ``sys.path`` before its packs load,
so a pack may import an inner module by its bare name. It runs each pack's
``prestartup_script.py`` too; a Worker does not, and says so.
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from checkout_dir_helpers import comfy_dir_configured, optional_comfy_dir
from comfy_version_helpers import fail_if_supported

REPO = Path(__file__).resolve().parents[1]


def _comfy() -> Path:
    comfy = optional_comfy_dir()
    if comfy is None:
        pytest.skip("no ComfyUI checkout (the comfy-canary job covers it)")
    if not (comfy / "comfy_extras" / "nodes_latent.py").is_file():
        if comfy_dir_configured():
            pytest.fail(f"COMFYUI_DIR or COMFY_DIR names no ComfyUI checkout: {comfy}")
        pytest.skip("no ComfyUI checkout (the comfy-canary job covers it)")
    return comfy

_CHILD = """
import sys
comfy, custom, preload = sys.argv[1], sys.argv[2], sys.argv[3] == "1"
sys.argv = ["dgx-monarch-worker", "--cpu"]
sys.path.insert(0, comfy)
import comfy.options
comfy.options.enable_args_parsing()
import comfy.model_management
import folder_paths
folder_paths.folder_names_and_paths["custom_nodes"] = ([custom], set())
from dgx_monarch.actor import comfy_custom_nodes
if not preload:
    comfy_custom_nodes.preload_builtin_extras = lambda: None  # the Worker as it was
comfy_custom_nodes.load_custom_node_modules()
import utils.extra_config  # ComfyUI's own package, which comfy/utils.py must not hide
print("PACK_LOADED" if any(name.endswith("extras_user") for name in sys.modules) else "PACK_FAILED")
"""


# What a published pack does: take a node class from ComfyUI's extras at import.
_EXTRAS_USER = "from comfy_extras.nodes_latent import LatentBatch  # noqa: F401\n"


def _pack(tmp_path: Path, source: str) -> Path:
    custom = tmp_path / "custom_nodes"
    pack = custom / "extras_user"
    pack.mkdir(parents=True)
    (pack / "__init__.py").write_text(source + "NODE_CLASS_MAPPINGS = {}\n")
    return custom


def _run(tmp_path: Path, comfy: Path, preload: bool, source: str = _EXTRAS_USER) -> subprocess.CompletedProcess:
    env = {**os.environ, "PYTHONPATH": str(REPO / "src"), "CUDA_VISIBLE_DEVICES": "",
           "TMPDIR": str(tmp_path)}
    env.pop("DGXM_NO_CUSTOM_NODES", None)
    return subprocess.run(
        [sys.executable, "-c", _CHILD, str(comfy), str(_pack(tmp_path, source)), "1" if preload else "0"],
        capture_output=True, text=True, timeout=240, env=env, cwd=tmp_path)


def _comfy_extras_import_each_other(comfy: Path) -> bool:
    latent = (comfy / "comfy_extras" / "nodes_latent.py").read_text()
    post = comfy / "comfy_extras" / "nodes_post_processing.py"
    return ("comfy_extras.nodes_post_processing" in latent and post.is_file()
            and "from comfy_extras.nodes_latent import" in post.read_text())


def test_a_pack_that_imports_comfys_extras_loads_in_the_worker(tmp_path):
    comfy = _comfy()
    result = _run(tmp_path / "with", comfy, preload=True)
    assert "PACK_LOADED" in result.stdout, result.stdout + result.stderr
    assert "failed to import in the worker" not in result.stderr


def test_without_comfys_order_the_same_pack_fails_where_comfys_extras_import_each_other(tmp_path):
    """The control: it shows the case above exercises the cycle this ComfyUI still has."""
    comfy = _comfy()
    if not _comfy_extras_import_each_other(comfy):
        pytest.skip("this ComfyUI's nodes_latent and nodes_post_processing no longer import each other")
    result = _run(tmp_path / "without", comfy, preload=False)
    assert "PACK_FAILED" in result.stdout, result.stdout + result.stderr
    assert "partially initialized module 'comfy_extras.nodes_latent'" in result.stderr


def test_a_pack_that_imports_an_inner_module_by_its_bare_name_loads_in_the_worker(tmp_path):
    # utils.extra_config: a pack still gets ComfyUI's own utils package, not comfy/utils.py. ComfyUI's
    # server module has imported it here; test_comfy_custom_nodes.py has the case where nothing has.
    result = _run(tmp_path, _comfy(), preload=True,
                  source="import model_management\nimport utils.extra_config\nmodel_management.get_torch_device\n")
    assert "PACK_LOADED" in result.stdout, result.stdout + result.stderr
    assert "failed to import in the worker" not in result.stderr


_POLICY_CHILD = """
import importlib, sys
comfy, pack = sys.argv[1], sys.argv[2]
sys.argv = ["dgx-monarch-worker", "--cpu"]
sys.path.insert(0, comfy)
from dgx_monarch.actor import comfy_custom_nodes as packs
assert packs._pack_policy() is None  # a stock build requires none
governance = importlib.import_module("app.governance")
governance.GOVERNANCE_REQUIRED = True  # and no signed policy lies beside it
try:
    packs._pack_policy()
except packs._PolicyUnavailable:
    print("NO_POLICY_REFUSES")
governance.initialize = lambda: governance.set_custom_node_policy("blocklist", frozenset({"extras_user"}), {})
policy = packs._pack_policy()
print("PACK_REFUSED" if packs._policy_refusal(policy, pack) else "PACK_ADMITTED")
print(type(policy.pack_module_spec("x", pack + "/__init__.py").loader).__name__)
"""


def test_the_worker_asks_comfys_own_pack_policy(tmp_path):
    comfy = _comfy()
    if not (comfy / "app" / "governance.py").is_file():
        options = SimpleNamespace(__name__="comfy.options", __file__=str(comfy / "comfy" / "options.py"))
        fail_if_supported(options, "app/governance.py")
    env = {**os.environ, "PYTHONPATH": str(REPO / "src"), "CUDA_VISIBLE_DEVICES": "", "TMPDIR": str(tmp_path)}
    result = subprocess.run(
        [sys.executable, "-c", _POLICY_CHILD, str(comfy), str(_pack(tmp_path, "") / "extras_user")],
        capture_output=True, text=True, timeout=240, env=env, cwd=tmp_path)
    assert result.stdout.split() == ["NO_POLICY_REFUSES", "PACK_REFUSED", "_SourceOnlyLoader"], (
        result.stdout + result.stderr)
