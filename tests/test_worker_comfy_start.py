"""A Worker searches the folders this host's ComfyUI searches.

ComfyUI adds model folders in its ``main.py``, which a Worker never runs: the
folders of ``extra_model_paths.yaml`` and the model folders under ``output``.
The Monarch loaders list a file from any of them, so a Worker that skipped the
step refused a file that was on its disk. The stub cases run everywhere; the
last two run the Worker's real bootstrap on a real ComfyUI in a child process
on the CPU, and skip where there is no checkout.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import types
from pathlib import Path

import pytest

from checkout_dir_helpers import comfy_dir_configured, optional_comfy_dir
from dgx_monarch.actor import comfy_start, model_paths

REPO = Path(__file__).resolve().parents[1]
OUTPUT_KINDS = ["checkpoints", "clip", "vae", "diffusion_models", "loras"]


def _stock(monkeypatch, load=None) -> list[tuple]:
    """Stand-ins for the ComfyUI modules the step calls, recording each call."""
    calls: list[tuple] = []
    folder_paths = types.ModuleType("folder_paths")
    folder_paths.get_output_directory = lambda: "/comfy/output"
    folder_paths.add_model_folder_path = lambda kind, folder: calls.append((kind, folder))
    monkeypatch.setitem(sys.modules, "folder_paths", folder_paths)

    def read(path):
        calls.append(("yaml", path))
        if load is not None:
            raise load

    package = types.ModuleType("utils")
    package.extra_config = types.ModuleType("utils.extra_config")
    package.extra_config.load_extra_path_config = read
    monkeypatch.setitem(sys.modules, "utils", package)
    monkeypatch.setitem(sys.modules, "utils.extra_config", package.extra_config)
    return calls


def test_the_yaml_beside_the_real_checkout_is_read_before_the_output_folders(tmp_path, monkeypatch):
    checkout = tmp_path / "checkout"
    checkout.mkdir()
    (checkout / "main.py").write_text("")
    (checkout / "extra_model_paths.yaml").write_text("")
    linked = tmp_path / "ComfyUI"
    linked.symlink_to(checkout)
    calls = _stock(monkeypatch)
    comfy_start.add_model_folders(str(linked))
    assert calls == [("yaml", str(checkout.resolve() / "extra_model_paths.yaml")),
                     *((kind, f"/comfy/output/{kind}") for kind in OUTPUT_KINDS)]


def test_without_the_yaml_only_the_output_folders_are_added(tmp_path, monkeypatch):
    calls = _stock(monkeypatch, load=AssertionError("there is no file to read"))
    comfy_start.add_model_folders(str(tmp_path))
    assert calls == [(kind, f"/comfy/output/{kind}") for kind in OUTPUT_KINDS]


class _YamlError(Exception):
    """Like PyYAML's own: its text has the line and column, on two lines, and its repr has objects."""

    def __str__(self) -> str:
        return 'mapping values are not allowed here\n  in "extra_model_paths.yaml", line 4, column 5'


def test_a_yaml_that_cannot_be_read_stops_the_start_and_is_named(tmp_path, monkeypatch):
    broken = _YamlError("mapping values are not allowed here", object())
    calls = _stock(monkeypatch, load=broken)
    config = tmp_path / "extra_model_paths.yaml"
    config.write_text("a: b: c")
    with pytest.raises(RuntimeError) as caught:
        comfy_start.add_model_folders(str(tmp_path))
    text = str(caught.value)
    assert caught.value.__cause__ is broken
    assert str(config.resolve()) in text and "\n" not in text
    assert ('(_YamlError: mapping values are not allowed here in "extra_model_paths.yaml", '
            'line 4, column 5). ComfyUI takes') in text
    assert "Correct the file or remove it, then click Reset attached mesh" in text
    assert [kind for kind, _path in calls] == ["yaml"]


def test_a_missing_model_names_the_folders_searched_and_how_to_add_one(monkeypatch):
    folder_paths = types.ModuleType("folder_paths")
    folder_paths.get_full_path = lambda _kind, _name: None
    folder_paths.get_folder_paths = lambda kind: [f"/comfy/models/{kind}", f"/comfy/output/{kind}"]
    monkeypatch.setitem(sys.modules, "folder_paths", folder_paths)
    with pytest.raises(FileNotFoundError) as caught:
        model_paths.resolve_model_path("loras", "a.safetensors")
    text = str(caught.value)
    assert text.startswith("model 'a.safetensors' (kind 'loras') was not found here. Cluster renders need "
                           "the model present on every worker host under the same name. ")
    assert "This Worker looked in /comfy/models/loras, /comfy/output/loras." in text
    assert "extra_model_paths.yaml in the ComfyUI folder of every worker host" in text
    assert "--extra-model-paths-config" in text and "--models-directory" in text


def test_a_kind_without_folders_still_refuses_in_words(monkeypatch):
    folder_paths = types.ModuleType("folder_paths")
    folder_paths.get_full_path = lambda _kind, _name: None

    def unknown(kind):
        raise KeyError(kind)

    folder_paths.get_folder_paths = unknown
    monkeypatch.setitem(sys.modules, "folder_paths", folder_paths)
    with pytest.raises(FileNotFoundError, match="was not found here") as caught:
        model_paths.resolve_model_path("no_such_kind", "a.safetensors")
    assert "looked in" not in str(caught.value)


# --- against a real ComfyUI -----------------------------------------------------------

_CHILD = """
import json, sys
root = sys.argv[1]
sys.argv = ["dgx-monarch-worker"]
sys.path.insert(0, root)
import comfy.cli_args
comfy.cli_args.args.cpu = True  # the one thing this child changes: no GPU here
from dgx_monarch.actor import comfy_bridge, model_store
found = {}
try:
    comfy_bridge.ensure_comfy(root, {})
except Exception as exc:
    found["bootstrap"] = str(exc)
else:
    import folder_paths
    for kind, name in (("checkpoint", "outside.safetensors"), ("lora", "outside_lora.safetensors"),
                       ("saved lora", "saved_lora.safetensors")):
        base, loras = ("inside.safetensors", [{"name": name, "strength": 1.0}])
        if kind == "checkpoint":
            base, loras = name, []
        try:
            model_store.request_artifact_identity(base, loras)
            found[kind] = "found"
        except Exception as exc:
            found[kind] = f"{type(exc).__name__}: {exc}"
    found["pack"] = any(name.endswith("outside_pack") for name in sys.modules)
    found["order"] = folder_paths.get_folder_paths("diffusion_models")
print("RESULT " + json.dumps(found))
"""

# Files that find their own folder by their real path, so a link would lead back to the checkout.
_COPIED = ("folder_paths.py", "main.py", "nodes.py")
# __pycache__ is the root's own too: through a link the child would write bytecode into the checkout.
_OWN = ("models", "output", "input", "temp", "user", "custom_nodes", "extra_model_paths.yaml", ".git", "__pycache__")


def _comfy_root(tmp_path: Path) -> Path:
    """A ComfyUI with its own models, output and extra_model_paths.yaml, on the checkout's code."""
    comfy = optional_comfy_dir()
    if comfy is None or not (comfy / "utils" / "extra_config.py").is_file():
        if comfy_dir_configured():
            pytest.fail(f"COMFYUI_DIR or COMFY_DIR names no ComfyUI checkout: {comfy}")
        pytest.skip("no ComfyUI checkout (the comfy-canary job covers it)")
    root = tmp_path / "ComfyUI"
    root.mkdir()
    for entry in comfy.iterdir():
        if entry.name in _COPIED:
            shutil.copyfile(entry, root / entry.name)
        elif entry.name not in _OWN:
            (root / entry.name).symlink_to(entry.resolve())
    outside = tmp_path / "outside"
    files = [root / "models" / "diffusion_models" / "inside.safetensors",
             root / "output" / "loras" / "saved_lora.safetensors",
             outside / "unets" / "outside.safetensors",
             outside / "loras" / "outside_lora.safetensors"]
    for index, path in enumerate(files):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(bytes([index]) * 64)
    pack = outside / "packs" / "outside_pack"
    pack.mkdir(parents=True)
    (pack / "__init__.py").write_text("NODE_CLASS_MAPPINGS = {}\n")
    (root / "custom_nodes").mkdir()
    # A relative base_path counts from the yaml's own folder, as ComfyUI reads it.
    (root / "extra_model_paths.yaml").write_text(
        "shared:\n    base_path: ../outside\n    is_default: true\n"
        "    diffusion_models: unets\n    loras: loras\n    custom_nodes: packs\n")
    return root


def _bootstrap(tmp_path: Path, root: Path) -> dict:
    env = {**os.environ, "PYTHONPATH": str(REPO / "src"), "CUDA_VISIBLE_DEVICES": "",
           "HOME": str(tmp_path), "TMPDIR": str(tmp_path),
           # The linked packages are the checkout's: their bytecode would go into it.
           "PYTHONDONTWRITEBYTECODE": "1"}
    env.pop("DGXM_NO_CUSTOM_NODES", None)
    ran = subprocess.run([sys.executable, "-c", _CHILD, str(root)], capture_output=True, text=True,
                         timeout=240, env=env, cwd=tmp_path)
    lines = [line for line in ran.stdout.splitlines() if line.startswith("RESULT ")]
    assert lines, ran.stdout + ran.stderr
    return json.loads(lines[-1][len("RESULT "):])


def test_the_worker_finds_files_and_packs_in_comfyuis_extra_folders(tmp_path):
    root = _comfy_root(tmp_path)
    found = _bootstrap(tmp_path, root)
    assert {kind: found.get(kind) for kind in ("checkpoint", "lora", "saved lora")} == {
        "checkpoint": "found", "lora": "found", "saved lora": "found"}, found
    assert found["pack"], "the pack in the extra custom_nodes folder was not loaded"
    models = root.resolve() / "models"
    assert found["order"] == [  # is_default first and output last, as ComfyUI orders them
        str((tmp_path / "outside" / "unets").resolve()), str(models / "unet"),
        str(models / "diffusion_models"), str(root.resolve() / "output" / "diffusion_models")]


def test_the_worker_stops_at_a_yaml_comfyui_cannot_read(tmp_path):
    root = _comfy_root(tmp_path)
    (root / "extra_model_paths.yaml").write_text(  # the third key stands one column too far left
        "shared:\n    base_path: ../outside\n    loras: loras\n   custom_nodes: packs\n")
    refusal = _bootstrap(tmp_path, root).get("bootstrap", "")
    assert f"could not read {str(root.resolve() / 'extra_model_paths.yaml')!r}" in refusal, refusal
    assert "line 4, column 4" in refusal and "Mark object" not in refusal, refusal
