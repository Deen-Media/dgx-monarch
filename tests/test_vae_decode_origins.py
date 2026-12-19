"""The decode revision belongs to the checkout imported before the first unit."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import pytest

from dgx_monarch import vae_decode_env as env
from test_comfy_bootstrap_latch import _rig


@pytest.fixture(autouse=True)
def fresh_process(monkeypatch):
    monkeypatch.setattr(env, "_LOADED_COMFY", [])
    for name in list(sys.modules):
        if name == "comfy" or name.startswith("comfy.") or name == "folder_paths":
            monkeypatch.delitem(sys.modules, name)


def _checkout(root, commit, layout="detached"):
    """Write only fixture metadata, including a separate HEAD for each linked tree."""
    (root / "comfy").mkdir(parents=True, exist_ok=True)
    for name in ("model_management.py", "sd.py"):
        (root / "comfy" / name).touch()
    if commit is None:
        return
    git = root / ".git"
    if layout == "linked":
        common = root.parent / "common"
        linked = common / "worktrees" / root.name
        linked.mkdir(parents=True, exist_ok=True)
        git.write_text(f"gitdir: {linked}\n", encoding="utf-8")
        (linked / "commondir").write_text("../..\n", encoding="utf-8")
        (linked / "HEAD").write_text(commit + "\n", encoding="utf-8")
        return
    git.mkdir(exist_ok=True)
    ref = "refs/heads/main"
    head = commit if layout == "detached" else "ref: " + ref
    (git / "HEAD").write_text(head + "\n", encoding="utf-8")
    if layout == "loose":
        (git / ref).parent.mkdir(parents=True, exist_ok=True)
        (git / ref).write_text(commit + "\n", encoding="utf-8")
    elif layout == "packed":
        (git / "packed-refs").write_text(f"{commit} {ref}\n", encoding="utf-8")


def _install(monkeypatch, root, *, ordinary=False, sd=False):
    package = ModuleType("comfy")
    package.__path__ = [str(root / "comfy")]
    package.__file__ = None
    if ordinary:
        init = root / "comfy" / "__init__.py"
        init.touch()
        package.__file__ = str(init)
        package.__spec__ = importlib.util.spec_from_file_location("comfy", init)
    monkeypatch.setitem(sys.modules, "comfy", package)
    for leaf in (("model_management", "sd") if sd else ("model_management",)):
        name = "comfy." + leaf
        file = root / "comfy" / (leaf + ".py")
        module = importlib.util.module_from_spec(importlib.util.spec_from_file_location(name, file))
        setattr(package, leaf, module)
        monkeypatch.setitem(sys.modules, name, module)
    return package


@pytest.mark.parametrize("ordinary", [False, True])
@pytest.mark.parametrize("sd", [False, True])
@pytest.mark.parametrize("layout", ["detached", "loose", "packed", "linked"])
def test_only_loaded_origins_identify_the_first_checkout(tmp_path, monkeypatch, ordinary, sd, layout):
    source = tmp_path / "loaded"
    unrelated = tmp_path / "elsewhere"
    _checkout(source, "a" * 40, layout)
    _checkout(unrelated, "b" * 40)
    monkeypatch.chdir(unrelated)
    monkeypatch.setenv("COMFYUI_DIR", str(unrelated))
    monkeypatch.setenv("COMFY_DIR", str(unrelated))
    _install(monkeypatch, source, ordinary=ordinary, sd=sd)
    assert env.loaded_comfy_commit() == "a" * 12
    _checkout(source, "c" * 40, layout)
    assert env.loaded_comfy_commit() == "a" * 12


@pytest.mark.parametrize("layout", ["detached", "loose", "packed", "linked"])
@pytest.mark.parametrize("bad", ["a" * 12, "a" * 39, "a" * 39 + "z", "a" * 40 + "junk", "0" * 40])
def test_a_plausible_short_prefix_cannot_hide_a_bad_revision(tmp_path, monkeypatch, bad, layout):
    _checkout(tmp_path, bad, layout)
    _install(monkeypatch, tmp_path, ordinary=True)
    assert env.loaded_comfy_commit() == "unknown"
    _checkout(tmp_path, "b" * 40, layout)
    assert env.loaded_comfy_commit() == "unknown"


@pytest.mark.parametrize("conflict", ["file", "spec", "both", "paths", "child", "alias"])
def test_disjoint_origins_are_not_one_checkout(tmp_path, monkeypatch, conflict):
    first, second = tmp_path / "first", tmp_path / "second"
    _checkout(first, "a" * 40)
    _checkout(second, "b" * 40)
    package = _install(monkeypatch, first, ordinary=True, sd=True)
    other = second / "comfy" / "sd.py"
    if conflict in ("file", "both"):
        package.sd.__file__ = str(other)
    if conflict in ("spec", "both"):
        package.sd.__spec__.origin = str(other)
    if conflict == "paths":
        package.__path__.append(str(second / "comfy"))
    if conflict == "child":
        path = second / "comfy" / "ops.py"
        path.touch()
        module = importlib.util.module_from_spec(importlib.util.spec_from_file_location("comfy.ops", path))
        package.ops = module
        monkeypatch.setitem(sys.modules, "comfy.ops", module)
    if conflict == "alias":
        package.model_management = ModuleType("comfy.model_management")
    assert env.loaded_comfy_commit() == "unknown"


@pytest.mark.parametrize("missing", ["module", "git"])
def test_a_later_checkout_cannot_repair_missing_initial_evidence(tmp_path, monkeypatch, missing):
    _checkout(tmp_path, None)
    if missing == "git":
        _install(monkeypatch, tmp_path)
    assert env.loaded_comfy_commit() == "unknown"
    _checkout(tmp_path, "b" * 40)
    _install(monkeypatch, tmp_path, ordinary=True, sd=True)
    assert env.loaded_comfy_commit() == "unknown"


def test_two_linked_checkouts_have_independent_loaded_revisions(tmp_path, monkeypatch):
    def process(name, revision):
        root = tmp_path / name
        _checkout(root, revision * 40, "linked")
        monkeypatch.setattr(env, "_LOADED_COMFY", [])
        _install(monkeypatch, root)
        return env.loaded_comfy_commit()

    assert process("first", "a") == "a" * 12
    assert process("second", "b") == "b" * 12


def test_worker_captures_the_namespace_before_sd_is_imported(tmp_path, monkeypatch, isolated_environ):
    bridge, directory = _rig(tmp_path, monkeypatch, lambda: None, lambda _enabled, **_kw: False)
    root = Path(directory)
    _checkout(root, "a" * 40)
    bridge.ensure_comfy(directory, {}, gpus_per_host=1)
    assert "comfy.model_management" in sys.modules and "comfy.sd" not in sys.modules
    _checkout(root, "b" * 40)
    assert env.loaded_comfy_commit() == "a" * 12
