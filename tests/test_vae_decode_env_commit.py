"""The ComfyUI commit a Worker-assisted VAE decode compares is the one each process loaded.

A checkout pulled or switched under a running process leaves the code that
process runs as it was. A commit read from disk at each decode would then
claim a match the code does not have, and the Worker would decode its units
with other code. So each process reads its commit once, from the checkout it
imported ``comfy`` from, as soon as it has imported it: a Worker in its
ComfyUI bootstrap, the driver when ComfyUI loads this package.
"""
from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from dgx_monarch import vae_decode_env
from test_comfy_bootstrap_latch import _rig

REPO = Path(__file__).resolve().parents[1]


def _at(root, commit):
    """``root``'s git HEAD set to ``commit``, detached, as a checkout after a pull or a switch."""
    (root / ".git").mkdir(parents=True, exist_ok=True)
    (root / ".git" / "HEAD").write_text(commit + "\n", encoding="utf-8")


@pytest.fixture
def loaded(tmp_path, monkeypatch):
    """A process that imported ComfyUI from a checkout at commit a..., and has read no commit yet."""
    root = tmp_path / "ComfyUI"
    for name in ("comfy/__init__.py", "folder_paths.py"):
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text("", encoding="utf-8")
    _at(root, "a" * 40)
    for name, file in (("comfy", root / "comfy" / "__init__.py"), ("folder_paths", root / "folder_paths.py")):
        module = types.ModuleType(name)
        module.__file__ = str(file)
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr(vae_decode_env, "_LOADED_COMFY", [], raising=False)
    return root


def _vae():
    return SimpleNamespace(first_stage_model=torch.nn.Linear(2, 2))


def test_a_checkout_changed_under_a_running_worker_reads_as_the_commit_it_loaded(loaded):
    here = vae_decode_env.describe(_vae())
    assert here["comfy"] == "a" * 12
    _at(loaded, "b" * 40)  # pulled on disk; the process still runs commit a's code
    here = vae_decode_env.describe(_vae())
    assert here["comfy"] == "a" * 12
    # A driver that runs commit b: the Worker declines rather than decode with a's code.
    assert vae_decode_env.mismatches({**here, "comfy": "b" * 12}, here) == [
        f"comfy {'a' * 12!r} differs from the driver's {'b' * 12!r}"]


def test_an_unreadable_revision_at_import_is_not_replaced_by_a_later_checkout(loaded):
    (loaded / ".git" / "HEAD").unlink()
    assert vae_decode_env.loaded_comfy_commit() == "unknown"
    _at(loaded, "c" * 40)
    assert vae_decode_env.loaded_comfy_commit() == "unknown"
    _at(loaded, "d" * 40)
    assert vae_decode_env.loaded_comfy_commit() == "unknown"


def test_a_process_with_no_comfy_imported_reads_unknown_and_never_raises(monkeypatch):
    monkeypatch.setattr(vae_decode_env, "_LOADED_COMFY", [], raising=False)
    monkeypatch.delitem(sys.modules, "comfy", raising=False)
    assert vae_decode_env.loaded_comfy_commit() == "unknown"
    monkeypatch.setitem(sys.modules, "comfy", types.ModuleType("comfy"))  # no file: a stand-in
    assert vae_decode_env.loaded_comfy_commit() == "unknown"


def test_a_workers_bootstrap_reads_the_commit_as_soon_as_it_imports_comfy(tmp_path, monkeypatch, isolated_environ):
    bridge, comfy_dir = _rig(tmp_path, monkeypatch, lambda: None, lambda _enabled, **_kw: False)
    root = Path(comfy_dir)
    (root / "comfy" / "__init__.py").write_text("", encoding="utf-8")
    sys.modules["comfy"].__file__ = str(root / "comfy" / "__init__.py")
    _at(root, "e" * 40)
    monkeypatch.setattr(vae_decode_env, "_LOADED_COMFY", [], raising=False)
    bridge.ensure_comfy(comfy_dir, {}, gpus_per_host=1)
    _at(root, "f" * 40)  # pulled after the bootstrap, before the first decode
    assert vae_decode_env.loaded_comfy_commit() == "e" * 12


def test_the_drivers_root_package_reads_the_commit_when_comfy_loads_it(loaded, monkeypatch):
    """ComfyUI imports this package's root ``__init__.py`` at startup, after its own modules."""
    from dgx_monarch import (
        demo_inputs,
        driver_spend_price,
        driver_text_generation,
        driver_uma_memory,
        fp8_compute,
        mesh,
        vae_decode_relief,
        vae_encode_item,
    )
    from dgx_monarch.kernels import int8_gemm

    for module, name in ((int8_gemm, "install_driver"), (fp8_compute, "install_driver"),
                         (driver_uma_memory, "install_driver"), (vae_encode_item, "install_driver"),
                         (vae_decode_relief, "install_driver"), (driver_spend_price, "install_driver"),
                         (driver_text_generation, "install_driver"),
                         (demo_inputs, "place_demo_inputs"), (mesh, "install_fault_hook")):
        monkeypatch.setattr(module, name, lambda *_args, **_kwargs: None)  # this test runs none of them
    monkeypatch.setattr(sys, "path", list(sys.path))
    spec = importlib.util.spec_from_file_location("dgx_monarch_root_under_test", REPO / "__init__.py")
    root = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(root)
    _at(loaded, "b" * 40)
    assert vae_decode_env.loaded_comfy_commit() == "a" * 12
