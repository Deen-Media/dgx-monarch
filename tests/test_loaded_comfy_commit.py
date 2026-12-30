"""The check between hosts and the Gate name the ComfyUI commit each process loaded.

A checkout pulled or switched under a running process leaves the code it runs
as it was. A commit read from disk at each call would then let a Worker that
still runs the old ComfyUI pass the check that refuses it, and would write a
Gate PASS for a commit that never ran. So the driver (the root ``__init__.py``)
and a Worker's bootstrap keep the first reading for as long as they run.
"""
from __future__ import annotations

import importlib.util
import re
import sys
import types
from pathlib import Path

import pytest

from dgx_monarch import gate_ledger, vae_decode_env
from dgx_monarch.actor import store_identity
from dgx_monarch.gate_ledger import GateLedger
from dgx_monarch.mesh_safety import assert_artifact_parity
from test_comfy_bootstrap_latch import _rig
from test_restart_words import _package_messages

REPO = Path(__file__).resolve().parents[1]
OLD, NEW = "a" * 40, "b" * 40


def _at(checkout: Path, commit: str) -> None:
    """``checkout`` on ``commit``, detached, as a pull or a switch leaves it."""
    (checkout / ".git").mkdir(parents=True, exist_ok=True)
    (checkout / ".git" / "HEAD").write_text(commit + "\n", encoding="utf-8")


def _imported_from(monkeypatch, directory: Path) -> None:
    """ComfyUI as this process imported it from ``directory``: its package and its ``folder_paths``."""
    for name, file in (("comfy", "comfy/__init__.py"), ("folder_paths", "folder_paths.py")):
        module = types.ModuleType(name)
        module.__file__ = str(directory / file)
        monkeypatch.setitem(sys.modules, name, module)


def _new_process(monkeypatch) -> None:
    """Forget what a process keeps, as a restart of ComfyUI or a reset of the mesh does."""
    monkeypatch.setattr(gate_ledger, "_LOADED_COMFY", [], raising=False)
    monkeypatch.setattr(vae_decode_env, "_LOADED_COMFY", [])


def _comfyui_loads_the_pack(monkeypatch) -> None:
    """Run the pack's root ``__init__.py`` as ComfyUI does when it starts, without what it installs."""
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

    for module in (driver_spend_price, driver_text_generation, driver_uma_memory, fp8_compute, int8_gemm,
                   vae_decode_relief, vae_encode_item):
        monkeypatch.setattr(module, "install_driver", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(demo_inputs, "place_demo_inputs", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(mesh, "install_fault_hook", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(sys, "path", list(sys.path))
    spec = importlib.util.spec_from_file_location("dgx_monarch_root_under_test", REPO / "__init__.py")
    spec.loader.exec_module(importlib.util.module_from_spec(spec))


def _identity(monkeypatch) -> dict:
    """What a driver compares, and what a Worker answers, for one checkpoint."""
    monkeypatch.setattr(gate_ledger, "artifact_signature", lambda path: f"sig:{path}")
    return store_identity.build_request_artifact_identity(
        "model.safetensors", [], lambda kind, name: f"/{kind}/{name}")


def _reply(host: str, rank: int, identity: dict) -> dict:
    return {"host": host, "rank": rank, "artifact_sets": [identity]}


def test_a_worker_that_runs_the_old_comfyui_is_refused_after_its_checkout_is_pulled(
        tmp_path, monkeypatch, isolated_environ):
    def add_model_folders(comfy_dir):
        """The first step of a Worker's bootstrap that imports ``folder_paths``; no earlier one does."""
        assert "folder_paths" not in sys.modules
        folder_paths = types.ModuleType("folder_paths")
        folder_paths.__file__ = str(Path(comfy_dir) / "folder_paths.py")
        monkeypatch.setitem(sys.modules, "folder_paths", folder_paths)

    bridge, comfy_dir = _rig(
        tmp_path, monkeypatch, lambda: None, lambda _enabled, **_kw: False, add_model_folders)
    checkout = Path(comfy_dir)
    monkeypatch.delitem(sys.modules, "folder_paths", raising=False)
    _new_process(monkeypatch)
    _at(checkout, OLD)
    bridge.ensure_comfy(comfy_dir, {}, gpus_per_host=1)
    _at(checkout, NEW)  # pulled to the driver's commit; the Worker's process still runs the old code
    worker = _identity(monkeypatch)
    assert worker["comfy"] == OLD[:12]

    current = {**worker, "comfy": NEW[:12]}
    with pytest.raises(RuntimeError, match="artifact parity") as refused:
        assert_artifact_parity([_reply("one", 0, current), _reply("two", 1, worker)], [current])
    said = str(refused.value)
    # The reset is for a Worker on another commit; a differing model or LoRA file needs none.
    assert ("Where ComfyUI already runs that commit and a Worker does not, "
            "click Reset attached mesh in the DGX Monarch panel") in said
    assert "Stage the same files and ComfyUI commit on every host" in said

    # The reset the refusal names: a new Worker process loads the commit now on disk.
    _new_process(monkeypatch)
    monkeypatch.setattr(bridge, "_BOOTSTRAPPED", None)
    monkeypatch.delitem(sys.modules, "folder_paths")
    bridge.ensure_comfy(comfy_dir, {}, gpus_per_host=1)
    worker = _identity(monkeypatch)
    assert worker == current
    assert_artifact_parity([_reply("one", 0, current), _reply("two", 1, worker)], [current])


def test_a_mesh_reset_without_a_comfyui_restart_is_refused_after_a_pull(tmp_path, monkeypatch):
    checkout = tmp_path / "ComfyUI"
    _at(checkout, OLD)
    _imported_from(monkeypatch, checkout)
    _new_process(monkeypatch)
    _comfyui_loads_the_pack(monkeypatch)
    _at(checkout, NEW)  # pulled on every host, then only the mesh was reset
    driver = _identity(monkeypatch)
    fresh_worker = {**driver, "comfy": NEW[:12]}
    workers = [_reply("one", 0, fresh_worker), _reply("two", 1, fresh_worker)]
    with pytest.raises(RuntimeError, match="artifact parity") as refused:
        assert_artifact_parity(workers, [driver])
    # A restarted ComfyUI has no mesh to reset, so the restart is not one of two steps.
    assert "restart ComfyUI (its next load or render then starts new Workers too). Where" in str(refused.value)

    _new_process(monkeypatch)
    _comfyui_loads_the_pack(monkeypatch)
    assert_artifact_parity(workers, [_identity(monkeypatch)])


@pytest.mark.parametrize("move", ["pull", "link"])
def test_a_gate_pass_names_the_commit_that_ran_and_a_restart_proves_the_new_one(tmp_path, monkeypatch, move):
    checkout, link = tmp_path / "first", tmp_path / "ComfyUI"
    _at(checkout, OLD)
    link.symlink_to(checkout, target_is_directory=True)
    _imported_from(monkeypatch, link)
    _new_process(monkeypatch)
    _comfyui_loads_the_pack(monkeypatch)
    ledger = GateLedger(str(tmp_path / "output"))
    assert ledger.record("proved before", "files", gate_ledger.comfy_commit(), "PASS") is True

    if move == "pull":
        _at(checkout, NEW)
    else:  # the folder ComfyUI starts from now leads to another checkout
        _at(tmp_path / "second", NEW)
        link.unlink()
        link.symlink_to(tmp_path / "second", target_is_directory=True)
    # The running ComfyUI is the one the PASS was earned on.
    assert ledger.lookup("proved before", "files", gate_ledger.comfy_commit()) == "pass"
    assert ledger.record("proved after", "files", gate_ledger.comfy_commit(), "PASS") is True

    _new_process(monkeypatch)
    _comfyui_loads_the_pack(monkeypatch)
    assert gate_ledger.comfy_commit() == NEW[:12]
    for combination in ("proved before", "proved after"):
        assert ledger.lookup(combination, "files", gate_ledger.comfy_commit()) == "stale", combination


def test_a_commit_that_could_not_be_read_at_the_start_is_not_taken_from_a_later_checkout(tmp_path, monkeypatch):
    checkout = tmp_path / "ComfyUI"
    checkout.mkdir()
    _imported_from(monkeypatch, checkout)
    _new_process(monkeypatch)
    _comfyui_loads_the_pack(monkeypatch)
    _at(checkout, NEW)
    assert gate_ledger.comfy_commit() == "unknown"


def test_a_process_that_loaded_no_comfyui_keeps_no_commit_and_imports_nothing(tmp_path, monkeypatch):
    """pytest runs the pack's root too, and there it must not import the ComfyUI it could find."""
    checkout = tmp_path / "ComfyUI"
    _at(checkout, OLD)
    (checkout / "folder_paths.py").write_text("raise SystemExit('imported')\n", encoding="utf-8")
    monkeypatch.syspath_prepend(str(checkout))
    monkeypatch.delitem(sys.modules, "comfy", raising=False)
    monkeypatch.delitem(sys.modules, "folder_paths", raising=False)
    _new_process(monkeypatch)
    _comfyui_loads_the_pack(monkeypatch)
    assert "folder_paths" not in sys.modules

    folder_paths = types.ModuleType("folder_paths")
    folder_paths.__file__ = str(checkout / "folder_paths.py")
    monkeypatch.setitem(sys.modules, "folder_paths", folder_paths)
    for commit in (OLD, NEW):
        _at(checkout, commit)
        assert gate_ledger.comfy_commit() == commit[:12]


# A text about a newer ComfyUI, and a step that renews the Workers alone.
UPDATES = re.compile(r"\b[Uu]pdate ComfyUI\b|the one (?:that|each) process loaded|on a ComfyUI that has")
WORKERS_ALONE = re.compile(r"`?dgxm restart\b|reset the attached mesh|restart the (?:driver and the )?Worker"
                           r"|restart ComfyUI and the Workers", re.IGNORECASE)


def _paragraphs():
    for path in [REPO / "README.md", *sorted((REPO / "docs").glob("*.md"))]:
        for block in re.split(r"\n(?=\s*(?:\n|[-*|] ?|\d+\. ))", path.read_text(encoding="utf-8")):
            yield path.name, " ".join(block.split())


def test_no_text_sends_a_reader_from_a_newer_comfyui_to_the_workers_alone():
    """ComfyUI runs the commit it loaded until it restarts, and its next load starts new Workers.

    A reset of the mesh leaves the two apart, and `dgxm restart` ends other renders for nothing.
    """
    wrong = [f"{name}: {text[:300]}" for name, text in [*_package_messages(), *_paragraphs()]
             if UPDATES.search(text) and WORKERS_ALONE.search(text)]
    assert not wrong, "; ".join(wrong)
