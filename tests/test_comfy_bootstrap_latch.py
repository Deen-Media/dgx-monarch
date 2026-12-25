"""A ComfyUI bootstrap that stops part-way is never reported as done.

``ensure_comfy`` marks the process bootstrapped before its later stages (the
worker arguments, stage B, the model folders, the custom node packs), so that a comfy-managed
stage B failure is refused by every later policy application. A stage that
fails after that mark, a classic stage B or a pack that exits the interpreter
at import, must not leave a process whose next setup reports success without
the stage: the next ``ensure_comfy`` refuses and names what did not finish.
"""
from __future__ import annotations

import sys
import types

import pytest


def _rig(tmp_path, monkeypatch, loader, stage_b, folders=lambda _comfy_dir: None):
    from dgx_monarch.actor import comfy_bridge, comfy_dynamic, comfy_start
    from dgx_monarch.kernels import int8_gemm

    comfy_dir = tmp_path / "ComfyUI"
    (comfy_dir / "comfy").mkdir(parents=True)
    (comfy_dir / "comfy" / "sd.py").write_text("", encoding="utf-8")
    (comfy_dir / "comfy" / "model_management.py").write_text("", encoding="utf-8")
    comfy = types.ModuleType("comfy")
    comfy.__path__ = [str(comfy_dir / "comfy")]
    monkeypatch.setitem(sys.modules, "comfy", comfy)
    # Recorded as absent, so teardown drops the module the bootstrap imports from the rig.
    monkeypatch.setitem(sys.modules, "comfy.model_management", None)
    del sys.modules["comfy.model_management"]
    monkeypatch.setattr(comfy_bridge, "_BOOTSTRAPPED", None)
    monkeypatch.setattr(comfy_bridge, "_CUSTOM_NODES_DISABLED", None)
    monkeypatch.setattr(comfy_bridge, "_BOOTSTRAP_UNFINISHED", None)
    monkeypatch.setattr(comfy_bridge, "_patch_uma_free_memory", lambda *_a: None)
    monkeypatch.setattr(comfy_bridge, "_instrument_gpu_load", lambda: None)
    monkeypatch.setattr(comfy_bridge, "_uma_memory_defaults", lambda args: dict(args))
    monkeypatch.setattr(comfy_bridge, "_apply_worker_args", lambda _args: None)
    monkeypatch.setattr(comfy_bridge, "_load_custom_node_modules", loader)
    monkeypatch.setattr(comfy_start, "add_model_folders", folders)
    monkeypatch.setattr(comfy_dynamic, "stage_a", lambda _args: False)
    monkeypatch.setattr(comfy_dynamic, "stage_b", stage_b)
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.setattr(sys, "argv", list(sys.argv))
    monkeypatch.setattr(int8_gemm, "configure_from_worker_args", lambda _args: None)
    return comfy_bridge, str(comfy_dir)


@pytest.mark.parametrize("stage,raised", [
    ("custom node packs", SystemExit(3)),          # a pack that calls sys.exit() at import
    ("stage B", RuntimeError("lora_cast_time.install failed")),
    ("model folders", RuntimeError("this Worker could not read extra_model_paths.yaml")),
])
def test_a_bootstrap_that_stopped_part_way_refuses_the_next_setup(
        tmp_path, monkeypatch, isolated_environ, stage, raised):
    calls: list[str] = []

    def loader():
        calls.append("packs")
        if stage == "custom node packs":
            raise raised

    def stage_b(_enabled, **_kw):
        calls.append("stage B")
        if stage == "stage B":
            raise raised
        return False

    def folders(_comfy_dir):
        calls.append("model folders")
        if stage == "model folders":
            raise raised

    bridge, comfy_dir = _rig(tmp_path, monkeypatch, loader, stage_b, folders)
    with pytest.raises(type(raised)):
        bridge.ensure_comfy(comfy_dir, {}, gpus_per_host=1)
    ran = list(calls)
    with pytest.raises(RuntimeError, match=f"stopped at its {stage}") as refused:
        bridge.ensure_comfy(comfy_dir, {}, gpus_per_host=1)
    assert calls == ran, "the next setup ran no stage of a bootstrap it cannot finish"
    assert "Reset the attached mesh" in str(refused.value)


def test_a_finished_bootstrap_returns_at_once_on_the_next_setup(tmp_path, monkeypatch, isolated_environ):
    calls: list[str] = []
    bridge, comfy_dir = _rig(tmp_path, monkeypatch, lambda: calls.append("packs"),
                             lambda _enabled, **_kw: calls.append("stage B") or False, calls.append)
    bridge.ensure_comfy(comfy_dir, {}, gpus_per_host=1)
    bridge.ensure_comfy(comfy_dir, {}, gpus_per_host=1)
    # The folders come before the packs: extra_model_paths.yaml can name a custom_nodes folder.
    assert calls == ["stage B", comfy_dir, "packs"]
    assert bridge._BOOTSTRAP_UNFINISHED is None


def test_a_worker_without_custom_nodes_still_gets_the_model_folders(tmp_path, monkeypatch, isolated_environ):
    calls: list[str] = []
    bridge, comfy_dir = _rig(tmp_path, monkeypatch, lambda: calls.append("packs"),
                             lambda _enabled, **_kw: False, calls.append)
    bridge.ensure_comfy(comfy_dir, {"disable_custom_nodes": True}, gpus_per_host=1)
    assert calls == [comfy_dir]
