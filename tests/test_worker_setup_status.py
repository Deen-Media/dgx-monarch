"""Dirty worker setup state crosses telemetry as a boolean verdict only."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from dgx_monarch.actor import worker_status


class _Store:
    def snapshot(self):
        return {}


def _worker(*, cleanup_failed: bool):
    return SimpleNamespace(
        rank=0,
        world=1,
        topology={},
        store=_Store(),
        _attn=None,
        _setup_key=None,
        _setup_cleanup_failed=cleanup_failed,
    )


def test_worker_status_publishes_only_the_dirty_setup_verdict(monkeypatch):
    monkeypatch.setattr(worker_status, "source_manifest_sha256", lambda: "a" * 64)

    clean = worker_status.status_impl(_worker(cleanup_failed=False))
    dirty = worker_status.status_impl(_worker(cleanup_failed=True))

    assert clean["setup_cleanup_failed"] is False
    assert dirty["setup_cleanup_failed"] is True
    assert "cleanup_error" not in dirty
    assert "setup_error" not in dirty


def test_a_setup_in_hand_reads_as_in_progress_and_a_failed_one_as_dirty(monkeypatch, yunchang_loads):
    """Setup arms the dirty latch on entry; a poll inside a healthy setup must not read it as a failure."""
    import os
    import sys
    import types

    from dgx_monarch.actor import worker_env

    monkeypatch.setattr(worker_status, "source_manifest_sha256", lambda: "a" * 64)
    monkeypatch.setitem(sys.modules, "xfuser", types.ModuleType("xfuser"))
    monkeypatch.setattr(worker_env.xfuser_setup, "refuse_unsupported_xfuser", lambda: None)
    monkeypatch.setattr("dgx_monarch.config.fixup_fabric_ifaces", lambda env: (env, ""))
    monkeypatch.setattr(worker_env.os, "environ", dict(os.environ))
    worker = _worker(cleanup_failed=False)
    worker._setup_cleanup_failed = False
    polled = []

    def bootstrap(*_args, **_kwargs):
        polled.append(worker_status.status_impl(worker))
        raise RuntimeError("ComfyUI bootstrap failed")

    monkeypatch.setattr(worker_env, "ensure_comfy", bootstrap)
    env = {"setup_generation": 1, "world": 1, "rank": 0, "master_addr": "127.0.0.1",
           "master_port": 23460, "topology": {}, "fabric_env": {}, "comfy_dir": "/comfy",
           "worker_args": {}, "local_gpu_index": 0}
    with pytest.raises(RuntimeError, match="bootstrap failed"):
        worker_env.setup_impl(worker, env)
    assert (polled[0]["setup_in_progress"], polled[0]["setup_cleanup_failed"]) == (True, False)
    after = worker_status.status_impl(worker)
    assert (after["setup_in_progress"], after["setup_cleanup_failed"]) == (False, True)


def _memory_worker(active_patcher):
    stored = SimpleNamespace(
        active_patcher=active_patcher, base_key=("m.safetensors", ()), quant_kind="fp8",
        lora_sig=("lora-a",), slab=None, unbake=None, residency_rung="")
    return SimpleNamespace(
        store=SimpleNamespace(current=stored, swap_verify=0, verify_failures=0), uma_reserve_gb=0.0)


@pytest.fixture
def fake_comfy_memory(monkeypatch):
    import sys
    import types

    comfy = types.ModuleType("comfy")
    memory_management = types.ModuleType("comfy.memory_management")
    memory_management.aimdo_enabled = False
    utils = types.ModuleType("comfy.utils")
    utils.DISABLE_MMAP = False
    comfy.memory_management, comfy.utils = memory_management, utils
    monkeypatch.setitem(sys.modules, "comfy", comfy)
    monkeypatch.setitem(sys.modules, "comfy.memory_management", memory_management)
    monkeypatch.setitem(sys.modules, "comfy.utils", utils)


def test_a_slot_whose_patcher_a_drop_released_still_reports_its_memory(fake_comfy_memory):
    """A drop clears the patcher before the slot; a failed drop puts the record back without it.

    Either way the reply keeps its memory block, the model it names, and no
    figure read through a patcher that is gone.
    """
    detail = worker_status.memory_detail(_memory_worker(None))
    assert detail["model"] == "m.safetensors" and detail["patcher_class"] is None
    assert "lora_backup_gib" not in detail and "full_load" not in detail


def test_the_lora_backup_reads_a_quantized_weight_at_its_stored_size(fake_comfy_memory):
    """A quantized backup holds its storage bytes, not its dequantized size (ComfyUI's module_size)."""
    import torch

    class Quantized:
        dtype = torch.bfloat16

        def numel(self):
            return 512 * 1024 * 1024

        def element_size(self):
            return 2

        nbytes = 512 * 1024 * 1024  # fp8 storage: one byte per element

    patcher = SimpleNamespace(
        backup={"w": SimpleNamespace(weight=Quantized()), "b": SimpleNamespace(weight=torch.zeros(256))},
        model=SimpleNamespace(model_loaded_weight_memory=None, model_lowvram=False))
    detail = worker_status.memory_detail(_memory_worker(patcher))
    assert detail["lora_backup_keys"] == 2
    assert detail["lora_backup_gib"] == 0.5


def test_worker_status_exposes_only_available_return_ownership(monkeypatch):
    from dgx_monarch.rdma_ownership import HandoffRegistry
    from dgx_monarch.return_diagnostics import ReturnCounts

    monkeypatch.setattr(worker_status, "source_manifest_sha256", lambda: "a" * 64)
    worker = _worker(cleanup_failed=False)
    fake_status = worker_status.status_impl(worker)["return_ownership"]
    assert "live_handoffs" not in fake_status
    worker._latent_handoffs = HandoffRegistry()
    worker._return_counts = ReturnCounts()
    handoff = {}
    worker._latent_handoffs.publish(handoff, 1, 1)
    status = worker_status.status_impl(worker)["return_ownership"]
    assert status["live_handoffs"] == 1
    assert status["tombstones"] == 0
    assert status["return_counts"] == []
    assert worker._latent_handoffs.owns(handoff)
