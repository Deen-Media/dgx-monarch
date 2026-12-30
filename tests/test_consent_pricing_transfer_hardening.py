"""Regression tests for consent locking, memory pricing, H3 rows, split VAE, and RDMA validation."""
from __future__ import annotations

import json
import os
import sys
import threading
import time
import types
from types import SimpleNamespace

import pytest
import torch

from dgx_monarch import (
    capacity_lora_bake,
    consent_store,
    driver_spend_marks,
    h3_rows,
    transfer,
    transfer_utils,
    vae_decode_env,
)
from dgx_monarch.actor import vae_decode
from dgx_monarch.nodes import loader_graph, render_preflight
from dgx_monarch.safetensors_header import TensorDescriptor


def _make_record(path: str) -> consent_store.ConsentRecord:
    return consent_store.ConsentRecord(
        id="a" * 32,
        kind="rescue-slab",
        target_guard="stock_load_preflight",
        waiver_class="C",
        artifact=os.path.basename(path),
        path=path,
        file_identity=consent_store.file_identity(path),
        memo_context={"combo_key": "c" * 24, "weight_dtype": "default"},
        granted_at="2026-12-01 00:00:00",
        granted_epoch=time.time(),
        consent_source="panel",
        reason="needs slab",
        ledger_key="waiver:rescue-slab:" + "c" * 24,
        combo_key="c" * 24,
        artifacts="b" * 64,
        artifacts_legacy="legacy",
        artifacts_legacy_complete=True,
    )


def test_consent_revoke_raises_when_memo_is_unreadable_and_sets_a_corrupt_one_aside(tmp_path, monkeypatch):
    memo = tmp_path / "cache" / "consent_memo.json"
    monkeypatch.setattr(consent_store, "MEMO_PATH", str(memo))
    ckpt = tmp_path / "model.safetensors"
    ckpt.write_bytes(b"weights")
    key = consent_store.memo_key("rescue-slab", str(ckpt), {"combo_key": "c" * 24, "weight_dtype": "default"})
    consent_store.grant(_make_record(str(ckpt)), key)

    real_open = open

    def unreadable(path, *args, **kwargs):
        if str(path) == str(memo):
            raise PermissionError("temporary unreadability")
        return real_open(path, *args, **kwargs)

    with monkeypatch.context() as patched:
        patched.setattr("builtins.open", unreadable)
        with pytest.raises(consent_store.ConsentStoreError):
            consent_store.revoke(key)
    assert consent_store.lookup("rescue-slab", str(ckpt), {"combo_key": "c" * 24, "weight_dtype": "default"}) is not None

    # Bytes read whole that are not a memo hold no grant: the revoke sets them aside.
    memo.write_text("{corrupt json")
    assert consent_store.revoke(key) is False
    assert (tmp_path / "cache" / "consent_memo.json.corrupt-1").read_text() == "{corrupt json"
    assert not memo.exists()


def test_consent_mutate_raises_when_cross_process_lock_fails(tmp_path, monkeypatch):
    import fcntl

    memo = tmp_path / "cache" / "consent_memo.json"
    monkeypatch.setattr(consent_store, "MEMO_PATH", str(memo))
    ckpt = tmp_path / "model.safetensors"
    ckpt.write_bytes(b"weights")
    key = consent_store.memo_key("rescue-slab", str(ckpt), {"combo_key": "c" * 24, "weight_dtype": "default"})
    monkeypatch.setattr(fcntl, "flock", lambda *_a, **_k: (_ for _ in ()).throw(OSError("lock denied")))
    with pytest.raises(consent_store.ConsentStoreError, match="lock denied"):
        consent_store.grant(_make_record(str(ckpt)), key)


def test_unmeasurable_comfy_resident_retains_incoming_graph_charges(monkeypatch):
    class BrokenLoaded:
        model = object()

        def model_memory(self):
            raise RuntimeError("unmeasurable")

    mm = types.ModuleType("comfy.model_management")
    mm.current_loaded_models = [BrokenLoaded()]
    comfy = types.ModuleType("comfy")
    comfy.model_management = mm
    monkeypatch.setitem(sys.modules, "comfy", comfy)
    monkeypatch.setitem(sys.modules, "comfy.model_management", mm)
    monkeypatch.setattr(loader_graph, "_CHARGED_STACK_ARTIFACTS", {})

    terms = loader_graph.DriverStackTerms(
        te_bytes=4 << 30, vae_bytes=1 << 30, model_bytes=2 << 30,
        te_artifacts=("clip.safetensors",), resolved=True,
    )
    credited = loader_graph.credited_terms(terms)
    assert credited.te_bytes == 4 << 30
    assert credited.vae_bytes == 1 << 30
    assert credited.model_bytes == 2 << 30
    assert credited.credited is False


def test_driver_spend_queue_key_uses_task_counter_when_uuid_and_priority_repeat(monkeypatch):
    mutex = threading.Lock()
    queue = SimpleNamespace(
        mutex=mutex,
        currently_running={1: (0, "same-uuid", {})}, task_counter=2,
        get_current_queue_volatile=lambda: ([(0, "same-uuid", {})], []),
    )
    server_mod = SimpleNamespace(PromptServer=SimpleNamespace(instance=SimpleNamespace(prompt_queue=queue)))
    monkeypatch.setitem(sys.modules, "server", server_mod)
    monkeypatch.setattr(driver_spend_marks, "_CHARGED", {})

    first_key = driver_spend_marks.queue_key("same-uuid")
    driver_spend_marks.record("same-uuid", "node\x001", 10 << 30)
    assert driver_spend_marks.charged("same-uuid", "node\x001") == 10 << 30

    queue.currently_running, queue.task_counter = {2: (0, "same-uuid", {})}, 3
    second_key = driver_spend_marks.queue_key("same-uuid")
    assert second_key != first_key
    assert driver_spend_marks.charged("same-uuid", "node\x001") == 0


def test_h3_rows_includes_larger_negative_and_avoids_disjoint_positive_maxima():
    latent = {"samples": SimpleNamespace(shape=(1, 24, 5, 4, 4))}
    short_pos = [SimpleNamespace(shape=(1, 10, 4096)), {h3_rows.REFS_KEY: [{"kind": "image", "latent_h": 4, "latent_w": 4}]}]
    long_pos = [SimpleNamespace(shape=(1, 200, 4096)), {}]
    disjoint = h3_rows.rows_from_request({"positive": [short_pos, long_pos], "cfg": 1.0}, latent)
    assert disjoint.text == 200 and disjoint.ref == 0

    big_neg = [SimpleNamespace(shape=(1, 500, 4096)), {h3_rows.REFS_KEY: [{"kind": "image", "latent_h": 8, "latent_w": 8}]}]
    with_neg = h3_rows.rows_from_request({"positive": [long_pos], "negative": [big_neg], "cfg": 4.0}, latent)
    assert with_neg.text == 500 and with_neg.ref > 0

    cfg_one = h3_rows.rows_from_request({"positive": [long_pos], "negative": [big_neg], "cfg": 1.0}, latent)
    assert cfg_one.text == 200 and cfg_one.ref == 0

    kept_uncond = h3_rows.rows_from_request(
        {"positive": [long_pos], "negative": [big_neg], "cfg": 1.0},
        {**latent, render_preflight.CFG_KEEPS_UNCOND_METADATA_KEY: True},
    )
    assert kept_uncond.text == 500 and kept_uncond.ref > 0


def test_mixed_lora_and_unknown_lokr_falls_back_to_whole_checkpoint(tmp_path):
    ckpt = tmp_path / "base.safetensors"
    ckpt.write_bytes(b"\0" * 4096)
    lora = tmp_path / "mixed.safetensors"
    header = {
        "blocks.0.attn.qkv.lora_down.weight": {"dtype": "BF16", "shape": [4, 16], "data_offsets": [0, 128]},
        "blocks.0.attn.qkv.alpha": {"dtype": "F32", "shape": [], "data_offsets": [128, 132]},
        "blocks.1.mlp.fc1.lokr_w1": {"dtype": "BF16", "shape": [8, 8], "data_offsets": [132, 260]},
    }
    raw = json.dumps(header).encode()
    lora.write_bytes(len(raw).to_bytes(8, "little") + raw + b"\0" * 260)
    tensors = {
        "blocks.0.attn.qkv.weight": TensorDescriptor(dtype="BF16", shape=(16, 16), begin=0, end=512, data_start=0),
        "blocks.1.mlp.fc1.weight": TensorDescriptor(dtype="BF16", shape=(32, 32), begin=512, end=2560, data_start=0),
    }
    priced = capacity_lora_bake.lora_bake_bytes(
        str(ckpt), tensors, [{"name": "mixed.safetensors"}], lambda _n: str(lora))
    assert priced == 4096


def test_split_vae_detects_driver_cache_mismatch_and_worker_swap(tmp_path, monkeypatch):
    from safetensors.torch import save_file

    class Net(torch.nn.Module):
        def __init__(self, fill: float):
            super().__init__()
            self.w = torch.nn.Parameter(torch.full((4, 4), fill))

    vae_file = tmp_path / "demo.safetensors"
    save_file({"w": torch.full((4, 4), 1.0)}, str(vae_file))
    driver_vae = SimpleNamespace(first_stage_model=Net(1.0), vae_dtype=torch.float32)
    other_vae = SimpleNamespace(first_stage_model=Net(2.0), vae_dtype=torch.float32)
    fp_driver = vae_decode_env.weight_fingerprint(driver_vae, str(vae_file)).digest
    fp_other = vae_decode_env.weight_fingerprint(other_vae, str(vae_file)).digest
    assert fp_driver and fp_other and fp_driver != fp_other

    comfy_sd = types.ModuleType("comfy.sd")
    comfy_utils = types.ModuleType("comfy.utils")

    def build_vae(sd, metadata, dtype):
        net = Net(2.0)
        return SimpleNamespace(
            first_stage_model=net, device=torch.device("cpu"), vae_dtype=dtype,
            throw_exception_if_invalid=lambda: None, model_size=lambda: 1024,
            patcher=SimpleNamespace(patch_model=lambda **_kw: None),
        )

    comfy_sd.VAE = build_vae
    comfy_utils.load_torch_file = lambda _p: {}
    comfy = types.ModuleType("comfy")
    comfy.sd = comfy_sd
    comfy.utils = comfy_utils
    monkeypatch.setitem(sys.modules, "comfy", comfy)
    monkeypatch.setitem(sys.modules, "comfy.sd", comfy_sd)
    monkeypatch.setitem(sys.modules, "comfy.utils", comfy_utils)
    monkeypatch.setattr(vae_decode, "_available_bytes", lambda: 64 << 30)
    monkeypatch.setattr("dgx_monarch.actor.comfy_bridge.resolve_model_path", lambda _f, _n: str(vae_file))
    monkeypatch.setattr("dgx_monarch.gate_artifacts.artifact_signature", lambda _p: "sig-same")

    from dgx_monarch.vae_decode_protocol import with_input
    from vae_decode_wire_helpers import destination, environment, evidence

    spec = vae_decode._validated(with_input({
        **evidence(), **destination(), "kind": "multidim", "unit": 0,
        "vae": {"folder": "vae", "name": "demo.safetensors", "signature": "sig-same",
                "metadata": None, "dtype": "torch.float32", "weight_fingerprint": fp_driver},
        "output_dtype": "torch.float32",
        "env": environment(vae_class=f"{Net.__module__}.{Net.__qualname__}"),
    }, torch.zeros(1, 4, 1, 2, 2)))
    worker = SimpleNamespace(uma_reserve_gb=0.0)
    with pytest.raises(vae_decode.Decline, match="differ from the driver's VAE"):
        vae_decode._load(worker, spec)

    def swap_during_load(path):
        replacement = tmp_path / "replacement.safetensors"
        replacement.write_bytes(b"replaced-during-load-bytes")
        os.replace(replacement, path)
        return {}

    comfy_utils.load_torch_file = swap_during_load
    with pytest.raises(vae_decode.Decline, match="changed between signature check and load"):
        vae_decode._load(worker, spec)

    # A file that goes away: the reason travels to the driver's log and telemetry without the host's folders.
    comfy_utils.load_torch_file = lambda path: os.unlink(path)
    with pytest.raises(vae_decode.Decline, match=r"changed during load: .*No such file") as gone:
        vae_decode._load(worker, spec)
    with pytest.raises(vae_decode.Decline, match=r"could not stat vae/demo\.safetensors: .*No such file") as missing:
        vae_decode._load(worker, spec)
    assert str(tmp_path) not in f"{gone.value}{missing.value}"


def test_vae_weight_fingerprint_hashes_all_interior_bytes(tmp_path):
    from safetensors.torch import save_file

    class WideNet(torch.nn.Module):
        def __init__(self, tweaked: bool):
            super().__init__()
            data = torch.zeros(4096, dtype=torch.float32)
            if tweaked:
                data[257] = 1.0
            self.w = torch.nn.Parameter(data)

    path = tmp_path / "wide.safetensors"
    save_file({"w": torch.zeros(4096, dtype=torch.float32)}, str(path))
    fp_a = vae_decode_env.weight_fingerprint(SimpleNamespace(first_stage_model=WideNet(False)), str(path)).digest
    fp_b = vae_decode_env.weight_fingerprint(SimpleNamespace(first_stage_model=WideNet(True)), str(path)).digest
    assert fp_a and fp_b and fp_a != fp_b


@pytest.mark.parametrize("bad_parts", [
    [{"buffer": object(), "offset": 0, "nbytes": 4}, {"buffer": object(), "offset": 6, "nbytes": 2}],
    [{"buffer": object(), "offset": 0, "nbytes": 5}, {"buffer": object(), "offset": 4, "nbytes": 4}],
    [{"buffer": object(), "offset": 0, "nbytes": 4}],
    [],
    # The byte sum is the tensor's in both, so only the contiguity check refuses them.
    [{"buffer": object(), "offset": 0, "nbytes": 4}, {"buffer": object(), "offset": 2, "nbytes": 4}],
    [{"buffer": object(), "offset": 4, "nbytes": 4}, {"buffer": object(), "offset": 0, "nbytes": 4}],
])
def test_rdma_receiver_rejects_malformed_multipart_descriptors_before_reading(bad_parts):
    with pytest.raises(ValueError):
        transfer_utils.validate_rdma_descriptor({"dtype": "uint8", "shape": [8]}, bad_parts)

    called = {"read": False, "dropped": 0}

    class FakeBuf:
        def read_into(self, *_a, **_kw):
            called["read"] = True
            raise AssertionError("must not read malformed descriptor")

        def drop(self):
            called["dropped"] += 1
            return SimpleNamespace(get=lambda timeout=None: None)

    parts = [{**p, "buffer": FakeBuf()} for p in bad_parts]
    desc = {"kind": "rdma", "dtype": "uint8", "shape": [8], "parts": parts}
    with pytest.raises(ValueError):
        transfer.read_latent_result(desc)
    assert called["read"] is False
    assert called["dropped"] == len(parts)
    assert not transfer._rdma_poisoned()
