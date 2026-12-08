"""The digest a split VAE decode checks: the weights each side decodes with, at the compute dtype.

Under DynamicVRAM, stock ComfyUI's default on CUDA, the driver's VAE keeps the
file's dtype and casts at each call, while a Worker builds its VAE in the
compute dtype (``comfy.sd.VAE``: ``assign=patcher.is_dynamic()`` and no cast).
Hashing the stored bytes told the two apart and declined every split of an F16
VAE file (Wan 2.2, HunyuanVideo 1.5, MiniMax H3 video) at ``--bf16-vae``.
The digest lives in a leaf both sides import, it is computed only once a
remote rank will be asked, an empty one is a refusal on the driver and a
decline on the Worker, and a held VAE whose digest differs is loaded again.
"""
from __future__ import annotations

import ast
import copy
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from dgx_monarch import vae_decode_env, vae_decode_remote, vae_decode_route, vae_decode_telemetry
from dgx_monarch.actor import vae_decode
from dgx_monarch.vae_decode_families import DECODE_TILED
from test_vae_decode_route import _handle, _vae
from test_vae_decode_split_comfy import comfy  # noqa: F401  (the real-ComfyUI fixture)

SRC = Path(__file__).resolve().parents[1] / "src" / "dgx_monarch"


def _model(seed: int = 0) -> torch.nn.Module:
    torch.manual_seed(seed)
    model = torch.nn.Sequential(torch.nn.Conv2d(3, 4, 3), torch.nn.GroupNorm(2, 4), torch.nn.Conv2d(4, 2, 1))
    model.register_buffer("steps", torch.tensor([3], dtype=torch.int64))
    return model


def _side(model: torch.nn.Module, stored, compute) -> SimpleNamespace:
    return SimpleNamespace(first_stage_model=copy.deepcopy(model).to(stored), vae_dtype=compute)


@pytest.mark.parametrize("file_dtype", [torch.float16, torch.float32])
def test_a_dynamic_driver_and_a_worker_built_in_the_compute_dtype_hash_alike(file_dtype):
    """The driver holds the file's dtype, the Worker the compute dtype: one digest."""
    weights = _model().to(file_dtype)
    driver = _side(weights, file_dtype, torch.bfloat16)
    worker = _side(weights, torch.bfloat16, torch.bfloat16)
    digest = vae_decode_env.weight_fingerprint(driver)
    assert digest and digest == vae_decode_env.weight_fingerprint(worker)
    stored = SimpleNamespace(first_stage_model=driver.first_stage_model)  # no compute dtype: hashed as stored
    assert vae_decode_env.weight_fingerprint(stored) != digest


@pytest.mark.parametrize("file_dtype", [torch.float16, torch.float32])
def test_one_changed_element_on_the_driver_changes_the_digest(file_dtype):
    weights = _model().to(file_dtype)
    worker = _side(weights, torch.bfloat16, torch.bfloat16)
    driver = _side(weights, file_dtype, torch.bfloat16)
    with torch.no_grad():
        driver.first_stage_model[0].weight.view(-1)[5] += 1.0  # survives the cast to bf16
    assert vae_decode_env.weight_fingerprint(driver) != vae_decode_env.weight_fingerprint(worker)


def test_comfys_own_vae_built_dynamic_on_the_driver_and_static_on_a_worker_hashes_alike(
        comfy, tmp_path, monkeypatch):  # noqa: F811
    """ComfyUI's VAE constructor itself: under a patcher that answers is_dynamic() the
    weights keep the file's F16, under the stock patcher they are cast to bf16."""
    import comfy.model_patcher as patchers
    from safetensors.torch import load_file, save_file

    config = {"params": {"embed_dim": 4, "ddconfig": {
        "double_z": True, "z_channels": 4, "resolution": 64, "in_channels": 3, "out_ch": 3, "ch": 32,
        "ch_mult": [1, 1], "num_res_blocks": 1, "attn_resolutions": [], "dropout": 0.0}}}
    shapes = comfy.sd.VAE(sd={}, config=config, device=torch.device("cpu"), dtype=torch.float32)
    generator = torch.Generator().manual_seed(5)
    path = tmp_path / "f16.safetensors"
    save_file({key: (torch.randn(value.shape, generator=generator) * 0.05).to(torch.float16)
               for key, value in shapes.first_stage_model.state_dict().items()}, str(path))

    class Dynamic(patchers.ModelPatcher):
        def is_dynamic(self):
            return True

    worker = comfy.sd.VAE(sd=load_file(str(path)), config=config, device=torch.device("cpu"), dtype=torch.bfloat16)
    monkeypatch.setattr(patchers, "CoreModelPatcher", Dynamic)
    driver = comfy.sd.VAE(sd=load_file(str(path)), config=config, device=torch.device("cpu"), dtype=torch.bfloat16)
    held = {tensor.dtype for tensor in driver.first_stage_model.state_dict().values()}
    assert held == {torch.float16} and driver.vae_dtype == worker.vae_dtype == torch.bfloat16
    digest = vae_decode_env.weight_fingerprint(driver)
    assert digest and digest == vae_decode_env.weight_fingerprint(worker)


def test_the_digest_reads_in_chunks_and_every_chunk_counts(monkeypatch):
    long = SimpleNamespace(first_stage_model=torch.nn.Linear(64, 64), vae_dtype=torch.bfloat16)
    whole = vae_decode_env.weight_fingerprint(long)
    monkeypatch.setattr(vae_decode_env, "FINGERPRINT_CHUNK_ELEMENTS", 7)
    assert vae_decode_env.weight_fingerprint(long) == whole
    with torch.no_grad():
        long.first_stage_model.weight.view(-1)[-1] += 1.0
    assert vae_decode_env.weight_fingerprint(long) != whole


@pytest.mark.parametrize("fsm", [
    None,
    SimpleNamespace(state_dict=lambda: (_ for _ in ()).throw(RuntimeError("weights offloaded"))),
    SimpleNamespace(state_dict=lambda: {}),
    SimpleNamespace(state_dict=lambda: {"w": torch.empty(2, device="meta")}),
])
def test_weights_that_cannot_be_read_give_no_digest(fsm):
    assert vae_decode_env.weight_fingerprint(SimpleNamespace(first_stage_model=fsm, vae_dtype=torch.bfloat16)) == ""


def test_the_worker_imports_no_driver_mesh_module_for_its_decode():
    """The actor's VAE decode imports the digest from the leaf, never from the driver's RPC module."""
    tree = ast.parse((SRC / "actor" / "vae_decode.py").read_text(encoding="utf-8"))
    imported = {node.module for node in ast.walk(tree) if isinstance(node, ast.ImportFrom) and node.module}
    assert "vae_decode_env" in imported
    assert not {name for name in imported if name == "vae_decode_remote" or name.startswith("mesh")}, imported
    leaf = ast.parse((SRC / "vae_decode_env.py").read_text(encoding="utf-8"))
    sources = {node.module for node in ast.walk(leaf) if isinstance(node, ast.ImportFrom) and node.level}
    assert sources <= {"gate_ledger"}, sources


def _loader_vae(tmp_path, monkeypatch, **fsm_attributes):
    root = tmp_path / "vae"
    root.mkdir()
    path = root / "wan.safetensors"
    path.write_bytes(b"\0" * 4096)

    def load_vae_patcher(vae_path, metadata=None, device=None):
        return None

    folder_paths = types.ModuleType("folder_paths")
    folder_paths.get_folder_paths = lambda folder: [str(root)] if folder == "vae" else []
    monkeypatch.setitem(sys.modules, "folder_paths", folder_paths)
    vae = _vae("comfy.ldm.wan.vae.WanVAE", formula=(4, 8, 8), **fsm_attributes)
    vae.vae_dtype = torch.bfloat16
    vae.patcher = SimpleNamespace(cached_patcher_init=(load_vae_patcher, (str(path), None, None)))
    return vae


def _route(monkeypatch, vae, ranks):
    monkeypatch.setattr(vae_decode_route, "armed_handle", lambda: _handle())
    monkeypatch.setattr(vae_decode_remote, "remote_ranks", lambda _handle: list(ranks))
    monkeypatch.setattr(vae_decode_env, "describe", lambda _vae: {"vae_class": "x"})
    return vae_decode_route._open(vae, torch.empty(1, 16, 21, 60, 104), DECODE_TILED)


@pytest.mark.parametrize("ranks", [(), (1,)])
def test_the_digest_is_taken_only_once_a_remote_rank_will_be_asked(tmp_path, monkeypatch, ranks):
    """Each digest reads the whole VAE: about 0.1 s for Wan 2.1 up to about 2.5 s for MiniMax H3 video."""
    taken: list = []
    monkeypatch.setattr(vae_decode_env, "weight_fingerprint", lambda vae: taken.append(vae) or "digest")
    vae = _loader_vae(tmp_path, monkeypatch)
    route = _route(monkeypatch, vae, ranks)
    if ranks:
        assert route is not None and route.source["weight_fingerprint"] == "digest" and taken == [vae]
    else:
        assert route is None and taken == []
        assert "no Worker rank sits on a GPU other than this driver's" in vae_decode_telemetry.last()["reason"]


def test_a_vae_whose_weights_cannot_be_read_stays_on_the_driver_and_says_why(tmp_path, monkeypatch):
    vae = _loader_vae(tmp_path, monkeypatch,
                      state_dict=lambda: (_ for _ in ()).throw(RuntimeError("weights offloaded")))
    assert _route(monkeypatch, vae, (1,)) is None
    record = vae_decode_telemetry.last()
    assert record["split"] is False
    assert record["reason"] == "the VAE's weights could not be read here, so no Worker can prove it holds them"


def _request(digest):
    vae = {"folder": "vae", "name": "wan.safetensors", "signature": "sig", "metadata": None,
           "dtype": "torch.bfloat16"}
    if digest is not None:
        vae["weight_fingerprint"] = digest
    return {"schema": 1, "kind": "multidim", "unit": 0, "input": torch.zeros(1, 4, 1, 2, 2), "vae": vae,
            "output_dtype": "torch.float32", "env": {"vae_class": "Fake"}}


@pytest.mark.parametrize("digest", [None, "", 7])
def test_a_worker_declines_a_request_without_a_digest(digest):
    with pytest.raises(vae_decode.Decline, match="carries no digest of the driver's VAE weights"):
        vae_decode._validated(_request(digest))


def _held(digest):
    spec = vae_decode._validated(_request(digest))
    key = (spec.folder, spec.name, spec.signature, str(spec.dtype), vae_decode._metadata_digest(spec.metadata))
    return vae_decode.ResidentVae(key=key, vae=object(), label="vae/wan.safetensors", bytes=1 << 20,
                                  dtype="torch.bfloat16", env={}, load_s=0.1, weight_fingerprint=digest)


def test_a_held_vae_whose_digest_differs_is_loaded_again_and_declines(monkeypatch):
    worker = SimpleNamespace(_vae_resident=_held("held-digest"))
    loads, drops = [], []

    def load(_worker, spec):
        loads.append(spec.weight_fingerprint)
        raise vae_decode.Decline("this host's vae/wan.safetensors loaded weights that differ from the driver's VAE")

    monkeypatch.setattr(vae_decode, "_load", load)
    monkeypatch.setattr(vae_decode, "drop_resident", lambda w: drops.append(w._vae_resident))
    with pytest.raises(vae_decode.Decline, match="differ from the driver's VAE"):
        vae_decode._resident(worker, vae_decode._validated(_request("driver-digest")))
    assert loads == ["driver-digest"] and len(drops) == 1

    same = SimpleNamespace(_vae_resident=_held("driver-digest"))
    held, loaded = vae_decode._resident(same, vae_decode._validated(_request("driver-digest")))
    assert held is same._vae_resident and loaded is False and loads == ["driver-digest"]
