"""The digest a split VAE decode checks: the weights each side decodes with, mapped onto the VAE's file.

Under DynamicVRAM, stock ComfyUI's default on CUDA, the driver's VAE keeps the
file's dtype and casts at each call, while a Worker builds its VAE in the
compute dtype (``comfy.sd.VAE``: ``assign=patcher.is_dynamic()`` and no cast),
so each weight is hashed at the compute dtype. Which entries are weights comes
from the file's own safetensors header on each side: an entry the file supplies
and the model holds under its name is hashed by value, an entry ComfyUI builds
that the file does not supply (HunyuanVideo 1.5's eight ``temb_proj`` tensors,
which hold whatever memory they were given) is framed by name, sizes in any
order and dtype, and a file entry the model does not hold (LTX 2.5's ``decoder.type_emb``) is
hashed by its bytes. A side that cannot map the file onto the model declines
and says why. The digest lives in a leaf both sides import, the driver takes it
where the first unit request is built, an unproven digest keeps the decode on
the driver, a Worker declines a request without one, and a held VAE whose
digest differs is loaded again.
"""
from __future__ import annotations

import ast
import contextlib
import copy
import errno
import logging
import os
import re
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from dgx_monarch import (
    vae_decode_env,
    vae_decode_plan,
    vae_decode_pumps,
    vae_decode_remote,
    vae_decode_route,
    vae_decode_telemetry,
)
from dgx_monarch.actor import vae_decode
from dgx_monarch.vae_decode_families import DECODE_TILED
from dgx_monarch.vae_decode_protocol import with_input
from test_vae_decode_route import _handle, _vae
from test_vae_decode_split_comfy import comfy  # noqa: F401  (the real-ComfyUI fixture)
from vae_decode_wire_helpers import destination, environment, evidence

SRC = Path(__file__).resolve().parents[1] / "src" / "dgx_monarch"


def _model(seed: int = 0) -> torch.nn.Module:
    torch.manual_seed(seed)
    model = torch.nn.Sequential(torch.nn.Conv2d(3, 4, 3), torch.nn.GroupNorm(2, 4), torch.nn.Conv2d(4, 2, 1))
    model.register_buffer("steps", torch.tensor([3], dtype=torch.int64))
    return model


def _side(model: torch.nn.Module, stored, compute) -> SimpleNamespace:
    return SimpleNamespace(first_stage_model=copy.deepcopy(model).to(stored), vae_dtype=compute)


def _save(path: Path, state: dict) -> Path:
    from safetensors.torch import save_file

    save_file({key: value.detach().contiguous() for key, value in state.items()}, str(path))
    return path


def _file(tmp_path: Path, model: torch.nn.Module, name: str = "vae.safetensors", **extra) -> str:
    return str(_save(tmp_path / name, {**model.state_dict(), **extra}))


@pytest.mark.parametrize("file_dtype", [torch.float16, torch.float32])
def test_a_dynamic_driver_and_a_worker_built_in_the_compute_dtype_hash_alike(tmp_path, file_dtype):
    """The driver holds the file's dtype, the Worker the compute dtype: one digest."""
    weights = _model().to(file_dtype)
    path = _file(tmp_path, weights)
    driver = _side(weights, file_dtype, torch.bfloat16)
    worker = _side(weights, torch.bfloat16, torch.bfloat16)
    digest = vae_decode_env.weight_fingerprint(driver, path)
    assert digest.digest and digest.digest == vae_decode_env.weight_fingerprint(worker, path).digest
    assert (digest.held, digest.framed, digest.unheld) == (len(weights.state_dict()), 0, 0)
    stored = SimpleNamespace(first_stage_model=driver.first_stage_model)  # no compute dtype: hashed as stored
    assert vae_decode_env.weight_fingerprint(stored, path).digest != digest.digest


@pytest.mark.parametrize("file_dtype", [torch.float16, torch.float32])
def test_one_changed_element_on_the_driver_changes_the_digest(tmp_path, file_dtype):
    weights = _model().to(file_dtype)
    path = _file(tmp_path, weights)
    worker = _side(weights, torch.bfloat16, torch.bfloat16)
    driver = _side(weights, file_dtype, torch.bfloat16)
    with torch.no_grad():
        driver.first_stage_model[0].weight.view(-1)[5] += 1.0  # survives the cast to bf16
    assert (vae_decode_env.weight_fingerprint(driver, path).digest
            != vae_decode_env.weight_fingerprint(worker, path).digest)


def test_an_entry_the_file_does_not_supply_is_framed_never_hashed_by_value(tmp_path):
    """Whatever memory an entry ComfyUI built for itself holds, the digest is the same;
    its name, sizes and dtype still count."""
    weights = _model().to(torch.float16)  # an F16 file, as HunyuanVideo 1.5's is
    path = str(_save(tmp_path / "vae.safetensors",
                     {k: v for k, v in weights.state_dict().items() if k != "2.bias"}))
    driver, worker = _side(weights, torch.float16, torch.bfloat16), _side(weights, torch.bfloat16, torch.bfloat16)
    with torch.no_grad():
        driver.first_stage_model[2].bias.fill_(7.0)
        worker.first_stage_model[2].bias.fill_(-3.0)
    digest = vae_decode_env.weight_fingerprint(driver, path)
    assert (digest.framed, digest.unheld) == (1, 0)
    assert digest.digest == vae_decode_env.weight_fingerprint(worker, path).digest
    wider = _side(weights, torch.bfloat16, torch.bfloat16)
    wider.first_stage_model[2].bias = torch.nn.Parameter(torch.zeros(3))
    with pytest.raises(vae_decode_env.Decline, match=re.escape("'2.bias'")):
        vae_decode_env.weight_fingerprint(wider, str(_save(tmp_path / "wide.safetensors", {
            **{k: v for k, v in weights.state_dict().items() if k != "2.bias"}, "2.bias": torch.zeros(2)})))
    assert vae_decode_env.weight_fingerprint(wider, path).digest != digest.digest  # a framed size differs
    other = _side(weights, torch.bfloat16, torch.bfloat16)
    other.first_stage_model[2].bias = torch.nn.Parameter(torch.zeros(2, dtype=torch.int64), requires_grad=False)
    assert vae_decode_env.weight_fingerprint(other, path).digest != digest.digest  # framed dtype differs


def test_the_sizes_of_a_framed_entry_count_in_any_order(tmp_path):
    """ComfyUI's DynamicVRAM loader builds HunyuanVideo 1.5's ``temb_proj`` with its two sizes turned."""
    weights = _model().to(torch.float16)
    path = str(_save(tmp_path / "vae.safetensors",
                     {k: v for k, v in weights.state_dict().items() if k != "2.weight"}))
    digests = []
    for sizes in ((2, 3), (3, 2), (2, 4)):
        vae = _side(weights, torch.float16, torch.bfloat16)
        vae.first_stage_model[2].weight = torch.nn.Parameter(torch.zeros(sizes, dtype=torch.float16))
        digests.append(vae_decode_env.weight_fingerprint(vae, path))
    assert [digest.framed for digest in digests] == [1, 1, 1]
    assert digests[0].digest == digests[1].digest != digests[2].digest


def test_an_entry_the_model_does_not_hold_is_hashed_by_the_files_bytes(tmp_path):
    """LTX 2.5's VAE file carries decoder.type_emb, which ComfyUI never builds or reads."""
    weights = _model().to(torch.float16)
    vae = _side(weights, torch.bfloat16, torch.bfloat16)
    path = _file(tmp_path, weights, "a.safetensors", type_emb=torch.ones(8, dtype=torch.bfloat16))
    first = vae_decode_env.weight_fingerprint(vae, path)
    assert (first.held, first.framed, first.unheld) == (len(weights.state_dict()), 0, 1)
    driver = vae_decode_env.weight_fingerprint(_side(weights, torch.float16, torch.bfloat16), path)
    assert driver.digest == first.digest  # the leftover matches across a dynamic driver and a Worker
    second = vae_decode_env.weight_fingerprint(vae, _file(tmp_path, weights, "b.safetensors",
                                                          type_emb=torch.full((8,), 2.0, dtype=torch.bfloat16)))
    assert first.digest != second.digest


def test_a_file_replaced_while_its_leftover_bytes_are_read_declines(tmp_path, monkeypatch):
    """The leftover's bytes are read from the file whose header named them, or the digest declines."""
    from dgx_monarch import safetensors_header

    weights = _model().to(torch.float16)
    path = _file(tmp_path, weights, "a.safetensors", type_emb=torch.ones(8, dtype=torch.bfloat16))
    swap = _file(tmp_path, weights, "b.safetensors", type_emb=torch.ones(8, dtype=torch.bfloat16))
    real = safetensors_header.read_safetensors_header

    def read_then_replace(where):
        header = real(where)
        Path(swap).replace(where)  # same bytes, another file
        return header

    monkeypatch.setattr(safetensors_header, "read_safetensors_header", read_then_replace)
    with pytest.raises(vae_decode_env.Decline, match="the VAE file changed while its entries were read"):
        vae_decode_env.weight_fingerprint(_side(weights, torch.bfloat16, torch.bfloat16), path)


@pytest.mark.parametrize("layout,cause", [
    ("renamed", "does not hold 7 of the file's entries under their names (such as '0.bias converted')"),
    ("one_renamed", "does not hold 1 of the file's entries under their names (such as '0.b') and holds 1 "
                    "the file does not supply (such as '0.bias')"),
    ("reshaped", "with shape [4, 3, 3, 3] where the file has [4, 27]"),
])
def test_a_file_the_model_does_not_map_onto_declines_and_says_why(tmp_path, layout, cause):
    """A loader that renames, converts or drops what the file supplies must never leave a weight out."""
    weights = _model()
    state = weights.state_dict()
    if layout == "renamed":
        file = {key + " converted": value for key, value in state.items()}
    elif layout == "one_renamed":
        file = {("0.b" if key == "0.bias" else key): value for key, value in state.items()}
    else:
        file = {key: (value.reshape(4, 27) if key == "0.weight" else value) for key, value in state.items()}
    path = str(_save(tmp_path / "vae.safetensors", file))
    with pytest.raises(vae_decode_env.Decline, match=re.escape(cause)):
        vae_decode_env.weight_fingerprint(_side(weights, torch.bfloat16, torch.bfloat16), path)


@pytest.mark.parametrize("case,cause", [
    ("not_safetensors", "is not a safetensors file"),
    ("no_header", "safetensors header cannot be read"),
    ("missing", "safetensors header cannot be read"),
])
def test_a_file_whose_entries_cannot_be_read_declines(tmp_path, case, cause):
    weights = _model()
    path = tmp_path / "vae.safetensors"
    if case == "not_safetensors":
        path = tmp_path / "vae.pt"
        torch.save(weights.state_dict(), path)
    elif case == "no_header":
        path.write_bytes(b"\0" * 4096)
    with pytest.raises(vae_decode_env.Decline, match=cause):
        vae_decode_env.weight_fingerprint(_side(weights, torch.bfloat16, torch.bfloat16), str(path))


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
    digest = vae_decode_env.weight_fingerprint(driver, str(path)).digest
    assert digest and digest == vae_decode_env.weight_fingerprint(worker, str(path)).digest


def _wan_file(comfy, folder: Path, drop: str | None = None) -> Path:  # noqa: F811
    """A small real Wan 2.1 VAE file in F16, as Load VAE finds one; ``drop`` leaves one entry out."""
    from comfy.ldm.wan.vae import WanVAE

    model = WanVAE(dim=8, z_dim=16, dim_mult=[1, 2, 4, 4], num_res_blocks=2, attn_scales=[],
                   temperal_downsample=[False, True, True])
    generator = torch.Generator().manual_seed(5)
    state = {key: (torch.randn(value.shape, generator=generator) * 0.05).to(torch.float16)
             for key, value in model.state_dict().items() if key != drop}
    return _save(folder / "wan_small.safetensors", state)


def _dynamic_driver(comfy, path: Path):  # noqa: F811
    """The driver's VAE as Load VAE builds it under DynamicVRAM (assign=True, the file's F16 kept)."""
    import comfy.model_patcher as patchers

    class Dynamic(patchers.ModelPatcher):
        def is_dynamic(self):
            return True

    saved = patchers.CoreModelPatcher
    patchers.CoreModelPatcher = Dynamic
    try:
        vae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(str(path)), dtype=torch.bfloat16)
    finally:
        patchers.CoreModelPatcher = saved
    vae.patcher.cached_patcher_init = (comfy.sd.load_vae_patcher, (str(path), None, None))
    return vae


def _worker_paths(monkeypatch, folder: Path):
    from dgx_monarch.actor import comfy_bridge

    monkeypatch.setattr(comfy_bridge, "resolve_model_path", lambda _folder, name: str(folder / name))
    monkeypatch.setattr(vae_decode, "_available_bytes", lambda: 1 << 40)
    return SimpleNamespace(uma_reserve_gb=0.0, _vae_resident=None, rank=1)


def _unit_request(source: dict, env: dict) -> dict:
    base = vae_decode_remote.request_base("multidim", source, env, torch.float32)
    return with_input({**base, **destination(), "census": evidence()["census"], "unit": 0}, torch.zeros(1, 16, 1, 2, 2))


def test_an_entry_comfy_builds_that_the_file_lacks_matches_on_the_load_and_reuse_paths(
        comfy, tmp_path, monkeypatch):  # noqa: F811
    """HunyuanVideo 1.5's case on a real ComfyUI VAE: a DynamicVRAM driver and a static Worker,
    each holding other memory in the entry the file lacks, through the real request, the
    Worker's load and its reuse; a supplied weight changed by one value still declines."""
    import folder_paths

    from dgx_monarch.vae_decode_env import describe

    folder = tmp_path / "vae"
    folder.mkdir()
    _paths, extensions = folder_paths.folder_names_and_paths["vae"]
    monkeypatch.setitem(folder_paths.folder_names_and_paths, "vae", ([str(folder)], extensions))
    missing = "decoder.head.2.bias"
    path = _wan_file(comfy, folder, drop=missing)
    driver = _dynamic_driver(comfy, path)
    lacking = comfy.utils.get_attr(driver.first_stage_model, missing)
    with torch.no_grad():
        lacking.fill_(7.0)  # stands for whatever memory the driver's build was given
    source = vae_decode_remote.vae_source(driver)
    assert isinstance(source, dict), source
    worker = _worker_paths(monkeypatch, folder)
    request = _unit_request(source, describe(driver))
    held, loaded = vae_decode._resident(worker, vae_decode._validated(request))
    assert loaded is True and held.weight_fingerprint == source["weight_fingerprint"]
    assert vae_decode._resident(worker, vae_decode._validated(request)) == (held, False)
    with torch.no_grad():
        lacking.fill_(-9.0)
    assert vae_decode_remote.vae_source(driver)["weight_fingerprint"] == source["weight_fingerprint"]
    key = "decoder.head.2.weight"
    changed = comfy.utils.get_attr(driver.first_stage_model, key).detach().clone()
    changed.view(-1)[3] += 1.0  # survives the cast to bf16
    comfy.utils.set_attr_param(driver.first_stage_model, key, changed)
    moved = vae_decode_remote.vae_source(driver)
    assert moved["weight_fingerprint"] != source["weight_fingerprint"]
    with pytest.raises(vae_decode.Decline, match="loaded weights that differ from the driver's VAE"):
        vae_decode._resident(worker, vae_decode._validated(_unit_request(moved, describe(driver))))


@pytest.mark.parametrize("fault", ["changes a weight", "cannot be read"])
def test_a_worker_whose_loader_changes_weights_while_placing_them_declines(
        comfy, tmp_path, monkeypatch, fault):  # noqa: F811
    """A custom node on the Worker alone wraps ComfyUI's placement step. The first digest is taken before it."""
    import comfy.model_patcher as patchers
    import folder_paths

    from dgx_monarch.actor import failure
    from dgx_monarch.vae_decode_env import describe

    folder = tmp_path / "vae"
    folder.mkdir()
    _paths, extensions = folder_paths.folder_names_and_paths["vae"]
    monkeypatch.setitem(folder_paths.folder_names_and_paths, "vae", ([str(folder)], extensions))
    driver = _dynamic_driver(comfy, _wan_file(comfy, folder))
    source, worker = vae_decode_remote.vae_source(driver), _worker_paths(monkeypatch, folder)
    request = vae_decode._validated(_unit_request(source, describe(driver)))
    probed: list = []
    monkeypatch.setattr(failure, "_note_poison_if_context_dead", probed.append)
    stock = patchers.ModelPatcher.patch_model
    digest, on_gpu = vae_decode_env.weight_fingerprint, []

    def placing(self, *args, **kwargs):
        placed = stock(self, *args, **kwargs)
        on_gpu.append(self)
        if fault == "changes a weight":
            comfy.utils.get_attr(self.model, "decoder.head.2.weight").data.view(-1)[3] += 1.0
        return placed

    def read(*args, **kwargs):
        if on_gpu and fault == "cannot be read":
            raise vae_decode.Decline("the weights could not be read")
        return digest(*args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(patchers.ModelPatcher, "patch_model", placing)
        patch.setattr(vae_decode_env, "weight_fingerprint", read)
        reason = "placing vae/wan_small.safetensors on this host's GPU changed its weights"
        with pytest.raises(vae_decode.Decline, match=reason if fault == "changes a weight" else "could not be read"):
            vae_decode._resident(worker, request)
    assert worker._vae_resident is None
    assert probed == ([] if fault == "changes a weight" else [worker])
    assert vae_decode._resident(worker, request)[1] is True


def test_the_digest_reads_in_chunks_and_every_chunk_counts(tmp_path, monkeypatch):
    model = torch.nn.Linear(64, 64)
    path = _file(tmp_path, model)
    long = SimpleNamespace(first_stage_model=model, vae_dtype=torch.bfloat16)
    whole = vae_decode_env.weight_fingerprint(long, path).digest
    monkeypatch.setattr(vae_decode_env, "FINGERPRINT_CHUNK_ELEMENTS", 7)
    assert vae_decode_env.weight_fingerprint(long, path).digest == whole
    with torch.no_grad():
        long.first_stage_model.weight.view(-1)[-1] += 1.0
    assert vae_decode_env.weight_fingerprint(long, path).digest != whole


@pytest.mark.parametrize("fsm,cause", [
    (None, "the VAE holds no weights"),
    (SimpleNamespace(state_dict=lambda: (_ for _ in ()).throw(RuntimeError("weights offloaded"))),
     "weights could not be read .RuntimeError: weights offloaded"),
    (SimpleNamespace(state_dict=lambda: {}), "ComfyUI holds none of the file's entries under their names"),
    (SimpleNamespace(state_dict=lambda: {"w": torch.empty(2, device="meta")}), "weights could not be read"),
    (SimpleNamespace(state_dict=lambda: {"w": "packed"}), "ComfyUI holds the file's 'w' as a str, not a tensor"),
])
def test_weights_that_cannot_be_read_decline_and_say_why(tmp_path, fsm, cause):
    path = str(_save(tmp_path / "vae.safetensors", {"w": torch.zeros(2)}))
    with pytest.raises(vae_decode_env.Decline, match=cause):
        vae_decode_env.weight_fingerprint(SimpleNamespace(first_stage_model=fsm, vae_dtype=torch.bfloat16), path)


def test_the_worker_imports_no_driver_mesh_module_for_its_decode():
    """The actor's VAE decode imports the digest from the leaf, never from the driver's RPC module."""
    tree = ast.parse((SRC / "actor" / "vae_decode.py").read_text(encoding="utf-8"))
    imported = {node.module for node in ast.walk(tree) if isinstance(node, ast.ImportFrom) and node.module}
    assert "vae_decode_env" in imported
    assert not {name for name in imported if name == "vae_decode_remote" or name.startswith("mesh")}, imported
    leaf = ast.parse((SRC / "vae_decode_env.py").read_text(encoding="utf-8"))
    sources = {node.module for node in ast.walk(leaf) if isinstance(node, ast.ImportFrom) and node.level}
    # Four leaves of the package itself, and all that they import from it in turn.
    package_leaves = {"gate_ledger_io", "log", "refusal", "safetensors_header"}
    for module in sorted(package_leaves | {"file_lock", "finite_json", "gate_ledger_path"}):
        tree = ast.parse((SRC / f"{module}.py").read_text(encoding="utf-8"))
        own = {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.level}
        assert own <= {"file_lock", "finite_json", "gate_ledger_path", "log", "refusal"}, (module, own)
    leaf_modules = {
        "vae_decode_attention", "vae_decode_buffers", "vae_decode_capacity", "vae_decode_census", "vae_decode_classes",
        "vae_decode_code", "vae_decode_compare", "vae_decode_comprehension", "vae_decode_declarations", "vae_decode_env",
        "vae_decode_flags", "vae_decode_graph", "vae_decode_history", "vae_decode_host_memory", "vae_decode_instance",
        "vae_decode_instructions",
        "vae_decode_loader", "vae_decode_operators", "vae_decode_outside", "vae_decode_placement",
        "vae_decode_process", "vae_decode_protocol", "vae_decode_reads",
        "vae_decode_state", "vae_decode_stock", "vae_decode_taint", "vae_decode_wrappers", "vae_decode_writes",
    }
    assert sources <= package_leaves | leaf_modules, sources
    for module in sorted(leaf_modules - {"vae_decode_env"}):
        tree = ast.parse((SRC / f"{module}.py").read_text(encoding="utf-8"))
        own = {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.level}
        assert own <= leaf_modules, (module, own)
        assert not {name for name in own if name in ("vae_decode_remote", "vae_decode_route") or name.startswith("mesh")}
        external = {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and not n.level}
        external.update(a.name for n in ast.walk(tree) for a in (n.names if isinstance(n, ast.Import) else ()))
        inside = module in ("vae_decode_buffers", "vae_decode_flags", "vae_decode_host_memory")  # these import torch in their functions only
        assert {name.partition(".")[0] for name in external} <= sys.stdlib_module_names | ({"torch"} if inside else set()), (
            module, external)
        assert not [node for node in tree.body if isinstance(node, (ast.Import, ast.ImportFrom)) and "torch" in ast.unparse(node)]


def _loader_vae(tmp_path, monkeypatch, model=None, file_state=None, **fsm_attributes):
    """A Wan VAE as Load VAE leaves it: its reload factory names a file under the vae folder."""
    root = tmp_path / "vae"
    root.mkdir(exist_ok=True)
    path = root / "wan.safetensors"
    model = model if model is not None else torch.nn.Linear(4, 4)
    _save(path, file_state if file_state is not None else model.state_dict())

    def load_vae_patcher(vae_path, metadata=None, device=None):
        return None

    folder_paths = types.ModuleType("folder_paths")
    folder_paths.get_folder_paths = lambda folder: [str(root)] if folder == "vae" else []
    monkeypatch.setitem(sys.modules, "folder_paths", folder_paths)
    vae = _vae("comfy.ldm.wan.vae.WanVAE", formula=(4, 8, 8), **fsm_attributes)
    if "state_dict" not in fsm_attributes:
        vae.first_stage_model.state_dict = model.state_dict
    vae.vae_dtype = torch.bfloat16
    vae.patcher = SimpleNamespace(cached_patcher_init=(load_vae_patcher, (str(path), None, None)))
    return vae


def test_the_drivers_digest_covers_a_file_entry_its_model_does_not_hold(tmp_path, monkeypatch):
    """Through the source a request carries: two files that differ only in an entry the model
    never holds give two digests."""
    model = torch.nn.Linear(4, 4)
    vae = _loader_vae(tmp_path, monkeypatch, model, {**model.state_dict(), "type_emb": torch.ones(8)})
    first = vae_decode_remote.vae_source(vae)
    _save(tmp_path / "vae" / "wan.safetensors", {**model.state_dict(), "type_emb": torch.full((8,), 2.0)})
    second = vae_decode_remote.vae_source(vae)
    assert isinstance(first, dict) and isinstance(second, dict), (first, second)
    assert first["weight_fingerprint"] != second["weight_fingerprint"]


@pytest.mark.parametrize("case,cause", [
    ("renamed", "does not hold 2 of the file's entries under their names"),
    ("not_safetensors", "header cannot be read"),
    ("patched", "weight patches"),
])
def test_a_driver_that_cannot_prove_its_weights_sends_no_source(tmp_path, monkeypatch, case, cause):
    model = torch.nn.Linear(4, 4)
    state = {"old." + key: value for key, value in model.state_dict().items()} if case == "renamed" else None
    vae = _loader_vae(tmp_path, monkeypatch, model, state)
    if case == "not_safetensors":
        (tmp_path / "vae" / "wan.safetensors").write_bytes(b"\0" * 4096)
    if case == "patched":
        vae.patcher.patches = {"weight": [(torch.ones(4, 4),)]}
    source = vae_decode_remote.vae_source(vae)
    assert isinstance(source, str) and cause in source, source


def _stub_comfy(monkeypatch, build):
    """``comfy.sd.VAE`` and ``comfy.utils.load_torch_file`` as the Worker's load calls them."""
    from safetensors.torch import load_file

    package = types.ModuleType("comfy")
    sd, utils = types.ModuleType("comfy.sd"), types.ModuleType("comfy.utils")
    sd.VAE = build
    utils.load_torch_file = lambda path: load_file(path)
    package.sd, package.utils = sd, utils
    for name, module in (("comfy", package), ("comfy.sd", sd), ("comfy.utils", utils)):
        monkeypatch.setitem(sys.modules, name, module)


class _Renamed(torch.nn.Module):
    """A model whose loader takes the file's ``old.`` entries under other names."""

    def __init__(self):
        super().__init__()
        self.proj = torch.nn.Linear(4, 4)


def _built(model: torch.nn.Module, dtype) -> SimpleNamespace:
    return SimpleNamespace(first_stage_model=model.to(dtype), vae_dtype=dtype, device=torch.device("cpu"),
                           throw_exception_if_invalid=lambda: None, model_size=lambda: 1 << 10,
                           patcher=SimpleNamespace(patch_model=lambda **_kwargs: None))


def _worker_load(tmp_path, monkeypatch, file_state, build, digest="d" * 32):
    folder = tmp_path / "worker"
    folder.mkdir()
    path = _save(folder / "wan.safetensors", file_state)
    _stub_comfy(monkeypatch, build)
    worker = _worker_paths(monkeypatch, folder)
    from dgx_monarch.gate_artifacts import artifact_signature
    from dgx_monarch.vae_decode_env import qualified

    model_class = qualified(type(build(sd=dict(file_state), dtype=torch.bfloat16).first_stage_model))
    request = with_input({
        **evidence(), **destination(), "kind": "multidim", "unit": 0,
        "output_dtype": "torch.float32", "env": environment(vae_class=model_class),
        "vae": {"folder": "vae", "name": "wan.safetensors", "signature": artifact_signature(str(path)),
                "metadata": None, "dtype": "torch.bfloat16", "weight_fingerprint": digest}}, torch.zeros(1, 4, 1, 2, 2))
    return vae_decode._resident(worker, vae_decode._validated(request))


def test_a_worker_whose_loader_renames_the_files_entries_declines_and_says_why(tmp_path, monkeypatch):
    model = _Renamed()
    file_state = {"old." + key: value for key, value in model.state_dict().items()}

    def build(sd=None, metadata=None, dtype=None):
        built = _Renamed()
        built.load_state_dict({key[len("old."):]: value for key, value in sd.items()})
        return _built(built, dtype)

    with pytest.raises(vae_decode.Decline, match=re.escape(
            "cannot prove its vae/wan.safetensors holds the driver's weights: "
            "ComfyUI does not hold 2 of the file's entries under their names")):
        _worker_load(tmp_path, monkeypatch, file_state, build)


def test_a_worker_whose_file_is_replaced_after_its_load_declines(tmp_path, monkeypatch):
    """The digest maps the model onto the file the Worker loaded, not one that took its name since."""
    model = torch.nn.Linear(4, 4)
    calls: list[int] = []

    def build(sd=None, metadata=None, dtype=None):
        calls.append(1)
        built = torch.nn.Linear(4, 4)
        built.load_state_dict(sd)
        if len(calls) == 2:  # the Worker's own build (the first call only names the class)
            _save(tmp_path / "worker" / "next.safetensors", sd).replace(tmp_path / "worker" / "wan.safetensors")
        return _built(built, dtype)

    with pytest.raises(vae_decode.Decline, match=re.escape("vae/wan.safetensors changed between load and digest")):
        _worker_load(tmp_path, monkeypatch, model.state_dict(), build)


def test_a_worker_that_frames_other_entries_than_the_driver_declines(tmp_path, monkeypatch):
    """The framed set differs between the sides: the names are in the digest, so the Worker declines."""
    model = torch.nn.Linear(4, 4)
    path = _save(tmp_path / "driver.safetensors", model.state_dict())
    driver = vae_decode_env.weight_fingerprint(SimpleNamespace(first_stage_model=model, vae_dtype=torch.bfloat16),
                                               str(path))

    def build(sd=None, metadata=None, dtype=None):
        built = torch.nn.Linear(4, 4)
        built.load_state_dict(sd)
        built.register_buffer("extra", torch.zeros(2))  # an entry this host's ComfyUI builds and the driver's does not
        return _built(built, dtype)

    with pytest.raises(vae_decode.Decline, match=r"loaded weights that differ from the driver's VAE \(compared: "
                                                  r"2 weights the file supplies, by value at torch.bfloat16; 1 entries"):
        _worker_load(tmp_path, monkeypatch, model.state_dict(), build, digest=driver.digest)


# The route: the digest is taken only where the first unit request is built.


def _counted(monkeypatch, taken: list, *, decline: str | None = None):
    def fingerprint(vae, *args, **kwargs):
        taken.append(vae)
        if decline is not None:
            raise vae_decode_env.Decline(decline)
        return SimpleNamespace(digest="digest")

    monkeypatch.setattr(vae_decode_env, "weight_fingerprint", fingerprint)


def _route(monkeypatch, vae, ranks):
    monkeypatch.setattr(vae_decode_route, "armed_handle", lambda: _handle())
    monkeypatch.setattr(vae_decode_remote, "remote_ranks", lambda _handle: list(ranks))
    monkeypatch.setattr(vae_decode_env, "describe", lambda _vae: {"vae_class": "x"})
    # These VAEs are stand-ins with no modules: tests/test_vae_decode_census.py holds the code census.
    monkeypatch.setattr("dgx_monarch.vae_decode_census.for_driver", lambda _vae, _say: ({"tree": "t"}, ""))
    return vae_decode_route._open(vae, torch.empty(1, 16, 21, 60, 104), DECODE_TILED)


def _arguments():
    return {"samples": torch.zeros(1, 4, 8, 8), "function": None, "tile": (4, 4), "overlap": 1,
            "upscale_amount": 8, "out_channels": 3, "output_device": "cpu", "downscale": False,
            "index_formulas": None, "pbar": None}


def _plan(monkeypatch, plan):
    def multidim_plan(*_args, **_kwargs):
        if isinstance(plan, Exception):
            raise plan
        return plan

    monkeypatch.setattr(vae_decode_plan, "multidim_plan", multidim_plan)


class _Chunked:
    """A MiniMax H3 decoder whose stock temporal decode returns a marker."""

    def decode_temporal(self, z, output_buffer=None):
        return "stock"

    def _adaptive_decode(self, z, *args, **kwargs):
        return "stock"


@pytest.mark.parametrize("path", ["no_ranks", "busy", "plan_error", "one_tile", "h3_unreadable", "h3_one_chunk"])
def test_a_decode_that_asks_no_rank_never_takes_the_digest(tmp_path, monkeypatch, path):
    """Each digest reads the whole VAE: about 0.1 s for Wan 2.1 up to several seconds for MiniMax H3 video."""
    taken: list = []
    _counted(monkeypatch, taken)
    vae = _loader_vae(tmp_path, monkeypatch)
    route = _route(monkeypatch, vae, () if path == "no_ranks" else (1,))
    if path == "no_ranks":
        assert route is None
        assert "no Worker rank sits on a GPU other than this driver's" in vae_decode_telemetry.last()["reason"]
    elif path == "busy":
        from dgx_monarch import mesh_session

        monkeypatch.setattr(mesh_session, "mutation_render_session",
                            lambda *_a, **_k: (_ for _ in ()).throw(RuntimeError("another render holds the mesh")))
        assert route.run(lambda: "stock") == "stock"
        assert "the mesh is busy or not ready" in vae_decode_telemetry.last()["reason"]
    elif path in ("plan_error", "one_tile"):
        from vae_decode_witness import driver_example

        _plan(monkeypatch, vae_decode_plan.PlanError("no plan") if path == "plan_error"
              else [vae_decode_plan.Geometry(0, (1, 4, 4, 4), (64, 16, 4, 1))])
        def loop(**_kw):
            return "stock"

        driver_example(monkeypatch, vae, _route, loop, None, endpoint=(sys.modules[__name__], "_route"))
        assert route.split_multidim(loop, _arguments()) == "stock"
    else:
        from vae_decode_witness import driver_example

        def h3_units(_fsm, z):
            if path == "h3_unreadable":
                raise AttributeError("no _decode_temporal_chunks")
            return [z], [z]

        monkeypatch.setattr(vae_decode_plan, "h3_units", h3_units)
        fsm = _Chunked()
        vae.first_stage_model = fsm
        driver_example(monkeypatch, vae, _route, _Chunked.decode_temporal, _Chunked._adaptive_decode,
                       kind="h3_chunk", endpoint=(sys.modules[__name__], "_route"))
        assert route.split_h3(fsm, torch.zeros(1, 24, 3, 2, 2)) == "stock"
    assert taken == []


def test_a_decode_that_will_ask_a_rank_takes_the_digest_once_and_sends_it(tmp_path, monkeypatch):
    from vae_decode_witness import driver_example

    taken: list = []
    _counted(monkeypatch, taken)
    vae = _loader_vae(tmp_path, monkeypatch)
    route = _route(monkeypatch, vae, (1,))
    _plan(monkeypatch, [vae_decode_plan.Geometry(0, (1, 4, 4, 4), (256, 64, 8, 1)),
                        vae_decode_plan.Geometry(4, (1, 4, 4, 4), (256, 64, 8, 1))])
    vae.vae_output_dtype = lambda: torch.float32
    sent: list = []

    @contextlib.contextmanager
    def pumps(self, board, kind, inputs, *rest):
        sent.append(rest[-1] if len(rest) == 4 else self.source)
        yield

    monkeypatch.setattr(vae_decode_route._Route, "_pumps", pumps)
    monkeypatch.setattr(vae_decode_plan, "MultidimReplay", lambda *_a, **_k: SimpleNamespace(broken=None))

    def loop(**_kw):
        return "stock"

    with monkeypatch.context() as fake:
        driver_example(fake, vae, pumps, loop, None, endpoint=(vae_decode_route._Route, "_pumps"))
        assert route.split_multidim(loop, _arguments()) == "stock"
        assert route.split_multidim(loop, _arguments()) == "stock"
    assert len(sent) == 2
    assert route.split_multidim(loop, _arguments()) == "stock"
    assert len(sent) == 2 and any("unreviewed" in note for note in route._notes)
    assert taken == [vae] and [source["weight_fingerprint"] for source in sent] == ["digest", "digest"]


def test_the_unit_requests_carry_the_weighed_source(monkeypatch):
    """The route opens with the cheap source; each unit request carries the one with the digest."""
    from dgx_monarch.vae_decode_families import Family

    bases: list[dict] = []
    monkeypatch.setattr(vae_decode_remote, "sender", lambda _h, _t, base, _inputs: bases.append(base) or None)
    monkeypatch.setattr(vae_decode_remote, "waiter", lambda _handle: None)
    monkeypatch.setattr(vae_decode_pumps, "pump", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(vae_decode_route, "_interrupt", lambda: None)  # asks ComfyUI, which the regular CI job lacks
    cheap = {"folder": "vae", "name": "wan.safetensors", "signature": "s", "metadata": None,
             "dtype": "torch.bfloat16"}
    route = vae_decode_route._Route(_handle(), Family("wan21", "multidim", frozenset({DECODE_TILED})),
                                    SimpleNamespace(), [1], cheap, {"vae_class": "x"},
                                    vae_decode_telemetry.DecodeRecord(family="wan21", entry=DECODE_TILED),
                                    evidence()["census"])
    board = vae_decode_route._Route._board([(1, 3, 8, 8)], torch.float32)
    with route._pumps(board, "multidim", [torch.zeros(1, 4, 1, 1)], torch.float32, lambda _unit: (1, 3, 8, 8),
                      torch.float32, {**cheap, "weight_fingerprint": "digest"}):
        pass
    assert [base["vae"].get("weight_fingerprint") for base in bases] == ["digest"]


def test_a_digest_the_driver_cannot_prove_keeps_the_decode_here_and_says_why(tmp_path, monkeypatch):
    from vae_decode_witness import driver_example

    taken: list = []
    _counted(monkeypatch, taken, decline="the VAE's weights could not be read (RuntimeError: weights offloaded)")
    vae = _loader_vae(tmp_path, monkeypatch)
    route = _route(monkeypatch, vae, (1,))
    _plan(monkeypatch, [vae_decode_plan.Geometry(0, (1, 4, 4, 4), (256, 64, 8, 1)),
                        vae_decode_plan.Geometry(4, (1, 4, 4, 4), (256, 64, 8, 1))])

    def loop(**_kw):
        return "stock"

    driver_example(monkeypatch, vae, _route, loop, None, endpoint=(sys.modules[__name__], "_route"))
    assert route.split_multidim(loop, _arguments()) == "stock"
    assert taken == [vae] and route.record.units == 0
    assert route._notes == ["no Worker can prove it holds this VAE's weights: the VAE's weights could not be "
                            "read (RuntimeError: weights offloaded)"]


@pytest.mark.parametrize("error", [OSError(errno.EIO, "Input/output error"), RecursionError("header too deep")])
def test_a_digest_that_fails_to_read_its_file_keeps_the_decode_here_and_says_why(tmp_path, monkeypatch, caplog,
                                                                                error):
    """An I/O or parse error while the driver weighs its VAE is a reason, never an error of the decode."""
    from dgx_monarch import safetensors_header
    from vae_decode_witness import driver_example

    caplog.set_level(logging.INFO, logger="dgx_monarch.vae_decode")
    monkeypatch.setattr(vae_decode_env, "_WARNED", set(), raising=False)
    vae = _loader_vae(tmp_path, monkeypatch)
    route = _route(monkeypatch, vae, (1,))
    _plan(monkeypatch, [vae_decode_plan.Geometry(0, (1, 4, 4, 4), (256, 64, 8, 1)),
                        vae_decode_plan.Geometry(4, (1, 4, 4, 4), (256, 64, 8, 1))])

    def broken(_path):
        raise error

    def loop(**_kw):
        return "stock"

    monkeypatch.setattr(safetensors_header, "read_safetensors_header", broken)
    driver_example(monkeypatch, vae, _route, loop, None, endpoint=(sys.modules[__name__], "_route"))
    assert route.split_multidim(loop, _arguments()) == "stock"
    assert route.record.units == 0
    assert route._notes == [f"no Worker can prove it holds this VAE's weights: the digest of vae/wan.safetensors "
                            f"could not be taken ({type(error).__name__}: {error})"]
    assert [line.split(" could not be taken")[0] for line in _warnings(caplog)] == [
        "the VAE weight digest of vae/wan.safetensors"]


@pytest.mark.parametrize("error", [ValueError("bad metadata"), KeyboardInterrupt()], ids=["error", "cancel"])
def test_any_failure_of_the_drivers_source_keeps_the_decode_here_and_a_cancel_passes(tmp_path, monkeypatch, error):
    from vae_decode_witness import driver_example

    vae = _loader_vae(tmp_path, monkeypatch)
    _plan(monkeypatch, [vae_decode_plan.Geometry(0, (1, 4, 4, 4), (256, 64, 8, 1)),
                        vae_decode_plan.Geometry(4, (1, 4, 4, 4), (256, 64, 8, 1))])
    route = _route(monkeypatch, vae, (1,))

    def failing(_vae, **_kwargs):
        raise error

    def loop(**_kw):
        return "stock"

    monkeypatch.setattr(vae_decode_remote, "vae_source", failing)
    driver_example(monkeypatch, vae, _route, loop, None, endpoint=(sys.modules[__name__], "_route"))
    if isinstance(error, KeyboardInterrupt):
        with pytest.raises(KeyboardInterrupt):
            route.split_multidim(loop, _arguments())
        return
    assert route.split_multidim(loop, _arguments()) == "stock"
    assert route._notes == ["no Worker can prove it holds this VAE's weights: taking its digest failed "
                            "(ValueError: bad metadata)"]


def test_a_worker_that_cannot_take_its_own_digest_declines_and_says_why(tmp_path, monkeypatch, caplog):
    """The Worker's rank refuses the split with the cause, where an unguarded error failed the decode."""
    from dgx_monarch import safetensors_header

    caplog.set_level(logging.INFO, logger="dgx_monarch.vae_decode")
    monkeypatch.setattr(vae_decode_env, "_WARNED", set(), raising=False)
    model = torch.nn.Linear(4, 4)
    real = safetensors_header.read_safetensors_header

    def build(sd=None, metadata=None, dtype=None):
        built = torch.nn.Linear(4, 4)
        built.load_state_dict(sd)
        return _built(built, dtype)

    def broken(path):
        if str(path).endswith("worker/wan.safetensors"):
            raise OSError(errno.EIO, "Input/output error")
        return real(path)

    monkeypatch.setattr(safetensors_header, "read_safetensors_header", broken)
    with pytest.raises(vae_decode.Decline, match=re.escape(
            "this host cannot prove its vae/wan.safetensors holds the driver's weights: the digest of "
            "vae/wan.safetensors could not be taken (OSError: [Errno 5] Input/output error)")):
        _worker_load(tmp_path, monkeypatch, model.state_dict(), build)
    assert _warnings(caplog) == ["the VAE weight digest of vae/wan.safetensors could not be taken (OSError: "
                                 "[Errno 5] Input/output error), so this side does not split the decode; this "
                                 "warning comes back once the same step has succeeded again"]
    with pytest.raises(KeyboardInterrupt):
        monkeypatch.setattr(safetensors_header, "read_safetensors_header",
                            lambda _path: (_ for _ in ()).throw(KeyboardInterrupt()))
        vae_decode_env.weight_fingerprint(SimpleNamespace(first_stage_model=model, vae_dtype=torch.bfloat16),
                                          str(tmp_path / "worker" / "wan.safetensors"))


def _warnings(caplog):
    return [record.getMessage() for record in caplog.records
            if record.name == "dgx_monarch.vae_decode" and record.levelno == logging.WARNING]


def test_a_digest_error_logs_one_warning_per_file_and_kind_until_a_digest_is_taken(tmp_path, monkeypatch, caplog):
    """A lasting fault logs once, not on every decode; a new kind, or the same fault after the file's digest
    was taken again, logs once more."""
    from dgx_monarch import safetensors_header

    caplog.set_level(logging.INFO, logger="dgx_monarch.vae_decode")
    monkeypatch.setattr(vae_decode_env, "_WARNED", set(), raising=False)
    model = torch.nn.Linear(4, 4)
    vae = SimpleNamespace(first_stage_model=model, vae_dtype=torch.float32)
    path = _file(tmp_path, model)
    other = _file(tmp_path, model, "other.safetensors")
    real = safetensors_header.read_safetensors_header
    error: list[BaseException] = [OSError(errno.EIO, "Input/output error")]

    def broken(_path):
        raise error[0]

    monkeypatch.setattr(safetensors_header, "read_safetensors_header", broken)
    for _decode in range(3):
        with pytest.raises(vae_decode_env.Decline, match="could not be taken"):
            vae_decode_env.weight_fingerprint(vae, path)
    assert _warnings(caplog) == ["the VAE weight digest of vae.safetensors could not be taken (OSError: [Errno 5] "
                                 "Input/output error), so this side does not split the decode; this warning comes "
                                 "back once the same step has succeeded again"]
    error[0] = AttributeError("'NoneType' object has no attribute 'shape'")
    for name in (path, path, other):
        with pytest.raises(vae_decode_env.Decline):
            vae_decode_env.weight_fingerprint(vae, name)
    assert len(_warnings(caplog)) == 3 and "(AttributeError: " in _warnings(caplog)[1]
    assert "digest of other.safetensors " in _warnings(caplog)[2]
    monkeypatch.setattr(safetensors_header, "read_safetensors_header", real)
    vae_decode_env.weight_fingerprint(vae, path)
    monkeypatch.setattr(safetensors_header, "read_safetensors_header", broken)
    with pytest.raises(vae_decode_env.Decline):
        vae_decode_env.weight_fingerprint(vae, path)
    with pytest.raises(vae_decode_env.Decline):
        vae_decode_env.weight_fingerprint(vae, other)
    assert len(_warnings(caplog)) == 4 and "digest of vae.safetensors " in _warnings(caplog)[3]


class _FailingOs:
    """``os`` as vae_decode_env sees it, with one call failing."""

    def __init__(self, name, error):
        self._name, self._error = name, error

    def __getattr__(self, name):
        if name == self._name:
            def fail(*_args, **_kwargs):
                raise self._error
            return fail
        return getattr(os, name)


@pytest.mark.parametrize("where", ["reading the state", "hashing the values", "reading a file-only entry"])
def test_an_unexpected_error_inside_the_digest_logs_one_warning(tmp_path, monkeypatch, caplog, where):
    """The digest's own catches warn as its wrapper does: only the named ordinary declines stay quiet."""
    caplog.set_level(logging.INFO, logger="dgx_monarch.vae_decode")
    monkeypatch.setattr(vae_decode_env, "_WARNED", set(), raising=False)
    model = torch.nn.Linear(4, 4)
    path = _file(tmp_path, model, **{"extra.weight": torch.ones(3)})
    vae = SimpleNamespace(first_stage_model=model, vae_dtype=torch.float32)
    if where == "reading the state":
        vae.first_stage_model = SimpleNamespace(state_dict=lambda: None.items())
        detail, cause = "AttributeError: 'NoneType' object has no attribute 'items'", "the VAE's weights could not be read"
    elif where == "hashing the values":
        monkeypatch.setattr(vae_decode_env, "FINGERPRINT_CHUNK_ELEMENTS", None)
        detail, cause = "TypeError: ", "the VAE's weights could not be read"
    else:
        monkeypatch.setattr(vae_decode_env, "os", _FailingOs("pread", OSError(errno.EIO, "Input/output error")))
        detail, cause = "OSError: [Errno 5] Input/output error", "the VAE file could not be read"
    for _decode in range(3):
        with pytest.raises(vae_decode_env.Decline, match=re.escape(f"{cause} ({detail}")):
            vae_decode_env.weight_fingerprint(vae, path, "vae/wan.safetensors")
    assert len(_warnings(caplog)) == 1
    assert _warnings(caplog)[0].startswith(f"the VAE weight digest of vae/wan.safetensors could not be taken "
                                           f"({detail}")


@pytest.mark.parametrize("where", ["the header's open", "the digest's catch-all", "a file-only entry's open",
                                   "an error that quotes the path"])
def test_no_digest_line_carries_the_files_full_path(tmp_path, monkeypatch, caplog, where):
    """A user reports the WARNING and the reason: they name the file by its folder and name, never by the
    full path an OSError carries, so no home folder reaches a public report."""
    from dgx_monarch import safetensors_header

    caplog.set_level(logging.INFO, logger="dgx_monarch.vae_decode")
    monkeypatch.setattr(vae_decode_env, "_WARNED", set(), raising=False)
    model = torch.nn.Linear(4, 4)
    path = _file(tmp_path, model, **{"extra.weight": torch.ones(3)})
    error, said = FileNotFoundError(errno.ENOENT, "No such file or directory", path), "No such file or directory"
    if where == "the header's open":
        Path(path).unlink()
    elif where == "a file-only entry's open":
        monkeypatch.setattr(vae_decode_env, "os", _FailingOs("open", error))
    else:
        if where == "an error that quotes the path":
            error, said = ValueError(f"{path} holds a header too deep to parse"), "vae/wan.safetensors holds a header"
        monkeypatch.setattr(safetensors_header, "read_safetensors_header",
                            lambda _path: (_ for _ in ()).throw(error))
    with pytest.raises(vae_decode_env.Decline) as declined:
        vae_decode_env.weight_fingerprint(SimpleNamespace(first_stage_model=model, vae_dtype=torch.float32), path,
                                          "vae/wan.safetensors")
    lines = [str(declined.value), *_warnings(caplog)]
    assert lines[0].count(said) == 1 and len(lines) == (1 if "header" in where else 2)
    assert not [line for line in lines if str(tmp_path) in line], lines


@pytest.mark.parametrize("case", ["not safetensors", "shape", "renamed", "none held"])
def test_an_ordinary_digest_decline_logs_no_warning(tmp_path, monkeypatch, caplog, case):
    caplog.set_level(logging.INFO, logger="dgx_monarch.vae_decode")
    monkeypatch.setattr(vae_decode_env, "_WARNED", set(), raising=False)
    model = torch.nn.Linear(4, 4)
    path = _file(tmp_path, model)
    if case == "not safetensors":
        path = str(Path(path).rename(tmp_path / "vae.ckpt"))
    elif case == "shape":
        model = torch.nn.Linear(4, 2)
    elif case == "renamed":
        path = str(_save(tmp_path / "renamed.safetensors", {"old." + key: value for key, value
                                                            in model.state_dict().items()}))
    else:
        path = str(_save(tmp_path / "none.safetensors", {}))
    with pytest.raises(vae_decode_env.Decline):
        vae_decode_env.weight_fingerprint(SimpleNamespace(first_stage_model=model, vae_dtype=torch.float32), path)
    assert _warnings(caplog) == []


def test_a_failed_driver_source_logs_one_warning_until_a_source_is_read(tmp_path, monkeypatch, caplog):
    caplog.set_level(logging.INFO, logger="dgx_monarch.vae_decode")
    monkeypatch.setattr(vae_decode_env, "_WARNED", set(), raising=False)
    vae = _loader_vae(tmp_path, monkeypatch)

    def failing(_vae, **_kwargs):
        raise ValueError("bad metadata")

    monkeypatch.setattr(vae_decode_remote, "vae_source", failing)
    reasons = {vae_decode_remote.weighed_source(vae) for _decode in range(3)}
    assert reasons == {"no Worker can prove it holds this VAE's weights: taking its digest failed "
                       "(ValueError: bad metadata)"}
    assert _warnings(caplog) == ["the driver could not read its VAE's source and digest (ValueError: bad "
                                 "metadata), so this side does not split the decode; this warning comes back once "
                                 "the same step has succeeded again"]
    monkeypatch.setattr(vae_decode_remote, "vae_source", lambda _vae, **_kwargs: {"name": "wan.safetensors"})
    assert vae_decode_remote.weighed_source(vae) == {"name": "wan.safetensors"}
    monkeypatch.setattr(vae_decode_remote, "vae_source", failing)
    vae_decode_remote.weighed_source(vae)
    assert len(_warnings(caplog)) == 2
    vae_decode_remote.weighed_source(SimpleNamespace())  # another VAE, the same kind: once per kind for all
    assert len(_warnings(caplog)) == 2
    denied = PermissionError(errno.EACCES, "Permission denied", str(tmp_path / "vae" / "wan.safetensors"))
    monkeypatch.setattr(vae_decode_remote, "vae_source", lambda _vae, **_kwargs: (_ for _ in ()).throw(denied))
    reason = vae_decode_remote.weighed_source(vae)
    assert reason.endswith("taking its digest failed (PermissionError: [Errno 13] Permission denied)")
    assert len(_warnings(caplog)) == 3 and str(tmp_path) not in _warnings(caplog)[2]


def test_a_change_past_the_first_chunk_of_a_file_only_entry_changes_the_digest(tmp_path, monkeypatch):
    """Every chunk of an entry the model does not hold is hashed, not only the first."""
    model = torch.nn.Linear(2, 2)
    vae = SimpleNamespace(first_stage_model=model, vae_dtype=torch.float32)
    leftover = torch.zeros(64)
    changed = leftover.clone()
    changed[-1] = 1.0
    first = _file(tmp_path, model, "a.safetensors", leftover=leftover)
    second = _file(tmp_path, model, "b.safetensors", leftover=changed)
    monkeypatch.setattr(vae_decode_env, "FINGERPRINT_CHUNK_ELEMENTS", 2)  # 8-byte reads of the 256-byte entry
    assert vae_decode_env.weight_fingerprint(vae, first).unheld == 1
    assert vae_decode_env.weight_fingerprint(vae, first).digest != vae_decode_env.weight_fingerprint(vae, second).digest


def _request(digest):
    vae = {"folder": "vae", "name": "wan.safetensors", "signature": "sig", "metadata": None,
           "dtype": "torch.bfloat16"}
    if digest is not None:
        vae["weight_fingerprint"] = digest
    return with_input({**evidence(), **destination(), "kind": "multidim", "unit": 0, "vae": vae,
                       "output_dtype": "torch.float32", "env": environment()}, torch.zeros(1, 4, 1, 2, 2))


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
    worker = SimpleNamespace(_vae_resident=_held("a" * 32))
    loads, drops = [], []

    def load(_worker, spec):
        loads.append(spec.weight_fingerprint)
        raise vae_decode.Decline("this host's vae/wan.safetensors loaded weights that differ from the driver's VAE")

    monkeypatch.setattr(vae_decode, "_load", load)
    monkeypatch.setattr(vae_decode, "drop_resident", lambda w: drops.append(w._vae_resident))
    with pytest.raises(vae_decode.Decline, match="differ from the driver's VAE"):
        vae_decode._resident(worker, vae_decode._validated(_request("d" * 32)))
    assert loads == ["d" * 32] and len(drops) == 1

    same = SimpleNamespace(_vae_resident=_held("d" * 32))
    held, loaded = vae_decode._resident(same, vae_decode._validated(_request("d" * 32)))
    assert held is same._vae_resident and loaded is False and loads == ["d" * 32]
