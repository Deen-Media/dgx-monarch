"""LoRA on FSDP-sharded weights: the full-then-slice bake in actor/fsdp_lora.py.

Geometry against torch.chunk, file reads against a real safetensors file, and
an end-to-end bake on a one-rank gloo FSDP model with comfy's LoRA math faked
as "times two": the shard is written through the DTensor's local view and the
next forward under real FSDP2 sees the baked value, the aliasing the bake
relies on. The verify parks the pristine full weight on the module and puts
the identical DTensor Parameter object back.
"""
from __future__ import annotations

import json
import struct
import sys
import time
import types
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from dgx_monarch.actor import fsdp_lora
from dgx_monarch.actor.unbake import UnbakeError
from dgx_monarch.adapters.base import UnsupportedModelError
from dgx_monarch.adapters.fsdp import validate_fsdp_launch_loras
from dgx_monarch.refusal import RefusalClass, RefusalTag, parse_leading_refusal_tag


@pytest.mark.parametrize("rows", [1, 2, 3, 7, 8, 16, 17])
@pytest.mark.parametrize("world", [1, 2, 4])
def test_shard_rows_match_torch_chunk(rows, world):
    chunks = torch.chunk(torch.arange(rows), world, dim=0)
    for rank in range(world):
        start, stop = fsdp_lora.shard_rows(rows, world, rank)
        expected = chunks[rank].tolist() if rank < len(chunks) else []
        assert list(range(start, stop)) == expected


def _write_safetensors(path: Path, tensors: dict[str, torch.Tensor]) -> None:
    header = {}
    blob = b""
    for name, tensor in tensors.items():
        raw = tensor.contiguous().view(torch.uint8).numpy().tobytes() if tensor.dtype != torch.uint8 \
            else tensor.numpy().tobytes()
        dtype = {torch.bfloat16: "BF16", torch.float32: "F32", torch.float16: "F16"}[tensor.dtype]
        header[name] = {"dtype": dtype, "shape": list(tensor.shape),
                        "data_offsets": [len(blob), len(blob) + len(raw)]}
        blob += raw
    encoded = json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q", len(encoded)) + encoded + blob)


def test_read_full_and_rows_reproduce_the_file(tmp_path):
    weight = torch.arange(12, dtype=torch.float32).reshape(6, 2).to(torch.bfloat16)
    path = tmp_path / "m.safetensors"
    _write_safetensors(path, {"blocks.0.lin.weight": weight})
    header = fsdp_lora.read_safetensors_header(path)
    ft = header["blocks.0.lin.weight"]
    with open(path, "rb") as f:
        assert torch.equal(fsdp_lora.read_full(f.fileno(), ft), weight)
        assert torch.equal(fsdp_lora.read_rows(f.fileno(), ft, 2, 5), weight[2:5])
        assert fsdp_lora.read_rows(f.fileno(), ft, 6, 6).shape == (0, 2)


def test_lora_on_fsdp_needs_low_rss():
    validate_fsdp_launch_loras(None, lora_low_rss=False)  # no stack: fine
    validate_fsdp_launch_loras(("a",), lora_low_rss=True)
    validate_fsdp_launch_loras(("a",), lora_low_rss=None)  # unknown here: the worker decides
    with pytest.raises(UnsupportedModelError, match="lora_low_rss"):
        validate_fsdp_launch_loras(("a",), lora_low_rss=False)


class _Block(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.lin = torch.nn.Linear(4, 4, bias=False, dtype=torch.bfloat16)

    def forward(self, x):
        return self.lin(x)


class _Root(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.blocks = torch.nn.ModuleList([_Block()])

    def forward(self, x):
        for block in self.blocks:
            x = block(x)
        return x




def _install_comfy_stub(monkeypatch):
    def get_attr(obj, attr):
        for part in attr.split("."):
            obj = getattr(obj, part)
        return obj

    mm = types.ModuleType("comfy.model_management")
    mm.lora_compute_dtype = lambda device: torch.float32
    mm.cast_to_device = lambda w, device, dtype, copy=False: w.detach().clone().to(dtype)
    mp = types.ModuleType("comfy.model_patcher")
    mp.get_key_weight = lambda model, key: (get_attr(model, key), None, None)
    lora = types.ModuleType("comfy.lora")
    lora.calculate_weight = lambda patches, temp, key: temp * 2
    cfloat = types.ModuleType("comfy.float")
    cfloat.stochastic_rounding = lambda out, dtype, seed=0: out.to(dtype)
    cutils = types.ModuleType("comfy.utils")
    cutils.string_to_seed = lambda key: 0
    cutils.get_attr = get_attr
    comfy = types.ModuleType("comfy")
    for name, mod in [("comfy.model_management", mm), ("comfy.model_patcher", mp),
                      ("comfy.lora", lora), ("comfy.float", cfloat), ("comfy.utils", cutils)]:
        setattr(comfy, name.split(".")[1], mod)
        monkeypatch.setitem(sys.modules, name, mod)
    monkeypatch.setitem(sys.modules, "comfy", comfy)


class _Active:
    """The slice of ModelPatcher the bake touches, over a real module tree."""

    def __init__(self, model, patches):
        self.model = model
        self.patches = dict(patches)
        self.backup: dict = {}
        self.backup_buffers: dict = {}
        self.load_device = torch.device("cpu")

    def patch_weight_to_device(self, key, device_to=None, return_weight=False):
        import comfy.float
        import comfy.lora
        import comfy.model_patcher as mp

        weight, _set, _convert = mp.get_key_weight(self.model, key)
        out = comfy.lora.calculate_weight(self.patches[key], weight.detach().clone().float(), key)
        return comfy.float.stochastic_rounding(out, weight.dtype, seed=0)


def _one_rank_fsdp(tmp_path, model):
    from torch.distributed.device_mesh import init_device_mesh

    torch.distributed.init_process_group(
        backend="gloo", init_method=f"file://{tmp_path / 'pg'}", rank=0, world_size=1)
    mesh = init_device_mesh("cpu", (1,))
    for p in model.parameters():
        p.requires_grad = False
    for block in model.blocks:
        torch.distributed.fsdp.fully_shard(block, mesh=mesh)
    torch.distributed.fsdp.fully_shard(model, mesh=mesh, reshard_after_forward=True)
    return model


def test_bake_writes_the_shard_and_the_next_forward_sees_it(tmp_path, monkeypatch):
    import torch.distributed.fsdp

    if torch.distributed.is_initialized():
        pytest.skip("a process group is already initialized in this session")
    _install_comfy_stub(monkeypatch)
    model = _Root()
    pristine = torch.arange(16, dtype=torch.float32).reshape(4, 4).to(torch.bfloat16)
    with torch.no_grad():
        model.blocks[0].lin.weight.copy_(pristine)
    path = tmp_path / "m.safetensors"
    _write_safetensors(path, {"blocks.0.lin.weight": pristine})
    key = "blocks.0.lin.weight"
    try:
        model = _one_rank_fsdp(tmp_path, model)
        x = torch.ones(2, 4, dtype=torch.bfloat16)
        with torch.no_grad():
            before = model(x)
        active = _Active(model, {key: ["patch"]})
        store = SimpleNamespace(swap_verify=-1)
        record = fsdp_lora.apply_stack(store, active, str(path), None)
        assert set(record.mapped) == {key}
        assert active.patches == {}
        sharded = model.blocks[0].lin.weight
        assert type(sharded).__name__ == "DTensor"
        assert torch.equal(fsdp_lora.local_shard(sharded), pristine * 2)
        with torch.no_grad():
            after = model(x)
        assert torch.equal(after, before * 2)
        # A second stack that drops the key restores the pristine rows from disk.
        active2 = _Active(model, {})
        record2 = fsdp_lora.apply_stack(store, active2, str(path), record)
        assert record2.mapped == {}
        assert torch.equal(fsdp_lora.local_shard(sharded), pristine)
        with torch.no_grad():
            assert torch.equal(model(x), before)
    finally:
        torch.distributed.destroy_process_group()


def test_a_shard_that_misses_the_verify_is_counted_as_a_whole_weight_is(tmp_path, monkeypatch):
    """Cluster Status, dgxm top and the metric read the store's count."""
    if torch.distributed.is_initialized():
        pytest.skip("a process group is already initialized in this session")
    _install_comfy_stub(monkeypatch)
    model = _Root()
    pristine = torch.ones(4, 4, dtype=torch.bfloat16)
    with torch.no_grad():
        model.blocks[0].lin.weight.copy_(pristine)
    key, path = "blocks.0.lin.weight", tmp_path / "m.safetensors"
    _write_safetensors(path, {key: pristine})
    monkeypatch.setattr(fsdp_lora, "bake_key", lambda *_args, **_kwargs: None)   # the shard keeps the file's rows
    store = SimpleNamespace(swap_verify=-1, verify_failures=0)
    try:
        model = _one_rank_fsdp(tmp_path, model)
        with pytest.raises(UnbakeError, match="MISMATCH"):
            fsdp_lora.apply_stack(store, _Active(model, {key: ["patch"]}), str(path), None)
    finally:
        torch.distributed.destroy_process_group()
    assert store.verify_failures == 1


def test_verify_restores_the_identical_parameter_object(tmp_path, monkeypatch):
    import torch.distributed.fsdp

    if torch.distributed.is_initialized():
        pytest.skip("a process group is already initialized in this session")
    _install_comfy_stub(monkeypatch)
    model = _Root()
    pristine = torch.ones(4, 4, dtype=torch.bfloat16)
    with torch.no_grad():
        model.blocks[0].lin.weight.copy_(pristine)
    key = "blocks.0.lin.weight"
    try:
        model = _one_rank_fsdp(tmp_path, model)
        sharded = model.blocks[0].lin.weight
        active = _Active(model, {key: ["patch"]})
        fsdp_lora.bake_key(active, key, pristine, 0, 1)
        fsdp_lora.verify_key(active, key, pristine, 0, 1)
        assert model.blocks[0].lin.weight is sharded
        with torch.no_grad():
            out = model(torch.ones(1, 4, dtype=torch.bfloat16))
        assert out.shape == (1, 4)
        # A drifted shard fails the verify and names the key.
        with torch.no_grad():
            fsdp_lora.local_shard(sharded).zero_()
        with pytest.raises(UnbakeError, match="MISMATCH"):
            fsdp_lora.verify_key(active, key, pristine, 0, 1)
        assert model.blocks[0].lin.weight is sharded
    finally:
        torch.distributed.destroy_process_group()


def test_capture_refuses_a_shard_that_is_not_pristine(tmp_path, monkeypatch):
    import torch.distributed.fsdp

    if torch.distributed.is_initialized():
        pytest.skip("a process group is already initialized in this session")
    _install_comfy_stub(monkeypatch)
    model = _Root()
    pristine = torch.ones(4, 4, dtype=torch.bfloat16)
    path = tmp_path / "m.safetensors"
    _write_safetensors(path, {"blocks.0.lin.weight": pristine})
    with torch.no_grad():
        model.blocks[0].lin.weight.copy_(pristine * 3)  # live differs from disk
    try:
        model = _one_rank_fsdp(tmp_path, model)
        with pytest.raises(UnbakeError, match="not pristine"):
            fsdp_lora.capture_record(model, ["blocks.0.lin.weight"], str(path), 0, 1)
    finally:
        torch.distributed.destroy_process_group()


# The header preflight (adapters.detect.fsdp_lora_admission_property) and the
# live backstop (adapters.fsdp_lora_admission.refuse_unless_fsdp_lora_admits)
# catch a comfy-kitchen quantized checkpoint before the bake. Neither can
# predict a fp32-island checkpoint's live cast (docs/TROUBLESHOOTING.md #17),
# so _file_tensor's dtype-mismatch check is the only enforcement for that
# shape, and it is typed the same way: a class P refusal, not a bare
# UnbakeError, so a worker raise reads as a deliberate CONSUMED lease
# (nodes/pending.py typed_worker_refusal), not an abandoned one.

def test_capture_refuses_a_krea2_style_dtype_mismatch_typed(tmp_path, monkeypatch):
    """The checkpoint stores this key as fp32 (an unaudited fp32 island) but
    the live FSDP-wrapped parameter is bf16 (cast at load), the shape that
    broke Krea2 RAW bf16. It raises through the real _file_tensor (via
    capture_record) as a tagged class P refusal."""
    import torch.distributed.fsdp

    if torch.distributed.is_initialized():
        pytest.skip("a process group is already initialized in this session")
    _install_comfy_stub(monkeypatch)
    model = _Root()  # blocks[0].lin.weight is real bf16, per _Block.__init__
    path = tmp_path / "m.safetensors"
    _write_safetensors(
        path, {"blocks.0.lin.weight": torch.ones(4, 4, dtype=torch.float32)})
    try:
        model = _one_rank_fsdp(tmp_path, model)
        with pytest.raises(
            UnbakeError, match="needs the file's own dtype",
        ) as raised:
            fsdp_lora.capture_record(model, ["blocks.0.lin.weight"], str(path), 0, 1)
        message = str(raised.value)
        assert parse_leading_refusal_tag(message) == RefusalTag(
            refusal_class=RefusalClass.PHYSICS, guard=None, waivable=False)
        assert "resident topology" in message
    finally:
        torch.distributed.destroy_process_group()


class _FakeQuantParam:
    """Stand-in for comfy_kitchen's QuantizedTensor: _is_quantized checks only
    for layout_cls and params, as in tests/test_unbake.py."""

    def __init__(self):
        self.layout_cls = "TensorCoreFP8E4M3Layout"
        self.params = SimpleNamespace()


def test_capture_refuses_a_quantized_key_typed(tmp_path):
    """No FSDP wrap needed: capture_record's quantized check runs before any
    shard read, and raises a tagged class P refusal, not a bare UnbakeError."""
    path = tmp_path / "m.safetensors"
    _write_safetensors(
        path, {"blocks.0.weight": torch.ones(4, 4, dtype=torch.bfloat16)})
    model = torch.nn.Module()
    model.blocks = torch.nn.ModuleList([torch.nn.Module()])
    model.blocks[0].weight = _FakeQuantParam()  # not a Parameter: stored plain

    with pytest.raises(
        UnbakeError, match="LoRA on quantized shards",
    ) as raised:
        fsdp_lora.capture_record(model, ["blocks.0.weight"], str(path), 0, 1)
    message = str(raised.value)
    assert parse_leading_refusal_tag(message) == RefusalTag(
        refusal_class=RefusalClass.PHYSICS, guard=None, waivable=False)
    assert "resident topology" in message


def test_bake_key_refuses_a_quantized_setter_typed(monkeypatch):
    """bake_key's own quantized detection (a comfy set_func or convert_func on
    the key) carries the same tag as capture_record's."""
    _install_comfy_stub(monkeypatch)
    import comfy.model_patcher as comfy_mp

    quantized_weight = torch.ones(2, 2, dtype=torch.bfloat16)
    monkeypatch.setattr(
        comfy_mp, "get_key_weight",
        lambda _model, _key: (quantized_weight, lambda *_a, **_k: None, None))
    active = SimpleNamespace(
        model=SimpleNamespace(), patches={"w": ["patch"]},
        load_device=torch.device("cpu"))

    with pytest.raises(
        UnbakeError, match="LoRA on quantized shards",
    ) as raised:
        fsdp_lora.bake_key(active, "w", quantized_weight, 0, 1)
    message = str(raised.value)
    assert parse_leading_refusal_tag(message) == RefusalTag(
        refusal_class=RefusalClass.PHYSICS, guard=None, waivable=False)


# A key ComfyUI renames as it loads the file. FLUX checkpoints store a q/k norm
# weight as "<...>_norm.scale"; ComfyUI's model config renames it to
# "<...>_norm.weight" (supported_models.Flux.process_unet_state_dict), and a
# LoRA names the model's key. On 2026-11-11 the FLUX.2 Klein distill LoRA,
# which carries diffs for 27 such weights, crashed uly2+fsdp with a bare
# "no checkpoint tensor for key ...norm.query_norm.weight".

class _NormBlock(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.lin = torch.nn.Linear(4, 4, bias=False, dtype=torch.bfloat16)
        self.query_norm = torch.nn.RMSNorm(4, dtype=torch.bfloat16)

    def forward(self, x):
        return self.lin(self.query_norm(x))


def _flux_style_renames(state_dict):
    """ComfyUI's Flux rule, as its model config applies it to a state dict."""
    return {(k[:-len(".scale")] + ".weight" if k.endswith("_norm.scale") else k): v
            for k, v in state_dict.items()}


class _NormRoot(torch.nn.Module):
    def __init__(self, process=_flux_style_renames):
        super().__init__()
        self.blocks = torch.nn.ModuleList([_NormBlock()])
        self.model_config = SimpleNamespace(process_unet_state_dict=process)

    def forward(self, x):
        for block in self.blocks:
            x = block(x)
        return x


_NORM_KEY = "blocks.0.query_norm.weight"
_NORM_FILE_KEY = "blocks.0.query_norm.scale"


def _norm_model(tmp_path, *, file_norm=None, file_key=_NORM_FILE_KEY, process=_flux_style_renames):
    model = _NormRoot(process)
    lin = torch.arange(16, dtype=torch.float32).reshape(4, 4).to(torch.bfloat16)
    norm = torch.tensor([1.0, 1.5, 2.0, 2.5]).to(torch.bfloat16)
    with torch.no_grad():
        model.blocks[0].lin.weight.copy_(lin)
        model.blocks[0].query_norm.weight.copy_(norm)
    path = tmp_path / "m.safetensors"
    tensors = {"blocks.0.lin.weight": lin}
    if file_key is not None:
        tensors[file_key] = norm if file_norm is None else file_norm
    _write_safetensors(path, tensors)
    return model, path, lin, norm


def test_bake_finds_a_key_comfy_renames_at_load_under_its_file_name(tmp_path, monkeypatch):
    import torch.distributed.fsdp

    if torch.distributed.is_initialized():
        pytest.skip("a process group is already initialized in this session")
    _install_comfy_stub(monkeypatch)
    model, path, lin, norm = _norm_model(tmp_path)
    keys = ["blocks.0.lin.weight", _NORM_KEY]
    try:
        model = _one_rank_fsdp(tmp_path, model)
        x = torch.ones(2, 4, dtype=torch.bfloat16)
        with torch.no_grad():
            before = model(x)
        store = SimpleNamespace(swap_verify=-1)
        record = fsdp_lora.apply_stack(store, _Active(model, {key: ["patch"] for key in keys}),
                                       str(path), None)
        assert set(record.mapped) == set(keys)
        sharded = model.blocks[0].query_norm.weight
        assert type(sharded).__name__ == "DTensor"
        assert torch.equal(fsdp_lora.local_shard(sharded), norm * 2)
        assert torch.equal(fsdp_lora.local_shard(model.blocks[0].lin.weight), lin * 2)
        with torch.no_grad():
            assert not torch.equal(model(x), before)
        # The record binds the model's key to the file's tensor, so a stack that
        # drops the key restores this rank's rows from disk.
        record2 = fsdp_lora.apply_stack(store, _Active(model, {}), str(path), record)
        assert record2.mapped == {}
        assert torch.equal(fsdp_lora.local_shard(sharded), norm)
        with torch.no_grad():
            assert torch.equal(model(x), before)
    finally:
        torch.distributed.destroy_process_group()


@pytest.mark.parametrize("own_name_holds", ["other bytes", "another dtype", "another shape"])
def test_a_key_the_file_holds_under_both_names_binds_the_renamed_one(tmp_path, monkeypatch, own_name_holds):
    """ComfyUI loaded the renamed tensor; the file also holds one under the key's own name.

    The lookup used to stop at the first name the header has, bind the wrong
    tensor and call the model not pristine. It now takes the rename from
    ComfyUI's own load function and binds the renamed tensor.
    """
    import torch.distributed.fsdp

    if torch.distributed.is_initialized():
        pytest.skip("a process group is already initialized in this session")
    _install_comfy_stub(monkeypatch)
    model, path, lin, norm = _norm_model(tmp_path)
    decoy = {"other bytes": torch.tensor([9.0, 9.0, 9.0, 9.0]).to(torch.bfloat16),
             "another dtype": torch.tensor([1.0, 1.5, 2.0, 2.5], dtype=torch.float32),
             "another shape": torch.ones(8).to(torch.bfloat16)}[own_name_holds]
    _write_safetensors(path, {"blocks.0.lin.weight": lin, _NORM_KEY: decoy, _NORM_FILE_KEY: norm})
    try:
        model = _one_rank_fsdp(tmp_path, model)
        record = fsdp_lora.capture_record(model, [_NORM_KEY], str(path), 0, 1)
        header = fsdp_lora.read_safetensors_header(str(path))
        assert record.mapped[_NORM_KEY] == header[_NORM_FILE_KEY]
        assert record.mapped[_NORM_KEY] != header[_NORM_KEY]
        # With neither tensor equal to the live rows the model is not pristine, as before.
        with torch.no_grad():
            fsdp_lora.local_shard(model.blocks[0].query_norm.weight).add_(1)
        with pytest.raises(UnbakeError, match=r"not pristine|needs the file's own dtype"):
            fsdp_lora.capture_record(model, [_NORM_KEY], str(path), 0, 1)
    finally:
        torch.distributed.destroy_process_group()


def test_a_renamed_key_still_has_to_match_the_files_bytes(tmp_path, monkeypatch):
    """The rename only names a candidate; the byte check decides."""
    import torch.distributed.fsdp

    if torch.distributed.is_initialized():
        pytest.skip("a process group is already initialized in this session")
    _install_comfy_stub(monkeypatch)
    other = torch.tensor([9.0, 9.0, 9.0, 9.0]).to(torch.bfloat16)
    model, path, _lin, _norm = _norm_model(tmp_path, file_norm=other)
    try:
        model = _one_rank_fsdp(tmp_path, model)
        with pytest.raises(UnbakeError, match="not pristine"):
            fsdp_lora.capture_record(model, [_NORM_KEY], str(path), 0, 1)
    finally:
        torch.distributed.destroy_process_group()


@pytest.mark.parametrize("case", ["no tensor in the file", "no rename known", "config reads tensors"])
def test_capture_refuses_a_key_with_no_checkpoint_tensor_typed(tmp_path, monkeypatch, case):
    """A patched key the file holds under no name is a class P refusal raised
    before any shard is written, not a bare UnbakeError (the 2026-11-11 crash)."""
    import torch.distributed.fsdp

    if torch.distributed.is_initialized():
        pytest.skip("a process group is already initialized in this session")
    _install_comfy_stub(monkeypatch)

    def reads_tensors(state_dict):
        return {key: value * 2 for key, value in state_dict.items()}  # fails on a name

    kwargs = {"no tensor in the file": {"file_key": None},
              "no rename known": {"process": None},
              "config reads tensors": {"process": reads_tensors}}[case]
    model, path, lin, norm = _norm_model(tmp_path, **kwargs)
    try:
        model = _one_rank_fsdp(tmp_path, model)
        active = _Active(model, {"blocks.0.lin.weight": ["patch"], _NORM_KEY: ["patch"]})
        with pytest.raises(UnbakeError, match="holds no tensor under that name") as raised:
            fsdp_lora.apply_stack(SimpleNamespace(swap_verify=-1), active, str(path), None)
        message = str(raised.value)
        assert parse_leading_refusal_tag(message) == RefusalTag(
            refusal_class=RefusalClass.PHYSICS, guard=None, waivable=False)
        assert _NORM_KEY in message and "resident topology" in message
        # Raised by the capture, before the bake: no shard changed, the stack is intact.
        assert torch.equal(fsdp_lora.local_shard(model.blocks[0].lin.weight), lin)
        assert torch.equal(fsdp_lora.local_shard(model.blocks[0].query_norm.weight), norm)
        assert set(active.patches) == {"blocks.0.lin.weight", _NORM_KEY}
    finally:
        torch.distributed.destroy_process_group()


# A weight large enough that the sampled check reads only part of it: 64 x 128
# bf16 is 16 KiB, sampled in three 4 KiB windows, so bytes 4096 to 6143 are
# never read by the sampled check.
_BIG_KEY = "blocks.0.lin.weight"
_GAP_ELEMENT = 2100                     # byte 4200, between the first two windows


class _BigBlock(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.lin = torch.nn.Linear(128, 64, bias=False, dtype=torch.bfloat16)

    def forward(self, x):
        return self.lin(x)


class _BigRoot(_Root):
    def __init__(self, process=None):
        super().__init__()
        self.blocks = torch.nn.ModuleList([_BigBlock()])
        if process is not None:
            self.model_config = SimpleNamespace(process_unet_state_dict=process)


def _big_weight() -> torch.Tensor:
    return (torch.arange(64 * 128, dtype=torch.float32).reshape(64, 128) % 97 / 97).to(torch.bfloat16)


def _gap_twin(weight: torch.Tensor) -> torch.Tensor:
    """The same tensor with one element changed where no sampled window reads."""
    twin = weight.clone()
    twin.view(-1)[_GAP_ELEMENT] += 1
    return twin


def test_a_checkpoint_replaced_after_its_header_is_read_bakes_nothing(tmp_path, monkeypatch):
    """The bake reads through one descriptor bound to the header it read.

    A same-size replacement that differs only outside the sampled windows
    passed the sampled check, and the bake read the new file's bytes at the old
    offsets into the shard. Now the open descriptor must be the inode the
    header named, so the replacement refuses before any write.
    """
    import torch.distributed.fsdp

    if torch.distributed.is_initialized():
        pytest.skip("a process group is already initialized in this session")
    _install_comfy_stub(monkeypatch)
    model = _BigRoot()
    weight = _big_weight()
    with torch.no_grad():
        model.blocks[0].lin.weight.copy_(weight)
    path = tmp_path / "m.safetensors"
    _write_safetensors(path, {_BIG_KEY: weight})
    replacement = tmp_path / "replacement.safetensors"
    _write_safetensors(replacement, {_BIG_KEY: _gap_twin(weight)})
    real_header = fsdp_lora.read_safetensors_header

    def header_then_replace(*args, **kwargs):
        out = real_header(*args, **kwargs)
        if replacement.exists():
            replacement.replace(path)               # atomic: a new inode at the same name
        return out

    monkeypatch.setattr(fsdp_lora, "read_safetensors_header", header_then_replace)
    try:
        model = _one_rank_fsdp(tmp_path, model)
        with pytest.raises(UnbakeError, match="changed after its header was read"):
            fsdp_lora.apply_stack(SimpleNamespace(swap_verify=0),
                                  _Active(model, {_BIG_KEY: ["patch"]}), str(path), None)
        assert torch.equal(fsdp_lora.local_shard(model.blocks[0].lin.weight), weight)
    finally:
        torch.distributed.destroy_process_group()


def test_a_checkpoint_rewritten_while_the_bake_reads_it_refuses_after_the_reads(tmp_path, monkeypatch):
    """The same inode, its times moved after the first read: the after-read check catches it.

    The bake reads each patched key whole, key after key, through the bound
    descriptor; a file rewritten in place between two reads mixes old and new
    bytes, so the identity is checked again after the last read and the store
    then drops the model and reloads.
    """
    import os

    import torch.distributed.fsdp

    if torch.distributed.is_initialized():
        pytest.skip("a process group is already initialized in this session")
    _install_comfy_stub(monkeypatch)
    model = _Root()
    pristine = torch.ones(4, 4, dtype=torch.bfloat16)
    with torch.no_grad():
        model.blocks[0].lin.weight.copy_(pristine)
    path = tmp_path / "m.safetensors"
    _write_safetensors(path, {"blocks.0.lin.weight": pristine})
    real_read_full = fsdp_lora.read_full
    inode = os.stat(path).st_ino

    def read_then_touch(fd, ft):
        out = real_read_full(fd, ft)
        st = os.stat(path)
        os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns + 1))   # in place: the same inode
        return out

    monkeypatch.setattr(fsdp_lora, "read_full", read_then_touch)
    try:
        model = _one_rank_fsdp(tmp_path, model)
        with pytest.raises(UnbakeError, match="changed while LoRA bake reads were in progress"):
            fsdp_lora.apply_stack(SimpleNamespace(swap_verify=0),
                                  _Active(model, {"blocks.0.lin.weight": ["patch"]}), str(path), None)
        assert os.stat(path).st_ino == inode
    finally:
        torch.distributed.destroy_process_group()


def _pinned_identity(path):
    import os

    from dgx_monarch.safetensors_header import SafetensorsFileIdentity

    return SafetensorsFileIdentity.from_stat(os.stat(path))


@pytest.mark.parametrize("change", ["another file", "a metadata change"])
def test_the_bake_refuses_a_checkpoint_that_changed_since_the_load_pinned_it(tmp_path, monkeypatch, change):
    """The load pinned the file it built the model from; the bake reads that file or none.

    Another inode at the path, or the same inode after a chmod, no longer
    matches the pin. The refusal says what was seen, and nothing is written.
    """
    import os

    from dgx_monarch.safetensors_header import SafetensorsFileIdentity

    _install_comfy_stub(monkeypatch)
    model = _BigRoot()
    weight = _big_weight()
    with torch.no_grad():
        model.blocks[0].lin.weight.copy_(weight)
    path = tmp_path / "m.safetensors"
    _write_safetensors(path, {_BIG_KEY: weight})
    pinned = _pinned_identity(path)
    if change == "another file":
        expected = SafetensorsFileIdentity(pinned.file_dev, pinned.file_ino + 1, pinned.file_size,
                                           pinned.file_mtime_ns, pinned.file_ctime_ns)
    else:
        expected = pinned
        time.sleep(0.05)    # past a coarse timestamp tick, so the change time moves
        os.chmod(path, (os.stat(path).st_mode & 0o777) ^ 0o100)
    monkeypatch.setattr(fsdp_lora, "replicated_parameter_ids",
                        lambda _model: frozenset({id(model.blocks[0].lin.weight)}))
    with pytest.raises(UnbakeError, match="changed since this model was loaded from it"):
        fsdp_lora.apply_stack(SimpleNamespace(swap_verify=0),
                              _Active(model, {_BIG_KEY: ["patch"]}), str(path), None, expected)
    assert torch.equal(model.blocks[0].lin.weight, weight)
    # The pin of the file as it is now admits the same bake.
    fsdp_lora.apply_stack(SimpleNamespace(swap_verify=0), _Active(model, {_BIG_KEY: ["patch"]}),
                          str(path), None, _pinned_identity(path))
    assert torch.equal(model.blocks[0].lin.weight, weight * 2)


def test_the_fresh_bake_and_the_lazy_swap_hand_the_load_pin_to_the_bake(monkeypatch):
    """Both entries pass the pinned file's identity through to apply_stack."""
    from dgx_monarch.actor import model_store as ms

    seen = []
    monkeypatch.setattr(fsdp_lora, "apply_stack",
                        lambda store, active, base_path, previous, expected=None: (
                            seen.append((base_path, previous, expected))
                            or fsdp_lora.UnbakeRecord(path=base_path, file_size=1, file_mtime_ns=1)))
    monkeypatch.setattr(ms, "resolve_model_path", lambda kind, name: f"/models/{name}")
    pin = SimpleNamespace(file_identity="IDENTITY_OF_THE_PINNED_INODE")
    fsdp_lora.bake_stack(SimpleNamespace(), SimpleNamespace(), "/models/m.safetensors", pin)
    stored = SimpleNamespace(unbake="PREVIOUS", fsdp_checkpoint_pin=pin)
    fsdp_lora.lazy_swap(SimpleNamespace(), stored, SimpleNamespace(), "m.safetensors")
    assert seen == [("/models/m.safetensors", None, "IDENTITY_OF_THE_PINNED_INODE"),
                    ("/models/m.safetensors", "PREVIOUS", "IDENTITY_OF_THE_PINNED_INODE")]


def test_the_bake_drops_the_checkpoint_pages_it_read(tmp_path, monkeypatch):
    """Each patched key is read whole through the page cache; the bake gives those pages back."""
    import os

    import torch.distributed.fsdp

    if torch.distributed.is_initialized():
        pytest.skip("a process group is already initialized in this session")
    _install_comfy_stub(monkeypatch)
    model = _Root()
    pristine = torch.ones(4, 4, dtype=torch.bfloat16)
    with torch.no_grad():
        model.blocks[0].lin.weight.copy_(pristine)
    path = tmp_path / "m.safetensors"
    _write_safetensors(path, {"blocks.0.lin.weight": pristine})
    advised: list[tuple] = []
    real_advise = os.posix_fadvise

    def advise(fd, offset, length, advice):
        advised.append((os.fstat(fd).st_ino, offset, length, advice))
        return real_advise(fd, offset, length, advice)

    monkeypatch.setattr(os, "posix_fadvise", advise)
    try:
        model = _one_rank_fsdp(tmp_path, model)
        fsdp_lora.apply_stack(SimpleNamespace(swap_verify=0),
                              _Active(model, {"blocks.0.lin.weight": ["patch"]}), str(path), None)
        assert (os.stat(path).st_ino, 0, 0, os.POSIX_FADV_DONTNEED) in advised
    finally:
        torch.distributed.destroy_process_group()


def _rename_big(state_dict):
    """A config rename like ComfyUI's: the file's ``lin_file`` is the model's ``lin``."""
    return {key.replace(".lin_file.", ".lin."): value for key, value in state_dict.items()}


def test_two_tensors_that_agree_in_the_sampled_windows_bind_the_renamed_one(tmp_path):
    """A file holds the key under its own name and under the name ComfyUI renames to it.

    The two tensors agree in every sampled window of this rank's rows and
    differ between them. The bake reads the bound tensor whole, so the first
    sampled match bound the wrong one; the rename alone now says which one the
    model holds.
    """
    model = _BigRoot(_rename_big)
    weight = _big_weight()
    with torch.no_grad():
        model.blocks[0].lin.weight.copy_(weight)
    path = tmp_path / "m.safetensors"
    _write_safetensors(path, {_BIG_KEY: _gap_twin(weight), "blocks.0.lin_file.weight": weight})
    replicated = frozenset({id(model.blocks[0].lin.weight)})
    record = fsdp_lora.capture_record(model, [_BIG_KEY], str(path), 0, 1, replicated)
    header = fsdp_lora.read_safetensors_header(str(path))
    assert record.mapped[_BIG_KEY] == header["blocks.0.lin_file.weight"]


def _rank_of_two(process, weight: torch.Tensor, rank: int) -> _BigRoot:
    """A model whose patched weight is rank ``rank``'s shard of two, holding ``weight``'s rows."""
    model = _BigRoot(process)
    param = torch.nn.Parameter(weight.clone(), requires_grad=False)
    param._local_tensor = weight[32 * rank:32 * (rank + 1)].clone()
    model.blocks[0].lin.weight = param
    return model


def test_two_ranks_whose_rows_match_different_names_bind_the_same_tensor(tmp_path):
    """The two tensors differ only in rank 1's rows of 2.

    Rank 0's rows equal both and rank 1's rows equal one. The binding used to
    follow each rank's rows, so rank 0 refused and dropped its model while
    rank 1 baked and went on to wait for it at the first collective. It now
    reads the file alone: ComfyUI's own load function puts the renamed
    tensor under the key, and both ranks bind it.
    """
    weight = _big_weight()
    decoy = weight.clone()
    decoy[40, 7] += 1                                   # a row rank 1 holds
    path = tmp_path / "m.safetensors"
    _write_safetensors(path, {_BIG_KEY: decoy, "blocks.0.lin_file.weight": weight})
    header = fsdp_lora.read_safetensors_header(str(path))
    bound = [fsdp_lora.capture_record(_rank_of_two(_rename_big, weight, rank), [_BIG_KEY],
                                      str(path), rank, 2).mapped[_BIG_KEY] for rank in (0, 1)]
    assert bound == [header["blocks.0.lin_file.weight"]] * 2


@pytest.mark.parametrize("spellings", ["differ", "agree"])
def test_two_spellings_of_a_key_end_alike_on_every_rank_before_any_write(tmp_path, monkeypatch, spellings):
    """With no rename, the file names the key twice; nothing in it says which one ComfyUI loaded.

    Where the two tensors differ (here only in rank 1's rows), every rank
    refuses with the same typed class P refusal before a weight is written.
    Where they agree in every byte, either serves and every rank binds.
    """
    from dgx_monarch.actor import unbake

    _install_comfy_stub(monkeypatch)
    weight = _big_weight()
    other = weight.clone()
    if spellings == "differ":
        other[40, 7] += 1                               # a row rank 1 holds
    path = tmp_path / "m.safetensors"
    _write_safetensors(path, {f"model.{_BIG_KEY}": other, _BIG_KEY: weight})
    writes: list[str] = []
    monkeypatch.setattr(fsdp_lora, "bake_key", lambda _active, key, *_a, **_k: writes.append(key))
    monkeypatch.setattr(fsdp_lora, "replicated_parameter_ids", lambda _model: frozenset())
    outcomes = []
    for rank in (0, 1):
        monkeypatch.setattr(fsdp_lora, "mesh_rank_world", lambda rank=rank: (rank, 2))
        active = _Active(_rank_of_two(None, weight, rank), {_BIG_KEY: ["patch"]})
        try:
            fsdp_lora.apply_stack(SimpleNamespace(swap_verify=0), active, str(path), None)
            outcomes.append("bound")
        except unbake.UnbakeRefused as refused:
            outcomes.append(str(refused))
    if spellings == "differ":
        assert outcomes[0] == outcomes[1] and "[dgxm:P" in outcomes[0]
        assert "does not say which one ComfyUI loaded" in outcomes[0]
        assert writes == []
    else:
        assert outcomes == ["bound", "bound"] and writes == [_BIG_KEY, _BIG_KEY]


def test_a_rank_whose_rows_fail_on_one_key_still_meets_its_peers_refusal_on_the_next(tmp_path):
    """Every key binds from the file before any rank's rows are checked.

    Rank 0's rows of the first key do not match the file; the second key sits
    under two spellings that differ. Checking each key's rows as it bound
    would end rank 0 on "not pristine" at the first key while rank 1 went on
    to the second key's refusal. Both ranks must raise the same refusal.
    """
    from dgx_monarch.actor import unbake

    norm_key = "blocks.0.norm.weight"
    weight = _big_weight()
    norm = torch.linspace(0.5, 1.5, 64).to(torch.bfloat16)
    other = norm.clone()
    other[40] += 1
    path = tmp_path / "m.safetensors"
    _write_safetensors(path, {_BIG_KEY: weight, norm_key: norm, f"model.{norm_key}": other})
    outcomes = []
    for rank in (0, 1):
        model = _rank_of_two(None, weight, rank)
        if rank == 0:
            model.blocks[0].lin.weight._local_tensor.add_(1)   # rank 0's rows left the file
        param = torch.nn.Parameter(norm.clone(), requires_grad=False)
        param._local_tensor = norm[32 * rank:32 * (rank + 1)].clone()
        model.blocks[0].norm = torch.nn.Module()
        model.blocks[0].norm.weight = param
        with pytest.raises(UnbakeError) as raised:
            fsdp_lora.capture_record(model, [_BIG_KEY, norm_key], str(path), rank, 2)
        outcomes.append((type(raised.value), str(raised.value)))
    assert outcomes[0] == outcomes[1]
    assert outcomes[0][0] is unbake.UnbakeRefused and "does not say which one" in outcomes[0][1]


def test_a_quantized_setter_refuses_before_a_leaving_key_is_restored(tmp_path, monkeypatch):
    """Every refusal the stack can meet runs before the first write.

    The setter check ran inside the bake loop, after the keys leaving the stack
    were restored, so a refusal left a half-changed model behind and the store
    had to drop it. Now it refuses first, typed, and the resident keeps the
    stack it had.
    """
    from dgx_monarch.actor import unbake

    _install_comfy_stub(monkeypatch)
    model = _BigRoot()
    weight = _big_weight()
    norm = torch.nn.Parameter(torch.ones(64, dtype=torch.bfloat16), requires_grad=False)
    model.blocks[0].norm = torch.nn.Module()
    model.blocks[0].norm.weight = norm
    with torch.no_grad():
        model.blocks[0].lin.weight.copy_(weight)
    path = tmp_path / "m.safetensors"
    _write_safetensors(path, {_BIG_KEY: weight, "blocks.0.norm.weight": torch.ones(64, dtype=torch.bfloat16)})
    replicated = frozenset({id(model.blocks[0].lin.weight), id(norm)})
    monkeypatch.setattr(fsdp_lora, "replicated_parameter_ids", lambda _model: replicated)
    previous = fsdp_lora.capture_record(model, [_BIG_KEY], str(path), 0, 1, replicated)
    with torch.no_grad():
        model.blocks[0].lin.weight.mul_(2)          # the previous stack's bake
    baked = model.blocks[0].lin.weight.detach().clone()
    stub = sys.modules["comfy.model_patcher"]
    real_get = stub.get_key_weight
    monkeypatch.setattr(stub, "get_key_weight", lambda m, key: (
        (real_get(m, key)[0], lambda *a, **k: None, None) if key == "blocks.0.norm.weight"
        else real_get(m, key)))
    with pytest.raises(UnbakeError, match="LoRA on quantized shards") as raised:
        fsdp_lora.apply_stack(SimpleNamespace(swap_verify=0),
                              _Active(model, {"blocks.0.norm.weight": ["patch"]}), str(path), previous)
    assert isinstance(raised.value, getattr(unbake, "UnbakeRefused", ()))
    assert torch.equal(model.blocks[0].lin.weight, baked)   # the leaving key was not restored


def test_fsdp_load_plan_coordinates_pristine_check_before_any_write_across_all_paths(
        tmp_path, monkeypatch):
    """Two-rank FSDP coordination across swap, reuse, reload, refusal, and commit failure.

    The ranks are two threads; the vote is the real ``fsdp_plan_verdict`` over an
    all-reduce that lets both meet."""
    import threading

    import torch.distributed as dist

    from dgx_monarch.actor import (
        fsdp_load_plan,
        model_store,
        partial_load_guard,
        rank_readiness,
        stock_open,
        store_detect,
        store_load,
        unbake,
    )
    from dgx_monarch.actor.stored_model import StoredModel

    _install_comfy_stub(monkeypatch)
    weight = _big_weight()
    norm_pristine = torch.ones(64, dtype=torch.bfloat16)
    path = tmp_path / "m.safetensors"
    _write_safetensors(path, {_BIG_KEY: weight, "blocks.0.norm.weight": norm_pristine})

    monkeypatch.setattr(model_store, "resolve_model_path", lambda _k, _n: str(path))
    monkeypatch.setattr(model_store, "request_artifact_identity",
                        lambda name, loras: {"unet": name, "loras": list(loras or [])})
    monkeypatch.setattr(store_detect, "validate_fsdp_request_checkpoint",
                        lambda *a, **k: SimpleNamespace(quant_kind="bf16", family="flux"))
    monkeypatch.setattr(store_detect, "fsdp_reuse_matches_proof", lambda *a, **k: True)
    monkeypatch.setattr(stock_open, "match", lambda *a, **k: None)
    monkeypatch.setattr(stock_open, "guard", lambda *a, **k: None)
    monkeypatch.setattr(stock_open, "requires_fresh", lambda *a, **k: False)
    monkeypatch.setattr(stock_open, "swap", lambda *a, **k: None)
    monkeypatch.setattr(stock_open, "revoke", lambda *a, **k: None)
    monkeypatch.setattr(stock_open, "publish", lambda *a, **k: None)
    monkeypatch.setattr(stock_open, "adopted", lambda *a, **k: None)
    monkeypatch.setattr(stock_open, "building", lambda *a, **k: _null_ctx())
    monkeypatch.setattr(fsdp_lora, "mesh_rank_world", lambda: (0, 1))

    comfy_sd = types.ModuleType("comfy.sd")
    monkeypatch.setitem(sys.modules, "comfy.sd", comfy_sd)
    comfy_mm = types.ModuleType("comfy.model_management")
    comfy_mm.unload_all_models = lambda: None
    comfy_mm.soft_empty_cache = lambda: None
    monkeypatch.setitem(sys.modules, "comfy.model_management", comfy_mm)

    class _NullCtx:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    def _null_ctx():
        return _NullCtx()

    def _make_store_and_model(*, corrupt_novel: bool = False, lora_sig=(("old.sft", 1.0),)):
        model = _BigRoot()
        norm = torch.nn.Parameter(norm_pristine.clone(), requires_grad=False)
        model.blocks[0].norm = torch.nn.Module()
        model.blocks[0].norm.weight = norm
        with torch.no_grad():
            model.blocks[0].lin.weight.copy_(weight)
        replicated = frozenset({id(model.blocks[0].lin.weight), id(norm)})
        prev = fsdp_lora.capture_record(model, [_BIG_KEY], str(path), 0, 1, replicated)
        with torch.no_grad():
            model.blocks[0].lin.weight.mul_(2)  # previous stack baked into leaving key
            if corrupt_novel:
                norm.mul_(3)  # locally corrupt novel shard on this rank
        baked_leaving = model.blocks[0].lin.weight.detach().clone()
        base_patcher = SimpleNamespace(
            model=model, _dgxm_fsdp=True, patches={}, backup={}, backup_buffers={},
            cleanup=lambda: None,
        )
        store = model_store.ModelStore()
        store.lora_low_rss = True
        store.swap_verify = 0
        lora_dicts = [{"name": n, "strength": s} for n, s in lora_sig]
        base_key, request_key = store.make_keys("m.safetensors", {}, lora_dicts, "bf16")
        stored = StoredModel(
            request_key=request_key,
            base_key=base_key,
            lora_sig=lora_sig,
            quant_kind="bf16",
            precision_evidence=store_detect.LivePrecisionEvidence(quant_kind="bf16", live_dtype_profile="bf16"),
            family="flux",
            base_patcher=base_patcher,
            active_patcher=base_patcher,
            artifact_identity={"unet": "m.safetensors", "loras": lora_dicts},
            unbake=prev,
        )
        store.current = stored
        return store, model, baked_leaving, replicated

    def _run_two_ranks(fn0, fn1):
        barrier = threading.Barrier(2, timeout=5.0)
        votes: list[int] = []
        lock = threading.Lock()
        round_vals: list[int] = []

        def all_ranks_min(sent, op=None):
            assert op == dist.ReduceOp.MIN
            with lock:
                round_vals.append(int(sent.item()))
                votes.append(int(sent.item()))
            barrier.wait()
            verdict = min(round_vals)
            barrier.wait()
            with lock:
                round_vals.clear()
            barrier.wait()
            sent.fill_(verdict)

        monkeypatch.setattr(partial_load_guard, "_distributed_world", lambda: 2)
        monkeypatch.setattr(dist, "all_reduce", all_ranks_min)
        results: list[object] = [None, None]

        def worker(idx, fn):
            partial_load_guard.begin_render()
            try:
                results[idx] = ("ok", fn(), partial_load_guard.exchanged())
            except BaseException as exc:
                results[idx] = ("err", exc, partial_load_guard.exchanged())

        t0 = threading.Thread(target=worker, args=(0, fn0))
        t1 = threading.Thread(target=worker, args=(1, fn1))
        t0.start()
        t1.start()
        t0.join(timeout=10.0)
        t1.join(timeout=10.0)
        assert not t0.is_alive() and not t1.is_alive()
        return results, votes

    # Case 1: Rank 1 has locally corrupt novel shard during SWAP -> ZERO writes on Rank 0,
    # both drop and enter coordinated fresh_load together.
    s0, m0, baked0, rep0 = _make_store_and_model(corrupt_novel=False)
    s1, m1, _baked1, rep1 = _make_store_and_model(corrupt_novel=True)
    replicated_all = rep0 | rep1
    monkeypatch.setattr(fsdp_lora, "replicated_parameter_ids", lambda _m: replicated_all)

    new_stack = [{"name": "new.sft", "strength": 1.0}]
    for st, mdl in ((s0, m0), (s1, m1)):
        st._build_active = lambda bp, _ls, _mdl=mdl: _Active(_mdl, {"blocks.0.norm.weight": ["patch"]})

    writes: list[tuple[int, str]] = []
    real_bake = fsdp_lora.bake_key

    def track_bake(active, key, *a, **k):
        writes.append((0 if active.model is m0 else 1, key))
        return real_bake(active, key, *a, **k)

    monkeypatch.setattr(fsdp_lora, "bake_key", track_bake)
    reloads: list[int] = []
    leaving_before_reload: list[bool] = []

    def fake_fresh_load(store, *a, **k):
        idx = 0 if store is s0 else 1
        reloads.append(idx)
        if idx == 0:
            leaving_before_reload.append(bool(torch.equal(m0.blocks[0].lin.weight, baked0)))
        return SimpleNamespace(reloaded=idx), "load"

    monkeypatch.setattr(store_load, "fresh_load", fake_fresh_load)
    monkeypatch.setattr(s0, "_drop", lambda slot, **k: setattr(s0, "current", None))
    monkeypatch.setattr(s1, "_drop", lambda slot, **k: setattr(s1, "current", None))

    res1, votes1 = _run_two_ranks(
        lambda: s0.ensure("m.safetensors", {}, new_stack, fsdp_launch=True),
        lambda: s1.ensure("m.safetensors", {}, new_stack, fsdp_launch=True),
    )
    assert sorted(votes1) == [fsdp_load_plan.PLAN_RELOAD, fsdp_load_plan.PLAN_SWAP]
    assert writes == []  # ZERO bake writes on Rank 0 or Rank 1
    assert leaving_before_reload == [True]  # Rank 0 leaving key was NOT restored before reload
    assert sorted(reloads) == [0, 1]
    assert res1[0][0] == "ok" and res1[1][0] == "ok"
    assert res1[0][2] is False and res1[1][2] is False  # exchanged stays False for post-load voting

    # Case 2: Divergent paths (Rank 0 REUSE, Rank 1 RELOAD) -> both reload cleanly in lockstep.
    s0_r, _m0_r, _, _ = _make_store_and_model(lora_sig=(("same.sft", 1.0),))
    s1_r = model_store.ModelStore()
    s1_r.lora_low_rss = True
    reloads.clear()
    monkeypatch.setattr(store_load, "fresh_load", lambda st, *a, **k: (
        reloads.append(0 if st is s0_r else 1), (SimpleNamespace(), "load"))[1])
    same_stack = [{"name": "same.sft", "strength": 1.0}]
    res2, votes2 = _run_two_ranks(
        lambda: s0_r.ensure("m.safetensors", {}, same_stack, fsdp_launch=True),
        lambda: s1_r.ensure("m.safetensors", {}, same_stack, fsdp_launch=True),
    )
    assert sorted(votes2) == [fsdp_load_plan.PLAN_RELOAD, fsdp_load_plan.PLAN_REUSE]
    assert sorted(reloads) == [0, 1]
    assert res2[0][0] == "ok" and res2[1][0] == "ok"

    # Case 3: Rank 1 refuses non-recoverably (UnbakeRefused) while Rank 0 enters SWAP ->
    # ZERO writes, ZERO drops on both ranks, PeerLoadFailureError on Rank 0, exchanged==True on both.
    s0_f, m0_f, baked0_f, rep0_f = _make_store_and_model()
    s1_f, _m1_f, _, rep1_f = _make_store_and_model()
    monkeypatch.setattr(fsdp_lora, "replicated_parameter_ids", lambda _m: rep0_f | rep1_f)
    s0_f._build_active = lambda bp, _ls: _Active(m0_f, {"blocks.0.norm.weight": ["patch"]})

    def refuse_rank1(_bp, _ls):
        raise unbake.UnbakeRefused("quantized setter refused on rank 1")

    s1_f._build_active = refuse_rank1
    drops_f: list[int] = []
    monkeypatch.setattr(s0_f, "_drop", lambda *a, **k: drops_f.append(0))
    monkeypatch.setattr(s1_f, "_drop", lambda *a, **k: drops_f.append(1))
    writes.clear()
    res3, votes3 = _run_two_ranks(
        lambda: s0_f.ensure("m.safetensors", {}, new_stack, fsdp_launch=True),
        lambda: s1_f.ensure("m.safetensors", {}, new_stack, fsdp_launch=True),
    )
    assert sorted(votes3) == [fsdp_load_plan.PLAN_REFUSE, fsdp_load_plan.PLAN_SWAP]
    assert writes == [] and drops_f == []
    assert torch.equal(m0_f.blocks[0].lin.weight, baked0_f)
    assert res3[0][0] == "err" and isinstance(res3[0][1], rank_readiness.PeerLoadFailureError)
    assert res3[1][0] == "err" and isinstance(res3[1][1], unbake.UnbakeRefused)
    assert res3[0][2] is True and res3[1][2] is True  # terminal vote already marked exchanged

    # Case 4: Coordinated reload fails on Rank 1 -> no partial reuse, exchanged==False so sample_fleet votes.
    s0_e, _, _, _ = _make_store_and_model(lora_sig=(("same.sft", 1.0),))
    s1_e = model_store.ModelStore()
    s1_e.lora_low_rss = True

    def fail_reload_rank1(st, *a, **k):
        if st is s1_e:
            st.current = None
            raise RuntimeError("reload failed on rank 1")
        return SimpleNamespace(), "load"

    monkeypatch.setattr(store_load, "fresh_load", fail_reload_rank1)
    res4, _ = _run_two_ranks(
        lambda: s0_e.ensure("m.safetensors", {}, same_stack, fsdp_launch=True),
        lambda: s1_e.ensure("m.safetensors", {}, same_stack, fsdp_launch=True),
    )
    assert res4[0][0] == "ok" and res4[0][2] is False
    assert res4[1][0] == "err" and "reload failed" in str(res4[1][1]) and res4[1][2] is False
    assert s1_e.current is None  # no partial model reuse

    # Case 5: Post-vote commit failure on Rank 1 after BOTH voted PLAN_SWAP -> Rank 1 drops slot
    # and raises (no solo fresh_load), leaving exchanged==False for sample_fleet to release Rank 0.
    s0_c, m0_c, _, rep0_c = _make_store_and_model()
    s1_c, m1_c, _, rep1_c = _make_store_and_model()
    monkeypatch.setattr(fsdp_lora, "replicated_parameter_ids", lambda _m: rep0_c | rep1_c)
    s0_c._build_active = lambda bp, _ls: _Active(m0_c, {"blocks.0.norm.weight": ["patch"]})
    s1_c._build_active = lambda bp, _ls: _Active(m1_c, {"blocks.0.norm.weight": ["patch"]})
    monkeypatch.setattr(s0_c, "_drop", lambda *a, **k: setattr(s0_c, "current", None))
    monkeypatch.setattr(s1_c, "_drop", lambda *a, **k: setattr(s1_c, "current", None))
    solo_reload: list[int] = []
    monkeypatch.setattr(store_load, "fresh_load", lambda st, *a, **k: solo_reload.append(1))

    def fail_bake_rank1(active, key, *a, **k):
        if active.model is m1_c:
            raise UnbakeError("commit failed on rank 1")
        return real_bake(active, key, *a, **k)

    monkeypatch.setattr(fsdp_lora, "bake_key", fail_bake_rank1)
    res5, votes5 = _run_two_ranks(
        lambda: s0_c.ensure("m.safetensors", {}, new_stack, fsdp_launch=True),
        lambda: s1_c.ensure("m.safetensors", {}, new_stack, fsdp_launch=True),
    )
    assert votes5 == [fsdp_load_plan.PLAN_SWAP, fsdp_load_plan.PLAN_SWAP]
    assert solo_reload == []  # Rank 1 MUST NOT enter solo fresh_load after swap vote committed
    assert res5[0][0] == "ok" and res5[0][2] is False
    assert res5[1][0] == "err" and isinstance(res5[1][1], UnbakeError) and res5[1][2] is False
    assert s1_c.current is None  # slot dropped cleanly, no partial model reuse


def test_a_load_plan_one_rank_refuses_leaves_no_rank_to_vote_alone(monkeypatch):
    """The refusing rank marked itself before the vote; the healthy one learns of the
    refusal from the answer. Were it left unmarked, ``sample_fleet`` would have it cast
    a vote its peer never joins."""
    import threading

    import torch.distributed as dist

    from dgx_monarch.actor import fsdp_load_plan, partial_load_guard, sample_fleet, sample_protocol

    barrier, sent_values, alone = threading.Barrier(2, timeout=10.0), {}, []

    def all_ranks_min(sent, op=None):
        assert op == dist.ReduceOp.MIN
        sent_values[threading.current_thread().name] = int(sent.item())
        barrier.wait()
        sent.fill_(min(sent_values.values()))

    def load(worker, *_args, **_kwargs):
        plan = fsdp_load_plan.PLAN_REFUSE if worker.rank else fsdp_load_plan.PLAN_RELOAD
        verdict = partial_load_guard.fsdp_plan_verdict(plan)
        raise RuntimeError(f"rank {worker.rank} read {verdict}")

    monkeypatch.setattr(partial_load_guard, "_distributed_world", lambda: 2)
    monkeypatch.setattr(dist, "all_reduce", all_ranks_min)
    monkeypatch.setattr(partial_load_guard, "vote_prepare_failed", lambda _agreeing: alone.append(
        threading.current_thread().name))
    monkeypatch.setattr(sample_fleet, "tell_driver", lambda *_a, **_k: None)
    monkeypatch.setattr(sample_protocol, "run_sample", load)
    errors: dict[int, str] = {}

    def rank_body(rank):
        worker = SimpleNamespace(rank=rank, world=2, topology={"fsdp": True})
        try:
            sample_fleet.run_sample_in_fleet(worker, {}, None, None)
        except RuntimeError as exc:
            errors[rank] = str(exc)

    threads = [threading.Thread(target=rank_body, args=(rank,), name=f"rank{rank}") for rank in (0, 1)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=20.0)
    assert sent_values == {"rank0": fsdp_load_plan.PLAN_RELOAD, "rank1": fsdp_load_plan.PLAN_REFUSE}
    assert errors == {rank: f"rank {rank} read {fsdp_load_plan.PLAN_REFUSE}" for rank in (0, 1)}
    assert alone == []


def test_fsdp_plan_collective_transport_failure_propagates_without_solo_reload(monkeypatch, tmp_path):
    """A failing all_reduce in real fsdp_plan_verdict propagates and never falls back to fresh_load."""
    import torch.distributed as dist
    from safetensors.torch import save_file

    from dgx_monarch.actor import (
        fsdp_load_plan,
        fsdp_lora,
        model_store,
        partial_load_guard,
        stock_open,
        store_detect,
        store_load,
    )
    from dgx_monarch.actor.model_store import StoredModel

    class _Block(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.lin = torch.nn.Linear(4, 4, bias=False)

    class _Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.blocks = torch.nn.ModuleList([_Block()])

    class _Active:
        def __init__(self, m, patches):
            self.model = m
            self.patches = patches

        def get_key_weight(self, key):
            return self.model.blocks[0].lin.weight

    class _NullCtx:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    model = _Model()
    orig = model.blocks[0].lin.weight.detach().clone()
    ckpt = tmp_path / "m.safetensors"
    save_file({"blocks.0.lin.weight": orig}, str(ckpt))
    replicated = frozenset({id(model.blocks[0].lin.weight)})
    record = fsdp_lora.capture_record(model, ["blocks.0.lin.weight"], str(ckpt), 0, 1, replicated)
    store = model_store.ModelStore()
    store.lora_low_rss = True
    store.swap_verify = 0
    base_patcher = SimpleNamespace(
        model=model,
        patches={},
        backup={},
        backup_buffers={},
        cleanup=lambda: None,
        _dgxm_fsdp=True,
        _dgxm_fsdp_ready=True,
    )
    old_loras = [{"name": "old.sft", "strength": 1.0}]
    base_key, req_key = store.make_keys("m.safetensors", {}, old_loras, "bf16")
    store.current = StoredModel(
        request_key=req_key,
        base_key=base_key,
        lora_sig=(("old.sft", 1.0),),
        quant_kind="bf16",
        precision_evidence=store_detect.LivePrecisionEvidence(quant_kind="bf16", live_dtype_profile="bf16"),
        family="flux",
        base_patcher=base_patcher,
        active_patcher=base_patcher,
        artifact_identity={"unet": "m.safetensors", "loras": old_loras},
        unbake=record,
    )
    monkeypatch.setattr(model_store, "resolve_model_path", lambda _k, _n: str(ckpt))
    monkeypatch.setattr(model_store, "request_artifact_identity", lambda u, ls: {"unet": u, "loras": ls})
    monkeypatch.setattr(store_detect, "validate_fsdp_request_checkpoint",
                        lambda *a, **k: SimpleNamespace(quant_kind="bf16", family="flux"))
    monkeypatch.setattr(store_detect, "fsdp_reuse_matches_proof", lambda *a, **k: True)
    monkeypatch.setattr(stock_open, "match", lambda *a, **k: None)
    monkeypatch.setattr(stock_open, "guard", lambda *a, **k: None)
    monkeypatch.setattr(stock_open, "requires_fresh", lambda *a, **k: False)
    monkeypatch.setattr(stock_open, "swap", lambda *a, **k: None)
    monkeypatch.setattr(stock_open, "revoke", lambda *a, **k: None)
    monkeypatch.setattr(stock_open, "publish", lambda *a, **k: None)
    monkeypatch.setattr(stock_open, "adopted", lambda *a, **k: None)
    monkeypatch.setattr(stock_open, "building", lambda *a, **k: _NullCtx())
    monkeypatch.setattr(fsdp_lora, "mesh_rank_world", lambda: (0, 1))
    monkeypatch.setattr(fsdp_lora, "replicated_parameter_ids", lambda _m: replicated)
    _install_comfy_stub(monkeypatch)
    comfy_sd = types.ModuleType("comfy.sd")
    comfy_mm = types.ModuleType("comfy.model_management")
    comfy_mm.unload_all_models = lambda: None
    comfy_mm.soft_empty_cache = lambda: None
    monkeypatch.setitem(sys.modules, "comfy.sd", comfy_sd)
    monkeypatch.setitem(sys.modules, "comfy.model_management", comfy_mm)
    store._build_active = lambda bp, _ls: _Active(model, {"blocks.0.lin.weight": ["patch"]})

    writes: list[str] = []
    reloads: list[str] = []
    monkeypatch.setattr(fsdp_lora, "bake_key", lambda _a, k, *a, **kw: writes.append(k))
    monkeypatch.setattr(store_load, "fresh_load", lambda *a, **kw: reloads.append("reload"))
    monkeypatch.setattr(store, "_drop", lambda *a, **kw: setattr(store, "current", None))

    # Drive REAL partial_load_guard.fsdp_plan_verdict, failing ONLY torch.distributed.all_reduce.
    monkeypatch.setattr(dist, "is_available", lambda: True)
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_world_size", lambda: 2)
    reduce_calls: list[int] = []

    def boom_all_reduce(tensor, op=None):
        reduce_calls.append(int(tensor.item()))
        raise RuntimeError("NCCL communicator broken")

    monkeypatch.setattr(dist, "all_reduce", boom_all_reduce)
    partial_load_guard.begin_render()

    with pytest.raises(RuntimeError, match="NCCL communicator broken"):
        store.ensure("m.safetensors", {}, [{"name": "new.sft", "strength": 1.0}], fsdp_launch=True)

    assert reduce_calls == [fsdp_load_plan.PLAN_SWAP]
    assert writes == []
    assert reloads == []

    # Direct coordinator invariant: a failed vote always re-raises instead of returning local_plan.
    coord = fsdp_load_plan.FsdpLoadCoordinator(True)
    with pytest.raises(RuntimeError, match="NCCL communicator broken"):
        coord.vote(fsdp_load_plan.PLAN_SWAP)
    assert coord.failed is True and coord.must_propagate() is True
    with pytest.raises(RuntimeError, match="NCCL communicator broken"):
        coord.require_proceed(fsdp_load_plan.PLAN_RELOAD)


def test_shared_scale_plan_and_wrapper_align_on_bypassed_modules_and_static_input_scale():
    """Fully bypassed wrapped modules report zero live reductions and static input_scale skips reduction."""
    from dgx_monarch.adapters import quant_activation_scale, quant_scale_plan

    class _FakeLinear(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.seen_scales: list[object] = []

        def forward(self, x):
            self.seen_scales.append(getattr(self, "input_scale", None))
            return x

    class _Net(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.proj_a = _FakeLinear()
            self.proj_b = _FakeLinear()

    net = _Net()
    reduced: list[float] = []
    plan = quant_activation_scale.SharedScalePlan((("sp", lambda t: (reduced.append(float(t.item())), t)[1]),))
    quant_activation_scale._wrap(net.proj_a, "proj_a", plan, 1.0, False)
    quant_activation_scale._wrap(net.proj_b, "proj_b", plan, 1.0, False)
    setattr(net, quant_activation_scale.COVERAGE_ATTR, quant_activation_scale.ScaleCoverage(
        family="flux", reducers=("sp",), wrapped=2, declined=0, shard_dependent=2, enabled=True))

    patcher = SimpleNamespace(model=SimpleNamespace(diffusion_model=net))
    active_plan = quant_scale_plan.wrapped_plan(patcher)
    assert active_plan.wrapped == 2

    # Bypass EVERY wrapped module (one via _full_precision_mm, one via a static input_scale).
    net.proj_a._full_precision_mm = True
    static_scale = torch.tensor(3.5)
    net.proj_b.input_scale = static_scale

    bypassed_plan = quant_scale_plan.wrapped_plan(patcher)
    assert bypassed_plan.wrapped == 0
    assert bypassed_plan.entries == ()
    assert bypassed_plan.digest != active_plan.digest

    # Execution aligns with the plan: static input_scale skips reduction and survives forward intact.
    x = torch.ones(2, 4)
    net.proj_b(x)
    assert reduced == []
    assert net.proj_b.input_scale is static_scale
    assert net.proj_b.seen_scales == [static_scale]

    # Fallback to coverage still works when named_modules is unavailable.
    stub_dm = SimpleNamespace()
    setattr(stub_dm, quant_activation_scale.COVERAGE_ATTR, quant_activation_scale.ScaleCoverage(
        family="flux", reducers=("sp",), wrapped=2, declined=0, shard_dependent=2, enabled=True))
    fallback = quant_scale_plan.wrapped_plan(SimpleNamespace(model=SimpleNamespace(diffusion_model=stub_dm)))
    assert fallback.wrapped == 2


def test_gate_cycles_vote_fsdp_failure_before_unentered_ensure_and_never_double_vote(monkeypatch, tmp_path):
    """FSDP preflight and gate-cycle failures coordinate across ranks through real collectives."""
    import threading

    import torch.distributed as dist

    from dgx_monarch.actor import (
        dual_bake_use,
        fsdp_load_plan,
        fsdp_lora,
        gate_cycle,
        gate_fsdp_cycle,
        model_store,
        rank_readiness,
        sampling,
        stock_open,
        store_detect,
        store_fsdp,
        store_load,
    )
    from dgx_monarch.mesh_safety import ArtifactBindingError

    expected = {"id": "snap"}
    resident = SimpleNamespace(
        artifact_identity={"id": "snap"},
        family="flux",
        slab=None,
        base_key=None,
        request_key=None,
        lora_sig=(),
        unbake=None,
        base_baked=False,
        slab_auto_retry=False,
        base_patcher=SimpleNamespace(_dgxm_fsdp=True, _dgxm_fsdp_ready=True),
        quant_kind="bf16",
        precision_evidence=store_detect.LivePrecisionEvidence(quant_kind="bf16", live_dtype_profile="bf16"),
    )

    def _run_two_rank_votes(fn0, fn1):
        barrier = threading.Barrier(2, timeout=5.0)
        lock = threading.Lock()
        round_vals: list[int] = []
        rounds: list[tuple[int, ...]] = []
        collective_errors: list[BaseException] = []

        # Patch only torch.distributed primitives so real partial_load_guard.fsdp_plan_verdict runs.
        def fake_all_reduce(tensor, op=None):
            try:
                value = int(tensor.item())
                with lock:
                    round_vals.append(value)
                barrier.wait()
                with lock:
                    snapshot = tuple(sorted(round_vals))
                    verdict = min(round_vals)
                barrier.wait()
                with lock:
                    if round_vals:
                        rounds.append(snapshot)
                        round_vals.clear()
                barrier.wait()
                tensor.fill_(verdict)
            except BaseException as exc:
                with lock:
                    collective_errors.append(exc)
                raise

        monkeypatch.setattr(dist, "is_available", lambda: True)
        monkeypatch.setattr(dist, "is_initialized", lambda: True)
        monkeypatch.setattr(dist, "get_world_size", lambda: 2)
        monkeypatch.setattr(dist, "get_backend", lambda: "gloo")
        monkeypatch.setattr(dist, "all_reduce", fake_all_reduce)
        outcomes: list[tuple[str, object]] = [("", None), ("", None)]

        def run_one(idx, fn):
            try:
                outcomes[idx] = ("ok", fn())
            except BaseException as exc:
                outcomes[idx] = ("err", exc)

        t0 = threading.Thread(target=run_one, args=(0, fn0))
        t1 = threading.Thread(target=run_one, args=(1, fn1))
        t0.start()
        t1.start()
        t0.join(timeout=10.0)
        t1.join(timeout=10.0)
        assert not t0.is_alive() and not t1.is_alive(), "peer rank hung waiting for an unmatched FSDP vote"
        assert collective_errors == [], f"unexpected collective error: {collective_errors!r}"
        for kind, exc in outcomes:
            if kind == "err":
                notes = getattr(exc, "__notes__", ())
                assert not any("FSDP load plan failure vote failed" in n for n in notes), notes
        return outcomes, rounds

    _install_comfy_stub(monkeypatch)
    monkeypatch.setitem(sys.modules, "comfy.sd", types.ModuleType("comfy.sd"))
    monkeypatch.setattr(store_fsdp, "active", lambda _w: True)
    monkeypatch.setattr(dual_bake_use, "require_load", lambda *a, **k: None)
    monkeypatch.setattr(store_fsdp, "_assert_comfy_managed_supported", lambda *a, **k: None)
    monkeypatch.setattr(model_store, "request_artifact_identity", lambda _u, _l: expected)
    monkeypatch.setattr(model_store, "resolve_model_path", lambda _k, n: str(tmp_path / n))
    monkeypatch.setattr(store_detect, "validate_fsdp_request_checkpoint",
                        lambda *a, **k: SimpleNamespace(quant_kind="bf16", family="flux"))
    monkeypatch.setattr(store_detect, "fsdp_reuse_matches_proof", lambda *a, **k: False)
    monkeypatch.setattr(stock_open, "match", lambda *a, **k: None)
    monkeypatch.setattr(stock_open, "guard", lambda *a, **k: None)
    monkeypatch.setattr(stock_open, "requires_fresh", lambda *a, **k: False)
    monkeypatch.setattr(stock_open, "revoke", lambda *a, **k: None)
    monkeypatch.setattr(stock_open, "publish", lambda *a, **k: None)
    monkeypatch.setattr(stock_open, "adopted", lambda *a, **k: None)

    # 1. Two-rank store_fsdp.ensure preflight failure using REAL ModelStore.ensure on healthy Rank 0
    # while Rank 1 fails _assert_artifact_runnable before ModelStore.ensure -> Rank 0 exits cleanly.
    def _preflight_rank1(args, _kwargs):
        if args and args[0] == "bad-on-rank1.safetensors":
            raise UnsupportedModelError("rank 1 header unreadable")

    monkeypatch.setattr(store_fsdp, "_assert_artifact_runnable", _preflight_rank1)

    def _make_real_store():
        st = model_store.ModelStore()
        st.lora_low_rss = True
        return st

    w0 = SimpleNamespace(
        _setup_key=object(), rank=0, world=2, _setup_generation=1,
        topology={"fsdp": True}, _inject_for_topology=object(), store=_make_real_store(),
    )
    w1 = SimpleNamespace(
        _setup_key=object(), rank=1, world=2, _setup_generation=1,
        topology={"fsdp": True}, _inject_for_topology=object(), store=_make_real_store(),
    )
    outcomes, rounds = _run_two_rank_votes(
        lambda: store_fsdp.ensure(w0, "good.safetensors", None, None, slot="cond"),
        lambda: store_fsdp.ensure(w1, "bad-on-rank1.safetensors", None, None, slot="cond"),
    )
    assert rounds == [(fsdp_load_plan.PLAN_REFUSE, fsdp_load_plan.PLAN_RELOAD)]
    assert outcomes[0][0] == "err" and isinstance(outcomes[0][1], rank_readiness.PeerLoadFailureError)
    assert outcomes[1][0] == "err" and isinstance(outcomes[1][1], UnsupportedModelError)

    # 2 & 3. Two-rank gate_cycle through REAL ModelStore.ensure and REAL fsdp_lora.bake_stack:
    # Both ranks pass load and nudge votes, then Rank 1 fails or cancels inside real fsdp_lora.bake_stack
    # during nudge -> Rank 1 emits PLAN_REFUSE or PLAN_CANCELLED for `back`, releasing Rank 0 accurately.
    monkeypatch.setattr(store_fsdp, "_assert_artifact_runnable", lambda *a, **k: None)

    def _run_real_gate_cycle_nudge_fault(nudge_error: BaseException):
        s0, s1 = _make_real_store(), _make_real_store()
        nudge_calls = {id(s0): 0, id(s1): 0}

        def fake_apply_stack(st, active, base_path, previous, pinned=None, **_kw):
            if st is s1 and nudge_calls[id(st)] == 2:
                raise nudge_error
            return None

        def fake_fresh_load(st, slot, unet_name, options, lora_stack, *_a, **_kw):
            nudge_calls[id(st)] += 1
            active = SimpleNamespace(model=object(), patches={})
            if st.lora_low_rss and lora_stack:
                fsdp_lora.bake_stack(st, active, str(tmp_path / unet_name), None)
            st.current = resident
            return active, "load"

        monkeypatch.setattr(fsdp_lora, "apply_stack", fake_apply_stack)
        monkeypatch.setattr(store_load, "fresh_load", fake_fresh_load)
        gc0 = SimpleNamespace(
            _setup_key=object(), rank=0, world=2, _setup_generation=1,
            topology={"fsdp": True}, _inject_for_topology=object(), store=s0,
        )
        gc1 = SimpleNamespace(
            _setup_key=object(), rank=1, world=2, _setup_generation=1,
            topology={"fsdp": True}, _inject_for_topology=object(), store=s1,
        )
        return _run_two_rank_votes(
            lambda: gate_cycle.run(gc0, "m.safetensors", None, [{"name": "a.sft", "strength": 1.0}], expected),
            lambda: gate_cycle.run(gc1, "m.safetensors", None, [{"name": "a.sft", "strength": 1.0}], expected),
        )

    outcomes, rounds = _run_real_gate_cycle_nudge_fault(RuntimeError("post-vote bake failed on nudge"))
    assert rounds == [
        (fsdp_load_plan.PLAN_RELOAD, fsdp_load_plan.PLAN_RELOAD),
        (fsdp_load_plan.PLAN_RELOAD, fsdp_load_plan.PLAN_RELOAD),
        (fsdp_load_plan.PLAN_REFUSE, fsdp_load_plan.PLAN_RELOAD),
    ]
    assert outcomes[0][0] == "err" and isinstance(outcomes[0][1], rank_readiness.PeerLoadFailureError)
    assert outcomes[1][0] == "err" and isinstance(outcomes[1][1], fsdp_lora.UnbakeError)

    outcomes, rounds = _run_real_gate_cycle_nudge_fault(sampling.RenderCancelledError("cancelled in fresh bake"))
    assert rounds == [
        (fsdp_load_plan.PLAN_RELOAD, fsdp_load_plan.PLAN_RELOAD),
        (fsdp_load_plan.PLAN_RELOAD, fsdp_load_plan.PLAN_RELOAD),
        (fsdp_load_plan.PLAN_CANCELLED, fsdp_load_plan.PLAN_RELOAD),
    ]
    assert outcomes[0][0] == "err" and isinstance(outcomes[0][1], sampling.RenderCancelledError)
    assert outcomes[1][0] == "err" and isinstance(outcomes[1][1], sampling.RenderCancelledError)

    # 4. Two-rank gate_fsdp_cycle through REAL ModelStore.ensure on healthy Rank 0 while Rank 1
    # fails inside store_fsdp.ensure preflight -> Rank 0 exits cleanly on PeerLoadFailureError.
    monkeypatch.setattr(store_fsdp, "_assert_artifact_runnable", _preflight_rank1)
    gf0_store, gf1_store = _make_real_store(), _make_real_store()
    monkeypatch.setattr(gf0_store, "unload_all", lambda: None)
    monkeypatch.setattr(gf1_store, "unload_all", lambda: None)
    gf0 = SimpleNamespace(
        _setup_key=object(), rank=0, world=2, _setup_generation=1,
        topology={"fsdp": True}, _inject_for_topology=object(), store=gf0_store,
    )
    gf1 = SimpleNamespace(
        _setup_key=object(), rank=1, world=2, _setup_generation=1,
        topology={"fsdp": True}, _inject_for_topology=object(), store=gf1_store,
    )
    outcomes, rounds = _run_two_rank_votes(
        lambda: gate_fsdp_cycle.run(gf0, "good.safetensors", None, None, expected),
        lambda: gate_fsdp_cycle.run(gf1, "bad-on-rank1.safetensors", None, None, expected),
    )
    assert rounds == [(fsdp_load_plan.PLAN_REFUSE, fsdp_load_plan.PLAN_RELOAD)]
    assert outcomes[0][0] == "err" and isinstance(outcomes[0][1], rank_readiness.PeerLoadFailureError)
    assert outcomes[1][0] == "err" and isinstance(outcomes[1][1], UnsupportedModelError)

    # 5. Single-rank accounting through REAL ModelStore.ensure and REAL fsdp_plan_verdict
    # (no double votes, no votes past back).
    monkeypatch.setattr(store_fsdp, "_assert_artifact_runnable", lambda *a, **k: None)
    votes: list[int] = []

    def _record_all_reduce(tensor, op=None):
        votes.append(int(tensor.item()))

    monkeypatch.setattr(dist, "is_available", lambda: True)
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_world_size", lambda: 2)
    monkeypatch.setattr(dist, "get_backend", lambda: "gloo")
    monkeypatch.setattr(dist, "all_reduce", _record_all_reduce)

    # gate_cycle: post-vote failure on terminal `back` votes nothing past `back`.
    s_back = _make_real_store()
    back_calls = [0]

    def _fail_back(st, slot, unet_name, options, lora_stack, *_a, **_kw):
        back_calls[0] += 1
        if back_calls[0] == 3:
            raise RuntimeError("post-vote bake failed on step 3")
        st.current = resident
        return SimpleNamespace(), "load"

    monkeypatch.setattr(store_load, "fresh_load", _fail_back)
    gc_back = SimpleNamespace(
        _setup_key=object(), rank=0, world=2, _setup_generation=1,
        topology={"fsdp": True}, _inject_for_topology=object(), store=s_back,
    )
    with pytest.raises(RuntimeError, match="post-vote bake failed on step 3"):
        gate_cycle.run(gc_back, "m.safetensors", None, [{"name": "a.sft", "strength": 1.0}], expected)
    assert votes == [fsdp_load_plan.PLAN_RELOAD, fsdp_load_plan.PLAN_RELOAD, fsdp_load_plan.PLAN_RELOAD]

    # gate_fsdp_cycle: initial assert_current, baseline read, unload_all, post-unload assert_current,
    # and cancellation all vote exactly once; post-vote inside-ensure and post-ensure drift emit no extra vote.
    votes.clear()
    monkeypatch.setattr(model_store, "request_artifact_identity", lambda _u, _l: {"id": "changed"})
    with pytest.raises(ArtifactBindingError):
        gate_fsdp_cycle.run(gf0, "m.safetensors", None, None, expected)
    assert votes == [fsdp_load_plan.PLAN_REFUSE]

    votes.clear()
    monkeypatch.setattr(model_store, "request_artifact_identity", lambda _u, _l: expected)

    class _ExplodingBaselineStore:
        @property
        def current(self):
            raise RuntimeError("baseline read failed")

        def unload_all(self):
            return None

    gf_base = SimpleNamespace(
        _setup_key=object(), rank=0, world=2, _setup_generation=1,
        topology={"fsdp": True}, _inject_for_topology=object(), store=_ExplodingBaselineStore(),
    )
    with pytest.raises(RuntimeError, match="baseline read failed"):
        gate_fsdp_cycle.run(gf_base, "m.safetensors", None, None, expected)
    assert votes == [fsdp_load_plan.PLAN_REFUSE]

    votes.clear()
    gf_unload = SimpleNamespace(
        _setup_key=object(), rank=0, world=2, _setup_generation=1,
        topology={"fsdp": True}, _inject_for_topology=object(),
        store=SimpleNamespace(current=None, unload_all=lambda: (_ for _ in ()).throw(
            sampling.RenderCancelledError("cancelled during unload"))),
    )
    with pytest.raises(sampling.RenderCancelledError):
        gate_fsdp_cycle.run(gf_unload, "m.safetensors", None, None, expected)
    assert votes == [fsdp_load_plan.PLAN_CANCELLED]

    votes.clear()
    calls_id = [0]

    def drift_after_unload(_u, _l):
        calls_id[0] += 1
        return expected if calls_id[0] == 1 else {"id": "drifted-after-unload"}

    monkeypatch.setattr(model_store, "request_artifact_identity", drift_after_unload)
    gf_post_u = SimpleNamespace(
        _setup_key=object(), rank=0, world=2, _setup_generation=1,
        topology={"fsdp": True}, _inject_for_topology=object(),
        store=SimpleNamespace(current=None, unload_all=lambda: None),
    )
    with pytest.raises(ArtifactBindingError):
        gate_fsdp_cycle.run(gf_post_u, "m.safetensors", None, None, expected)
    assert votes == [fsdp_load_plan.PLAN_REFUSE]

    votes.clear()
    monkeypatch.setattr(model_store, "request_artifact_identity", lambda _u, _l: expected)
    s_inside = _make_real_store()
    monkeypatch.setattr(s_inside, "unload_all", lambda: None)
    monkeypatch.setattr(
        store_load, "fresh_load",
        lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("post-vote bake failed on step 1")),
    )
    gf_inside_post = SimpleNamespace(
        _setup_key=object(), rank=0, world=2, _setup_generation=1,
        topology={"fsdp": True}, _inject_for_topology=object(), store=s_inside,
    )
    with pytest.raises(RuntimeError, match="post-vote bake failed on step 1"):
        gate_fsdp_cycle.run(gf_inside_post, "m.safetensors", None, None, expected)
    assert votes == [fsdp_load_plan.PLAN_RELOAD]  # voted once inside ensure, no extra vote after

    votes.clear()
    s_drift = _make_real_store()
    monkeypatch.setattr(s_drift, "unload_all", lambda: None)

    def _fresh_leaves_none(st, *_a, **_kw):
        st.current = None
        return SimpleNamespace(), "load"

    monkeypatch.setattr(store_load, "fresh_load", _fresh_leaves_none)
    gf_drift = SimpleNamespace(
        _setup_key=object(), rank=0, world=2, _setup_generation=1,
        topology={"fsdp": True}, _inject_for_topology=object(),
        store=s_drift,
    )
    with pytest.raises(ArtifactBindingError, match="resident FSDP model identity changed"):
        gate_fsdp_cycle.run(gf_drift, "m.safetensors", None, None, expected)
    assert votes == [fsdp_load_plan.PLAN_RELOAD]  # voted once inside ensure, no extra vote on post-ensure drift


def test_fsdp_coordinator_vote_failure_preserves_transport_evidence(monkeypatch):
    """Failure-vote transport errors attach evidence, never retry, and propagate interrupts."""
    import torch.distributed as dist

    from dgx_monarch.actor import fsdp_load_plan

    monkeypatch.setattr(dist, "is_available", lambda: True)
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_world_size", lambda: 2)
    monkeypatch.setattr(dist, "get_backend", lambda: "gloo")

    # 1. Transport Exception on preflight failure vote preserves original error + transport note and blocks retry.
    reduce_calls: list[int] = []
    transport_err = RuntimeError("NCCL communicator aborted")

    def boom_transport(tensor, op=None):
        reduce_calls.append(int(tensor.item()))
        raise transport_err

    monkeypatch.setattr(dist, "all_reduce", boom_transport)
    captured_plan: list[fsdp_load_plan.FsdpLoadCoordinator] = []
    with pytest.raises(ValueError, match="preflight failed") as caught:
        with fsdp_load_plan.coordinator_scope(True) as plan:
            captured_plan.append(plan)
            raise ValueError("preflight failed")
    assert reduce_calls == [fsdp_load_plan.PLAN_REFUSE]
    notes = getattr(caught.value, "__notes__", ())
    assert any("FSDP load plan failure vote failed" in n and "NCCL communicator aborted" in n for n in notes)
    assert captured_plan[0].failed is True
    with pytest.raises(RuntimeError, match="NCCL communicator aborted"):
        captured_plan[0].vote(fsdp_load_plan.PLAN_RELOAD)
    assert reduce_calls == [fsdp_load_plan.PLAN_REFUSE]  # no second collective call

    # 2. Next-transition vote_unentered_failure also preserves transport evidence on the original exception.
    reduce_calls.clear()
    original = RuntimeError("post-vote step failed")
    fsdp_load_plan.vote_unentered_failure(True, original)
    assert reduce_calls == [fsdp_load_plan.PLAN_REFUSE]
    unentered_notes = getattr(original, "__notes__", ())
    assert any("FSDP load plan failure vote failed" in n and "NCCL communicator aborted" in n for n in unentered_notes)

    # 3. Stronger BaseException (KeyboardInterrupt) during failure vote propagates with original cause & note.
    reduce_calls.clear()

    def boom_interrupt(tensor, op=None):
        reduce_calls.append(int(tensor.item()))
        raise KeyboardInterrupt("interrupted during failure vote")

    monkeypatch.setattr(dist, "all_reduce", boom_interrupt)
    with pytest.raises(KeyboardInterrupt, match="interrupted during failure vote") as ki:
        with fsdp_load_plan.coordinator_scope(True):
            raise ValueError("preflight failed before interrupt")
    assert reduce_calls == [fsdp_load_plan.PLAN_REFUSE]
    assert isinstance(ki.value.__cause__, ValueError)
    ki_notes = getattr(ki.value, "__notes__", ())
    assert any("preflight failed before interrupt" in n for n in ki_notes)

    # 4. Stronger BaseException (KeyboardInterrupt) during vote_unentered_failure also propagates cleanly.
    reduce_calls.clear()
    unentered_original = ValueError("post-vote failed before interrupt")
    with pytest.raises(KeyboardInterrupt, match="interrupted during failure vote") as ki_unentered:
        fsdp_load_plan.vote_unentered_failure(True, unentered_original)
    assert reduce_calls == [fsdp_load_plan.PLAN_REFUSE]
    assert ki_unentered.value.__cause__ is unentered_original
    ki_unentered_notes = getattr(ki_unentered.value, "__notes__", ())
    assert any("post-vote failed before interrupt" in n for n in ki_unentered_notes)
