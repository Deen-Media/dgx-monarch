"""The model patch checks that take no topology refuse before the first-use check, which can load the model."""
from __future__ import annotations

import sys
from types import SimpleNamespace

import pytest
import torch

from dgx_monarch import h3_guidance
from dgx_monarch.adapters.base import UnsupportedModelError
from dgx_monarch.nodes import auto_gate, cogvideo_sampling, common
from dgx_monarch.nodes import model_patch_preflight as preflight
from dgx_monarch.nodes.common import MeshSpec, ModelSpec
from dgx_monarch.nodes.h3_context_windows import DGXMonarchMiniMaxH3ContextWindows

SD3, H3 = {"kind": "sd3", "shift": 3.0}, {"kind": "minimax_h3", "shift_video": 1.0, "shift_audio": 1.0}
ZSNR_OFF = {"kind": "discrete", "sampling": "v_prediction", "zsnr": False}
VIDEO = {"samples": torch.zeros(1, 4, 5, 8, 8)}
IMAGE = {"samples": SimpleNamespace(tensors=[torch.zeros(1, 4, 1, 8, 8), torch.zeros(1, 4, 2)])}


def _model(world: int | None = 2) -> ModelSpec:
    mesh = MeshSpec(handle=SimpleNamespace(world=world), topology_preset="uly2",
                    attention="TORCH_FLASH", sync_ulysses=True)
    return ModelSpec(mesh=mesh, unet_name="model.safetensors")


def _windows(model: ModelSpec) -> ModelSpec:
    return DGXMonarchMiniMaxH3ContextWindows().patch(
        model, context_length=124, context_overlap=39, fuse_method="pyramid", freenoise=True,
        split_conds_to_windows=False)[0]


def _negative(change) -> dict:
    return {"uncond_model": change(_model()).request_dict()}


def _same(model: ModelSpec) -> ModelSpec:
    return model


# What the header reads, what the graph puts on the model, the request, the latent and the words of the refusal.
CASES = {
    "windows": ("wan", _windows, {}, VIDEO, "#142"),
    "windows on the negative model": ("minimax_h3", _same, _negative(_windows), VIDEO, "two-checkpoint guider"),
    "SD3 shift": ("wan", lambda m: m.with_model_sampling(SD3), {}, VIDEO, "#128"),
    "SD3 shift on the negative model": (
        "wan", _same, _negative(lambda m: m.with_model_sampling(SD3)), VIDEO, "#128"),
    "CogVideoX": ("cogvideo", _same, {}, VIDEO, "#160"),
    "LoRA on a quantized file": ("moss_image", lambda m: m.with_lora("style.safetensors", 1.0), {}, VIDEO, "#129"),
    "H3 without negative text": (
        "minimax_h3", _same, {"guider": {"kind": "cfg", "cfg": 5.0, "negative": [[None, {}]]}}, VIDEO,
        "require negative text"),
    "H3 shift on another family": ("wan", lambda m: m.with_model_sampling(H3), {}, VIDEO, "#144"),
    "H3 image latent without the shift": ("minimax_h3", _same, {}, IMAGE, "#144"),
}


@pytest.fixture
def box(monkeypatch):
    """Answer the header reads and ComfyUI's classes, and note a run of the first-use check."""
    box = {"family": "", "path": "/nowhere/model.safetensors", "ran": 0}
    monkeypatch.setitem(sys.modules, "folder_paths", SimpleNamespace(get_full_path=lambda *_a: box["path"]))
    monkeypatch.setattr(preflight, "_sniffed_checkpoint", lambda *_a: (box["family"], "int8"))
    monkeypatch.setattr("dgx_monarch.render_memory_price.detect_comfy_model_config",
                        lambda _path: SimpleNamespace(sampling_settings={"multiplier": 1.0}))
    monkeypatch.setattr(h3_guidance, "fixed_calls", lambda _request: True)
    monkeypatch.setattr(cogvideo_sampling, "_comfy_hands_cogvideo_raw_latents", lambda: True)
    monkeypatch.setattr(common, "_bind_packed_render_model", lambda model, *_a, **_k: (model, None))

    def first_use(*_args):
        box["ran"] += 1
        return "PASS"

    monkeypatch.setattr(auto_gate, "maybe_auto_gate", first_use)
    return box


@pytest.mark.parametrize("world", [2, None], ids=["fleet known", "fleet not known"])
@pytest.mark.parametrize("name", CASES)
def test_a_check_that_takes_no_topology_refuses_before_the_first_use_check(box, name, world):
    box["family"], change, request, latent, words = CASES[name]
    with pytest.raises(UnsupportedModelError, match=words):
        common._maybe_auto_gate(change(_model(world)), request, latent, 6.0, 4)
    assert box["ran"] == 0


@pytest.mark.parametrize("family, sampling, latent, line", [
    ("cogvideo", ZSNR_OFF, VIDEO, "zsnr off"), ("minimax_h3", H3, IMAGE, "one-frame image latent")])
def test_a_graph_that_passes_is_logged_only_as_the_render_is_sent(
        box, monkeypatch, caplog, family, sampling, latent, line):
    for name in ("preflight_skip_layer_guidance", "preflight_effective_mask", "preflight_sharded_quant"):
        monkeypatch.setattr(preflight, name, lambda *_a: pytest.fail("it takes the topology, not yet settled here"))
    box["family"], box["path"], request = family, None, {}
    model = _model().with_model_sampling(sampling)
    for module in (cogvideo_sampling, preflight):
        caplog.set_level("INFO", logger=module.log.name)
    assert common._maybe_auto_gate(model, request, latent, 6.0, 4) == "PASS"
    assert box["ran"] == 1 and line not in caplog.text
    preflight.preflight_without_topology(model, request)
    preflight.preflight_h3_sigma_shift(model, request, latent)
    assert caplog.text.count(line) == 1
