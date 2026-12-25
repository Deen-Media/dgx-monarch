"""Each data-parallel rank renders the rows one GPU gives them, on real ComfyUI.

Every test renders one latent batch on the CPU: whole, as one GPU does, and once
as each rank of a data-parallel group of two, three and four ranks. The ranks'
outputs joined must equal the whole batch. The denoiser is a stand-in whose
answer for a row depends on that row alone, so any difference comes from what
the rank was handed: the noise drawn at each step, a mask, an image or its
embedding. Everything around it is stock ComfyUI: its samplers, its mask and
area code, and its model classes' own conditioning.

The comfy-canary job runs this file against ComfyUI master and the newest release.
"""
from __future__ import annotations

import asyncio
import importlib
import sys
from itertools import pairwise
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from dgx_monarch.actor import sampling
from dgx_monarch.nodes.adaptive_steps import ADAPTIVE_STEP_SAMPLERS
from real_comfy_helpers import real_comfy

BATCH, WORLDS, SEED = 12, (2, 3, 4), 11
IMAGE, VIDEO = (BATCH, 4, 8, 8), (BATCH, 16, 5, 8, 8)


@pytest.fixture(scope="module")
def comfy():
    names = ("sample", "samplers", "k_diffusion.sampling", "model_base", "model_patcher",
             "latent_formats", "supported_models_base", "clip_vision")
    with real_comfy("dp-rows", *(f"comfy.{name}" for name in names)) as (_ops, *modules):
        yield SimpleNamespace(**dict(zip((n.rsplit(".")[0] for n in names), modules, strict=True)))


class _RowNet(torch.nn.Module):
    """A denoiser that never looks past the row it is given."""

    dtype = torch.float32

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.out_channels = out_channels
        self.patch_embedding = torch.nn.Conv3d(in_channels, 1, 1)  # Wan reads its channel count here
        self.requires_grad_(False)

    def forward(self, x, _timesteps, context=None, clip_fea=None, **_kwargs):
        def scale(rows):
            return rows.flatten(1).mean(1).view(-1, *[1] * (x.ndim - 1))

        # The row's own mean lets what happens outside a mask reach the inside.
        out = x[:, :self.out_channels] * 0.5 + scale(x) * 0.2 + scale(context)
        if x.shape[1] > self.out_channels:  # an image joined to the latent, and its mask
            out = out + x[:, self.out_channels:].mean(1, keepdim=True)
        return out if clip_fea is None else out + scale(clip_fea)


def _patcher(comfy, latent_format: str, channels: int, *, base: str = "BaseModel",
             kind: str = "FLOW", in_channels: int | None = None):
    class Config(comfy.supported_models_base.BASE):
        sampling_settings = {} if kind == "EPS" else {"shift": 3.0}

    Config.latent_format = getattr(comfy.latent_formats, latent_format)
    model = getattr(comfy.model_base, base)(
        Config({"disable_unet_model_creation": True}), model_type=comfy.model_base.ModelType[kind])
    model.diffusion_model = _RowNet(in_channels or channels, channels)
    cpu = torch.device("cpu")
    return comfy.model_patcher.ModelPatcher(model, load_device=cpu, offload_device=cpu)


def _values(shape, seed: int = 0) -> torch.Tensor:
    return torch.randn(shape, generator=torch.Generator().manual_seed(seed))


def _cond(shift: float, **extras):
    rows = torch.arange(float(BATCH)).view(BATCH, 1, 1).expand(BATCH, 3, 4)
    return [[rows * 0.1 + shift, extras]]


def _request(shape, *, positive=None, noise_mask=None, **extra) -> dict:
    latent = {"samples": _values(shape)}
    if noise_mask is not None:
        latent["noise_mask"] = noise_mask
    return {"latent": latent, "positive": positive or _cond(0.2), "negative": _cond(-0.1),
            "sampler_name": "euler", "scheduler": "normal", "steps": 4, "cfg": 3.0,
            "noise_seed": SEED, **extra}


def _apart(monkeypatch, run, worlds=WORLDS) -> dict[tuple[int, int], float]:
    """How far the rows of each (rank, world) are from the same rows of one GPU's batch (NRMS)."""
    monkeypatch.setattr(sampling, "is_result_leader", lambda: False)

    def on(rank, world):
        monkeypatch.setattr(sampling, "_dp_info", lambda: (rank, world))
        return run()[0]

    whole = on(0, 1)
    assert not any(whole.shape[0] % world for world in worlds)
    return {(rank, world): float((on(rank, world) - rows).norm() / rows.norm())
            for world in worlds for rank, rows in enumerate(whole.chunk(world))}


def _same(apart) -> bool:
    return max(apart.values()) < 1e-5


# --- The noise drawn while sampling ---------------------------------------------------


@pytest.mark.parametrize("kind", ["FLOW", "EPS"])
def test_every_sampler_gives_a_rank_the_rows_of_the_full_batch(comfy, monkeypatch, kind):
    """dpm_adaptive is left out: it sizes its steps from the rows it is given
    (docs/DESIGN.md 5.3), so its ranks take other steps than one GPU does."""
    patcher = _patcher(comfy, "SD15", 4, kind=kind)
    names = [n for n in comfy.samplers.KSampler.SAMPLERS if n not in ADAPTIVE_STEP_SAMPLERS]
    assert {"euler_ancestral", "dpmpp_2m_sde", "lcm", "er_sde", "sa_solver"} <= set(names)
    apart = {name: _apart(monkeypatch, lambda name=name: sampling.run_ksampler(
        patcher, _request(IMAGE, sampler_name=name))) for name in names}
    assert {name: value for name, value in apart.items() if not _same(value)} == {}


def test_ddim_keeps_the_full_batchs_noise_outside_a_mask(comfy, monkeypatch):
    mask = torch.zeros(1, 1, 8, 8)
    mask[..., :4] = 1.0
    request = _request(IMAGE, sampler_name="ddim", noise_mask=mask)
    patcher = _patcher(comfy, "SD15", 4)
    apart = _apart(monkeypatch, lambda: sampling.run_ksampler(patcher, request))
    assert _same(apart), apart


def _churn(comfy):
    return comfy.samplers.ksampler("euler", {"s_churn": 2.0})


def _clipped_lcm(comfy):
    # The clip is a multiple of the deviation of the noise of the full batch.
    return comfy.samplers.ksampler("lcm", {"noise_clip_std": 0.5})


def _other_package(source: str):
    """A sampler that took ComfyUI's noise source by name when it was imported."""
    def build(comfy):
        draw = getattr(comfy.k_diffusion, source)

        def sample(model, x, sigmas, extra_args=None, callback=None, disable=None):
            span = (sigmas[sigmas > 0].min(), sigmas.max()) if source.startswith("Brownian") else ()
            noise = draw(x, *span, seed=extra_args["seed"])
            for now, after in pairwise(sigmas):
                x = model(x, now * x.new_ones([x.shape[0]]), **extra_args)
                if after > 0:
                    x = x + noise(now, after) * after
            return x

        return comfy.samplers.KSAMPLER(sample)
    return build


def _lcm_upscale(ratio: float, *, by_path: bool, method: str = "bislerp"):
    """The LCM Upscale node's sampler, from either module ComfyUI may hold it in."""
    def build(comfy):
        if by_path:  # ComfyUI's loader of its extra nodes, which a Worker with a node pack runs
            path = Path(comfy.samplers.__file__).parents[1] / "comfy_extras" / "nodes_advanced_samplers.py"
            loader = importlib.import_module("nodes").load_custom_node
            assert asyncio.run(loader(str(path), module_parent="comfy_extras"))
            module = sys.modules[str(path.with_suffix(""))]
        else:
            module = importlib.import_module("comfy_extras.nodes_advanced_samplers")
        sampler = module.SamplerLCMUpscale.execute(ratio, -1, method)[0]
        assert sys.modules[sampler.sampler_function.__module__] is module
        return sampler
    return build


def _custom(shape, sampler) -> dict:
    return {"latent": {"samples": _values(shape)}, "noise_seed": SEED, "sampler_object": sampler,
            "sigmas": torch.tensor([14.0, 6.0, 2.0, 0.5, 0.0]),
            "guider": {"kind": "cfg", "positive": _cond(0.2), "negative": _cond(-0.1), "cfg": 3.0}}


@pytest.mark.parametrize("build", [
    pytest.param(_churn, id="s_churn"),
    pytest.param(_clipped_lcm, id="lcm noise_clip_std"),
    pytest.param(_lcm_upscale(2.0, by_path=True), id="LCM Upscale from ComfyUI's loader"),
    pytest.param(_lcm_upscale(1.0, by_path=False), id="LCM Upscale by package name"),
    pytest.param(_other_package("default_noise_sampler"), id="default_noise_sampler by name"),
    pytest.param(_other_package("BrownianTreeNoiseSampler"), id="BrownianTreeNoiseSampler by name"),
])
def test_sampler_objects_draw_the_rows_of_the_full_batch(comfy, monkeypatch, build):
    patcher = _patcher(comfy, "SD15", 4, kind="EPS")
    request = _custom(IMAGE, build(comfy))
    apart = _apart(monkeypatch, lambda: sampling.run_custom(patcher, request))
    assert _same(apart), apart


@pytest.mark.parametrize("world", WORLDS)
@pytest.mark.parametrize(("rows", "rest"), [
    pytest.param(1, (16, 8, 8), id="one image a rank"),
    pytest.param(1, (16, 1, 8, 8), id="one image with a frame axis a rank"),
    pytest.param(1, (16, 5, 8, 8), id="one video a rank"),
    pytest.param(2, (16, 5, 8, 8), id="two videos a rank"),
])
def test_lcm_upscale_fills_a_ranks_noise_in_the_full_batchs_memory_order(comfy, monkeypatch, rows, rest, world):
    """The upscaled latent does not lie row by row in memory, its order depends on the
    number of rows, and LCM Upscale draws its noise along memory."""
    patcher = _patcher(comfy, "Wan21", 16, kind="EPS")
    apart = {}
    for method in ("bislerp", "nearest-exact", "bilinear", "area", "bicubic"):
        for ratio in (1.0, 1.5):
            request = _custom((world * rows, *rest), _lcm_upscale(ratio, by_path=False, method=method)(comfy))
            apart[method, ratio] = _apart(
                monkeypatch, lambda request=request: sampling.run_custom(patcher, request), (world,))
    assert {case: value for case, value in apart.items() if not _same(value)} == {}


@pytest.mark.parametrize(("base", "channels"), [
    ("HunyuanImage21Refiner", 1), ("HunyuanVideo15_SR_Distilled", 2)])
def test_a_refiners_input_noise_is_drawn_for_the_full_batch(comfy, monkeypatch, base, channels):
    """These two models add seeded noise to the image they refine, before the first step."""
    in_channels = 4 * (1 + channels) + (2 if channels == 2 else 0)
    patcher = _patcher(comfy, "SD15", 4, base=base, in_channels=in_channels)
    extras = {"concat_latent_image": _values((BATCH, in_channels - 4, 1, 8, 8), 3),
              "noise_augmentation": 0.7, "pooled_output": torch.zeros(BATCH, 4)}
    request = _request((BATCH, 4, 1, 8, 8), positive=_cond(0.2, **extras))
    request["negative"] = _cond(-0.1, **extras)
    apart = _apart(monkeypatch, lambda: sampling.run_ksampler(patcher, request))
    assert _same(apart), apart


# --- Masks -------------------------------------------------------------------------------


def _frames(*shape) -> torch.Tensor:
    """A mask whose planes all differ, each with a hard edge."""
    mask = torch.linspace(0.1, 0.9, shape[0]).view(-1, *[1] * (len(shape) - 1)).expand(shape).clone()
    mask[..., :3] = 0.0
    return mask


@pytest.mark.parametrize(("latent", "shape"), [
    pytest.param(VIDEO, (5, 1, 8, 8), id="one plane a frame"),
    pytest.param(VIDEO, (BATCH, 1, 8, 8), id="as many planes as videos"),
    pytest.param(VIDEO, (2, 1, 8, 8), id="planes stretched over the frames"),
    pytest.param(VIDEO, (1, 1, 8, 8), id="one plane"),
    pytest.param(VIDEO, (BATCH, 1, 5, 8, 8), id="one mask a video"),
    # An image latent ComfyUI gives a frame axis before it samples: the planes are then frames.
    pytest.param((BATCH, 16, 8, 8), (BATCH, 1, 8, 8), id="as many planes as images"),
])
@pytest.mark.parametrize("route", ["ksampler", "custom"])
def test_a_video_noise_mask_reads_as_on_one_gpu(comfy, monkeypatch, latent, shape, route):
    patcher = _patcher(comfy, "Wan21", 16)
    request = _request(latent, noise_mask=_frames(*shape))
    if route == "custom":
        request.update(sampler_object=comfy.samplers.ksampler("euler"),
                       sigmas=torch.tensor([1.0, 0.7, 0.4, 0.0]),
                       guider={"kind": "basic", "positive": request["positive"]})
    run = sampling.run_ksampler if route == "ksampler" else sampling.run_custom
    apart = _apart(monkeypatch, lambda: run(patcher, request))
    assert _same(apart), apart


@pytest.mark.parametrize("shape", [(BATCH, 1, 8, 8), (2, 1, 8, 8), (1, 1, 8, 8), (8, 8)])
def test_an_image_noise_mask_reads_as_on_one_gpu(comfy, monkeypatch, shape):
    request = _request(IMAGE, noise_mask=_frames(*shape))
    patcher = _patcher(comfy, "SD15", 4)
    apart = _apart(monkeypatch, lambda: sampling.run_ksampler(patcher, request))
    assert _same(apart), apart


def _regional(mask, *, bounds: bool = False):
    return [*_cond(0.2), *_cond(0.9, mask=mask, mask_strength=1.0, set_area_to_bounds=bounds)]


@pytest.mark.parametrize("shape", [
    pytest.param((5, 8, 8), id="one plane a frame"),
    pytest.param((1, 8, 8), id="one plane"),
    pytest.param((BATCH, 5, 8, 8), id="one mask a video"),
])
def test_a_video_conditioning_mask_reads_as_on_one_gpu(comfy, monkeypatch, shape):
    latent = VIDEO if shape != (1, 8, 8) else (BATCH, 16, 1, 8, 8)
    request = _request(latent, positive=_regional(_frames(*shape)))
    patcher = _patcher(comfy, "Wan21", 16)
    apart = _apart(monkeypatch, lambda: sampling.run_ksampler(patcher, request))
    assert _same(apart), apart


def test_an_image_conditioning_mask_without_a_batch_axis_reads_as_on_one_gpu(comfy, monkeypatch):
    patcher = _patcher(comfy, "SD15", 4)
    request = _request(IMAGE, positive=_regional(_frames(64, 64)))  # pixel size, as masks arrive
    apart = _apart(monkeypatch, lambda: sampling.run_ksampler(patcher, request))
    assert _same(apart), apart


def test_a_mask_set_to_its_bounds_crops_every_rank_as_one_gpu_does(comfy, monkeypatch):
    """Stock crops the batch to the box around all its masks, not each row to its own."""
    mask = torch.zeros(BATCH, 16, 16)
    for row in range(BATCH):
        mask[row, row:row + 5, 1:10] = 1.0
    patcher = _patcher(comfy, "SD15", 4)
    seen = []
    patcher.model.diffusion_model.register_forward_pre_hook(
        lambda _module, args: seen.append(tuple(args[0].shape[2:])))
    request = _request((BATCH, 4, 16, 16), positive=_regional(mask, bounds=True))
    apart = _apart(monkeypatch, lambda: sampling.run_ksampler(patcher, request))
    assert len(set(seen)) == 2, set(seen)  # the whole latent and one crop, on every rank
    assert _same(apart), apart


# --- Images ------------------------------------------------------------------------------


@pytest.mark.parametrize("images", [BATCH, 2, 3, 5, 1])
def test_images_joined_to_the_latent_are_spread_as_on_one_gpu(comfy, monkeypatch, images):
    """Stock spreads two images over four videos as 0, 0, 1, 1; other tensors go 0, 1, 0, 1."""
    patcher = _patcher(comfy, "Wan21", 16, base="WAN21", in_channels=36)
    extras = {"concat_latent_image": _values((images, 16, 5, 8, 8), 3),
              "concat_mask": _values((images, 4, 5, 8, 8), 4)}
    request = _request(VIDEO, positive=_cond(0.2, **extras))
    request["negative"] = _cond(-0.1, **extras)
    apart = _apart(monkeypatch, lambda: sampling.run_ksampler(patcher, request))
    assert _same(apart), apart


@pytest.mark.parametrize("images", [BATCH, 2, 1])
def test_a_clip_vision_output_gives_each_video_its_own_image(comfy, monkeypatch, images):
    output = comfy.clip_vision.Output()
    output["penultimate_hidden_states"] = _values((images, 3, 6), 5)
    output["last_hidden_state"] = _values((images, 3, 6), 6)
    output["image_sizes"] = [(3, 224, 224)] * images
    patcher = _patcher(comfy, "Wan21", 16, base="WAN21")
    request = _request(VIDEO, positive=_cond(0.2, clip_vision_output=output))
    request["negative"] = _cond(-0.1, clip_vision_output=output)
    apart = _apart(monkeypatch, lambda: sampling.run_ksampler(patcher, request))
    assert _same(apart), apart
    assert output.penultimate_hidden_states.shape[0] == images  # the caller's object is not cut


# --- Nothing is left behind ----------------------------------------------------------------


def test_comfyui_gets_its_own_names_back_after_a_failed_render(comfy, monkeypatch):
    modules = (comfy.k_diffusion, comfy.samplers, comfy.model_base)
    tree = comfy.k_diffusion.BatchedBrownianTree
    seen = []

    def sample(*_args, **_kwargs):
        seen.append([module.torch is torch for module in modules])
        raise RuntimeError("stopped")

    monkeypatch.setattr(sampling, "is_result_leader", lambda: False)
    monkeypatch.setattr(comfy.sample, "sample", sample)
    for dp in ((0, 1), (1, 2)):
        monkeypatch.setattr(sampling, "_dp_info", lambda dp=dp: dp)
        with pytest.raises(RuntimeError, match="stopped"):
            sampling.run_ksampler(_patcher(comfy, "SD15", 4), _request(IMAGE))
        assert all(module.torch is torch for module in modules)
        assert comfy.k_diffusion.BatchedBrownianTree is tree
    assert seen == [[True] * 3, [False] * 3]  # one GPU runs stock untouched
