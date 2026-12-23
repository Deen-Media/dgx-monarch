"""What a data-parallel rank hands ComfyUI, on a stub ComfyUI.

test_dp_rows_comfy.py proves the same rules against stock's own results; this
file states them where no ComfyUI is installed.
"""
from __future__ import annotations

import sys
import types

import pytest
import torch

from dgx_monarch.actor import sampling
from dp_noise_helpers import add_noise_modules

IMAGE, VIDEO = (2, 4, 6, 6), (2, 4, 5, 6, 6)


class ClipVisionOutput:
    """Stand-in for ``comfy.clip_vision.Output``: tensors as plain attributes."""

    def __getitem__(self, key):
        return getattr(self, key)


@pytest.fixture
def stub(monkeypatch):
    """A comfy whose sampler records what it was given and calls ``stub.draw``."""
    seen = types.SimpleNamespace(calls=[], draw=lambda _latent: None)

    def sample(_model, _noise, _steps, _cfg, _name, _scheduler, positive, _negative, latent, **kwargs):
        seen.calls.append({"positive": positive, "noise_mask": kwargs["noise_mask"], "drawn": seen.draw(latent)})
        return latent

    class Guider:
        def __init__(self, spec):
            self.spec = spec

        def sample(self, _noise, latent, _sampler, _sigmas, denoise_mask, **_kwargs):
            seen.calls.append({"positive": self.spec["positive"], "noise_mask": denoise_mask,
                               "drawn": seen.draw(latent)})
            return latent

    names = ("sample", "samplers", "utils", "nested_tensor", "clip_vision")
    parts = {name: types.ModuleType(f"comfy.{name}") for name in names}
    parts["sample"].fix_empty_latent_channels = lambda _model, value, *_tags: value
    parts["sample"].prepare_noise = lambda value, *_args: torch.zeros_like(value)
    parts["sample"].sample = sample
    parts["samplers"].KSampler = types.SimpleNamespace(SAMPLERS=("euler",), SCHEDULERS=("normal",))
    parts["utils"].repeat_to_batch_size = lambda value, batch: value[torch.arange(batch) % value.shape[0]]
    parts["utils"].resize_to_batch_size = lambda value, batch: value[
        torch.arange(batch) * value.shape[0] // batch]
    parts["nested_tensor"].NestedTensor = type("NestedTensor", (), {})
    parts["clip_vision"].Output = ClipVisionOutput
    comfy_mod = types.ModuleType("comfy")
    comfy_mod.__path__ = []
    monkeypatch.setitem(sys.modules, "comfy", comfy_mod)
    for name, module in parts.items():
        setattr(comfy_mod, name, module)
        monkeypatch.setitem(sys.modules, module.__name__, module)
    seen.modules = add_noise_modules(monkeypatch, comfy_mod)
    monkeypatch.setattr(sampling, "is_result_leader", lambda: False)
    monkeypatch.setattr(sampling, "build_guider", lambda _model, spec, _uncond=None: Guider(spec))
    return seen


def _on(stub, monkeypatch, rank: int, world: int = 2, *, route: str = "ksampler",
        shape=IMAGE, noise_mask=None, **extras) -> dict:
    """What stock's sampler receives on one rank."""
    batch = shape[0]
    entry = [torch.arange(float(batch)).view(batch, 1, 1), extras]
    latent = {"samples": torch.zeros(shape)}
    if noise_mask is not None:
        latent["noise_mask"] = noise_mask
    monkeypatch.setattr(sampling, "_dp_info", lambda: (rank, world))
    if route == "ksampler":
        sampling.run_ksampler(object(), {
            "latent": latent, "positive": [entry], "negative": [entry], "sampler_name": "euler",
            "scheduler": "normal", "steps": 1, "cfg": 1.0, "noise_seed": 1})
    else:
        sampling.run_custom(object(), {
            "latent": latent, "guider": {"kind": "basic", "positive": [entry]},
            "sampler_object": object(), "sigmas": torch.tensor([1.0, 0.0]), "noise_seed": 1,
            "add_noise": False})
    return stub.calls[-1]


both_routes = pytest.mark.parametrize("route", ["ksampler", "custom"])


# --- Noise ---------------------------------------------------------------------------------


@both_routes
@pytest.mark.parametrize("module", range(5), ids=[
    "k_diffusion", "samplers", "model_base", "advanced samplers", "advanced samplers by path"])
@pytest.mark.parametrize("name", ["randn", "randn_like"])
def test_ranks_draw_their_rows_of_one_full_batch(stub, monkeypatch, route, module, name):
    def draw(latent):
        source = stub.modules[module].torch
        if name == "randn_like":
            torch.manual_seed(5)
            return source.randn_like(latent)
        return source.randn(latent.size(), generator=torch.Generator().manual_seed(5), device="cpu")

    stub.draw = draw
    whole = _on(stub, monkeypatch, 0, 1, route=route)["drawn"]
    ranks = [_on(stub, monkeypatch, rank, route=route)["drawn"] for rank in (0, 1)]
    assert not torch.equal(whole[0], whole[1])
    assert torch.equal(torch.cat(ranks), whole)
    # sample_lcm clips at a multiple of the noise's deviation, the full batch's on one GPU.
    assert all(torch.equal(rows.std(), whole.std()) for rows in ranks)


@pytest.mark.parametrize("upscaled", [
    pytest.param(lambda rows: torch.zeros(rows, 5, 4, 6, 6).movedim(1, 2), id="frames outermost"),
    pytest.param(lambda rows: torch.zeros(rows, 5, 6, 6, 4).movedim(-1, 1), id="channels innermost"),
])
def test_noise_like_a_latent_fills_along_the_full_batchs_memory(stub, monkeypatch, upscaled):
    """The two orders in memory ComfyUI's common_upscale returns a video in. It ends in a
    reshape, which gives a batch of one a stride that says nothing."""
    def draw(latent):
        torch.manual_seed(5)
        video = upscaled(latent.shape[0])
        return stub.modules[3].torch.randn_like(video.reshape(video.shape))

    stub.draw = draw
    for shape in (IMAGE, (4, *IMAGE[1:])):  # one row a rank, and two
        whole = _on(stub, monkeypatch, 0, 1, shape=shape)["drawn"]
        ranks = [_on(stub, monkeypatch, rank, shape=shape)["drawn"] for rank in (0, 1)]
        assert torch.equal(torch.cat(ranks), whole)


@both_routes
@pytest.mark.parametrize("module", [3, 4], ids=["by package name", "by path"])
def test_lcm_upscale_upscales_the_full_batch_and_keeps_the_ranks_rows(stub, monkeypatch, route, module):
    """ComfyUI's bislerp lays out one row in memory in another order than several."""
    calls = []

    def upscale(samples, width, height, method, crop):
        calls.append((samples.shape[0], width, height, method, crop))
        return samples + torch.arange(float(samples.shape[0])).view(-1, 1, 1, 1)

    own = stub.modules[module].comfy
    own.utils.common_upscale = upscale
    own.model_patcher = object()

    def draw(latent):
        comfy = stub.modules[module].comfy
        assert comfy.model_patcher is own.model_patcher and own.utils.common_upscale is upscale
        return comfy.utils.common_upscale(latent, 9, 6, "bislerp", "disabled")

    stub.draw = draw
    rows = [_on(stub, monkeypatch, rank, route=route)["drawn"] for rank in (0, 1)]
    assert [row.unique().tolist() for row in rows] == [[0.0], [1.0]]
    assert calls == [(2, 9, 6, "bislerp", "disabled")] * 2
    assert stub.modules[module].comfy is own


@both_routes
def test_ranks_read_their_rows_of_one_brownian_tree(stub, monkeypatch, route):
    class Tree:
        def __init__(self, x, t0, t1, seed=None, **kwargs):
            assert (t0, t1, kwargs) == (0.1, 1.0, {"cpu": True})
            self.whole = torch.randn(x.shape, generator=torch.Generator().manual_seed(seed))

        def __call__(self, t0, t1):
            return self.whole * (t1 - t0)

    k_sampling = stub.modules[0]
    k_sampling.BatchedBrownianTree = Tree
    stub.draw = lambda latent: k_sampling.BatchedBrownianTree(latent, 0.1, 1.0, seed=5, cpu=True)(0.25, 0.75)
    whole = _on(stub, monkeypatch, 0, 1, route=route)["drawn"]
    ranks = [_on(stub, monkeypatch, rank, route=route)["drawn"] for rank in (0, 1)]
    assert torch.equal(torch.cat(ranks), whole)
    assert k_sampling.BatchedBrownianTree is Tree


@both_routes
def test_comfyui_gets_its_own_names_back_when_sampling_fails(stub, monkeypatch, route):
    replaced = []

    def draw(_latent):
        replaced.append([module.torch is not torch for module in stub.modules])
        raise RuntimeError("stopped")

    tree, comfys = stub.modules[0].BatchedBrownianTree, [module.comfy for module in stub.modules[3:]]
    stub.draw = draw
    for world in (1, 2):
        with pytest.raises(RuntimeError, match="stopped"):
            _on(stub, monkeypatch, 0, world, route=route)
        assert all(module.torch is torch for module in stub.modules)
        assert all(module.comfy is own for module, own in zip(stub.modules[3:], comfys, strict=True))
        assert stub.modules[0].BatchedBrownianTree is tree
    assert replaced == [[False] * 5, [True] * 5]


# --- Masks ---------------------------------------------------------------------------------


@both_routes
@pytest.mark.parametrize(("latent", "mask"), [
    pytest.param(VIDEO, (5, 1, 6, 6), id="one plane a frame"),
    pytest.param(VIDEO, (2, 1, 6, 6), id="as many planes as videos"),
    pytest.param(VIDEO, (5, 6, 6), id="planes without a channel"),
    pytest.param(IMAGE, (6, 6), id="one plane on images"),
])
def test_a_noise_mask_without_a_batch_axis_goes_whole_to_every_rank(stub, monkeypatch, route, latent, mask):
    mask = torch.rand(mask)
    for rank in (0, 1):
        got = _on(stub, monkeypatch, rank, route=route, shape=latent, noise_mask=mask)["noise_mask"]
        assert torch.equal(got, mask)


@both_routes
def test_a_noise_mask_is_read_on_the_latent_comfyui_samples(stub, monkeypatch, route):
    """ComfyUI gives an image latent a frame axis for some models; the mask's planes are then frames."""
    monkeypatch.setattr(sys.modules["comfy.sample"], "fix_empty_latent_channels",
                        lambda _model, value, *_tags: value.unsqueeze(2))
    mask = torch.rand(2, 1, 6, 6)
    for rank in (0, 1):
        assert torch.equal(_on(stub, monkeypatch, rank, route=route, noise_mask=mask)["noise_mask"], mask)


@both_routes
@pytest.mark.parametrize(("latent", "mask"), [(VIDEO, (2, 1, 5, 6, 6)), (IMAGE, (2, 1, 6, 6)), (IMAGE, (2, 6, 6))])
def test_a_noise_mask_with_a_batch_axis_is_cut(stub, monkeypatch, route, latent, mask):
    mask = torch.rand(mask)
    for rank in (0, 1):
        got = _on(stub, monkeypatch, rank, route=route, shape=latent, noise_mask=mask)["noise_mask"]
        assert torch.equal(got, mask[rank:rank + 1])


@both_routes
def test_a_conditioning_mask_over_frames_goes_whole_and_one_a_video_is_cut(stub, monkeypatch, route):
    frames, videos = torch.rand(5, 6, 6), torch.rand(2, 5, 6, 6)
    for rank in (0, 1):
        def got(mask, rank=rank):
            return _on(stub, monkeypatch, rank, route=route, shape=VIDEO, mask=mask)["positive"][0]
        assert torch.equal(got(frames)[1]["mask"], frames)
        assert torch.equal(got(videos)[1]["mask"], videos[rank:rank + 1])
        assert torch.equal(got(frames)[0], torch.full((1, 1, 1), float(rank)))  # the prompt is still cut


@both_routes
@pytest.mark.parametrize(("latent", "mask", "cut"), [
    pytest.param(IMAGE, (48, 48), False, id="one plane on images"),
    pytest.param((2, 4, 1, 6, 6), (2, 6, 6), True, id="one plane an image with a frame axis"),
])
def test_a_conditioning_mask_on_images_is_cut_only_when_it_has_a_batch_axis(
        stub, monkeypatch, route, latent, mask, cut):
    mask = torch.rand(mask)
    for rank in (0, 1):
        got = _on(stub, monkeypatch, rank, route=route, shape=latent, mask=mask)["positive"][0][1]["mask"]
        assert torch.equal(got, mask[rank:rank + 1] if cut else mask)


@both_routes
def test_a_mask_set_to_its_bounds_takes_the_area_of_all_its_rows(stub, monkeypatch, route):
    mask, resolved = torch.rand(2, 6, 6), []

    def resolve(conds, dims, _device):
        resolved.append((conds[0]["mask"].shape[0], tuple(dims)))
        conds[0]["area"] = (4, 5, 1, 0)

    sys.modules["comfy.samplers"].resolve_areas_and_cond_masks_multidim = resolve
    for rank in (0, 1):
        extras = _on(stub, monkeypatch, rank, route=route, mask=mask, set_area_to_bounds=True)["positive"][0][1]
        assert extras["area"] == (4, 5, 1, 0) and extras["set_area_to_bounds"] is False
        assert torch.equal(extras["mask"], mask[rank:rank + 1])
    assert set(resolved) == {(2, (6, 6))}


# --- Images --------------------------------------------------------------------------------


@both_routes
@pytest.mark.parametrize("key", ["clip_vision_output", "clip_vision_outputs"])
def test_each_rank_gets_its_own_rows_of_a_clip_vision_output(stub, monkeypatch, route, key):
    output = ClipVisionOutput()
    output.last_hidden_state, output.penultimate_hidden_states = torch.rand(2, 3, 4), torch.rand(2, 3, 4)
    output.image_embeds, output.image_sizes = torch.rand(1, 4), [(3, 224, 224)] * 2
    held = dict(vars(output))
    several = key.endswith("s")
    for rank in (0, 1):
        got = _on(stub, monkeypatch, rank, route=route, **{key: [output] if several else output})
        got = got["positive"][0][1][key]
        got = got[0] if several else got
        assert type(got) is ClipVisionOutput and got is not output
        for name in ("last_hidden_state", "penultimate_hidden_states"):
            assert torch.equal(got[name], held[name][rank:rank + 1])
        assert torch.equal(got["image_embeds"], held["image_embeds"])  # one row serves every latent
    assert vars(output) == held  # the caller's object is not cut


@both_routes
@pytest.mark.parametrize("key", ["concat_latent_image", "concat_mask"])
def test_images_joined_to_the_latent_are_spread_over_the_batch(stub, monkeypatch, route, key):
    images = torch.arange(2.0).view(2, 1, 1, 1)
    rows = [_on(stub, monkeypatch, rank, route=route, shape=(4, 4, 6, 6),
                **{key: images, "reference_latents": [images]})["positive"][0][1] for rank in (0, 1)]
    assert [row[key].flatten().tolist() for row in rows] == [[0, 0], [1, 1]]
    assert [row["reference_latents"][0].flatten().tolist() for row in rows] == [[0, 1], [0, 1]]
