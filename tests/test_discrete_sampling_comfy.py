"""CogVideoX samples to the right answer through the node, and to noise without it (real ComfyUI, CPU).

The model is ComfyUI's own CogVideoX class over a stand-in network. The data
are smooth random fields with a known spectrum, so the exact velocity is a
formula and the end point of the exact flow from one noise is known. Like a
trained network, the stand-in was only made for inputs of unit size: it reads
its input through a clamp at six standard deviations.

The same file holds the carrier node to ComfyUI's ModelSamplingDiscrete, and
the driver's question about ComfyUI's class to that class.
"""
from __future__ import annotations

import inspect
import itertools
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from checkout_dir_helpers import comfy_dir_configured, has_comfy_options, optional_comfy_dir
from dgx_monarch.actor import sampling
from dgx_monarch.adapters import cfg_parallel
from dgx_monarch.adapters.cogvideo import CogVideoXAdapter
from dgx_monarch.model_sampling import DISCRETE_SAMPLINGS
from dgx_monarch.nodes import cogvideo_sampling
from dgx_monarch.nodes.model_sampling import DGXMonarchModelSamplingDiscrete
from module_location_helpers import from_checkout

WIRE = {"kind": "discrete", "sampling": "v_prediction", "zsnr": True}
SHAPE = (1, 16, 2, 48, 48)


def _is_comfy_module(name: str) -> bool:
    return name in ("folder_paths", "comfy", "nodes", "node_helpers") or name.startswith(("comfy.", "comfy_"))


@pytest.fixture(scope="module")
def comfy():
    """Import real ComfyUI, then leave sys.modules as found."""
    configured = comfy_dir_configured()
    comfy_path = optional_comfy_dir()
    comfy_dir = str(comfy_path) if comfy_path is not None else None
    preserved = {n: m for n, m in sys.modules.items() if _is_comfy_module(n)}
    for name in preserved:
        sys.modules.pop(name, None)
    path_before = list(sys.path)
    argv_before = sys.argv
    if comfy_dir is not None and comfy_dir not in sys.path:
        sys.path.insert(0, comfy_dir)
    try:
        sys.argv = ["pytest-discrete-sampling-comfy", "--cpu"]
        try:
            if not configured and not has_comfy_options(comfy_path):
                pytest.skip("no ComfyUI on sys.path (comfy-canary job covers it)")
            import comfy.options as options
            options.enable_args_parsing()
            import comfy.model_base as model_base
            import comfy.model_patcher as model_patcher
            import comfy.model_sampling as model_sampling
            import comfy.sample as sample
            import comfy.samplers as samplers
            import comfy.supported_models as supported_models
            import comfy_extras.nodes_hunyuan as nodes_hunyuan
            import comfy_extras.nodes_ip2p as nodes_ip2p
            import comfy_extras.nodes_post_processing  # noqa: F401  (nodes_latent alone is a circular import)
            nodes_latent = sys.modules["comfy_extras.nodes_latent"]
            import comfy_extras.nodes_model_advanced as nodes_model_advanced
            import comfy_extras.nodes_void as nodes_void
        finally:
            sys.argv = argv_before
        yield SimpleNamespace(
            model_base=model_base, model_patcher=model_patcher, model_sampling=model_sampling,
            sample=sample, samplers=samplers, void=nodes_void, supported_models=supported_models,
            node=nodes_model_advanced.ModelSamplingDiscrete, start_image=nodes_hunyuan.HunyuanRefinerLatent,
            multiply=nodes_latent.LatentMultiply, pix2pix=nodes_ip2p.InstructPixToPixConditioning)
    finally:
        gone = [name for name, module in list(sys.modules.items())
                if _is_comfy_module(name) or (comfy_dir is not None and from_checkout(module, comfy_dir))]
        for name in gone:
            sys.modules.pop(name, None)
        sys.modules.update(preserved)
        sys.path[:] = path_before


def _spectrum() -> torch.Tensor:
    """Power per spatial frequency of the data, 0.8 in the mean."""
    rows, columns = torch.fft.fftfreq(48)[:, None], torch.fft.fftfreq(48)[None]
    power = 1 / (1 + ((rows**2 + columns**2).sqrt() * 24) ** 4)
    return (power / power.mean() * 0.8).double()


class _Network(torch.nn.Module):
    """The exact velocity for data of that spectrum, for an input at unit size."""

    in_channels = 16
    ofs_proj_dim = None
    dtype = torch.float32

    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros(1))
        self.sigmas = None
        self.input_size = []

    def forward(self, x, timestep, context=None, transformer_options=None, **kwargs):
        from comfy.patcher_extension import WrapperExecutor, WrappersMP, get_all_wrappers

        # As ComfyUI's CogVideoX forward runs them; the cfg split is one.
        wrappers = get_all_wrappers(WrappersMP.DIFFUSION_MODEL, transformer_options or {})
        return WrapperExecutor.new_class_executor(self._forward, self, wrappers).execute(
            x, timestep, context, None, transformer_options, **kwargs)

    def _forward(self, x, timestep, context, ofs=None, transformer_options=None, **_kwargs):
        alpha = 1 / (1 + self.sigmas[int(timestep[0].round())].double() ** 2)
        self.input_size.append(float(x.std()))
        noisy = torch.fft.fft2(x.double().clamp(-6, 6))
        power = _spectrum()
        clean = alpha.sqrt() * power / (alpha * power + 1 - alpha) * noisy
        noise = (noisy - alpha.sqrt() * clean) / (1 - alpha).sqrt()
        return torch.fft.ifft2(alpha.sqrt() * noise - (1 - alpha).sqrt() * clean).real.float()


def _resident(comfy):
    config = comfy.supported_models.CogVideoX_T2V({
        "image_model": "cogvideox", "num_attention_heads": 48, "disable_unet_model_creation": True})
    config.unet_config["disable_unet_model_creation"] = True
    model = comfy.model_base.CogVideoX(config)
    model.manual_cast_dtype = None
    model.diffusion_model = _Network()
    model.diffusion_model.sigmas = model.model_sampling.sigmas
    cpu = torch.device("cpu")
    return comfy.model_patcher.ModelPatcher(model, cpu, cpu)


def _render(comfy, wire, sampler="euler", scheduler="simple", resident=None):
    """(distance from the right answer in units of its size, the inputs' sizes) through the Worker's clone."""
    resident = resident or _resident(comfy)
    resident.model.diffusion_model.input_size = []
    patcher = sampling.model_sampling_render_clone(resident, wire)
    noise = torch.randn(SHAPE, generator=torch.Generator().manual_seed(0))
    text = [[torch.zeros(1, 4, 8), {}]]
    out = comfy.sample.sample(patcher, noise.clone(), 50, 1.0, sampler, scheduler, text, text,
                              torch.zeros(SHAPE), seed=1, disable_pbar=True)
    out = resident.model.process_latent_in(out)
    right = torch.fft.ifft2(torch.fft.fft2(noise.double()) * _spectrum().sqrt()).real.float()
    return float((out - right).norm() / right.norm()), resident.model.diffusion_model.input_size


def test_without_the_node_the_model_reads_a_latent_thousands_of_times_too_large(comfy):
    """When this fails, ComfyUI corrected its class: the refusal ends by itself, and the documents can say so."""
    distance, sizes = _render(comfy, None)
    assert sizes[0] > 4000 and distance > 1.0
    assert cogvideo_sampling._comfy_hands_cogvideo_raw_latents()


@pytest.mark.parametrize("sampler, scheduler", [
    ("euler", "simple"), ("euler", "normal"), ("euler", "beta"), ("dpmpp_2m", "sgm_uniform"), ("uni_pc", "simple")])
def test_with_the_node_the_render_ends_at_the_right_answer(comfy, sampler, scheduler):
    distance, sizes = _render(comfy, WIRE, sampler, scheduler)
    assert distance < 0.08
    assert all(0.7 < size < 1.3 for size in sizes)


def test_a_later_render_without_the_node_on_the_same_worker_model_has_none_of_it(comfy):
    resident = _resident(comfy)
    first, _ = _render(comfy, WIRE, resident=resident)
    plain, sizes = _render(comfy, None, resident=resident)
    again, _ = _render(comfy, WIRE, resident=resident)
    assert sizes[0] > 4000 and plain > 1.0
    assert again == first


def test_the_driver_tells_a_sampler_with_its_own_start_from_an_ordinary_one(comfy):
    ordinary = cogvideo_sampling._starts_from_scaled_noise

    class OwnStart(comfy.samplers.KSAMPLER):
        def sample(self, *args, **kwargs):
            raise NotImplementedError

    assert ordinary(None)
    for name in comfy.samplers.KSampler.SAMPLERS:
        assert ordinary(comfy.samplers.sampler_object(name)), name
    assert not ordinary(comfy.void.VOID_DDIM())
    assert not ordinary(OwnStart(None))


def _rows(comfy, monkeypatch, *, dp=(0, 1), options=None):
    """One rank's rows of a two-row render at CFG 3 through the Worker's KSampler path, and the inputs' sizes."""
    resident = _resident(comfy)
    monkeypatch.setattr(sampling, "is_result_leader", lambda: False)
    monkeypatch.setattr(sampling, "_dp_info", lambda: dp)
    patcher = sampling.model_sampling_render_clone(resident, WIRE)
    patcher.model_options.update(options or {})
    text = [[torch.zeros(1, 4, 8), {}]]
    samples, _ = sampling.run_ksampler(patcher, {
        "latent": {"samples": torch.zeros(2, *SHAPE[1:])}, "positive": text, "negative": text, "noise_seed": 0,
        "sampler_name": "euler", "scheduler": "simple", "steps": 6, "cfg": 3.0})
    return samples, resident.model.diffusion_model.input_size


def test_dp2_gives_every_rank_the_nodes_sampling(comfy, monkeypatch):
    whole, sizes = _rows(comfy, monkeypatch)
    assert max(sizes) < 1.1
    for rank in (0, 1):
        rows, sizes = _rows(comfy, monkeypatch, dp=(rank, 2))
        assert max(sizes) < 1.1 and torch.allclose(rows, whole[rank:rank + 1], atol=1e-4)


def test_cfg2_gives_every_rank_the_nodes_sampling(comfy, monkeypatch):
    """Both sides carry one text here, so the other rank's half equals this rank's own."""
    whole, _ = _rows(comfy, monkeypatch)
    halves = []

    def gather(local):
        halves.append(local.shape[0])
        return torch.cat([local, local])

    monkeypatch.setattr(cfg_parallel, "cfg_world", lambda: 2)
    monkeypatch.setattr(cfg_parallel, "_all_gather_cfg", gather)
    for rank in (0, 1):
        monkeypatch.setattr(cfg_parallel, "cfg_rank", lambda rank=rank: rank)
        options: dict = {}
        cfg_parallel.install_cfg_parallel_wrapper(CogVideoXAdapter(), options)
        halves.clear()
        rows, sizes = _rows(comfy, monkeypatch, options=options)
        assert halves == [2] * 6  # one side's two rows a step
        assert max(sizes) < 1.1 and torch.allclose(rows, whole, atol=1e-4)


def test_zsnr_off_starts_from_too_little_noise(comfy):
    with_it, _ = _render(comfy, WIRE)
    without, _ = _render(comfy, {**WIRE, "zsnr": False})
    assert without > 1.5 * with_it


def test_the_driver_stops_refusing_when_comfyui_scales_the_input(comfy, monkeypatch):
    ask = cogvideo_sampling._comfy_hands_cogvideo_raw_latents
    with monkeypatch.context() as patch:
        patch.setattr(comfy.model_sampling.V_PREDICTION_DDPM, "calculate_input",
                      lambda self, sigma, noise: noise / (sigma**2 + 1) ** 0.5)
        assert not ask()
    signature = inspect.signature(comfy.model_base.CogVideoX.__init__)
    parameters = dict(signature.parameters)
    parameters["model_type"] = parameters["model_type"].replace(
        default=comfy.model_base.ModelType.V_PREDICTION)
    monkeypatch.setattr(comfy.model_base.CogVideoX.__init__, "__signature__",
                        signature.replace(parameters=list(parameters.values())), raising=False)
    assert not ask()


def test_cogvideo_is_the_only_family_with_that_sampling_class(comfy):
    """Another ComfyUI class with it would need the node, the refusal and the template guard too."""
    unscaled = comfy.model_base.ModelType.V_PREDICTION_DDPM
    named = {name for name, kind in vars(comfy.model_base).items()
             if isinstance(kind, type) and issubclass(kind, comfy.model_base.BaseModel)
             and getattr(inspect.signature(kind.__init__).parameters.get("model_type"), "default", None) is unscaled}
    assert named == {"CogVideoX"}


def test_the_carrier_node_copies_the_stock_widgets(comfy):
    stock = comfy.node.INPUT_TYPES()["required"]
    ours = DGXMonarchModelSamplingDiscrete.INPUT_TYPES()["required"]
    assert list(ours) == list(stock)
    assert tuple(ours["sampling"][0]) == tuple(stock["sampling"][0]) == DISCRETE_SAMPLINGS
    assert ours["zsnr"][0] == stock["zsnr"][0] and ours["zsnr"][1]["default"] is stock["zsnr"][1]["default"]


@pytest.mark.parametrize("name", DISCRETE_SAMPLINGS)
@pytest.mark.parametrize("zsnr", [False, True])
def test_the_worker_clone_carries_what_a_stock_graph_gets(comfy, name, zsnr):
    def facts(patcher):
        found = patcher.get_model_object("model_sampling")
        return type(found).__mro__[1:3], found.sigmas.tolist()

    resident = _resident(comfy)
    before = resident.get_model_object("model_sampling")
    stock, = comfy.node().patch(resident.clone(), name, zsnr)
    ours = sampling.model_sampling_render_clone(resident, {"kind": "discrete", "sampling": name, "zsnr": zsnr})
    assert facts(ours) == facts(stock)
    # The next render without the node gets the model's own object back.
    assert resident.get_model_object("model_sampling") is before
    assert sampling.model_sampling_render_clone(resident, None).get_model_object("model_sampling") is before


def _start_latent_at_the_model(comfy, conditioning):
    """What CogVideoX.concat_cond hands a model with 16 extra channels."""
    resident = _resident(comfy)
    resident.model.diffusion_model.in_channels = 32
    return resident.model.concat_cond(noise=torch.zeros(1, 16, 12, 6, 8), device=torch.device("cpu"),
                                      concat_latent_image=conditioning[0][1]["concat_latent_image"].clone())


def test_the_image_template_gives_the_start_image_the_size_the_weights_expect(comfy):
    """The vendor divides the start latent by 0.7 for the 1.5 image-to-video weights; ComfyUI multiplies."""
    graph = json.loads((Path(__file__).resolve().parents[1] / "example_workflows"
                        / "dgx-monarch-cogvideox-i2v.json").read_text())
    nodes = {node["type"]: node for node in graph["nodes"]}
    links = {link[0]: (link[1], link[3], link[4]) for link in graph["links"]}
    chain = ["VAEEncode", "LatentMultiply", "HunyuanRefinerLatent", "DGXMonarchKSampler"]
    for source, target in itertools.pairwise(chain):
        assert any(link[:2] == (nodes[source]["id"], nodes[target]["id"]) for link in links.values()), target
    multiplier, = nodes["LatentMultiply"]["widgets_values"]
    augmentation, = nodes["HunyuanRefinerLatent"]["widgets_values"]

    encoded = torch.randn(1, 16, 1, 6, 8, generator=torch.Generator().manual_seed(0))
    text = [[torch.zeros(1, 4, 8), {}]]
    scaled = comfy.multiply.execute({"samples": encoded}, multiplier).result[0]
    positive, negative, _ = comfy.start_image.execute(text, text, scaled, augmentation).result
    for side in (positive, negative):
        got = _start_latent_at_the_model(comfy, side)
        assert torch.allclose(got[:, :, :1], encoded / 0.7, rtol=1e-3)
        assert not got[:, :, 1:].any()

    vae = SimpleNamespace(encode=lambda _pixels: encoded)
    weak = comfy.pix2pix.execute(text, text, torch.zeros(1, 48, 64, 3), vae).result[0]
    assert torch.allclose(_start_latent_at_the_model(comfy, weak)[:, :, :1], encoded * 0.7)
