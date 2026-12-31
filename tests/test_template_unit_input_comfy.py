"""Every template's network sees an input of the size it was trained on (real ComfyUI, CPU).

Each template's own sampling class, sampling node, sampler, schedule and steps
run over a stand-in network: the exact answer for data of a known mean and
spread, in the form the family was trained in. A sampling that does not fit the
model shows at once in the size of what the network is handed, at every step,
without a class name or a picture. CogVideoX without its node reads 4,500 times
too much.

The size alone is held. A shift the model was not made for passes, because every
shift hands the network inputs of the right size.
"""
from __future__ import annotations

import inspect
import json
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from dgx_monarch.actor import sampling
from real_comfy_helpers import real_comfy

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from benchmark.sweep import convert  # noqa: E402

MEAN, SPREAD = 0.6, 0.5
# FlowRVS is left out: it takes one step from a video, with no noise to start from.
TEMPLATES = sorted(path for path in (REPO / "example_workflows").glob("dgx-monarch-*.json")
                   if path.stem != "dgx-monarch-wan-flowrvs")
# The start of a diffusion model's file name, and ComfyUI's configuration class for it.
CONFIGS = {
    "anima": "Anima", "boogu": "Boogu", "chroma-radiance": "ChromaRadiance", "chroma1": "Chroma",
    "cogvideox_1_5_5b_i2v": "CogVideoX_I2V", "cogvideox_1_5_5b_t2v": "CogVideoX_T2V", "ernie": "ErnieImage",
    "flux1": "Flux", "flux2": "Flux2", "flux3": "Flux3", "hunyuanimage2.1": "HunyuanImage21",
    "hunyuanvideo1.5": "HunyuanVideo15", "ideogram4": "Ideogram4", "ideogram_4.6": "Ideogram4", "kandinsky5lite_t2i": "Kandinsky5Image",
    "kandinsky5": "Kandinsky5", "krea2": "Krea2", "kroma": "Krea2", "kromoss": "MOSSImage", "lens": "Lens",
    "longcat": "LongCatImage", "ltx-2": "LTXAV", "mage_flow": "MageFlow", "minimax_h3_image": "MiniMaxH3Image",
    "minimax_h3": "MiniMaxH3", "moss_image": "MOSSImage", "omnigen2": "Omnigen2", "p-h3-image": "MiniMaxH3",
    "pid_": "PiD", "pixeldit": "PixelDiTT2I", "qwen_image_2.1": "QwenImage21", "qwen_image": "QwenImage",
    "wan_animate_2": "WAN_Animate2", "wan2.2_bernini": "WAN22_T2V", "wan21-14b-scail": "WAN21_SCAIL",
    "wan2.1_14b_scail_2": "WAN21_SCAIL2", "wan2.1_i2v": "WAN21_I2V", "wan2.1_t2v": "WAN21_T2V",
    "wan2.2_dancer": "WAN22_WanDancer", "wan2.2_": "WAN22_T2V", "zeta-chroma": "ZImagePixelSpace",
    "z_image": "ZImage",
}


@pytest.fixture(scope="module")
def comfy():
    with real_comfy("template-unit-input", "comfy.model_base", "comfy.model_sampling", "comfy.model_patcher",
                    "comfy.samplers", "comfy.supported_models") as (_ops, *modules):
        yield SimpleNamespace(**dict(zip(("base", "sampling", "patcher", "samplers", "models"), modules,
                                         strict=True)))


def _config(unet: str) -> str:
    found = [name for name in CONFIGS if unet.lower().startswith(name)]
    assert found, f"{unet}: add its ComfyUI configuration class to CONFIGS"
    return CONFIGS[max(found, key=len)]


def _wire(node: dict) -> dict | None:
    values = {key: value for key, value in node["inputs"].items() if key != "model"}
    kind = {"DGXMonarchModelSamplingSD3": "sd3", "DGXMonarchModelSamplingDiscrete": "discrete",
            "DGXMonarchModelSamplingAuraFlow": "aura_flow",
            "DGXMonarchModelSamplingMiniMaxH3": "minimax_h3"}.get(node["class_type"])
    return {"kind": kind, **values} if kind else None


def _source(graph: dict, node: dict, name: str) -> dict:
    return graph[str(node["inputs"][name][0])]


def _model(graph: dict, node: dict) -> tuple[str, dict | None]:
    """The file behind a model input and the sampling that reaches it; the last node on the way wins."""
    wire = None
    while "unet_name" not in node["inputs"]:
        wire = wire or _wire(node)
        node = _source(graph, node, "model")
    return node["inputs"]["unet_name"], wire


def _renders(path: Path) -> list[tuple[str, dict | None, str, object, int]]:
    """(file, sampling wire, sampler, scheduler or sigmas, steps) of each render a template makes."""
    graph = convert.convert(json.loads(path.read_text()), convert.repo_widget_names())
    found = []
    for node in graph.values():
        inputs = node["inputs"]
        if node["class_type"] == "DGXMonarchSamplerCustom":
            sigmas = _source(graph, node, "sigmas")
            # A width or height read off a wire comes from an Int node, or from the size of a loaded picture.
            schedule: object = {k: graph[v[0]]["inputs"].get("value", 1024) if isinstance(v, list) else v
                                for k, v in sigmas["inputs"].items()}
            if sigmas["class_type"] == "ManualSigmas":
                schedule = [float(value) for value in re.findall(r"[-+]?\d*\.?\d+", sigmas["inputs"]["sigmas"])]
            found.append((*_model(graph, _source(graph, node, "guider")),
                          _source(graph, node, "sampler")["inputs"]["sampler_name"], schedule, 0))
        elif "sampler_name" in inputs and "model" in inputs:
            found.append((*_model(graph, node), inputs["sampler_name"], inputs["scheduler"], inputs["steps"]))
    return found


def _sampling_of(comfy, unet: str, wire: dict | None):
    """What a Worker samples this file with, the template's node applied, and ComfyUI's own class for the file."""
    config = getattr(comfy.models, _config(unet))
    source = "".join(inspect.getsource(cls.get_model) for cls in config.__mro__ if "get_model" in vars(cls))
    base = getattr(comfy.base, re.search(r"model_base\.(\w+)\(", source).group(1))
    kind = inspect.signature(base.__init__).parameters["model_type"].default
    settings = SimpleNamespace(sampling_settings=dict(config.sampling_settings))
    model = torch.nn.Module()
    model.model_config, model.model_sampling = settings, comfy.base.model_sampling(settings, kind)
    cpu = torch.device("cpu")
    clone = sampling.model_sampling_render_clone(comfy.patcher.ModelPatcher(model, cpu, cpu), wire)
    return clone.get_model_object("model_sampling"), model.model_sampling


class _Exact:
    """The best possible network for that data, called as a sampler calls ComfyUI's guider.

    ``trained`` is ComfyUI's own class for the file: a network reads a timestep
    and answers as it was trained to, whatever a node puts on the model.
    """

    def __init__(self, comfy, model_sampling, trained):
        self.comfy, self.model_sampling, self.trained, self.sizes = comfy, model_sampling, trained, []
        self.inner_model = SimpleNamespace(model_sampling=model_sampling)
        self.model_patcher = SimpleNamespace(model=self.inner_model, get_model_object=lambda _name: model_sampling)
        self.cfg = 1.0

    def __call__(self, x, sigma, model_options=None, seed=None, **_kwargs):
        ms, own, shapes = self.model_sampling, self.trained, self.comfy.sampling
        seen, step = ms.calculate_input(sigma, x), ms.timestep(sigma)
        flow = isinstance(own, shapes.CONST)
        if flow:
            b = (step if isinstance(own, shapes.ModelSamplingFlux) else step / own.multiplier).view(-1, 1)
            a = 1 - b
        else:
            level = own.sigma(step.float()).view(-1, 1).to(seen)
            a, b = 1 / (1 + level**2).sqrt(), level / (1 + level**2).sqrt()
        power = a * a * SPREAD**2 + b * b
        self.sizes.append(float(seen.std() / power[0].sqrt()))
        clean = MEAN + a * SPREAD**2 / power * (seen - a * MEAN)
        noise = (seen - a * clean) / b
        answer = noise - clean if flow else a * noise - b * clean
        denoised = ms.calculate_denoised(sigma, answer, x)
        for hook in (model_options or {}).get("sampler_post_cfg_function", []):
            denoised = hook({"denoised": denoised, "uncond_denoised": denoised, "cond_denoised": denoised,
                             "sigma": sigma, "input": x, "model_options": model_options, "model": None,
                             "cond_scale": 1.0, "uncond": None, "cond": None})
        return denoised


def _sizes(comfy, unet, wire, sampler, schedule, steps) -> list[float]:
    """The size of the network's input at each call, in units of its size in training."""
    ms, trained = _sampling_of(comfy, unet, wire)
    if isinstance(schedule, dict):
        from comfy_extras.nodes_ideogram4 import Ideogram4Scheduler

        known = inspect.signature(Ideogram4Scheduler.execute).parameters  # ComfyUI 0.45.0 has no alpha
        sigmas = Ideogram4Scheduler.execute(**{k: v for k, v in schedule.items() if k in known}).result[0]
    elif isinstance(schedule, list):
        sigmas = torch.tensor(schedule)
    else:
        sigmas = comfy.samplers.calculate_sigmas(ms, schedule, steps)
    noise = torch.randn(2, 20000, generator=torch.Generator().manual_seed(7))
    network = _Exact(comfy, ms, trained)
    comfy.samplers.sampler_object(sampler).sample(
        network, sigmas, {"seed": 7, "model_options": {}}, None, noise, torch.zeros_like(noise), None, True)
    return network.sizes


@pytest.mark.parametrize("path", TEMPLATES, ids=lambda path: path.stem)
def test_the_network_sees_an_input_of_the_size_it_was_trained_on(comfy, path):
    renders = _renders(path)
    assert renders
    for render in renders:
        sizes = _sizes(comfy, *render)
        assert 0.5 < min(sizes) and max(sizes) < 1.1, (render, min(sizes), max(sizes))


@pytest.mark.parametrize("unet, wire, sampler, schedule", [
    ("CogVideoX_1_5_5b_T2V_bf16.safetensors", None, "euler", "simple"),
    ("CogVideoX_1_5_5b_T2V_bf16.safetensors", {"kind": "discrete", "sampling": "eps", "zsnr": False},
     "euler", "simple"),
    # The SD3 node reads Chroma's timesteps at a thousand times their size.
    ("Chroma1-HD-fp8mixed.safetensors", {"kind": "sd3", "shift": 1.0}, "euler", "beta"),
], ids=["no-node", "node-at-its-default", "wrong-multiplier"])
def test_the_check_sees_a_sampling_that_does_not_fit(comfy, unet, wire, sampler, schedule):
    sizes = _sizes(comfy, unet, wire, sampler, schedule, 26)
    assert not (0.5 < min(sizes) and max(sizes) < 1.1)
