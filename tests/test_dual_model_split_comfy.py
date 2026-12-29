"""Two models on cfg2, one a rank, against ComfyUI's own two-model guider on one GPU.

ComfyUI gives its first model both prompts, and an area that only the negative
has gets a second entry on the positive (comfy/samplers.py ``process_conds``).
Its second model is given the negative alone. Each test samples a small network
on the CPU with real ComfyUI, once as one GPU does and once as the two ranks do,
and the latents must be the same to the bit.

The comfy-canary job runs this file against ComfyUI master and the newest release.
"""
from __future__ import annotations

import sys
import threading
from types import ModuleType, SimpleNamespace

import pytest
import torch

from dgx_monarch.actor import dual_model_cfg
from rank_thread_helpers import take_torch_thread_count
from real_comfy_helpers import real_comfy

LATENT = (2, 4, 16, 24)


@pytest.fixture(scope="module")
def comfy():
    names = ("comfy.samplers", "comfy.model_base", "comfy.model_patcher", "comfy.latent_formats",
             "comfy.supported_models_base", "comfy.hooks", "comfy_extras.nodes_custom_sampler")
    with real_comfy("dual-model-split", *names) as (_ops, *modules):
        yield SimpleNamespace(**dict(zip((n.rpartition(".")[2] for n in names), modules, strict=True)))


class _Net(torch.nn.Module):
    """Every value it gives depends on the whole region it is shown, as a DiT's does."""

    dtype = torch.float32

    def __init__(self, gain: float):
        super().__init__()
        self.gain = torch.nn.Parameter(torch.tensor(gain), requires_grad=False)

    def forward(self, x, _timesteps, context=None, **_kwargs):
        text = 0.05 if context is None else context.flatten(1).mean(1).view(-1, 1, 1, 1)
        return self.gain * x + torch.tanh(x.flatten(1).std(1)).view(-1, 1, 1, 1) * 0.3 + text


def _patcher(comfy, gain):
    class Config(comfy.supported_models_base.BASE):
        sampling_settings = {"shift": 3.0}
        latent_format = comfy.latent_formats.Flux

    model = comfy.model_base.BaseModel(
        Config({"disable_unet_model_creation": True}), model_type=comfy.model_base.ModelType.FLOW)
    model.diffusion_model = _Net(gain)
    cpu = torch.device("cpu")
    return comfy.model_patcher.ModelPatcher(model, load_device=cpu, offload_device=cpu)


class _Pair:
    """The cfg group of two rank threads, of which one runs at a time."""

    def __init__(self, monkeypatch):
        self.turn, self.sent, self.ranks = threading.Condition(), [{}, {}], {}
        group = SimpleNamespace(all_gather=self.all_gather)
        for name in ("xfuser", "xfuser.core"):
            monkeypatch.setitem(sys.modules, name, ModuleType(name))
        monkeypatch.setitem(sys.modules, "xfuser.core.distributed", SimpleNamespace(get_cfg_group=lambda: group))
        monkeypatch.setattr(dual_model_cfg, "cfg_world", lambda: 2 if self.ranks else 1)
        monkeypatch.setattr(dual_model_cfg, "cfg_rank", lambda: self.ranks[threading.get_ident()])

    def all_gather(self, local, dim=0):
        rank = self.ranks[threading.get_ident()]
        step = len(self.sent[rank])
        self.sent[rank][step] = local.clone()
        self.turn.notify_all()
        assert self.turn.wait_for(lambda: step in self.sent[1 - rank], timeout=60), "the peer made no prediction"
        return torch.cat([self.sent[0][step], self.sent[1][step]], dim=dim)

    def run(self, render):
        out, failed = [None, None], []

        def body(rank):
            take_torch_thread_count()
            with self.turn:
                self.ranks[threading.get_ident()] = rank
                try:
                    out[rank] = render(rank)
                except BaseException as exc:
                    failed.append(exc)

        threads = [threading.Thread(target=body, args=(rank,)) for rank in (0, 1)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        if failed:
            raise failed[0]
        return out


def _cond(value, **extras):
    rows = torch.linspace(value, value + 0.3, 12).view(1, 3, 4)
    return [rows, extras]


def _area(*area):
    return {"area": area, "strength": 1.0, "set_area_to_bounds": False}


def _sample(comfy, guider):
    generator = torch.Generator().manual_seed(5)
    noise, latent = (torch.randn(LATENT, generator=generator) for _ in range(2))
    sampler = comfy.samplers.sampler_object("euler")
    return guider.sample(noise, latent, sampler, torch.tensor([0.9, 0.6, 0.3, 0.0]), seed=5)


def _both_ways(comfy, monkeypatch, positive, negative):
    """The latent of one GPU, and the two ranks' latents."""
    monkeypatch.setattr(dual_model_cfg, "_SPLIT_GUIDER_CLASS", None)  # bound to this ComfyUI import
    spec = {"kind": "dual_model", "positive": positive, "negative": negative, "cfg": 4.0}
    pair = _Pair(monkeypatch)
    one = _sample(comfy, dual_model_cfg.build_dual_model_guider(
        _patcher(comfy, 0.4), spec, _patcher(comfy, 0.7)))

    def render(rank):
        return _sample(comfy, dual_model_cfg.build_dual_model_guider(
            _patcher(comfy, (0.4, 0.7)[rank]), spec))

    return one, pair.run(render)


_LEFT, _INNER = _area(16, 12, 0, 0), _area(8, 8, 4, 2)
_MASK = torch.zeros(1, 16, 24)
_MASK[:, 4:12, 8:20] = 1.0
PROMPTS = {
    "no area": ([_cond(0.3)], [_cond(-0.2)]),
    "no negative": ([_cond(0.3, **_LEFT)], None),
    "area on the negative": ([_cond(0.3)], [_cond(-0.2, **_LEFT)]),
    "area on the positive": ([_cond(0.3, **_LEFT)], [_cond(-0.2)]),
    "negative inside the positive's area": (
        [_cond(0.3), _cond(0.5, **_LEFT)], [_cond(-0.2, **_INNER)]),
    "positive inside the negative's area": (
        [_cond(0.3), _cond(0.5, **_INNER)], [_cond(-0.2), _cond(-0.4, **_LEFT)]),
    "percent areas": (
        [_cond(0.3)], [_cond(-0.2), _cond(-0.4, **_area("percentage", 0.5, 0.25, 0.5, 0.25))]),
    "mask set to its bounds": (
        [_cond(0.3)], [_cond(-0.2), _cond(-0.4, mask=_MASK, set_area_to_bounds=True, mask_strength=0.7)]),
    "area for a part of the schedule": (
        [_cond(0.3)], [_cond(-0.2), _cond(-0.4, **_LEFT, start_percent=0.0, end_percent=0.4)]),
}


@pytest.mark.parametrize("name", PROMPTS)
def test_the_two_ranks_give_one_gpus_latent(comfy, monkeypatch, name):
    one, ranks = _both_ways(comfy, monkeypatch, *PROMPTS[name])
    assert torch.isfinite(one).all()
    for rank, latent in enumerate(ranks):
        assert torch.equal(latent, one), (rank, float((latent - one).abs().max()))


def _hook_lora(comfy, amount):
    hook = comfy.hooks.WeightHook()
    hook.weights, hook.need_weight_init = {"diffusion_model.gain": ("diff", (torch.tensor(amount),))}, False
    group = comfy.hooks.HookGroup()
    group.add(hook)
    return group


@pytest.mark.parametrize("sides", ["positive", "negative", "both"])
def test_a_hook_lora_reaches_the_model_it_reaches_on_one_gpu(comfy, monkeypatch, sides):
    """ComfyUI registers it on the first model only, so the negative's changes nothing."""
    plain, _ranks = _both_ways(comfy, monkeypatch, [_cond(0.3)], [_cond(-0.2)])
    hooked = [{"hooks": _hook_lora(comfy, amount)} if sides in (side, "both") else {}
              for side, amount in (("positive", 0.2), ("negative", 0.35))]
    one, ranks = _both_ways(comfy, monkeypatch, [_cond(0.3, **hooked[0])], [_cond(-0.2, **hooked[1])])
    assert torch.equal(one, plain) is (sides == "negative")
    assert all(torch.equal(latent, one) for latent in ranks)
