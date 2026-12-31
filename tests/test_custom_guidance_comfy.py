"""Stock Sampler Custom guidance, with CPU stand-ins for the fleet."""
from __future__ import annotations

import asyncio
import subprocess
import sys
from dataclasses import replace
from functools import partial
from types import SimpleNamespace

import cloudpickle
import pytest
import torch

from checkout_dir_helpers import require_comfy_dir
from comfy_version_helpers import AB3_RELEASE, skip_or_fail
from dgx_monarch import h3_rows, sample_deadline
from dgx_monarch.adapters import stream_rows
from dgx_monarch.adapters.base import UnsupportedModelError
from dgx_monarch.nodes import (
    auto_streams,
    common,
    guiders,
    h3_ring_pad,
    render_preflight,
    render_rows,
    sampler_wire,
    samplers,
)
from dgx_monarch.nodes.called_rows import CALLED_ROWS_METADATA_KEY
from dgx_monarch.refusal import RefusalClass, parse_refusal_tag
from dgx_monarch.topology import choose_auto_topology, topology_from_preset
from test_h3_context_windows_comfy import _patcher, _wire, comfy  # noqa: F401
from test_h3_ring_pad_preflight import _model, h3_checkpoint  # noqa: F401

EULER = ("euler_cfg_pp", "euler_ancestral_cfg_pp")
FORCED = (*EULER, "dpmpp_2s_ancestral_cfg_pp", "dpmpp_2m_cfg_pp", "res_multistep_cfg_pp",
          "res_multistep_ancestral_cfg_pp", "gradient_estimation_cfg_pp")


def _sampler(name):
    import comfy.samplers as stock
    from comfy_extras import nodes_advanced_samplers as advanced
    from comfy_extras import nodes_custom_sampler as custom

    if name == "alternative":
        return advanced.SamplerEulerCFGpp.execute("alternative")[0]
    if name == "options":
        return custom.SamplerEulerAncestralCFGPP.execute(.5, .25)[0]
    if name == "partial":
        return stock.KSAMPLER(partial(stock.sampler_object(EULER[1]).sampler_function, eta=0.))
    if name in ("bound", "overridden"):
        fn = stock.sampler_object("gradient_estimation").sampler_function
        return stock.KSAMPLER(partial(fn, cfg_pp=True), {"cfg_pp": False} if name == "overridden" else {})
    if name == "subclass":
        class Other(stock.KSAMPLER):
            pass

        return Other(stock.sampler_object(EULER[0]).sampler_function)
    if name == "same_name":
        def sample_euler_cfg_pp(*args, **kwargs):
            return stock.sampler_object("euler").sampler_function(*args, **kwargs)
        return stock.KSAMPLER(sample_euler_cfg_pp)
    if name == "override":
        sampler = stock.sampler_object(EULER[0])
        sampler.sample = stock.sampler_object("euler").sample
        return sampler
    return custom.KSamplerSelect.execute(name)[0]


def _capture(monkeypatch, sampler, *, kind="cfg", cfg=1., delayed=False, schedule=(.8, .4, 0.), preset="auto"):
    model = _model(4, preset)
    pos = [[torch.ones(1, 8, 8), {}]]
    neg = [[torch.ones(1, 9, 8), {"start_percent": .7} if delayed else {}]]
    if kind == "cfg":
        packet, = guiders.DGXMonarchCFGGuider().get_guider(model, pos, neg, cfg)
    elif kind == "basic":
        packet, = guiders.DGXMonarchBasicGuider().get_guider(model, pos)
    else:
        other = replace(model, slot="uncond", unet_name="negative.safetensors")
        packet, = guiders.DGXMonarchDualModelGuider().get_guider(model, pos, cfg, other, neg)
    calls = []

    def render(model, request, latent, cfg_value, steps_hint):
        calls.append((model, request, latent, cfg_value))
        return {"samples": latent["samples"]}

    monkeypatch.setattr(samplers, "run_render", render)
    monkeypatch.setattr(samplers.requeue_price, "price_cached_loader", lambda *args: None)
    source = {"samples": torch.zeros(1, 24, 1, 8, 8), render_preflight.CFG_KEEPS_UNCOND_METADATA_KEY: True}
    samplers.DGXMonarchSamplerCustom().sample(
        SimpleNamespace(seed=5), packet, sampler, torch.tensor(schedule), source)
    assert len(calls) == 1
    return calls[0]


@pytest.mark.parametrize("name", [*FORCED, "options", "partial", "alternative", "euler",
                                 "cfgpp_ud10_ab", "same_name", "override", "subclass", "bound", "overridden"])
@pytest.mark.parametrize("kind,delayed,cfg", [
    ("cfg", False, 1.), ("cfg", True, 1.), ("cfg", False, 2.), ("basic", False, 1.), ("dual", False, 1.)])
def test_custom_calls(comfy, monkeypatch, h3_checkpoint, name, kind, delayed, cfg):  # noqa: F811
    sampler = _sampler(name)
    preset = "auto"
    if kind == "dual" and _incompatible(name, (.8, .4, 0.)):
        with pytest.raises(UnsupportedModelError, match="CFG"):
            _capture(monkeypatch, sampler, kind=kind, cfg=cfg)
        # With split CFG the existing split refusal takes precedence in
        # run_render. Inspect the stamps at that boundary as before.
        preset = "uly2+cfg2"
    model, request, latent, value = _capture(monkeypatch, sampler, kind=kind, cfg=cfg,
                                             delayed=delayed, preset=preset)
    forced = name in (*FORCED, "options", "partial", "alternative", "bound")
    whole = kind == "cfg" and (cfg != 1. or forced) and not delayed
    assert render_rows.h3_calls_per_step(request, latent, value) == 1 + int(whole)
    if forced and kind == "cfg":
        assert h3_rows.rows_from_request(request, latent, image=True).text == 9
    monkeypatch.setattr(stream_rows, "unet_config", lambda path: {})
    monkeypatch.setattr(auto_streams, "header_heads", lambda path: (56,))
    tags = auto_streams.call_tags("fixture", "minimax_h3_image", tuple(latent["samples"].shape), 4,
                                 True, latent[CALLED_ROWS_METADATA_KEY])
    decision = choose_auto_topology("minimax_h3_image", "bf16", 1., 4, cfg_value=value,
                                    batch_size=1, **tags)
    assert decision.topology.describe() == ("uly2+ring2" if kind == "dual" else "uly4")
    assert ("pads to split 4 ways" in decision.reason) == whole  # only the negative's rows pad
    h3_checkpoint.family["name"] = "minimax_h3_image"
    ring = topology_from_preset("ring2", 2)
    if whole:
        with pytest.raises(UnsupportedModelError, match="negative") as caught:
            h3_ring_pad.preflight(model, request, latent, ring, 2, value)
        assert parse_refusal_tag(str(caught.value)).refusal_class == RefusalClass.PHYSICS
    else:
        h3_ring_pad.preflight(model, request, latent, ring, 2, value)
    assert render_preflight.latent_without_topology_metadata(latent).keys() == {"samples"}


def test_extra_node_wire(comfy, monkeypatch):  # noqa: F811
    import nodes

    comfy_dir = require_comfy_dir()
    path = comfy_dir / "comfy_extras" / "nodes_advanced_samplers.py"
    assert asyncio.run(nodes.load_custom_node(str(path), module_parent="comfy_extras"))
    module = sys.modules[str(path.with_suffix(""))]
    obj = module.SamplerEulerCFGpp.execute("alternative")[0]
    obj.inpaint_options = {"random": True}
    original = obj.sampler_function
    _, request, latent, value = _capture(monkeypatch, obj)

    def run(sampler):
        def model(x, t, model_options):
            assert model_options["disable_cfg1_optimization"]
            fn, = model_options["sampler_post_cfg_function"]
            return fn({"denoised": x * .625, "uncond_denoised": x * .25})

        return sampler.sampler_function(model, torch.ones(1, 2), torch.tensor([.8, .4, 0.]), disable=True)

    wire = cloudpickle.dumps((request["sampler_object"], run, run(obj)))
    code = """
import sys
sys.path.insert(0, sys.argv[1])
sys.argv = ["worker", "--cpu"]
import comfy.options
comfy.options.enable_args_parsing()
import cloudpickle
from comfy_extras import nodes_advanced_samplers as stock
sampler, run, expected = cloudpickle.loads(sys.stdin.buffer.read())
assert sampler.sampler_function is stock.sample_euler_pp
assert sampler.inpaint_options == {"random": True}
assert run(sampler).equal(expected)
"""
    subprocess.run([sys.executable, "-c", code, str(comfy_dir)], input=wire, check=True, timeout=90)
    assert render_rows.h3_calls_per_step(request, latent, value) == 2
    assert obj.sampler_function is original
    assert request["sampler_object"] is not obj
    assert request["sampler_object"].extra_options is obj.extra_options
    with monkeypatch.context() as local:
        local.setattr(module, "to_d", lambda *args: None)
        assert sampler_wire.custom_sampler_for_wire(obj) is obj
    with monkeypatch.context() as local:
        local.setattr(original.__wrapped__, "__defaults__", (None, None, False))
        assert sampler_wire.custom_sampler_for_wire(obj) is obj
    with monkeypatch.context() as local:
        cells = dict(zip(original.__code__.co_freevars, original.__closure__, strict=True))
        local.setattr(cells["func"], "cell_contents", lambda *args: None)
        assert sampler_wire.custom_sampler_for_wire(obj) is obj
    with monkeypatch.context() as local:
        local.setattr(cells["ctx_factory"].cell_contents.__self__, "changed", True, raising=False)
        assert sampler_wire.custom_sampler_for_wire(obj) is obj
    obj.sampler_function = partial(original, disable=True)
    assert sampler_wire.custom_sampler_for_wire(obj) is obj


def test_custom_deadline_and_auto_scope(comfy, monkeypatch, h3_checkpoint):  # noqa: F811
    model, request, latent, cfg = _capture(monkeypatch, _sampler("euler_cfg_pp"))
    monkeypatch.setattr(render_rows, "packed_rows_for_request", lambda *args: (200000, "minimax_h3"))
    expected = sample_deadline.sample_deadline(20, 200000, 2, source="minimax_h3", calls=2)
    assert render_rows.sample_deadline_s(model, request, latent, topology_from_preset("uly2", 2),
                                        20, cfg) == expected.seconds
    named = render_preflight.sampler_latent(latent, "euler_cfg_pp", calls=request["guider"], cfg_value=cfg)
    plain = render_preflight.sampler_latent(latent, "euler", calls=request["guider"], cfg_value=cfg)
    assert render_rows.h3_calls_per_step(request, plain, cfg) == 1
    _, zero, idle, _ = _capture(monkeypatch, _sampler("euler_cfg_pp"), schedule=(.8,))
    assert render_rows.h3_calls_per_step(zero, idle, cfg) == 1
    monkeypatch.setattr(stream_rows, "unet_config", lambda path: {"patch_size": 2})
    monkeypatch.setattr(auto_streams, "header_heads", lambda path: (24,))

    def flux(source):
        return auto_streams.call_tags("fixture", "flux", (1, 16, 128, 128), 4, False,
                                      source[CALLED_ROWS_METADATA_KEY])

    assert flux(latent) == flux(plain)
    assert flux(named) != flux(plain)

    def resolve(model, samples, cfg, world, **kw):
        return choose_auto_topology("krea2", "fp8", 1.5, world, cfg_value=cfg, batch_size=1,
                                    keeps_uncond=kw.get("keeps_uncond", False)).topology

    monkeypatch.setattr(common, "resolve_topology", resolve)
    assert common._resolve_topology_for_latent(model, named, cfg, 2).cfg == 2
    for world in (2, 3, 4):
        assert common._resolve_topology_for_latent(model, latent, cfg, world).cfg == 1


@pytest.mark.parametrize("name", [*EULER, "alternative", "euler", "cfgpp_ud10_ab"])
@pytest.mark.parametrize("start", [.1, .5, 1.])
def test_stock_selects_the_live_entries(comfy, monkeypatch, name, start):  # noqa: F811
    from dgx_monarch.actor.sampling import build_guider

    _, request, _, _ = _capture(monkeypatch, _sampler(name))
    patcher = _patcher(comfy)
    model = patcher.model
    model.model_sampling = SimpleNamespace(
        sigma_max=1., noise_scaling=lambda sigma, x, *args: x, inverse_noise_scaling=lambda sigma, x: x)
    model.current_patcher = SimpleNamespace(
        prepare_state=lambda *args: None, apply_hooks=lambda **kw: {}, get_free_memory=lambda device: 256)
    model.memory_required = lambda *args, **kw: 1
    calls = []

    def apply(x, t, c_crossattn, **kw):
        calls.append((round(float(t[0]), 2), c_crossattn.shape[1]))
        return x * .3 + .25

    def cond(n):
        return {"uuid": str(n), "model_conds": {"c_crossattn": comfy.conds.CONDRegular(torch.ones(1, n, 8))}}

    model.apply_model = apply
    guider = build_guider(patcher, request["guider"])
    guider.inner_model = model
    guider.conds = {"positive": [cond(8)], "negative": [{**cond(9), "timestep_start": start}]}
    x = torch.ones(1, 2, 2, 2)
    request["sampler_object"].sample(guider, request["sigmas"], {"seed": 5, "model_options": {}},
                                     None, x, torch.zeros_like(x), disable_pbar=True)
    expected = [t for t in (.8, .4) if t <= start] if name in (*EULER, "alternative") else []
    assert [t for t, n in calls if n == 9] == expected
    assert [t for t, n in calls if n == 8] == [.8, .4]


HOOK_ONLY = ("dpmpp_2m_cfg_pp", "res_multistep_cfg_pp", "res_multistep_ancestral_cfg_pp",
             "gradient_estimation_cfg_pp", "cfgpp_ud10_ab", "bound")
ALL_SAMPLERS = (*EULER, "partial", "options", *HOOK_ONLY, "dpmpp_2s_ancestral_cfg_pp",
                "alternative", "overridden", "euler", "same_name")


def _incompatible(name, schedule):
    if len(schedule) < 2:
        return False
    return name in HOOK_ONLY or (name in (*EULER, "options", "partial") and any(schedule[1:]))


@pytest.mark.parametrize("name", ALL_SAMPLERS)
@pytest.mark.parametrize("schedule", [(.8, .4, 0.), (.8, 0.), (.8,), (.8, .4)])
@pytest.mark.parametrize("kind,cfg", [("cfg", 1.), ("dual", 1.), ("dual", 2.)])
def test_stock_callback_contract(comfy, monkeypatch, name, schedule, kind, cfg):  # noqa: F811
    """Drive both stock guiders through a real sampler with a recording denoiser."""
    forced = name in (*FORCED, "alternative", "options", "partial", "bound")
    _check_stock_callback(comfy, monkeypatch, _sampler(name), schedule, kind, cfg,
                          forced, _incompatible(name, schedule))


def _check_stock_callback(stock_modules, monkeypatch, sampler, schedule, kind, cfg, forced, incompatible):
    import comfy.sampler_helpers as helpers
    import comfy.samplers as stock

    from dgx_monarch.actor import dual_model_cfg, sampling

    # Construct the stock probe separately from Monarch's early refusal.
    _, request, _, _ = _capture(monkeypatch, sampler, kind=kind, cfg=2., schedule=schedule)
    request["guider"]["cfg"] = cfg
    primary, other = _patcher(stock_modules), _patcher(stock_modules)
    for patcher in (primary, other):
        patcher.model.model_sampling = SimpleNamespace(
            sigma_max=1., noise_scaling=lambda sigma, x, *args: x, inverse_noise_scaling=lambda sigma, x: x)
    monkeypatch.setattr(dual_model_cfg, "_cfg_world_or_one", lambda: 1)
    guider = sampling.build_guider(primary, request["guider"], other if kind == "dual" else None)
    guider.conds = guider.original_conds
    calls = []
    hooks = []

    def calc(model, conds, x, *args, **kw):
        calls.append([c is not None for c in conds])
        return [x * .3 + .25 if c else torch.zeros_like(x) for c in conds]

    def hook(args):
        hooks.append(args["uncond_denoised"])
        return args["denoised"]

    def run(g, noise, latent, sampler, sigmas, *args, **kw):
        g.inner_model = primary.model
        if kind == "dual" and g.uncond_inner is not None:
            g._uncond_conds = g._uncond_neg
        options = {"seed": 5, "model_options": {"sampler_post_cfg_function": [hook]}}
        return sampler.sample(g, sigmas, options, None, noise, latent, disable_pbar=True)

    monkeypatch.setattr(stock, "calc_cond_batch", calc)
    monkeypatch.setattr(helpers, "prepare_sampling", lambda p, shape, c, opts: (p.model, c, []))
    monkeypatch.setattr(helpers, "cleanup_models", lambda *args: None)
    monkeypatch.setattr(other, "pre_run", lambda: None)
    monkeypatch.setattr(other, "cleanup", lambda: None)
    monkeypatch.setattr(stock.CFGGuider, "outer_sample", run)
    noise = torch.ones(1, 2, 2, 2)

    def sample():
        return guider.outer_sample(noise, torch.zeros_like(noise), request["sampler_object"],
                                   request["sigmas"], None, None, True, 5)

    skipped = kind == "dual" and cfg == 1.
    if skipped and incompatible:
        with pytest.raises(TypeError, match="NoneType"):
            sample()
    else:
        assert torch.isfinite(sample()).all()
    assert bool(calls) == (len(schedule) > 1)
    assert bool(hooks) == (bool(calls) and not skipped)
    if kind == "cfg" and calls:
        assert calls[0] == [True, forced]


@pytest.mark.parametrize("name", [*ALL_SAMPLERS, "override", "subclass"])
@pytest.mark.parametrize("schedule", [(.8, .4, 0.), (.8, 0.), (.8,), (.8, .4), (.8, 0., .4)])
def test_dual_guards(comfy, monkeypatch, name, schedule):  # noqa: F811
    from dgx_monarch.actor import partial_load_guard
    from test_rank_readiness import _ensure_ok, _run, _run_env, _worker

    sampler = _sampler(name)
    model, request, latent, _ = _capture(monkeypatch, sampler, kind="dual", cfg=2., schedule=schedule)
    request.update(model=model.request_dict(), latent=latent)
    request["guider"]["cfg"] = 1.
    votes = []
    loads = []
    protocol = _run_env(monkeypatch)

    def load(*args, **kw):
        loads.append(kw.get("slot"))
        return _ensure_ok(*args, **kw)

    monkeypatch.setattr(protocol.store_fsdp, "ensure", load)
    monkeypatch.setattr(partial_load_guard, "all_ranks_true", lambda flag: votes.append(flag) or flag)

    def worker_call(rank):
        worker = _worker(ulysses=2, rank=rank)
        worker.store.current = SimpleNamespace(family="minimax_h3")
        worker.store.uncond = SimpleNamespace(family="minimax_h3")
        return _run(protocol, worker, request)

    if _incompatible(name, schedule):
        with pytest.raises(UnsupportedModelError, match="CFG") as caught:
            _capture(monkeypatch, sampler, kind="dual", schedule=schedule)
        assert parse_refusal_tag(str(caught.value)).refusal_class == RefusalClass.PHYSICS
        for rank in (0, 1):
            with pytest.raises(UnsupportedModelError) as peer:
                worker_call(rank)
            assert str(peer.value) in str(caught.value)
        assert votes == [False, False]
        assert not loads
    else:
        _capture(monkeypatch, sampler, kind="dual", schedule=schedule)
        for rank in (0, 1):
            worker_call(rank)
        assert votes and all(votes)
        assert loads


def test_one_rank_missing_callback_vote(comfy, monkeypatch):  # noqa: F811
    from dgx_monarch.actor import partial_load_guard, rank_readiness
    from test_rank_readiness import _ensure_ok, _run, _run_env, _worker

    sampler = _sampler("euler_cfg_pp")
    model, request, latent, _ = _capture(monkeypatch, sampler, kind="dual", cfg=1. + 2e-9)
    request.update(model=model.request_dict(), latent=latent)
    with pytest.raises(UnsupportedModelError, match="CFG"):
        _capture(monkeypatch, sampler, kind="dual", cfg=1. + 5e-10)
    protocol = _run_env(monkeypatch)
    monkeypatch.setattr(protocol.store_fsdp, "ensure", _ensure_ok)
    votes = []
    monkeypatch.setattr(partial_load_guard, "all_ranks_true", lambda flag: votes.append(flag) or False)
    with pytest.raises(rank_readiness.PeerLoadFailureError):
        _run(protocol, _worker(ulysses=2, rank=0), request)
    assert votes == [True]


def test_failed_dual_step_votes_before_fsdp_load(comfy, monkeypatch):  # noqa: F811
    from dgx_monarch.actor import partial_load_guard, sample_fleet
    from test_rank_readiness import _run_env, _worker

    model, request, latent, _ = _capture(monkeypatch, _sampler("cfgpp_ud10_ab"), kind="dual", cfg=2.)
    request.update(model=model.request_dict(), latent=latent)
    request["guider"]["cfg"] = 1.
    protocol = _run_env(monkeypatch)
    votes = []
    monkeypatch.setattr(partial_load_guard, "vote_prepare_failed", votes.append)

    def forbidden(*args, **kwargs):
        pytest.fail("No rank may load or sample before the failed vote.")

    monkeypatch.setattr(protocol.store_fsdp, "ensure", forbidden)
    for rank in (0, 1):
        worker = _worker(ulysses=2, rank=rank, fsdp=True)
        with pytest.raises(UnsupportedModelError, match="cfgpp_ud10_ab"):
            sample_fleet.run_sample_in_fleet(
                worker, request, None, None, equalize_cond_lengths=forbidden,
                model_sampling_render_clone=forbidden, request_artifact_identity=forbidden,
                run_ksampler=forbidden, run_custom=forbidden, latent_signature=forbidden)
    assert votes == [False, False]


def test_setup_and_authorization_still_precede_guidance(comfy, monkeypatch):  # noqa: F811
    from dgx_monarch.actor import partial_load_guard, worker_env
    from test_rank_readiness import _run, _run_env, _worker

    model, request, latent, _ = _capture(monkeypatch, _sampler("euler_cfg_pp"), kind="dual", cfg=2.)
    request.update(model=model.request_dict(), latent=latent)
    request["guider"]["cfg"] = 1.
    protocol = _run_env(monkeypatch)
    votes = []
    monkeypatch.setattr(partial_load_guard, "all_ranks_true", lambda flag: votes.append(flag) or flag)

    def deny(*args):
        raise RuntimeError("not authorized")

    monkeypatch.setattr(worker_env, "verify_sample_artifact_authorization", deny)
    worker = _worker(ulysses=2)
    with pytest.raises(RuntimeError, match="not authorized"):
        _run(protocol, worker, request)
    worker._setup_key = None
    with pytest.raises(RuntimeError, match="sample before setup"):
        _run(protocol, worker, request)
    assert votes == [False, False]


SOLVERS = ("euler", "dpm_adaptive", "ab3", "override_dpm_adaptive", "override_ab3")
SCHEDULES = ((.8,), (.8, .8), (.8, .78))


def _solver_request(monkeypatch, solver, schedule, *, windows=False, text=False):
    """Exercise a stock instance whose public sample method delegates to another solver."""
    from comfy.samplers import KSAMPLER_NAMES, sampler_object
    from comfy_extras.nodes_custom_sampler import Noise_EmptyNoise

    name = solver.removeprefix("override_")
    if name == "ab3" and name not in KSAMPLER_NAMES:
        skip_or_fail(sys.modules["comfy.samplers"], "the AB3 sampler", AB3_RELEASE)
    target = sampler_object(name)
    sampler = target
    if name != solver:
        sampler = sampler_object("euler")
        sampler.sample = target.sample
    model = _model(1, "single") if windows == "single" else _model(2, "uly2") if windows == "uly2" else _model(2)
    other = None
    if windows:
        model = replace(model, context_windows=_wire(
            context_length=22, context_overlap=5, sequential_steps=1, carry_frames=5))
        other = replace(model, context_windows=None, slot="uncond", unet_name="second.safetensors")
    positive = [[torch.ones(1, 5, 40), {}]]
    negative = [[torch.zeros(1, 7, 40), {}]] if text or windows else None
    packet, = guiders.DGXMonarchDualModelGuider().get_guider(model, positive, 2., other, negative)
    source = {"samples": torch.zeros(1, 24, 8 if windows else 1, 4, 4)}
    calls = []

    def render(model, request, latent, **kwargs):
        calls.append(dict(request, model=model.request_dict(), latent=latent))
        return dict(source)

    monkeypatch.setattr(samplers, "run_render", render)
    samplers.DGXMonarchSamplerCustom().sample(Noise_EmptyNoise(), packet, sampler, torch.tensor(schedule), source)
    request, = calls
    return model, request


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("schedule", SCHEDULES)
@pytest.mark.parametrize("windows", [False, "single", "uly2"])
@pytest.mark.parametrize("side", ["driver", "worker"])
def test_model_call_preflight_respects_sample_override(comfy, monkeypatch, solver, schedule, windows, side):  # noqa: F811
    from dgx_monarch.actor import context_windows_render, model_sampling_render
    from dgx_monarch.nodes import model_patch_preflight as preflight

    model, request = _solver_request(monkeypatch, solver, schedule, windows=windows)
    family = "minimax_h3" if windows else "minimax_h3_image"
    monkeypatch.setattr(preflight, "_sniffed_family", lambda _: family)
    if side == "worker":
        request = cloudpickle.loads(cloudpickle.dumps(request))

    def check():
        if side == "driver":
            topo = (SimpleNamespace(ulysses=1, ring=1) if windows == "single"
                    else SimpleNamespace(ulysses=2, ring=1) if windows == "uly2" else SimpleNamespace())
            preflight.preflight_model_patches(model, topo, request)
        elif windows:
            context_windows_render.assert_sequential_supported(request)
            context_windows_render.assert_supported(request, family)
        else:
            model_sampling_render.assert_resident_supported(request, SimpleNamespace(family=family), None)

    if side == "worker" and windows and not context_windows_render.stock_takes_sequential(comfy.node):
        with pytest.raises(UnsupportedModelError, match="no sequential_steps input"):
            check()
    elif solver == "euler" and len(schedule) > 1:
        with pytest.raises(UnsupportedModelError, match="whole clip" if windows else "negative text"):
            check()
    else:
        check()


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("schedule", SCHEDULES)
@pytest.mark.parametrize("text", [False, True])
def test_solver_calls_after_transport(comfy, monkeypatch, solver, schedule, text):  # noqa: F811
    import comfy.sampler_helpers as helpers
    import comfy.supported_models as supported

    from dgx_monarch.actor import sampling

    _, request = _solver_request(monkeypatch, solver, schedule, text=text)
    request = cloudpickle.loads(cloudpickle.dumps(request))
    cpu = torch.device("cpu")
    config = supported.MiniMaxH3Image({"disable_unet_model_creation": True, "pdd_sigmas": [1., .8, 0.]})
    model = comfy.model_base.MiniMaxH3Image(config, device=cpu)
    model.diffusion_model = torch.nn.Identity()
    model.diffusion_model.dtype = torch.float32
    model.diffusion_model.preprocess_text_embeds = lambda x: x
    calls = []

    def denoise(x, t, c_concat, c_crossattn, *args, **kwargs):
        calls.append(c_crossattn.shape[1])
        return x * .5

    model._apply_model = denoise
    patcher = comfy.model_patcher.ModelPatcher(model, load_device=cpu, offload_device=cpu)
    monkeypatch.setattr(helpers, "prepare_sampling", lambda p, shape, conds, opts: (p.model, conds, []))
    monkeypatch.setattr(sampling, "_dp_info", lambda: (0, 1))
    monkeypatch.setattr(sampling, "is_result_leader", lambda: True)
    active = len(schedule) > 1 and (solver == "euler" or schedule[0] != schedule[1])
    if active and not text:
        with pytest.raises(UnsupportedModelError, match="negative text"):
            sampling.run_custom(patcher, request)
    else:
        result, _ = sampling.run_custom(patcher, request)
        assert torch.isfinite(result).all()
        assert set(calls) == ({5, 7} if active else set())


# The extra options of a KSAMPLER take precedence over partial keywords.
# None here means that the source does not supply a cfg_pp option.
CFG_PP_OPTIONS = [
    (None, True, True), (None, False, False), (None, 1, True), (None, 0, False),
    (1, None, True), (0, None, False), (True, 0, False), (False, 1, True),
    (1, False, False), (0, True, True), (None, .5, True), (None, 0., False),
]
OPTION_FUNCTIONS = ("sample_gradient_estimation", "res_multistep")


def _option_sampler(function, bound, option):
    from comfy.k_diffusion import sampling
    from comfy.samplers import KSAMPLER

    operation = getattr(sampling, function)
    if bound is not None:
        operation = partial(operation, cfg_pp=bound)
    return KSAMPLER(operation, {} if option is None else {"cfg_pp": option})


@pytest.mark.parametrize("function", OPTION_FUNCTIONS)
@pytest.mark.parametrize("bound,option,forced", CFG_PP_OPTIONS)
@pytest.mark.parametrize("schedule", [(.8, .4, 0.), (.8, 0.)])
@pytest.mark.parametrize("kind,cfg", [("cfg", 1.), ("dual", 1.), ("dual", 2.)])
def test_stock_cfg_pp_option_truth(comfy, monkeypatch, function, bound, option, forced, schedule, kind, cfg):  # noqa: F811
    """Probe the actual stock callback independently from the driver and Worker checks."""
    sampler = _option_sampler(function, bound, option)
    _check_stock_callback(comfy, monkeypatch, sampler, schedule, kind, cfg, forced, forced)


@pytest.mark.parametrize("function", OPTION_FUNCTIONS)
@pytest.mark.parametrize("bound,option,forced", CFG_PP_OPTIONS)
@pytest.mark.parametrize("schedule", [(.8, .4, 0.), (.8, 0.), (.8,)])
@pytest.mark.parametrize("site", ["ordinary", "dual_driver", "dual_worker"])
def test_cfg_pp_option_preflight(comfy, monkeypatch, function, bound, option, forced, schedule, site):  # noqa: F811
    from dgx_monarch.actor import partial_load_guard
    from test_rank_readiness import _ensure_ok, _run, _run_env, _worker

    sampler = _option_sampler(function, bound, option)
    active = forced and len(schedule) > 1
    if site == "ordinary":
        _, request, latent, cfg = _capture(monkeypatch, sampler, schedule=schedule)
        assert render_rows.h3_calls_per_step(request, latent, cfg) == 1 + int(active)
        assert h3_rows.rows_from_request(request, latent, image=True).text == (9 if active else 8)
        return
    if site == "dual_driver":
        if active:
            with pytest.raises(UnsupportedModelError, match="CFG"):
                _capture(monkeypatch, sampler, kind="dual", schedule=schedule)
        else:
            _capture(monkeypatch, sampler, kind="dual", schedule=schedule)
        return
    model, request, latent, _ = _capture(monkeypatch, sampler, kind="dual", cfg=2., schedule=schedule)
    request.update(model=model.request_dict(), latent=latent)
    request["guider"]["cfg"] = 1.
    request = cloudpickle.loads(cloudpickle.dumps(request))
    protocol = _run_env(monkeypatch)
    monkeypatch.setattr(protocol.store_fsdp, "ensure", _ensure_ok)
    votes = []
    monkeypatch.setattr(partial_load_guard, "all_ranks_true", lambda flag: votes.append(flag) or flag)
    worker = _worker(ulysses=2)
    if active:
        with pytest.raises(UnsupportedModelError, match="CFG"):
            _run(protocol, worker, request)
        assert votes == [False]
    else:
        _run(protocol, worker, request)
        assert votes and all(votes)


@pytest.mark.parametrize("function", OPTION_FUNCTIONS)
def test_cfg_pp_unknown_option_stays_with_stock(comfy, monkeypatch, function):  # noqa: F811
    class Unreadable(int):
        def __bool__(self):
            pytest.fail("Sampler preflight evaluated a user-defined flag")

    for value in (Unreadable(1), torch.tensor([1, 1]), torch.tensor(1), torch.empty((), device="meta")):
        for sampler in (_option_sampler(function, value, None), _option_sampler(function, None, value)):
            _, request, latent, cfg = _capture(monkeypatch, sampler)
            assert render_rows.h3_calls_per_step(request, latent, cfg) == 1
            _capture(monkeypatch, sampler, kind="dual")
    # Stock can still evaluate a scalar tensor at runtime. Preflight leaves
    # the option intact, even where a skipped callback will fail in stock.
    for kind in ("cfg", "dual"):
        sampler = _option_sampler(function, None, torch.tensor(1))
        _check_stock_callback(comfy, monkeypatch, sampler, (.8, 0.), kind, 1., True, True)


def test_dual_guider_negative_help_distinguishes_skipped_calls():
    negative = guiders.DGXMonarchDualModelGuider.INPUT_TYPES()["optional"]["negative"]
    help_text = negative[1]["tooltip"]
    assert "skip" in help_text.lower()
    assert "MiniMax H3" in help_text and "MiniMax-H3-Image" in help_text
    assert "empty" in help_text.lower()
