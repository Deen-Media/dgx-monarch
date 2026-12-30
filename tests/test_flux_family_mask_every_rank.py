"""What a sharded forward cannot apply refuses on every rank, before any runs.

ComfyUI's Apply Style Model node with strength_type attn_bias attaches an
attention mask to the one conditioning it receives, and the Flux family's
models (Chroma, Radiance, Flux, Flux 2, LongCat-Image) read it. No sharded
forward can apply it, so each refuses. On uly2+cfg2 the two cfg groups run
different prompts: a refusal in the forward alone stops the group whose prompt
carries the mask, while the other group waits at the cfg gather, and a class P
refusal tells the driver that every rank refused. So the driver reads both
prompts before dispatch, and every Worker rank reads them again before
sampling, which covers a checkpoint header the driver cannot read.

Without a cfg split every rank runs the same prompts, and the forward's own
guard refuses on all of them alike. There the scan leaves an entry that ComfyUI
may never run to that guard. A request that takes no step calls no model, so it
returns its latent on every topology.

References of the ``index_timestep_zero`` method on Flux, Flux 2, LongCat-Image
and Qwen-Image, and any text mask on Qwen-Image, take the same path, on the
driver and on the Worker.
"""
from __future__ import annotations

import sys
import types

import pytest
import torch

import test_flux_adapter as flux_test
from dgx_monarch.actor import sample_protocol
from dgx_monarch.adapters.base import InjectionContext, UnsupportedModelError
from dgx_monarch.adapters.flux_family import ChromaAdapter
from dgx_monarch.nodes import model_patch_preflight
from dgx_monarch.nodes.common import conditioning_for_wire
from dgx_monarch.refusal import RefusalClass, parse_leading_refusal_tag
from dgx_monarch.topology import topology_from_preset
from test_moss_image_attention_bias_preflight import SHARDED, STOCK_FORWARD, _sniff
from test_moss_image_attention_bias_worker import _Harness, _worker

FAMILIES = ("chroma", "flux", "flux2", "longcat")
TEXT, STYLE, GRID = 3, 2, (1, 1)


def _mask(strength: float = 0.5) -> torch.Tensor:
    """The mask Apply Style Model attaches: log(strength) from the text and the
    image rows to the style tokens, 0 elsewhere."""
    size = TEXT + STYLE + GRID[0] * GRID[1]
    mask = torch.zeros(1, size, size, dtype=torch.float16)
    bias = torch.log(torch.tensor([strength]))
    mask[:, :TEXT, TEXT:TEXT + STYLE] = bias
    mask[:, TEXT + STYLE:, TEXT:TEXT + STYLE] = bias
    return mask


def _prompt(**extras) -> list:
    return conditioning_for_wire([[torch.zeros(1, TEXT + STYLE, 8), extras]])


def _styled(strength: float = 0.5, **extras) -> list:
    return _prompt(attention_mask=_mask(strength), attention_mask_img_shape=GRID, **extras)


def _ksampler(positive=None, negative=None, cfg: float = 3.5) -> dict:
    return {"kind": "ksampler", "model": {"unet_name": "model.safetensors"}, "cfg": cfg,
            "sampler_name": "euler", "scheduler": "beta", "steps": 4,
            "positive": positive or _prompt(), "negative": negative or _prompt(),
            "latent": {"samples": torch.zeros(1, 4, 8, 8)}}


def _advanced(start: int, end: int | None = None, scheduler: str = "beta") -> dict:
    """KSampler Advanced with the mask on the positive, over 4 steps."""
    return _ksampler(positive=_styled()) | {
        "kind": "ksampler_advanced", "denoise": 1.0, "scheduler": scheduler,
        "advanced": {"add_noise": True, "start_at_step": start, "end_at_step": end,
                     "return_with_leftover_noise": False}}


def _custom(kind: str, positive=None, negative=None, cfg: float = 3.5) -> dict:
    guider = {"kind": kind, "positive": positive or _prompt()}
    if kind != "basic":
        guider |= {"negative": negative or _prompt(), "cfg": cfg}
    return {"kind": "custom", "model": {"unet_name": "model.safetensors"}, "guider": guider,
            "latent": {"samples": torch.zeros(1, 4, 8, 8)}}


# Where a prompt with the mask can sit. Every one of these reaches the model.
PLACES = {
    "positive": lambda: _ksampler(positive=_styled()),
    "negative": lambda: _ksampler(negative=_styled()),
    "both": lambda: _ksampler(_styled(), _styled()),
    "second-entry": lambda: _ksampler(positive=_prompt() + _styled()),
    "guider-positive": lambda: _custom("cfg", positive=_styled()),
    "guider-negative": lambda: _custom("cfg", negative=_styled()),
    "basic-guider": lambda: _custom("basic", positive=_styled()),
    "two-model-guider": lambda: _custom("dual_model", positive=_styled()),
}


def _assert_refusal(caught, family: str) -> None:
    text = str(caught.value)
    assert parse_leading_refusal_tag(text).refusal_class is RefusalClass.PHYSICS
    assert f"{family}: this render carries an effective attention mask" in text
    assert "topology cfg2 on two GPUs" in text and "gpus_per_host=1" in text
    assert text.endswith("See docs/TROUBLESHOOTING.md #77.")


@pytest.fixture
def harness(monkeypatch) -> _Harness:
    return _Harness(monkeypatch)


def _model():
    return types.SimpleNamespace(unet_name="model.safetensors")


def _drive(preset: str, request: dict) -> None:
    """The driver's checks of a request, with the header _sniff names."""
    model_patch_preflight.preflight_model_patches(
        _model(), {**SHARDED, **STOCK_FORWARD}[preset], request)


# --- Four ranks of uly2+cfg2 -----------------------------------------------------------


@pytest.mark.parametrize("side", ["positive", "negative"])
def test_all_four_ranks_refuse_a_mask_on_one_prompt_and_none_waits_at_the_cfg_gather(
        monkeypatch, side):
    """Ranks 0 and 1 run the positive, ranks 2 and 3 the negative, each through
    the real sharded Chroma forward's guard."""
    model = flux_test._FakeChromaDoubleBlockOnly()
    ChromaAdapter().inject_usp(model, InjectionContext(topology_sp=2, usp_attention=None))
    outcomes = []
    for rank in range(4):
        harness = _Harness(monkeypatch)

        def sample(_patcher, request, *_args, rank=rank, **_kwargs):
            extras = request["positive" if rank < 2 else "negative"][0][1]
            if "attention_mask" in extras:
                model.forward_orig(
                    torch.zeros(1, 1, 4), torch.zeros(1, 1, 3), torch.zeros(1, 5, 4),
                    torch.zeros(1, 5, 3), torch.zeros(1), guidance=torch.zeros(1),
                    attn_mask=extras["attention_mask"])
            outcomes.append("waits at the cfg gather")
            return torch.zeros(1, 2), None

        harness._sample = sample
        worker = _worker("uly2+cfg2", family="chroma")
        worker.rank = rank
        try:
            harness.run(worker, _ksampler(**{side: _styled()}))
        except UnsupportedModelError as exc:
            assert parse_leading_refusal_tag(str(exc)).refusal_class is RefusalClass.PHYSICS
            outcomes.append("refused before sampling" if not harness.clones else "refused in its forward")
    assert outcomes == ["refused before sampling"] * 4


# --- Every place, every family, both sides -----------------------------------------------


@pytest.mark.parametrize("place", sorted(PLACES))
@pytest.mark.parametrize("preset", sorted(SHARDED))
def test_every_worker_rank_refuses_before_sampling(harness, preset, place):
    with pytest.raises(UnsupportedModelError) as caught:
        harness.run(_worker(preset, family="chroma"), PLACES[place]())
    _assert_refusal(caught, "chroma")
    assert harness.clones == [] and harness.sampled == []


@pytest.mark.parametrize("place", sorted(PLACES))
@pytest.mark.parametrize("preset", sorted(SHARDED))
def test_the_driver_refuses_before_dispatch(monkeypatch, preset, place):
    _sniff(monkeypatch, "chroma")
    with pytest.raises(UnsupportedModelError) as caught:
        _drive(preset, PLACES[place]())
    _assert_refusal(caught, "chroma")


@pytest.mark.parametrize("family", FAMILIES)
def test_each_family_that_reads_the_mask_refuses_on_both_sides_with_one_text(
        monkeypatch, harness, family):
    request = _ksampler(negative=_styled())
    with pytest.raises(UnsupportedModelError) as worker:
        harness.run(_worker("uly2+cfg2", family=family), request)
    _assert_refusal(worker, family)
    _sniff(monkeypatch, family)
    with pytest.raises(UnsupportedModelError) as driver:
        _drive("uly2+cfg2", request)
    assert str(driver.value) == str(worker.value)


@pytest.mark.parametrize("family", ["flux", "flux2", "longcat"])
def test_the_flux_forward_guard_gives_the_same_class_p_text(monkeypatch, family):
    """What the scan leaves to the forward every rank meets alike, so its
    refusal carries the class and the driver keeps the fleet."""
    from dgx_monarch.adapters import ADAPTERS

    for name in ("comfy", "comfy.ldm", "comfy.ldm.flux", "comfy.ldm.flux.layers"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    sys.modules["comfy.ldm.flux.layers"].timestep_embedding = None  # imported before the guard, never called
    adapter = next(a for a in ADAPTERS if a.family == family)
    model = flux_test._FakeChromaDoubleBlockOnly()
    adapter.inject_usp(model, InjectionContext(topology_sp=2, usp_attention=None))
    with pytest.raises(UnsupportedModelError) as caught:
        model.forward_orig(
            torch.zeros(1, 1, 4), torch.zeros(1, 1, 3), torch.zeros(1, 5, 4),
            torch.zeros(1, 5, 3), torch.zeros(1), None, attn_mask=_mask())
    _assert_refusal(caught, family)


# --- What must still render -----------------------------------------------------------------


PASSES = {
    # A strength of 1.0 attaches zeros to an entry that already had a mask.
    "all-zero": lambda: _ksampler(_styled(1.0), _styled(1.0)),
    "all-true": lambda: _ksampler(positive=_prompt(
        attention_mask=torch.ones(1, 6, 6, dtype=torch.bool), attention_mask_img_shape=GRID)),
    # A text encoder's keep-mask, which ComfyUI does not hand this family.
    "keep-mask": lambda: _ksampler(positive=_prompt(attention_mask=torch.tensor([[1, 1, 1, 0, 0]]))),
    "no-mask": _ksampler,
    "not-a-list": lambda: _ksampler(positive="attention_mask"),
    "entry-without-extras": lambda: _ksampler(positive=[[torch.zeros(1, 5, 8)]]),
}


@pytest.mark.parametrize("name", sorted(PASSES))
@pytest.mark.parametrize("preset", ["uly2", "uly2+cfg2"])
def test_a_request_without_an_effective_mask_renders(monkeypatch, harness, preset, name):
    request = PASSES[name]()
    harness.run(_worker(preset, family="chroma"), request)
    assert harness.sampled == [request]
    _sniff(monkeypatch, "chroma")
    _drive(preset, request)


@pytest.mark.parametrize("preset", sorted(STOCK_FORWARD))
def test_a_topology_that_runs_comfyuis_forward_renders_with_the_mask(monkeypatch, harness, preset):
    request = _ksampler(_styled(), _styled())
    harness.run(_worker(preset, family="chroma"), request)
    assert harness.sampled == [request]
    _sniff(monkeypatch, "chroma")
    _drive(preset, request)


@pytest.mark.parametrize("family", ["krea2", "hunyuan", None])
def test_another_family_renders(harness, family):
    """ComfyUI reads these two keys together for the Flux family alone."""
    request = _ksampler(negative=_styled())
    harness.run(_worker("uly2+cfg2", family=family), request)
    assert harness.sampled == [request]


# ComfyUI returns the latent of each of these without a model call.
NO_STEP = {
    "one-sigma": lambda: _custom("cfg", positive=_styled()) | {"sigmas": torch.tensor([0.7])},
    "denoise-zero": lambda: _ksampler(positive=_styled()) | {"denoise": 0.0},
    "start-at-the-last-step": lambda: _advanced(4),
    "start-past-the-last-step": lambda: _advanced(9, 20),
    "start-at-its-own-end": lambda: _advanced(2, 2),
    "start-at-its-own-end-of-any-schedule": lambda: _advanced(5, 5, "ddim_uniform"),
}
# The nearest requests that do take a step.
ONE_STEP = {
    "two-sigmas": lambda: _custom("cfg", positive=_styled()) | {"sigmas": torch.tensor([0.7, 0.0])},
    "small-denoise": lambda: _ksampler(positive=_styled()) | {"denoise": 0.01},
    "last-step": lambda: _advanced(3),
    "one-step-stage": lambda: _advanced(1, 2),
    "last-step-of-any-schedule": lambda: _advanced(3, None, "ddim_uniform"),
}


@pytest.mark.parametrize("name", sorted(NO_STEP))
@pytest.mark.parametrize("preset", ["uly2", "uly2+cfg2"])
def test_a_request_that_takes_no_step_returns_its_latent(monkeypatch, harness, preset, name):
    request = NO_STEP[name]()
    harness.run(_worker(preset, family="chroma"), request)
    assert harness.sampled == [request]
    _sniff(monkeypatch, "chroma")
    _drive(preset, request)


@pytest.mark.parametrize("name", sorted(ONE_STEP))
@pytest.mark.parametrize("preset", ["uly2", "uly2+cfg2"])
def test_a_request_that_takes_one_step_refuses(monkeypatch, harness, preset, name):
    request = ONE_STEP[name]()
    with pytest.raises(UnsupportedModelError) as caught:
        harness.run(_worker(preset, family="chroma"), request)
    _assert_refusal(caught, "chroma")
    _sniff(monkeypatch, "chroma")
    with pytest.raises(UnsupportedModelError) as caught:
        _drive(preset, request)
    _assert_refusal(caught, "chroma")


# An entry ComfyUI may never call the model on, or a request that may take no step.
DOUBTS = {
    "negative-at-cfg-one": lambda: _ksampler(negative=_styled(), cfg=1.0),
    "guider-negative-at-cfg-one": lambda: _custom("cfg", negative=_styled(), cfg=1.0),
    "two-model-negative": lambda: _custom("dual_model", negative=_styled()),
    "step-window": lambda: _ksampler(positive=_prompt() + _styled(start_percent=0.0, end_percent=0.1)),
    "hook-window": lambda: _ksampler(positive=_prompt() + _styled(clip_start_percent=0.9)),
    "default-entry": lambda: _ksampler(positive=_prompt() + _styled(default=True)),
    # ddim_uniform can give more steps than asked, and nothing is known of another pack's scheduler.
    "start-past-the-steps-asked": lambda: _advanced(4, None, "ddim_uniform"),
    "start-past-the-steps-asked-of-an-unknown-scheduler": lambda: _advanced(4, None, "another_pack"),
}


@pytest.mark.parametrize("name", sorted(DOUBTS))
def test_an_entry_that_may_never_run_is_left_to_the_forward_without_a_cfg_split(
        monkeypatch, harness, name):
    """uly2 renders such a request where ComfyUI never calls the model on the
    entry. Where it does, both ranks refuse alike in the forward."""
    request = DOUBTS[name]()
    harness.run(_worker("uly2", family="chroma"), request)
    assert harness.sampled == [request]
    _sniff(monkeypatch, "chroma")
    _drive("uly2", request)


@pytest.mark.parametrize("name", sorted(DOUBTS))
def test_the_same_entry_refuses_every_rank_where_cfg_splits_the_prompts(harness, name):
    """One cfg group alone could meet it there, with the other at the cfg gather."""
    with pytest.raises(UnsupportedModelError) as caught:
        harness.run(_worker("uly2+cfg2", family="chroma"), DOUBTS[name]())
    _assert_refusal(caught, "chroma")
    assert harness.sampled == []


class _UnreadableMask(torch.Tensor):
    def any(self, *args, **kwargs):
        raise RuntimeError("this mask cannot be read")


def test_an_unreadable_mask_refuses_only_where_cfg_splits_the_prompts(harness):
    extras = {"attention_mask": torch.zeros(1, 6, 6).as_subclass(_UnreadableMask),
              "attention_mask_img_shape": GRID}
    request = _ksampler(negative=[[torch.zeros(1, 5, 8), extras]])
    harness.run(_worker("uly2", family="chroma"), request)
    assert len(harness.sampled) == 1
    with pytest.raises(UnsupportedModelError) as caught:
        harness.run(_worker("uly2+cfg2", family="chroma"), request)
    _assert_refusal(caught, "chroma")


# --- The driver's own limits ---------------------------------------------------------------


def test_the_driver_reads_no_header_for_a_request_without_the_mask(monkeypatch):
    calls = _sniff(monkeypatch, "chroma")
    model_patch_preflight.preflight_effective_mask(_model(), SHARDED["uly2+cfg2"], _ksampler())
    model_patch_preflight.preflight_effective_mask(
        _model(), STOCK_FORWARD["cfg2"], _ksampler(_styled(), _styled()))
    assert calls == []


def test_a_header_the_driver_cannot_read_passes_and_the_worker_refuses(monkeypatch, harness):
    from dgx_monarch.adapters import detect

    _sniff(monkeypatch, "chroma")

    def unreadable(_path):
        raise OSError("gone")

    monkeypatch.setattr(detect, "sniff_checkpoint", unreadable)
    request = _ksampler(negative=_styled())
    _drive("uly2+cfg2", request)
    with pytest.raises(UnsupportedModelError) as caught:
        harness.run(_worker("uly2+cfg2", family="chroma"), request)
    _assert_refusal(caught, "chroma")


def test_the_driver_refuses_before_any_worker_call(monkeypatch):
    from dgx_monarch.nodes import common, render_submit
    from dgx_monarch.nodes.submit_guard import SubmitRenderGuard

    _sniff(monkeypatch, "chroma")
    topology = topology_from_preset("uly2+cfg2", 4)

    def dispatched(*_args, **_kwargs):
        pytest.fail("no Worker call may run when the driver refuses")

    for name in ("prepare_sample", "submit_sample", "ensure_request_setup"):
        monkeypatch.setattr(render_submit.mesh_setup, name, dispatched, raising=False)
    handle = types.SimpleNamespace(world=4, request_setup=dispatched)
    mesh = types.SimpleNamespace(handle=handle, topology_preset="uly2+cfg2", attention="auto", world=4)
    model = types.SimpleNamespace(mesh=mesh, unet_name="model.safetensors", options={})
    monkeypatch.setattr(common, "_bind_packed_render_model", lambda model, latent, cfg: (model, None))
    monkeypatch.setattr(render_submit, "model_for_request", lambda model, request: model)
    monkeypatch.setattr(common, "ensure_live", lambda handle: handle)
    monkeypatch.setattr(common, "_resolve_topology_for_latent",
                        lambda model, latent, cfg, world: (topology, False, "preset: uly2+cfg2"))
    request = _ksampler(negative=_styled())
    del request["model"], request["latent"]
    with pytest.raises(UnsupportedModelError) as caught:
        render_submit._submit_render_guarded(
            model, request, {"samples": None}, cfg_value=3.5, steps_hint=4, seq=0, depth=1,
            progress_on_step=None, handoff=None, guard=SubmitRenderGuard())
    _assert_refusal(caught, "chroma")


def test_the_worker_reads_the_request_beside_its_other_two_scans():
    """Inside the section every rank enters after the readiness exchange."""
    import ast
    import inspect

    run = ast.parse(inspect.getsource(sample_protocol.run_sample))
    section, = [node for node in ast.walk(run) if isinstance(node, ast.With)
                and ast.unparse(node.items[0].context_expr).startswith("sample_adoption.agreement(")]
    calls = [ast.unparse(node.value.func) for node in section.body
             if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call)]
    assert calls == ["refuse_moss_image_attention_bias", "refuse_unproven_views", "refuse_unshardable_render"]


# --- References that mark a span of the image's tokens, and Qwen-Image's masks ----------------

SPAN_FAMILIES = ("flux", "flux2", "longcat", "qwen_image")
ZERO = "index_timestep_zero"


def _referenced(method: str | None = ZERO, **extras) -> list:
    named = {} if method is None else {"reference_latents_method": method}
    return _prompt(reference_latents=[torch.zeros(1, 4, 8, 8)], **named, **extras)


def _masked() -> list:
    """A text mask without the image shape beside it, as a Qwen-Image encoder ships one."""
    return _prompt(attention_mask=torch.ones(1, TEXT + STYLE))


def _assert_other_refusal(caught, text: str) -> None:
    assert parse_leading_refusal_tag(str(caught.value)).refusal_class is RefusalClass.PHYSICS
    assert text in str(caught.value) and "gpus_per_host=1" in str(caught.value)


@pytest.mark.parametrize("side", ["positive", "negative"])
@pytest.mark.parametrize("preset", sorted(SHARDED))
@pytest.mark.parametrize("family", SPAN_FAMILIES)
def test_every_rank_refuses_references_that_mark_a_span_before_sampling(harness, family, preset, side):
    request = _ksampler(**{side: _referenced()})
    with pytest.raises(UnsupportedModelError) as caught:
        harness.run(_worker(preset, family=family), request)
    _assert_other_refusal(caught, f"{family}: reference latents use the 'index_timestep_zero' method")
    assert harness.clones == [] and harness.sampled == []


@pytest.mark.parametrize("side", ["positive", "negative"])
@pytest.mark.parametrize("preset", sorted(SHARDED))
@pytest.mark.parametrize("family", SPAN_FAMILIES)
def test_the_driver_refuses_marked_references_before_dispatch(monkeypatch, family, preset, side):
    _sniff(monkeypatch, family)
    with pytest.raises(UnsupportedModelError) as caught:
        _drive(preset, _ksampler(**{side: _referenced()}))
    _assert_other_refusal(caught, f"{family}: reference latents use the 'index_timestep_zero' method")


@pytest.mark.parametrize("side", ["positive", "negative"])
def test_the_driver_refuses_a_qwen_image_mask_before_dispatch(monkeypatch, side):
    _sniff(monkeypatch, "qwen_image")
    with pytest.raises(UnsupportedModelError) as caught:
        _drive("uly2+cfg2", _ksampler(**{side: _masked()}))
    _assert_other_refusal(caught, "qwen_image: this render's conditioning carries an attention mask")


@pytest.mark.parametrize("edit_2511", [True, False])
def test_the_driver_takes_the_files_method_for_references_that_name_none(monkeypatch, edit_2511):
    """A Qwen-Image-Edit 2511 file says so by a key, which ComfyUI's detection reads too."""
    from dgx_monarch.adapters import detect

    _sniff(monkeypatch, "qwen_image")
    keys = {"model.diffusion_model.img_in.weight"} | (
        {"model.diffusion_model.__index_timestep_zero__"} if edit_2511 else set())
    monkeypatch.setattr(detect, "read_safetensors_keys", lambda _path: (keys, {}))
    _drive("uly2+cfg2", _ksampler(positive=_referenced("index")))
    unnamed = _ksampler(positive=_referenced(None))
    if not edit_2511:
        _drive("uly2+cfg2", unnamed)
        return
    with pytest.raises(UnsupportedModelError) as caught:
        _drive("uly2+cfg2", unnamed)
    _assert_other_refusal(caught, "'index_timestep_zero' method")


def test_a_file_whose_keys_cannot_be_read_passes_the_driver(monkeypatch):
    """Every Worker rank asks its loaded model for the method."""
    from dgx_monarch.adapters import detect

    _sniff(monkeypatch, "qwen_image")

    def unreadable(_path):
        raise OSError("gone")

    monkeypatch.setattr(detect, "read_safetensors_keys", unreadable)
    _drive("uly2+cfg2", _ksampler(positive=_referenced(None)))


@pytest.mark.parametrize("side", ["positive", "negative"])
def test_every_rank_refuses_a_qwen_image_mask_before_sampling(harness, side):
    with pytest.raises(UnsupportedModelError) as caught:
        harness.run(_worker("uly2+cfg2", family="qwen_image"), _ksampler(**{side: _masked()}))
    _assert_other_refusal(caught, "qwen_image: this render's conditioning carries an attention mask")
    assert harness.clones == [] and harness.sampled == []


@pytest.mark.parametrize(("family", "holder"), [("qwen_image", "itself"), ("flux2", "params")])
def test_references_that_name_no_method_take_the_loaded_models(monkeypatch, harness, family, holder):
    """A Qwen-Image-Edit 2511 file sets the method on the model, and Flux holds it in its params."""
    model = torch.nn.Module()
    if holder == "itself":
        model.default_ref_method = ZERO
    else:
        model.params = types.SimpleNamespace(default_ref_method=ZERO)
    patcher = types.SimpleNamespace(model=types.SimpleNamespace(diffusion_model=model), object_patches={})
    monkeypatch.setattr(sample_protocol.store_fsdp, "ensure", lambda *_args, **_kwargs: (patcher, "hot"))
    named = _ksampler(positive=_referenced("index"))
    harness.run(_worker("uly2", family=family), named)
    assert harness.sampled == [named]
    with pytest.raises(UnsupportedModelError) as caught:
        harness.run(_worker("uly2", family=family), _ksampler(positive=_referenced(None)))
    _assert_other_refusal(caught, "'index_timestep_zero' method")


@pytest.mark.parametrize(("family", "preset", "request_of"), [
    ("flux2", "uly2+cfg2", lambda: _ksampler(positive=_referenced("offset"))),
    ("flux2", "uly2+cfg2", lambda: _ksampler(positive=_referenced(None))),
    ("flux2", "uly2+cfg2", lambda: _ksampler(positive=_prompt(reference_latents=[], reference_latents_method=ZERO))),
    ("flux2", "uly2+cfg2", lambda: _ksampler(positive=_prompt(reference_latents_method=ZERO))),
    ("chroma", "uly2+cfg2", lambda: _ksampler(positive=_referenced())),   # its forward reads no reference
    ("flux2", "uly2", lambda: _ksampler(negative=_referenced(), cfg=1.0)),
    ("flux2", "uly2", lambda: _ksampler(positive=_referenced()) | {"denoise": 0.0}),
    ("qwen_image", "cfg2", lambda: _ksampler(_referenced(), _masked())),
    ("flux2", "single", lambda: _ksampler(positive=_referenced())),
])
def test_a_request_the_forward_can_run_renders_with_its_references(monkeypatch, harness, family, preset, request_of):
    request = request_of()
    _sniff(monkeypatch, family)
    _drive(preset, request)
    harness.run(_worker(preset, family=family), request)
    assert harness.sampled == [request]


@pytest.mark.parametrize("family", ["flux", "flux2", "longcat"])
def test_the_flux_forward_refuses_a_marked_span_with_the_same_text(monkeypatch, harness, family):
    from dgx_monarch.adapters import ADAPTERS

    for name in ("comfy", "comfy.ldm", "comfy.ldm.flux", "comfy.ldm.flux.layers"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    sys.modules["comfy.ldm.flux.layers"].timestep_embedding = None  # imported before the guard, never called
    adapter = next(a for a in ADAPTERS if a.family == family)
    model = flux_test._FakeChromaDoubleBlockOnly()
    adapter.inject_usp(model, InjectionContext(topology_sp=2, usp_attention=None))
    with pytest.raises(UnsupportedModelError) as forward:
        model.forward_orig(
            torch.zeros(1, 2, 4), torch.zeros(1, 2, 3), torch.zeros(1, 5, 4),
            torch.zeros(1, 5, 3), torch.zeros(1), None, timestep_zero_index=[[1, 2]])
    with pytest.raises(UnsupportedModelError) as scan:
        harness.run(_worker("uly2", family=family), _ksampler(positive=_referenced()))
    assert str(forward.value) == str(scan.value)


def test_the_header_is_worth_reading_only_for_what_some_family_refuses():
    """The driver asks this before it reads a checkpoint's header for the family."""
    from dgx_monarch.adapters.flux_shared import may_be_unshardable

    for prompt, worth in ((_styled(), True), (_masked(), True), (_referenced(), True), (_referenced(None), True),
                          (_referenced("index"), False), (_prompt(), False)):
        assert may_be_unshardable(SHARDED["uly2+cfg2"], _ksampler(negative=prompt)) is worth
        assert not may_be_unshardable(STOCK_FORWARD["cfg2"], _ksampler(negative=prompt))
