"""cfg2 on the four families that pad and read a ControlNet: one GPU's numbers for unequal prompts.

ComfyUI runs a ControlNet before the model call, on that call's own text
(comfy/samplers.py ``_calc_cond_batch``, comfy/controlnet.py ``get_control``).
A family's cfg-pad forward cuts the Worker's pad rows off the model's text,
but nothing cuts them off the text the ControlNet reads, and most ControlNets
take no text mask. So a pair with a ControlNet is not padded
(actor/sampling.equalize_cond_lengths): each rank runs ComfyUI's own call for
its prompt, and the ControlNet reads that prompt's rows alone.

The four families here are the ones that pad and whose ComfyUI forward adds a
ControlNet's output. Each runs under a small ControlNet that attends the
prompt; Chroma and Qwen-Image also run under the control models ComfyUI has
for them. The harness is tests/test_cfg2_unequal_pairs_comfy.py's.

Two combined prompts of different length, against a negative of the same two
lengths, are not padded with or without a ControlNet: ComfyUI makes one call a
length, each a prompt with its negative, and the ranks split both. The last
tests run such lists on Linears that read one peak over ComfyUI's whole call,
as an NVFP4 file without a static input scale does.
"""
from __future__ import annotations

import importlib
import threading
import types

import pytest
import torch

import test_cfg2_unequal_pairs_comfy as pairs
from dgx_monarch.actor.sampling import equalize_cond_lengths
from dgx_monarch.adapters import (
    adapter_for,
    cfg_dispatch,
    cfg_pad_rows,
    cfg_parallel,
    cfg_scale_calls,
    quant_activation_scale,
)
from pad_rows_comfy_helpers import fill_parameters, same
from real_comfy_helpers import real_comfy

HIDDEN, HEADS = 32, 2
_FLUX = {"context_in_dim": pairs.TEXT_DIM, "hidden_size": HIDDEN, "mlp_ratio": 2.0,
         "num_heads": HEADS, "depth": 1, "depth_single_blocks": 1, "axes_dim": [4, 6, 6], "theta": 10000,
         "patch_size": 2, "qkv_bias": True, "txt_ids_dims": [], "vec_in_dim": 8}
_QWEN = {"patch_size": 2, "in_channels": 64, "out_channels": 16, "num_layers": 2, "attention_head_dim": 16,
         "num_attention_heads": HEADS, "joint_attention_dim": pairs.TEXT_DIM, "axes_dims_rope": (4, 6, 6)}
# Each family's toy dimensions, its registry name, one latent's shape, and the
# patch its forward cuts the latent into (a token's latent rows and columns).
MODELS = {
    "Chroma": ({**_FLUX, "image_model": "chroma", "in_channels": 64, "out_channels": 64, "in_dim": 64,
                "out_dim": HIDDEN, "hidden_dim": 16, "n_layers": 1}, "chroma", (16, 6, 8), 2),
    "QwenImage": ({**_QWEN, "image_model": "qwen_image", "pooled_projection_dim": 8},
                  "qwen_image", (16, 1, 6, 8), 2),
    "MageFlow": ({"image_model": "mage_flow", "in_channels": 128, "out_channels": 128, "num_layers": 2,
                  "attention_head_dim": 16, "num_attention_heads": HEADS,
                  "joint_attention_dim": pairs.TEXT_DIM, "axes_dims_rope": (4, 6, 6)},
                 "mage_flow", (128, 3, 4), 1),
    "Lens": ({"image_model": "lens", "patch_size": 2, "in_channels": 128, "out_channels": 32, "num_layers": 2,
              "attention_head_dim": 16, "num_attention_heads": HEADS, "enc_hidden_dim": pairs.TEXT_DIM // 2,
              "axes_dims_rope": (4, 6, 6), "selected_layer_index": (0, 1),
              "multi_layer_encoder_feature": True}, "lens", (128, 3, 4), 1),
}


@pytest.fixture(scope="module")
def comfy():
    with real_comfy("cfg2-control-pairs", "comfy.model_base", "comfy.supported_models", "comfy.samplers",
                    "comfy.sampler_helpers", "comfy.model_patcher", "comfy.hooks", "comfy.controlnet",
                    ) as (_ops, *modules):
        yield modules


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    """One CPU thread, and what the pad records of a render left as it was found."""
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    for name, entry in MODELS.items():
        monkeypatch.setitem(pairs.MODELS, name, entry[:3])
    cfg_pad_rows.record_render(None)
    yield
    cfg_pad_rows.record_render(None)
    torch.set_num_threads(threads)


class _AttendsTheText(torch.nn.Module):
    """A control model of one block: every image token attends the prompt's rows."""

    dtype = torch.float32

    def __init__(self, latent, patch):
        super().__init__()
        self.patch, self.seen = patch, []
        self.image = torch.nn.Linear(latent[0] * patch * patch, HIDDEN)
        self.text = torch.nn.Linear(pairs.TEXT_DIM, HIDDEN)

    def forward(self, x, timesteps, context, hint=None, **_kwargs):
        self.seen.append((int(context.shape[0]), int(context.shape[1])))
        x = x.reshape(x.shape[0], x.shape[1], *x.shape[-2:])
        tokens = torch.nn.functional.pixel_unshuffle(x, self.patch).flatten(2).transpose(1, 2)
        text = self.text(context)
        out = torch.nn.functional.scaled_dot_product_attention(self.image(tokens), text, text)
        return {"input": [out.clone(), out.clone()], "output": [out.clone()]}


def _toy_control(comfy, name):
    model = _AttendsTheText(MODELS[name][2], MODELS[name][3])
    fill_parameters(model, 21)
    hint = torch.rand(1, 3, 16, 16, generator=torch.Generator().manual_seed(8))
    control = comfy[6].ControlNet(model, load_device=torch.device("cpu"), extra_conds=[])
    return control.set_cond_hint(hint, strength=0.8), model.seen


def _comfys_control(comfy, name):
    """The control model ComfyUI has for the family, at toy size."""
    operations = importlib.import_module("comfy.ops").disable_weight_init
    options = {"dtype": torch.float32, "device": "cpu", "operations": operations}
    if name == "Chroma":
        module = importlib.import_module("comfy.ldm.flux.controlnet")
        model = module.ControlNetFlux(latent_input=True, control_latent_channels=16, **options, **_FLUX,
                                      in_channels=16, out_channels=16, guidance_embed=False)
        hint = torch.randn(1, *MODELS[name][2], generator=torch.Generator().manual_seed(8))
    else:
        module = importlib.import_module("comfy.ldm.qwen_image.controlnet")
        model = module.QwenImageControlNetModel(pooled_projection_dim=8, **options, **_QWEN)
        hint = torch.randn(1, *MODELS[name][2], generator=torch.Generator().manual_seed(8))
    fill_parameters(model, 21)
    seen: list = []
    model.register_forward_pre_hook(
        lambda _module, _args, kwargs: seen.append(tuple(kwargs["context"].shape[:2])), with_kwargs=True)
    control = comfy[6].ControlNet(model, load_device=torch.device("cpu"), compression_ratio=1, extra_conds=["y"])
    return control.set_cond_hint(hint, strength=0.8), seen


def _runs(comfy, monkeypatch, name, build, rows=(40, 24), batch=1, on_the_prompt_alone=False):
    """One GPU's outputs and control calls, then each rank's with its path. The
    ControlNet is on both sides, as ComfyUI's advanced apply node sets it, or on the
    prompt with the word that the negative gets it too, as the older node does."""
    patcher, x = pairs._patcher(comfy[:6], name), pairs._latent(name, batch)
    control, seen = build(comfy, name)
    applied = {"control": control, "control_apply_to_uncond": on_the_prompt_alone}
    positive = pairs._prompt(rows[0], 1, **applied)
    negative = pairs._prompt(rows[1], 2, **({} if on_the_prompt_alone else applied))
    stock, stock_calls = pairs._run(comfy[:6], patcher, positive, negative, x, {})
    stock_control, seen[:] = list(seen), []
    plain = [pairs._prompt(count, seed) for seed, count in enumerate(rows, 1)]
    without, _calls = pairs._run(comfy[:6], patcher, *plain, x, {})
    assert not same(stock[0], without[0]) and not same(stock[1], without[1])  # the ControlNet does something
    adapter_for(patcher.model, None).inject_cfg_pad_forward(patcher.model.diffusion_model)
    outputs, calls, paths = pairs._two_ranks(comfy[:6], monkeypatch, patcher, positive, negative, x)
    half = len(seen) // 2   # the harness runs the two ranks twice, to fill the gathers
    return stock, stock_calls, stock_control, outputs, calls, seen[half:], paths


_BUILDS = [*((name, _toy_control) for name in sorted(MODELS)),
           ("Chroma", _comfys_control), ("QwenImage", _comfys_control)]
_IDS = [f"{name}-{'comfys own' if build is _comfys_control else 'toy'}" for name, build in _BUILDS]


@pytest.mark.parametrize("batch", [1, 2])
@pytest.mark.parametrize(("name", "build"), _BUILDS, ids=_IDS)
def test_a_controlnet_reads_each_unequal_prompt_as_one_gpu_does(comfy, monkeypatch, name, build, batch):
    stock, stock_calls, stock_control, outputs, calls, seen, paths = _runs(
        comfy, monkeypatch, name, build, batch=batch)
    assert stock_control == [(batch, 40), (batch, 24)]
    pairs._assert_stocks_calls(stock, stock_calls, outputs, calls)
    assert seen == stock_control and paths == ["dispatch", "dispatch"]


@pytest.mark.parametrize("name", sorted(MODELS))
def test_a_controlnet_set_on_the_prompt_alone_reaches_the_negative_as_on_one_gpu(comfy, monkeypatch, name):
    stock, stock_calls, stock_control, outputs, calls, seen, paths = _runs(
        comfy, monkeypatch, name, _toy_control, on_the_prompt_alone=True)
    pairs._assert_stocks_calls(stock, stock_calls, outputs, calls)
    assert seen == stock_control == [(1, 40), (1, 24)] and paths == ["dispatch", "dispatch"]


@pytest.mark.parametrize("name", sorted(MODELS))
def test_a_controlnet_over_a_pair_of_one_length_keeps_the_batch_split(comfy, monkeypatch, name):
    """ComfyUI makes one call of this pair, ControlNet included, and the ranks split it."""
    stock, stock_calls, stock_control, outputs, _calls, seen, paths = _runs(
        comfy, monkeypatch, name, _toy_control, rows=(24, 24))
    assert [call[0] for call in stock_calls] == [2] and stock_control == [(2, 24)]
    pairs._assert_stocks_outputs(stock, outputs)
    assert seen == [(2, 24)] * 2 and paths == ["slice", "slice"]


def _follows_the_peak(self, input):
    """A Linear whose output follows one peak over its whole input, or the scale it was
    given for it, as an NVFP4 layer's does. Smooth, so a last bit stays a last bit."""
    scale = getattr(self, "input_scale", None)
    peak = input.abs().amax() if scale is None else scale * quant_activation_scale.NVFP4_SCALE_DIVISOR
    seen = input / (1 + input.abs() / peak) if float(peak) else input
    return torch.nn.functional.linear(seen, self.weight, self.bias)


def _peak_reading_patcher(comfy, name):
    patcher = pairs._patcher(comfy[:6], name)
    for path, module in patcher.model.diffusion_model.named_modules():
        if isinstance(module, torch.nn.Linear) and "blocks." in path:
            module.layout_type = "TensorCoreNVFP4Layout"
            module.forward = types.MethodType(_follows_the_peak, module)
    return patcher


def _with_its_own_control(*sides):
    """The two sides with a copy of their ControlNet, which keeps its hint on itself, so that
    a rank on a thread of its own does not meet its peer's. Entries that share one still do."""
    copies: dict = {}
    return [[[text, {**extras, **({"control": copies.setdefault(id(extras["control"]), extras["control"].copy())}
                                  if extras.get("control") is not None else {})}]
             for text, extras in side] for side in sides]


def _two_ranks_at_once(comfy, monkeypatch, name, positive, negative, x, sharded_weights=False, steps=(0.5,)):
    """Both ranks of a cfg2 render on two threads, each with its own model, so that a rank's
    peak meets its peer's in the middle of a call. Returns each rank's outputs and calls,
    those of one render's steps one after another."""
    here, meet, slots = threading.local(), threading.Barrier(2, timeout=60), [None, None]

    def exchange(value):
        slots[here.rank] = value
        meet.wait()
        both = list(slots)
        meet.wait()
        return both

    for module in (cfg_parallel, cfg_dispatch):
        monkeypatch.setattr(module, "cfg_world", lambda: 2)
        monkeypatch.setattr(module, "cfg_rank", lambda: here.rank)
    monkeypatch.setattr(cfg_parallel, "_all_gather_cfg", lambda part: torch.cat(exchange(part)))
    # A rank is a process of its own, so each thread holds its own state of the call in progress.
    monkeypatch.setattr(cfg_dispatch, "_state", type("_Rank", (type(cfg_dispatch._state), threading.local), {})())
    results: list = [None, None]
    patchers = [_peak_reading_patcher(comfy, name) for _rank in (0, 1)]

    def render(rank):
        here.rank = rank
        torch.set_num_threads(1)
        try:
            patcher, options = patchers[rank], {}
            adapter = adapter_for(patcher.model, None)
            if hasattr(adapter, "inject_cfg_pad_forward"):  # as actor/worker.py does
                adapter.inject_cfg_pad_forward(patcher.model.diffusion_model)
            quant_activation_scale.install(
                patcher.model.diffusion_model, {"cfg": 2}, family=adapter.family,
                reducers={"cfg": lambda peak: torch.maximum(*exchange(peak))})
            sides = _with_its_own_control(positive, negative)
            # As actor/sample_protocol.py does.
            if not (cfg_parallel.cfg_dispatches_per_cond(adapter)
                    or cfg_scale_calls.keeps_own_calls(patcher.model, *sides)):
                sides = equalize_cond_lengths(adapter, *sides, x)
            cfg_parallel.install_cfg_parallel_wrapper(adapter, options)
            cfg_dispatch.install_cond_dispatch_wrapper(adapter, options, sharded_weights=sharded_weights)
            runs = [pairs._run(comfy[:6], patcher, *sides, x, options, step) for step in steps]
            results[rank] = tuple([item for run in runs for item in run[part]] for part in (0, 1))
        except BaseException as error:  # raised in the test below
            results[rank] = error
            meet.abort()

    threads = [threading.Thread(target=render, args=(rank,)) for rank in (0, 1)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=120)
    failed = [result for result in results if not isinstance(result, tuple)]
    failed.sort(key=lambda error: isinstance(error, threading.BrokenBarrierError))
    assert not failed, repr(failed[0])
    return [out for out, _calls in results], [calls for _out, calls in results]


def _combined(rows, seed, zeroed=False, **extras):
    """Prompts joined by Conditioning (Combine), zeroed as ConditioningZeroOut does it."""
    entries = [entry for at, count in enumerate(rows) for entry in pairs._prompt(count, seed + at, **extras)]
    if not zeroed:
        return entries
    return [[torch.zeros_like(text), {**options, "pooled_output": torch.zeros_like(options["pooled_output"])}]
            for text, options in entries]


@pytest.mark.parametrize("controlled", [True, False], ids=["ControlNet", "no ControlNet"])
@pytest.mark.parametrize("negatives", [(40, 24), (24, 40)], ids=["zeroed copy", "the other way round"])
@pytest.mark.parametrize("name", sorted(MODELS))
def test_two_combined_prompts_share_the_scale_of_each_of_comfyuis_calls(
        comfy, monkeypatch, name, negatives, controlled):
    """ComfyUI joins the two entries of each length, and an NVFP4 layer reads one peak over
    that call. The ranks hold half of it each, so they must share the peak, and a pad would
    make one call of all four."""
    x = pairs._latent(name, 1)
    extras = {"control": _toy_control(comfy, name)[0]} if controlled else {}
    positive = _combined((40, 24), 1, **extras)
    negative = _combined(negatives, 1, zeroed=negatives == (40, 24), **extras)
    stock, stock_calls = pairs._run(comfy[:6], _peak_reading_patcher(comfy, name), positive, negative, x, {})
    assert [call[:2] for call in stock_calls] == [(2, 40), (2, 24)]
    outputs, calls = _two_ranks_at_once(comfy, monkeypatch, name, positive, negative, x)
    pairs._assert_stocks_outputs(stock, outputs)
    assert [[call[:2] for call in seen] for seen in calls] == [[(2, 40), (2, 24)]] * 2


@pytest.mark.parametrize("first", [40, 24])
@pytest.mark.parametrize("name", sorted(MODELS))
def test_two_prompts_in_turn_against_two_negatives_the_other_way_round(comfy, monkeypatch, name, first):
    """Both sides hold a prompt of 40 rows and one of 24, each for a part of the steps, but
    at any step one side runs the long one and the other the short one. ComfyUI makes two
    calls then, each with an activation scale of its own."""
    x, rows = pairs._latent(name, 1), (first, 64 - first)
    sides = []
    for seed, (early, late) in enumerate((rows, rows[::-1])):
        sides.append(_combined((early,), 1 + 4 * seed, start_percent=0.0, end_percent=0.1)
                     + _combined((late,), 2 + 4 * seed, start_percent=0.1, end_percent=1.0))
    stock, stock_calls = pairs._run(comfy[:6], _peak_reading_patcher(comfy, name), *sides, x, {})
    assert sorted(call[:2] for call in stock_calls) == [(1, 24), (1, 40)]
    outputs, calls = _two_ranks_at_once(comfy, monkeypatch, name, *sides, x)
    pairs._assert_stocks_outputs(stock, outputs)
    assert all(len(seen) == 1 for seen in calls)


@pytest.mark.parametrize("sharded_weights", [False, True], ids=["cfg2", "cfg2+fsdp"])
def test_references_on_one_side_keep_the_pad_that_lets_cfg2_run_them(comfy, monkeypatch, sharded_weights):
    """Three prompts a side of the same lengths, two of one side with a reference latent. ComfyUI
    joins an entry with a reference to none without, so at their own lengths three of the calls
    would hold one entry, which cfg2 with sharded weights refuses."""
    patcher, x = pairs._patcher(comfy[:6], "QwenImage"), pairs._latent("QwenImage", 1)
    positive, negative = _combined((40, 40, 24), 1), _combined((40, 40, 24), 5)
    for entry in negative[1:]:
        entry[1].update(reference_latents=[pairs._latent("QwenImage", 1)], reference_latents_method="index")
    stock, _calls = pairs._run(comfy[:6], patcher, positive, negative, x, {})
    adapter_for(patcher.model, None).inject_cfg_pad_forward(patcher.model.diffusion_model)
    outputs, _calls, paths = pairs._two_ranks(comfy[:6], monkeypatch, patcher, positive, negative, x, sharded_weights)
    pairs._assert_stocks_outputs(stock, outputs)
    assert paths == ["slice", "slice"]


@pytest.mark.parametrize("name", sorted(MODELS))
def test_a_hook_on_the_prompts_alone_keeps_the_pad_that_lets_cfg2_run_them(comfy, monkeypatch, name):
    """ComfyUI joins no two hook groups, so without the pad each of these four entries would
    be a call of its own, and the slice that a group on one side keeps would refuse it."""
    patcher, x = pairs._patcher(comfy[:6], name), pairs._latent(name, 1)
    group = pairs._hook_group(comfy[:6], patcher, 20)
    positive, negative = _combined((40, 24), 1, hooks=group), _combined((40, 24), 5)
    stock, stock_calls = pairs._run(comfy[:6], patcher, positive, negative, x, {})
    assert [call[0] for call in stock_calls] == [1] * 4
    adapter_for(patcher.model, None).inject_cfg_pad_forward(patcher.model.diffusion_model)
    outputs, _calls, paths = pairs._two_ranks(comfy[:6], monkeypatch, patcher, positive, negative, x)
    pairs._assert_stocks_outputs(stock, outputs)
    assert paths == ["slice", "slice"]
