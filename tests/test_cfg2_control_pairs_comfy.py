"""cfg2 with a ControlNet on ComfyUI's own models: one GPU's numbers for a pair of unequal prompts.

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
"""
from __future__ import annotations

import importlib

import pytest
import torch

import test_cfg2_unequal_pairs_comfy as pairs
from dgx_monarch.adapters import adapter_for, cfg_dispatch, cfg_pad_rows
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
    """One CPU thread, and the two facts the pad records left as they were found."""
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    for name, entry in MODELS.items():
        monkeypatch.setitem(pairs.MODELS, name, entry[:3])
    cfg_dispatch.record_cfg_pair_lengths([])
    cfg_pad_rows.record_render(None)
    yield
    cfg_dispatch.record_cfg_pair_lengths([])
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
