"""cfg2 on ComfyUI's own models: each rank returns one GPU's output for its conditioning.

HunyuanImage 2.1, HunyuanVideo 1.5, Flux 1, Flux 2 and LongCat-Image take a
prompt and a negative of different length without padding either. ComfyUI does
not batch such a pair unless its own rules allow it, so one GPU makes one call
for each conditioning, and the per-cond dispatch (adapters/cfg_dispatch.py)
makes the same two calls, one on each rank. Zero rows added to the shorter
prompt would change the numbers of every one of them:

* Hunyuan's TokenRefiner divides the text's sum by its row count, pad included;
* Flux 2's text positions are row numbers, and ComfyUI pads the front to 512
  rows after the Worker would have padded the tail;
* LongCat-Image shifts the image's positions by the text's row count;
* the joint attention mask that went with the pad on Flux 1 and LongCat-Image
  left out the rows of a reference latent, and Hunyuan's text mask has no form
  its forward takes at a latent batch above one, so those renders stopped.

A pair that can share a call is one call only while ComfyUI's memory rule lets
it be one (comfy/samplers.py ``_calc_cond_batch``: half as much again as the
call's estimate must be free). Below that line stock runs the pair as two
calls, and so do the ranks.

An area, a mask, a timestep range, a hook group and several prompts on a side
change which calls stock makes. The dispatch reads them as stock does, and
these cases hold it to the calls stock is seen to make.

Every case builds the real ``model_base`` class at toy size on the CPU and goes
through ComfyUI's own ``process_conds`` and ``calc_cond_batch``, once as one GPU
and once a rank with the two cfg wrappers installed. The comfy-canary job runs
this file against ComfyUI master and the newest release.
"""
from __future__ import annotations

import pytest
import torch

from dgx_monarch.actor.sampling import equalize_cond_lengths
from dgx_monarch.adapters import adapter_for, cfg_dispatch, cfg_parallel
from dgx_monarch.adapters.base import UnsupportedModelError
from pad_rows_comfy_helpers import fill_parameters, same
from real_comfy_helpers import real_comfy

TEXT_DIM, SEED = 24, 11
_FLUX = {"image_model": "flux", "in_channels": 16, "out_channels": 16, "context_in_dim": TEXT_DIM,
         "hidden_size": 64, "mlp_ratio": 2.0, "num_heads": 2, "depth": 1, "depth_single_blocks": 1,
         "theta": 10000, "patch_size": 2, "qkv_bias": True}
_HUNYUAN = {"image_model": "hunyuan_video", "in_channels": 4, "out_channels": 4, "vec_in_dim": None,
            "context_in_dim": TEXT_DIM, "hidden_size": 32, "mlp_ratio": 2.0, "num_heads": 2,
            "depth": 1, "depth_single_blocks": 1, "theta": 256, "qkv_bias": True,
            "guidance_embed": False, "byt5": True, "meanflow": False, "meanflow_sum": False}
# The supported_models config and model_base class of one name, the toy
# dimensions, the family the registry must pick and one latent's shape.
MODELS = {
    "HunyuanImage21": ({**_HUNYUAN, "axes_dim": [8, 8], "patch_size": [1, 1],
                        "use_cond_type_embedding": False, "vision_in_dim": None},
                       "hunyuan", (4, 6, 4)),
    "HunyuanVideo15": ({**_HUNYUAN, "in_channels": 9, "axes_dim": [4, 6, 6], "patch_size": [1, 1, 1],
                        "use_cond_type_embedding": True, "vision_in_dim": 1152},
                       "hunyuan", (4, 2, 4, 4)),
    "Flux": ({**_FLUX, "vec_in_dim": 8, "axes_dim": [8, 12, 12], "guidance_embed": True,
              "txt_ids_dims": []},
             "flux", (16, 8, 8)),
    "Flux2": ({**_FLUX, "image_model": "flux2", "vec_in_dim": None, "axes_dim": [8, 8, 8, 8],
               "guidance_embed": False, "patch_size": 1, "qkv_bias": False, "txt_ids_dims": [3],
               "global_modulation": True, "mlp_silu_act": True, "ops_bias": False,
               "default_ref_method": "index", "ref_index_scale": 10.0},
              "flux2", (16, 4, 4)),
    "LongCatImage": ({**_FLUX, "vec_in_dim": None, "axes_dim": [8, 12, 12], "guidance_embed": False,
                      "txt_ids_dims": [1, 2]},
                     "longcat", (16, 8, 8)),
}


@pytest.fixture(scope="module")
def comfy():
    with real_comfy("cfg2-unequal-pairs", "comfy.model_base", "comfy.supported_models", "comfy.samplers",
                    "comfy.sampler_helpers", "comfy.model_patcher", "comfy.hooks") as (_ops, *modules):
        yield modules


@pytest.fixture(autouse=True)
def _one_blas_thread_and_no_fold_record():
    """One CPU thread, so a row's bits do not follow the thread count, and the
    fold fact the equalizer records left as it was found."""
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    cfg_dispatch.record_cfg_pair_lengths([])
    yield
    cfg_dispatch.record_cfg_pair_lengths([])
    torch.set_num_threads(threads)


def _patcher(comfy, name):
    """A real ModelPatcher over the real model_base class, seeded, at toy size."""
    model_base, supported_models, _samplers, _helpers, model_patcher, _hooks = comfy
    unet_config, family, _latent = MODELS[name]
    config = getattr(supported_models, name)(dict(unet_config))
    config.set_inference_dtype(torch.float32, None)
    model = getattr(model_base, name)(config, device="cpu")
    fill_parameters(model.diffusion_model, SEED)
    patcher = model_patcher.ModelPatcher(model, torch.device("cpu"), torch.device("cpu"))
    model.current_patcher = patcher
    assert type(model).__name__ == name and adapter_for(model, None).family == family
    return patcher


def _prompt(rows, seed, **extras):
    generator = torch.Generator().manual_seed(seed)
    text = torch.randn(1, rows, TEXT_DIM, generator=generator)
    return [[text, {"pooled_output": torch.randn(1, 8, generator=generator), **extras}]]


def _latent(name, batch):
    return torch.randn(batch, *MODELS[name][2], generator=torch.Generator().manual_seed(3))


def _run(comfy, patcher, positive, negative, x, model_options, step=0.5):
    """One pass of ComfyUI's cond path: the two outputs and every model call's
    latent batch, text rows and mask."""
    _base, _supported, samplers, helpers, _patcher_module, _hooks = comfy
    calls = []

    def record(_module, args, kwargs):
        text = kwargs["context"]
        calls.append((int(args[0].shape[0]), int(text.shape[1]), kwargs.get("attention_mask")))

    handle = patcher.model.diffusion_model.register_forward_pre_hook(record, with_kwargs=True)
    try:
        with torch.no_grad():
            conds = samplers.process_conds(
                patcher.model, x, {"positive": helpers.convert_cond(positive),
                                   "negative": helpers.convert_cond(negative)},
                "cpu", latent_image=torch.zeros_like(x), seed=SEED, latent_shapes=[list(x.shape)])
            out = samplers.calc_cond_batch(patcher.model, [conds["positive"], conds["negative"]], x,
                                           torch.full((x.shape[0],), step), model_options)
    finally:
        handle.remove()
    return out, calls


def _two_ranks(comfy, monkeypatch, patcher, positive, negative, x, sharded_weights=False):
    """The Worker's cfg2 path, rank by rank: the pad rule, then ComfyUI's cond
    path under both wrappers. A first pass collects what each rank sends to its
    gathers and the second hands every rank both parts of each."""
    adapter = adapter_for(patcher.model, None)
    positive, negative = equalize_cond_lengths(adapter, positive, negative, x)
    options: dict = {}
    cfg_parallel.install_cfg_parallel_wrapper(adapter, options)
    cfg_dispatch.install_cond_dispatch_wrapper(adapter, options, sharded_weights=sharded_weights)
    sent: list = [[], []]
    outputs, calls, paths = [], [], []
    for replay in (False, True):
        outputs, calls, paths = [], [], []
        for rank in (0, 1):
            at = iter(range(len(sent[0])))

            def all_gather(local, rank=rank, at=at, replay=replay):
                if replay:
                    step = next(at)
                    return torch.cat([sent[0][step], sent[1][step]])
                sent[rank].append(local)
                return torch.cat([local] * 2)

            for module in (cfg_parallel, cfg_dispatch):
                monkeypatch.setattr(module, "cfg_world", lambda: 2)
                monkeypatch.setattr(module, "cfg_rank", lambda rank=rank: rank)
            monkeypatch.setattr(cfg_parallel, "_all_gather_cfg", all_gather)
            out, seen = _run(comfy, patcher, positive, negative, x, options)
            outputs.append(out)
            calls.append(seen)
            paths.append(cfg_dispatch.cfg_path_taken())
        assert len(sent[0]) == len(sent[1])
    return outputs, calls, paths


def _assert_stocks_outputs(stock, outputs):
    """Every rank holds stock's two outputs, the prompt's and the negative's."""
    for rank, out in enumerate(outputs):
        for got, want, prompt in zip(out, stock, ("positive", "negative"), strict=True):
            assert same(got, want), (
                f"rank {rank} is off one GPU by {float((got - want).abs().max()):.3g} on the {prompt}")


def _assert_stocks_calls(stock, stock_calls, outputs, calls):
    """Stock's two outputs on every rank, and on each rank stock's own call for
    its conditioning: the same latent batch and text rows, no mask."""
    _assert_stocks_outputs(stock, outputs)
    assert [seen[0][:2] for seen in calls] == [call[:2] for call in stock_calls]
    assert all(len(seen) == 1 and seen[0][2] is None for seen in calls)


# Text rows of the prompt and of the negative.
UNEQUAL = {
    "HunyuanImage21": (42, 12),
    "HunyuanVideo15": (42, 12),
    "Flux": (300, 256),
    "Flux2": (700, 40),
    "LongCatImage": (40, 24),
}


@pytest.mark.parametrize("batch", [1, 2])
@pytest.mark.parametrize("name", sorted(UNEQUAL))
def test_an_unequal_pair_runs_one_gpus_two_calls(comfy, monkeypatch, name, batch):
    patcher = _patcher(comfy, name)
    positive, negative = (_prompt(rows, seed) for seed, rows in enumerate(UNEQUAL[name], 1))
    x = _latent(name, batch)
    stock, stock_calls = _run(comfy, patcher, positive, negative, x, {})
    assert len(stock_calls) == 2 and not same(stock[0], stock[1])
    outputs, calls, paths = _two_ranks(comfy, monkeypatch, patcher, positive, negative, x)
    _assert_stocks_calls(stock, stock_calls, outputs, calls)
    assert paths == ["dispatch", "dispatch"]


# The latent channels of CogVideoX 1.5 with the start image's, and the width of its frame offset.
COGVIDEO = {"text to video": (16, None), "image to video": (32, 16)}


def _cogvideo(comfy, kind):
    """ComfyUI's CogVideoX 1.5 at toy size. Its config class has another name than its model class."""
    model_base, supported_models, _samplers, _helpers, model_patcher, _hooks = comfy
    channels, offset = COGVIDEO[kind]
    config = supported_models.CogVideoX_T2V({
        "image_model": "cogvideox", "num_attention_heads": 2, "attention_head_dim": 16, "in_channels": channels,
        "out_channels": 16, "time_embed_dim": 16, "ofs_embed_dim": offset, "text_embed_dim": TEXT_DIM, "num_layers": 2,
        "patch_size": 2, "patch_size_t": 2, "use_rotary_positional_embeddings": True})
    config.set_inference_dtype(torch.float32, None)
    model = model_base.CogVideoX(config, image_to_video=kind == "image to video", device="cpu")
    fill_parameters(model.diffusion_model, SEED)
    patcher = model_patcher.ModelPatcher(model, torch.device("cpu"), torch.device("cpu"))
    model.current_patcher = patcher
    assert adapter_for(model, None).family == "cogvideo"
    return patcher


@pytest.mark.parametrize("batch", [1, 2])
@pytest.mark.parametrize("rows", [(300, 226), (226, 300), (339, 227)], ids=str)
@pytest.mark.parametrize("kind", COGVIDEO)
def test_a_cogvideox_prompt_over_226_tokens_runs_one_gpus_two_calls(comfy, monkeypatch, kind, rows, batch):
    """ComfyUI pads a CogVideoX text to 226 tokens and keeps a longer one, so the pair can differ in length. The
    family's attention has no mask, so a pad would change the picture; the last lines show it."""
    patcher, latent = _cogvideo(comfy, kind), (16, 4, 6, 6)
    x, start = (torch.randn(count, *latent, generator=torch.Generator().manual_seed(seed))
                for count, seed in ((batch, 3), (1, 4)))
    extras = {"concat_latent_image": start} if kind == "image to video" else {}
    sides = [_prompt(count, seed, **extras) for seed, count in enumerate(rows, 1)]
    stock, stock_calls = _run(comfy, patcher, *sides, x, {})
    assert len(stock_calls) == 2 and not same(stock[0], stock[1])
    outputs, calls, paths = _two_ranks(comfy, monkeypatch, patcher, *sides, x)
    _assert_stocks_calls(stock, stock_calls, outputs, calls)
    assert paths == ["dispatch", "dispatch"]
    padded = [[[torch.nn.functional.pad(text, (0, 0, 0, max(rows) - text.shape[1])), entry] for text, entry in side]
              for side in sides]
    assert [same(got, want) for got, want in zip(_run(comfy, patcher, *padded, x, {})[0], stock, strict=True)] == [
        count == max(rows) for count in rows]


def test_comfyui_pads_a_cogvideox_prompt_to_226_tokens_and_cuts_none():
    with real_comfy("cogvideo-tokens", "comfy.text_encoders.cogvideo") as (_ops, encoder):
        tokenizer = encoder.CogVideoXT5Tokenizer()
        short, long = ([len(part) for part in tokenizer.tokenize_with_weights(text)] for text in ("a tiger", "a tiger " * 200))
    assert short == [226] and len(long) == 1 and long[0] > 400


def test_a_flux2_pair_under_512_rows_keeps_stocks_text_positions(comfy, monkeypatch):
    """ComfyUI pads both prompts to 512 rows at the front, so the pair folds
    into one call, and the ranks split that call. Nothing may move the shorter
    prompt's rows before that pad."""
    patcher = _patcher(comfy, "Flux2")
    positive, negative, x = _prompt(120, 1), _prompt(40, 2), _latent("Flux2", 1)
    stock, stock_calls = _run(comfy, patcher, positive, negative, x, {})
    assert [call[:2] for call in stock_calls] == [(2, 512)]
    outputs, calls, paths = _two_ranks(comfy, monkeypatch, patcher, positive, negative, x)
    _assert_stocks_outputs(stock, outputs)
    assert paths == ["slice", "slice"]
    assert [[call[:2] for call in seen] for seen in calls] == [[(2, 512)]] * 2


@pytest.mark.parametrize("name", ["Flux", "Flux2", "LongCatImage"])
def test_an_unequal_pair_with_a_reference_runs_one_gpus_two_calls(comfy, monkeypatch, name):
    patcher = _patcher(comfy, name)
    reference = _latent(name, 1) * 0.5
    positive, negative = (_prompt(rows, seed, reference_latents=[reference])
                          for seed, rows in enumerate(UNEQUAL[name], 1))
    x = _latent(name, 1)
    stock, stock_calls = _run(comfy, patcher, positive, negative, x, {})
    assert len(stock_calls) == 2
    outputs, calls, _paths = _two_ranks(comfy, monkeypatch, patcher, positive, negative, x)
    _assert_stocks_calls(stock, stock_calls, outputs, calls)


def test_an_unequal_hunyuan_pair_with_glyph_text_runs_one_gpus_two_calls(comfy, monkeypatch):
    """Glyph rows (ByT5) join the text after the refiner. Without a pad they need no refusal."""
    patcher = _patcher(comfy, "HunyuanImage21")
    glyphs = torch.randn(1, 5, 1472, generator=torch.Generator().manual_seed(9))
    positive = _prompt(42, 1, conditioning_byt5small=glyphs)
    negative, x = _prompt(12, 2), _latent("HunyuanImage21", 1)
    stock, stock_calls = _run(comfy, patcher, positive, negative, x, {})
    outputs, calls, _paths = _two_ranks(comfy, monkeypatch, patcher, positive, negative, x)
    _assert_stocks_calls(stock, stock_calls, outputs, calls)


def _pin_free_memory(monkeypatch, patcher, x, rows, share):
    """Free memory at ``share`` times the line ComfyUI sets for a call of both prompts."""
    line = patcher.model.memory_required(
        [2 * x.shape[0], *x.shape[1:]],
        cond_shapes={"c_crossattn": [[x.shape[0], rows, TEXT_DIM]] * 2}) * 1.5
    monkeypatch.setattr(patcher, "get_free_memory", lambda *_args, **_kwargs: line * share, raising=False)


@pytest.mark.parametrize("batch", [1, 2])
@pytest.mark.parametrize("name", ["Flux", "HunyuanVideo15"])
def test_a_pair_stock_splits_for_memory_runs_one_conditioning_a_rank(comfy, monkeypatch, name, batch):
    """On ComfyUI's line and below it stock makes two calls, which cfg-parallel
    cannot split, so each rank makes one of them. Above it the pair is one call."""
    patcher, x = _patcher(comfy, name), _latent(name, batch)
    positive, negative = _prompt(20, 1), _prompt(20, 2)
    for share, path, stock_batches in ((1.01, "slice", [2 * batch]), (1.0, "dispatch", [batch] * 2),
                                       (0.99, "dispatch", [batch] * 2)):
        _pin_free_memory(monkeypatch, patcher, x, 20, share)
        stock, stock_calls = _run(comfy, patcher, positive, negative, x, {})
        assert [call[0] for call in stock_calls] == stock_batches, share
        outputs, calls, paths = _two_ranks(comfy, monkeypatch, patcher, positive, negative, x)
        _assert_stocks_outputs(stock, outputs)
        assert paths == [path, path], share
        assert [[call[0] for call in seen] for seen in calls] == (
            [[2 * batch]] * 2 if path == "slice" else [[batch]] * 2), share


def _with(conds, **extras):
    return [[text, {**options, **extras}] for text, options in conds]


def _left_half(name):
    """An area over the left half of the latent, as the percentage node writes it."""
    lead = [1.0] * (len(MODELS[name][2]) - 2)
    return ("percentage", *lead, 0.5, *[0.0] * len(lead), 0.0)


def _shaped_pair(kind, name, other_rows):
    """The unequal pair with one thing more on it that changes how or when a
    conditioning runs, and the model calls each rank then makes."""
    positive, negative = (_prompt(rows, seed) for seed, rows in enumerate(UNEQUAL[name], 1))
    second = _prompt(other_rows, 5)
    if kind == "range on the prompt":
        return _with(positive, start_percent=0.0, end_percent=1.0), negative, 1
    if kind == "range on the negative":
        return positive, _with(negative, start_percent=0.0, end_percent=1.0), 1
    if kind == "one prompt after another":
        return (_with(positive, start_percent=0.0, end_percent=0.1)
                + _with(second, start_percent=0.1, end_percent=1.0)), negative, 1
    if kind == "mask":
        mask = torch.ones(1, *MODELS[name][2][-2:])
        mask[:, :1] = 0.0
        return _with(positive, mask=mask, mask_strength=1.0, set_area_to_bounds=False), negative, 1
    assert kind == "area over a base prompt"   # stock gives the negative the same area
    return _with(positive, area=_left_half(name), strength=1.0) + second, negative, 2


@pytest.mark.parametrize("sharded_weights", [False, True], ids=["cfg2", "cfg2+fsdp"])
@pytest.mark.parametrize("kind", ["range on the prompt", "range on the negative", "one prompt after another",
                                  "mask", "area over a base prompt"])
@pytest.mark.parametrize("name", sorted(UNEQUAL))
def test_an_unequal_pair_keeps_its_ranges_masks_and_areas(comfy, monkeypatch, name, kind, sharded_weights):
    patcher, x = _patcher(comfy, name), _latent(name, 1)
    positive, negative, each = _shaped_pair(kind, name, UNEQUAL[name][0] - 10)
    stock, stock_calls = _run(comfy, patcher, positive, negative, x, {})
    assert [call[0] for call in stock_calls] == [1] * 2 * each
    outputs, calls, paths = _two_ranks(comfy, monkeypatch, patcher, positive, negative, x, sharded_weights)
    _assert_stocks_outputs(stock, outputs)
    assert paths == ["dispatch", "dispatch"]
    assert [len(seen) for seen in calls] == [each, each]
    assert sorted(call[:2] for seen in calls for call in seen) == sorted(call[:2] for call in stock_calls)


@pytest.mark.parametrize("sharded_weights", [False, True], ids=["cfg2", "cfg2+fsdp"])
@pytest.mark.parametrize("name", ["Flux", "HunyuanVideo15"])
def test_an_area_over_a_base_prompt_of_one_length_keeps_the_batch_split(
        comfy, monkeypatch, name, sharded_weights):
    """Stock makes two calls here, each a prompt and a negative over one part of
    the latent. Both split between the ranks, so an activation scale stays one
    call's."""
    patcher, x = _patcher(comfy, name), _latent(name, 1)
    positive = _with(_prompt(20, 1), area=_left_half(name), strength=1.0) + _prompt(20, 5)
    negative = _prompt(20, 2)
    stock, stock_calls = _run(comfy, patcher, positive, negative, x, {})
    assert [call[0] for call in stock_calls] == [2, 2]
    outputs, calls, paths = _two_ranks(comfy, monkeypatch, patcher, positive, negative, x, sharded_weights)
    _assert_stocks_outputs(stock, outputs)
    assert paths == ["slice", "slice"] and [[call[0] for call in seen] for seen in calls] == [[2, 2]] * 2


def _hook_group(comfy, patcher, seed):
    """A hook group that patches one weight of the model, as a hook LoRA does."""
    *_modules, hooks = comfy
    key = next(name for name, _value in patcher.model.named_parameters()
               if name.endswith(("img_in.weight", "img_in.proj.weight")))
    group, hook = hooks.HookGroup(), hooks.WeightHook()
    group.add(hook)
    weight = patcher.model.get_parameter(key)
    change = torch.randn(weight.shape, generator=torch.Generator().manual_seed(seed))
    assert patcher.add_hook_patches(hook, {key: ("diff", (change,))}) == [key]
    return group


@pytest.mark.parametrize("groups", [1, 2])
@pytest.mark.parametrize("name", ["Flux", "HunyuanVideo15"])
def test_hook_groups_on_both_sides_patch_each_ranks_own_calls(comfy, monkeypatch, name, groups):
    """Each rank holds whole weights and patches a group in before the call that
    carries it, as stock does. Here the ranks share one model, so a patch left
    behind for the next call would show in the numbers."""
    patcher, x, rows = _patcher(comfy, name), _latent(name, 1), UNEQUAL[name]
    plain, _calls = _run(comfy, patcher, _prompt(rows[0], 1), _prompt(rows[1], 2), x, {})
    positive, negative = [], []
    for index in range(groups):
        group = _hook_group(comfy, patcher, 20 + index)
        positive += _with(_prompt(rows[0] - index, 1 + index), hooks=group)
        negative += _with(_prompt(rows[1] - index, 5 + index), hooks=group)
    stock, stock_calls = _run(comfy, patcher, positive, negative, x, {})
    assert len(stock_calls) == 2 * groups and not same(stock[0], plain[0])
    outputs, calls, paths = _two_ranks(comfy, monkeypatch, patcher, positive, negative, x)
    _assert_stocks_outputs(stock, outputs)
    assert paths == ["dispatch", "dispatch"] and [len(seen) for seen in calls] == [groups, groups]


def _uneven_list(kind, name):
    """A prompt side and a negative side that give the ranks different numbers of
    model calls, and that number a rank."""
    rows, negative_rows = UNEQUAL[name]
    prompt, negative = _prompt(rows, 1), _prompt(negative_rows, 2)
    if kind == "two prompts":
        return prompt + _prompt(rows - 10, 5), negative, [2, 1]
    if kind == "two prompts, two negatives":   # the negatives share a call
        return prompt + _prompt(rows - 10, 5), negative + _prompt(negative_rows, 6), [2, 1]
    if kind == "three prompts":
        return prompt + _prompt(rows - 10, 5) + _prompt(rows - 9, 6), negative, [3, 1]
    if kind == "the negative's range is over":
        return prompt, _with(negative, end_percent=0.01), [1, 0]
    assert kind == "the prompt's range is over"
    return _with(prompt, end_percent=0.01), negative, [0, 1]


@pytest.mark.parametrize("batch", [1, 2])
@pytest.mark.parametrize("kind", ["two prompts", "two prompts, two negatives", "three prompts",
                                  "the negative's range is over", "the prompt's range is over"])
@pytest.mark.parametrize("name", sorted(UNEQUAL))
def test_a_list_of_uneven_calls_runs_with_whole_weights_and_refuses_under_fsdp(
        comfy, monkeypatch, name, kind, batch):
    """With whole weights each rank makes its own calls, however many the other
    makes. Under fsdp each call gathers weights over both ranks, so a rank with
    one more would wait for its peer: both refuse, in the same call. A latent of
    two rows is no batch to split: each of these calls holds one conditioning,
    or two of one side."""
    patcher, x = _patcher(comfy, name), _latent(name, batch)
    positive, negative, each = _uneven_list(kind, name)
    stock, stock_calls = _run(comfy, patcher, positive, negative, x, {})
    outputs, calls, paths = _two_ranks(comfy, monkeypatch, patcher, positive, negative, x)
    _assert_stocks_outputs(stock, outputs)
    assert paths == ["dispatch", "dispatch"] and [len(seen) for seen in calls] == each
    assert sorted(call[:2] for seen in calls for call in seen) == sorted(call[:2] for call in stock_calls)

    entered = []
    handle = patcher.model.diffusion_model.register_forward_pre_hook(lambda *_args: entered.append(1))
    adapter, options = adapter_for(patcher.model, None), {}
    cfg_parallel.install_cfg_parallel_wrapper(adapter, options)
    cfg_dispatch.install_cond_dispatch_wrapper(adapter, options, sharded_weights=True)
    try:
        for rank in (0, 1):
            entered.clear()
            for module in (cfg_parallel, cfg_dispatch):
                monkeypatch.setattr(module, "cfg_rank", lambda rank=rank: rank)
            with pytest.raises(UnsupportedModelError,
                               match=rf"^\[dgxm:P\] .*batch={batch}, which does not split into 2 equal"):
                _run(comfy, patcher, positive, negative, x, options)
            assert entered == [1]
    finally:
        handle.remove()


# Text rows of the prompts and the negatives, and what else each entry carries.
_LISTS = {
    "one length": ([20, 20, 20], [20]),
    "two lengths": ([20, 9, 20], [9, 20]),
    "a mask and an area": ([(20, "mask"), 20, (20, "area")], [20, 9]),
    "an area without the frames": ([(20, "flat area"), 20], [20]),
    "ranges": ([(20, "now"), (20, "later"), 20], [(9, "over"), 20, 20]),
    "two hook groups": ([(20, "one group"), (20, "another")], [(20, "one group"), (20, "another")]),
    "many": ([20] * 5, [20, 9, 9]),
}


@pytest.mark.parametrize("fits", [1, 2, 3, 4, 8])
@pytest.mark.parametrize("case", sorted(_LISTS))
@pytest.mark.parametrize("name", ["Flux", "HunyuanVideo15"])
def test_the_calls_the_dispatch_reads_are_the_calls_stock_makes(comfy, monkeypatch, name, case, fits):
    """``comfy_calls`` against the model calls of ComfyUI's own loop, in order, with
    free memory for ``fits`` conditionings a call."""
    import comfy.patcher_extension as pe

    patcher, x = _patcher(comfy, name), _latent(name, 1)
    extras = {"mask": {"mask": torch.ones(1, *x.shape[-2:]), "set_area_to_bounds": False},
              "area": {"area": _left_half(name)}, "flat area": {"area": (4, 2, 0, 1)},
              "now": {"start_percent": 0.0, "end_percent": 1.0}, "later": {"start_percent": 0.9},
              "over": {"end_percent": 0.01}, "one group": {"hooks": _hook_group(comfy, patcher, 20)},
              "another": {"hooks": _hook_group(comfy, patcher, 21)}}
    sides, seed = [], 0
    for side in _LISTS[case]:
        conds = []
        for entry in side:
            rows, extra = entry if isinstance(entry, tuple) else (entry, None)
            seed += 1
            conds += _with(_prompt(rows, seed), **extras.get(extra, {}))
        sides.append(conds)
    monkeypatch.setattr(patcher.model, "memory_required",
                        lambda shape, cond_shapes: float(shape[0] * len(cond_shapes["c_crossattn"])))
    monkeypatch.setattr(patcher, "get_free_memory", lambda *_a, **_k: 1.5 * fits * fits + 0.1, raising=False)
    read = []

    def reader(executor, model, conds, x_in, timestep, options):
        running = [item for entry in cfg_dispatch._running_conds(conds, timestep) for item in entry]
        rows = [int(item["model_conds"]["c_crossattn"].cond.shape[1]) for item in running]
        read.extend((len(call), max(rows[index] for index in call))
                    for call in cfg_dispatch.comfy_calls(model, running, x_in))
        return executor(model, conds, x_in, timestep, options)

    options: dict = {}
    pe.add_wrapper_with_key(pe.WrappersMP.CALC_COND_BATCH, "reader", reader, options, is_model_options=True)
    _out, stock_calls = _run(comfy, patcher, *sides, x, options)
    assert read == [call[:2] for call in stock_calls]
