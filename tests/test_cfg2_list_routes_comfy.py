"""auto and the Worker agree on which lists of prompts cfg2 runs.

A list of prompts can make model calls that two Sparks cannot share, and the Worker
refuses it there (adapters/cfg_step.py). The driver asks the same rule with stand-ins
(adapters/cfg_list_plan.py). Every list here runs through ComfyUI's own ``process_conds``
and ``calc_cond_batch`` on two cfg ranks: at a step on each side of the boundary between
EARLY and LATE and at one exactly on it, where both run, with free memory for every number
of conditionings a call, once with plain weights and once with layers that read one
activation scale a call, as an NVFP4 file's do. The toy models and the two ranks are those
of tests/test_cfg2_control_pairs_comfy.py, and every family that auto gives a cfg2 row is
among them.
"""
from __future__ import annotations

import importlib
import itertools
import types
from types import SimpleNamespace

import pytest
import torch

import test_cfg2_control_pairs_comfy as toys
import test_cfg2_list_routes as routes
import test_cfg2_unequal_pairs_comfy as pairs
from dgx_monarch.actor.sampling import equalize_cond_lengths
from dgx_monarch.adapters import cfg_list_plan, cfg_list_rule_for, cfg_pad_rows
from dgx_monarch.adapters.cfg_list_plan import PER_COND
from dgx_monarch.adapters.flux_family import ChromaAdapter
from dgx_monarch.cfg_pair import text_rows_differ, text_rows_equal
from dgx_monarch.nodes import auto_streams, called_rows, common, render_preflight
from test_cfg2_control_pairs_comfy import _clean, comfy  # noqa: F401  (fixtures)

EARLY, LATE = {"start_percent": 0.0, "end_percent": 0.1}, {"start_percent": 0.1, "end_percent": 1.0}
PLAIN: dict = {}
# Chroma pads under a mask, the other three of toys.MODELS and Krea 2 pad and stamp their
# rows, LongCat does not pad, and Boogu and OmniGen2 never do because ComfyUI joins no two
# caption lengths.
MORE_MODELS = {
    "Krea2": ({"image_model": "krea2", "features": 32, "tdim": 32, "txtdim": pairs.TEXT_DIM // 3, "txtlayers": 3,
               "txtheads": 2, "txtkvheads": 2, "heads": 2, "kvheads": 2, "multiplier": 1, "layers": 2, "patch": 2,
               "channels": 16}, "krea2", (16, 1, 6, 8)),
    "Boogu": ({"image_model": "boogu", "patch_size": 2, "in_channels": 16, "hidden_size": 32, "num_layers": 2,
               "num_double_stream_layers": 1, "num_refiner_layers": 1, "num_attention_heads": 4, "num_kv_heads": 2,
               "multiple_of": 16, "axes_dim_rope": (2, 2, 4), "axes_lens": (64, 64, 64),
               "instruction_feat_dim": pairs.TEXT_DIM}, "boogu", (16, 6, 8)),
    "Omnigen2": ({"image_model": "omnigen2", "patch_size": 2, "in_channels": 16, "hidden_size": 24, "num_layers": 2,
                  "num_refiner_layers": 1, "num_attention_heads": 3, "num_kv_heads": 1, "multiple_of": 16,
                  "axes_dim_rope": (2, 2, 4), "axes_lens": (64, 64, 64), "text_feat_dim": pairs.TEXT_DIM,
                  "timestep_scale": 1000.0}, "omnigen2", (16, 6, 8)),
}
PER_COND_NAMES = ("Boogu", "Omnigen2")
NAMES = [*sorted(toys.MODELS), "LongCatImage", *MORE_MODELS]
# Prompts and negatives by their text rows and where they run.
LISTS = {
    **{f"{'+'.join(map(str, pos))} against {'+'.join(map(str, neg))}":
       ([(rows, PLAIN) for rows in pos], [(rows, PLAIN) for rows in neg])
       for pos, neg in itertools.product(((40,), (40, 24), (24, 24), (40, 24, 24)),
                                         ((40,), (24,), (32,), (40, 24), (24, 40), (40, 32), (24, 24)))},
    "negatives in turn": ([(40, PLAIN)], [(24, EARLY), (40, LATE)]),
    "prompts in turn": ([(40, EARLY), (24, LATE)], [(40, PLAIN)]),
    "a second prompt late": ([(40, PLAIN), (24, LATE)], [(40, PLAIN)]),
    "a second prompt late on both sides": ([(40, PLAIN), (24, LATE)], [(40, PLAIN), (24, LATE)]),
    "a second prompt late, unlike": ([(40, PLAIN), (24, LATE)], [(40, PLAIN), (32, LATE)]),
    "in turn on both sides": ([(40, EARLY), (24, LATE)], [(24, EARLY), (40, LATE)]),
    "no negative early": ([(40, PLAIN), (24, PLAIN)], [(40, LATE)]),
    "a CLIP schedule": ([(40, {"clip_start_percent": 0.0, "clip_end_percent": 0.1}),
                         (24, {"clip_start_percent": 0.1, "clip_end_percent": 1.0})], [(40, PLAIN)]),
}


@pytest.fixture(autouse=True)
def _more_models(monkeypatch):
    for name, entry in MORE_MODELS.items():
        monkeypatch.setitem(pairs.MODELS, name, entry)


@pytest.fixture(autouse=True)
def _hooks_as_a_render_starts_with_them(monkeypatch):
    """ComfyUI registers the hooks of a list on the model before the first step and drops the
    groups that brought none (samplers.py ``outer_sample``), so the Worker never sees those."""
    run = pairs._run

    def started(comfy, patcher, positive, negative, *rest):  # noqa: F811
        samplers, helpers = comfy[2], comfy[3]
        texts = {"positive": positive, "negative": negative}
        conds = {side: [dict(extras) for _text, extras in entries] for side, entries in texts.items()}
        options: dict = {"transformer_options": {}}
        samplers.preprocess_conds_hooks(conds)
        helpers.prepare_model_patcher(patcher, conds, options)
        samplers.filter_registered_hooks_on_conds(conds, options)
        return run(comfy, patcher, *([[text, cond] for (text, _extras), cond in zip(entries, conds[side], strict=True)]
                                     for side, entries in texts.items()), *rest)

    monkeypatch.setattr(pairs, "_run", started)


def _in_a_block(path):
    return "blocks." in path or "_layers." in path or path.startswith("layers.")


def _hook_lora(comfy, name, strength):  # noqa: F811
    """What Create Hook LoRA hands on: at strength 0 a group with no hook in it."""
    if not strength:
        return comfy[5].HookGroup()
    key, weight = next((path, module.weight) for path, module in
                       pairs._patcher(comfy[:6], name).model.named_modules()
                       if isinstance(module, torch.nn.Linear) and not _in_a_block(path))
    return comfy[5].create_hook_lora({f"{key}.diff": torch.ones_like(weight)}, strength, strength)


def _sides(prompts, negatives, extras=(PLAIN, PLAIN), masked=False):
    """Both sides as conditioning. The text encoders of PER_COND_NAMES ship a mask, which ComfyUI counts."""
    return [[entry for at, (rows, options) in enumerate(entries)
             for entry in pairs._prompt(rows, seed + at, **options, **extra,
                                        **({"attention_mask": torch.ones(1, rows, dtype=torch.long)} if masked else {}))]
            for seed, entries, extra in ((1, prompts, extras[0]), (5, negatives, extras[1]))]


def _plan(sides, latent=None):
    """What the sampler's tag keeps of a list."""
    entries = called_rows.called_rows(
        {"positive": sides[0], "negative": sides[1]}, {} if latent is None else {"samples": latent}, 4.0)
    return called_rows.list_plan_of(entries), entries


def _driver(family, sides, nvfp4, monkeypatch, latent=None, world=2):
    """Whether auto leaves cfg2 for a file of this kind."""
    monkeypatch.setattr(auto_streams, "nvfp4_scales_each_call", lambda _path: nvfp4)
    return bool(auto_streams.call_tags("unused", family, (1, 16, 128, 128), world, False,
                                       _plan(sides, latent)[1]).get("cfg_refused"))


def _patchers(nvfp4, holds):
    """A toy model with layers that read their call's peak where ``nvfp4``, on a machine whose
    free memory holds ``holds`` conditionings in one call."""
    def patcher(comfy, name):  # noqa: F811
        made = pairs._patcher(comfy[:6], name)
        made.model.memory_required = lambda shape, cond_shapes=None: shape[0]
        made.get_free_memory = lambda _device: holds * 1.5 + 0.5
        for path, module in made.model.diffusion_model.named_modules():
            if nvfp4 and isinstance(module, torch.nn.Linear) and _in_a_block(path):
                module.layout_type = "TensorCoreNVFP4Layout"
                module.forward = types.MethodType(toys._follows_the_peak, module)
        return made
    return patcher


def _refuses(comfy, monkeypatch, name, sides, nvfp4, holds, steps, sharded=False):  # noqa: F811
    """Whether the two ranks of cfg2 refuse the list at one of these steps."""
    cfg_pad_rows.record_render(None)  # as every render starts
    with monkeypatch.context() as patched:
        patched.setattr(toys, "_peak_reading_patcher", _patchers(nvfp4, holds))
        try:
            toys._two_ranks_at_once(comfy, patched, name, *sides, pairs._latent(name, 1), sharded, steps)
        except AssertionError as error:
            assert "UnsupportedModelError" in str(error) and "[dgxm:P]" in str(error), error
            return True
    return False


def _worker(comfy, monkeypatch, name, sides, nvfp4, added=0):  # noqa: F811
    """Whether the Worker refuses the list at any step and any amount of free memory.
    ``added`` counts the entries ComfyUI makes for an area."""
    boundary = _patchers(False, 1)(comfy, name).model.model_sampling.percent_to_sigma(0.1)
    windows = any("percent" in key for side in sides for _text, extras in side for key in extras)
    steps = (1.0, boundary, 0.1) if windows else (0.5,)
    held = sum(map(len, sides)) + added
    return any(_refuses(comfy, monkeypatch, name, sides, nvfp4, holds, steps)
               for holds in (range(held + 1, 0, -1) if held > 2 else (held, 1)))


@pytest.mark.parametrize("nvfp4", [False, True], ids=["plain", "nvfp4"])
@pytest.mark.parametrize("name", NAMES)
def test_auto_leaves_cfg2_only_where_the_worker_may_refuse(comfy, monkeypatch, name, nvfp4):  # noqa: F811
    family = pairs.MODELS[name][1]
    answers, wrong = set(), {}
    for case, (prompts, negatives) in LISTS.items():
        sides = _sides(prompts, negatives, masked=name in PER_COND_NAMES)
        driver, worker = (_driver(family, sides, nvfp4, monkeypatch),
                          _worker(comfy, monkeypatch, name, sides, nvfp4))
        answers.add(worker)
        if driver != worker:
            wrong[case] = {"driver leaves": driver, "Worker refuses": worker}
    assert not wrong
    assert answers == {False, True}


STRENGTH_0 = ("the prompts, at strength 0", "both sides, one at strength 0")


@pytest.mark.parametrize("nvfp4", [False, True], ids=["plain", "nvfp4"])
@pytest.mark.parametrize("on", ["both sides", "the prompts", "the prompts, for both", "two groups",
                                "the prompts, at strength 0", "both sides, one at strength 0"])
@pytest.mark.parametrize("held", ["control", "hooks"])
@pytest.mark.parametrize("name", NAMES)
def test_auto_reads_hooks_and_controlnets_as_the_worker_does(comfy, monkeypatch, name, held, on, nvfp4):  # noqa: F811
    if held == "control" and name not in toys.MODELS:
        pytest.skip("the toy ControlNet is made for the other families")

    def make(strength=1.0):
        return toys._toy_control(comfy, name)[0] if held == "control" else _hook_lora(comfy, name, strength)

    one = make()
    if on in (STRENGTH_0 if held == "control" else ("the prompts, for both",)):
        pytest.skip("ComfyUI hands on a ControlNet only, and only a hook LoRA has an empty group")
    extras = {"both sides": ({held: one},) * 2, "the prompts": ({held: one}, PLAIN),
              "the prompts, for both": ({held: one, "control_apply_to_uncond": True}, PLAIN),
              "two groups": ({held: one}, {held: make()}),
              "the prompts, at strength 0": ({held: make(0.0)}, PLAIN),
              "both sides, one at strength 0": ({held: one}, {held: make(0.0)})}[on]
    wrong = {}
    for case in ("40 against 40", "40 against 24", "40+24 against 24", "40+24 against 40+24", "40+24 against 32",
                 "40+24 against 40+32", "24+24 against 24+24", "negatives in turn"):
        sides = _sides(*LISTS[case], extras, masked=name in PER_COND_NAMES)
        driver, worker = (_driver(pairs.MODELS[name][1], sides, nvfp4, monkeypatch),
                          _worker(comfy, monkeypatch, name, sides, nvfp4))
        if driver != worker:
            wrong[case] = {"driver leaves": driver, "Worker refuses": worker}
        if len(sides[0]) == len(sides[1]) == 1:  # an ordinary pair stays on cfg2
            apart = on in ("the prompts", "two groups", "both sides, one at strength 0")
            if name in PER_COND_NAMES:  # whose texts of two lengths never share a call
                apart = apart and case == "40 against 40"
            assert driver is apart, case
    assert not wrong


HALF = torch.cat([torch.ones(1, 16, 8), torch.zeros(1, 16, 8)], dim=2)
ORDINARY = {
    "an area on the prompt": ({"area": (8, 8, 0, 0)}, PLAIN),
    "an area on both sides": ({"area": (8, 8, 0, 0)},) * 2,
    "a mask": ({"mask": HALF, "mask_strength": 1.0}, PLAIN),
    "a timestep range": (EARLY, PLAIN),
    "an area over the whole latent": ({"area": (16, 16, 0, 0)}, PLAIN),
    "a mask set to its bounds": ({"mask": HALF, "set_area_to_bounds": True}, PLAIN),
    "an area in percent": ({"area": ("percentage", 0.5, 0.5, 0.0, 0.5)}, PLAIN),
}


@pytest.mark.parametrize("nvfp4", [False, True], ids=["plain", "nvfp4"])
@pytest.mark.parametrize("name", ["Chroma", "QwenImage", "Krea2", "Boogu", "Omnigen2", "LongCatImage"])
def test_an_ordinary_pair_leaves_cfg2_only_for_an_area(comfy, monkeypatch, name, nvfp4):  # noqa: F811
    """One prompt and one negative, with an area, a mask or a range. ComfyUI gives the negative
    a second entry for the prompt's area, so an NVFP4 file can meet calls that no rank has whole.
    With an area over the whole latent all three can make one call, whatever the weights."""
    config, family, shape = pairs.MODELS[name]
    monkeypatch.setitem(pairs.MODELS, name, (config, family, (*shape[:-2], 16, 16)))
    latent, wrong = pairs._latent(name, 1), {}
    # ComfyUI itself fails on the last two for a latent with a frame axis.
    cases = list(ORDINARY.items())[:None if len(shape) == 3 else 5]
    for rows in ((40, 40), (40, 24)):
        for case, extras in cases:
            sides = _sides([(rows[0], PLAIN)], [(rows[1], PLAIN)], extras, masked=name in PER_COND_NAMES)
            added = 2 if "area" in case or "bounds" in case else 0
            driver, worker = (_driver(family, sides, nvfp4, monkeypatch, latent),
                              _worker(comfy, monkeypatch, name, sides, nvfp4, added))
            # Plain weights: Boogu and LongCat never join texts of two lengths.
            one_call = "whole" in case and (rows == (40, 40) or name not in (*PER_COND_NAMES, "LongCatImage"))
            if driver != worker or (not nvfp4 and driver is not one_call):
                wrong[case, rows] = {"driver leaves": driver, "Worker refuses": worker}
    assert not wrong


@pytest.mark.parametrize("name", sorted(toys.MODELS))
def test_an_empty_hook_group_counts_where_a_controlnet_brings_a_hook(comfy, monkeypatch, name):  # noqa: F811
    """ComfyUI joins a ControlNet's own hooks to each entry's group, so the two sides then hold two."""
    control = toys._toy_control(comfy, name)[0]
    control.extra_hooks = _hook_lora(comfy, name, 1.0)
    for hooks, leaves in (({}, False), ({"hooks": _hook_lora(comfy, name, 0.0)}, True)):
        sides = _sides([(40, hooks)], [(40, PLAIN)], ({"control": control},) * 2)
        assert _driver(pairs.MODELS[name][1], sides, False, monkeypatch) is leaves
        assert _worker(comfy, monkeypatch, name, sides, False) is leaves


def test_a_rank_that_runs_two_lengths_in_one_call_leaves_cfg2(comfy, monkeypatch):  # noqa: F811
    """Chroma cuts each call to the text length it holds. The hook on one entry a side makes each
    rank run its own calls, and the padded negatives of 40 and 24 then share one."""
    hook = {"hooks": _hook_lora(comfy, "Chroma", 1.0)}
    for last, leaves in ((24, True), (40, False)):
        sides = _sides([(40, PLAIN), (40, hook)], [(40, PLAIN), (40, hook), (last, PLAIN)])
        assert _driver(pairs.MODELS["Chroma"][1], sides, False, monkeypatch) is leaves
        assert _worker(comfy, monkeypatch, "Chroma", sides, False) is leaves


# Lists that the Worker still pads on an NVFP4 file: prompts, negatives, whether each entry has a
# hook, what the last entry of each side adds, the conditionings that fit in memory, and whether
# cfg2 refuses. The pad lets texts of 40 and 24 rows share a call, which one GPU runs apart.
HALF_STRENGTH, DEFAULT = {"strength": 0.5}, {"default": True}
ALL_OF_IT = {"mask": torch.ones(1)}  # made as large as the latent
STILL_PADDED = {
    "memory parts two of one length": ((40, 40, 40), (24,), True, PLAIN, PLAIN, 3, True),
    "with less memory one GPU parts them too": ((40, 40, 40), (24,), True, PLAIN, PLAIN, 2, False),
    "each rank holds the calls of its length": ((40, 40), (24,) * 4, True, PLAIN, PLAIN, 4, False),
    "a default that has nothing left to it": ((40, 40), (24,) * 4, False, PLAIN, DEFAULT, 3, True),
    "whole calls beside such a default": ((40, 40), (24, 24), False, PLAIN, DEFAULT, 2, False),
    "a default that takes the other half": ((40, 40), (24, 24), False, HALF_STRENGTH, DEFAULT, 2, True),
    "two halves leave a default nothing": ((40,) * 3, (24,) * 3, False, HALF_STRENGTH, DEFAULT, 4, False),
    "masks leave a default nothing, and memory parts two": (
        (40, 40), (40, 40, 24, 40), False, ALL_OF_IT, DEFAULT, 3, True),
    "masks leave a default nothing": ((40,) * 3, (24,) * 3, False, ALL_OF_IT, DEFAULT, 4, False),
    "areas leave a default nothing": ((40,) * 3, (24,) * 3, False, {"area": (64, 64, 0, 0)}, DEFAULT, 4, False),
    "a default beside timestep ranges": ((40, 40), (24, 24), False, {"start_percent": 0.0, "end_percent": 1.0},
                                         DEFAULT, 2, False),
    "a default around an area": ((40,) * 3, (24,) * 3, False, {"area": (2, 2, 0, 0)}, DEFAULT, 4, False),
}


@pytest.mark.parametrize("batch", [1, 2])
@pytest.mark.parametrize("case", list(STILL_PADDED))
@pytest.mark.parametrize("name", sorted(toys.MODELS))
def test_a_padded_list_gives_one_gpus_picture_or_refuses(comfy, monkeypatch, name, case, batch):  # noqa: F811
    prompts, negatives, hooked, every, last, holds, refused = STILL_PADDED[case]
    every = {**every, **({"hooks": _hook_lora(comfy, name, 1.0)} if hooked else {})}
    if "mask" in every:
        every["mask"] = every["mask"].expand(1, *pairs.MODELS[name][2][-2:])
    sides = _sides(*([(rows, last if last and at == len(side) - 1 else every) for at, rows in enumerate(side)]
                     for side in (prompts, negatives)))
    x, patcher = pairs._latent(name, batch), _patchers(True, holds * batch)
    monkeypatch.setattr(toys, "_peak_reading_patcher", patcher)
    if refused:
        with pytest.raises(AssertionError, match=r"UnsupportedModelError.*this NVFP4 file"):
            toys._two_ranks_at_once(comfy, monkeypatch, name, *sides, x)
        return
    stock, _calls = pairs._run(comfy[:6], patcher(comfy, name), *sides, x, {})
    outputs, _calls = toys._two_ranks_at_once(comfy, monkeypatch, name, *sides, x)
    # A rank's smaller batch rounds by up to 1e-4 on these models. A wrong scale moves them by 2e-3 or more.
    assert max(float((got - want).abs().max()) for out in outputs for got, want in zip(out, stock, strict=True)) < 5e-4


@pytest.mark.parametrize(("entries", "leaves"), [(2, False), (3, True), (4, False)])
@pytest.mark.parametrize("name", [*sorted(toys.MODELS), "Krea2"])
def test_auto_leaves_cfg2_where_memory_can_part_a_hooked_list(comfy, monkeypatch, name, entries, leaves):  # noqa: F811
    """As many prompts of one length as negatives of another, one hook on all. Memory for two
    parts three of a length into one and two, and the padded six into three pairs."""
    hook = {"hooks": _hook_lora(comfy, name, 1.0)}
    sides = _sides([(40, hook)] * entries, [(24, hook)] * entries)
    assert _driver(pairs.MODELS[name][1], sides, True, monkeypatch) is leaves
    assert _worker(comfy, monkeypatch, name, sides, True) is leaves


def test_what_the_driver_cannot_read_leaves_cfg2():
    """Two prompts of one length and as many negatives run on every family and file. With an
    entry that the driver does not read, cfg2 cannot be shown to run them, so auto leaves it."""
    def leaves(rule="pad", rows=(24, 24), against=(24, 24), nvfp4=False, **extras):
        sides = _sides([(rows[0], extras), *((count, PLAIN) for count in rows[1:])], [(n, PLAIN) for n in against])
        return cfg_list_plan.leaves_cfg2(_plan(sides, torch.zeros(1, 16, 8, 8))[0], rule, 2, lambda: nvfp4)

    assert not leaves()
    for extras in ({"default": True}, {"gligen": ("position", object(), [])}, {"timestep_start": 1.0},
                   {"start_percent": "early"},
                   {"attention_mask": torch.tensor([[1] * 23 + [0]])}):
        assert leaves(**extras), extras
    # A range that is no number: without the first prompt the rest would run.
    assert leaves(rows=(24, 24, 24), end_percent=float("nan"))
    # A mask on every entry that keeps not every row: which rows count is not known, though all agree.
    gaps = _sides([(24, PLAIN)] * 2, [(24, PLAIN)] * 2, ({"attention_mask": torch.tensor([[1] * 23 + [0]])},) * 2)
    assert cfg_list_plan.leaves_cfg2(_plan(gaps, torch.zeros(1, 16, 8, 8))[0], "pad", 2, lambda: False)
    # One prompt and one negative run whatever their inputs, but for the two the Worker does not read.
    for extras, answer in (({"attention_mask": torch.tensor([[1] * 23 + [0]])}, False),
                           ({"timestep_start": 1.0}, False),
                           ({"reference_latents": [torch.zeros(1, 16, 4, 4)]}, False),
                           ({"default": True}, True), ({"gligen": ("position", object(), [])}, True)):
        assert leaves(rows=(24,), against=(40,), **extras) is answer, extras
    # Unlike inputs may or may not share a call: three entries of one length then make one or two.
    references = {"reference_latents": [torch.zeros(1, 16, 4, 4)]}
    assert leaves("none", against=(24,), **references)
    # Apart, the call that the second prompt shares with a negative spans the ranks.
    assert leaves("none", rows=(40, 24), against=(40, 24), nvfp4=True, **references)
    assert not leaves("none", rows=(40, 24), against=(40, 24), nvfp4=True)
    # Inputs of three kinds could share calls in more ways than the driver asks about.
    unlike = _sides([(24, {"reference_latents": [torch.zeros(1, 16, side, side)]}) for side in (4, 6)],
                    [(24, PLAIN)] * 2)
    assert cfg_list_plan.leaves_cfg2(_plan(unlike, torch.zeros(1, 16, 8, 8))[0], "pad", 2, lambda: False)


def _ranged(sides, *ranges):
    """The two sides after ComfyUI's Conditioning Set Timestep Range, where a side has one."""
    node = importlib.import_module("nodes").ConditioningSetTimestepRange()
    return [side if window is None else node.set_range(side, *window)[0]
            for side, window in zip(sides, ranges, strict=True)]


WHOLE = (0.0, 1.0)
TIMED = {"the prompt": ((0.0, 0.5), None), "the negative": (None, (0.2, 1.0)), "both": ((0.0, 0.5),) * 2,
         "in turn": ((0.0, 0.5), (0.5, 1.0))}
# The cfg2 rows that take a pair by its text rows, each with a file it does so for.
BY_ROWS = [("chroma", 1024, "bf16"), ("chroma", 1216, "bf16"), ("krea2", 1280, "bf16"),
           ("qwen_image", 1280, "fp8_scaled"), ("boogu", 1024, "fp8_scaled")]


def _auto(monkeypatch, tmp_path, family, px, layout, sides, *, pixel=False, **options):
    """auto's route by the tags that a sampler node puts on the latent, and its reason."""
    model = routes._model(monkeypatch, tmp_path, family, layout, 2)
    model.options.update(options)
    samples = torch.zeros((1, 3, px, px) if pixel else (1, 16, px // 8, px // 8))
    if pixel:
        monkeypatch.setattr(routes.latent_scale, "comfy_spatial_downscale", lambda _path: 1)
    latent = render_preflight.sampler_latent(
        {"samples": samples}, "euler", text_rows_differ(*sides), cfg_value=4.0,
        calls={"positive": sides[0], "negative": sides[1]})
    topology, sage, reason = common._resolve_topology_for_latent(model, latent, 4.0, 2)
    return topology.describe(), sage, reason


@pytest.mark.parametrize(("family", "px", "layout"), BY_ROWS)
def test_a_timed_pair_is_no_plain_pair(comfy, monkeypatch, tmp_path, family, px, layout):  # noqa: F811
    """No cfg2 row was measured on a pair of which one side stops or starts within the schedule,
    so the rows that take only a pair of different text rows leave it to Ulysses. ComfyUI's node
    with its own defaults, 0 to 1, changes nothing."""
    def route(rows, *ranges):
        sides = _ranged(_sides([(rows, PLAIN)], [(24, PLAIN)], masked=family == "boogu"), *ranges)
        assert not any(ranges) or any("start_percent" in entry[1] for side in sides for entry in side)
        return _auto(monkeypatch, tmp_path, family, px, layout, sides), text_rows_equal(*sides)

    plain, equal = route(40, None, None), route(24, None, None)
    assert (plain[0][0], plain[1]) == ("cfg2", False) and (equal[0][0], equal[1]) == ("uly2", True)
    for ranges in ((WHOLE, None), (None, WHOLE), (WHOLE, WHOLE)):
        assert (route(40, *ranges), route(24, *ranges)) == (plain, equal), ranges
    for case, ranges in TIMED.items():
        for rows in (40, 24):
            timed, says_equal = route(rows, *ranges)
            assert timed == equal[0] and not says_equal, (case, rows)


def test_a_clip_hook_schedule_is_a_range_too(comfy):  # noqa: F811
    """ComfyUI's Set CLIP Hooks can schedule the text encoder and leave the hooks off the
    conditioning, which then holds only the range that each text was encoded for."""
    from comfy import hooks, sd

    def encoded(*starts):
        group = hooks.create_hook_lora({}, 1.0, 1.0)
        if starts:
            frames = hooks.HookKeyframeGroup()
            for at, start in enumerate(starts):
                frames.add(hooks.HookKeyframe(strength=1.0 - at / 2, start_percent=start))
            group.set_keyframes_on_hooks(frames)
        nothing = lambda *_args, **_kwargs: None  # noqa: E731
        clip = SimpleNamespace(
            patcher=SimpleNamespace(forced_hooks=group, load_device=torch.device("cpu"), patch_hooks=nothing),
            use_clip_schedule=True, layer_idx=None, load_model=nothing, apply_hooks_to_conds=None,
            cond_stage_model=SimpleNamespace(
                reset_clip_options=nothing, set_clip_options=nothing,
                encode_token_weights=lambda _tokens: (torch.zeros(1, 40, 8), None)))
        clip.add_hooks_to_dict = lambda options: sd.CLIP.add_hooks_to_dict(clip, options)
        return sd.CLIP.encode_from_tokens_scheduled(clip, {}, show_pbar=False)

    negative = _sides([], [(24, PLAIN)])[1]
    (whole,), parts = encoded(), encoded(0.0, 0.5)
    assert [(entry[1]["clip_start_percent"], entry[1]["clip_end_percent"]) for entry in (whole, *parts)] == \
        [WHOLE, (0.0, 0.5), (0.5, 1.0)]
    assert text_rows_differ([whole], negative)
    assert not any(text_rows_differ([part], negative) for part in parts)


def test_a_timed_radiance_pair_goes_where_the_worker_runs_it(comfy, monkeypatch, tmp_path):  # noqa: F811
    """On a pixel-space latent the Worker refuses to pad a pair, and leaves one with a keep-mask
    as it came. A timed pair is read entry by entry, as a pair with a ControlNet is, so with a
    mask it keeps cfg2 on a file whose row takes every pair."""
    from dgx_monarch.adapters.base import UnsupportedModelError

    pixel = torch.zeros(1, 3, 64, 64)
    for ranges, masked in itertools.product(TIMED.values(), (False, True)):
        sides = _ranged(_sides([(40, PLAIN)], [(24, PLAIN)], masked=masked), *ranges)
        cast = _auto(monkeypatch, tmp_path, "chroma", 1024, "bf16", sides, pixel=True, weight_dtype="fp8_e4m3fn")
        bf16 = _auto(monkeypatch, tmp_path, "chroma", 1024, "bf16", sides, pixel=True)
        assert (cast[0], bf16[0]) == ("cfg2" if masked else "uly2", "uly2"), cast[2]
        if masked:
            out = equalize_cond_lengths(ChromaAdapter(), *sides, pixel)
            assert out[0] is sides[0] and out[1] is sides[1]
        else:
            with pytest.raises(UnsupportedModelError, match="pixel-space cfg-parallel"):
                equalize_cond_lengths(ChromaAdapter(), *sides, pixel)


def test_a_range_over_the_whole_schedule_leaves_two_sides_alike(comfy, monkeypatch, tmp_path):  # noqa: F811
    """Two prompts and the same lengths as negatives, with ComfyUI's range node at its defaults on
    one side: they run at the same steps, so the Worker pads nothing and Radiance keeps cfg2. A
    real range on one side leaves the sides unlike, and the Worker refuses to pad them there."""
    from dgx_monarch.adapters.base import UnsupportedModelError

    pixel, two = torch.zeros(1, 3, 64, 64), [(40, PLAIN), (24, PLAIN)]
    for ranges, alike in (((WHOLE, None), True), ((None, WHOLE), True), ((WHOLE, WHOLE), True),
                          *((window, window[0] == window[1]) for window in TIMED.values())):
        sides = _ranged(_sides(two, two), *ranges)
        route = _auto(monkeypatch, tmp_path, "chroma", 1024, "bf16", sides, pixel=True, weight_dtype="fp8_e4m3fn")
        assert route[0] == ("cfg2" if alike else "uly2"), (ranges, route[2])
        if alike:
            out = equalize_cond_lengths(ChromaAdapter(), *sides, pixel)
            assert out[0] is sides[0] and out[1] is sides[1]
        else:
            with pytest.raises(UnsupportedModelError, match="pixel-space cfg-parallel"):
                equalize_cond_lengths(ChromaAdapter(), *sides, pixel)


@pytest.mark.parametrize("nvfp4", [False, True], ids=["plain", "nvfp4"])
@pytest.mark.parametrize("name", NAMES)
def test_the_worker_runs_two_sides_that_differ_in_a_whole_range(comfy, monkeypatch, name, nvfp4):  # noqa: F811
    two = [(40, PLAIN), (24, PLAIN)]
    for ranges in ((WHOLE, None), (None, WHOLE)):
        sides = _ranged(_sides(two, two, masked=name in PER_COND_NAMES), *ranges)
        assert not _driver(pairs.MODELS[name][1], sides, nvfp4, monkeypatch)
        assert not _worker(comfy, monkeypatch, name, sides, nvfp4)


def test_every_family_with_a_cfg2_row_is_held_here():
    from dgx_monarch.topology_table import AUTO_TABLE

    rules = {pairs.MODELS[name][1]: cfg_list_rule_for(pairs.MODELS[name][1]) for name in NAMES}
    assert {rule.family for rule in AUTO_TABLE if rule.topology.get("cfg", 1) > 1} <= set(rules)
    assert (rules["boogu"], rules["omnigen2"], cfg_list_rule_for("nobody")) == (PER_COND, PER_COND, "none")
