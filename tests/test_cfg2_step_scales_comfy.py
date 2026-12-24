"""cfg2 with NVFP4 activation scales that follow the calls ComfyUI makes at each step.

An NVFP4 layer without a static input scale takes one activation scale over each
model call. ComfyUI settles at every step which conditionings share a call: among
others, only those that run at that step and hold the same number of text rows. The
ranks must take their scales over those calls, whatever else the list of prompts
holds, or refuse. The models, their layers that read one peak a call and the two
ranks are those of tests/test_cfg2_control_pairs_comfy.py.
"""
from __future__ import annotations

import pytest

import test_cfg2_control_pairs_comfy as toys
import test_cfg2_unequal_pairs_comfy as pairs
from test_cfg2_control_pairs_comfy import _clean, comfy  # noqa: F401  (fixtures)

EARLY, LATE = {"start_percent": 0.0, "end_percent": 0.1}, {"start_percent": 0.1, "end_percent": 1.0}
STEPS = (1.0, 0.5)   # one on each side of the boundary between EARLY and LATE

# The prompts and the negatives by text rows, and one GPU's calls (conditionings, rows) at each step.
ONE_GPUS_CALLS = {
    "negatives in turn": ([(40, {})], [(24, EARLY), (40, LATE)], ([(1, 40), (1, 24)], [(2, 40)])),
    "prompts in turn": ([(40, EARLY), (24, LATE)], [(40, {})], ([(2, 40)], [(1, 24), (1, 40)])),
    "a second prompt late": ([(40, {}), (24, LATE)], [(40, {}), (24, LATE)], ([(2, 40)], [(2, 40), (2, 24)])),
    "one length": ([(40, {})], [(40, EARLY), (40, LATE)], ([(2, 40)], [(2, 40)])),
    "two lengths": ([(40, {})], [(24, EARLY), (24, LATE)], ([(1, 40), (1, 24)],) * 2),
    "twice the rows": ([(48, {})], [(24, {})], ([(1, 48), (1, 24)],) * 2),
    "two and two of one length": ([(40, {}), (40, {})], [(24, {}), (24, {})], ([(2, 40), (2, 24)],) * 2),
}
# The same, where the ranks do not hold equally many calls.
UNLIKE_NUMBERS = {
    "two against one": ([(40, {}), (24, {})], [(32, {})], ([(1, 40), (1, 24), (1, 32)],) * 2),
    "two lengths against one": ([(40, {}), (24, {})], [(32, {}), (32, {})], ([(1, 40), (1, 24), (2, 32)],) * 2),
}
# One GPU joins a prompt and a negative, or three entries, and another entry keeps the ranks from
# an even split. In the first a step before it is even.
NOT_SHARED = {
    "one of two joined": ([(40, {}), (24, LATE)], [(40, {}), (32, LATE)],
                          ([(2, 40)], [(2, 40), (1, 24), (1, 32)])),
    "three of one length": ([(40, {}), (24, {})], [(40, {}), (40, {})], ([(3, 40), (1, 24)],) * 2),
}


def _sides(comfy, name, prompts, negatives, controlled):  # noqa: F811
    held = {"control": toys._toy_control(comfy, name)[0]} if controlled else {}
    return [[entry for at, (rows, options) in enumerate(entries)
             for entry in pairs._prompt(rows, seed + at, **options, **held)]
            for seed, entries in ((1, prompts), (5, negatives))]


def _one_gpu(comfy, name, sides, x, stocks_calls):  # noqa: F811
    outputs = []
    for step, expected in zip(STEPS, stocks_calls, strict=True):
        out, calls = pairs._run(comfy[:6], toys._peak_reading_patcher(comfy, name), *sides, x, {}, step)
        assert sorted(call[:2] for call in calls) == sorted(expected)
        outputs += out
    return outputs


def _assert_one_gpus_pictures(comfy, monkeypatch, name, case, controlled, sharded_weights=False):  # noqa: F811
    prompts, negatives, stocks_calls = case
    x, sides = pairs._latent(name, 1), _sides(comfy, name, prompts, negatives, controlled)
    stock = _one_gpu(comfy, name, sides, x, stocks_calls)
    outputs, _calls = toys._two_ranks_at_once(comfy, monkeypatch, name, *sides, x, sharded_weights, STEPS)
    for at in range(len(STEPS)):
        pairs._assert_stocks_outputs(stock[2 * at:2 * at + 2], [out[2 * at:2 * at + 2] for out in outputs])


@pytest.mark.parametrize("sharded_weights", [False, True], ids=["cfg2", "cfg2+fsdp"])
@pytest.mark.parametrize("controlled", [False, True], ids=["plain", "ControlNet"])
@pytest.mark.parametrize("case", list(ONE_GPUS_CALLS))
@pytest.mark.parametrize("name", sorted(toys.MODELS))
def test_the_scale_follows_the_calls_of_the_step(comfy, monkeypatch, name, case, controlled, sharded_weights):  # noqa: F811
    _assert_one_gpus_pictures(comfy, monkeypatch, name, ONE_GPUS_CALLS[case], controlled, sharded_weights)


@pytest.mark.parametrize("controlled", [False, True], ids=["plain", "ControlNet"])
@pytest.mark.parametrize("case", list(UNLIKE_NUMBERS))
@pytest.mark.parametrize("name", sorted(toys.MODELS))
def test_a_list_of_unlike_prompts_runs_comfyuis_own_calls(comfy, monkeypatch, name, case, controlled):  # noqa: F811
    _assert_one_gpus_pictures(comfy, monkeypatch, name, UNLIKE_NUMBERS[case], controlled)


@pytest.mark.parametrize("controlled", [False, True], ids=["plain", "ControlNet"])
@pytest.mark.parametrize("case", list(NOT_SHARED))
@pytest.mark.parametrize("name", sorted(toys.MODELS))
def test_a_call_the_ranks_cannot_share_evenly_refuses(comfy, monkeypatch, name, case, controlled):  # noqa: F811
    prompts, negatives, stocks_calls = NOT_SHARED[case]
    x, sides = pairs._latent(name, 1), _sides(comfy, name, prompts, negatives, controlled)
    _one_gpu(comfy, name, sides, x, stocks_calls)
    with pytest.raises(AssertionError, match=r"UnsupportedModelError.*this NVFP4 file"):
        toys._two_ranks_at_once(comfy, monkeypatch, name, *sides, x, False, STEPS)


@pytest.mark.parametrize("name", sorted(toys.MODELS))
def test_a_padded_list_runs_where_each_rank_holds_whole_calls_of_one_gpu(comfy, monkeypatch, name):  # noqa: F811
    """With a hook group in a list the Worker pads every entry to one length, which joins the two
    hooked prompts with the hooked negative. One GPU runs the prompts in one call and the negative
    in another, and so do the ranks."""
    hooked = {"hooks": comfy[5].HookGroup()}
    case = ([(40, hooked), (40, hooked), (40, {})], [(24, hooked), (24, {})],
            ([(2, 40), (1, 24), (1, 40), (1, 24)],) * 2)
    _assert_one_gpus_pictures(comfy, monkeypatch, name, case, controlled=False)


@pytest.mark.parametrize("name", sorted(toys.MODELS))
def test_a_padded_call_of_two_text_lengths_refuses(comfy, monkeypatch, name):  # noqa: F811
    """With memory for two entries a call, the pad joins the two entries of each side, and a rank
    would take one scale over both. One GPU makes a call for each of the four lengths."""
    monkeypatch.setattr(comfy[0].BaseModel, "memory_required", lambda _model, shape, **_conds: float(shape[0]))
    monkeypatch.setattr(comfy[4].ModelPatcher, "get_free_memory", lambda *_args: 3.1, raising=False)
    hooked = {"hooks": comfy[5].HookGroup()}
    x = pairs._latent(name, 1)
    sides = _sides(comfy, name, [(40, hooked), (24, hooked)], [(32, hooked), (16, hooked)], False)
    _one_gpu(comfy, name, sides, x, ([(1, 40), (1, 24), (1, 32), (1, 16)],) * 2)
    with pytest.raises(AssertionError, match=r"UnsupportedModelError.*this NVFP4 file"):
        toys._two_ranks_at_once(comfy, monkeypatch, name, *sides, x, False, STEPS)
