"""The per-cond dispatch and the batch split divide a step as ComfyUI calls it.

ComfyUI turns the conditionings of one step into model calls (comfy/samplers.py
``_calc_cond_batch``): those that concatenate share a call, but only while half
as much again as the call's ``memory_required`` is free. The dispatch reads the
same calls. A pair ComfyUI splits for memory gives cfg-parallel no batch to
split, so each rank runs one of the two calls, which is what one GPU runs. A
longer list whose calls all split keeps the batch split. Under fsdp, where
every model call gathers weights over all ranks, the ranks make the same number
of calls or none. tests/test_cfg2_unequal_pairs_comfy.py holds the rule against
ComfyUI's own loop; this file holds the parts that need no ComfyUI.
"""
from __future__ import annotations

import types

import pytest
import torch

import dgx_monarch.adapters.cfg_dispatch as cfg_dispatch
import dgx_monarch.adapters.cfg_parallel as cfg_parallel
from dgx_monarch.adapters.base import UnsupportedModelError
from test_cfg_paths import (
    _ConstantFamilyAdapter,
    _install_patcher_extension,
    _naming_reducers,
    _scaled_tree,
    _ScaledCondBatch,
    _ToyCond,
    _ToyCondBatch,
)

AMPLE = 1e9


class _SizedCond(_ToyCond):
    """A toy cond that also answers comfy's ``size``, which the memory rule reads."""

    def process_cond(self, batch_size, area=None, **kwargs):
        return _SizedCond(super().process_cond(batch_size, area, **kwargs).cond, self.verdict)

    def size(self):
        return list(self.cond.shape)


class _Model:
    """What ``_calc_cond_batch`` reads of a model: an estimate, 50 a row, and the
    free memory. A pair on a latent of one row needs 150."""

    def __init__(self, free):
        self.asked: list = []
        self.current_patcher = types.SimpleNamespace(get_free_memory=lambda _device: free)

    def memory_required(self, input_shape, cond_shapes):
        self.asked.append((list(input_shape), dict(cond_shapes)))
        return 50.0 * input_shape[0]


def _entry(length, weight=1.0, **keys):
    return {"model_conds": {"c_crossattn": _SizedCond(torch.ones(1, length, 2))},
            "weight": weight, **keys}


def _pair(**keys):
    return [[_entry(9, 2.0, **keys)], [_entry(9, 5.0)]]


def _path(monkeypatch, model, conds, *, rank=0, sharded_weights=False, inner=None, latent=(1, 3)):
    """The path one rank of two takes at the step 1.0, and the conditionings it ran."""
    pe = _install_patcher_extension(monkeypatch)
    monkeypatch.setattr(cfg_dispatch, "cfg_world", lambda: 2)
    monkeypatch.setattr(cfg_dispatch, "cfg_rank", lambda: rank)
    monkeypatch.setattr(cfg_parallel, "_all_gather_cfg", lambda local: torch.cat([local] * 2))
    options: dict = {}
    cfg_dispatch.install_cond_dispatch_wrapper(
        _ConstantFamilyAdapter(), options, sharded_weights=sharded_weights)
    inner = inner or _ToyCondBatch()
    pe.WrapperExecutor.new_executor(inner, pe.get_all_wrappers(
        pe.WrappersMP.CALC_COND_BATCH, options, is_model_options=True)).execute(
            model, conds, torch.ones(latent), torch.tensor([1.0]), options)
    return cfg_dispatch.cfg_path_taken(), inner.seen


@pytest.mark.parametrize("free, path", [(151.0, "slice"), (150.0, "dispatch"), (10.0, "dispatch")])
def test_a_pair_shares_one_call_only_above_comfys_line(monkeypatch, free, path):
    """The comparison is comfy's own and strict: 1.5 times the estimate must be
    under the free memory."""
    ran = [(0, 9), (1, 9)]
    for rank in (0, 1):
        assert _path(monkeypatch, _Model(free), _pair(), rank=rank) == (
            path, ran if path == "slice" else [ran[rank]])


def test_the_estimate_is_asked_for_the_whole_group(monkeypatch):
    """Two conditionings on a latent of two rows are a call of four rows, and
    each cond's size is read at the latent batch, as comfy reads it."""
    model = _Model(free=10.0)
    _path(monkeypatch, model, _pair(), latent=(2, 3))
    assert model.asked == [([4, 3], {"c_crossattn": [[2, 9, 2], [2, 9, 2]]})]


@pytest.mark.parametrize("willing", [0, 1])
def test_the_conditioning_that_may_join_is_the_one_asked(willing):
    """ComfyUI asks each later conditioning whether it concatenates with the
    first, never the first about the later one."""
    entries = [_entry(9), _entry(9)]
    for index, entry in enumerate(entries):
        entry["model_conds"]["c_crossattn"].can_concat = lambda _other, index=index: index == willing
    for entry in entries:
        entry["model_conds"]["c_crossattn"].process_cond = (
            lambda batch_size, area=None, value=entry["model_conds"]["c_crossattn"]: value)
    calls = cfg_dispatch.comfy_calls(object(), entries, torch.ones(1, 3))
    assert calls == ([[1, 0]] if willing else [[0], [1]])


@pytest.mark.parametrize("keys", [{"default": True}, {"gligen": ("position", object(), None)},
                                  {"hooks": object()}, {"control": object()}])
def test_a_cond_the_rule_does_not_read_keeps_the_slice_path(monkeypatch, keys):
    """A default cond, a gligen patch, and a hook group or a control object
    that only one of the two carries."""
    model = _Model(free=10.0)
    assert _path(monkeypatch, model, _pair(**keys))[0] == "slice"
    assert model.asked == []


def test_a_model_without_a_patcher_keeps_the_slice_path(monkeypatch):
    """The agreement on free memory skips such a model too, so its figure would
    be this rank's alone (actor/cond_batch_agreement.py)."""
    model = _Model(free=10.0)
    model.current_patcher = None
    assert _path(monkeypatch, model, _pair())[0] == "slice"


@pytest.mark.parametrize("sharded_weights", [False, True])
def test_a_mask_a_range_and_a_shared_hook_group_are_read(monkeypatch, sharded_weights):
    """A mask weighs an output and changes no call. Neither does a timestep range
    the step lies in, nor one hook group and one control that both sides share."""
    shared = {"hooks": object(), "control": object()}
    for ours, theirs in (({"mask": torch.ones(1, 8, 8)}, {}),
                         ({}, {"timestep_start": 1.0, "timestep_end": 1.0}), (shared, shared)):
        conds = [[_entry(9, **ours)], [_entry(5, **theirs)]]
        assert _path(monkeypatch, _Model(AMPLE), conds,
                     sharded_weights=sharded_weights) == ("dispatch", [(0, 9)])


@pytest.mark.parametrize("key", ["hooks", "control"])
def test_two_hook_groups_or_controls_share_no_call(monkeypatch, key):
    """comfy never joins conditionings of two hook groups, or of two control
    objects. Where both sides carry the same two, each group's prompt and
    negative make one call, and both calls split between the ranks."""
    one, other = object(), object()
    entries = [_entry(9, **{key: value}) for value in (one, other, one, other)]
    assert cfg_dispatch.comfy_calls(None, entries, torch.ones(1, 3)) == [[2, 0], [3, 1]]
    assert _path(monkeypatch, _Model(AMPLE), [entries[:2], entries[2:]])[0] == "slice"


@pytest.mark.parametrize("sharded_weights", [False, True])
def test_a_cond_outside_its_timestep_range_takes_no_part(monkeypatch, sharded_weights):
    """Of two prompts that follow each other one runs at a step, so each rank has
    one call, and the hook group of the one that waits mixes with nothing."""
    waits = _entry(8, timestep_start=0.5, hooks=object())
    ended = _entry(8, timestep_end=1.5, hooks=object())
    for prompts in ([_entry(7), waits], [ended, _entry(7)]):
        assert _path(monkeypatch, _Model(AMPLE), [prompts, [_entry(5)]], rank=1,
                     sharded_weights=sharded_weights) == ("dispatch", [(1, 5)])


def test_a_call_that_leaves_one_rank_idle_is_no_call_for_fsdp(monkeypatch):
    """With the negative's range over, one GPU makes one call for the prompt. One
    rank makes it whole, but under fsdp its peer would have to gather weights
    for it. A latent of two rows is one conditioning all the same, which the
    slice cannot halve. An empty step has nothing to run."""
    conds = [[_entry(9)], [_entry(5, timestep_end=1.5)]]
    for latent in ((1, 3), (2, 3)):
        assert _path(monkeypatch, _Model(AMPLE), conds, latent=latent)[0] == "dispatch"
        assert _path(monkeypatch, _Model(AMPLE), conds, latent=latent, sharded_weights=True)[0] == "slice"
    nothing = [[_entry(9, timestep_end=1.5)], [_entry(5, timestep_end=1.5)]]
    assert _path(monkeypatch, _Model(AMPLE), nothing)[0] == "slice"


@pytest.mark.parametrize("rows", [1, 2, 4])
@pytest.mark.parametrize("prompt, negative, whole_weights, sharded", [
    ((9, 8), (5,), "dispatch", "slice"),          # two calls against one
    ((9, 8), (5, 5), "dispatch", "slice"),        # the same: the two negatives share a call
    ((9, 8), (5, 4), "dispatch", "dispatch"),     # two calls each
    ((9, 9), (5, 5), "dispatch", "dispatch"),     # one call each, comfy's own two
    ((9, 5), (9, 5), "slice", "slice"),           # both calls hold a prompt and a negative
    ((9, 8), (9,), "dispatch", "slice"),
    ((9, 9), (9,), "slice", "slice"),             # one call of three, which refuses
])
def test_under_fsdp_the_ranks_make_equally_many_calls(
        monkeypatch, prompt, negative, whole_weights, sharded, rows):
    """Every model call under fsdp gathers weights over all ranks, so a rank with
    one call more would wait for a peer that is done. Such a list keeps the
    slice path, which refuses it on both ranks before the call that does not
    split. The rows of the latent change none of it: a rank takes whole
    conditionings."""
    conds = [[_entry(length) for length in prompt], [_entry(length) for length in negative]]
    for rank in (0, 1):
        for sharded_weights, path in ((False, whole_weights), (True, sharded)):
            assert _path(monkeypatch, _Model(AMPLE), conds, rank=rank, latent=(rows, 3),
                         sharded_weights=sharded_weights)[0] == path


@pytest.mark.parametrize("batch, labels", [(2, [0]), (4, [1]), (6, [0, 0, 1])])
@pytest.mark.parametrize("variadic", [False, True])
def test_a_call_whose_conditionings_do_not_divide_refuses_though_its_rows_do(
        monkeypatch, batch, labels, variadic):
    """One conditioning of two latents is two rows, and three of two are six. No
    rank can take half of a conditioning, so the call gets the card a call of one
    row gets, on every rank and before the model runs. Four labels of one latent
    split."""
    _install_patcher_extension(monkeypatch)
    ran = []

    class Executor:
        class_obj = None

        def __init__(self):
            self.original = self._variadic if variadic else self._named

        def _named(self, x, transformer_options=None):
            raise AssertionError("signature only")

        def _variadic(self, x, **extra):
            raise AssertionError("signature only")

        def __call__(self, x, *args, **extra):
            ran.append(int(x.shape[0]))
            return x

    monkeypatch.setattr(cfg_parallel, "cfg_world", lambda: 2)
    monkeypatch.setattr(cfg_parallel, "_all_gather_cfg", lambda local: torch.cat([local] * 2))
    wrapper = cfg_parallel.make_cfg_parallel_wrapper(_ConstantFamilyAdapter())
    for rank in (0, 1):
        monkeypatch.setattr(cfg_parallel, "cfg_rank", lambda rank=rank: rank)
        with pytest.raises(UnsupportedModelError) as caught:
            wrapper(Executor(), torch.zeros(batch, 3), transformer_options={
                "cond_or_uncond": labels, "uuids": [str(index) for index in range(len(labels))]})
        assert str(caught.value).startswith(
            f"[dgxm:P] cfg-parallel got a model call of batch={batch}, which does not split into "
            f"2 equal slices of whole conditionings: it holds {len(labels)}.")
    assert ran == []
    wrapper(Executor(), torch.zeros(4, 3), transformer_options={"cond_or_uncond": [0, 0, 0, 1]})
    assert ran == [2]


@pytest.mark.parametrize("fits, path", [(4, "slice"), (3, "slice"), (2, "slice"), (1, "dispatch")])
def test_a_memory_split_into_calls_that_divide_keeps_the_slice(monkeypatch, fits, path):
    """Three prompts and a negative of one length. comfy halves the group of four
    where three fit or two, and two calls of two split between the ranks. Where
    one fits it makes four calls, which do not."""
    conds = [[_entry(9), _entry(9), _entry(9)], [_entry(9)]]
    assert _path(monkeypatch, _Model(75.0 * fits + 1.0), conds)[0] == path


@pytest.mark.parametrize("area, path", [
    ([2, 4, 0, 0], "dispatch"),            # another part of the latent than the negative's
    ([8, 8, 0, 0], "slice"),               # cut to the latent, it covers the whole of it
    ([8, 2, 4, 0, 1, 0], "dispatch"),      # a dimension more than the latent has
])
def test_an_area_decides_as_the_part_of_the_latent_it_covers(monkeypatch, area, path):
    pair = [[_entry(9, area=area)], [_entry(9)]]
    assert _path(monkeypatch, _Model(AMPLE), pair, latent=(1, 3, 4, 4))[0] == path


@pytest.mark.parametrize("free, reducers", [(151.0, ["sp", "cfg"] * 2), (10.0, ["sp"])])
def test_a_memory_split_leaves_nvfp4_the_scale_of_its_own_call(monkeypatch, free, reducers):
    """One GPU that splits the pair measures each conditioning's activation
    scale on its own call, so the ranks merge none between them."""
    named, applied = _naming_reducers()
    tree, _coverage = _scaled_tree({"cfg": 2, "ulysses": 2}, named)
    _path(monkeypatch, _Model(free), _pair(), inner=_ScaledCondBatch(tree.proj))
    assert applied == reducers
