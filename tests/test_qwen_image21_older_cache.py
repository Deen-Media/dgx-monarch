"""ComfyUI's older Qwen Image 2.1 prefix cache, chosen alike on the ranks of a call.

``select_prefix_cache`` picks that cache inside the forward, for the devices cpu
and gpu and for auto under a static patcher. It reads the memory of its own box,
and it cannot find a slot again once another stands before it, so a scheduled
prompt stops ComfyUI on one GPU. The ranks of a pair have to give one answer:
where one GPU completes the render, so do they, and where the slots of a rank
fail, both stop.

The first half drives the rule on fakes. The second half runs ComfyUI's own
``calc_cond_batch`` over a toy of its real model, on one GPU and on a pair whose
two ranks run at once on two threads. A rank that is left in an exchange fails
the test there instead of waiting.
"""
from __future__ import annotations

import contextlib
import itertools
import threading
import types
from types import SimpleNamespace

import pytest
import torch

import dgx_monarch.adapters.qwen_image21 as q21
import dgx_monarch.adapters.qwen_image21_cache_agreement as agreement
from dgx_monarch.adapters import cfg_dispatch, cfg_parallel
from dgx_monarch.adapters import quant_activation_scale as qas
from dgx_monarch.adapters.base import InjectionContext, UnsupportedModelError
from dgx_monarch.refusal import RefusalClass, parse_leading_refusal_tag, untagged
from pad_rows_comfy_helpers import graph_pauses
from test_cfg2_zeroed_negative import _encoded, _Pair, _qwen21, comfy_modules  # noqa: F401

TORCH_SAYS = "Boolean value of Tensor with more than one value is ambiguous"
NONE, STOPPED, UNFILLED, FILLED = "no cache", "stopped", "unfilled", "filled"
LEVELS = [NONE, STOPPED, UNFILLED, FILLED]
CPU, GPU, AUTO, OFF = ({"device": device, "dtype": "default"}
                       for device in ("cpu", "gpu", "auto", "off"))


class _Fake:
    """A model whose stock selection finds one given state."""

    def __init__(self, state, slots=2, says=TORCH_SAYS):
        self.state, self.says, self.keys = state, says, []
        self.prefix_cache = None if state == NONE else SimpleNamespace(slots=[{}] * slots)
        self.current_patcher = SimpleNamespace(is_dynamic=lambda: False)

    def select_prefix_cache(self, key, cache_bytes, device, options):
        self.keys.append(key)
        if self.state == STOPPED:
            raise RuntimeError(self.says)
        cached = self.state == FILLED
        return (None if self.state == NONE else self.prefix_cache), cached


def _groups(monkeypatch, *, cfg=1, dp=1, dispatching=False, gather=None):
    """The degrees this rank reads, and the cfg group's all-gather."""
    monkeypatch.setattr(agreement, "cfg_world", lambda: cfg)
    monkeypatch.setattr(agreement, "_dp_world", lambda: dp)
    monkeypatch.setattr(cfg_dispatch, "dispatch_in_progress", lambda: dispatching)
    monkeypatch.setattr(cfg_parallel, "_all_gather_cfg",
                        gather or (lambda _local: pytest.fail("no exchange may run")))


def _select(model, options=CPU, key=None):
    """The selection as the Worker binds it."""
    q21.QwenImage21Adapter().prepare_base_model(SimpleNamespace(diffusion_model=model))
    return model.select_prefix_cache(torch.zeros(1, 3) if key is None else key, 8,
                                     torch.device("cpu"), options)


@pytest.mark.parametrize(("own", "peer"), list(itertools.product(LEVELS, LEVELS)))
def test_the_cfg_pair_takes_the_lower_state_of_the_two(monkeypatch, own, peer):
    """One rank without room: both go without, a stopped one too. Else one that
    ComfyUI's bookkeeping stops: both refuse. Else one unfilled slot: both fill."""
    _groups(monkeypatch, cfg=2, gather=lambda local: torch.cat(
        [local, local.new_tensor([LEVELS.index(peer)])]))
    model, outcome = _Fake(own), min(own, peer, key=LEVELS.index)
    if outcome == STOPPED:
        with pytest.raises(UnsupportedModelError) as caught:
            _select(model)
        assert str(caught.value) == agreement.PREFIX_CACHE_STOP
        assert (caught.value.__cause__ is not None) is (own == STOPPED)
        return
    cache, cached = _select(model)
    assert cache is (None if outcome == NONE else model.prefix_cache)
    assert cached is (outcome == FILLED)


def test_the_stop_is_class_p_and_names_its_way_out():
    tag = parse_leading_refusal_tag(agreement.PREFIX_CACHE_STOP)
    assert tag is not None and tag.refusal_class is RefusalClass.PHYSICS
    for word in ("ComfyUI on one GPU stops there too", "device to 'off'", "one prompt", "#134"):
        assert word in agreement.PREFIX_CACHE_STOP


@pytest.mark.parametrize("dispatching", [False, True])
def test_ranks_that_share_no_exchange_choose_alone(monkeypatch, dispatching):
    """One GPU and dp2, and a cfg rank that runs its own conditioning."""
    _groups(monkeypatch, cfg=2 if dispatching else 1, dispatching=dispatching)
    for state in (NONE, UNFILLED, FILLED):
        model = _Fake(state)
        assert _select(model) == (model.prefix_cache, state == FILLED)
    with pytest.raises(UnsupportedModelError):
        _select(_Fake(STOPPED))


def test_a_stop_beside_data_parallelism_carries_no_class(monkeypatch):
    """The other group may have had no room for the cache and still be sampling, and
    a class would tell the driver that the whole fleet is done with the render."""
    _groups(monkeypatch, dp=2)
    with pytest.raises(RuntimeError) as caught:
        _select(_Fake(STOPPED))
    assert str(caught.value) == untagged(agreement.PREFIX_CACHE_STOP)
    assert parse_leading_refusal_tag(str(caught.value)) is None


@pytest.mark.parametrize("model", [_Fake(STOPPED, says="CUDA out of memory"), _Fake(STOPPED, slots=1)],
                         ids=["memory", "one-slot"])
def test_another_fault_keeps_its_own_error(monkeypatch, model):
    _groups(monkeypatch)
    with pytest.raises(RuntimeError) as caught:
        _select(model)
    assert str(caught.value) == model.says


def test_the_device_off_exchanges_nothing(monkeypatch):
    _groups(monkeypatch, cfg=2)
    assert _select(_Fake(NONE), OFF) == (None, False)


def test_sharded_weights_take_one_answer_over_the_world(monkeypatch):
    """Under fsdp each block's weights are gathered over every rank in every call, so
    the data-parallel ranks and the cfg ranks of a dispatch agree as well."""
    from torch.distributed.fsdp import FSDPModule

    class Sharded(FSDPModule, _Fake):
        def __new__(cls, *_args):
            return object.__new__(cls)

    _groups(monkeypatch, cfg=2, dispatching=True)
    seen = []

    def all_reduce(states, op):
        seen.append((states.tolist(), op))
        states.fill_(LEVELS.index(UNFILLED))

    monkeypatch.setattr(torch.distributed, "all_reduce", all_reduce)
    model = Sharded(FILLED)
    assert _select(model) == (model.prefix_cache, False)
    assert seen == [([LEVELS.index(FILLED)], torch.distributed.ReduceOp.MIN)]


@pytest.mark.parametrize(("own", "peer", "stops"), [
    ((None, True), (False, False), False), ((None, True), (True, False), True),
    ((None, True), (True, True), True),
    ((object(), True), (False, True), True), ((object(), True), (False, False), False),
], ids=["stopped beside no cache", "stopped beside an unfilled one", "stopped beside a filled one",
        "filled beside a stopped one", "filled beside no cache"])
def test_the_sequence_parallel_ranks_stop_together(monkeypatch, own, peer, stops):
    """A stopped rank says so in the exchange its peers are already in, and a peer
    whose own cache is good stops with it. A rank with no cache needs none, so none stops."""
    _groups(monkeypatch)
    monkeypatch.setattr(q21.base, "sp_world", lambda: 2)
    monkeypatch.setattr(q21, "sp_gather",
                        lambda local, _length, dim: torch.cat([local, torch.tensor(peer)]))
    if stops:
        with pytest.raises(UnsupportedModelError) as caught:
            q21.agree_prefix_cache(*own, torch.device("cpu"))
        assert str(caught.value) == agreement.PREFIX_CACHE_STOP
    else:
        assert q21.agree_prefix_cache(*own, torch.device("cpu")) == (None, False)


@pytest.mark.parametrize(("options", "dynamic", "on"), [
    (CPU, True, True), (GPU, True, True), (AUTO, False, True), (AUTO, True, False),
    (OFF, False, False), (None, False, False)])
def test_the_older_cache_is_on_where_stock_selects_it(options, dynamic, on):
    model = SimpleNamespace(current_patcher=SimpleNamespace(is_dynamic=lambda: dynamic))
    assert agreement.older_cache_is_on(model, {"qwen_image21_cache": options}) is on
    assert not agreement.older_cache_is_on(model, None)


# ComfyUI's own calc_cond_batch and model from here on.

SIGMAS = (0.8, 0.6, 0.4, 0.2)


def _nvfp4_like(self, input):
    """A Linear whose output depends on the peak of all the rows of one call, as an NVFP4
    file's does without a static scale: ComfyUI's own peak, or the one the ranks share."""
    scale = getattr(self, "input_scale", None)
    peak = input.abs().amax() if scale is None else scale * qas._nvfp4_divisor()
    return type(self).forward(self, input) * (1 + 10 * peak)


def _text(rows, seed):
    return torch.randn(1, rows, 4, generator=torch.Generator().manual_seed(seed))


def _scheduled(rows, seed, *switches):
    """One prompt per part of the schedule, cut between two sigmas."""
    edges = [None, *switches, None]
    return [[_text(rows, seed + part), {
        **({} if start is None else {"timestep_start": start - 0.01}),
        **({} if end is None else {"timestep_end": end})}]
        for part, (start, end) in enumerate(itertools.pairwise(edges))]


class _Run:
    """The renders of one test: one GPU, then a pair, each with its own model."""

    def __init__(self, comfy, monkeypatch, options, positive, negative, *, nvfp4=False,
                 sharded=False, one_at_a_time=False):
        self.comfy, self.monkeypatch, self.options = comfy, monkeypatch, options
        self.sides = {"positive": positive, "negative": negative}
        self.nvfp4, self.sharded = nvfp4, sharded
        # What ComfyUI prices a call at: all it could batch fits, or one conditioning at a time.
        self.price = 1 << 62 if one_at_a_time else -1
        self.pair = _Pair()
        self.latents = [torch.randn(1, 64, 4, 6, generator=torch.Generator().manual_seed(step))
                        for step in range(len(SIGMAS))]
        memory = comfy[-2].comfy.model_management
        monkeypatch.setattr(memory, "ensure_pin_budget", lambda *_a, **_k: self.local.room())
        monkeypatch.setattr(memory, "pin_memory", lambda *_a, **_k: False)
        self.local = threading.local()

    def process(self, room, *, worker=True):
        """One process, a Worker or plain ComfyUI: its model, and ``step(i)`` through
        ComfyUI's cond path. ``room(i)`` says whether its box has room in host memory for
        the cache at step i."""
        model = _qwen21(self.comfy)
        if worker:
            q21.QwenImage21Adapter().prepare_base_model(SimpleNamespace(diffusion_model=model))
        # No free device memory: auto then takes the host, and gpu is given its room below.
        free = 1 << 60 if self.options["device"] == "gpu" else 0
        model.current_patcher = SimpleNamespace(
            is_dynamic=lambda: False, get_free_memory=lambda _device: free,
            prepare_state=lambda *_args: None, apply_hooks=lambda hooks: {})
        stock_select = type(model).select_prefix_cache

        def select(self, key, nbytes, _device, options):
            # A device apart from the host store, as on a GPU.
            return stock_select(self, key, nbytes, torch.device("cpu", 0), options)

        model.__class__ = type(type(model).__name__, (type(model),), {"select_prefix_cache": select})
        model.reset_prefix_cache(True)
        linears = [module for block in model.transformer_blocks for module in block.modules()
                   if isinstance(module, torch.nn.Linear)]
        for linear in linears:
            if self.nvfp4:
                linear.layout_type = "TensorCoreNVFP4Layout"
                linear.forward = types.MethodType(_nvfp4_like, linear)
        calls = []
        model.transformer_blocks[0].register_forward_pre_hook(lambda *_args: calls.append(1))

        def apply_model(x, t, c_crossattn, transformer_options, **kwargs):
            return model.forward(x, t, c_crossattn, transformer_options=transformer_options, **kwargs)

        base_model = SimpleNamespace(
            diffusion_model=model, current_patcher=model.current_patcher, apply_model=apply_model,
            memory_required=lambda *_args, **_kwargs: self.price)
        encoded = _encoded(self.comfy, {kind: [list(entry) for entry in side]
                                        for kind, side in self.sides.items()}, self.latents[0])

        def step(index, model_options):
            self.local.room = lambda: room(index)
            before = len(calls)
            with torch.no_grad():
                out = self.comfy[3].calc_cond_batch(
                    base_model, [encoded["positive"], encoded["negative"]], self.latents[index],
                    torch.tensor([SIGMAS[index]]), model_options)
            return torch.stack(out), len(calls) - before

        return model, step

    def one_gpu(self, room=lambda _step: True):
        """Its outputs, its calls of a block, and the step ComfyUI stops at, if any."""
        _model, step = self.process(room, worker=False)
        done = []
        for index in range(len(SIGMAS)):
            try:
                done.append(step(index, {"transformer_options": {
                    "qwen_image21_cache": dict(self.options)}}))
            except RuntimeError:
                return done, index
        return done, None

    def two_ranks(self, *rooms):
        """What each rank's steps gave, and the error that ended the rank, if any."""
        pair, monkeypatch, local = self.pair, self.monkeypatch, threading.local()
        rank = lambda: pair.local.rank  # noqa: E731

        @contextlib.contextmanager
        def dispatch_scope():
            local.dispatching = True
            try:
                yield
            finally:
                local.dispatching = False

        def least(states, op):
            assert op is torch.distributed.ReduceOp.MIN
            states.copy_(torch.minimum(*pair.exchange("least", states.clone())))

        for module in (cfg_parallel, cfg_dispatch, agreement):
            monkeypatch.setattr(module, "cfg_world", lambda: 2)
        for module in (cfg_parallel, cfg_dispatch):
            monkeypatch.setattr(module, "cfg_rank", rank)
        monkeypatch.setattr(agreement, "_dp_world", lambda: 1)
        monkeypatch.setattr(agreement, "_weights_are_sharded", lambda _model: self.sharded)
        monkeypatch.setattr(torch.distributed, "all_reduce", least)
        monkeypatch.setattr(cfg_dispatch, "_dispatch_scope", dispatch_scope)
        monkeypatch.setattr(cfg_dispatch, "dispatch_in_progress",
                            lambda: getattr(local, "dispatching", False))
        monkeypatch.setattr(cfg_parallel, "_all_gather_cfg",
                            lambda part: torch.cat(pair.exchange("gather", part)))
        processes = [self.process(room) for room in rooms]
        for model, _step in processes:
            if self.nvfp4:
                qas.install(model, {"cfg": 2}, family="qwen_image21", reducers={
                    "cfg": lambda part: torch.maximum(*pair.exchange("reduce", part))})
            if self.sharded:   # each block gathers its weights over the world at every call
                for block in model.transformer_blocks:
                    block.register_forward_pre_hook(
                        lambda *_args: pair.exchange("weights", None) and None)
        options: dict = {}
        adapter = q21.QwenImage21Adapter()
        cfg_parallel.install_cfg_parallel_wrapper(adapter, options)
        cfg_dispatch.install_cond_dispatch_wrapper(adapter, options, sharded_weights=self.sharded)
        options["transformer_options"]["qwen_image21_cache"] = dict(self.options)

        def render(number):
            done = []
            try:
                for index in range(len(SIGMAS)):
                    done.append(processes[number][1](index, options))
            except UnsupportedModelError as error:
                return done, str(error)
            return done, None

        return pair.run(render)


def _same_steps(ranks, stock, *, calls):
    """One GPU's outputs on both ranks and, with ``calls``, its number of block calls."""
    for rank, (done, _error) in enumerate(ranks):
        for step, ((mine, ran), (whole, stock_ran)) in enumerate(zip(done, stock, strict=False)):
            assert torch.allclose(mine, whole, rtol=1e-4, atol=1e-5), f"rank {rank}, step {step}"
            assert not calls or ran == stock_ran, f"rank {rank}, step {step}"


@pytest.fixture
def run(comfy_modules, monkeypatch):  # noqa: F811
    def make(options, positive, negative, **kinds):
        return _Run(comfy_modules, monkeypatch, options, positive, negative, **kinds)
    return make


@pytest.mark.parametrize("negative_rows", [9, 5], ids=["one-call", "a-call-a-rank"])
@pytest.mark.parametrize("options", [CPU, AUTO, OFF], ids=["cpu", "auto", "off"])
def test_several_images_in_one_latent_render_as_on_one_gpu(run, comfy_modules, options, negative_rows):  # noqa: F811
    """The pair splits the two sides of the guidance, never the images of a latent, which
    attend to each other: every step gives one GPU's images. The refusal on Ulysses and
    docs/MODELS.md name cfg2 for such a latent, and are right only while this holds."""
    if not hasattr(_qwen21(comfy_modules), "target_embeddings"):
        pytest.skip("this ComfyUI makes one image in a Qwen Image 2.1 latent")
    render = run(options, [[_text(9, 1), {}]], [[_text(negative_rows, 2), {}]])
    render.latents = [torch.randn(1, 64, 3, 4, 6, generator=torch.Generator().manual_seed(40 + step))
                      for step in range(len(SIGMAS))]
    stock, stopped = render.one_gpu()
    assert stopped is None and len(stock) == len(SIGMAS)
    assert stock[0][0].shape == (2, *render.latents[0].shape)
    ranks = render.two_ranks(lambda _step: True, lambda _step: True)
    assert [error for _done, error in ranks] == [None, None]
    assert [len(done) for done, _error in ranks] == [len(SIGMAS)] * 2
    _same_steps(ranks, stock, calls=False)

    # The images do depend on each other, so a cut between them would show above.
    joint, render.latents = render.latents, [latent[:, :, 0] for latent in render.latents]
    alone, _stopped = render.one_gpu()
    assert joint[0].ndim == 5 and not torch.allclose(stock[0][0][:, :, :, 0], alone[0][0], rtol=1e-3, atol=1e-5)


@pytest.mark.parametrize("without_room", [0, 1])
@pytest.mark.parametrize("nvfp4", [False, True], ids=["plain", "nvfp4"])
@pytest.mark.parametrize("negative_rows", [9, 5], ids=["one-call", "a-call-a-rank"])
@pytest.mark.parametrize("options", [CPU, AUTO], ids=["cpu", "auto"])
def test_room_on_one_box_renders_as_one_gpu(run, options, negative_rows, nvfp4, without_room):
    """One GPU completes the render with room for the cache and without, and so does the
    pair, whichever box is the full one. Where both sides are one call of ComfyUI's, the
    ranks go without the cache together. Else each side is one box's own call. An NVFP4
    file keeps the two apart: a fill reads two peaks where a call without a cache reads one."""
    render = run(options, [[_text(9, 1), {}]], [[_text(negative_rows, 2), {}]], nvfp4=nvfp4)
    (cached, _), (stock, stopped) = render.one_gpu(), render.one_gpu(lambda _step: False)
    assert stopped is None and len(cached) == len(stock) == len(SIGMAS)
    one_call = negative_rows == 9
    ranks = render.two_ranks(*(lambda _step, full=rank == without_room: not full
                               for rank in (0, 1)))
    assert [error for _done, error in ranks] == [None, None]
    if not one_call:   # the positive is rank 0's, the negative rank 1's
        boxes = [stock if rank == without_room else cached for rank in (0, 1)]
        stock = [(torch.stack([boxes[rank][step][0][rank] for rank in (0, 1)]), None)
                 for step in range(len(SIGMAS))]
    # Ranks that reduce a shared scale in every block call have to make equally many.
    _same_steps(ranks, stock, calls=nvfp4 and one_call)
    if not nvfp4:
        _same_steps(ranks, cached, calls=False)


def test_a_box_that_gains_room_lets_both_fill(run):
    """The full box has room from the third step on: both ranks fill there, then reuse."""
    render = run(CPU, [[_text(9, 1), {}]], [[_text(9, 2), {}]], nvfp4=True)
    stock, _stopped = render.one_gpu(lambda step: step > 1)
    ranks = render.two_ranks(lambda _step: True, lambda step: step > 1)
    assert [error for _done, error in ranks] == [None, None]
    assert [ran for _out, ran in stock] == [1, 1, 2, 1]
    _same_steps(ranks, stock, calls=True)


SCHEDULES = {
    # The prompt changes at the third step, so its slot is looked up again at the fourth.
    "positive": (_scheduled(9, 10, 0.5), [[_text(9, 2), {}]]),
    "negative": ([[_text(9, 1), {}]], _scheduled(9, 20, 0.5)),
    "at-the-second-step": (_scheduled(9, 10, 0.7), [[_text(9, 2), {}]]),
    # Changed at the last step: no slot is looked up again, and one GPU completes.
    "at-the-last-step": (_scheduled(9, 10, 0.3), [[_text(9, 2), {}]]),
    # Each side changes in turn, so every call of ComfyUI's holds a new pair and one GPU
    # completes, although the rows of a single rank come back.
    "in-turn": (_scheduled(9, 10, 0.7, 0.3), _scheduled(9, 20, 0.5)),
}


@pytest.mark.parametrize("nvfp4", [False, True], ids=["plain", "nvfp4"])
@pytest.mark.parametrize("options", [CPU, GPU, AUTO], ids=["cpu", "gpu", "auto"])
@pytest.mark.parametrize("schedule", list(SCHEDULES))
def test_a_scheduled_pair_does_what_one_gpu_does_at_each_step(run, options, schedule, nvfp4):
    """The ranks fill and reuse where one GPU does, and where ComfyUI's bookkeeping
    stops it, both refuse at that step instead of one leaving the other behind."""
    render = run(options, *SCHEDULES[schedule], nvfp4=nvfp4)
    stock, stopped = render.one_gpu()
    ranks = render.two_ranks(lambda _step: True, lambda _step: True)
    for done, error in ranks:
        assert len(done) == len(stock)
        assert error == (None if stopped is None else agreement.PREFIX_CACHE_STOP)
    _same_steps(ranks, stock, calls=nvfp4)
    if schedule in ("at-the-last-step", "in-turn"):
        assert stopped is None


@pytest.mark.parametrize("changed", [1, 3], ids=["at-the-second-step", "at-the-last-step"])
@pytest.mark.parametrize("side", ["positive", "negative"])
@pytest.mark.parametrize("split", [False, True], ids=["other-length", "split-for-memory"])
@pytest.mark.parametrize("options", [CPU, GPU, AUTO], ids=["cpu", "gpu", "auto"])
def test_a_scheduled_prompt_in_a_call_of_its_own_stops_both_ranks(run, options, split, side, changed):
    """Each rank runs its own conditioning, and only the one whose prompt changed meets
    ComfyUI's bookkeeping, one step after the change. Its peer refuses at the same step,
    before the gather. One GPU looks both sides up: the positive first where the two differ
    in length, the negative first where memory splits an equal pair. A change of the first
    leaves its old slot ahead of the other's, which stops one GPU at the change itself; a
    change of the other stops it one step later. The pair completes a change at the last
    step."""
    rows = {"positive": 9, "negative": 9 if split else 5}
    sides = {"positive": [[_text(9, 1), {}]], "negative": [[_text(rows["negative"], 2), {}]]}
    sides[side] = _scheduled(rows[side], 10, SIGMAS[changed] + 0.1)
    render = run(options, sides["positive"], sides["negative"], one_at_a_time=split)
    stock, stopped = render.one_gpu()
    ranks = render.two_ranks(lambda _step: True, lambda _step: True)
    _same_steps(ranks, stock, calls=False)
    first = "negative" if split else "positive"
    last, one_gpu = len(SIGMAS), changed + (side != first)
    finds_it = stopped is None and one_gpu < last   # a ComfyUI that finds the slot again
    assert finds_it or stopped == (one_gpu if one_gpu < last else None)
    expected = ((last, None) if finds_it or changed + 1 == last
                else (changed + 1, agreement.PREFIX_CACHE_STOP))
    assert [(len(done), error) for done, error in ranks] == [expected, expected]


@pytest.mark.parametrize("scheduled", [0, 1], ids=["the-first", "the-second"])
def test_a_rank_with_two_prompts_stops_where_one_gpu_does(run, scheduled):
    """Two positives of different length are one rank's. It looks the second up after the
    first, so a change of the first stops it at the change itself, as it stops one GPU. After
    a change of the second only one GPU looks another prompt up, the negative."""
    prompts = [[[_text(rows, rows), {}]] for rows in (9, 7)]
    prompts[scheduled] = _scheduled((9, 7)[scheduled], 10, SIGMAS[1] + 0.1)
    render = run(CPU, prompts[0] + prompts[1], [[_text(5, 2), {}]])
    stock, stopped = render.one_gpu()
    ranks = render.two_ranks(lambda _step: True, lambda _step: True)
    _same_steps(ranks, stock, calls=False)
    assert stopped in (1, None)
    expected = ((len(SIGMAS), None) if stopped is None
                else (1 + scheduled, agreement.PREFIX_CACHE_STOP))
    assert [(len(done), error) for done, error in ranks] == [expected, expected]


@pytest.mark.parametrize("case", ["room-on-one-box", "scheduled"])
def test_sharded_weights_keep_the_ranks_block_calls_alike(run, case):
    """Under fsdp a block call gathers its weights over both ranks, so two calls on one
    and one call on the other would not meet, whatever the file."""
    positive = _scheduled(9, 10, 0.3) if case == "scheduled" else [[_text(9, 1), {}]]
    render = run(CPU, positive, [[_text(5, 2), {}]], sharded=True)
    stock, _stopped = render.one_gpu(lambda _step: case == "scheduled")
    ranks = render.two_ranks(lambda _step: True, lambda _step: case == "scheduled")
    assert [error for _done, error in ranks] == [None, None]
    _same_steps(ranks, stock, calls=False)
    assert [ran for _out, ran in ranks[0][0]] == [ran for _out, ran in ranks[1][0]] == (
        [2, 1, 1, 2] if case == "scheduled" else [1, 1, 1, 1])


def test_what_outlives_a_sharded_call_is_made_with_the_allocation_graph_paused(run, monkeypatch):
    """Stock's ``forward`` opens the graph around ours on ComfyUI 0.50.0. The cache and the output outlive it."""
    render = run(CPU, [[_text(9, 1), {}]], [[_text(9, 2), {}]])
    monkeypatch.setattr(q21.base, "sp_world", lambda: 1)
    monkeypatch.setattr(q21.base, "sp_rank", lambda: 0)
    monkeypatch.setattr(q21, "sp_gather", lambda part, length, dim=1: part.narrow(dim, 0, length))
    monkeypatch.setattr(agreement, "cfg_world", lambda: 1)
    monkeypatch.setattr(agreement, "_dp_world", lambda: 1)
    paused, seen = graph_pauses(monkeypatch), []
    model, step = render.process(lambda _step: True)
    q21.QwenImage21Adapter().inject_usp(model, InjectionContext(
        topology_sp=1, usp_attention=SimpleNamespace(effective_kernel="TORCH_FLASH")))
    model.reset_prefix_cache(True)
    select = model.select_prefix_cache
    model.select_prefix_cache = lambda *args: seen.append(("select", paused())) or select(*args)
    model.transformer_blocks[0].register_forward_pre_hook(lambda *_args: seen.append(("block", paused())))
    model.proj_out.register_forward_pre_hook(lambda *_args: seen.append(("output", paused())))
    options = {"transformer_options": {"qwen_image21_cache": dict(CPU)}}
    step(0, options)
    fill, target = ("block", True), ("block", False)
    assert seen == [("select", True), fill, target, ("output", True)]
    seen.clear()
    step(1, options)   # the filled cache is read, and nothing but the output outlives the call
    assert seen == [("select", True), target, ("output", True)]


def test_the_sharded_forward_stops_both_ranks(run, monkeypatch):
    """Ulysses: one box had room for the first prompt and the other had not, so only one
    of them meets ComfyUI's bookkeeping when the second prompt comes back."""
    render = run(CPU, _scheduled(9, 10, 0.7), [[_text(9, 2), {}]])
    _stock, stopped = render.one_gpu()
    pair, rooms = render.pair, (lambda _step: True, lambda step: step > 1)
    monkeypatch.setattr(q21.base, "sp_world", lambda: 2)
    monkeypatch.setattr(q21.base, "sp_rank", lambda: pair.local.rank)
    monkeypatch.setattr(q21, "sp_gather", lambda part, length, dim=1: torch.cat(
        pair.exchange("gather", part), dim=dim).narrow(dim, 0, length))
    monkeypatch.setattr(agreement, "cfg_world", lambda: 1)
    monkeypatch.setattr(agreement, "_dp_world", lambda: 1)
    processes = [render.process(room) for room in rooms]
    for model, _step in processes:
        q21.QwenImage21Adapter().inject_usp(model, InjectionContext(
            topology_sp=2, usp_attention=SimpleNamespace(effective_kernel="TORCH_FLASH")))
        model.reset_prefix_cache(True)

    def rank(number):
        done = []
        try:
            for index in range(len(SIGMAS)):
                done.append(processes[number][1](index, {"transformer_options": {
                    "qwen_image21_cache": dict(CPU)}}))
        except UnsupportedModelError as error:
            return len(done), str(error)
        return len(done), None

    expected = (len(SIGMAS), None) if stopped is None else (2, agreement.PREFIX_CACHE_STOP)
    assert pair.run(rank) == [expected, expected]
