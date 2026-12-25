"""cfg2 with a zeroed negative: each rank makes stock's own call for its conditioning.

A ConditioningZeroOut negative is all zero rows of real conditioning. The pair
legs of 2026-11-24 rendered two forms of it on cfg2 against one GPU:

* the zeroed negative of an empty prompt, shorter than the prompt. The Worker
  pads it so ComfyUI can batch the pair, and before the stamp the forward could
  not tell its zero rows from the pad's, so it ran all of them. Stock never
  batches the two (``CONDRegular`` needs equal shapes) and calls the negative
  at its own rows;
* the zeroed positive, as long as the prompt. Nothing is padded and ComfyUI
  batches the pair, so the cfg split hands each rank one row of that call.

Each case runs through ComfyUI's own cond path (``convert_cond``,
``encode_model_conds``, ``get_area_and_mult``, ``can_concat_cond``,
``cond_cat``) and the cfg split on two ranks, and each rank's output is held to
stock's forward on its conditioning alone, bit for bit. Where this CPU's GEMMs
round a batch-2 call as they round its two batch-1 calls (Qwen-Image 2.1's toy
here) the ranks are held to stock's batched call too. Krea2's toy rounds the two
batch sizes apart on this CPU for any conditioning, so there the batched call
is checked for the property the split relies on: a row of stock's batched call
does not depend on the other row.

Qwen-Image 2.1 also runs with ComfyUI's writable prefix cache, the one its model
base admits for a cache device of ``auto`` under dynamic VRAM: two steps, a fill
and a hit, with each rank held to stock's own two cached steps on its
conditioning alone. On an NVFP4 file the ranks also share activation scales
inside the forward, so there both ranks run at once, on two threads, and must
issue the same exchanges in the same order.
"""
from __future__ import annotations

import queue
import threading
from types import SimpleNamespace

import pytest
import torch

from dgx_monarch.actor.sampling import equalize_cond_lengths
from dgx_monarch.adapters import cfg_pad_rows
from dgx_monarch.adapters import cfg_parallel as cfg_parallel_module
from dgx_monarch.adapters.krea2 import Krea2Adapter
from dgx_monarch.adapters.qwen_image21 import QwenImage21Adapter
from rank_thread_helpers import take_torch_thread_count

KEY = cfg_pad_rows.TEXT_ROWS


@pytest.fixture(scope="module")
def comfy_modules():
    from real_comfy_helpers import real_comfy

    with real_comfy("cfg2-zeroed", "comfy.ldm.krea2.model", "comfy.ldm.qwen_image21.model",
                    "comfy.samplers", "comfy.sampler_helpers", "comfy.conds",
                    "comfy.model_base", "comfy.patcher_extension") as modules:
        yield modules


def _encoded(comfy, sides, x_in):
    """The conditionings as a sampler holds them for a whole run, by kind."""
    _ops, _krea2, _q21, samplers, helpers, conds, _base, _pe = comfy

    def extra_conds(**params):   # what both families' extra_conds publish for the text
        return {"c_crossattn": conds.CONDRegular(params["cross_attn"])}

    return {kind: samplers.encode_model_conds(
        extra_conds, helpers.convert_cond(side), x_in, "cpu", kind)
        for kind, side in sides.items()}


def _step_calls(comfy, encoded, x_in, timestep):
    """The model calls ComfyUI makes for one step: one batched call when the two
    sides concatenate, else one call each. Each is (x, t, context, extra keywords)."""
    samplers = comfy[3]
    items = [next(item for cond in side
                  if (item := samplers.get_area_and_mult(cond, x_in, timestep)) is not None)
             for side in encoded.values()]
    groups = [items] if samplers.can_concat_cond(items[0], items[-1]) else [[i] for i in items]
    calls = []
    for group in groups:
        kwargs = samplers.cond_cat([item.conditioning for item in group])
        context = kwargs.pop("c_crossattn")
        rows = len(group) * x_in.shape[0]
        calls.append((x_in.repeat(len(group), 1, 1, 1), timestep.repeat(rows), context, kwargs))
    return calls


def _model_calls(comfy, positive, negative, x_in, timestep):
    """The calls of one step for a prompt and its negative."""
    encoded = _encoded(comfy, {"positive": positive, "negative": negative}, x_in)
    return _step_calls(comfy, encoded, x_in, timestep)


def _split_on_rank(monkeypatch, comfy, adapter, model, call, rank, **more_options):
    """The batched call through the cfg split on one rank; the slice it would gather."""
    pe = comfy[-1]
    x, t, context, kwargs = call
    model_options: dict = {}
    cfg_parallel_module.install_cfg_parallel_wrapper(adapter, model_options)
    assert pe.get_all_wrappers(pe.WrappersMP.DIFFUSION_MODEL, model_options["transformer_options"])
    monkeypatch.setattr(cfg_parallel_module, "cfg_world", lambda: 2)
    monkeypatch.setattr(cfg_parallel_module, "cfg_rank", lambda: rank)
    sent: list = []
    monkeypatch.setattr(cfg_parallel_module, "_all_gather_cfg",
                        lambda local: sent.append(local) or torch.cat([local] * 2))
    options = {**model_options["transformer_options"], **more_options,
               "cond_or_uncond": [0, 1], "uuids": ["cond", "uncond"]}
    with torch.no_grad():
        model.forward(x, t, context, transformer_options=options, **kwargs)
    return sent[0]


def _split_on_two_ranks(monkeypatch, comfy, adapter, model, call):
    """The batched call through the cfg split, rank 0 then rank 1; each rank's slice."""
    return [_split_on_rank(monkeypatch, comfy, adapter, model, call, rank) for rank in (0, 1)]


def _krea2(comfy):
    from test_krea2_comfy_exactness import _toy

    return _toy(comfy[:2])


def _krea2_inputs(rows):
    from test_krea2_comfy_exactness import CHANNELS, TXT_DIM, TXT_LAYERS

    generator = torch.Generator().manual_seed(rows)
    prompt = torch.randn(1, 10, TXT_LAYERS * TXT_DIM, generator=generator)
    zeroed = torch.zeros(1, rows, TXT_LAYERS * TXT_DIM)
    x = torch.randn(1, CHANNELS, 4, 6, generator=generator)
    return prompt, zeroed, x, torch.tensor([0.4])


@pytest.mark.parametrize("negative_rows", [5, 10], ids=["zeroed-empty-prompt", "zeroed-positive"])
def test_krea2_cfg2_runs_a_zeroed_negative_as_stock_runs_it(comfy_modules, monkeypatch,
                                                             negative_rows):
    prompt, zeroed, x, t = _krea2_inputs(negative_rows)
    stock = _krea2(comfy_modules)
    with torch.no_grad():
        reference = [type(stock)._forward(stock, x, t, c, transformer_options={})
                     for c in (prompt, zeroed)]
    adapter = Krea2Adapter()
    positive, negative = equalize_cond_lengths(adapter, [[prompt, {}]], [[zeroed, {}]], x)
    # The shorter pair is padded and stamped; the equal pair is left alone.
    stamped = negative_rows < prompt.shape[1]
    assert (KEY in (negative[0][1].get("model_conds") or {})) is stamped
    calls = _model_calls(comfy_modules, positive, negative, x, t)
    assert len(calls) == 1 and calls[0][2].shape[0] == 2   # ComfyUI batches the pair
    assert (KEY in calls[0][3]) is stamped
    model = _krea2(comfy_modules)
    adapter.inject_cfg_pad_forward(model)
    ranks = _split_on_two_ranks(monkeypatch, comfy_modules, adapter, model, calls[0])
    for rank, (local, expected) in enumerate(zip(ranks, reference, strict=True)):
        assert torch.equal(local, expected), f"rank {rank}"


def test_a_stamped_render_whose_count_is_lost_refuses_on_both_ranks(comfy_modules, monkeypatch):
    """A real 6-row negative padded to 10, its count dropped between ComfyUI's
    cond_cat and the cfg split: every rank refuses, class P, before the
    all-gather, where the forward would otherwise attend four pad rows."""
    from dgx_monarch.adapters.base import UnsupportedModelError

    generator = torch.Generator().manual_seed(6)
    from test_krea2_comfy_exactness import CHANNELS, TXT_DIM, TXT_LAYERS

    prompt = torch.randn(1, 10, TXT_LAYERS * TXT_DIM, generator=generator)
    negative = torch.randn(1, 6, TXT_LAYERS * TXT_DIM, generator=generator)
    x = torch.randn(1, CHANNELS, 4, 6, generator=generator)
    t = torch.tensor([0.4])
    adapter = Krea2Adapter()
    positive, padded = equalize_cond_lengths(adapter, [[prompt, {}]], [[negative, {}]], x)
    calls = _model_calls(comfy_modules, positive, padded, x, t)
    assert len(calls) == 1 and calls[0][3].pop(KEY).tolist() == [10, 6]
    model = _krea2(comfy_modules)
    adapter.inject_cfg_pad_forward(model)
    pe = comfy_modules[-1]
    model_options: dict = {}
    cfg_parallel_module.install_cfg_parallel_wrapper(adapter, model_options)
    for rank in (0, 1):
        monkeypatch.setattr(cfg_parallel_module, "cfg_world", lambda: 2)
        monkeypatch.setattr(cfg_parallel_module, "cfg_rank", lambda rank=rank: rank)
        sent: list = []
        monkeypatch.setattr(cfg_parallel_module, "_all_gather_cfg",
                            lambda local, sent=sent: sent.append(local) or torch.cat([local] * 2))
        options = {**model_options["transformer_options"],
                   "cond_or_uncond": [0, 1], "uuids": ["cond", "uncond"]}
        assert pe.get_all_wrappers(pe.WrappersMP.DIFFUSION_MODEL, options)
        x_in, t_in, context, kwargs = calls[0]
        with pytest.raises(UnsupportedModelError, match="krea2: this render's cfg pair"):
            model.forward(x_in, t_in, context, transformer_options=options, **kwargs)
        assert sent == [], f"rank {rank} reached the all-gather"
    # An unstamped render's call (an equal pair, nothing padded) is untouched.
    cfg_pad_rows.record_render(None)
    with torch.no_grad():
        model.forward(x_in, t_in, context, transformer_options=options, **kwargs)


def test_krea2_batched_row_does_not_depend_on_the_other_row(comfy_modules):
    """The zeroed row of stock's batched call is the same whatever the other row
    holds: stock's forward derives nothing across the batch, so a rank holding
    one row alone is handed nothing the batched call shared."""
    prompt, zeroed, x, t = _krea2_inputs(10)
    model = _krea2(comfy_modules)
    partners = (prompt, prompt * -3.0, zeroed)
    with torch.no_grad():
        rows = [type(model)._forward(model, x.repeat(2, 1, 1, 1), t.repeat(2),
                                     torch.cat([partner, zeroed]), transformer_options={})[1:]
                for partner in partners]
    assert all(torch.equal(rows[0], row) for row in rows[1:])


def _qwen21(comfy):
    _ops, _krea2, q21 = comfy[:3]
    torch.manual_seed(31)
    model = q21.QwenImage21Transformer2DModel(
        in_channels=64, out_channels=64, num_layers=2, attention_head_dim=6,
        num_attention_heads=2, context_in_dim=4, mlp_ratio=1, axes_dims_rope=(2, 2, 2),
        operations=comfy[0].disable_weight_init)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.normal_(mean=0.0, std=0.05)
    model.reset_prefix_cache(False)
    return model


@pytest.mark.parametrize("negative", ["zeroed-positive", "real"])
def test_qwen_image21_cfg2_slice_path_is_stocks_separate_calls(comfy_modules, monkeypatch,
                                                                negative):
    """Qwen-Image 2.1 pads nothing (cfg_cond_padding none): an equal pair takes
    the slice path, where each rank runs one entry alone. Its row is therefore
    stock's own call on that conditioning alone, bit for bit, and agrees with
    stock's batched call only to float rounding: with mkldnn off this CPU rounds
    the batch-2 call apart from the two batch-1 calls, and the ranks still equal
    the batch-1 calls."""
    generator = torch.Generator().manual_seed(7)
    prompt = torch.randn(1, 9, 4, generator=generator)
    other = torch.zeros_like(prompt) if negative == "zeroed-positive" else torch.randn(
        1, 9, 4, generator=generator)
    x = torch.randn(1, 64, 4, 6, generator=generator)
    t = torch.tensor([0.4])
    adapter = QwenImage21Adapter()
    positive, negative_cond = equalize_cond_lengths(adapter, [[prompt, {}]], [[other, {}]], x)
    calls = _model_calls(comfy_modules, positive, negative_cond, x, t)
    assert len(calls) == 1 and KEY not in calls[0][3]
    model = _qwen21(comfy_modules)
    with torch.no_grad():
        batched = model._forward(*calls[0][:3], transformer_options={})
        alone = [model._forward(x, t, c, transformer_options={}) for c in (prompt, other)]
    # Stock's batch-2 call and its two batch-1 calls are the same math but may
    # round apart, by CPU, BLAS and thread count; that is why an equal pair leaves
    # cfg2 where a bytes-equal route exists. Only float rounding separates them.
    assert all(torch.allclose(batched[i:i + 1], alone[i], rtol=1e-4, atol=1e-5)
               for i in range(2))
    ranks = _split_on_two_ranks(monkeypatch, comfy_modules, adapter, model, calls[0])
    for rank, local in enumerate(ranks):
        assert torch.equal(local, alone[rank]), f"rank {rank}"


AUTO_CACHE = {"qwen_image21_cache": {"device": "auto", "dtype": "default"}}


def _qwen21_with_writable_cache(comfy, encoded, latents, free=1 << 60):
    """The toy, and the writable prefix cache its model base admits for these
    conditionings: one slot each, put in their model conds by ComfyUI's own
    ``get_writable_model``. The patcher's two answers are stand-ins, and so is
    the load, which gives the slots storage; NaN bytes show a slot read unfilled.
    No slots where ``free`` bytes admit no cache."""
    model = _qwen21(comfy)
    model.current_patcher = SimpleNamespace(
        is_dynamic=lambda: True, get_free_memory=lambda _device: free)
    model.reset_prefix_cache(True)
    base_model = SimpleNamespace(diffusion_model=model, current_patcher=model.current_patcher,
                                 get_dtype_inference=lambda: torch.float32)
    cache = comfy[-2].QwenImage21.get_writable_model(
        base_model, encoded, (latents, 64, 4, 6), {"transformer_options": AUTO_CACHE},
        torch.device("cpu"))
    if cache is None:
        return model, []
    for parameter in cache.to_empty(device="cpu").parameters():
        parameter.fill_(255)
    return model, cache.slots


@pytest.mark.parametrize("latents", [1, 2])
def test_qwen_image21_cfg2_fills_and_reads_each_ranks_own_prefix_cache(comfy_modules,
                                                                       monkeypatch, latents):
    """ComfyUI batches an equal pair with its writable prefix cache too, one slot
    per conditioning. Each rank fills the slot of the conditioning it runs at the
    first step and reads it at the second, with the bits of stock's own cached
    steps on that conditioning alone; the other rank's slot is never written."""
    generator = torch.Generator().manual_seed(11)
    prompt = torch.randn(1, 9, 4, generator=generator)
    sides = {"positive": [[prompt, {}]], "negative": [[torch.zeros_like(prompt), {}]]}
    steps = [(torch.randn(latents, 64, 4, 6, generator=generator), torch.tensor([sigma]))
             for sigma in (0.8, 0.4)]
    prefix_cache = comfy_modules[2].PrefixCache
    stock_filled, hits = prefix_cache.filled, []

    def filled(self, key):
        hits.append(stock_filled(self, key))
        return hits[-1]

    monkeypatch.setattr(prefix_cache, "filled", filled)

    def two_steps(kinds, run):
        """Both steps on one process's own model and slots: outputs, hits, slots."""
        encoded = _encoded(comfy_modules, {kind: sides[kind] for kind in kinds}, steps[0][0])
        model, slots = _qwen21_with_writable_cache(comfy_modules, encoded, latents)
        hits.clear()
        outputs = []
        for x, t in steps:
            (call,) = _step_calls(comfy_modules, encoded, x, t)   # one call: the pair batches
            assert call[2].shape[0] == len(kinds) * latents
            outputs.append(run(model, call))
        return outputs, list(hits), slots

    def one_gpu(model, call):
        x, t, context, kwargs = call
        with torch.no_grad():
            return model.forward(x, t, context, transformer_options=dict(AUTO_CACHE), **kwargs)

    batched, batched_hits, _slots = two_steps(("positive", "negative"), one_gpu)
    assert batched_hits == [False, True]
    for rank, kind in enumerate(sides):
        alone, alone_hits, _slots = two_steps((kind,), one_gpu)
        local, local_hits, slots = two_steps(
            ("positive", "negative"),
            lambda model, call, rank=rank: _split_on_rank(
                monkeypatch, comfy_modules, QwenImage21Adapter(), model, call, rank, **AUTO_CACHE))
        assert local_hits == alone_hits == [False, True], f"rank {rank}"
        assert [slot.key is not None for slot in slots] == [rank == 0, rank == 1]
        for step, (mine, stock, both) in enumerate(zip(local, alone, batched, strict=True)):
            assert torch.equal(mine, stock), f"rank {rank}, step {step}"
            # Stock's batched call is the same math, up to float rounding.
            assert torch.allclose(mine, both[rank * latents:(rank + 1) * latents],
                                  rtol=1e-4, atol=1e-5), f"rank {rank}, step {step}"


class _Pair:
    """The cfg group of two ranks on two threads. Each exchange takes the peer's
    next one, and the two must be the same exchange: on hardware a rank whose peer
    issues another, or none, waits until the stall budget."""

    def __init__(self):
        self.boxes = [queue.Queue(), queue.Queue()]
        self.local = threading.local()
        self.log: list[list[str]] = [[], []]

    def exchange(self, name, value):
        rank = self.local.rank
        self.boxes[1 - rank].put((name, value))
        peers, other = self.boxes[rank].get(timeout=60)
        assert peers == name, f"rank {rank} runs '{name}' where its peer runs '{peers}'"
        self.log[rank].append(name)
        return [value, other] if rank == 0 else [other, value]

    def run(self, render):
        """``render(rank)`` on both ranks at once: their results, or the first failure."""
        results, failures = [None, None], []

        def one(rank):
            take_torch_thread_count()
            self.local.rank = rank
            try:
                with torch.no_grad():
                    results[rank] = render(rank)
            except BaseException as error:
                failures.append(error)
            finally:
                self.boxes[1 - rank].put(("nothing more", None))

        threads = [threading.Thread(target=one, args=(rank,), daemon=True) for rank in (0, 1)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        if failures:
            raise failures[0]
        return results


@pytest.mark.parametrize("case", ["scheduled-positive", "scheduled-negative",
                                  "no-cache-on-rank-0", "no-cache-on-rank-1"])
def test_qwen_image21_nvfp4_ranks_keep_one_prefix_cache_state(comfy_modules, monkeypatch, case):
    """An NVFP4 Linear without a static scale all-reduces its activation peak over
    the cfg pair at every call, and a prefix fill calls each block's Linears twice.
    Where one side of a scheduled prompt changes, or one box admits no cache, both
    ranks do what stock does on one GPU: refill both slots, or go without a cache.
    They then issue the same exchanges, and each reduced peak is the one a single
    GPU reads over its whole batch."""
    from dgx_monarch.adapters import quant_activation_scale as qas

    generator = torch.Generator().manual_seed(13)
    first, second, other = (torch.randn(1, 9, 4, generator=generator) for _ in range(3))
    scheduled = [[first, {"timestep_end": 0.5}], [second, {"timestep_start": 0.5}]]
    sides = {"positive": [[first, {}]], "negative": [[other, {}]]}
    if case.startswith("scheduled"):
        sides[case.removeprefix("scheduled-")] = scheduled
    short = {"no-cache-on-rank-0": 0, "no-cache-on-rank-1": 1}.get(case)
    monkeypatch.setattr(comfy_modules[-2].comfy.model_management, "ensure_pin_budget",
                        lambda *_args, **_kwargs: False)
    steps = [(torch.randn(1, 64, 4, 6, generator=generator), torch.tensor([sigma]))
             for sigma in (0.8, 0.6, 0.4, 0.2)]

    def process(free):
        """One process's own model, its block Linears marked NVFP4, and the calls of
        every step with the slots its box admits."""
        encoded = _encoded(comfy_modules, sides, steps[0][0])
        model, slots = _qwen21_with_writable_cache(comfy_modules, encoded, 1, free=free)
        assert bool(slots) == bool(free)
        linears = [module for block in model.transformer_blocks for module in block.modules()
                   if isinstance(module, torch.nn.Linear)]
        for linear in linears:
            linear.layout_type = "TensorCoreNVFP4Layout"
        calls = []
        for x, t in steps:
            (call,) = _step_calls(comfy_modules, encoded, x, t)   # one call: the pair batches
            calls.append(call)
        return model, linears, calls

    model, linears, stock_calls = process(1 << 60 if short is None else 0)
    stock, stock_peaks = [], []
    for linear in linears:
        linear.register_forward_pre_hook(
            lambda _module, args: stock_peaks[-1].append(args[0].abs().amax()))
    for x, t, context, kwargs in stock_calls:
        stock_peaks.append([])
        with torch.no_grad():
            stock.append(model.forward(x, t, context, transformer_options=dict(AUTO_CACHE),
                                       **kwargs))
    calls = [len(step) for step in stock_peaks]
    once = calls[1]
    assert calls == ([2 * once, once] * 2 if short is None else [once] * 4)

    pair = _Pair()
    peaks: list = [[], []]
    monkeypatch.setattr(cfg_parallel_module, "cfg_world", lambda: 2)
    monkeypatch.setattr(cfg_parallel_module, "cfg_rank", lambda: pair.local.rank)
    monkeypatch.setattr(cfg_parallel_module, "_all_gather_cfg",
                        lambda local: torch.cat(pair.exchange("gather", local)))

    def reduce(local):
        peaks[pair.local.rank].append(torch.maximum(*pair.exchange("reduce", local)))
        return peaks[pair.local.rank][-1]

    processes = [process(0 if rank == short else 1 << 60) for rank in (0, 1)]
    for model, _linears, _calls in processes:
        qas.install(model, {"cfg": 2}, family="qwen_image21", reducers={"cfg": reduce})
    model_options: dict = {}
    cfg_parallel_module.install_cfg_parallel_wrapper(QwenImage21Adapter(), model_options)

    def render(rank):
        model, _linears, rank_calls = processes[rank]
        return [model.forward(x, t, context, transformer_options={
                    **model_options["transformer_options"], **AUTO_CACHE,
                    "cond_or_uncond": [0, 1], "uuids": ["cond", "uncond"]}, **kwargs)
                for x, t, context, kwargs in rank_calls]

    ranks = pair.run(render)
    # One gather to agree, the forward's reductions, one gather of the predictions.
    expected = [name for count in calls for name in ("gather", *["reduce"] * count, "gather")]
    assert pair.log == [expected, expected]
    whole = torch.stack([peak for step in stock_peaks for peak in step])
    for rank in (0, 1):
        assert torch.allclose(torch.cat(peaks[rank]), whole, rtol=1e-4, atol=1e-5), f"rank {rank}"
        for step, (mine, both) in enumerate(zip(ranks[rank], stock, strict=True)):
            assert torch.allclose(mine, both, rtol=1e-4, atol=1e-5), f"rank {rank}, step {step}"
