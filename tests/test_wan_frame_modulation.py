"""Wan's per-frame timestep modulation keeps stock's frame rows on every rank.

Under a per-frame timestep, as a start image gives Wan 2.2 5B, stock holds its
block modulation one row a latent frame and repeats one parameter at a time over
the tokens inside the block (``repeat_e``, comfy/ldm/wan/model.py). A rank's share
of the tokens can begin and end inside a frame. The claims, on comfy's own models
at toy size:

* every block of every rank is handed stock's own frame rows, and nothing the size
  of the clip: one row a token is six hidden rows for each token, which no memory
  price counts;
* the gathered output equals stock's at every degree, on Ulysses, ring and their
  product, with the split on a frame border, inside a frame, and with pad rows;
* a DiT replace patch sees the modulation stock would show it;
* a block that repeats in a way this release does not know still renders stock's
  output, from one row a token of the rank's share;
* the bound block compiles, for every model a Worker loads, and outside the block
  loop it is stock's block.

The harness is tests/pad_rows_comfy_helpers.py (one thread a rank, NaN pad rows)
and the toy models are those of tests/test_wan_pad_exclusion.py. "Equal" is bit
equality on aarch64, where these GEMMs keep a row's bits at any row count, and
float32 rounding elsewhere (tests/test_ltx_comfy_exactness.py).
"""
from __future__ import annotations

import platform
import sys
import threading
import types

import pytest
import torch

import test_wan_pad_exclusion as wan
from dgx_monarch.adapters import base
from dgx_monarch.adapters.base import InjectionContext
from pad_rows_comfy_helpers import install, nan_pads, plain, replicas, run_ranks, same
from test_flux_pad_exclusion import _LOCAL

comfy_wan = wan.comfy_wan

# (kind, latent frames/height/width, sequence-parallel degree, ring degree). Four
# pixels make a token, so (3, 4, 6) is 18 tokens of three frames of six.
CASES = [
    ("wan", (4, 4, 6), 2, 1),         # the split on a frame border
    ("wan", (3, 4, 6), 2, 1),         # inside frame 1
    ("wan", (3, 4, 6), 3, 1),
    ("wan", (3, 4, 8), 4, 1),         # inside every frame
    ("wan", (3, 6, 10), 2, 1),        # 45 tokens: one pad row
    ("wan", (3, 6, 10), 4, 1),        # three pad rows
    ("wan", (3, 4, 6), 2, 2),         # ring2
    ("wan", (3, 4, 8), 4, 2),         # uly2+ring2
    ("wan", (3, 4, 8), 4, 4),         # ring4
    ("wan_dancer", (3, 8, 8), 2, 1),
    ("wan_dancer", (2, 8, 8), 3, 1),  # 32 tokens on three ranks: one pad row
]


def _equal(candidate, reference) -> bool:
    if platform.machine() == "aarch64":
        return torch.equal(candidate, reference)
    return same(candidate, reference)


class _Held:
    """The shape of the modulation each block is handed, and the bytes behind it."""

    def __init__(self, model) -> None:
        self.lock = threading.Lock()
        self.seen: dict = {}
        for block in model.blocks:
            block.register_forward_pre_hook(self._note, with_kwargs=True)

    def __deepcopy__(self, _memo):
        return self    # the ranks' copies of the model report to one record

    def _note(self, _block, _args, kwargs):
        e = kwargs["e"]
        with self.lock:
            self.seen.setdefault(getattr(_LOCAL, "rank", None), []).append(
                (tuple(e.shape), e.untyped_storage().nbytes()))


def _stock_and_ranks(monkeypatch, comfy_wan, kind, latent, world, *, ring=1, batch=1,
                     options=dict, extra=None, model=None):
    """Stock's output, each rank's, and what their blocks were handed."""
    monkeypatch.setattr(_LOCAL, "rank", None, raising=False)
    model = wan._model(comfy_wan, kind) if model is None else model
    args, kwargs = wan._inputs(kind, latent, batch, per_frame=True)
    kwargs.update(extra or {})
    held = _Held(model)
    with torch.no_grad():
        stock = type(model)._forward(model, *args, transformer_options=options(), **kwargs)
    nan_pads(monkeypatch)
    kernel = comfy_wan[1].optimized_attention
    harness = install(monkeypatch, lambda q, k, v, heads: kernel(plain(q), plain(k), plain(v), heads),
                      ring_world=ring, world=world)
    dispatch = base.make_usp_attention("TORCH_FLASH")
    ranks = replicas(model, world)
    for rank_model in ranks:
        wan.ADAPTERS[kind]().inject_usp(rank_model, InjectionContext(
            topology_sp=world, usp_attention=dispatch, pure_ulysses=ring == 1))
    outputs = run_ranks(harness, ranks, lambda m: m._forward(
        *args, transformer_options=options(), **kwargs))
    return stock, outputs, held.seen


def _assert_stock(stock, outputs):
    for rank, out in enumerate(outputs):
        assert _equal(out, stock), f"rank {rank} differs from stock"
        assert torch.equal(out, outputs[0]), f"rank {rank} differs from rank 0"


@pytest.mark.parametrize("batch", [1, 2])
@pytest.mark.parametrize("kind,latent,world,ring", CASES)
def test_every_rank_modulates_from_stocks_frame_rows(monkeypatch, comfy_wan, kind, latent,
                                                     world, ring, batch):
    stock, outputs, held = _stock_and_ranks(monkeypatch, comfy_wan, kind, latent, world,
                                            ring=ring, batch=batch)
    frames, dim = latent[0], wan.COMMON["dim"]
    assert held[None] == [((batch, frames, 6, dim), batch * frames * 6 * dim * 4)] * 2
    for rank in range(world):
        assert held[rank] == held[None], f"rank {rank} holds other than stock's frame rows"
    _assert_stock(stock, outputs)


@pytest.mark.parametrize("latents", [[(1, 4, 6)], [(1, 4, 4)], [(3, 4, 6), (1, 2, 4)]],
                         ids=["divides", "truncates", "two"])
def test_rows_joined_to_the_video_read_the_frames_stock_gives_them(monkeypatch, comfy_wan,
                                                                   latents):
    """Stock repeats the frame rows over the joined stream, context latents included, and
    cuts the last frame short where the frames do not divide it."""
    generator = torch.Generator().manual_seed(3)
    context = [torch.randn(1, wan.CHANNELS, *shape, generator=generator) for shape in latents]
    stock, outputs, held = _stock_and_ranks(monkeypatch, comfy_wan, "wan", (3, 4, 6), 2,
                                            extra={"context_latents": context})
    assert held[0] == held[1] == held[None]
    _assert_stock(stock, outputs)


def test_a_dit_replace_patch_sees_stocks_modulation(monkeypatch, comfy_wan):
    seen: dict = {}

    def replace(args, extra):
        seen.setdefault(getattr(_LOCAL, "rank", None), []).append(args["vec"].clone())
        return extra["original_block"](args)

    def options():
        return {"patches_replace": {"dit": {("double_block", 0): replace}}}

    stock, outputs, _held = _stock_and_ranks(monkeypatch, comfy_wan, "wan", (3, 4, 6), 2,
                                             options=options)
    assert len(seen[None]) == 1
    for rank in range(2):
        assert len(seen[rank]) == 1 and torch.equal(seen[rank][0], seen[None][0])
    _assert_stock(stock, outputs)


def test_a_patch_that_hands_on_one_row_gets_stocks_output(monkeypatch, comfy_wan):
    """One row is one value for the whole clip. The block broadcasts it and reads no frame."""
    def replace(args, extra):
        return extra["original_block"]({**args, "vec": args["vec"][:, :1]})

    def options():
        return {"patches_replace": {"dit": {("double_block", 0): replace}}}

    stock, outputs, held = _stock_and_ranks(monkeypatch, comfy_wan, "wan", (3, 4, 6), 2,
                                            options=options)
    for seen in held.values():
        assert [shape[1] for shape, _bytes in seen] == [1, 3]
    _assert_stock(stock, outputs)


# Stock's block with its self-attention step moved out of ``forward``, which still repeats
# two parameters itself: into a method it inherits, or into a module of its own. The names
# resolve in ComfyUI's module, as they would there.
_SPLIT_BLOCKS = """
class Whole(torch.nn.Module):
    def forward(self, x, e, freqs, context, context_img_len=257, transformer_options={}):
        e = (self.modulation.unsqueeze(0) + e).unbind(2)
        x = torch.addcmul(x, self.part(self, x, e, freqs, transformer_options), repeat_e(e[2], x))
        x = x + self.cross_attn(self.norm3(x), context, context_img_len=context_img_len,
                                transformer_options=transformer_options)
        return torch.addcmul(x, self.ffn(modulate(x, self.norm2, e[3], e[4])), repeat_e(e[5], x))

class Method(Whole):
    pass

def part(self, block, x, e, freqs, options):
    return block.self_attn(modulate(x, block.norm1, e[0], e[1]), freqs, transformer_options=options)

class Part(torch.nn.Module):
    def forward(self, block, x, e, freqs, options):
        def normed():
            return modulate(x, block.norm1, e[0], e[1])

        return block.self_attn(normed(), freqs, transformer_options=options)
"""


def _in_another_form(comfy_wan, model, form: str) -> None:
    """Turn stock's blocks into ones a later ComfyUI may have."""
    stock_block = type(model.blocks[0])

    class PassesOn(stock_block):
        def forward(self, *args, **kwargs):
            return super().forward(*args, **kwargs)

    made: dict = {}
    exec(_SPLIT_BLOCKS, vars(comfy_wan[1]), made)  # noqa: S102  (the block source above)
    if form == "method":
        made["Whole"].part = made["part"]
    for block in model.blocks:
        block.__class__ = {"passes_on": PassesOn, "method": made["Method"], "part": made["Whole"]}[form]
        if form == "part":
            block.part = made["Part"]()


@pytest.mark.parametrize("form", ["passes_on", "method", "part"])
@pytest.mark.parametrize("kind,latent", [("wan", (3, 6, 10)), ("wan_dancer", (3, 8, 8))])
def test_a_block_of_another_form_takes_its_own_token_rows(monkeypatch, comfy_wan, kind, latent,
                                                          form):
    """A block that repeats outside its own forward, whether that forward repeats too or not."""
    model = wan._model(comfy_wan, kind)
    _in_another_form(comfy_wan, model, form)
    stock, outputs, held = _stock_and_ranks(monkeypatch, comfy_wan, kind, latent, 2, model=model)
    rows, dim = -(-wan._tokens(kind, latent) // 2), wan.COMMON["dim"]
    for rank in range(2):
        assert held[rank] == [((1, rows, 6, dim), rows * 6 * dim * 4)] * 2
    _assert_stock(stock, outputs)


def _bound_block(comfy_wan, monkeypatch):
    """One stock block bound by FrameRows, and a call's arguments over 3 frames of 4 tokens."""
    from dgx_monarch.adapters.wan_timestep import FrameRows

    monkeypatch.setattr(base, "sp_world", lambda: 2)
    monkeypatch.setattr(base, "sp_rank", lambda: 1)
    block = wan._model(comfy_wan, "wan").blocks[0]
    rows = FrameRows([block])
    generator = torch.Generator().manual_seed(9)
    dim, head = wan.COMMON["dim"], wan.COMMON["dim"] // wan.COMMON["num_heads"]
    x = torch.randn(1, 12, dim, generator=generator)
    e0 = torch.randn(1, 3, 6, dim, generator=generator)
    context = torch.randn(1, 7, dim, generator=generator)
    freqs = torch.eye(2).expand(1, 12, 1, head // 2, 2, 2).contiguous()
    return block, rows, x, e0, context, freqs


def test_outside_the_block_loop_the_bound_block_is_stocks(monkeypatch, comfy_wan):
    block, rows, x, e0, context, freqs = _bound_block(comfy_wan, monkeypatch)
    want = type(block).forward(block, x, e0, freqs, context)
    assert "forward" in vars(block)
    assert torch.equal(block(x, e0, freqs, context), want)

    # A loop's rows end with it, and one inside another gives the outer one its own back.
    _e0, outer = rows.share(e0, x)
    with rows.reading(outer):
        local = block(x[:, 6:], e0, freqs[:, 6:], context)
        with pytest.raises(RuntimeError, match="stopped"), rows.reading(None):
            assert torch.equal(block(x, e0, freqs, context), want)
            raise RuntimeError("stopped")
        assert torch.equal(block(x[:, 6:], e0, freqs[:, 6:], context), local)
    assert torch.equal(block(x, e0, freqs, context), want)


def test_the_module_a_block_comes_from_is_left_alone(monkeypatch, comfy_wan):
    module = comfy_wan[1]
    before = dict(vars(module))
    _bound_block(comfy_wan, monkeypatch)
    assert dict(vars(module)) == before


@pytest.fixture
def compiler():
    """What torch.compile keeps for the process, empty before the test and after it."""
    torch._dynamo.reset()
    yield
    torch._dynamo.reset()


def test_the_bound_block_compiles(monkeypatch, comfy_wan, compiler):
    """``compile_dit`` compiles Wan's blocks. The compiler has to accept the copied names
    and read each step's own rows, here with its graphs run as they were traced."""
    block, rows, x, e0, context, freqs = _bound_block(comfy_wan, monkeypatch)
    # ComfyUI's CPU attention and its feed-forward helper break the graph for reasons of
    # their own, so both are plain here and only the block's own code is under test.
    for part in (block.self_attn, block.cross_attn, block.ffn):
        part.forward = types.MethodType(lambda self, x, *args, **kwargs: x * 0.5, part)
    local, local_freqs = x[:, 6:], freqs[:, 6:]
    _e0, first = rows.share(e0, x)
    second = (3, torch.tensor([0, 0, 1, 1, 2, 2]))
    with torch.no_grad():
        want = []
        for step in (first, second):
            with rows.reading(step):
                want.append(block(local, e0, local_freqs, context))
        graphs = []
        block.compile(backend=lambda module, _inputs: graphs.append(module) or module,
                      dynamic=False, fullgraph=True)
        for step, expected in zip((first, second), want, strict=True):
            with rows.reading(step):
                assert torch.equal(block(local, e0, local_freqs, context), expected)
    assert not torch.equal(*want)
    assert len(graphs) == 1, "the second step compiled the block again"


@pytest.mark.parametrize("kind,latent,per_frame", [
    ("wan", (3, 4, 6), False), ("wan", (3, 4, 6), True), ("wan_dancer", (3, 8, 8), False)])
def test_every_model_of_a_worker_compiles(monkeypatch, comfy_wan, compiler, kind, latent, per_frame):
    """Wan 2.2 14B samples with two models of one shape, a reload builds a new one, and a
    one-GPU load runs stock's own block. The compiler finds its entries by a block's code:
    stock's must not meet a bound block's, and a second bound model compiles nothing."""
    monkeypatch.setattr(_LOCAL, "rank", 0, raising=False)
    # ComfyUI's CPU attention reads the machine's free memory on every call and the compiler
    # keeps an entry for each number it saw, so a live reading compiles again at random.
    free = 2 ** 36
    monkeypatch.setattr(sys.modules["comfy.model_management"], "get_free_memory",
                        lambda dev=None, torch_free_too=False: (free, free) if torch_free_too else free)
    kernel = comfy_wan[1].optimized_attention
    install(monkeypatch, lambda q, k, v, heads: kernel(plain(q), plain(k), plain(v), heads), world=1)
    dispatch = base.make_usp_attention("TORCH_FLASH")
    args, kwargs = wan._inputs(kind, latent, 1, per_frame=per_frame)
    graphs = []

    def backend(graph, _inputs):
        graphs.append(graph)
        return graph

    def load(*, bound=True):
        model = wan._model(comfy_wan, kind)
        if bound:
            wan.ADAPTERS[kind]().inject_usp(model, InjectionContext(
                topology_sp=2, usp_attention=dispatch, pure_ulysses=True))
        return model

    def render(model):
        with torch.no_grad():
            return model._forward(*args, transformer_options={}, **kwargs)

    first, second, stock, third = load(), load(), load(bound=False), load()
    want = render(first)
    assert _equal(want, render(stock))
    for model in (first, second, stock, third):
        for block in model.blocks:
            block.compile(backend=backend, dynamic=False)
    for model in (first, first):
        assert _equal(render(model), want)
    compiled = len(graphs)
    assert compiled and _equal(render(second), want)
    assert len(graphs) == compiled, "the second model compiled the blocks again"
    for model in (stock, third, stock, first):
        assert _equal(render(model), want)
