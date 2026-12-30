"""Wan's norm runs in ComfyUI's fused kernel on every rank where it does on one GPU.

Stock's ``modulate`` (comfy/ldm/wan/model.py) takes comfy-kitchen's fused AdaLN from
16 Mi elements up, on CUDA alone, and torch's own norm below. The fused kernel rounds a
few values another way, so a stream over the limit whose parts lie under it has to run
the fused call on each rank too, at one GPU's rows (adapters/wan_norm_parity.py).

There is no fused kernel on the CPU. So a stand-in takes the place of stock's function,
with a limit that fits the toy models and a fused branch whose result is 1 percent
larger: a rank that takes the other branch cannot return stock's output. The harness and
the toy models are those of tests/test_wan_frame_modulation.py.
"""
from __future__ import annotations

import logging
import threading
import types

import pytest
import torch

import test_wan_frame_modulation as frames
import test_wan_pad_exclusion as wan
from dgx_monarch.adapters import base, wan_norm_parity, wan_timestep
from dgx_monarch.adapters.base import InjectionContext
from pad_rows_comfy_helpers import fill_parameters, install, nan_pads, plain, replicas, run_ranks
from test_flux_pad_exclusion import _LOCAL

comfy_wan = wan.comfy_wan

_STAND_IN = """
def modulate(x, norm, shift, scale):
    shift, scale = repeat_e(shift, x), repeat_e(scale, x)
    if x.numel() < {limit}:
        return torch.addcmul(shift, norm(x), 1 + scale)
    note_fused(x)
    return torch.addcmul(shift, norm(x) * 1.01, 1 + scale)
"""


@pytest.fixture
def fused_from(monkeypatch, comfy_wan):
    """Set the limit of the stand-in; returns the rows of each fused call, by rank."""
    from comfy.ldm.wan import model_animate2

    monkeypatch.setattr(_LOCAL, "rank", None, raising=False)  # this thread is one GPU here
    module = comfy_wan[1]
    seen: dict = {}
    lock = threading.Lock()

    def note(x):
        with lock:
            seen.setdefault(getattr(_LOCAL, "rank", None), []).append(tuple(x.shape[:2]))

    def set_limit(limit):
        made: dict = {}
        monkeypatch.setattr(module, "note_fused", note, raising=False)
        exec(_STAND_IN.format(limit=limit), vars(module), made)  # noqa: S102  (the source above)
        for user in (module, comfy_wan[2], model_animate2):
            if hasattr(user, "modulate"):
                monkeypatch.setattr(user, "modulate", made["modulate"])
        monkeypatch.setattr(wan_norm_parity, "FUSED_FROM", limit)
        wan_timestep._routed.cache_clear()
        return seen

    yield set_limit
    wan_timestep._routed.cache_clear()


def _run(monkeypatch, comfy_wan, kind, latent, per_frame, batch, world=2):
    monkeypatch.setattr(_LOCAL, "rank", None, raising=False)
    model = wan._model(comfy_wan, kind)
    args, kwargs = wan._inputs(kind, latent, batch, per_frame=per_frame)
    with torch.no_grad():
        stock = type(model)._forward(model, *args, transformer_options={}, **kwargs)
    nan_pads(monkeypatch)
    kernel = comfy_wan[1].optimized_attention
    harness = install(monkeypatch, lambda q, k, v, heads: kernel(plain(q), plain(k), plain(v), heads),
                      world=world)
    dispatch = base.make_usp_attention("TORCH_FLASH")
    ranks = replicas(model, world)
    for rank_model in ranks:
        wan.ADAPTERS[kind]().inject_usp(rank_model, InjectionContext(
            topology_sp=world, usp_attention=dispatch, pure_ulysses=True))
    outputs = run_ranks(harness, ranks, lambda m: m._forward(*args, transformer_options={}, **kwargs))
    return stock, outputs


# (kind, latent frames/height/width, a timestep a frame). The odd grids leave a pad row.
STREAMS = [
    ("wan", (3, 4, 6), False), ("wan", (3, 4, 6), True), ("wan", (3, 6, 10), True),
    ("scail", (3, 4, 8), False), ("scail2", (3, 4, 8), False),
    ("wan_dancer", (3, 8, 8), False), ("wan_dancer", (3, 8, 8), True),
]


@pytest.mark.parametrize("batch", [1, 2])
@pytest.mark.parametrize("kind,latent,per_frame", STREAMS)
def test_a_stream_over_the_limit_runs_fused_on_every_rank(monkeypatch, comfy_wan, fused_from,
                                                          kind, latent, per_frame, batch):
    rows, dim = wan._tokens(kind, latent), wan.COMMON["dim"]
    seen = fused_from(batch * rows * dim)    # one GPU just reaches it, half a stream does not
    stock, outputs = _run(monkeypatch, comfy_wan, kind, latent, per_frame, batch)
    blocks = 2 * wan.COMMON["num_layers"]
    assert seen[None][:blocks] == [(batch, rows)] * blocks
    for rank in range(2):
        assert seen[rank][:blocks] == [(batch, rows)] * blocks
    frames._assert_stock(stock, outputs)


@pytest.mark.parametrize("side", ["one GPU stays under", "a rank reaches it too"])
def test_no_call_is_filled_where_both_sides_take_the_same_branch(monkeypatch, comfy_wan,
                                                                 fused_from, side):
    kind, latent = "wan", (3, 4, 6)
    size = wan._tokens(kind, latent) * wan.COMMON["dim"]
    seen = fused_from(size + 1 if side == "one GPU stays under" else size // 2)
    monkeypatch.setattr(wan_norm_parity, "at_stock_rows",
                        lambda *_args: pytest.fail("a call was filled that needs no filling"))
    stock, outputs = _run(monkeypatch, comfy_wan, kind, latent, True, 1)
    assert bool(seen) is (side != "one GPU stays under")
    frames._assert_stock(stock, outputs)


def test_animate2s_own_block_methods_run_fused_too(monkeypatch, comfy_wan, fused_from):
    """Wan-Animate 2 calls ``modulate`` from methods of its own; its two streams divide evenly."""
    from comfy.ldm.wan.model_animate2 import WanAnimate2Block

    rows, dim = 12, 8
    seen = fused_from(rows * dim)
    ops = comfy_wan[0].disable_weight_init
    block = WanAnimate2Block("t2v_cross_attn", dim, 16, 1, operation_settings={"operations": ops})
    fill_parameters(block, seed=5)
    attention = types.SimpleNamespace(
        forward_pose=lambda x, _freqs, **_kw: (x * 0.5, x, x), kv=lambda x, _freqs: (x, x),
        forward_gen=lambda x, *_args, **_kw: x * 0.5)
    block.self_attn = block.cross_attn = None
    vars(block).update(self_attn=attention, cross_attn=lambda x, _context, **_kw: x * 0.25)
    generator = torch.Generator().manual_seed(2)
    x, e = torch.randn(1, rows, dim, generator=generator), torch.randn(1, 1, 6, dim, generator=generator)

    def calls(part):
        return (block.forward_pose(part, e, None, None)[0], block.kv_from_input(part, e, None)[0],
                block.forward_gen(part, e, None, None, None, None, 3, 2, None))

    with torch.no_grad():
        want = calls(x)
        wan_norm_parity.bind_methods([block])
        with wan_norm_parity.one_gpus_rows(2):
            halves = [calls(part) for part in x.chunk(2, dim=1)]
        outside = calls(x[:, :6])
    for whole, *parts in zip(want, *halves, strict=True):
        assert frames._equal(torch.cat(parts, dim=1), whole)
    assert set(seen[None]) == {(1, rows)}
    assert not torch.equal(outside[0], halves[0][0]), "a call outside the block loop is stock's"


def test_the_animate2_adapter_binds_its_blocks(comfy_wan):
    from comfy.ldm.wan.model_animate2 import WanAnimate2Model

    from dgx_monarch.adapters.wan_animate2 import WanAnimate2Adapter

    model = WanAnimate2Model(patch_size=(1, 2, 2), text_len=4, in_dim=36, dim=8, ffn_dim=16, freq_dim=2,
                             text_dim=4, out_dim=1, num_heads=1, num_layers=2, device="cpu",
                             operations=comfy_wan[0].disable_weight_init)
    WanAnimate2Adapter().inject_usp(model, InjectionContext(
        topology_sp=2, usp_attention=types.SimpleNamespace(effective_kernel="TORCH_FLASH")))
    for block in model.blocks:
        assert {"forward_pose", "kv_from_input", "forward_gen", "_cross_attn_ffn"} <= set(vars(block))


def test_the_limit_is_the_one_stocks_function_has(comfy_wan):
    """The number is stock's own literal, so a ComfyUI that moves it is seen here."""
    from comfy.ldm.wan import model_animate2

    assert wan_norm_parity.known(comfy_wan[1].modulate)
    assert model_animate2.modulate is comfy_wan[1].modulate


def test_an_unknown_modulate_stays_stocks_and_is_named_once(comfy_wan, caplog):
    module = comfy_wan[1]
    made: dict = {}
    exec(_STAND_IN.format(limit=1234), vars(module), made)  # noqa: S102  (the source above)
    with caplog.at_level(logging.WARNING, logger=wan_norm_parity.log.name):
        assert not wan_norm_parity.known(made["modulate"])
        assert not wan_norm_parity.known(made["modulate"])
    (line,) = [record.getMessage() for record in caplog.records]
    assert "not the one this release knows" in line
