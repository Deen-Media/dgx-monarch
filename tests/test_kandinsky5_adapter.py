"""CPU contracts for Kandinsky5 padding, RoPE sharding, binding, and detection.

CFG padding cuts the rows the Worker's pad stamped and refuses ragged batches
because this adapter has no text mask. USP binds forward_orig, visual
self-attention and the visual feed-forward directly: decoder cross-attention
shares transformer_options and must stay stock, as must the text blocks. CFG
padding binds _forward.
"""
import copy
from types import SimpleNamespace

import pytest
import torch

from dgx_monarch.adapters import base, cfg_pad_rows
from dgx_monarch.adapters.base import InjectionContext, UnsupportedModelError
from dgx_monarch.adapters.kandinsky5 import Kandinsky5Adapter, _trim_context_or_raise


def test_trim_uniform_pad_is_exact():
    ctx = torch.ones(1, 6, 8)
    ctx[:, 4:] = 0.0  # Worker-appended rows, whose count the pad stamped
    out = _trim_context_or_raise(ctx, torch.tensor([4]))
    assert out.shape[1] == 4
    assert torch.equal(out, ctx[:, :4])
    # Unstamped, the same zero tail is the conditioning's own and stays.
    assert torch.equal(_trim_context_or_raise(ctx), ctx)


def test_trim_noop_without_padding():
    ctx = torch.ones(2, 5, 8)
    out = _trim_context_or_raise(ctx)
    assert out.shape[1] == 5
    assert torch.equal(out, ctx)


def test_trim_conditioning_zero_out_untouched():
    # An all-zero conditioning is a real uncond, not padding: never trimmed.
    ctx = torch.zeros(1, 6, 8)
    out = _trim_context_or_raise(ctx)
    assert out.shape[1] == 6


def test_trim_ragged_batch_raises_typed():
    # When one call holds different real lengths, krea2 falls back to an additive
    # bias; kandinsky5 has no mask, so it raises a typed error and never attends a pad.
    ctx = torch.ones(2, 8, 8)
    ctx[0, 5:] = 0.0
    ctx[1, 3:] = 0.0
    with pytest.raises(UnsupportedModelError, match="maskless"):
        _trim_context_or_raise(ctx, torch.tensor([5, 3]))


def test_zero_pad_rows_are_not_neutral_through_text_embeddings():
    # Why the pad is trimmed: TextEmbeddings is Linear(bias=True) then an affine
    # LayerNorm, so a zero pad row embeds to LayerNorm(bias), not zero, and the
    # text blocks and every cross-attention would attend to it.
    lin = torch.nn.Linear(4, 4)
    with torch.no_grad():
        lin.weight.zero_()
        lin.bias.copy_(torch.arange(4.0))
        embedded = torch.nn.LayerNorm(4)(lin(torch.zeros(1, 4)))
    assert float(embedded.abs().sum()) > 0.0


def test_freqs_batch1_broadcast_survives_sharding(sp):
    # Visual freqs are (1, L, 1, head_dim/2, 2, 2) while tokens are (B, L, D);
    # both shard on dim=1, so the batch-1 broadcast must survive chunking and
    # each rank's freqs slice must cover exactly its token positions.
    length = 10
    freqs = torch.arange(length).view(1, length, 1, 1, 1, 1).float().expand(1, length, 1, 4, 2, 2)
    tokens = torch.arange(length).view(1, length, 1).float().expand(2, length, 3)
    shards = []
    for rank in (0, 1):
        sp(2, rank)
        f_local, _ = base.shard_seq(freqs, dim=1)
        t_local, t_orig = base.shard_seq(tokens, dim=1)
        assert f_local.shape[0] == 1  # broadcast batch intact
        assert f_local.shape[1] == t_local.shape[1]
        # Positions align: the freqs slice is the token slice's position run.
        assert torch.equal(f_local[0, :, 0, 0, 0, 0], t_local[0, :, 0])
        shards.append(f_local)
    assert torch.equal(torch.cat(shards, dim=1).narrow(1, 0, t_orig), freqs)


def test_freqs_divisibility_pad_is_zero_and_bookkept(sp):
    # Odd length: freqs zero-pad to the SP multiple as the tokens do, and the
    # token shard's orig_len is what sp_gather trims back to.
    length = 7
    freqs = torch.randn(1, length, 1, 4, 2, 2)
    padded, orig = base.pad_seq_to_multiple(freqs, 2, dim=1)
    assert orig == length and padded.shape[1] == 8
    assert float(padded[:, length:].abs().sum()) == 0.0
    sp(2, 1)
    f_local, _ = base.shard_seq(freqs, dim=1)
    assert torch.equal(f_local, padded.chunk(2, dim=1)[1])
    _, token_orig = base.shard_seq(torch.randn(2, length, 3), dim=1)
    assert token_orig == length


_STOCK = object()


class _Mod:
    def __init__(self):
        self.forward = _STOCK


class _DecoderBlock:
    def __init__(self):
        self.self_attention = _Mod()
        self.cross_attention = _Mod()
        self.feed_forward = _Mod()


class _EncoderBlock:
    def __init__(self):
        self.self_attention = _Mod()
        self.feed_forward = _Mod()


class _FakeK5:
    def __init__(self, visual=3, text=2):
        self.visual_transformer_blocks = [_DecoderBlock() for _ in range(visual)]
        self.text_transformer_blocks = [_EncoderBlock() for _ in range(text)]
        self.forward_orig = _STOCK
        self._forward = _STOCK


def test_inject_usp_binds_the_visual_self_attention_and_feed_forward_only():
    model = _FakeK5()
    Kandinsky5Adapter().inject_usp(model, InjectionContext(topology_sp=2, usp_attention=object()))
    for block in model.visual_transformer_blocks:
        assert block.self_attention.forward is not _STOCK  # USP-routed
        assert block.feed_forward.forward is not _STOCK    # cut where stock cuts the whole stream
        assert block.cross_attention.forward is _STOCK     # stock: local q, full text k/v
    for block in model.text_transformer_blocks:
        assert block.self_attention.forward is _STOCK      # replicated text path stays stock
        assert block.feed_forward.forward is _STOCK
    assert model.forward_orig is not _STOCK
    assert model._forward is _STOCK  # pro rope rescale sees the full pre-shard grid


def test_inject_cfg_pad_forward_binds_forward():
    model = _FakeK5()
    Kandinsky5Adapter().inject_cfg_pad_forward(model)
    assert model._forward is not _STOCK
    assert model.forward_orig is _STOCK  # pure-cfg keeps the stock block loop


def test_stock_cfg_reentry_uses_the_current_replica_and_consumes_only_the_stamp():
    calls = []
    marker = object()
    options = {}

    class Model:
        def _forward(self, x, timestep, context, y, time_dim_replace, transformer_options, **kwargs):
            calls.append((self, context.shape[1]))
            assert transformer_options is options
            assert kwargs == {"marker": marker}
            assert x is timestep is y is time_dim_replace is marker
            if context.shape[1] == 3:
                return self._forward(x, timestep, context[:, :2], y, time_dim_replace,
                                     transformer_options, **kwargs)
            return context

    model = Model()
    for _ in range(2):
        Kandinsky5Adapter().inject_cfg_pad_forward(model)
    replica = copy.deepcopy(model)
    cfg_pad_rows.assert_read(replica, "kandinsky5")
    out = replica._forward(marker, marker, torch.zeros(1, 5, 4), marker, marker, options,
                           marker=marker, **{cfg_pad_rows.TEXT_ROWS: torch.tensor([3])})
    assert calls == [(replica, 3), (replica, 2)]
    assert torch.equal(out, torch.zeros(1, 2, 4))


def test_visual_attention_uses_both_stock_projection_results():
    model = _FakeK5(visual=1)
    attention = model.visual_transformer_blocks[0].self_attention
    attention.num_heads, attention.head_dim = 2, 3
    attention.to_query, attention.query_norm = torch.nn.Identity(), object()
    attention.to_key, attention.key_norm = torch.nn.Identity(), object()
    attention.to_value = attention.out_layer = lambda x: x
    x = torch.zeros(1, 4, 6)
    freqs = object()
    calls = []

    def compute(rows, rope, proj, norm, /):
        assert rows is x and rope is freqs
        calls.append((proj, norm))
        return torch.full((1, 4, 2, 3), float(len(calls)))

    def dispatch(q, k, v, heads, drop_rows):
        assert heads == 2 and drop_rows is None
        assert torch.equal(q, x + 1) and torch.equal(k, x + 2)
        return v

    attention._compute_qk = compute
    Kandinsky5Adapter().inject_usp(model, InjectionContext(topology_sp=2, usp_attention=dispatch))
    assert torch.equal(attention.forward(x, freqs), x)
    assert calls == [(attention.to_query, attention.query_norm),
                     (attention.to_key, attention.key_norm)]


@pytest.mark.parametrize("sp", [1, 2])
def test_cfg_worker_binds_only_the_selected_forward(monkeypatch, sp):
    from dgx_monarch.actor.worker import GPUWorker
    from dgx_monarch.adapters import quant_activation_scale

    class Bound(Exception):
        pass

    def after_injection(*args, **kwargs):
        raise Bound

    model = _FakeK5()
    patcher = SimpleNamespace(model=SimpleNamespace(diffusion_model=model), model_options={})
    dispatch = SimpleNamespace(bind_capability=lambda *_: None, effective_kernel="TORCH_FLASH")
    worker = SimpleNamespace(topology={"cfg": 2, "ulysses": sp}, _attn=dispatch)
    monkeypatch.setattr("dgx_monarch.actor.worker.store_fsdp.validate_injection", lambda *_: None)
    monkeypatch.setattr("dgx_monarch.actor.partial_load_guard.install", lambda *_: None)
    monkeypatch.setattr("dgx_monarch.actor.held_rows_price.install", lambda *_: None)
    monkeypatch.setattr("dgx_monarch.adapters.adapter_for", lambda *_: Kandinsky5Adapter())
    monkeypatch.setattr("dgx_monarch.adapters.sol_attention.bind_sol_scope", lambda *_: None)
    monkeypatch.setattr("dgx_monarch.adapters.attention_capability.assert_kernel_capability",
                        lambda *_: None)
    monkeypatch.setattr(quant_activation_scale, "install", after_injection)
    with pytest.raises(Bound):
        GPUWorker._inject_for_topology(worker, patcher, "bf16", [], None)
    assert (model._forward is _STOCK) == (sp > 1)
    assert (model.forward_orig is _STOCK) == (sp == 1)


# The matches() trio (video and image exact-type accept, typed refusal of an
# unvetted subclass, foreign-model decline) is tabled in
# tests/test_adapter_matches.py.


def test_state_dict_keys_never_mis_detect_as_another_family():
    # kandinsky5 checkpoint keys must not match another family's signature:
    # wan's "text_embedding." and "self_attn." needles are near-misses of
    # kandinsky's plural, longer names. detect._SIGNATURES holds a kandinsky5
    # row, so detect answers "kandinsky5"; "unknown" would name no other family.
    from dgx_monarch.adapters.detect import detect_family_from_keys

    keys = [
        "model.diffusion_model.text_embeddings.in_layer.weight",
        "model.diffusion_model.pooled_text_embeddings.in_layer.weight",
        "model.diffusion_model.visual_embeddings.in_layer.weight",
        "model.diffusion_model.time_embeddings.in_layer.weight",
        "model.diffusion_model.text_transformer_blocks.0.self_attention.to_query.weight",
        "model.diffusion_model.text_transformer_blocks.0.text_modulation.out_layer.weight",
        "model.diffusion_model.visual_transformer_blocks.0.self_attention.to_query.weight",
        "model.diffusion_model.visual_transformer_blocks.0.cross_attention.to_key.weight",
        "model.diffusion_model.visual_transformer_blocks.0.visual_modulation.out_layer.weight",
        "model.diffusion_model.out_layer.out_layer.weight",
    ]
    assert detect_family_from_keys(keys) in ("unknown", "kandinsky5")
