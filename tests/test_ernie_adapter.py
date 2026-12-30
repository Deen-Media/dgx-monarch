"""Ernie-Image sharding bookkeeping (CPU, no comfy import, no distributed init).

The joint sequence is [image, text] with the image first and the image
temporal RoPE index equal to the text length Tmax. These tests pin the
pure-logic invariants the adapter relies on: full-length id construction,
one sharding of tokens and rope in the forward (never reindex), image-first head slicing,
and the typed attention-mask rejects (which fire before any comfy import,
so plain fakes exercise the real bound forwards).
"""
import types

import pytest
import torch

from dgx_monarch.adapters import base
from dgx_monarch.adapters.base import InjectionContext, UnsupportedModelError
from dgx_monarch.adapters.ernie import ErnieAdapter, _joint_rope_ids


def _ids(start, length):
    # Distinct per-position values stand in for tokens/rope rows: an identity
    # "embedder" makes alignment directly comparable.
    return torch.arange(start, start + length).view(1, length, 1).float()


def test_joint_rope_ids_image_first_at_tmax():
    ids = _joint_rope_ids(1, 2, 3, 4, None, torch.device("cpu"))
    assert ids.shape == (1, 2 * 3 + 4, 3)

    img, txt = ids[0, :6], ids[0, 6:]
    # Image temporal index == Tmax; text occupies temporal 0..Tmax-1.
    assert torch.all(img[:, 0] == 4.0)
    assert torch.equal(txt[:, 0], torch.arange(4.0))
    assert torch.all(txt[:, 1:] == 0.0)
    # Row-major (h, w) spatial grid.
    assert torch.equal(img[:, 1], torch.tensor([0.0, 0.0, 0.0, 1.0, 1.0, 1.0]))
    assert torch.equal(img[:, 2], torch.tensor([0.0, 1.0, 2.0, 0.0, 1.0, 2.0]))


def test_joint_rope_ids_honor_rope_options():
    opts = {"scale_y": 2.0, "scale_x": 3.0, "shift_t": 5.0, "shift_y": 1.0, "shift_x": 0.5}
    ids = _joint_rope_ids(1, 2, 2, 3, opts, torch.device("cpu"))
    img = ids[0, :4]
    assert torch.all(img[:, 0] == 3.0 + 5.0)  # Tmax + shift_t
    # h: linspace(shift_y, (hp-1)*scale_y + shift_y, hp); w likewise.
    assert torch.equal(img[:, 1], torch.tensor([1.0, 1.0, 3.0, 3.0]))
    assert torch.equal(img[:, 2], torch.tensor([0.5, 3.5, 0.5, 3.5]))


def test_image_index_depends_on_full_text_length():
    # The image temporal index tracks the full text length: ids rebuilt from a
    # local text shard (tmax=2 instead of 3) put the image at the wrong index.
    full = _joint_rope_ids(1, 1, 2, 3, None, torch.device("cpu"))
    local_wrong = _joint_rope_ids(1, 1, 2, 2, None, torch.device("cpu"))
    assert torch.all(full[0, :2, 0] == 3.0)
    assert not torch.equal(local_wrong[0, :2, 0], full[0, :2, 0])


class _FirstBlock(Exception):
    """Raised by the first block with the token and rope rows the forward gave it."""


@pytest.mark.parametrize("tmax", [3, 4])  # an odd joint stream, which is padded, and an even one
def test_the_forward_gives_every_rank_the_rope_rows_of_its_own_tokens(sp, tmax):
    # Each token carries the full-length (t, h, w) index of its place and the rope
    # embedder hands the ids through, so on every rank the rows a block gets are equal
    # when, and only when, tokens and rope took one pad and chunk (never reindex).
    grid = torch.tensor([[tmax, h, w] for h in range(2) for w in range(3)]).view(1, 6, 3).float()
    text = torch.tensor([[t, 0, 0] for t in range(tmax)]).view(1, tmax, 3).float()

    class Block:
        self_attention = _FakeAttention()

        def __call__(self, hidden, rope, _temb):
            raise _FirstBlock(hidden, rope)

    model = types.SimpleNamespace(
        layers=[Block()], patch_size=1, x_embedder=lambda _x: grid, text_proj=None, pos_embed=lambda ids: ids,
        time_proj=lambda t: t, time_embedding=lambda t: t, adaLN_modulation=lambda _c: torch.zeros(1, 18))
    ErnieAdapter().inject_usp(model, InjectionContext(topology_sp=2, usp_attention=None))
    seen = []
    for rank in (0, 1):
        sp(2, rank)
        with pytest.raises(_FirstBlock) as block:
            model.forward(torch.zeros(1, 4, 2, 3), torch.zeros(1), text)
        tokens, rope = block.value.args
        assert torch.equal(tokens, rope)
        seen.append(tokens)
    assert torch.equal(torch.cat(seen, dim=1)[:, :6 + tmax], torch.cat((grid, text), dim=1))


def test_gather_then_head_slice_recovers_image_tokens(sp):
    # n_img + tmax = 9 does not divide sp=2: shard_seq pads to 10, the
    # gather trims back to 9, and the head slice recovers image-first rows.
    img, txt = _ids(200, 6), _ids(100, 3)
    joint = torch.cat((img, txt), dim=1)
    shards, orig = [], 0
    for rank in (0, 1):
        sp(2, rank)
        local, orig = base.shard_seq(joint)
        shards.append(local)
    gathered = torch.cat(shards, dim=1).narrow(1, 0, orig)
    assert torch.equal(gathered, joint)
    assert torch.equal(gathered[:, :6], img)


class _FakeAttention:
    pass


class _FakeErnie:
    def __init__(self, n_layers):
        self.layers = [types.SimpleNamespace(self_attention=_FakeAttention()) for _ in range(n_layers)]


def _injected(n_layers=2):
    model = _FakeErnie(n_layers)
    ErnieAdapter().inject_usp(model, InjectionContext(topology_sp=2, usp_attention=None))
    return model


def test_forward_rejects_real_attention_mask():
    model = _injected()
    with pytest.raises(UnsupportedModelError, match="attention mask"):
        model.forward(
            torch.zeros(1, 4, 2, 2), torch.zeros(1), torch.zeros(1, 3, 8),
            attention_mask=torch.ones(1, 3),
        )


def test_attention_bind_rejects_real_mask():
    model = _injected(n_layers=3)
    for layer in model.layers:
        with pytest.raises(UnsupportedModelError, match="attention mask"):
            layer.self_attention.forward(torch.zeros(1, 4, 8), attention_mask=torch.ones(1, 4))


def test_inject_binds_forward_and_every_layer():
    model = _injected(n_layers=3)
    assert "forward" in model.__dict__
    for layer in model.layers:
        assert "forward" in layer.self_attention.__dict__


# The matches() trio (exact-type accept, typed reject on an unvetted
# subclass, foreign-model decline) is in the table in tests/test_adapter_matches.py.


def test_adapter_contract_declared():
    adapter = ErnieAdapter()
    assert adapter.family == "ernie"
    assert adapter.model_base_classes == ("ErnieImage",)
    # A driver pad would be inexact: the image RoPE index is the text length
    # Tmax, and the maskless blocks would attend the pad rows.
    assert adapter.cfg_cond_padding == "none"
