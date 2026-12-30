"""A refusal inside a step carries its class only where every rank refuses.

A sharded forward refuses a mask, a reference or an uneven batch that it reads from its own
call. On a mesh that is one sequence group every rank runs that call, so the refusal is class P
and the driver keeps the fleet with its loaded model (nodes/pending.typed_worker_refusal). Beside
a cfg split only one rank's conditioning may carry the cause, and the other waits for that rank
in the gather. There the same words go out untagged and the driver starts a new fleet.
"""
from __future__ import annotations

import types
from collections.abc import Callable
from typing import Any

import pytest
import torch

import test_cfg_paths as cfg_paths
import test_hunyuan_adapter as hunyuan
import test_lens_adapter as lens
import test_minimax_h3 as minimax_h3
from dgx_monarch.adapters import base, omnigen2, zimage
from dgx_monarch.adapters.base import InjectionContext, UnsupportedModelError
from dgx_monarch.adapters.boogu import BooguAdapter
from dgx_monarch.adapters.cogvideo import CogVideoXAdapter
from dgx_monarch.adapters.ernie import ErnieAdapter
from dgx_monarch.adapters.mage_flow import MageFlowAdapter
from dgx_monarch.adapters.pixeldit_comfy import PixelDiTAdapter
from dgx_monarch.adapters.wan_variants import WanDancerAdapter
from dgx_monarch.adapters.zimage import ZImageAdapter
from dgx_monarch.nodes.pending import typed_worker_refusal
from dgx_monarch.refusal import RefusalClass, parse_leading_refusal_tag, untagged
from test_boogu_adapter import _FakeBoogu, _ids
from test_boogu_adapter import comfy_stubs as comfy_stubs
from test_zimage_adapter import _FakeZImage


def _inject(adapter: Any, model: Any) -> Any:
    adapter.inject_usp(model, InjectionContext(topology_sp=2, usp_attention=object()))
    return model


def _boogu(ragged: bool = False, tokens: int = 3) -> None:
    model = _FakeBoogu([], with_ref=False)
    if ragged:
        model.rope_embedder = lambda *_a, **_k: (_ids(0, 3), _ids(3, 0), _ids(3, 4), _ids(0, 7), [3], [7, 9])
    _inject(BooguAdapter(), model).forward(
        torch.zeros(1, 1, 4, 4), torch.zeros(1), torch.ones(1, 3, 4), tokens, transformer_options={})


def _cogvideo(**cause: Any) -> None:
    model = _inject(CogVideoXAdapter(), types.SimpleNamespace(blocks=[]))
    model._forward(torch.zeros(1, 16, 1, 4, 4), torch.zeros(1), torch.zeros(1, 226, 8), **cause)


def _ernie(**cause: Any) -> None:
    _inject(ErnieAdapter(), types.SimpleNamespace(layers=[])).forward(
        torch.zeros(1, 4, 2, 2), torch.zeros(1), torch.zeros(1, 3, 8), **cause)


def _hunyuan(byt5: bool = False, **cause: Any) -> None:
    hunyuan._call(hunyuan._bound(byt5=byt5), **cause)


def _lens(mask: torch.Tensor) -> None:
    model = _inject(lens.LensAdapter(), lens._usp_fake())
    model._forward(torch.zeros(2, 4, 2, 2), torch.zeros(2), torch.zeros(2, 3, 8), attention_mask=mask)


def _h3(options: dict[str, Any] | None = None, **cause: Any) -> None:
    minimax_h3._bound_forward()._forward(
        minimax_h3._av_latents(), torch.zeros(1), torch.zeros(1, 4, 8), options or {},
        minimax_payload={"seed": 0, "audio_scale": 4.0}, **cause)


def _mage_flow(**cause: Any) -> None:
    _inject(MageFlowAdapter(), types.SimpleNamespace(transformer_blocks=[]))._forward(
        torch.zeros(1, 4, 2, 2), torch.zeros(1), torch.zeros(1, 3, 8), **cause)


def _pid(lq_latent: torch.Tensor | None) -> None:
    model = types.SimpleNamespace(lq_proj=types.SimpleNamespace(latent_channels=16), patch_size=2,
                                  patch_blocks=[], pixel_blocks=[], _forward=None)
    _inject(PixelDiTAdapter(), model)._forward(torch.zeros(1, 3, 4, 4), torch.zeros(1), lq_latent=lq_latent)


def _wan_dancer(**cause: Any) -> None:
    model = types.SimpleNamespace(blocks=[], music_encoder=[], ref_conv=object(),
                                  music_injector=types.SimpleNamespace(injector=[]))
    _inject(WanDancerAdapter(), model).forward_orig(None, None, None, **cause)


def _zimage(**cause: Any) -> None:
    _inject(ZImageAdapter(), _FakeZImage())._forward(
        torch.zeros(1, 16, 8, 8), torch.ones(1), torch.zeros(1, 4, 16), 4, **cause)


_MASK = torch.tensor([[1.0, 0.0, 1.0]])
_UNEVEN = torch.tensor([[1.0, 1.0, 0.0], [1.0, 1.0, 1.0]])

# The refusal's words, the call that carries the cause, and the same call without it.
SITES: dict[str, tuple[str, Callable[[], None], Callable[[], None]]] = {
    "boogu, uneven batch": ("boogu USP: this batch has non-uniform", lambda: _boogu(ragged=True), _boogu),
    "boogu, masked caption": ("boogu USP: num_tokens", lambda: _boogu(tokens=2), _boogu),
    "cogvideo, mask": ("cogvideo: this render carries an attention mask",
                       lambda: _cogvideo(attention_mask=_MASK), _cogvideo),
    "ernie, mask": ("ernie USP: a real attention mask reached the forward",
                    lambda: _ernie(attention_mask=_MASK), _ernie),
    "hunyuan, guiding frame": ("hunyuan: guiding_frame_index",
                               lambda: _hunyuan(guiding_frame_index=torch.zeros(1)), _hunyuan),
    "hunyuan, mask beside glyphs": (
        "hunyuan: this render carries a text attention mask",
        lambda: _hunyuan(byt5=True, txt_mask=_MASK, txt_byt5=torch.zeros(1, 5, 8)),
        lambda: _hunyuan(byt5=True, txt_byt5=torch.zeros(1, 5, 8))),
    "hunyuan, mask": ("hunyuan: this render carries a real attention mask",
                      lambda: _hunyuan(txt_mask=_MASK), _hunyuan),
    "lens, uneven text": ("lens: this render's text attention mask", lambda: _lens(_UNEVEN),
                          lambda: _lens(torch.ones(2, 3))),
    "mage_flow, mask": ("mage_flow: this render carries an encoder attention mask",
                        lambda: _mage_flow(attention_mask=_MASK), _mage_flow),
    "minimax_h3, mask": ("minimax_h3: this render carries a 'attention_mask'",
                         lambda: _h3(attention_mask=_MASK), _h3),
    "minimax_h3, block replacement": (
        "minimax_h3: a 'dit' block replacement",
        lambda: _h3({"patches_replace": {"dit": {("double_block", 0): object()}}}), _h3),
    "omnigen2, uneven batch": ("omnigen2 USP: this batch has non-uniform",
                               lambda: omnigen2._assert_uniform_batch([10, 12]),
                               lambda: omnigen2._assert_uniform_batch([10, 10])),
    "pid, no source latent": ("PiD requires lq_latent", lambda: _pid(None),
                              lambda: _pid(torch.zeros(1, 16, 2, 2))),
    "pid, another VAE's latent": ("PiD lq_latent has 4 channels", lambda: _pid(torch.zeros(1, 4, 2, 2)),
                                  lambda: _pid(torch.zeros(1, 16, 2, 2))),
    "wan_dancer, reference": ("WanDancer + reference_latent",
                              lambda: _wan_dancer(reference_latent=torch.zeros(1)), _wan_dancer),
    "zimage, mask": ("zimage USP: this render carries an effective caption attention mask",
                     lambda: _zimage(attention_mask=_MASK), lambda: _zimage()),
    "zimage, reference": ("zimage: reference latents",
                          lambda: _zimage(ref_latents=[torch.zeros(1, 16, 8, 8)]), lambda: _zimage()),
}


@pytest.fixture(autouse=True)
def _stand_ins(comfy_stubs, monkeypatch):
    monkeypatch.setattr(zimage, "_ulysses_degree", lambda: 2)


def _mesh(monkeypatch, world: int, sequence: int) -> None:
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda group=None: world)
    monkeypatch.setattr(base, "sp_world", lambda: sequence)


def _refused(call: Callable[[], Any], words: str) -> UnsupportedModelError:
    with pytest.raises(UnsupportedModelError) as caught:
        call()
    assert untagged(str(caught.value)).startswith(words)
    return caught.value


def _keeps_the_fleet(refused: Exception) -> bool:
    from monarch.actor import ActorError

    return typed_worker_refusal(ActorError(refused))


@pytest.mark.parametrize("site", sorted(SITES))
def test_a_refusal_that_every_rank_raises_keeps_the_fleet(monkeypatch, site):
    words, with_cause, _without = SITES[site]
    _mesh(monkeypatch, world=2, sequence=2)
    refused = _refused(with_cause, words)
    tag = parse_leading_refusal_tag(str(refused))
    assert tag is not None and tag.refusal_class is RefusalClass.PHYSICS
    assert _keeps_the_fleet(refused)


@pytest.mark.parametrize("site", sorted(SITES))
def test_beside_a_cfg_split_the_same_refusal_has_no_class(monkeypatch, site):
    """uly2+cfg2: one pair's conditioning carries the cause, and the other pair's call goes on."""
    words, with_cause, without = SITES[site]
    _mesh(monkeypatch, world=4, sequence=2)
    refused = _refused(with_cause, words)
    assert parse_leading_refusal_tag(str(refused)) is None
    assert not _keeps_the_fleet(refused)
    try:
        without()
    except UnsupportedModelError as other:
        pytest.fail(f"the call without the cause refused too: {other}")
    except Exception:  # the stand-in holds no model, so the forward ends in it
        pass


def test_the_other_cfg_rank_is_in_the_gather_when_one_refuses(monkeypatch):
    """A mask on one prompt: ComfyUI's two calls go to one cfg rank each, and only the first refuses."""
    _mesh(monkeypatch, world=4, sequence=2)
    conds = [cfg_paths._cond_slot(7, 2.0), cfg_paths._cond_slot(11, 5.0)]

    class _Model(cfg_paths._ToyCondBatch):
        def __call__(self, model, conds, x_in, timestep, model_options):
            if conds[0] is not None:  # the prompt that carries the mask
                _hunyuan(txt_mask=_MASK)
            return super().__call__(model, conds, x_in, timestep, model_options)

    refused = _refused(lambda: cfg_paths._dispatch_once(monkeypatch, conds, 2, 0, inner=_Model()),
                       "hunyuan: this render carries a real attention mask")
    assert not _keeps_the_fleet(refused)
    _out, sent, _calls = cfg_paths._dispatch_once(monkeypatch, conds, 2, 1, inner=_Model())
    assert sent is not None  # this rank ran its own call and gave its result to the gather
