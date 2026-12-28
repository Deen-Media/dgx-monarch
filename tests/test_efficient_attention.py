"""Torch's memory efficient kernel pads its log-sum-exp; Ring merges by it (adapters/efficient_attention.py)."""
from __future__ import annotations

import pytest
import torch


def _padded_kernel(q, k, v, **_kwargs):
    """What the kernel returns: right values, and a log-sum-exp as long as the next multiple of 32."""
    scores = torch.einsum("blhd,bmhd->bhlm", q, k) * q.shape[-1] ** -0.5
    out = torch.einsum("bhlm,bmhd->blhd", scores.softmax(-1), v)
    lse = scores.logsumexp(-1)
    return out, torch.nn.functional.pad(lse, (0, -lse.shape[-1] % 32), value=99.0)


@pytest.mark.parametrize("tokens", [32, 20])
def test_two_ring_parts_merge_to_the_whole_attention(monkeypatch, tokens):
    from yunchang import kernels
    from yunchang.ring.utils import update_out_and_lse

    from dgx_monarch.adapters.efficient_attention import efficient_kernel

    whole = kernels.AttnType.TORCH_EFFICIENT
    monkeypatch.setattr(kernels, "select_flash_attn_impl", lambda kind, stage: _padded_kernel)
    chosen = efficient_kernel(whole)
    assert not isinstance(chosen["attn_type"], kernels.AttnType)
    generator = torch.Generator().manual_seed(7)
    q, k, v = (torch.randn(1, n, 2, 8, generator=generator) for n in (tokens, 2 * tokens, 2 * tokens))
    out = lse = None
    for part in (slice(None, tokens), slice(tokens, None)):
        block = chosen["attn_processor"](q, k[:, part], v[:, part], dropout_p=0.0)
        assert block[1].shape == (1, 2, tokens)
        out, lse = update_out_and_lse(out, lse, *block)
    assert torch.allclose(out, _padded_kernel(q, k, v)[0], atol=1e-5)


def test_the_dispatch_binds_the_trimmed_kernel_and_leaves_the_others(monkeypatch):
    from xfuser.core import long_ctx_attention
    from yunchang.kernels import AttnType, select_flash_attn_impl

    from dgx_monarch.adapters import base

    built = []
    monkeypatch.setattr(long_ctx_attention, "xFuserLongContextAttention", lambda **kwargs: built.append(kwargs))
    monkeypatch.setattr(base, "_make_usp_attention_callable", lambda usp: usp)
    base.make_usp_attention("TORCH_EFFICIENT", True)
    base.make_usp_attention("TORCH_FLASH", True)
    efficient, flash = built
    processor = efficient["attn_processor"]
    assert select_flash_attn_impl(efficient["attn_type"], stage="fwd-only", attn_processor=processor) is processor
    assert flash == {"use_sync": True, "attn_type": AttnType.TORCH_FLASH}
