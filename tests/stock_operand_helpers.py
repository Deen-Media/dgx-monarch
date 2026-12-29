"""One attention kernel for ComfyUI's own calls and the ranks', with the operands kept.

The exactness tests compare what each attention call receives. A sharded call
reaches the harness of tests/pad_rows_comfy_helpers.py; a call that ComfyUI
answers itself (every call of the one-GPU forward, and a rank's replicated
refiners) runs through the override made here, on the same kernel and recorded
in the same (batch, rows, heads * width) layout.
"""
from __future__ import annotations

import torch

from dgx_monarch.adapters.base import USP_ATTENTION_OVERRIDE_ATTR


def sdpa(attention_module):
    """ComfyUI's SDPA attention without its wrapper. The default on a CPU picks
    its chunk size from free memory, so no exactness test rests on it."""
    kernel = attention_module.attention_pytorch
    return getattr(kernel, "__wrapped__", kernel)


def options_through(kernel, calls: list | None = None) -> dict:
    """Fresh transformer options whose attention runs ``kernel`` and appends each
    call's (q, k, v) to ``calls``. K and V heads are repeated to the query's, as
    the pack's dispatch repeats them."""
    def override(_func, q, k, v, heads, mask=None, **options):
        assert options.get("skip_reshape"), "the operands are not split into heads"
        width = q.shape[-1]
        k, v = (t.repeat_interleave(heads // t.shape[1], dim=1) for t in (k, v))
        q, k, v = (t.transpose(1, 2).reshape(t.shape[0], t.shape[2], -1) for t in (q, k, v))
        if calls is not None:
            calls.append(tuple(t.clone() for t in (q, k, v)))
        out = kernel(q, k, v, heads, mask)
        if options.get("skip_output_reshape"):
            return out.reshape(out.shape[0], -1, heads, width).transpose(1, 2)
        return out

    # The pack takes an override without this mark for another node's and refuses.
    setattr(override, USP_ATTENTION_OVERRIDE_ATTR, True)
    return {"optimized_attention_override": override}


def assert_stock_operands(seen: list[tuple], stock: list[tuple], same) -> None:
    """Each recorded call of one rank, ``(entry, q, k, v)``, received stock's rows."""
    assert len(seen) == len(stock)
    for index, ((_entry, *got), want) in enumerate(zip(seen, stock, strict=True)):
        for name, value, reference in zip("qkv", got, want, strict=True):
            assert same(value, reference), (index, name)


def rank_calls(operands: list[tuple[torch.Tensor, ...]]) -> list[tuple]:
    """Calls recorded without an entry name, in the form a harness records them."""
    return [("stock", *call) for call in operands]
