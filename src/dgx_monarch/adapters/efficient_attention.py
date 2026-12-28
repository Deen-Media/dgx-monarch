"""TORCH_EFFICIENT with a log-sum-exp that Ring can merge.

Torch's memory efficient attention rounds the length of the log-sum-exp it
returns up to a multiple of 32, and yunchang passes that on. Ring then merges
two partial results by it, so a rank whose token count is no multiple of 32
failed there with a size mismatch, after the model loaded. The added entries
belong to no token.
"""
from __future__ import annotations


class _Efficient:
    """No ``AttnType``, so xFuser and yunchang take the processor given beside it."""


def efficient_kernel(attn_type) -> dict:
    """The two arguments that bind the trimmed kernel to ``xFuserLongContextAttention``."""
    from yunchang.kernels import select_flash_attn_impl

    forward = select_flash_attn_impl(attn_type, stage="fwd-only")

    def trimmed(q, k, v, **kwargs):  # (B, L, H, D); the log-sum-exp is (B, H, L or more)
        out, lse = forward(q, k, v, **kwargs)
        return out, lse[..., : q.shape[1]]

    return {"attn_type": _Efficient(), "attn_processor": trimmed}
