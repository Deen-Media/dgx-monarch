"""Fast attention: SageAttention with INT8 queries and keys and FP8 values, called directly.

Only what the experiments need: one call with the settings the plan names, and
the same sink as the exact path. ``smooth_k`` stays off. Its correction is a BF16
matrix product whose rounding may depend on the number of rows, and the general
entry point of the installed version does not pass the switch on.

Keys and values must be whole and in BF16 on both Sparks before this call,
because the value scale covers all keys.
"""
from __future__ import annotations

import torch
from torch import Tensor

from .attention_bf16 import ROW_MULTIPLE, apply_sink
from .card import KernelCard


def attend(query: Tensor, key: Tensor, value: Tensor, sink: Tensor) -> tuple[Tensor, Tensor]:
    """As ``attention_bf16.attend``, in 8 bits."""
    from sageattention.core import sageattn_qk_int8_pv_fp8_cuda

    if not query.dtype == key.dtype == value.dtype == torch.bfloat16:
        raise ValueError("query, key and value must be BF16")
    with torch.no_grad():
        part, log_sum = sageattn_qk_int8_pv_fp8_cuda(
            query[None], key[None], value[None], tensor_layout="NHD", qk_quant_gran="per_warp",
            pv_accum_dtype="fp32+fp16", smooth_k=False, return_lse=True)
    result = torch.empty_like(query)
    apply_sink(part[0], log_sum[0], sink, result)
    return result, log_sum[0].to(torch.float32)


CARD = KernelCard(
    name="attention-int8",
    part="attention",
    shapes="query [Tq, Hq, 128], key and value [Tk, Hkv, 128], Hq a multiple of Hkv, one sink per query head",
    formats=("bf16 in, int8 queries and keys, fp8 values",),
    arithmetic="INT8 and FP8 products in SageAttention, FP32 log-sum-exp and sink factor, output in BF16",
    twin="plain.attention_plain",
    row_multiple=ROW_MULTIPLE,
    settings={"qk_quant_gran": "per_warp", "pv_accum_dtype": "fp32+fp16", "smooth_k": False},
)
