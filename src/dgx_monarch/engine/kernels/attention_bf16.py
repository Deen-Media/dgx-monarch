"""Exact attention: torch's ``varlen_attn`` in BF16, with a learned sink applied by us.

What the installed torch offers on this chip (read in
``torch/nn/attention/varlen.py`` of torch 2.15.0, compute capability 12.1):

* ``varlen_attn`` has two backends. cuDNN is used only for capability 9 and 10,
  so here the flash backend runs. Asking for ``num_splits`` rules cuDNN out as
  well. This module also pins the flash backend, so that a later torch cannot
  switch silently.
* Queries and keys may differ in length, and fewer key heads than query heads
  are allowed (``enable_gqa``).
* The log-sum-exp of each row comes back in FP32. There is no argument for a
  sink, so it is applied afterwards.
* ``num_splits=1`` stops the kernel from splitting the keys. Its documentation
  then promises equal bits for a sequence whatever else is in the batch. It does
  NOT promise equal bits for a row when the number of query rows changes. That a
  cut at a multiple of 128 query rows keeps the bytes is therefore something to
  measure (experiment A3), not something to assume.
* If it fails, ``rows_per_call`` runs fixed blocks of query rows, on one and on
  two Sparks alike. Then every call has the same shape, except the last one.

The sink is one more score per row with a value of zero. With L the log-sum-exp
of the real scores and s the sink's score, the softmax over both is the softmax
over the real ones times exp(L) / (exp(L) + exp(s)) = sigmoid(L - s). That
factor is computed in FP32 and multiplied once.
"""
from __future__ import annotations

import torch
from torch import Tensor

from .card import KernelCard

ROW_MULTIPLE = 128
SINK_ROWS = 4096


def call_edges(rows: int, rows_per_call: int | None) -> list[tuple[int, int]]:
    """First and last-plus-one query row of each call; one call when ``rows_per_call`` is None."""
    if rows_per_call is None:
        return [(0, rows)]
    if rows_per_call <= 0 or rows_per_call % ROW_MULTIPLE:
        raise ValueError(f"rows_per_call must be a multiple of {ROW_MULTIPLE}, got {rows_per_call}")
    return [(start, min(start + rows_per_call, rows)) for start in range(0, rows, rows_per_call)]


def sink_factor(log_sum: Tensor, sink: Tensor) -> Tensor:
    """FP32 share of the real keys ``[Hq, Tq]``, from their log-sum-exp and the sink scores ``[Hq]``."""
    return torch.sigmoid(log_sum.to(torch.float32) - sink.to(torch.float32)[:, None])


def apply_sink(output: Tensor, log_sum: Tensor, sink: Tensor, out: Tensor) -> None:
    """Write ``output [Tq, Hq, D]`` times the sink factor into ``out``, rounded once.

    Works on a fixed number of rows at a time to keep the FP32 copy small. The
    work is element by element, so the block size cannot change the bytes.
    """
    for start in range(0, output.shape[0], SINK_ROWS):
        rows = slice(start, start + SINK_ROWS)
        factor = sink_factor(log_sum[:, rows], sink).transpose(0, 1)[:, :, None]
        out[rows] = output[rows].to(torch.float32) * factor


def check_inputs(query: Tensor, key: Tensor, value: Tensor, sink: Tensor) -> None:
    """Refuse types and sizes that do not belong together. A single sink would otherwise serve every head."""
    if not query.dtype == key.dtype == value.dtype == torch.bfloat16:
        raise ValueError("query, key and value must be BF16")
    if key.shape != value.shape or query.shape[2] != key.shape[2] or query.shape[1] % key.shape[1]:
        raise ValueError(f"query {tuple(query.shape)}, key {tuple(key.shape)} and value {tuple(value.shape)} "
                         "do not belong together")
    if sink.shape != (query.shape[1],):
        raise ValueError(f"need one sink per query head, got {tuple(sink.shape)} for {query.shape[1]} heads")


def _call(query: Tensor, key: Tensor, value: Tensor) -> tuple[Tensor, Tensor]:
    from torch.nn.attention import SDPBackend, sdpa_kernel
    from torch.nn.attention.varlen import AuxRequest, varlen_attn

    rows, keys = query.shape[0], key.shape[0]
    query_edges = torch.tensor([0, rows], dtype=torch.int32, device=query.device)
    key_edges = torch.tensor([0, keys], dtype=torch.int32, device=query.device)
    with torch.no_grad(), sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        answer = varlen_attn(query, key, value, query_edges, key_edges, rows, keys, return_aux=AuxRequest(lse=True),
                           enable_gqa=query.shape[1] != key.shape[1], num_splits=1)
    output, log_sum = answer  # a pair, because the log-sum-exp was asked for
    return output, log_sum


def attend(query: Tensor, key: Tensor, value: Tensor, sink: Tensor,
           rows_per_call: int | None = None) -> tuple[Tensor, Tensor]:
    """Attention of ``query [Tq, Hq, D]`` over all of ``key`` and ``value [Tk, Hkv, D]``.

    Returns the BF16 output with the sink applied, and the FP32 log-sum-exp
    ``[Hq, Tq]`` without the sink. Key and value must be whole on both Sparks;
    only the query rows are cut, at a multiple of ``ROW_MULTIPLE``.
    """
    check_inputs(query, key, value, sink)
    result = torch.empty_like(query)
    log_sum = torch.empty(query.shape[1], query.shape[0], dtype=torch.float32, device=query.device)
    for start, stop in call_edges(query.shape[0], rows_per_call):
        part, part_sum = _call(query[start:stop], key, value)
        log_sum[:, start:stop] = part_sum
        apply_sink(part, part_sum, sink, result[start:stop])
    return result, log_sum


def attention_flop(query_rows: int, key_rows: int, heads: int, head_size: int) -> int:
    """Operations of both products."""
    return 4 * query_rows * key_rows * heads * head_size


CARD = KernelCard(
    name="attention-bf16",
    part="attention",
    shapes="query [Tq, Hq, 128], key and value [Tk, Hkv, 128], Hq a multiple of Hkv, one sink per query head",
    formats=("bf16",),
    arithmetic="BF16 products in torch varlen_attn, FP32 log-sum-exp and sink factor, output in BF16",
    twin="plain.attention_plain",
    row_multiple=ROW_MULTIPLE,
    settings={"backend": "flash", "num_splits": 1, "rows_per_call": 0},
)
