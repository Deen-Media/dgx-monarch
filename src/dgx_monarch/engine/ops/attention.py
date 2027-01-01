"""Attention: with a learned sink and grouped queries, and the plain form with its scores written out."""
from __future__ import annotations

from collections.abc import Callable

import torch

from .blocks import in_blocks


def attention(
    queries: torch.Tensor,
    keys: torch.Tensor,
    values: torch.Tensor,
    sink_key: torch.Tensor,
    sink_value: torch.Tensor,
) -> torch.Tensor:
    """Let my query rows look at every key and value row, and at one learned sink.

    Shapes: queries [my rows, query heads, width], keys and values [all rows,
    key heads, width], sink_key and sink_value [key heads, width]. The query
    heads are a whole multiple of the key heads, and query head ``h`` uses key
    head ``h // group``. The sink is one more row that every query can choose;
    it stands first in the sum. All arithmetic and the result are FP32.
    """
    query_heads, width = queries.shape[1:]
    key_heads = keys.shape[1]
    if key_heads == 0 or query_heads % key_heads:
        raise ValueError(f"{query_heads} query heads do not group over {key_heads} key heads")
    if keys.shape != values.shape or keys.shape[2] != width:
        raise ValueError(f"keys {tuple(keys.shape)} and values {tuple(values.shape)} do not fit width {width}")
    if sink_key.shape != keys.shape[1:] or sink_value.shape != keys.shape[1:]:
        raise ValueError(f"the sink must have the shape {tuple(keys.shape[1:])}")
    group = query_heads // key_heads
    all_keys = torch.cat([sink_key[None].float(), keys.float()])
    all_values = torch.cat([sink_value[None].float(), values.float()])
    results = []
    for head in range(query_heads):
        head_keys = all_keys[:, head // group].contiguous()
        head_values = all_values[:, head // group].contiguous()
        results.append(in_blocks(_one_head(head_keys, head_values), queries[:, head].float()))
    return torch.stack(results, dim=1)


def _one_head(keys: torch.Tensor, values: torch.Tensor) -> Callable[[torch.Tensor], torch.Tensor]:
    """The attention of one query head over its keys and values, sink included."""
    scale = keys.shape[1] ** -0.5

    def run(queries: torch.Tensor) -> torch.Tensor:
        return torch.softmax((queries @ keys.T) * scale, dim=-1) @ values

    return run


def written_attention(
    queries: torch.Tensor, keys: torch.Tensor, values: torch.Tensor, hidden: torch.Tensor | None
) -> torch.Tensor:
    """Let queries [..., rows, width] look at keys and values [..., other rows, width] in one call.

    The softmax runs in FP32, everything else in the type of the queries. ``hidden`` is True where a query must
    not look. It is the plain twin of torch's joined kernel.
    """
    scores = (queries @ keys.mT) * queries.shape[-1] ** -0.5
    if hidden is not None:
        scores = scores.masked_fill_(hidden, float("-inf"))
    return torch.softmax(scores, dim=-1, dtype=torch.float32).to(queries.dtype) @ values
