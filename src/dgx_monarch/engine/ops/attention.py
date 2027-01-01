"""Attention: with a learned sink and grouped queries, with a learned score for an empty row, and the plain form."""
from __future__ import annotations

from collections.abc import Callable, Sequence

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


def scored_sink_attention(
    queries: torch.Tensor, keys: torch.Tensor, values: torch.Tensor, sinks: torch.Tensor, key_heads: Sequence[int]
) -> torch.Tensor:
    """Let my query rows look at every key and value row, and at one empty row with a learned score.

    Shapes: queries [my rows, query heads, width], keys and values [all rows,
    key heads, width], sinks [query heads]. Query head ``h`` uses key head
    ``key_heads[h]``. The sink's score is ``sinks[h]`` itself, for every row and
    without the division by the root of the width. It takes a share of the
    softmax and adds nothing to the sum, because its value is zero. All
    arithmetic and the result are FP32.
    """
    if keys.shape != values.shape or keys.shape[2] != queries.shape[2]:
        raise ValueError(f"queries {tuple(queries.shape)}, keys {tuple(keys.shape)} and values "
                         f"{tuple(values.shape)} do not fit together")
    if not len(key_heads) == len(sinks) == queries.shape[1] or not set(key_heads) <= set(range(keys.shape[1])):
        raise ValueError(f"{queries.shape[1]} query heads need as many sinks and key heads below {keys.shape[1]}, "
                         f"not {len(sinks)} and {tuple(key_heads)}")
    results = []
    for head, source in enumerate(key_heads):
        run = _one_scored_head(keys[:, source].float().contiguous(), values[:, source].float().contiguous(),
                               sinks[head].float())
        results.append(in_blocks(run, queries[:, head]))
    return torch.stack(results, dim=1)


def _one_scored_head(
    keys: torch.Tensor, values: torch.Tensor, sink: torch.Tensor
) -> Callable[[torch.Tensor], torch.Tensor]:
    """The attention of one query head, with the sink's score in front of the real ones."""
    scale = keys.shape[1] ** -0.5

    def run(queries: torch.Tensor) -> torch.Tensor:
        scores = (queries.float() @ keys.T) * scale
        shares = torch.softmax(torch.cat([sink.expand(len(scores), 1), scores], dim=-1), dim=-1)
        return shares[:, 1:].contiguous() @ values

    return run


def gate_heads(rows: torch.Tensor, gates: torch.Tensor) -> torch.Tensor:
    """Multiply every head of [rows, heads, width] by the logistic function of its gate [rows, heads], in FP32."""
    return in_blocks(lambda block, gate: block.float() * torch.sigmoid(gate.float())[..., None], rows, gates)
