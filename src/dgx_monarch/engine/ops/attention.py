"""Attention: with a learned sink and grouped queries, with a learned score for an empty row, and the plain form."""
from __future__ import annotations

from collections.abc import Callable

import torch

from .blocks import BLOCK_ROWS, in_blocks

SCORES_AT_ONCE = 2**27  # the largest table of scores in one call, 512 MiB, unless one head alone needs more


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
    queries: torch.Tensor,
    keys: torch.Tensor,
    values: torch.Tensor,
    sinks: torch.Tensor,
    scores_at_once: int = SCORES_AT_ONCE,
) -> torch.Tensor:
    """Let my query rows look at every key and value row, and at one empty row with a learned score.

    Shapes: queries [my rows, query heads, width], keys and values [all rows,
    key heads, width], sinks [query heads]. Query head ``h`` uses key head
    ``h // group``, as in ``attention``. The sink's score is ``sinks[h]``
    itself, for every row and without the division by the root of the width. It
    takes a share of the softmax and adds nothing to the sum, because its value
    is zero. All arithmetic and the result are FP32.

    The table of scores never exists as a whole. One call holds BLOCK_ROWS query
    rows, and as many heads as ``scores_at_once`` allows, at least one. Each head
    is a product of its own inside the call, so that number changes the speed and
    the memory. The bytes stay the same on a CPU, which a test holds.
    """
    if keys.shape != values.shape or keys.shape[2] != queries.shape[2]:
        raise ValueError(f"queries {tuple(queries.shape)}, keys {tuple(keys.shape)} and values "
                         f"{tuple(values.shape)} do not fit together")
    heads, key_heads = queries.shape[1], keys.shape[1]
    if key_heads == 0 or heads % key_heads or len(sinks) != heads:
        raise ValueError(f"{heads} query heads do not group over {key_heads} key heads with {len(sinks)} sinks")
    together = max(1, scores_at_once // (BLOCK_ROWS * (len(keys) + 1)))
    source = torch.arange(heads, device=keys.device) // (heads // key_heads)
    results = []
    for first in range(0, heads, together):
        piece = slice(first, first + together)
        run = _scored_heads(_behind_zeros(keys, source[piece]), _behind_zeros(values, source[piece]), sinks[piece].float())
        results.append(in_blocks(run, queries[:, piece]))
    return torch.cat(results, dim=1)


def _behind_zeros(rows: torch.Tensor, heads: torch.Tensor) -> torch.Tensor:
    """Return [heads, 1 + rows, width] in FP32 from [rows, all heads, width]. Row 0 is the sink's and holds zeros."""
    table = torch.zeros((len(heads), len(rows) + 1, rows.shape[2]), dtype=torch.float32, device=rows.device)
    table[:, 1:] = rows[:, heads].transpose(0, 1)
    return table


def _scored_heads(
    keys: torch.Tensor, values: torch.Tensor, sinks: torch.Tensor
) -> Callable[[torch.Tensor], torch.Tensor]:
    """The attention of some query heads, each with its own keys and values [heads, rows, width]."""
    scale, turned = keys.shape[2] ** -0.5, keys.transpose(1, 2).contiguous()

    def run(queries: torch.Tensor) -> torch.Tensor:
        scores = torch.bmm(queries.float().transpose(0, 1).contiguous(), turned).mul_(scale)
        scores[:, :, 0] = sinks[:, None]
        return torch.bmm(torch.softmax(scores, dim=-1), values).transpose(0, 1).contiguous()

    return run


def gate_heads(rows: torch.Tensor, gates: torch.Tensor) -> torch.Tensor:
    """Multiply every head of [rows, heads, width] by the logistic function of its gate [rows, heads], in FP32."""
    return in_blocks(lambda block, gate: block.float() * torch.sigmoid(gate.float())[..., None], rows, gates)
