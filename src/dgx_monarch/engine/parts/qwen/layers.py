"""The layers of the text half: norm, attention of one of two kinds, norm, feed-forward.

Every function takes the rows in the state's type, BF16 or FP32, and returns
that type. Where the published model rounds in between, this code rounds too:
the comparison with it is by token row, and the order of rounding shows there.
"""
from __future__ import annotations

from collections.abc import Callable
from typing import NamedTuple

import torch
from torch.nn import functional

from ...ops import rotate_halves, unit_rms, written_attention
from ...rows import spans
from .memory_rule import Asked, by_blocks, unit, unit_query
from .sizes import TextSizes

Take = Callable[[str], torch.Tensor]


class Turns(NamedTuple):
    """cos and sin of the rows at hand, [rows, half the turned numbers]."""

    cos: torch.Tensor
    sin: torch.Tensor


class LinearState(NamedTuple):
    """What linear attention hands on to the next piece of a prompt."""

    before: torch.Tensor  # [kernel - 1, asked width], the last rows in front of the short convolution
    memory: torch.Tensor  # [value heads, key width, value width], FP32


class FullState(NamedTuple):
    """What full attention hands on: keys, normed and turned, and values of all rows so far."""

    keys: torch.Tensor  # [rows so far, key heads, head width]
    values: torch.Tensor


LayerState = LinearState | FullState


def rms_norm(rows: torch.Tensor, offset: torch.Tensor, eps: float) -> torch.Tensor:
    """Norm with a stored scale minus one: a stored 0 means a scale of 1."""
    return (unit_rms(rows, eps, -1) * (1.0 + offset.float())).to(rows.dtype)


def scaled_norm(rows: torch.Tensor, scale: torch.Tensor, eps: float) -> torch.Tensor:
    """Norm with the scale itself stored.

    It rounds to the type of ``rows`` before the scale. The product has the
    wider of both types, so a scale in FP32 gives FP32, as in the usual library.
    """
    return unit_rms(rows, eps, -1).to(rows.dtype) * scale


def feed_forward(rows: torch.Tensor, take: Take, at_once: int) -> torch.Tensor:
    gate, up, down = (take(f"mlp.{name}_proj.weight") for name in ("gate", "up", "down"))
    return torch.cat([
        functional.linear(functional.silu(functional.linear(some, gate)) * functional.linear(some, up), down)
        for some in rows.split(at_once)])


def short_convolution(
    rows: torch.Tensor, before: torch.Tensor, weight: torch.Tensor, at_once: int
) -> torch.Tensor:
    """Mix each number with the same number of the rows just before; the last weight belongs to the row itself.

    Written as sums in FP32 and rounded once. The BF16 convolution of some
    processor libraries has given wrong results.
    """
    kernel = weight.shape[-1]
    parts = weight.float().view(-1, kernel).unbind(1)
    whole = torch.cat([before, rows])
    done = []
    for start, end in spans(rows.shape[0], at_once):
        total = torch.zeros_like(whole[start:end], dtype=torch.float32)
        for back, part in enumerate(parts):
            total.addcmul_(whole[start + back : end + back].float(), part)
        done.append(total.to(rows.dtype))
    return torch.cat(done)


def log_decay(raised: torch.Tensor, log_rate: torch.Tensor, offset: torch.Tensor) -> torch.Tensor:
    """The logarithm of the factor that fades the memory. FP32, never above 0."""
    return -log_rate.float().exp() * functional.softplus(raised.float() + offset.float())


def linear_attention(
    rows: torch.Tensor, state: LinearState, take: Take, sizes: TextSizes, *, block: int, at_once: int, keep_small: bool
) -> tuple[torch.Tensor, LinearState]:
    """Attention through a memory of fixed size. It knows the order of the rows and no positions.

    Two small vectors are stored in FP32: the rate of the decay and the scale of
    the inner norm. With ``keep_small`` they stay so; without, they are rounded
    to the state's type, as the usual library does.
    """
    count, kind = rows.shape[0], rows.dtype
    small = torch.float32 if keep_small else kind
    asked = functional.linear(rows, take("linear_attn.in_proj_qkv.weight"))
    mixed = functional.silu(short_convolution(asked, state.before, take("linear_attn.conv1d.weight"), at_once))
    before = torch.cat([state.before, asked])[-(sizes.kernel - 1):].clone()
    del asked
    keys = sizes.linear_key_heads * sizes.linear_key_width
    query, key, value = mixed.split([keys, keys, sizes.linear_out], dim=-1)
    shape = (count, sizes.linear_key_heads, sizes.linear_key_width)
    shared = sizes.linear_value_heads // sizes.linear_key_heads
    raised = functional.linear(rows, take("linear_attn.in_proj_a.weight"))
    written = functional.linear(rows, take("linear_attn.in_proj_b.weight"))
    answers, memory = by_blocks(
        Asked(
            query=unit_query(query.view(shape), sizes.eps).repeat_interleave(shared, dim=1),
            key=unit(key.view(shape), sizes.eps).repeat_interleave(shared, dim=1),
            value=value.view(count, sizes.linear_value_heads, sizes.linear_value_width).float(),
            log_decay=log_decay(raised, take("linear_attn.A_log").to(small), take("linear_attn.dt_bias")),
            strength=written.sigmoid().float(),
        ),
        state.memory, block)
    del mixed, query, key, value
    normed = scaled_norm(answers.to(kind), take("linear_attn.norm.weight").to(small), sizes.eps).flatten(1)
    del answers
    gate = functional.linear(rows, take("linear_attn.in_proj_z.weight"))
    opened = (normed * functional.silu(gate.float())).to(kind)
    return functional.linear(opened, take("linear_attn.out_proj.weight")), LinearState(before, memory)


def full_attention(
    rows: torch.Tensor, turns: Turns, state: FullState, take: Take, sizes: TextSizes, *, at_once: int, joined: bool
) -> tuple[torch.Tensor, FullState]:
    """Attention of each row to itself and all rows before it, with grouped queries and a gate.

    ``joined`` takes torch's joined kernel. Without it the scores are written
    out, ``at_once`` rows at a time; that is the plain twin.
    """
    count, width = rows.shape[0], sizes.head_width
    both = functional.linear(rows, take("self_attn.q_proj.weight")).view(count, sizes.query_heads, 2 * width)
    query, gate = both.chunk(2, dim=-1)
    cos, sin = (part[:, None] for part in turns)  # the same for every head
    query = rotate_halves(rms_norm(query, take("self_attn.q_norm.weight"), sizes.eps), cos, sin)
    key = functional.linear(rows, take("self_attn.k_proj.weight")).view(count, sizes.key_heads, width)
    key = rotate_halves(rms_norm(key, take("self_attn.k_norm.weight"), sizes.eps), cos, sin)
    value = functional.linear(rows, take("self_attn.v_proj.weight")).view(count, sizes.key_heads, width)
    old = state.keys.shape[0]
    state = FullState(torch.cat([state.keys, key]), torch.cat([state.values, value]))
    mixed = _look_back_joined(query, *state) if joined else torch.cat([
        _look_back(query[start:end], state.keys[: old + end], state.values[: old + end], old + start)
        for start, end in spans(count, at_once)])
    opened = (mixed * gate.sigmoid()).flatten(1)
    return functional.linear(opened, take("self_attn.o_proj.weight")), state


def _look_back(query: torch.Tensor, keys: torch.Tensor, values: torch.Tensor, first: int) -> torch.Tensor:
    """Let query rows, the first of them row ``first`` of the prompt, look at the rows up to their own."""
    count, heads, width = query.shape
    groups = keys.shape[1]
    # [key heads, queries that share them, width]
    asked = query.transpose(0, 1).reshape(groups, heads // groups * count, width)
    own = torch.arange(first, first + count, device=query.device).repeat(heads // groups)
    later = torch.arange(keys.shape[0], device=query.device) > own[:, None]
    answers = written_attention(asked, keys.transpose(0, 1), values.transpose(0, 1), later)
    return answers.view(heads, count, width).transpose(0, 1)


def _look_back_joined(query: torch.Tensor, keys: torch.Tensor, values: torch.Tensor) -> torch.Tensor:
    """The same for the last rows of the prompt, by torch's kernel. It builds no table of scores."""
    count, heads, _ = query.shape
    old, shared = keys.shape[0] - count, heads // keys.shape[1]
    key, value = (part.transpose(0, 1).repeat_interleave(shared, dim=0)[None] for part in (keys, values))
    allowed = torch.ones(count, old + count, dtype=torch.bool, device=query.device).tril(old) if old else None
    return functional.scaled_dot_product_attention(
        query.transpose(0, 1)[None], key, value, attn_mask=allowed, is_causal=allowed is None)[0].transpose(0, 1)
