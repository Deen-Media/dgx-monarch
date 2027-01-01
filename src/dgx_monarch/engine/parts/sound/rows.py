"""The transformer layers in front of the sound decoder: every latent looks at all others, in FP32."""
from __future__ import annotations

import torch
from torch.nn import functional

from ...ops import half_speeds, rotate_halves, unit_deviation, written_attention
from ..weights import NamedTensors
from .sizes import SoundSizes


def norm(rows: torch.Tensor, gain: torch.Tensor, eps: float) -> torch.Tensor:
    """Take the mean of each row away, divide by its deviation, multiply by the gain."""
    return unit_deviation(rows, eps) * gain


def attend(rows: torch.Tensor, joined: torch.Tensor, out: torch.Tensor, speeds: torch.Tensor) -> torch.Tensor:
    """Let all rows of [clips, rows, size] look at all rows. ``joined`` gives queries, keys and values in one product."""
    clips, count, size = rows.shape
    head = 2 * speeds.shape[0]
    split = functional.linear(rows, joined).view(clips, count, 3, size // head, head).permute(2, 0, 3, 1, 4)
    queries, keys, values = split.unbind(0)
    angles = torch.arange(count, device=rows.device, dtype=torch.float32)[:, None] * speeds
    cos, sin = angles.cos(), angles.sin()
    answers = written_attention(rotate_halves(queries, cos, sin), rotate_halves(keys, cos, sin), values, None)
    return functional.linear(answers.transpose(1, 2).reshape(clips, count, size), out)


def feed(
    rows: torch.Tensor, wide: torch.Tensor, wide_bias: torch.Tensor, back: torch.Tensor, back_bias: torch.Tensor
) -> torch.Tensor:
    """The gated feed-forward: first half times SiLU of the second half, then back to the row's size."""
    value, gate = functional.linear(rows, wide, wide_bias).chunk(2, dim=-1)
    return functional.linear(value * functional.silu(gate), back, back_bias)


def run_layer(rows: torch.Tensor, name: str, weights: NamedTensors, sizes: SoundSizes) -> torch.Tensor:
    """One layer: add the attention of the normed rows, then the feed-forward of the normed rows."""
    def fetch(part: str) -> torch.Tensor:
        return weights[f"{name}.{part}"].to(device=rows.device, dtype=torch.float32)

    speeds = half_speeds(sizes.head // 2, sizes.turn_base, rows.device)
    normed = norm(rows, fetch("pre_norm.gamma"), sizes.norm_eps)
    rows = rows + attend(normed, fetch("self_attn.to_qkv.weight"), fetch("self_attn.to_out.weight"), speeds)
    normed = norm(rows, fetch("ff_norm.gamma"), sizes.norm_eps)
    return rows + feed(normed, fetch("ff.ff.0.proj.weight"), fetch("ff.ff.0.proj.bias"),
                       fetch("ff.ff.2.weight"), fetch("ff.ff.2.bias"))


def run_layers(rows: torch.Tensor, weights: NamedTensors, sizes: SoundSizes) -> torch.Tensor:
    """All layers over [clips, rows, size]. Never in pieces: each row depends on every other one."""
    for at in range(sizes.depth):
        rows = run_layer(rows, f"transformers.layers.{at}", weights, sizes)
    return rows
