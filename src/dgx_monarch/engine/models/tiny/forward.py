"""Tiny's forward pass, written once, for my rows only."""
from __future__ import annotations

from functools import partial

import torch

from ... import ops
from ...loop.contract import RowWork, WeightSource
from .sheet import DENSE, TinyConfig

PICTURE, SOUND, TEXT = range(3)


def forward(
    sheet: TinyConfig,
    weights: WeightSource,
    work: RowWork,
    features: torch.Tensor,
    words: torch.Tensor,
    kinds: torch.Tensor,
    places: torch.Tensor,
    level: float,
) -> torch.Tensor:
    """Return the velocity of my rows, [my rows, widest channel count].

    Inputs are my rows: ``features`` holds the channels of picture and sound
    rows, ``words`` the byte of text rows, ``kinds`` the kind of each row and
    ``places`` its position. Channels that a kind does not have are 0.
    """
    angles = ops.rotary_angles(places, [ops.RotaryAxis(*axis) for axis in sheet.axes])
    rows = _embed(sheet, weights, features, words, kinds) + _time_row(sheet, weights, level)
    state = rows[:, None].repeat(1, sheet.streams, 1)
    for index, kind in enumerate(sheet.layers):
        work.next_layer()
        for part in ("attention", kind):
            name = f"layer{index}.{part}"
            rows = ops.rms_norm(ops.read_streams(state, weights[f"{name}.read"]), weights[f"{name}.norm"], sheet.eps)
            if part == "attention":
                answer = _attention(sheet, weights, work, name, rows, angles)
            elif part == DENSE:
                gate, up, down = (weights[f"{name}.{matrix}"] for matrix in ("gate", "up", "down"))
                answer = ops.gated_dense(rows, gate, up, down, sheet.limit)
            else:
                answer = _experts(sheet, weights, work, index, rows)
            state = ops.write_streams(state, answer, weights[f"{name}.mix"], weights[f"{name}.write"])
    rows = ops.rms_norm(ops.read_streams(state, weights["out.streams"]), weights["out.norm"], sheet.eps)
    return _velocity(weights, rows, kinds, features.shape[1])


def _attention(
    sheet: TinyConfig, weights: WeightSource, work: RowWork, name: str, rows: torch.Tensor, angles: torch.Tensor
) -> torch.Tensor:
    """The attention part: products, positions on queries and keys, attention, product."""
    queries = ops.linear(rows, weights[f"{name}.query"]).unflatten(1, (sheet.query_heads, sheet.head_width))
    keys = ops.linear(rows, weights[f"{name}.key"]).unflatten(1, (sheet.key_heads, sheet.head_width))
    values = ops.linear(rows, weights[f"{name}.value"]).unflatten(1, (sheet.key_heads, sheet.head_width))
    seen = work.attention(
        ops.rotate(queries, angles),
        ops.rotate(keys, angles),
        values,
        weights[f"{name}.sink_key"],
        weights[f"{name}.sink_value"],
    )
    return ops.linear(seen.flatten(1), weights[f"{name}.out"])


def _experts(sheet: TinyConfig, weights: WeightSource, work: RowWork, index: int, rows: torch.Tensor) -> torch.Tensor:
    """The expert part: each head carries its own share of the width."""
    split = rows.unflatten(1, (sheet.expert_heads, sheet.expert_width))
    return work.experts(split, partial(weights.expert_head, index), sheet.chosen, sheet.limit).flatten(1)


def _embed(
    sheet: TinyConfig, weights: WeightSource, features: torch.Tensor, words: torch.Tensor, kinds: torch.Tensor
) -> torch.Tensor:
    """Bring picture, sound and text rows to the model's width, each with its own weights."""
    picture = ops.linear(features[:, : sheet.picture_channels], weights["in.picture"])
    sound = ops.linear(features[:, : sheet.sound_channels], weights["in.sound"])
    text = weights["in.text"].float()[words]
    return _by_kind(kinds, picture, sound, text)


def _time_row(sheet: TinyConfig, weights: WeightSource, level: float) -> torch.Tensor:
    """Turn the noise level into one row that every row adds."""
    pairs = sheet.width // 2
    turns = torch.tensor([level * 1000.0 * 10000.0 ** (-pair / pairs) for pair in range(pairs)], dtype=torch.float64)
    waves = torch.cat([torch.cos(turns), torch.sin(turns)]).float()
    return ops.linear(waves[None], weights["in.time"])


def _velocity(weights: WeightSource, rows: torch.Tensor, kinds: torch.Tensor, channels: int) -> torch.Tensor:
    """Turn the last rows into picture and sound velocities; text rows have none."""
    picture, sound = (
        torch.nn.functional.pad(product, (0, channels - product.shape[1]))
        for product in (ops.linear(rows, weights["out.picture"]), ops.linear(rows, weights["out.sound"]))
    )
    return _by_kind(kinds, picture, sound, torch.zeros_like(picture))


def _by_kind(
    kinds: torch.Tensor, picture: torch.Tensor, sound: torch.Tensor, text: torch.Tensor
) -> torch.Tensor:
    """Choose each row from the tensor of its kind."""
    return torch.where(kinds[:, None] == PICTURE, picture, torch.where(kinds[:, None] == SOUND, sound, text))
