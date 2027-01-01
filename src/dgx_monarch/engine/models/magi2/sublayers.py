"""Hyper-connections around a sublayer, and the attention sublayer. Chapters 7, 8 and 11 of the specification."""
from __future__ import annotations

from collections.abc import Callable
from functools import cache
from typing import NamedTuple

import torch

from ... import ops
from ...loop.contract import FusedWeightSource, RowWork
from .choices import Choices
from .sheet import AXES, Magi2Sheet
from .tensors import TensorFacts, layer_name, tensor_table

STATE = torch.bfloat16  # the type of the state and of everything that S-TYPE-1 rounds


class Pass(NamedTuple):
    """What every sublayer of one forward pass needs."""

    sheet: Magi2Sheet
    choices: Choices
    weights: FusedWeightSource
    work: RowWork
    classes: torch.Tensor
    angles: torch.Tensor

    def blocks(self, layer: int, name: str) -> tuple[torch.Tensor, torch.Tensor]:
        """Return a tensor as [class blocks, ...] and the block of each of my rows, S-NORM-3 and S-LIN-1.

        A tensor that the classes share has one block, and every row uses it.
        """
        weight = self.weights[layer_name(layer, name)]
        count = _table(self.sheet)[layer_name(layer, name)].blocks
        return weight.unflatten(0, (count, -1)), self.classes if count > 1 else torch.zeros_like(self.classes)

    def linear(self, layer: int, name: str, rows: torch.Tensor) -> torch.Tensor:
        """Multiply my rows by a stored matrix, in FP32."""
        return ops.linear_by_class(rows, *self.blocks(layer, name))

    def norm(self, layer: int, name: str, rows: torch.Tensor, stored: str) -> torch.Tensor:
        """Apply a stored norm in FP32, S-NORM-1. ``stored`` says what the weight holds, S-NORM-2."""
        weight, classes = self.blocks(layer, name)
        scales = weight.float() + 1.0 if stored == "one plus stored" else weight
        return ops.rms_norm_by_class(rows, scales, classes, self.choices.norm_small)


Sublayer = Callable[[Pass, int, torch.Tensor], torch.Tensor]


def connect(here: Pass, layer: int, part: str, state: torch.Tensor, sublayer: Sublayer) -> torch.Tensor:
    """Read one row from the streams, run the sublayer, and write its answer into all streams. Chapter 11."""
    sheet, choices = here.sheet, here.choices
    weight, classes = here.blocks(layer, f"{part}.proj.weight")
    factor = 1.0 if choices.projection_factor == "inside the matrix" else sheet.state_width**-0.5
    numbers = ops.rms_linear_by_class(
        state, weight, classes, here.weights[layer_name(layer, f"{part}.bias")], factor, choices.norm_small)
    read, write, mix = split_coefficients(sheet, choices, numbers)
    if choices.coefficient_type == "BF16":
        read, write, mix = read.to(torch.bfloat16), write.to(torch.bfloat16), mix.to(torch.bfloat16)
    streams = to_streams(sheet, choices, state)
    answer = sublayer(here, layer, ops.read_streams_by_row(streams, read, STATE))
    return from_streams(choices, ops.write_streams_by_row(streams, answer, mix, write, STATE))


def split_coefficients(
    sheet: Magi2Sheet, choices: Choices, numbers: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return read weights, write weights and the mixing table [rows, out, in], S-HC-2 and S-HC-4."""
    count = sheet.streams
    sizes = {"read": count, "write": count, "mix": count * count}
    order = choices.coefficient_order.split()
    parts = dict(zip(order, numbers.split([sizes[name] for name in order], dim=1), strict=True))
    mix = mixing_table(sheet, choices, parts["mix"].unflatten(1, (count, count)))
    if choices.mixing_direction == "column is output":
        mix = mix.transpose(1, 2)
    return ops.logistic(parts["read"], 1.0), ops.logistic(parts["write"], sheet.write_gain), mix


def mixing_table(sheet: Magi2Sheet, choices: Choices, raw: torch.Tensor) -> torch.Tensor:
    """Turn each row's raw table [rows, n, n] into shares, S-HC-4 and O60."""
    rounds = sheet.mixing_rounds, choices.mixing_small, choices.mixing_first == "rows"
    if choices.mixing_form == "rounds":
        return ops.balanced(raw, *rounds)
    shares = ops.row_shares(raw)
    return shares if choices.mixing_form == "softmax" else ops.evened(shares, *rounds)


def to_streams(sheet: Magi2Sheet, choices: Choices, state: torch.Tensor) -> torch.Tensor:
    """View the stored row as [rows, streams, width], S-HC-0."""
    if choices.stream_layout == "stream after stream":
        return state.unflatten(1, (sheet.streams, sheet.width))
    return state.unflatten(1, (sheet.width, sheet.streams)).transpose(1, 2)


def from_streams(choices: Choices, streams: torch.Tensor) -> torch.Tensor:
    """Put the streams back into the stored order of channels."""
    return (streams if choices.stream_layout == "stream after stream" else streams.transpose(1, 2)).flatten(1)


def attention(here: Pass, layer: int, rows: torch.Tensor) -> torch.Tensor:
    """Let my rows look at all rows of the clip, S-ATT-1 to S-ATT-10."""
    sheet, choices = here.sheet, here.choices
    normed = here.norm(layer, "attention.pre_norm.weight", rows, choices.attention_norm).to(STATE)
    fused = here.linear(layer, "attention.linear_qkv.weight", normed).to(STATE)
    queries, keys, values = fused.split([sheet.query_width, sheet.key_width, sheet.key_width], dim=1)
    if choices.fused_order == "values first":
        keys, values = values, keys
    queries = _turned(here, layer, "attention.q_norm.weight", queries, choices.query_norm)
    keys = _turned(here, layer, "attention.k_norm.weight", keys, choices.key_norm)
    sinks, key_heads = here.weights[layer_name(layer, "attention.sinks")], key_head_of_each_query(sheet, choices)

    def look(mine: torch.Tensor, all_keys: torch.Tensor, all_values: torch.Tensor) -> torch.Tensor:
        return ops.scored_sink_attention(mine, all_keys, all_values, sinks, key_heads)

    seen = here.work.look_at_all(queries, keys, values.unflatten(1, (sheet.key_heads, sheet.head_width)), look)
    gates = here.linear(layer, "attention.linear_g.weight", normed if choices.gate_input == "after the norm" else rows)
    joined = ops.gate_heads(seen, gates).to(STATE).flatten(1)
    return here.linear(layer, "attention.linear_proj.weight", joined).to(STATE)


def _turned(here: Pass, layer: int, name: str, rows: torch.Tensor, stored: str) -> torch.Tensor:
    """Cut queries or keys into heads, normalize each head and turn it by its row's position, S-ATT-3 and S-ATT-4."""
    heads = here.norm(layer, name, rows.unflatten(1, (-1, here.sheet.head_width)), stored)
    first, second = channel_pairs(here.sheet, here.choices)
    return ops.rotate_pairs(heads, here.angles, first, second).to(STATE)


def channel_pairs(sheet: Magi2Sheet, choices: Choices) -> tuple[list[int], list[int]]:
    """Return the two channels that each angle turns, S-ROPE-4."""
    pairs = range(sheet.turned_pairs)
    if choices.pairing == "two halves":
        return list(pairs), [pair + sheet.turned_pairs for pair in pairs]
    if choices.pairing == "neighbours":
        return [2 * pair for pair in pairs], [2 * pair + 1 for pair in pairs]
    bands = sheet.turned_pairs // (len(AXES) if choices.axes == "four" else len(AXES) - 1)
    first = [pair // bands * 2 * bands + pair % bands for pair in pairs]
    return first, [channel + bands for channel in first]


def key_head_of_each_query(sheet: Magi2Sheet, choices: Choices) -> list[int]:
    """Return the key and value head that each query head reads, S-ATT-5."""
    group = sheet.query_heads // sheet.key_heads
    if choices.query_groups == "neighbours":
        return [head // group for head in range(sheet.query_heads)]
    return [head % sheet.key_heads for head in range(sheet.query_heads)]


@cache
def _table(sheet: Magi2Sheet) -> dict[str, TensorFacts]:
    """The sheet's tensor table, made once."""
    return tensor_table(sheet)
