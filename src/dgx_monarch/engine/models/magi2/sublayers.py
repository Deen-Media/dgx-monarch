"""Hyper-connections around a sublayer, and the attention sublayer. Chapters 7, 8 and 11 of the specification."""
from __future__ import annotations

from collections.abc import Callable
from functools import cache
from typing import NamedTuple

import torch

from ... import ops
from ...loop.contract import FusedWeightSource, RowWork
from .choices import Choices
from .sheet import Magi2Sheet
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

    def norm(self, layer: int, name: str, rows: torch.Tensor) -> torch.Tensor:
        """Apply a stored norm in FP32, S-NORM-1. The weight is the scale itself, S-NORM-2."""
        return ops.rms_norm_by_class(rows, *self.blocks(layer, name), self.choices.norm_small)


Sublayer = Callable[[Pass, int, torch.Tensor], torch.Tensor]


def connect(here: Pass, layer: int, part: str, state: torch.Tensor, sublayer: Sublayer) -> torch.Tensor:
    """Read one row from the streams, run the sublayer, and write its answer into all streams. Chapter 11."""
    sheet, choices = here.sheet, here.choices
    weight, classes = here.blocks(layer, f"{part}.proj.weight")
    numbers = ops.rms_linear_by_class(
        state, weight, classes, here.weights[layer_name(layer, f"{part}.bias")], choices.norm_small)
    read, write, mix = split_coefficients(sheet, choices, numbers)
    if choices.coefficient_type == "BF16":
        read, write, mix = read.to(torch.bfloat16), write.to(torch.bfloat16), mix.to(torch.bfloat16)
    streams = state.unflatten(1, (sheet.streams, sheet.width))  # stream after stream, S-HC-0
    answer = sublayer(here, layer, ops.read_streams_by_row(streams, read, STATE))
    return ops.write_streams_by_row(streams, answer, mix, write, STATE).flatten(1)


def split_coefficients(
    sheet: Magi2Sheet, choices: Choices, numbers: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return read weights, write weights and the mixing table [rows, out, in], S-HC-2 and S-HC-4."""
    count = sheet.streams
    sizes = {"read": count, "write": count, "mix": count * count}
    order = choices.coefficient_order.split()
    parts = dict(zip(order, numbers.split([sizes[name] for name in order], dim=1), strict=True))
    table = parts["mix"].unflatten(1, (count, count))
    if choices.mixing_form == "softmax over n":
        mix = ops.row_shares(table)
    else:
        if choices.mixing_form == "softmax then 20 rounds":  # the rows once before the rounds, which keep a trace of it
            table = ops.row_logs(table)
        mix = ops.balanced(table, sheet.mixing_rounds, choices.mixing_small, choices.mixing_first == "rows")
    if choices.mixing_direction == "column is output":
        mix = mix.transpose(1, 2)
    return ops.logistic(parts["read"], 1.0), ops.logistic(parts["write"], sheet.write_gain), mix


def attention(here: Pass, layer: int, rows: torch.Tensor) -> torch.Tensor:
    """Let my rows look at all rows of the clip, S-ATT-1 to S-ATT-10."""
    sheet = here.sheet
    normed = here.norm(layer, "attention.pre_norm.weight", rows).to(STATE)
    fused = here.linear(layer, "attention.linear_qkv.weight", normed).to(STATE)
    queries, keys, values = fused.split([sheet.query_width, sheet.key_width, sheet.key_width], dim=1)  # S-ATT-2
    queries = _turned(here, layer, "attention.q_norm.weight", queries)
    keys = _turned(here, layer, "attention.k_norm.weight", keys)
    sinks = here.weights[layer_name(layer, "attention.sinks")]

    def look(mine: torch.Tensor, all_keys: torch.Tensor, all_values: torch.Tensor) -> torch.Tensor:
        return ops.scored_sink_attention(mine, all_keys, all_values, sinks)

    seen = here.work.look_at_all(queries, keys, values.unflatten(1, (sheet.key_heads, sheet.head_width)), look)
    gates = here.linear(layer, "attention.linear_g.weight", normed if here.choices.gate_input == "after the norm" else rows)
    joined = ops.gate_heads(seen, gates).to(STATE).flatten(1)
    return here.linear(layer, "attention.linear_proj.weight", joined).to(STATE)


def _turned(here: Pass, layer: int, name: str, rows: torch.Tensor) -> torch.Tensor:
    """Cut queries or keys into heads, normalize each head and turn it by its row's position, S-ATT-3 and S-ATT-4.

    Angle n turns channel n with the one that lies a whole set of angles behind it, S-ROPE-4.
    """
    heads, pairs = here.norm(layer, name, rows.unflatten(1, (-1, here.sheet.head_width))), here.sheet.turned_pairs
    return ops.rotate_pairs(heads, here.angles, range(pairs), range(pairs, 2 * pairs)).to(STATE)


@cache
def _table(sheet: Magi2Sheet) -> dict[str, TensorFacts]:
    """The sheet's tensor table, made once."""
    return tensor_table(sheet)
