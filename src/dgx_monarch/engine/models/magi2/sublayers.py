"""What every sublayer needs, the walk over the streams, and the attention sublayer. Chapters 7, 8 and 11.

A sublayer gets its row read and normed already, and returns its answer. The walk
between two sublayers belongs to ``Maths``: it writes an answer into the streams
and reads the next row.
"""
from __future__ import annotations

from typing import NamedTuple

import torch

from ...loop.contract import BankSource, RowWork
from ...maths.contract import Maths, Row, StreamRecipe, TurnRule, Wanted
from .choices import Choices
from .sheet import Magi2Sheet
from .tensors import layer_name

STATE = torch.bfloat16  # the type of the state and of everything that S-TYPE-1 rounds
ATTENTION, FEED_FORWARD = ("mhc_attn", "attention"), ("mhc_mlp", "mlp")  # a sublayer's streams, and its own tensors


class Pass(NamedTuple):
    """What every sublayer of one forward pass needs."""

    sheet: Magi2Sheet
    choices: Choices
    weights: BankSource
    work: RowWork
    maths: Maths
    classes: torch.Tensor
    angles: torch.Tensor

    def weight(self, layer: int, name: str) -> torch.Tensor:
        """Return a tensor of a layer. It is good until the next layer begins."""
        return self.weights[layer_name(layer, name)]

    def linear(self, layer: int, name: str, rows: torch.Tensor) -> torch.Tensor:
        """Multiply my rows by a stored matrix, each row by the one of its class, S-LIN-1."""
        return self.maths.linear(rows, self.weight(layer, name), self.classes)

    def wanted(self, layer: int, sublayer: tuple[str, str]) -> Wanted:
        """Return what a sublayer brings to the walk in front of it: S-HC-1, and its norm, S-NORM-3."""
        streams, own = sublayer
        return Wanted(self.weight(layer, f"{streams}.proj.weight"), self.weight(layer, f"{streams}.bias"),
                      self.weight(layer, f"{own}.pre_norm.weight"))


def stream_recipe(sheet: Magi2Sheet, choices: Choices) -> StreamRecipe:
    """Return the sizes and rules of the walk over the streams, S-HC-1 to S-HC-6."""
    sizes = {"read": sheet.streams, "write": sheet.streams, "mix": sheet.streams**2}
    starts, end = {}, 0
    for name in choices.coefficient_order.split():
        starts[name] = end
        end += sizes[name]
    return StreamRecipe(
        streams=sheet.streams, width=sheet.width, read_at=starts["read"], write_at=starts["write"],
        mix_at=starts["mix"], write_gain=sheet.write_gain, factor=1.0, small=choices.norm_small,
        rounded=choices.coefficient_type == "BF16", turned=choices.mixing_direction == "column is output",
        mixing=choices.mixing_form, rounds=sheet.mixing_rounds, round_small=choices.mixing_small,
        rows_first=choices.mixing_first == "rows")


def needs_source(choices: Choices) -> bool:
    """Whether a sublayer reads its row as it was before the norm, O23."""
    return choices.gate_input == "before the norm"


def attention(here: Pass, layer: int, row: Row) -> torch.Tensor:
    """Let my rows look at all rows of the clip, S-ATT-1 to S-ATT-10.

    Keys and values travel in one exchange, while the queries and the gates are made.
    """
    sheet, maths = here.sheet, here.maths
    fused = here.linear(layer, "attention.linear_qkv.weight", row.normed).to(STATE)
    queries, keys, values = fused.split([sheet.query_width, sheet.key_width, sheet.key_width], dim=1)  # S-ATT-2
    keys = _turned(here, layer, "attention.k_norm.weight", keys)
    travelling = here.work.all_rows(torch.cat([keys, values.unflatten(1, (sheet.key_heads, sheet.head_width))], dim=1))
    queries = _turned(here, layer, "attention.q_norm.weight", queries)
    gates = here.linear(layer, "attention.linear_g.weight", row.normed if row.source is None else row.source)
    # A gate reads the whole row, so this small table shows every number in the state that is not finite. It may also
    # have been lost since: in the crossing to this layer, or in the gates themselves.
    before = f"layer {layer - 1}" if layer else "the input rows"
    here.work.need_finite(f"{before} or on the way into layer {layer}", gates)
    all_keys, all_values = travelling.wait().split(sheet.key_heads, dim=1)
    seen = maths.attend(queries, all_keys, all_values, here.weight(layer, "attention.sinks"), gates)
    return here.linear(layer, "attention.linear_proj.weight", seen.to(STATE).flatten(1)).to(STATE)


def _turned(here: Pass, layer: int, name: str, rows: torch.Tensor) -> torch.Tensor:
    """Cut queries or keys into heads, normalize each head and turn it by its row's position, S-ATT-3 and S-ATT-4.

    Angle n turns channel n with the one that lies a whole set of angles behind it, S-ROPE-4.
    """
    pairs = here.sheet.turned_pairs
    return here.maths.turned(
        rows.unflatten(1, (-1, here.sheet.head_width)), here.weight(layer, name), here.classes, here.choices.norm_small,
        here.angles, TurnRule(pairs, pairs)).to(STATE)
