"""The small MAGI-2 network with the write after one sublayer and the read before the next joined into one pass."""
from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch

from dgx_monarch.engine.kernels.streams_plain import Crossed, StreamRecipe, Wanted, Written, coefficients_plain
from dgx_monarch.engine.link import NoLink
from dgx_monarch.engine.loop import Work
from dgx_monarch.engine.models.magi2 import Magi2Sheet, network, sublayers
from dgx_monarch.engine.models.magi2.choices import Choices
from dgx_monarch.engine.models.magi2.feed_forward import dense, expert_layer
from dgx_monarch.engine.models.magi2.small import SMALL, RandomWeights
from engine_magi2_helpers import Clip

Crossing = Callable[[StreamRecipe, torch.Tensor, torch.Tensor, Written | None, Wanted | None], Crossed]


def recipe_of(choices: Choices, sheet: Magi2Sheet = SMALL) -> StreamRecipe:
    """The recipe of a network of this model, the small one if no other is named."""
    sizes = {"read": sheet.streams, "write": sheet.streams, "mix": sheet.streams**2}
    places, at = {}, 0
    for name in choices.coefficient_order.split():
        places[f"{name}_at"] = at
        at += sizes[name]
    factor = 1.0 if choices.projection_factor == "inside the matrix" else sheet.state_width**-0.5
    return StreamRecipe(streams=sheet.streams, width=sheet.width, **places, write_gain=sheet.write_gain,
                        factor=factor, small=choices.norm_small, rounded=choices.coefficient_type == "BF16",
                        turned=choices.mixing_direction == "column is output", mixing=choices.mixing_form,
                        rounds=sheet.mixing_rounds, round_small=choices.mixing_small,
                        rows_first=choices.mixing_first == "rows")


class Handed:
    """A ``Pass`` whose sublayers find their input already normed."""

    def __init__(self, here: sublayers.Pass, normed: torch.Tensor) -> None:
        self._here, self._normed = here, normed
        self.used = 0

    def __getattr__(self, name: str) -> Any:
        return getattr(self._here, name)

    def norm(self, layer: int, name: str, rows: torch.Tensor, stored: str) -> torch.Tensor:
        if not name.endswith("pre_norm.weight"):
            return self._here.norm(layer, name, rows, stored)
        self.used += 1
        return self._normed


def wanted_of(here: sublayers.Pass, layer: int, part: str) -> Wanted:
    """What the sublayer ``part`` of ``layer`` brings to the pass before it."""
    matrices, _ = here.blocks(layer, f"{part}.proj.weight")
    norm, stored = ("attention", here.choices.attention_norm) if part == "mhc_attn" else ("mlp", here.choices.mlp_norm)
    scales, _ = here.blocks(layer, f"{norm}.pre_norm.weight")
    bias = here.weights[sublayers.layer_name(layer, f"{part}.bias")]
    return Wanted(matrices, bias, scales + 1.0 if stored == "one plus stored" else scales)


def run_joined(clip: Clip, choices: Choices, crossing: Crossing) -> torch.Tensor:
    """The forward pass as one chain of passes: 2 x layers + 1 of them, the first and the last one a half."""
    weights, recipe = RandomWeights(SMALL, 1), recipe_of(choices)
    work = Work(NoLink(), (len(clip.features),), (SMALL.expert_heads,), SMALL.piece_heads, lambda: False)
    with torch.inference_mode():
        state = network.first_state(SMALL, weights, clip.rows, clip.features, clip.text, clip.times, choices)
        here = sublayers.Pass(SMALL, choices, weights, work, clip.rows.classes,
                              network.turning_angles(SMALL, clip.rows.places, choices))
        written = None
        for layer in range(SMALL.layers):
            work.next_layer()
            feed_forward = dense if SMALL.is_dense(layer) else expert_layer
            for part, sublayer in (("mhc_attn", sublayers.attention), ("mhc_mlp", feed_forward)):
                found = crossing(recipe, state, here.classes, written, wanted_of(here, layer, part))
                state = found.state
                mix, gains = coefficients_plain(recipe, found.numbers)
                handed = Handed(here, found.normed)
                written = Written(sublayer(handed, layer, found.source), mix, gains)
                assert handed.used == 1
        state = crossing(recipe, state, here.classes, written, None).state
        return network.velocity(SMALL, weights, clip.rows, state, choices)
