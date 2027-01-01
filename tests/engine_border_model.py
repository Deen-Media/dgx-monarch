"""A model of two sequences behind one another: one layer of the small MAGI-2, where rows look only at their own sequence."""
from __future__ import annotations

from typing import Any

import torch

from dgx_monarch.engine.maths.plain import plain_maths
from dgx_monarch.engine.models.magi2 import sublayers
from dgx_monarch.engine.models.magi2.choices import FIRST
from dgx_monarch.engine.models.magi2.feed_forward import expert_layer
from dgx_monarch.engine.models.magi2.small import SMALL, RandomWeights
from engine_rank_helpers import seeded

ROWS, BORDER = 420, 150  # the second sequence holds 270 rows, and neither is made of whole blocks
LAYER = 1


class TwoSequences:
    """Implements ``StepModel``. With ``part`` it is one of the two sequences as a clip of its own."""

    steps, heads, piece_heads = 2, SMALL.expert_heads, SMALL.piece_heads

    def __init__(self, part: slice | None = None) -> None:
        mine = part or slice(0, ROWS)
        self.rows = mine.stop - mine.start
        self.borders = () if part else (BORDER,)
        self.key = f"two sequences, rows {mine.start} to {mine.stop}"
        self._state = seeded(1, ROWS, SMALL.state_width)[mine]
        self._classes = (torch.arange(ROWS) * 7 % 3)[mine]
        self._angles = seeded(2, ROWS, SMALL.turned_pairs)[mine]
        self._weights: Any = RandomWeights(SMALL, 1)

    def first_latent(self) -> dict[str, torch.Tensor]:
        return {"state": self._state}

    def predict(self, work: Any, latent: dict[str, torch.Tensor], step: int) -> torch.Tensor:
        work.next_layer()
        classes = work.mine(self._classes)
        maths = plain_maths(work.sizes(SMALL.experts, SMALL.expert_width, SMALL.expert_hidden))
        here = sublayers.Pass(SMALL, FIRST, self._weights, work, maths, classes, work.mine(self._angles))
        state = work.mine(latent["state"]).to(torch.bfloat16)
        walk = maths.walk(sublayers.stream_recipe(SMALL, FIRST), state, classes, False)
        row = walk.start(here.wanted(LAYER, sublayers.ATTENTION))
        row = walk.cross(sublayers.attention(here, LAYER, row), here.wanted(LAYER, sublayers.FEED_FORWARD))
        return walk.finish(expert_layer(here, LAYER, row)).float()

    def advance(self, latent: dict[str, torch.Tensor], prediction: torch.Tensor, step: int) -> dict[str, torch.Tensor]:
        return {"state": latent["state"] - 0.5 * prediction}
