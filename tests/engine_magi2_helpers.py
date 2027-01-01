"""A small MAGI-2 clip with random inputs, and ways to run the forward pass on it."""
from __future__ import annotations

from collections.abc import Callable
from typing import Any, NamedTuple

import torch

from dgx_monarch.engine.link import NoLink
from dgx_monarch.engine.loop import FusedExpertHead, Work
from dgx_monarch.engine.models.magi2 import feed_forward, forward, network, sublayers
from dgx_monarch.engine.models.magi2.choices import FIRST, Choices
from dgx_monarch.engine.models.magi2.positions import ClipShape, Reference
from dgx_monarch.engine.models.magi2.rows import PICTURE, SOUND, ClipRows, latent_rows, lay_out
from dgx_monarch.engine.models.magi2.small import SMALL, RandomWeights
from dgx_monarch.engine.models.magi2.tensors import tensor_table
from engine_rank_helpers import seeded

# Three slices at 25 frames per second: 9 decoded and 10 written frames. 641 rows fill five blocks and start a sixth.
LONG = ClipShape(3, 12, 14, sound=90, text=47, frames_per_second=25.0, seconds=0.4, written_frames=10)
# Everything that a rule speaks of: a locked slice, and a reference of every kind.
RICH = ClipShape(3, 3, 5, sound=18, text=9, frames_per_second=25.0, seconds=0.4, written_frames=10, locked_first=True)
REFERENCES = (
    Reference("picture", 1, 2, 4), Reference("video", 2, 4, 2, sound=5), Reference("sound", sound=6),
    Reference("picture", 1, 3, 3),
)
TABLE = tensor_table(SMALL)
LEVELS = (0.8077, 0.6429)  # picture and sound at grid point 10, S-SAMP-3


class Clip(NamedTuple):
    """What a forward pass gets, for all rows."""

    rows: ClipRows
    features: torch.Tensor
    text: torch.Tensor
    times: torch.Tensor


def make_clip(shape: ClipShape, references: tuple[Reference, ...] = (), choices: Choices = FIRST) -> Clip:
    """Return the rows of ``shape`` with random latents and text features, the same in every process."""
    rows = lay_out(SMALL, shape, references, choices)
    picture = seeded(1, int((rows.kinds == PICTURE).sum()), SMALL.picture_channels)
    sound = seeded(2, int((rows.kinds == SOUND).sum()), SMALL.sound_channels)
    text = seeded(3, shape.text, SMALL.text_channels)
    return Clip(rows, latent_rows(SMALL, rows, picture, sound), text, rows.times(*LEVELS))


def run_on(work: Any, clip: Clip, weights: Any, choices: Choices = FIRST) -> torch.Tensor:
    """Run the forward pass for the rows that belong to ``work``."""
    with torch.inference_mode():
        return forward(SMALL, weights, work, clip.rows.mine(work), work.mine(clip.features), clip.text,
                       work.mine(clip.times), choices)


def run(clip: Clip, choices: Choices = FIRST, weights: Any = None) -> torch.Tensor:
    """Run the forward pass in one process, with the number types of the real one."""
    work = Work(NoLink(), (len(clip.features),), (SMALL.expert_heads,), SMALL.piece_heads, lambda: False)
    return run_on(work, clip, weights or RandomWeights(SMALL, 1), choices)


class WholeWork:
    """One process that rounds nothing on the way, for comparisons finer than BF16."""

    def mine(self, whole: torch.Tensor) -> torch.Tensor:
        return whole

    def next_layer(self) -> None:
        pass

    def look_at_all(self, queries: torch.Tensor, keys: torch.Tensor, values: torch.Tensor, look: Callable) -> torch.Tensor:
        return look(queries, keys, values)

    def expert_pieces(self, rows: torch.Tensor, piece: Callable) -> torch.Tensor:
        return piece(range(rows.shape[1]), rows).rows


def run_fine(monkeypatch: Any, clip: Clip, choices: Choices = FIRST, weights: Any = None) -> torch.Tensor:
    """Run the same code with FP32 in every place where the real one rounds to BF16."""
    with monkeypatch.context() as patch:
        for module in (network, sublayers, feed_forward):
            patch.setattr(module, "STATE", torch.float32)
        return run_on(WholeWork(), clip, weights or RandomWeights(SMALL, 1), choices)


class EditedWeights:
    """The random weights, with some tensors rewritten.

    ``edits`` maps the end of a name to a function of the tensor. The one named "class blocks" gets
    every tensor that has one block per class, as [3, rows, ...].
    """

    def __init__(self, edits: dict[str, Callable[[torch.Tensor], torch.Tensor]], seed: int = 1) -> None:
        self._from = RandomWeights(SMALL, seed)
        self._edits = edits
        self.identity = "edited"

    def __getitem__(self, name: str) -> torch.Tensor:
        return self._edit(name, self._from[name])

    def fused_expert_head(self, layer: int, head: int) -> FusedExpertHead:
        gate_up, down = self._from.fused_expert_head(layer, head)
        return FusedExpertHead(self._edit("W_gate_up", gate_up), down)

    def _edit(self, name: str, tensor: torch.Tensor) -> torch.Tensor:
        if "class blocks" in self._edits and name in TABLE and TABLE[name].blocks > 1:
            tensor = self._edits["class blocks"](tensor.unflatten(0, (3, -1))).flatten(0, 1)
        for end, edit in self._edits.items():
            if name.endswith(end):
                tensor = edit(tensor)
        return tensor


def gap(got: torch.Tensor, wanted: torch.Tensor) -> float:
    """The largest difference, as a share of the typical size of ``wanted``."""
    return float((got.double() - wanted.double()).abs().max() / wanted.double().square().mean().sqrt())
