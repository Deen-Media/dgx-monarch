"""A small MAGI-2 clip with random inputs, and ways to run the forward pass on it."""
from __future__ import annotations

from collections.abc import Callable
from typing import Any, NamedTuple

import torch

from dgx_monarch.engine.kernels import streams_plain
from dgx_monarch.engine.link import NoLink
from dgx_monarch.engine.loop import FusedExpertHead, Work
from dgx_monarch.engine.maths import plain
from dgx_monarch.engine.maths.contract import MakeMaths, MathsSizes, Row
from dgx_monarch.engine.maths.plain import PlainMaths, plain_maths
from dgx_monarch.engine.models.magi2 import feed_forward, forward, network, sublayers
from dgx_monarch.engine.models.magi2.choices import FIRST, Choices
from dgx_monarch.engine.models.magi2.positions import ClipShape, Reference
from dgx_monarch.engine.models.magi2.rows import PICTURE, SOUND, ClipRows, latent_rows, lay_out
from dgx_monarch.engine.models.magi2.small import SMALL, RandomWeights
from dgx_monarch.engine.models.magi2.tensors import tensor_table
from dgx_monarch.engine.models.magi2.unpacked import UnpackedBank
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


def work_for(count: int, **more: Any) -> Work:
    """Return the services of one process for a clip of so many rows."""
    return Work(NoLink(), (count,), (SMALL.expert_heads,), SMALL.piece_heads, lambda: False, **more)


def maths_for(work: Work, make: MakeMaths = plain_maths) -> Any:
    """Return the maths for the small network and the rows of ``work``."""
    return make(work.sizes(SMALL.experts, SMALL.expert_width, SMALL.expert_hidden))


def run_on(work: Any, clip: Clip, weights: Any, choices: Choices = FIRST, make: MakeMaths = plain_maths) -> torch.Tensor:
    """Run the forward pass for the rows that belong to ``work``."""
    with torch.inference_mode():
        return forward(SMALL, weights, maths_for(work, make), work, clip.rows.mine(work), work.mine(clip.features),
                       clip.text, work.mine(clip.times), choices)


def run(clip: Clip, choices: Choices = FIRST, weights: Any = None, make: MakeMaths = plain_maths) -> torch.Tensor:
    """Run the forward pass in one process, with the number types of the real one."""
    return run_on(work_for(len(clip.features)), clip, weights or RandomWeights(SMALL, 1), choices, make)


def run_fine(monkeypatch: Any, clip: Clip, choices: Choices = FIRST, weights: Any = None) -> torch.Tensor:
    """Run the same code with FP32 in every place where the real one rounds to BF16."""
    with monkeypatch.context() as patch:
        round_nothing(patch)
        return run(clip, choices, weights)


def round_nothing(patch: Any) -> None:
    """Keep FP32 in every place where the network or its plain maths round to BF16."""
    for module in (network, sublayers, feed_forward, plain, streams_plain):
        patch.setattr(module, "STATE", torch.float32)


class EditedWeights:
    """The random weights, with some tensors rewritten.

    ``edits`` maps the end of a name to a function of the tensor.
    """

    def __init__(self, edits: dict[str, Callable[[torch.Tensor], torch.Tensor]], seed: int = 1) -> None:
        self._from = RandomWeights(SMALL, seed)
        self._edits = edits
        self.identity = "edited"

    def __getitem__(self, name: str) -> torch.Tensor:
        given = self._from[name]  # an edit speaks of the rows as they lie in the file
        return self._edit(name, given.reshape(TABLE[name].shape)).reshape(given.shape)

    def fused_expert_head(self, layer: int, head: int) -> FusedExpertHead:
        gate_up, down = self._from.fused_expert_head(layer, head)
        return FusedExpertHead(self._edit("W_gate_up", gate_up), down)

    def bank(self, layer: int, heads: range) -> UnpackedBank:
        return UnpackedBank(layer, heads, self.fused_expert_head)

    def _edit(self, name: str, tensor: torch.Tensor) -> torch.Tensor:
        for end, edit in self._edits.items():
            if name.endswith(end):
                tensor = edit(tensor)
        return tensor


def gap(got: torch.Tensor, wanted: torch.Tensor) -> float:
    """The largest difference, as a share of the typical size of ``wanted``."""
    return float((got.double() - wanted.double()).abs().max() / wanted.double().square().mean().sqrt())


class WatchedMaths(PlainMaths):
    """Plain maths that notes the state before the first sublayer and after each one."""

    def __init__(self, sizes: MathsSizes, states: list[torch.Tensor]) -> None:
        super().__init__(sizes)
        self._states = states

    def walk(self, *given: Any) -> Any:
        return _WatchedWalk(super().walk(*given), self._states)


class _WatchedWalk:
    def __init__(self, walk: Any, states: list[torch.Tensor]) -> None:
        self._walk, self._states = walk, states

    def start(self, wanted: Any) -> Row:
        return self._noted(self._walk.start(wanted))

    def cross(self, answer: torch.Tensor, wanted: Any) -> Row:
        return self._noted(self._walk.cross(answer, wanted))

    def finish(self, answer: torch.Tensor) -> torch.Tensor:
        return self._noted(self._walk.finish(answer))

    def _noted(self, found: Any) -> Any:
        self._states.append(self._walk.state)
        return found


def states_of(clip: Clip, choices: Choices = FIRST) -> list[torch.Tensor]:
    """Run the network and return the state before its first sublayer and after each one."""
    states: list[torch.Tensor] = []
    run(clip, choices, make=lambda sizes: WatchedMaths(sizes, states))
    return states


def here_for(clip: Clip, choices: Choices = FIRST, weights: Any = None) -> sublayers.Pass:
    """Return what the sublayers of one pass over the whole clip need."""
    work = work_for(len(clip.features))
    return sublayers.Pass(SMALL, choices, weights or RandomWeights(SMALL, 1), work, maths_for(work), clip.rows.classes,
                          network.turning_angles(SMALL, clip.rows.places, choices))
