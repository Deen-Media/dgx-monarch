"""A whole Tiny job: from the engine's description of it to frames and sound that show and say nothing."""
from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import asdict
from fractions import Fraction
from math import prod
from pathlib import Path
from typing import cast

import torch

from ....refusal import RefusalClass
from ...api import Basis, Job, MemoryLine, Refusal
from ...loop.contract import Latent, WeightSource
from ...maths.contract import MakeMaths
from ..contract import Film, Needs, OpenWeights
from ..counted import CountedWeights
from .clip import TinyClip
from .planning import FULL, SOUND_ROWS_PER_SECOND, clip_of, planner_sheet
from .sheet import TinyConfig, TinyJob
from .weights import TinyWeights

SOUND_RATE = 16_000  # samples per second, a rate that every sound coder takes
COLOURS = 3


def open_job(job: Job, weights: Mapping[str, Path], files: Mapping[str, Path]) -> OpenTiny | Refusal:
    """Settle a job. Tiny makes its weights and its text rows itself, so it takes no file."""
    if given := sorted([*weights, *files]):
        return Refusal(RefusalClass.PHYSICS, "file_not_taken",
                       f"Tiny makes its weights and its text rows itself. Take {', '.join(given)} out of the job file.")
    found = clip_of(job)
    return found if isinstance(found, Refusal) else OpenTiny(*found, job.frames_per_second)


class OpenTiny:
    """Implements ``OpenJob``."""

    devices = ("cpu",)

    def __init__(self, clip: TinyJob, sheet: TinyConfig, rate: float | None) -> None:
        self._clip, self._sheet = clip, sheet
        self._rate = Fraction(25 if rate is None else rate)

    @property
    def layers(self) -> int:
        return len(self._sheet.layers)

    @property
    def steps(self) -> int:
        return self._sheet.steps

    @property
    def settings(self) -> dict[str, str]:
        facts = asdict(self._clip) | {"steps": self._sheet.steps, "frames per second": self._rate}
        return {name.replace("_", " "): str(value) for name, value in facts.items() if name != "text"}

    @property
    def choices(self) -> dict[str, str]:
        return {}

    @property
    def other_weights(self) -> dict[str, str]:
        return {}

    def needs(self, device: str) -> Needs:
        sheet, size = planner_sheet(self._clip, self._sheet)
        level = sheet.levels[0]
        held = level.held_bytes + level.part_bytes * sheet.parts * len(sheet.bank_layers)
        buffers = tuple(MemoryLine(row.name, row.fixed_bytes + (row.bytes_per_row + row.bytes_per_token) * size.tokens,
                                   Basis.ESTIMATED) for row in level.buffers)
        latent = FULL * (prod(self._clip.picture) * self._sheet.picture_channels
                         + self._clip.sound * self._sheet.sound_channels)
        raw = prod(self._clip.picture) * COLOURS + self._clip.sound * self._held * 2 * 2
        return Needs((MemoryLine("weights of the network", held, Basis.ESTIMATED), *buffers),
                     (MemoryLine("frames and sound", raw, Basis.ESTIMATED),), held, latent, raw)

    def open_weights(self, device: torch.device) -> OpenWeights:
        source = TinyWeights(self._sheet, self._clip.weight_seed)
        return CountedWeights(source, source.identity)

    def open_clip(self, weights: OpenWeights, device: torch.device, maths: MakeMaths) -> TinyClip:
        """Tiny adds its own sums, which are always plain, so it asks for no maths."""
        return TinyClip(self._clip, self._sheet, cast(WeightSource, weights))

    def film(self, latent: Latent, device: torch.device) -> Film:
        """Three channels are the colours of a pixel, and two channels are the two sides of the sound."""
        picture, sound = latent["picture"], latent["sound"]
        sides = (torch.tanh(sound[:, :2]) * 8_000).round().to(torch.int16).T
        return Film(self._frames(picture), len(picture), self._rate, sides.repeat_interleave(self._held, dim=1), SOUND_RATE,
                    {"picture decoder": "the first three channels", "sound decoder": "the first two channels"})

    @property
    def _held(self) -> int:
        """Samples for each row of the sound."""
        return SOUND_RATE // SOUND_ROWS_PER_SECOND

    def _frames(self, picture: torch.Tensor) -> Iterator[torch.Tensor]:
        for frame in picture:
            yield (torch.sigmoid(frame[..., :COLOURS]) * 255).to(torch.uint8)
