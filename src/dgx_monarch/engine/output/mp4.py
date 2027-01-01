"""One film with sound, from finished frames and samples."""
from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import torch

from ..unbuilt import NotBuiltYet


@dataclass(frozen=True)
class MovieFacts:
    """A finished file, for the record of its job. The two digests of raw data do not depend on ffmpeg."""

    frames: int  # in the file
    given_frames: int  # fewer than ``frames`` where the last one is written twice
    height: int
    width: int
    rate: Fraction
    samples: int  # for each side
    sound_rate: int
    bytes: int
    sha256: str
    frames_sha256: str  # of the given frames
    sound_sha256: str
    program: str  # the version of ffmpeg


def write_movie(path: Path, frames: Iterable[torch.Tensor], rate: Fraction, sound: torch.Tensor, sound_rate: int
                ) -> MovieFacts:
    """Write a film and check it. ``path`` appears only when the file is whole.

    Frames are UINT8 [height, width, 3] in their order, the sound is INT16 [2, samples].
    """
    raise NotBuiltYet("the file writer", "Output and decoding", "a clip ends with its last saved step")
