"""One film with sound, from finished frames and samples."""
from __future__ import annotations

from collections.abc import Iterable
from fractions import Fraction
from pathlib import Path
from typing import NamedTuple

import torch

from ..unbuilt import NotBuiltYet


class MovieFacts(NamedTuple):
    """What is in a finished file, counted in the file itself. The digests cover what went in, not the packed bytes."""

    nbytes: int
    sha256: str  # of the file
    frames: int
    width: int
    height: int
    rate: Fraction
    samples: int  # of each channel
    sound_rate: int
    frames_sha256: str
    sound_sha256: str
    program: str  # which ffmpeg, as it names itself


def write_movie(path: Path, frames: Iterable[torch.Tensor], rate: Fraction, sound: torch.Tensor, sound_rate: int
                ) -> MovieFacts:
    """Write a film and check it. ``path`` appears only when the file is whole.

    Frames are UINT8 [height, width, 3] in their order, the sound is INT16 [2, samples].
    """
    raise NotBuiltYet("the file writer", "Output and decoding", "a clip ends with its last saved step")
