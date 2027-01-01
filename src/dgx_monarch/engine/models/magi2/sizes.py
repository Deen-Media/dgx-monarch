"""Which clips MAGI-2 can make: sizes, frame rates and lengths, each with its standing. Chapter 15 of the
specification. It loads no torch.

Lengths are exact fractions. In floating point a length can land a hair above a
whole number of frames and add a slice.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from fractions import Fraction
from math import ceil
from typing import NamedTuple

from .sheet import Magi2Sheet

CELL = 16  # pixels of one latent cell in height and in width, S-SIZE-1
Seconds = str | int | float | Fraction


class Standing(StrEnum):
    """What can be said about a choice."""

    TESTED = "tested"  # this engine made such a clip, and the run is on record
    ADVANCED = "advanced"  # nothing speaks against it, and nobody has tried it here
    REFUSED = "refused"


class SizeLine(NamedTuple):
    """One picture size."""

    name: str
    shape: str
    width: int
    height: int
    standing: Standing
    reason: str


class RateLine(NamedTuple):
    """One frame rate, and how often the last frame is written again at the end, S-SIZE-3."""

    frames_per_second: Fraction
    repeated_frames: int
    standing: Standing
    reason: str


class LengthLine(NamedTuple):
    """The lengths from ``least`` up to ``most`` seconds; the first line starts above 0."""

    least: Fraction
    most: Fraction
    standing: Standing
    reason: str


class Verdict(NamedTuple):
    """The standing of a whole clip and every reason for it."""

    standing: Standing
    reason: str


_LISTED = "The makers list this size. This engine has not made a clip with it yet."
_SHAPES = {
    "720p": {"16:9": (1280, 720), "9:16": (720, 1280), "4:3": (1120, 832), "3:4": (832, 1120), "1:1": (960, 960),
             "21:9": (1472, 640)},
    "540p": {"16:9": (896, 512), "9:16": (512, 896), "4:3": (832, 624), "3:4": (624, 832), "1:1": (720, 720),
             "21:9": (1120, 480)},
}
# The first size, its first shape and the first rate are the usual ones, S-SIZE-2.
SIZES = tuple(SizeLine(name, shape, *pixels, Standing.ADVANCED, _LISTED)
              for name, shapes in _SHAPES.items() for shape, pixels in shapes.items())
OTHER_SIZE = Verdict(Standing.ADVANCED, "The makers do not list this size. The model takes any multiple of 16 pixels.")
OFF_THE_GRID = Verdict(
    Standing.REFUSED, f"Width and height must be multiples of {CELL} pixels, because one latent cell covers {CELL}.")

_RATE = "The makers name this frame rate. This engine has not made a clip with it yet."
RATES = (RateLine(Fraction(25), 1, Standing.ADVANCED, _RATE), RateLine(Fraction(25, 2), 0, Standing.ADVANCED, _RATE))
OTHER_RATE = Verdict(Standing.REFUSED, "The model makes 25 or 12.5 frames per second and no other rate.")

USUAL_SECONDS = Fraction(10)
LONGEST_SECONDS = Fraction(30)
LENGTHS = (
    LengthLine(Fraction(0), Fraction(4), Standing.ADVANCED,
               "It is shorter than 4 seconds, the shortest clip with published numbers."),
    LengthLine(Fraction(4), LONGEST_SECONDS, Standing.ADVANCED,
               "The model is published for up to 30 seconds. This engine has not made a clip of this length yet."),
)
OTHER_LENGTH = Verdict(Standing.REFUSED, "A clip must be longer than 0 and at most 30 seconds.")

# Clips that this engine made with the real weights, as (width, height, frames per second, slices). A line comes here
# with the record of its run, and never without one. There is none yet.
TESTED_CLIPS: frozenset[tuple[int, int, Fraction, int]] = frozenset()


class ClipLength(NamedTuple):
    """One length in every unit that the rules use."""

    slices: int  # picture latents
    decoded_frames: int  # frames that the decoder gives
    written_frames: int  # frames of the file
    sound_rows: int  # sound latents
    seconds: Fraction  # as asked for


def exact(number: Seconds) -> Fraction:
    """Return a number as it is written: 5.2 is 52/10 and not the nearest binary number."""
    return number if isinstance(number, Fraction) else Fraction(str(number))


def rate_line(frames_per_second: Seconds) -> RateLine | None:
    """Return the line of a frame rate, or None for one that the model does not make."""
    return next((row for row in RATES if row.frames_per_second == exact(frames_per_second)), None)


def clip_length(sheet: Magi2Sheet, seconds: Seconds, frames_per_second: Seconds) -> ClipLength:
    """Return the length of a clip, S-SIZE-3 and S-SIZE-4."""
    rate, asked = rate_line(frames_per_second), exact(seconds)
    if rate is None:
        raise ValueError(OTHER_RATE.reason)
    if asked <= 0:
        raise ValueError(OTHER_LENGTH.reason)
    step = sheet.frames_per_slice
    slices = max(1, 1 + ceil((rate.frames_per_second * asked - 1 - rate.repeated_frames) / step))
    decoded = step * (slices - 1) + 1
    written = decoded + rate.repeated_frames
    samples = written / rate.frames_per_second * sheet.sound_samples_per_second
    return ClipLength(slices, decoded, written, ceil(samples / sheet.samples_per_sound_row), asked)


def judge(sheet: Magi2Sheet, width: int, height: int, frames_per_second: Seconds, seconds: Seconds) -> Verdict:
    """Return the standing of a clip: refused if one part is, tested only if this very clip is on record."""
    rate, asked = rate_line(frames_per_second), exact(seconds)
    grid = width >= CELL and height >= CELL and width % CELL == height % CELL == 0
    size = next((Verdict(row.standing, row.reason) for row in SIZES if (row.width, row.height) == (width, height)),
                OTHER_SIZE if grid else OFF_THE_GRID)
    parts = [size, OTHER_RATE if rate is None else Verdict(rate.standing, rate.reason), _length(sheet, asked, rate)]
    if refused := [part.reason for part in parts if part.standing is Standing.REFUSED]:
        return Verdict(Standing.REFUSED, " ".join(refused))
    if rate and (width, height, rate.frames_per_second,
                 clip_length(sheet, asked, rate.frames_per_second).slices) in TESTED_CLIPS:
        return Verdict(Standing.TESTED, "This engine made a clip of this size, rate and length.")
    return Verdict(Standing.ADVANCED, " ".join(part.reason for part in parts))


def _length(sheet: Magi2Sheet, asked: Fraction, rate: RateLine | None) -> Verdict:
    """The longest clip has whole slices, so at 12.5 per second its frames last a little over 30 seconds."""
    if asked > 0 and rate is not None:
        longest = clip_length(sheet, LONGEST_SECONDS, rate.frames_per_second)
        if clip_length(sheet, asked, rate.frames_per_second).slices <= longest.slices:
            asked = min(asked, LONGEST_SECONDS)
    for row in LENGTHS:
        if 0 < asked and (row.least <= asked < row.most or asked == row.most == LONGEST_SECONDS):
            return Verdict(row.standing, row.reason)
    return OTHER_LENGTH


@dataclass(frozen=True)
class Magi2Job:
    """One clip in the model's own terms. It knows how many text and reference rows there are, not what they hold."""

    width: int
    height: int
    frames_per_second: Fraction
    seconds: Fraction
    text_rows: int
    seed: int
    steps: int
    locked_first: bool = False  # slice 0 is a given picture
    reference_rows: int = 0

    def __post_init__(self) -> None:
        """Refuse counts below nothing. What the model can make is for ``judge`` to say."""
        for name, least in (("text_rows", 1), ("seed", 0), ("steps", 1), ("reference_rows", 0)):
            if getattr(self, name) < least:
                raise ValueError(f"{name} is {getattr(self, name)}, and must be at least {least}")

    def length(self, sheet: Magi2Sheet) -> ClipLength:
        """Return the clip's length in every unit."""
        return clip_length(sheet, self.seconds, self.frames_per_second)

    @property
    def cells(self) -> tuple[int, int]:
        """Height and width in latent cells."""
        return self.height // CELL, self.width // CELL

    def rows(self, sheet: Magi2Sheet) -> int:
        """All rows of the clip: picture, sound, text and references."""
        length, (height, width) = self.length(sheet), self.cells
        return length.slices * height * width + length.sound_rows + self.text_rows + self.reference_rows
