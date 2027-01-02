"""What becomes of given pictures, videos and sounds before an encoder sees them: limits, sizes and lengths.

Chapters 17 and 18 of the specification, as far as they are complete. It loads
no torch. How references are named inside the prompt is still unknown (S-TEXT-9),
so no job can carry them yet; the clip itself takes them.
"""
from __future__ import annotations

from collections.abc import Sequence
from fractions import Fraction
from math import ceil, log
from typing import NamedTuple

from ....refusal import RefusalClass
from ...api import Refusal
from .sheet import Magi2Sheet
from .sizes import CELL, SIZES, Seconds, exact

MOST_REFERENCES = {"picture": 50, "video": 10, "sound": 10}  # S-REF-1
LEAST_SECONDS, MOST_SECONDS, MOST_SECONDS_TOGETHER = 2, 30, 60  # S-REF-1, for videos and for sounds
VIDEO_AREA = 896 * 512  # S-REF-3
VIDEO_RATE = Fraction(25, 2)  # S-REF-3


class Cover(NamedTuple):
    """Scale to ``width`` x ``height``, then cut the wanted size out at ``left`` and ``top``."""

    width: int
    height: int
    left: int
    top: int


class Fit(NamedTuple):
    """Scale to ``width`` x ``height``, then fill up at the right and the bottom to whole cells."""

    width: int
    height: int
    padded_width: int
    padded_height: int


class VideoFit(NamedTuple):
    """Read ``frames`` frames at 12.5 per second, scaled to ``width`` x ``height``; they give ``slices`` latents."""

    width: int
    height: int
    frames: int
    slices: int


class GivenItem(NamedTuple):
    """One reference as the user gives it. A picture has no length."""

    kind: str  # picture, video or sound
    seconds: Seconds = 0


def cover(width: int, height: int, wanted_width: int, wanted_height: int) -> Cover:
    """Return how a first picture covers the clip's size, with the middle kept, S-FIRST-1."""
    _need_pixels(width, height)
    factor = max(Fraction(wanted_width, width), Fraction(wanted_height, height))
    scaled = _nearest(width * factor), _nearest(height * factor)
    return Cover(*scaled, (scaled[0] - wanted_width) // 2, (scaled[1] - wanted_height) // 2)


def fit_picture(width: int, height: int) -> Fit:
    """Return how a reference picture fits into the nearest listed size, S-REF-2.

    Nearest is the shape with the closest ratio of width to height, and of its
    two sizes the one with the closest area. Less than one cell is filled up, so
    no cell is filling alone.
    """
    _need_pixels(width, height)
    of_its_shape = [
        min((row for row in SIZES if row.name == name), key=lambda row: abs(log(row.width * height / row.height / width)))
        for name in dict.fromkeys(row.name for row in SIZES)]
    near = min(of_its_shape, key=lambda row: abs(log(row.width * row.height / width / height)))
    factor = min(Fraction(near.width, width), Fraction(near.height, height))
    scaled = max(1, _nearest(width * factor)), max(1, _nearest(height * factor))
    return Fit(*scaled, *(-(-size // CELL) * CELL for size in scaled))


def fit_video(sheet: Magi2Sheet, width: int, height: int, seconds: Seconds) -> VideoFit:
    """Return size and length of a reference video, S-REF-3: the last frames that fill no group are left out."""
    _need_pixels(width, height)
    factor = (VIDEO_AREA / (width * height)) ** 0.5
    across, down = (max(1, round(size * factor / CELL)) * CELL for size in (width, height))
    shown = ceil(exact(seconds) * VIDEO_RATE)
    if shown < 1:
        raise ValueError("a reference video must be longer than 0 seconds")
    groups = (shown - 1) // sheet.frames_per_slice
    return VideoFit(across, down, groups * sheet.frames_per_slice + 1, groups + 1)


def sound_rows(sheet: Magi2Sheet, samples: int) -> int:
    """Return the latents of a given sound, S-REF-4. The encoder takes whole blocks, so its end is filled up."""
    return -(-samples // sheet.samples_per_sound_row)


def check_references(items: Sequence[GivenItem]) -> Refusal | None:
    """Return why these references cannot be used, S-REF-1, or None. A locked first picture does not count."""
    for kind, most in MOST_REFERENCES.items():
        lengths = [exact(item.seconds) for item in items if item.kind == kind]
        if len(lengths) > most:
            return _refuse("too_many_references", f"{len(lengths)} reference {kind}s were given. The most is {most}.")
        if kind == "picture":
            continue
        if any(not LEAST_SECONDS <= length <= MOST_SECONDS for length in lengths):
            return _refuse("reference_length", f"Each reference {kind} must last {LEAST_SECONDS} to {MOST_SECONDS} seconds.")
        if sum(lengths) > MOST_SECONDS_TOGETHER:
            return _refuse("references_too_long", f"The reference {kind}s last {float(sum(lengths)):g} seconds together. "
                                                  f"The most is {MOST_SECONDS_TOGETHER}.")
    if unknown := {item.kind for item in items} - set(MOST_REFERENCES):
        raise ValueError(f"a reference is a picture, a video or a sound, and not {', '.join(sorted(unknown))}")
    return None


def _refuse(code: str, reason: str) -> Refusal:
    return Refusal(RefusalClass.PHYSICS, code, reason)


def _nearest(size: Fraction) -> int:
    """Round a scaled size to whole pixels, halves up."""
    return int(size + Fraction(1, 2))


def _need_pixels(width: int, height: int) -> None:
    if width < 1 or height < 1:
        raise ValueError(f"a picture of {width} x {height} pixels has nothing to show")
