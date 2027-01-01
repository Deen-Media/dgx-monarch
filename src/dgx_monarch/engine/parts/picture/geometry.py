"""Sizes, cuts and choices of frames in front of the encoder. Exact fractions, and no torch."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction
from math import floor, log, sqrt

Size = tuple[int, int]  # height, width


@dataclass(frozen=True)
class Placing:
    """Scale to ``height`` x ``width``, then take the wanted size from ``top`` and ``left`` on."""

    height: int
    width: int
    top: int
    left: int


def cover(old: Size, wanted: Size) -> Placing:
    """Scale so that the wanted size is covered, and cut its middle out (S-FIRST-1). A half rounds to the even number."""
    _real(old, wanted)
    factor = max(Fraction(new, was) for new, was in zip(wanted, old, strict=True))
    height, width = (max(round(was * factor), new) for new, was in zip(wanted, old, strict=True))
    return Placing(height, width, (height - wanted[0]) // 2, (width - wanted[1]) // 2)


def inside(old: Size, limit: Size) -> Size:
    """Scale so that the picture just fits into ``limit``."""
    _real(old, limit)
    factor = min(Fraction(most, was) for most, was in zip(limit, old, strict=True))
    height, width = (min(max(round(was * factor), 1), most) for most, was in zip(limit, old, strict=True))
    return height, width


def nearest(old: Size, offered: Sequence[Size]) -> Size:
    """The offered size that is closest in shape and in area, both counted as ratios.

    A picture above or below all offered areas counts as if it had the largest
    or the smallest of them, so that only its shape decides. S-REF-2 says
    "nearest" and not by which measure; this one is ours.
    """
    _real(old, *offered)
    areas = [height * width for height, width in offered]
    area = min(max(old[0] * old[1], min(areas)), max(areas))

    def away(size: Size) -> float:
        height, width = size
        return log(width * old[0] / (height * old[1])) ** 2 + log(height * width / area) ** 2

    return min(offered, key=away)


def filled_up(size: Size, grain: int) -> Size:
    """The next multiples of ``grain``."""
    height, width = (-(-side // grain) * grain for side in size)
    return height, width


def near_area(old: Size, area: int, grain: int) -> Size:
    """The picture's shape at about ``area`` pixels, each side at the nearest multiple of ``grain``."""
    _real(old)
    factor = sqrt(area / (old[0] * old[1])) / grain
    height, width = (max(round(side * factor), 1) * grain for side in old)
    return height, width


def frames_at(count: int, rate: float, wanted: float, frames_a_slice: int) -> list[int]:
    """Numbers of the source frames that a reading at ``wanted`` frames per second shows, cut for the encoder.

    Frame ``k`` is the one on the screen at second ``k / wanted``. The cut
    leaves a multiple of ``frames_a_slice``, plus 1 (S-REF-3).
    """
    if count < 1 or not rate > 0 or not wanted > 0:
        raise ValueError(f"a clip of {count} frames at {rate} per second, read at {wanted}")
    step = Fraction(rate) / Fraction(wanted)
    there = -floor(-count / step)
    return [floor(number * step) for number in range((there - 1) // frames_a_slice * frames_a_slice + 1)]


def _real(*sizes: Size) -> None:
    for height, width in sizes:
        if min(height, width) < 1:
            raise ValueError(f"a picture of {height} x {width} pixels")
