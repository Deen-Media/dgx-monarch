"""Where a row stands in time, height, width and word order. Chapter 6 of the specification and S-REF-5.

One unit of time is a fifth of a second, one unit of height or width a cell.
Everything is FP64. Each rule takes its form from choices.py.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import NamedTuple

import torch

from .choices import Choices
from .sheet import Magi2Sheet

SCALED_CELLS = 32  # the size that two forms of O20 scale a grid to
REFERENCE_KINDS = ("sound", "picture", "video")  # the order of S-SEQ-1


class Clock(NamedTuple):
    """What the time rules ask of a clip, a video or a sound. Lengths are in seconds."""

    frames_per_second: float
    decoded: float  # the length of the frames that the decoder gives
    asked: float  # the length that was asked for


@dataclass(frozen=True)
class ClipShape:
    """The generated part of a clip and its text, as rows."""

    slices: int
    height: int  # in cells
    width: int
    sound: int
    text: int
    frames_per_second: float
    seconds: float  # as asked for
    written_frames: int
    locked_first: bool = False  # slice 0 is a given picture

    @property
    def picture(self) -> int:
        """Generated picture rows."""
        return self.slices * self.height * self.width


@dataclass(frozen=True)
class Reference:
    """One reference of the prompt: a picture (one slice), a video, perhaps with its sound, or a sound."""

    kind: str
    slices: int = 0
    height: int = 0
    width: int = 0
    sound: int = 0  # sound rows

    def __post_init__(self) -> None:
        """Refuse a reference without the rows of its kind."""
        cells = self.slices * self.height * self.width
        fits = {"picture": self.slices == 1 and cells and not self.sound, "video": cells, "sound": self.sound and not cells}
        if not fits.get(self.kind):
            raise ValueError(f"{self} is no picture, video or sound")


def decoded_frames(sheet: Magi2Sheet, slices: int) -> int:
    """Frames of ``slices`` latent slices: one for slice 0, a group for each other."""
    return sheet.frames_per_slice * (slices - 1) + 1


def slice_times(sheet: Magi2Sheet, form: str, slices: int, clock: Clock) -> list[float]:
    """Return the time of each slice, S-ROPE-7."""
    unit, rate, last_slice = sheet.ticks_per_second, clock.frames_per_second, max(slices - 1, 1)
    found = []
    for k in range(slices):
        last = sheet.frames_per_slice * k
        first = max(last - sheet.frames_per_slice + 1, 0)
        found.append({
            "VT1": unit * k * clock.decoded / slices,
            "VT2": k * (unit * clock.asked - 1) / last_slice,
            "VT3": unit * k * clock.asked / slices,
            "VT4": unit * last / rate,
            "VT5": unit * (first + last) / 2 / rate,
            "VT6": unit * (first + last + 1) / 2 / rate,
            "VT7": unit * (k + 0.5) * clock.decoded / slices,
            "VT8": unit * first / rate,
        }[form])
    return found


def sound_times(sheet: Magi2Sheet, form: str, rows: int, clock: Clock) -> list[float]:
    """Return the time of each sound row, S-ROPE-8."""
    unit, one_row = sheet.ticks_per_second, sheet.samples_per_sound_row / sheet.sound_samples_per_second
    return [{
        "middle of the row": unit * (j + 0.5) * one_row,
        "middle, over the asked length": unit * (j + 0.5) * clock.asked / rows,
        "end, over the picture": unit * (j + 1) * clock.decoded / rows,
        "start of the row": unit * j * one_row,
        "first to last, over the asked length": j * (unit * clock.asked - 1) / max(rows - 1, 1),
    }[form] for j in range(rows)]


def text_places(sheet: Magi2Sheet, choices: Choices, shape: ClipShape) -> torch.Tensor:
    """Return [text rows, 4], S-ROPE-9."""
    words = torch.arange(shape.text, dtype=torch.float64)
    end = sheet.ticks_per_second * shape.written_frames / shape.frames_per_second
    times = {
        "zero": torch.zeros_like(words),
        "by word before the clip": words - shape.text,
        "one second before": torch.full_like(words, -sheet.ticks_per_second),
        "by word from the start": words,
        "end of the clip": torch.full_like(words, end),
    }[choices.text_time]
    order = {"0": words, "1": words + 1, "minus the length": words - shape.text, "all zero": torch.zeros_like(words)}[
        choices.word_start]
    nothing = torch.zeros_like(words)
    return torch.stack([times, nothing, nothing, order], dim=1)


def grid_scales(choices: Choices, height: int, width: int) -> tuple[float, float]:
    """Return units per cell for height and width, S-ROPE-6. An axis of one cell keeps 1."""
    if choices.cell_scale == "to a fixed area":
        both = (SCALED_CELLS**2 / (height * width)) ** 0.5
        return both, both
    span = {"none": None, "to 32 per axis": SCALED_CELLS - 1, "from -1 to 1": 2}[choices.cell_scale]
    down, across = (1.0 if span is None or size == 1 else span / (size - 1) for size in (height, width))
    return down, across


def cells(choices: Choices, indexes: Sequence[int], size: int, scale: float) -> torch.Tensor:
    """Return the positions of cells on one axis of ``size`` cells."""
    origin = (size - 1) / 2 if choices.cell_origin == "centre" else 0.0
    return (torch.tensor(list(indexes), dtype=torch.float64) - origin) * scale


def grid(times: Sequence[float], down: torch.Tensor, across: torch.Tensor, word: float) -> torch.Tensor:
    """Return [cells, 4] with the width fastest, then the height, then the time, S-IN-3."""
    when = torch.tensor(list(times), dtype=torch.float64)
    parts = torch.meshgrid(when, down, across, torch.tensor([word], dtype=torch.float64), indexing="ij")
    return torch.stack([part.flatten() for part in parts], dim=1)


def line(times: Sequence[float], word: float) -> torch.Tensor:
    """Return [rows, 4] for sound: a time each, and no height or width."""
    places = torch.zeros((len(times), 4), dtype=torch.float64)
    places[:, 0] = torch.tensor(list(times), dtype=torch.float64)
    places[:, 3] = word
    return places


def reference_starts(
    sheet: Magi2Sheet, choices: Choices, shape: ClipShape, references: Sequence[Reference]
) -> dict[tuple[int, str], float]:
    """Return the start of every reference, S-REF-5, by its number and "sound", "picture" or "video".

    A video with sound has two entries, which are equal unless its sound counts as an item of its own.
    """
    items = []
    for number, each in enumerate(references):
        items.append((number, each.kind, reference_clock(sheet, each, each.kind).decoded if each.kind != "picture" else 0.0))
        if each.kind == "video" and each.sound and choices.reference_video_sound == "an item of its own":
            items.append((number, "sound", reference_clock(sheet, each, "sound").decoded))
    if choices.reference_count == "by class":
        items.sort(key=lambda item: REFERENCE_KINDS.index(item[1]))  # stable, so the prompt's order holds in a class
    frames = {"written frames": shape.written_frames, "decoded frames": decoded_frames(sheet, shape.slices)}
    at = frames[choices.reference_clip_end] / shape.frames_per_second + 1
    starts = {}
    for number, kind, seconds in items:
        starts[number, kind] = sheet.ticks_per_second * at
        at += 1 + (seconds if choices.reference_distance == "own length and one second" else 0.0)
    for number, each in enumerate(references):
        if each.kind == "video":
            starts.setdefault((number, "sound"), starts[number, "video"])
    return starts


def reference_clock(sheet: Magi2Sheet, reference: Reference, kind: str) -> Clock:
    """The own length of a reference's picture slices, or of its sound."""
    rate = sheet.reference_frames_per_second
    if kind == "sound":
        seconds = reference.sound * sheet.samples_per_sound_row / sheet.sound_samples_per_second
    else:
        seconds = decoded_frames(sheet, reference.slices) / rate
    return Clock(rate, seconds, seconds)


def reference_cells(
    choices: Choices, shape: ClipShape, reference: Reference, rows: Sequence[int], columns: Sequence[int]
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the height of cell rows and the width of cell columns of a reference picture or video."""
    scales = grid_scales(choices, reference.height, reference.width)
    if choices.reference_cells == "stretched to the clip":
        down, across = (1.0 if own == 1 else (clip - 1) / (own - 1)
                        for clip, own in ((shape.height, reference.height), (shape.width, reference.width)))
        of_clip = grid_scales(choices, shape.height, shape.width)
        scales = (down * of_clip[0], across * of_clip[1])
    return (cells(choices, rows, reference.height, scales[0]), cells(choices, columns, reference.width, scales[1]))
