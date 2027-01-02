"""The rows of one clip: what each one is, where it stands, and which time it carries. Chapters 4 and 5."""
from __future__ import annotations

from collections.abc import Sequence
from typing import NamedTuple

import torch

from ...loop.contract import RowWork
from .choices import FIRST, Choices
from .positions import (
    ClipShape,
    Clock,
    Reference,
    cells,
    decoded_frames,
    grid,
    grid_scales,
    line,
    reference_cells,
    reference_clock,
    reference_starts,
    slice_times,
    sound_times,
    text_places,
)
from .sheet import Magi2Sheet

PICTURE, SOUND, TEXT = range(3)  # kinds of row: the input matrix, the class block, S-IN-4, and the output head
CLEAN = 2  # the third value of ``levels``
NO_WORD = -1


class ClipRows(NamedTuple):
    """Everything about the rows that stays the same in every step; the rows are the first dimension of each."""

    kinds: torch.Tensor  # PICTURE, SOUND or TEXT: the input matrix
    classes: torch.Tensor  # the class block inside the layers, INT32 as the kernels read it
    places: torch.Tensor  # [rows, 4], FP64
    words: torch.Tensor  # the row of the text features, or NO_WORD
    levels: torch.Tensor  # PICTURE or SOUND for a row with that noise level, else CLEAN
    heads: torch.Tensor  # PICTURE or SOUND for a generated row, else TEXT: no output

    def to(self, device: torch.device | str) -> ClipRows:
        """Return the rows on another device. All tensors of a forward pass lie on one."""
        return ClipRows(*(part.to(device) for part in self))

    def mine(self, work: RowWork) -> ClipRows:
        """Return my share of the rows."""
        return ClipRows(*(work.mine(part) for part in self))

    def times(self, picture: float, sound: float) -> torch.Tensor:
        """Return the time value of each row, S-TIME-1, in FP64."""
        return torch.tensor([picture, sound, 0.0], dtype=torch.float64, device=self.levels.device)[self.levels]


def lay_out(
    sheet: Magi2Sheet, shape: ClipShape, references: Sequence[Reference] = (), choices: Choices = FIRST
) -> ClipRows:
    """Return all rows of a clip in the order of S-SEQ-1.

    Generated picture, generated sound, text, then reference sounds, reference
    pictures and reference videos. No row is padding.
    """
    clock = Clock(shape.frames_per_second, decoded_frames(sheet, shape.slices) / shape.frames_per_second, shape.seconds)
    clip_word = float(shape.text) if choices.clip_word == "after the text" else 0.0
    down, across = (
        cells(choices, range(size), size, scale)
        for size, scale in zip(
            (shape.height, shape.width), grid_scales(choices, shape.height, shape.width), strict=True))
    first = shape.height * shape.width if shape.locked_first and choices.locked_time == "zero" else 0
    picture = grid(slice_times(sheet, choices.picture_time, shape.slices, clock), down, across, clip_word)
    parts = [
        _part(picture[:first], PICTURE, PICTURE, CLEAN, PICTURE),
        _part(picture[first:], PICTURE, PICTURE, PICTURE, PICTURE),
        _part(line(sound_times(sheet, choices.sound_time, shape.sound, clock), clip_word), SOUND, SOUND, SOUND, SOUND),
        _part(text_places(sheet, choices, shape), TEXT, TEXT, CLEAN, TEXT, torch.arange(shape.text)),
        *_reference_parts(sheet, shape, references, choices),
    ]
    rows = ClipRows(*(torch.cat(column) for column in zip(*parts, strict=True)))
    if choices.frequencies.startswith("scaled"):
        made = shape.picture + shape.sound + shape.text
        return rows._replace(places=_spread(rows.places, made))
    return rows


def latent_rows(sheet: Magi2Sheet, rows: ClipRows, picture: torch.Tensor, sound: torch.Tensor) -> torch.Tensor:
    """Return the channels of every row, [rows, widest channel count], from the latents in the order of ``lay_out``.

    ``picture`` holds the generated cells, then the reference pictures, then
    the reference videos. ``sound`` holds the generated rows, then the
    reference sounds. Channels that a row does not have are 0.
    """
    widest = max(sheet.picture_channels, sheet.sound_channels)
    features = torch.zeros((len(rows.kinds), widest), dtype=torch.float32, device=rows.kinds.device)
    features[rows.kinds == PICTURE, : sheet.picture_channels] = picture.float()
    features[rows.kinds == SOUND, : sheet.sound_channels] = sound.float()
    return features


def _part(
    places: torch.Tensor, kind: int, its_class: int, level: int, head: int, words: torch.Tensor | None = None
) -> ClipRows:
    """Rows that differ in their places only."""
    same = [torch.full((len(places),), value) for value in (kind, its_class, NO_WORD, level, head)]
    return ClipRows(same[0], same[1].int(), places, same[2] if words is None else words, same[3], same[4])


def _reference_parts(
    sheet: Magi2Sheet, shape: ClipShape, references: Sequence[Reference], choices: Choices
) -> list[ClipRows]:
    """Sounds, pictures and videos, each kind in the order of the prompt. S-IN-5 and S-REF-5."""
    starts = reference_starts(sheet, choices, shape, references)
    sound_class, picture_class = (SOUND, PICTURE) if choices.reference_class == "own kind" else (TEXT, TEXT)
    parts = []
    for number, each in enumerate(references):
        if each.sound:
            inside = sound_times(sheet, choices.sound_time, each.sound, reference_clock(sheet, each, "sound"))
            places = line([starts[number, "sound"] + time for time in inside], _word(choices, shape, number))
            parts.append(_part(places, SOUND, sound_class, CLEAN, TEXT))
    for kind in ("picture", "video"):
        for number, each in enumerate(references):
            if each.kind != kind:
                continue
            word, start = _word(choices, shape, number), starts[number, kind]
            if kind == "picture" and choices.reference_marker == "one text row":
                corner = reference_cells(choices, shape, each, (-1,), (-1,))
                parts.append(_part(grid([start], *corner, word), TEXT, TEXT, CLEAN, TEXT))
            inside = [0.0]
            if kind == "video":
                inside = slice_times(sheet, choices.picture_time, each.slices, reference_clock(sheet, each, kind))
            axes = reference_cells(choices, shape, each, range(each.height), range(each.width))
            places = grid([start + time for time in inside], *axes, word)
            parts.append(_part(places, PICTURE, picture_class, CLEAN, TEXT))
    return parts


def _word(choices: Choices, shape: ClipShape, number: int) -> float:
    """The word position of reference ``number``."""
    return float(shape.text + number) if choices.reference_word == "after the text" else 0.0


def _spread(places: torch.Tensor, made: int) -> torch.Tensor:
    """Map every axis so that the first ``made`` rows, the clip and its text, run from -1 to 1."""
    low, high = places[:made].amin(dim=0), places[:made].amax(dim=0)
    return torch.where(high > low, 2 * (places - low) / (high - low).clamp(min=1e-300) - 1, torch.zeros_like(places))
