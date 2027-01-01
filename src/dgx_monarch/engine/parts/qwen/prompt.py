"""The whole part in order: ids, pictures, token rows, layers, and the rows that the video model gets."""
from __future__ import annotations

import hashlib
from collections.abc import Callable, Sequence
from typing import NamedTuple

import torch

from ..weights import TableTensors
from .chat import Asked
from .sizes import TextSizes, VisionMarks, VisionSizes
from .text import Manner, run_layers, token_rows
from .vision import Grid, see


class Shown(NamedTuple):
    """Cells of pictures or clips, one after the other, and their grids."""

    cells: torch.Tensor
    grids: Sequence[Grid]


class Features(NamedTuple):
    """The kept rows, in the state's type, and the ids they were made from."""

    rows: torch.Tensor  # [kept, width]
    ids: list[int]
    kept: tuple[int, ...]

    @property
    def digest(self) -> str:
        """One digest over ids and rows. Two machines that both read a prompt compare it before the first step."""
        whole = hashlib.sha256(repr((self.ids, self.kept, str(self.rows.dtype), tuple(self.rows.shape))).encode())
        numbers = self.rows.detach().contiguous().view(torch.uint8).flatten()
        held = bytearray(max(1, numbers.shape[0]))
        torch.frombuffer(held, dtype=torch.uint8)[: numbers.shape[0]].copy_(numbers)
        whole.update(held)
        return whole.hexdigest()


def place_rows(
    ids: Sequence[int], pictures: Sequence[Grid], videos: Sequence[Grid], marks: VisionMarks, merge: int
) -> torch.Tensor:
    """Return the positions [3, rows] of each id in time, height and width.

    A text row moves all three on by one. The rows of a picture, or of one time
    step of a clip, share the time and count lines and columns from it; behind
    them the count goes on by the longer side and not by the number of rows.
    """
    waiting = {marks.picture: _steps(pictures, merge), marks.video: _steps(videos, merge)}
    parts: list[torch.Tensor] = []
    at = now = 0
    while at < len(ids):
        if ids[at] in waiting:
            left = waiting[ids[at]]
            if not left:
                raise ValueError("the text has more picture or video marks than there are rows for them")
            lines, columns = left.pop(0)
            size = lines * columns
            if list(ids[at : at + size]) != [ids[at]] * size:
                raise ValueError(f"fewer than {size} marks in a row for {lines} x {columns} rows of a picture")
            spot = torch.cartesian_prod(torch.arange(lines), torch.arange(columns)).view(size, 2).T
            parts.append(now + torch.cat([torch.zeros(1, size, dtype=torch.long), spot]))
            now += max(lines, columns)
            at += size
            continue
        end = at
        while end < len(ids) and ids[end] not in waiting:
            end += 1
        parts.append(torch.arange(now, now + end - at).expand(3, -1))
        now += end - at
        at = end
    if any(waiting.values()):
        raise ValueError("the text has fewer picture or video marks than there are rows for them")
    return torch.cat(parts, dim=1)


def _steps(grids: Sequence[Grid], merge: int) -> list[tuple[int, int]]:
    return [(lines // merge, columns // merge) for time, lines, columns in grids for _ in range(time)]


def join_rows(
    ids: torch.Tensor, rows: torch.Tensor, seen: Sequence[tuple[int, torch.Tensor]]
) -> torch.Tensor:
    """Put the rows of the vision half in place of the rows of their mark; ``seen`` is (mark, rows) pairs."""
    rows = rows.clone()
    for mark, new in seen:
        place = ids == mark
        if int(place.sum()) != new.shape[0]:
            raise ValueError(f"{int(place.sum())} marks for {new.shape[0]} rows of a picture or clip")
        rows[place] = new.to(rows.dtype)
    return rows


def read_prompt(
    asked: Asked,
    weights: TableTensors,
    text: TextSizes,
    manner: Manner,
    layers: int,
    device: torch.device,
    *,
    vision: VisionSizes | None = None,
    marks: VisionMarks | None = None,
    pictures: Shown | None = None,
    videos: Shown | None = None,
    after_layer: Callable[[int, torch.Tensor], None] | None = None,
) -> Features:
    """Return the output of layer ``layers`` - 1 for the kept rows, as it is, without the closing norm."""
    ids = torch.tensor(asked.ids, device=device)
    rows = token_rows(ids, weights, manner.state)
    shown = [] if marks is None else [(marks.picture, pictures), (marks.video, videos)]
    given = [(mark, part) for mark, part in shown if part is not None]
    if (given and vision is None) or (marks is None and (pictures or videos)):
        raise ValueError("pictures need the sizes of the vision half and the ids of its marks")
    ready = sum(part.cells.shape[0] for _, part in given) // (vision.merge**2 if vision is not None else 1)
    if ready != asked.shown:  # without this, the marks would be read as words
        raise ValueError(f"the text has marks for {asked.shown} rows of pictures or clips, and {ready} are given")
    if given and vision is not None:
        cells = torch.cat([part.cells for _, part in given]).to(device)
        grids = [grid for _, part in given for grid in part.grids]
        new = see(cells, grids, weights, vision, at_once=manner.at_once, kind=manner.state, joined=manner.joined)
        counts = [part.cells.shape[0] // vision.merge**2 for _, part in given]
        rows = join_rows(ids, rows, list(zip([mark for mark, _ in given], new.split(counts), strict=True)))
    positions = place_rows(
        asked.ids, pictures.grids if pictures else (), videos.grids if videos else (), marks,
        vision.merge) if marks is not None and vision is not None else torch.arange(len(ids)).expand(3, -1)
    rows = run_layers(
        rows, positions.to(device), weights, text, manner, range(layers), after_layer=after_layer)
    return Features(rows[list(asked.kept)], asked.ids, asked.kept)
