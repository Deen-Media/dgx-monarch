"""The check of a weight file by its names and shapes, before the first tensor is read. No torch here."""
from __future__ import annotations

from collections.abc import Mapping

Shape = tuple[int, ...]
Shapes = Mapping[str, Shape]


def check_shapes(found: Shapes, wanted: Shapes, part: str) -> None:
    """Refuse a file with a name missing, a name left over, or another shape than ``part`` needs."""
    for what, names in (("is missing", wanted.keys() - found.keys()), ("is unknown", found.keys() - wanted.keys())):
        if names:
            raise ValueError(f"{len(names)} of the {part}'s names do not fit: {min(names)!r} {what}")
    for name, shape in wanted.items():
        if tuple(found[name]) != tuple(shape):
            raise ValueError(f"{name} has the shape {tuple(found[name])}, the {part} needs {tuple(shape)}")
