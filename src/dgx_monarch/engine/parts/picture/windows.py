"""Which slices each window takes and which frames it gives, and who decodes which. No torch here.

Windows do not depend on each other, and a window holds the same numbers
wherever it is decoded. So two machines with the same GPU and the same software
can share them out, and only the kept frames travel.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Window:
    """Slices ``start`` to ``stop - 1``; a number past the end of the clip means its last slice again.

    Of the decoded frames the first ``skip`` are dropped and the next ``keep``
    belong to the clip, from its frame ``at`` on.
    """

    start: int
    stop: int
    first: bool
    skip: int
    keep: int
    at: int

    @property
    def slices(self) -> int:
        return self.stop - self.start


def windows(slices: int, size: int, frames_a_slice: int) -> tuple[Window, ...]:
    """Cut a clip into windows that give ``size`` slices each and see one more on every inner side."""
    if slices < 1 or size < 1:
        raise ValueError(f"cannot cut {slices} slices into windows of {size}")
    filled = -(-slices // size) * size
    frames = (slices - 1) * frames_a_slice + 1
    found = []
    for start in range(0, filled, size):
        first = start == 0
        at = 0 if first else (start - 1) * frames_a_slice + 1
        end = min((start + size - 1) * frames_a_slice + 1, frames)
        found.append(Window(start if first else start - 1, min(start + size + 1, filled), first,
                            0 if first else frames_a_slice, end - at, at))
    return tuple(found)


def deal(cut: tuple[Window, ...], hands: int) -> tuple[tuple[Window, ...], ...]:
    """Share windows out in turn, so that the frames also become ready nearly in their order."""
    if hands < 1:
        raise ValueError(f"cannot share windows among {hands}")
    return tuple(cut[hand::hands] for hand in range(hands))
