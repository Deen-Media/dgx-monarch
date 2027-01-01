"""The shape a stored part must have, worked out from the words on its format's card.

So a whole set can be checked from the headers, before any weight is read. Not
every card says enough: a size such as K, or a file's own tier list, is known
only to the reader. Then the answer is None and the decoded matrix is checked.
"""

from __future__ import annotations

import re
from collections.abc import Sequence

from .cards import FormatCard

_LISTED = re.compile(r"\[([^\]]*)\]")


def part_shapes(text: str, bank: Sequence[int], outputs: int, inputs: int) -> set[tuple[int, ...]] | None:
    """Every shape that ``text`` allows for a matrix, or None if the words do not say.

    ``bank`` is () for one matrix and (experts,) for a bank. The words are like
    those on the cards: ``[.., OUT, 3 x IN / 16]``, or two such lists with "or".
    """
    lists = _LISTED.findall(text)
    if not lists or " or ".join(f"[{words}]" for words in lists) != text:
        return None
    found = set()
    for words in lists:
        shape: list[int] = []
        for word in filter(None, (word.strip() for word in words.split(","))):
            if word == ".." or word.lower() == "experts":
                shape.extend(bank)
                continue
            size = _size(word, outputs, inputs)
            if size is None:
                return None
            shape.append(size)
        found.add(tuple(shape))
    return found


def _size(word: str, outputs: int, inputs: int) -> int | None:
    """One size: numbers, OUT and IN with x and /. A rest in a division means that no shape fits."""
    above, below = 1, 1
    times = True
    for token in word.split():
        if token in ("x", "/"):
            times = token == "x"  # noqa: S105  (a sign of arithmetic, no secret)
            continue
        value = {"OUT": outputs, "IN": inputs}.get(token) or (int(token) if token.isdigit() else 0)
        if not value:
            return None
        above, below = (above * value, below) if times else (above, below * value)
    return above // below if above % below == 0 else -1


def wrong_part(card: FormatCard, parts: dict[str, tuple[int, ...]], bank: Sequence[int], outputs: int,
               inputs: int) -> tuple[str, str] | None:
    """The first part whose shape does not belong to a matrix of this size, and the shape it should have."""
    for name, shape in parts.items():
        plane = card.planes.get(name)
        allowed = part_shapes(plane.shape, bank, outputs, inputs) if plane else None
        if allowed is not None and shape not in allowed:
            return name, " or ".join(str(list(one)) for one in sorted(allowed))
    return None
