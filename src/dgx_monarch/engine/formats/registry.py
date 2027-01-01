"""All readers, and the one question: who can read this matrix?

Every module of this package that has ``READERS`` takes part, so a new format
is a new file and no edit here. Every reader is asked and exactly one must say
yes. The names of files and repositories are never looked at. A format whose
reading nobody has proven on real bytes is refused like an unknown one.
"""

from __future__ import annotations

import pkgutil
from collections.abc import Mapping
from functools import lru_cache
from importlib import import_module

from .cards import Proof
from .reader import Reader, Stored
from .refusals import not_proven, unclear_format, unknown_format


@lru_cache(maxsize=1)
def readers() -> Mapping[str, Reader]:
    """Every reader by the name on its card."""
    package = __name__.rpartition(".")[0]
    found: dict[str, Reader] = {}
    for info in pkgutil.iter_modules(import_module(package).__path__):
        for reader in getattr(import_module(f"{package}.{info.name}"), "READERS", ()):
            if reader.card.name in found:
                raise ValueError(f"two readers are named {reader.card.name!r}")
            found[reader.card.name] = reader
    return dict(sorted(found.items()))


def identify(stored: Stored, *, unproven: bool = False) -> Reader:
    """The one reader for a matrix, or a refusal.

    ``unproven`` is for the tools that do the proving. Nothing that loads
    weights for a clip may set it.
    """
    known = readers()
    yes = [reader for reader in known.values() if reader.matches(stored)]
    if len(yes) == 1:
        card = yes[0].card
        if card.proof is not Proof.REAL_BYTES and not unproven:
            raise not_proven(card.name, card.open_point)
        return yes[0]
    if yes:
        raise unclear_format(
            stored.name, [f"`{r.card.name}` ({r.card.signs_in_file})" for r in yes],
            "A marker or a metadata entry that names the byte order would decide.", file=stored.file)
    weight = stored.parts.get("weight") or next(iter(stored.parts.values()), None)
    named = (stored.marker or {}).get("format")
    raise unknown_format(
        stored.name, list(known), file=stored.file, named=str(named) if named else "",
        dtype=weight.dtype if weight else "", shape=weight.shape if weight else ())
