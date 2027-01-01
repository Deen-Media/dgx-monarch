"""All readers, and the one question: who can read this matrix?

A new format is a new file with ``READERS`` and its name in ``MODULES``. Every
reader is asked and exactly one must say yes. The names of files and
repositories are never looked at. A format whose reading nobody has proven on
real bytes is refused like an unknown one.
"""

from __future__ import annotations

from collections.abc import Mapping
from functools import lru_cache
from typing import Final

from . import (
    bf16,
    e8p,
    entropack,
    exl3,
    fitq,
    fp8_row,
    int4_groups,
    int4_row,
    int8_row,
    int8_smooth,
    level_codes,
    mxfp4_words,
    nested_trellis,
    nvfp4,
    qtip_rows,
    sn_lm,
    sn_qtip,
    swiglu_535,
    turn32,
)
from .cards import Proof
from .reader import Reader, Stored
from .refusals import refuse_damaged, refuse_unclear, refuse_unknown, refuse_unproven

# Written out, so that the test of the engine's imports can read what is loaded.
MODULES: Final = (
    bf16, e8p, entropack, exl3, fitq, fp8_row, int4_groups, int4_row, int8_row, int8_smooth, level_codes,
    mxfp4_words, nested_trellis, nvfp4, qtip_rows, sn_lm, sn_qtip, swiglu_535, turn32,
)


@lru_cache(maxsize=1)
def readers() -> Mapping[str, Reader]:
    """Every reader by the name on its card."""
    found: dict[str, Reader] = {}
    for module in MODULES:
        for reader in module.READERS:
            if reader.card.name in found:
                raise ValueError(f"two readers are named {reader.card.name!r}")
            found[reader.card.name] = reader
    return dict(sorted(found.items()))


def _says_yes(reader: Reader, stored: Stored) -> bool:
    """Ask one reader. A marker or metadata it cannot even take apart is damage, not a crash."""
    try:
        return reader.matches(stored)
    except (KeyError, IndexError, TypeError, ValueError, AttributeError) as error:
        refuse_damaged(stored.name, f"the entries and shapes of `{reader.card.name}`",
                       f"a file that the reader cannot take apart ({type(error).__name__}: {error})", file=stored.file)


def identify(stored: Stored, *, unproven: bool = False) -> Reader:
    """The one reader for a matrix, or a refusal.

    ``unproven`` is for the tools that do the proving. Nothing that loads
    weights for a clip may set it.
    """
    known = readers()
    yes = [reader for reader in known.values() if _says_yes(reader, stored)]
    if len(yes) == 1:
        card = yes[0].card
        if card.proof is not Proof.REAL_BYTES and not unproven:
            refuse_unproven(card.name, card.open_point)
        return yes[0]
    if yes:
        refuse_unclear(
            stored.name, [f"`{r.card.name}` ({r.card.signs_in_file})" for r in yes],
            "A marker or a metadata entry that names the byte order would decide.", file=stored.file)
    weight = stored.parts.get("weight") or next(iter(stored.parts.values()), None)
    named = (stored.marker or {}).get("format")
    refuse_unknown(
        stored.name, list(known), file=stored.file, named=str(named) if named else "",
        dtype=weight.dtype if weight else "", shape=weight.shape if weight else ())
