"""A variant as one line of text: a name, then the fields that differ from the first candidates.

    write first, turned table: coefficient_order=write read mix,mixing_direction=column is output

The fields are in the text form of ``Choices`` and ``Around``. The four of this tool in ``OWN`` look the same. A name
alone is the set of first candidates.
"""
from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

from dgx_monarch.engine.models.magi2.choices import AROUND_FIRST, FIRST, Around, Choices, open_choices

OWN = {
    "caption": ("own", "other", "none"),  # other: a control with the caption of another clip
    "sound": ("own", "other"),  # other: a control with the sound of another clip under this clip's picture and caption
    "picture_rows": ("in order", "shuffled"),  # shuffled: a control, the cells stand at each other's places
    "stored_latents": ("normalized", "raw"),  # what the clip's file is taken to hold
}


@dataclass(frozen=True)
class Variant:
    """One way to run the step."""

    name: str
    choices: Choices = FIRST
    around: Around = AROUND_FIRST
    caption: str = "own"
    sound: str = "own"
    picture_rows: str = "in order"
    stored_latents: str = "normalized"

    def facts(self) -> str:
        """Every field that is not a first candidate, in the text form."""
        own = [f"{name}={getattr(self, name)}" for name, options in OWN.items() if getattr(self, name) != options[0]]
        return ",".join(filter(None, [self.choices.text(), self.around.text(), *own]))


def read_variant(line: str, base: str = "") -> Variant:
    """Read one line. ``base`` holds fields that stand under all variants; the line may set them again."""
    name, _, text = line.partition(":")
    if not name.strip():
        raise ValueError(f"the variant {line!r} has no name; write 'name: field=value,field=value'")
    fields = _fields(base) | _fields(text)
    own = {field: fields.pop(field) for field in OWN if field in fields}
    for field, value in own.items():
        if value not in OWN[field]:
            raise ValueError(f"{field} is {value!r}, the options are {OWN[field]}")
    for field in fields:
        if reason := _unseen(field):
            raise ValueError(f"{field} cannot be measured here: {reason}")
    around = open_choices(Around)
    texts = [",".join(f"{field}={value}" for field, value in fields.items() if (field in around) == wanted)
             for wanted in (False, True)]
    return Variant(name.strip(), Choices.read(texts[0]), Around.read(texts[1]), **own)


def read_variants(lines: Iterable[str], base: str = "") -> list[Variant]:
    """Read a list; empty lines and lines that start with # say nothing. No two variants may be the same."""
    found: list[Variant] = []
    for line in lines:
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        new = read_variant(line, base)
        for old in found:
            if old.name == new.name or old.facts() == new.facts():
                raise ValueError(f"the variants {old.name!r} and {new.name!r} have the same name or the same fields")
        found.append(new)
    if not found:
        raise ValueError("there is no variant to run")
    return found


def _fields(text: str) -> dict[str, str]:
    """Cut the text form into fields. An option may hold a comma, so only one in front of a name and its = parts two."""
    found: dict[str, str] = {}
    for part in re.split(r",(?=\s*\w+\s*=)", text) if text.strip() else ():
        name, equals, value = (each.strip() for each in part.partition("="))
        if not equals or name in found:
            raise ValueError(f"{part.strip()!r} is not 'field=value', or sets a field a second time")
        found[name] = value
    return found


def _unseen(field: str) -> str | None:
    """Say why one step without references shows nothing of a field. A variant that names it would mislead."""
    if field.startswith("reference_") or field in ("locked_time", "picture_filter"):
        return "the step has no reference and no given picture"
    if field.startswith("noise_"):
        return "every variant gets the same noise"
    return "no decoder runs" if field == "picture_undo" else None
