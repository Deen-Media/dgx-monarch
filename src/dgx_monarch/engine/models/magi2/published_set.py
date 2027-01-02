"""A folder of published weight files, checked from its headers before any weight is given out.

Every tensor of the model's table must be there once, in a form that one reader
knows and with the shape of the table, and nothing else may lie beside it. The
file names are not looked at. Beside the headers, only the markers are read:
a few bytes for each matrix that name its format.
"""
from __future__ import annotations

import hashlib
import json
import os
from bisect import bisect_left
from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from ....safetensors_header import (
    SafetensorsFileIdentity,
    SafetensorsHeader,
    SafetensorsHeaderError,
    TensorDescriptor,
    read_safetensors_header,
)
from ...formats import registry
from ...formats.checks import MARKER
from ...formats.reader import Reader, Stored
from ...formats.refusals import refuse_damaged
from ...formats.shapes import wrong_part
from .sheet import Magi2Sheet
from .tensors import TensorFacts, tensor_table
from .weight_sets import FORMAT_WORD


@dataclass(frozen=True)
class Place:
    """Where the bytes of one stored tensor are."""

    file: Path
    entry: TensorDescriptor


@dataclass(frozen=True)
class Found:
    """One tensor of the table: its facts, the places of its parts, and its reader. FP32 tensors need none."""

    name: str
    facts: TensorFacts
    parts: Mapping[str, Place]
    reader: Reader | None = None

    @property
    def form(self) -> str:
        """The name of its format, with the version of our reading."""
        return f"{self.reader.card.name} {self.reader.card.version}" if self.reader else "plain FP32"


@dataclass(frozen=True)
class PublishedSet:
    """A whole and checked set."""

    headers: Mapping[Path, SafetensorsHeader]
    tensors: Mapping[str, Found]
    identity: str

    def is_unchanged(self, path: Path) -> bool:
        """Whether a file is still the one whose header was read.

        A program that writes can set the time of the last writing back. The system's own time of the last change,
        which is a part of this identity, it cannot.
        """
        try:
            return SafetensorsFileIdentity.from_stat(os.stat(path)) == self.headers[path].file_identity
        except OSError:
            return False


def open_set(folder: str | os.PathLike[str], sheet: Magi2Sheet) -> PublishedSet:
    """Read all headers of a folder and check them against the table, or refuse."""
    headers = {path: _header(path) for path in sorted(Path(folder).glob("*.safetensors"))}
    if not headers:
        refuse_damaged(Path(folder).name, "a folder with safetensors files", "none")
    places: dict[str, Place] = {}
    for path, header in headers.items():
        if _is_sound_statistics(sheet, header):
            continue
        for name, entry in header.tensors.items():
            if name in places:
                refuse_damaged(name, "one tensor of this name in the whole set",
                               f"two, the other in `{places[name].file.name}`", file=path.name)
            places[name] = Place(path, entry)
    names = sorted(places)
    tensors: dict[str, Found] = {}
    for name, facts in tensor_table(sheet).items():
        tensors[name] = (_plain(name, facts, places) if facts.stored == "FP32"
                         else _matrix(name, facts, places, names, headers))
    used = {(place.file, place.entry) for found in tensors.values() for place in found.parts.values()}
    rest = [name for name in names if (places[name].file, places[name].entry) not in used]
    if rest:
        refuse_damaged(rest[0], "only tensors that the model has",
                       f"{len(rest)} that it does not have", file=places[rest[0]].file.name)
    return PublishedSet(headers, tensors, _identity(headers, tensors))


def _header(path: Path) -> SafetensorsHeader:
    try:
        return read_safetensors_header(path)
    except SafetensorsHeaderError as error:
        refuse_damaged("header", "a whole safetensors file", str(error), file=path.name)


def _is_sound_statistics(sheet: Magi2Sheet, header: SafetensorsHeader) -> bool:
    """The mean and spread of the sound latents, S-LAT-3. Some sets carry that file; the network does not use it."""
    return ({name: (entry.dtype, entry.shape) for name, entry in header.tensors.items()}
            == dict.fromkeys(("mean", "std"), ("F32", (sheet.sound_channels,))))


def _missing(name: str) -> Any:
    refuse_damaged(name, "this tensor in one of the files", "nothing")


def _plain(name: str, facts: TensorFacts, places: Mapping[str, Place]) -> Found:
    """A tensor that no format packs, S-FMT-10."""
    place = places.get(name) or _missing(name)
    if (place.entry.dtype, place.entry.shape) != ("F32", facts.shape):
        refuse_damaged(name, f"F32 {list(facts.shape)}", f"{place.entry.dtype} {list(place.entry.shape)}",
                       file=place.file.name)
    return Found(name, facts, {"weight": place})


def _matrix(name: str, facts: TensorFacts, places: Mapping[str, Place], names: list[str],
            headers: Mapping[Path, SafetensorsHeader]) -> Found:
    """A matrix or a bank: gather every part that carries its name, and ask the readers."""
    base = name.removesuffix(".weight")
    near = names[bisect_left(names, base):bisect_left(names, base + "\U0010ffff")]
    stored = Stored.collect(base, {full: places[full].entry for full in near}, model=FORMAT_WORD)
    if not stored.parts:
        _missing(name)
    parts = {part: places[full if (full := f"{base}.{part}") in places else base + part.removeprefix("weight")]
             for part in stored.parts}
    files = sorted({place.file for place in parts.values()})
    metadata = headers[files[0]].metadata
    if any(headers[file].metadata != metadata for file in files):
        refuse_damaged(name, "parts in files with the same file text", "files that differ", file=files[0].name)
    marker = _marker(base, parts[MARKER]) if MARKER in parts else None
    stored = replace(stored, metadata=metadata, marker=marker, file=files[0].name)
    reader = registry.identify(stored)
    *bank, outputs, inputs = facts.shape
    wrong = wrong_part(reader.card, {part: kept.shape for part, kept in stored.parts.items()}, bank, outputs, inputs)
    if wrong:
        part, wanted = wrong
        refuse_damaged(f"{base}.{part}", f"{wanted} for a matrix of {list(facts.shape)}",
                       f"{list(stored.parts[part].shape)}", file=stored.file)
    return Found(name, facts, parts, reader)


def _marker(base: str, place: Place) -> dict[str, Any]:
    """The JSON text that names the format."""
    if place.entry.dtype != "U8" or place.entry.nbytes > 1 << 20:
        refuse_damaged(f"{base}.{MARKER}", "a short text in bytes", f"{place.entry.dtype} {list(place.entry.shape)}",
                       file=place.file.name)
    with place.file.open("rb") as file:
        file.seek(place.entry.start)
        raw = file.read(place.entry.nbytes)
    try:
        said = json.loads(raw.rstrip(b"\0"))
    except (ValueError, RecursionError) as error:
        refuse_damaged(f"{base}.{MARKER}", "a marker in JSON", type(error).__name__, file=place.file.name)
    if not isinstance(said, dict):
        refuse_damaged(f"{base}.{MARKER}", "a marker with named entries", type(said).__name__, file=place.file.name)
    return said


def _identity(headers: Mapping[Path, SafetensorsHeader], tensors: Mapping[str, Found]) -> str:
    """Digest names, types, shapes and file sizes, and how each tensor is read.

    Two versions of a set whose headers are equal have the same identity. Only a
    hash of the whole files tells those apart.
    """
    files = sorted(
        (header.file_size, sorted((name, entry.dtype, entry.shape) for name, entry in header.tensors.items()))
        for header in headers.values())
    forms = [(name, found.form) for name, found in sorted(tensors.items())]
    return f"published weights {hashlib.sha256(json.dumps([files, forms]).encode()).hexdigest()}"
