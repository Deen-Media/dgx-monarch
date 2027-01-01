"""A torch weight file (.pt, .pth, .pyt) as a source of named FP32 tensors, without running its pickle."""
from __future__ import annotations

import hashlib
import io
import os
import struct
import zipfile
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Self

import torch

from ....safetensors_header import open_regular_file
from .opcodes import read_listing

MOST_LISTING_BYTES = 1 << 20
MOST_DIRECTORY_BYTES = 1 << 20  # of the zip's own list. Each of its lines becomes an object ten times as large
_LOCAL = struct.Struct("<4s5H3L2H")  # the local header of one part, by the zip format
# Notes that torch puts beside the numbers, newer versions more of them. Nothing in them is needed.
_NOTES = frozenset({"version", ".data/serialization_id", ".format_version", ".storage_alignment"})
_WIDE = 4  # bytes of an FP32 number


@dataclass(frozen=True)
class Place:
    """The bytes of one part inside the file, and their checksum."""

    start: int
    size: int
    crc: int


class _Sparing(io.FileIO):
    """A file that refuses a read longer than the longest list allowed, so no zip can fill the memory with its list."""

    def read(self, size: int | None = -1, /) -> bytes:
        found = super().read(MOST_DIRECTORY_BYTES + 1 if size is None or size < 0 else min(size, MOST_DIRECTORY_BYTES + 1))
        if len(found) > MOST_DIRECTORY_BYTES:
            raise ValueError(f"its list of parts is longer than {MOST_DIRECTORY_BYTES} bytes")
        return found


class TorchZip:
    """Weights by name from a zip that torch wrote. Each access reads that tensor from the drive and checks its bytes.

    Names can share a block; then each access reads the block again. Close it,
    or use it in a ``with``.
    """

    def __init__(self, path: str | os.PathLike[str]) -> None:
        self._name = Path(path).name
        self._file = open_regular_file(path)
        try:
            parts = self._places()
            if self._read(parts.pop("byteorder", None), "byteorder", 16) != b"little":
                raise self._error("its numbers are not in little-endian order")
            listing = self._read(parts.pop("data.pkl", None), "data.pkl", MOST_LISTING_BYTES)
            self._tensors = read_listing(bytes(listing))
            self._blocks = self._match(parts)
        except BaseException:
            self.close()
            raise

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def close(self) -> None:
        if self._file >= 0:
            os.close(self._file)
            self._file = -1

    @property
    def shapes(self) -> dict[str, tuple[int, ...]]:
        return {name: note.shape for name, note in self._tensors.items()}

    def place(self, name: str) -> Place:
        """Where the numbers of ``name`` lie in the file."""
        return self._blocks[self._tensors[name].block.name]

    def __getitem__(self, name: str) -> torch.Tensor:
        place = self.place(name)
        return torch.frombuffer(self._read(place, name, place.size), dtype=torch.float32).reshape(self._tensors[name].shape)

    def sha256(self) -> str:
        """The digest of the whole file, which names the weights."""
        digest = hashlib.sha256()
        at, size = 0, os.fstat(self._file).st_size
        while at < size:
            piece = os.pread(self._file, 1 << 22, at)
            if not piece:
                raise self._error("it became shorter while it was read")
            digest.update(piece)
            at += len(piece)
        return digest.hexdigest()

    def _error(self, why: str) -> ValueError:
        return ValueError(f"{self._name} is refused as a weight file: {why}")

    def _places(self) -> dict[str, Place]:
        """Every part by its name below the one top folder. The sizes come from the zip's list at the end."""
        size = os.fstat(self._file).st_size
        try:
            with _Sparing(self._file, "rb", closefd=False) as raw, zipfile.ZipFile(raw) as archive:
                entries, list_start = archive.infolist(), archive.start_dir
        except (zipfile.BadZipFile, NotImplementedError, ValueError, struct.error) as error:
            raise self._error(f"it is no readable zip ({error})") from error
        found: dict[str, Place] = {}
        folders = {entry.filename.partition("/")[0] for entry in entries}
        if len(folders) != 1:
            raise self._error(f"it has {len(folders)} top folders instead of one")
        if folders & {"", ".", ".."}:
            raise self._error(f"its top folder {min(folders)!r} is no name")
        for entry in entries:
            name = entry.filename.partition("/")[2]
            if entry.compress_type != zipfile.ZIP_STORED or entry.compress_size != entry.file_size or entry.flag_bits & 1:
                raise self._error(f"its part {name[:80]!r} is compressed or locked")
            if name in found:
                raise self._error(f"its part {name[:80]!r} comes twice")
            found[name] = Place(self._data_start(entry), entry.file_size, entry.CRC)
        end = 0
        for name, place in sorted(found.items(), key=lambda item: (item[1].start, item[1].size)):
            if place.start < end or place.start + place.size > min(list_start, size):
                raise self._error(f"its part {name[:80]!r} lies over another part or outside the file")
            end = place.start + place.size
        return found

    def _data_start(self, entry: zipfile.ZipInfo) -> int:
        """Behind the local header, whose filling can have another length than the list at the end says."""
        inside = 0 <= entry.header_offset < os.fstat(self._file).st_size  # a 64-bit offset can be too large to ask for
        raw = os.pread(self._file, _LOCAL.size, entry.header_offset) if inside else b""
        if len(raw) != _LOCAL.size or not raw.startswith(b"PK\x03\x04"):
            raise self._error(f"its part {entry.filename[:80]!r} has no header of its own")
        *_, name_length, extra_length = _LOCAL.unpack(raw)
        return entry.header_offset + _LOCAL.size + name_length + extra_length

    def _match(self, parts: dict[str, Place]) -> dict[str, Place]:
        """Give each block its part of the zip, and leave none over."""
        found = {}
        for name, note in self._tensors.items():
            block = note.block
            place = parts.get(f"data/{block.name}")
            if place is None or place.size != _WIDE * block.count:
                raise self._error(f"the numbers of {name[:80]!r} are missing or have another size")
            found[block.name] = place
        left = parts.keys() - {f"data/{name}" for name in found} - _NOTES
        if left:
            raise self._error(f"its part {min(left)[:80]!r} belongs to no tensor")
        return found

    def _read(self, place: Place | None, name: str, most: int) -> bytearray:
        if place is None or place.size > most:
            raise self._error(f"{name[:80]!r} is missing or larger than {most} bytes")
        data = bytearray(place.size)
        view, done = memoryview(data), 0
        while done < place.size:
            count = os.preadv(self._file, [view[done:]], place.start + done)
            if not count:
                raise self._error(f"it ends inside {name[:80]!r}")
            done += count
        if zlib.crc32(data) != place.crc:
            raise self._error(f"the checksum of {name[:80]!r} is wrong, so its bytes are damaged")
        return data
