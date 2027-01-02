"""The weights of a published set as a ``BankSource``: read when asked for, unpacked by the plain readers.

Nothing is kept between two requests but the memory: that of the reads, and that
of the expert heads that were given back. So the source is slow and small: one
expert head needs its packed bytes, its answer and the work of a few experts.
"""
from __future__ import annotations

import os
import threading
from collections.abc import Mapping
from pathlib import Path
from types import TracebackType
from typing import NamedTuple

import torch

from ...formats.checks import MARKER
from ...formats.reader import Landing, Reader
from ...formats.refusals import refuse_damaged
from ...loop.contract import FusedExpertHead
from ...weights.buffers import ALIGN, HostBuffer, round_up
from ...weights.reader import DirectFile, ReadError, ThreadReader
from .published_set import Found, Place, PublishedSet, open_set
from .sheet import Magi2Sheet
from .tensors import BANK, layer_name
from .unpacked import UnpackedBank

# How the bytes of each stored type are handed to a reader. FP8 numbers stay bytes: the readers take them apart.
_TYPES = {
    "U8": torch.uint8, "I8": torch.int8, "F8_E4M3": torch.uint8, "I16": torch.int16, "I32": torch.int32,
    "U32": torch.uint32, "I64": torch.int64, "F16": torch.float16, "BF16": torch.bfloat16, "F32": torch.float32,
}
_LANDS = {"FP32": torch.float32, "BF16": torch.bfloat16}
_THREADS = 8  # reads at a time
_AT_ONCE = 16  # experts unpacked at a time; it bounds the memory and changes no number


class _Cut(NamedTuple):
    """Some bytes of a file."""

    file: Path
    start: int
    nbytes: int


class PublishedWeights:
    """A folder of published weight files. Opening it checks the whole set and may refuse.

    Answers lie on ``device``, FP32 or BF16 as in the original files. They are
    unpacked there too, from the same bytes by the same reader. Close it, or use
    it in a ``with`` block. Several threads may ask; they are served in turn.
    """

    def __init__(self, folder: str | os.PathLike[str], sheet: Magi2Sheet | None = None,
                 device: str | torch.device = "cpu") -> None:
        self._sheet = sheet or Magi2Sheet()
        self._set = open_set(folder, self._sheet)
        self._device = torch.device(device)
        self._lock = threading.Lock()
        self._files: dict[Path, DirectFile] = {}
        self._backend = ThreadReader(_THREADS)
        self._buffer: HostBuffer | None = None
        self._bytes = torch.empty(0, dtype=torch.uint8)
        self._free: list[FusedExpertHead] = []
        self._closed = False

    @property
    def identity(self) -> str:
        """A digest of the headers, the file sizes and the readers."""
        return self._set.identity

    @property
    def files(self) -> PublishedSet:
        """The checked set, for who reads the same files in another way."""
        return self._set

    @property
    def forms(self) -> Mapping[str, str]:
        """The format of every tensor, by name."""
        return {name: found.form for name, found in self._set.tensors.items()}

    @property
    def kept_bytes(self) -> int:
        """The expert heads that were given back. Their memory waits for the next one, and plain maths need only one."""
        return sum(part.nbytes for bank in self._free for part in bank)

    def __getitem__(self, name: str) -> torch.Tensor:
        """Return a tensor that is not part of an expert bank. It is read and unpacked anew each time."""
        found = self._set.tensors[name]
        if found.facts.part == BANK:
            raise KeyError(f"{name} is an expert bank; ask for some heads of it with bank()")
        with self._lock:
            if found.reader is None:
                return self._plain(found).view(found.facts.asked)
            planes = self._load({part: _all(place) for part, place in found.parts.items()}, found.parts)
            card = found.reader.card
            # A reader counts experts on the first axis. A table for the whole matrix has no such axis.
            planes = {part: plane[None] if part in card.planes and card.planes[part].by_expert else plane
                      for part, plane in planes.items()}
            matrix = self._unpack(found, found.reader, planes, range(1))[0]
            return matrix.to(_LANDS[found.facts.stored]).reshape(found.facts.asked)

    def bank(self, layer: int, heads: range) -> UnpackedBank:
        """Lend some heads of one layer. They are read and unpacked one at a time, all into the same memory."""
        return UnpackedBank(layer, heads, self.fused_expert_head, self.give_back)

    def fused_expert_head(self, layer: int, head: int) -> FusedExpertHead:
        """Return the experts of one head of one layer, in memory that ``give_back`` takes again."""
        if not 0 <= head < self._sheet.expert_heads:
            raise IndexError(f"head {head} is not one of {self._sheet.expert_heads}")
        experts = range(head * self._sheet.experts, (head + 1) * self._sheet.experts)
        banks = [self._set.tensors[layer_name(layer, f"mlp.moe_mlp.{part}")] for part in ("W_gate_up", "W_down")]
        with self._lock:
            self._need_open()
            bank = self._free.pop() if self._free else FusedExpertHead(*(
                torch.empty((len(experts), *found.facts.shape[1:]), dtype=_LANDS[found.facts.stored],
                            device=self._device) for found in banks))
            for found, out in zip(banks, bank, strict=True):
                self._fill(found, experts, out)
        return bank

    def give_back(self, bank: FusedExpertHead) -> None:
        """Take the memory of a head again. The next head overwrites it, so nothing may use it any more."""
        with self._lock:
            if any(bank.gate_up is free.gate_up for free in self._free):
                raise ValueError("this expert head was given back already")
            if not self._closed:
                self._free.append(bank)

    def close(self) -> None:
        """Close the files and free the memory of the reads. Tensors that were given out stay valid."""
        with self._lock:
            self._closed = True
            self._backend.close()
            for file in self._files.values():
                file.close()
            self._files.clear()
            self._free.clear()
            self._drop_buffer()

    def __enter__(self) -> PublishedWeights:
        return self

    def __exit__(self, kind: type[BaseException] | None, error: BaseException | None,
                 trace: TracebackType | None) -> None:
        self.close()

    def _plain(self, found: Found) -> torch.Tensor:
        """An FP32 tensor as it is stored."""
        stored = self._load({part: _all(place) for part, place in found.parts.items()}, found.parts)["weight"]
        if not bool(torch.isfinite(stored).all()):
            refuse_damaged(found.name, "finite numbers", "a number that is not finite",
                           file=found.parts["weight"].file.name)
        return stored.to(self._device, copy=True)  # the next read overwrites the bytes

    def _fill(self, found: Found, experts: range, out: torch.Tensor) -> None:
        """Unpack some experts of a bank, a few at a time."""
        reader = found.reader
        if reader is None:
            raise TypeError(f"{found.name} has no reader")
        planes = reader.card.planes
        by_expert = {part for part in found.parts if part in planes and planes[part].by_expert}
        # Only a card that explains every part says which bytes belong to an expert. Else the reader gets all of them.
        cut = bool(by_expert) and set(found.parts) - {MARKER} <= set(planes)
        for part in by_expert if cut else ():
            if found.parts[part].entry.shape[:1] != found.facts.shape[:1]:
                refuse_damaged(f"{found.name}.{part}", f"{found.facts.shape[0]} experts on the first axis",
                               f"{list(found.parts[part].entry.shape)}", file=found.parts[part].file.name)
        cuts = {part: _some(place, experts) if cut and part in by_expert else _all(place)
                for part, place in found.parts.items()}
        loaded = self._load(cuts, found.parts)
        for start in range(0, len(experts), _AT_ONCE):
            some = range(start, min(start + _AT_ONCE, len(experts)))
            if cut:
                few = {part: plane[some.start:some.stop] if part in by_expert else plane
                       for part, plane in loaded.items()}
                out[some.start:some.stop] = self._unpack(found, reader, few, range(len(some)))
            else:
                places = range(experts.start + some.start, experts.start + some.stop)
                out[some.start:some.stop] = self._unpack(found, reader, loaded, places)

    def _unpack(self, found: Found, reader: Reader, planes: Mapping[str, torch.Tensor], experts: range) -> torch.Tensor:
        """Run the plain reader where the answer shall lie, and check the size of what it gives.

        The answer is FP32. Whoever keeps it as BF16 rounds once, S-FMT-11.
        """
        with self._device:  # the tables that a reader makes for itself go there too
            landing: Landing = reader.slow({part: plane.to(self._device) for part, plane in planes.items()}, experts)
            if landing.numbers.shape != (len(experts), *found.facts.shape[-2:]):
                refuse_damaged(found.name, f"a matrix of {list(found.facts.shape[-2:])}",
                               f"{list(landing.numbers.shape[1:])}", file=found.parts[next(iter(found.parts))].file.name)
            return landing.weight()

    def _load(self, cuts: Mapping[str, _Cut], places: Mapping[str, Place]) -> dict[str, torch.Tensor]:
        """Read the cuts into the one buffer and view each with its type and shape. The next call overwrites them."""
        self._need_open()
        starts, size = {}, 0
        for part, cut in cuts.items():
            starts[part] = size
            size += round_up(cut.start % ALIGN + cut.nbytes)
        self._need_buffer(size)
        self._need_unchanged(cuts)
        for part, cut in cuts.items():
            self._read(cut, starts[part])
        self._need_unchanged(cuts)  # so no byte of this answer was written after the headers were read
        found = {}
        for part, cut in cuts.items():
            entry = places[part].entry
            begin = starts[part] + cut.start % ALIGN
            raw = self._bytes[begin:begin + cut.nbytes]
            kind = _TYPES.get(entry.dtype)
            if kind is None:
                refuse_damaged(part, f"one of the types {', '.join(_TYPES)}", entry.dtype, file=cut.file.name)
            if begin % kind.itemsize:
                raw = raw.clone()  # numbers must start on a multiple of their size
            whole = cut.nbytes == entry.nbytes
            found[part] = raw.view(kind).reshape(entry.shape if whole else (-1, *entry.shape[1:]))
        return found

    def _read(self, cut: _Cut, at: int) -> None:
        """Fill the buffer from ``at`` with the blocks that hold the cut."""
        if self._buffer is None or not cut.nbytes:
            return
        file = self._file(cut.file)
        first, last = cut.start // ALIGN * ALIGN, round_up(cut.start + cut.nbytes)
        whole = min(last, file.nbytes // ALIGN * ALIGN)
        if whole > first:
            self._backend.read(file, first, self._buffer.address + at, whole - first)
        if last > whole:  # the last block of a file is not full, and the drive says how much there was
            begin = max(first, whole)
            got = os.preadv(file.fd, [self._buffer.view()[at + begin - first:at + last - first]], begin)
            if got < cut.start + cut.nbytes - begin:
                raise ReadError(f"`{cut.file.name}` ended early at {begin + got}")

    def _need_unchanged(self, cuts: Mapping[str, _Cut]) -> None:
        for path in {cut.file for cut in cuts.values()}:
            if not self._set.is_unchanged(path):
                refuse_damaged("header", "the file that was checked", "a file that has changed since", file=path.name)

    def _file(self, path: Path) -> DirectFile:
        """Open a file once."""
        if path not in self._files:
            self._files[path] = DirectFile(path)
        return self._files[path]

    def _need_open(self) -> None:
        if self._closed:
            raise ValueError("these weights were closed")

    def _need_buffer(self, size: int) -> None:
        if self._buffer is None or self._buffer.nbytes < size:
            self._drop_buffer()
            self._buffer = HostBuffer(max(size, ALIGN), "system")  # read once and copied from, also without a GPU
            self._bytes = self._buffer.tensor()

    def _drop_buffer(self) -> None:
        self._bytes = torch.empty(0, dtype=torch.uint8)
        if self._buffer is not None:
            self._buffer.free()
            self._buffer = None


def _all(place: Place) -> _Cut:
    return _Cut(place.file, place.entry.start, place.entry.nbytes)


def _some(place: Place, experts: range) -> _Cut:
    """The bytes of some experts: the first axis counts them."""
    each = place.entry.nbytes // place.entry.shape[0]
    return _Cut(place.file, place.entry.start + experts.start * each, len(experts) * each)
