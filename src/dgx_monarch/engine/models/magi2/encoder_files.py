"""The published files of the text encoder, and a reader that stays some layers ahead of the work.

One layer's tensors lie spread over several files. They are read past the page
cache into one slot, where the GPU works with them without a copy. Chapter 16.
"""
from __future__ import annotations

import hashlib
import json
import os
import queue
import threading
import time
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from types import TracebackType
from typing import NamedTuple, NoReturn

import torch

from ....refusal import RefusalClass
from ....safetensors_header import (
    SafetensorsFileIdentity,
    SafetensorsHeader,
    SafetensorsHeaderError,
    TensorDescriptor,
    read_safetensors_header,
)
from ...api import Refusal
from ...parts.qwen.costs import layer_numbers
from ...parts.qwen.published import LIBRARY_PATTERN
from ...parts.qwen.sizes import LINEAR, TextSizes
from ...parts.qwen.text import ROOT
from ...parts.qwen.tokens import Tokenizer
from ...weights.buffers import ALIGN, LARGE_PAGE, BufferMemoryError, HostBuffer, round_up
from ...weights.reader import DirectFile, ReadError, ThreadReader

LAYERS = 62  # S-TEXT-1: MAGI-2 takes what layer 61 gives; the layers behind it are not read
TABLE = f"{ROOT}embed_tokens.weight"
READ_THREADS = 8
SAMPLE = 4096  # bytes from the middle of each matrix that go into the digest of the files
_TYPES = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32}
_BOTH = ("input_layernorm.weight", "post_attention_layernorm.weight", "mlp.gate_proj.weight", "mlp.up_proj.weight",
         "mlp.down_proj.weight")
_LINEAR = tuple(f"linear_attn.{name}" for name in (
    "in_proj_qkv.weight", "in_proj_z.weight", "in_proj_a.weight", "in_proj_b.weight", "conv1d.weight", "A_log",
    "dt_bias", "norm.weight", "out_proj.weight"))
_FULL = tuple(f"self_attn.{name}.weight" for name in ("q_proj", "k_proj", "v_proj", "o_proj", "q_norm", "k_norm"))


class TextRefused(ValueError):
    """The text stage cannot run, or not with this file. ``refusal`` is the record for a client."""

    def __init__(self, refusal: Refusal) -> None:
        super().__init__(refusal.reason)
        self.refusal = refusal


def refuse(code: str, reason: str) -> NoReturn:
    """Raise a refusal that no consent and no free memory would change."""
    raise TextRefused(Refusal(RefusalClass.PHYSICS, code, reason))


class Cut(NamedTuple):
    """A range of one file, on the grid of direct reads, and where it goes in the slot."""

    file: str
    start: int
    nbytes: int  # the last one of a file may end beyond it
    at: int


class Place(NamedTuple):
    """One tensor inside a slot."""

    at: int
    what: TensorDescriptor


@dataclass(frozen=True)
class LayerPlan:
    """What to read for one layer, and where each of its tensors then lies."""

    cuts: tuple[Cut, ...]
    places: dict[str, Place]
    nbytes: int


@dataclass
class ReadCounts:
    """Seconds and bytes of the reading. It runs beside the work, so its seconds do not add to those."""

    bytes: int = 0
    read_s: float = 0.0  # in reads
    buffers_s: float = 0.0  # getting memory for the slots
    waited_s: float = 0.0  # the work stood still for want of a layer


class EncoderFiles:
    """Opens the folder: sizes, tokenizer, headers and digests, and where each layer lies. It reads no layer yet."""

    def __init__(self, folder: Path, layers: int = LAYERS) -> None:
        self.folder, self.layers = folder, layers
        config, index = self._text("config.json"), self._text("model.safetensors.index.json")
        words = [self._text(name) for name in ("tokenizer.json", "tokenizer_config.json")]
        self.index_sha256 = hashlib.sha256(index).hexdigest()
        try:
            self.sizes = TextSizes.from_config(json.loads(config))
            self._files: dict[str, str] = {str(name): str(file) for name, file in json.loads(index)["weight_map"].items()}
            self.tokenizer = Tokenizer.from_files(folder, pattern=LIBRARY_PATTERN)
        except (ValueError, KeyError, TypeError, AttributeError) as error:
            refuse("encoder_other_model", f"The settings in {folder.name} are not those of the text encoder that this model "
                                          f"reads: {type(error).__name__} {error}. Use the published folder.")
        if len(self.sizes.kinds) < layers:
            refuse("encoder_other_model", f"The text encoder in {folder.name} has {len(self.sizes.kinds)} layers, and "
                                          f"this model takes what layer {layers - 1} gives. Use the published folder.")
        self.names = [self._names(layer) for layer in range(layers)]
        needed = [TABLE, *(name for names in self.names for name in names)]
        if missing := [name for name in needed if name not in self._files]:
            self._incomplete(f"its list of files does not name {missing[0]}", len(missing))
        self.headers = {file: self._header(file) for file in sorted({self._files[name] for name in needed})}
        if missing := [name for name in needed if name not in self.headers[self._files[name]].tensors]:
            self._incomplete(f"{self._files[missing[0]]} does not hold {missing[0]}", len(missing))
        self._check_shapes()
        self.plans = [self._plan(names) for names in self.names]
        self.slot_bytes = round_up(max(plan.nbytes for plan in self.plans), LARGE_PAGE)
        # A tensor that starts beside the grid of its type cannot be used where it lies, and is copied.
        self.copies = any(place.at % _TYPES[place.what.dtype].itemsize
                          for plan in self.plans for place in plan.places.values())
        self.files_sha256 = self._digest([config, index, *words], needed)

    def rows(self, numbers: torch.Tensor) -> torch.Tensor:
        """Read these rows of the token table, in this order, and nothing else of it."""
        what, file = self.tensor(TABLE), self._files[TABLE]
        wanted, places = numbers.cpu().unique(return_inverse=True)
        if len(wanted) and int(wanted[-1]) >= what.shape[0]:
            refuse("encoder_other_model", f"The tokenizer gives the number {int(wanted[-1])}, and the token table has "
                                          f"{what.shape[0]} rows. Use the tokenizer and the weights of one download.")
        size = what.nbytes // what.shape[0]
        found = bytearray(size * len(wanted))
        fd = self.open(file)
        try:
            for at, number in enumerate(wanted.tolist()):
                found[at * size : (at + 1) * size] = _pread(fd, file, what.start + number * size, size)
            self.check_same(file, fd)  # after the read, so that a change during it is seen
        finally:
            os.close(fd)
        return torch.frombuffer(found, dtype=_TYPES[what.dtype]).view(len(wanted), -1)[places]

    def tensor(self, name: str) -> TensorDescriptor:
        """Return type, shape and place of a tensor in its file."""
        return self.headers[self._files[name]].tensors[name]

    def check_same(self, file: str, fd: int) -> None:
        """Refuse a file that is not the one whose header was read."""
        if SafetensorsFileIdentity.from_stat(os.fstat(fd)) != self.headers[file].file_identity:
            refuse("encoder_file_changed", f"{file} was changed while the text encoder was in use. Wait until nothing writes "
                                           "to the folder, then start the job again.")

    def _names(self, layer: int) -> tuple[str, ...]:
        mine = _LINEAR if self.sizes.kinds[layer] == LINEAR else _FULL
        return tuple(f"{ROOT}layers.{layer}.{name}" for name in (*_BOTH, *mine))

    def _text(self, name: str) -> bytes:
        try:
            return (self.folder / name).read_bytes()
        except OSError as error:
            self._incomplete(f"{name} cannot be read ({error.strerror})")

    def _header(self, file: str) -> SafetensorsHeader:
        try:
            return read_safetensors_header(self.folder / file)
        except SafetensorsHeaderError as error:
            self._incomplete(str(error))

    def _incomplete(self, what: str, count: int = 1) -> NoReturn:
        more = f", and {count - 1:,} more are missing" if count > 1 else ""
        refuse("encoder_files_incomplete", f"The text encoder in {self.folder.name} is not complete: {what}{more}. "
                                           "Download or copy the folder again.")

    def open(self, file: str) -> int:
        """Open a file of the folder for small reads through the page cache."""
        try:
            fd = os.open(self.folder / file, os.O_RDONLY | os.O_CLOEXEC)
        except OSError as error:
            self._incomplete(f"{file} cannot be opened ({error.strerror})")
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_RANDOM)
        return fd

    def _check_shapes(self) -> None:
        sizes, table = self.sizes, self.tensor(TABLE)
        wrong = None if len(table.shape) == 2 and table.shape[1] == sizes.width else TABLE
        for layer, names in enumerate(self.names):
            whole = [self.tensor(name) for name in names]
            numbers = sum(each.nbytes // _TYPES[each.dtype].itemsize for each in whole
                          if len(each.shape) > 1 and each.dtype in _TYPES)
            if numbers != layer_numbers(sizes, sizes.kinds[layer]):
                wrong = wrong or f"layer {layer}"
        kinds = {self.tensor(name).dtype for names in self.names for name in names} | {table.dtype}
        if wrong or kinds - set(_TYPES):
            what = f"{wrong} has other sizes than its config.json says" if wrong else (
                f"it holds numbers of the type {', '.join(sorted(kinds - set(_TYPES)))}")
            refuse("encoder_other_model", f"The text encoder in {self.folder.name} is not the published one: {what}. Use the "
                                          "published folder in 16 bits.")

    def _plan(self, names: Iterable[str]) -> LayerPlan:
        """Join neighbours of one file into one read, and set the reads behind each other in the slot."""
        cuts: list[Cut] = []
        places = {}
        for file, start, name in sorted((self._files[name], self.tensor(name).start, name) for name in names):
            what = self.tensor(name)
            first, end = start // ALIGN * ALIGN, round_up(start + what.nbytes)
            last = cuts[-1] if cuts else None
            if last and last.file == file and first <= last.start + last.nbytes:
                cuts[-1] = last._replace(nbytes=max(last.nbytes, end - last.start))
            else:
                cuts.append(Cut(file, first, end - first, last.at + last.nbytes if last else 0))
            places[name] = Place(cuts[-1].at + start - cuts[-1].start, what)
        return LayerPlan(tuple(cuts), places, cuts[-1].at + cuts[-1].nbytes)

    def _digest(self, texts: list[bytes], needed: list[str]) -> str:
        """Return a digest over the small files, every header, and a sample of each matrix.

        The list and the headers of a retrained copy are those of the original, so
        numbers must go in as well. Samples find another set of weights. They are no
        proof that every byte of a copy arrived.
        """
        whole = hashlib.sha256()
        for text in texts:
            whole.update(hashlib.sha256(text).digest())
        for file, header in self.headers.items():
            fd = self.open(file)
            try:
                self.check_same(file, fd)
                whole.update(json.dumps([file, header.file_size]).encode())
                whole.update(hashlib.sha256(_pread(fd, file, 0, 8 + header.header_len)).digest())
                for name in needed:
                    what = self.tensor(name)
                    if self._files[name] == file and len(what.shape) > 1:
                        size = min(SAMPLE, what.nbytes)
                        whole.update(_pread(fd, file, what.start + (what.nbytes - size) // 2, size))
            finally:
                os.close(fd)
        return whole.hexdigest()


class LayersAhead:
    """Gives the weights of neighbouring layers, in order, while a thread reads the next ones into free slots.

    Names are asked for layer by layer. ``done`` waits for the kernels of the
    present layer and frees its slot, so no tensor of it may be used after that.
    """

    def __init__(self, encoder: EncoderFiles, layers: range, device: torch.device, slots: int, counts: ReadCounts) -> None:
        self._encoder, self._layers, self._device, self._counts = encoder, layers, device, counts
        self._most = slots
        self._ready: queue.Queue[tuple[int, HostBuffer] | BaseException] = queue.Queue()
        self._free: queue.Queue[HostBuffer | None] = queue.Queue()
        self._lock, self._reading, self._stop = threading.Lock(), True, threading.Event()
        self._made: list[HostBuffer] = []
        self._present: HostBuffer | None = None
        self._layer, self._arrived = layers.start - 1, 0.0
        self._tensors: dict[str, torch.Tensor] = {}
        self._thread = threading.Thread(target=self._run, name="engine-text-ahead", daemon=True)

    def __enter__(self) -> LayersAhead:
        self._thread.start()
        return self

    def __exit__(self, kind: type[BaseException] | None, error: BaseException | None, trace: TracebackType | None) -> None:
        self._stop.set()
        self._free.put(None)
        self._thread.join()  # nothing writes into the slots any more
        self._finish()
        self._tensors.clear()
        for buffer in self._made:
            buffer.free()

    def __getitem__(self, name: str) -> torch.Tensor:
        if name not in self._tensors:
            self._next(name)
        return self._tensors[name]

    def rows(self, name: str, numbers: torch.Tensor) -> torch.Tensor:
        """Return rows of the token table, which is read by rows and never as a whole."""
        if name != TABLE:
            raise ValueError(f"{name} is no table")
        before = time.perf_counter()
        found = self._encoder.rows(numbers)
        self._counts.waited_s += time.perf_counter() - before
        return found

    def done(self) -> float:
        """Finish with the present layer and return the seconds since it arrived."""
        self._finish()
        seconds = time.perf_counter() - self._arrived
        self._tensors.clear()
        buffer, self._present = self._present, None
        if buffer is not None:
            with self._lock:
                if self._reading:
                    self._free.put(buffer)
                else:
                    buffer.free()
        return seconds

    def _finish(self) -> None:
        if self._device.type == "cuda":
            torch.cuda.synchronize(self._device)

    def _next(self, name: str) -> None:
        """Wait for the layer behind the present one, which must be the one that ``name`` belongs to."""
        layer = self._layer + 1
        if layer not in self._layers or name not in self._encoder.plans[layer].places or self._present is not None:
            raise ValueError(f"{name} was asked for out of order, after layer {self._layer}")
        before = time.perf_counter()
        found = self._ready.get()
        if isinstance(found, BaseException):
            raise found
        self._arrived = time.perf_counter()
        self._counts.waited_s += self._arrived - before
        self._layer, self._present = found
        raw = self._present.tensor(str(self._device))
        for each, place in self._encoder.plans[layer].places.items():
            kind = _TYPES[place.what.dtype]
            part = raw[place.at : place.at + place.what.nbytes]
            part = part.clone() if place.at % kind.itemsize else part
            self._tensors[each] = part.view(kind).view(place.what.shape)

    def _run(self) -> None:
        files: dict[str, DirectFile] = {}
        reader = ThreadReader(READ_THREADS)
        try:
            for layer in self._layers:
                buffer = self._slot()
                if buffer is None:
                    return
                before = time.perf_counter()
                for cut in self._encoder.plans[layer].cuts:
                    if cut.file not in files:
                        files[cut.file] = DirectFile(self._encoder.folder / cut.file)
                    self._fill(reader, files[cut.file], cut, buffer)
                self._counts.read_s += time.perf_counter() - before
                self._ready.put((layer, buffer))
        except ReadError as error:
            self._ready.put(_reading_failed(error))
        except BufferMemoryError as error:
            self._ready.put(_no_memory(error, self._encoder.slot_bytes))
        except BaseException as error:
            self._ready.put(error)
        finally:
            reader.close()
            for file in files.values():
                file.close()
            with self._lock:
                self._reading = False
                while not self._free.empty():
                    if (spare := self._free.get()) is not None:
                        spare.free()

    def _slot(self) -> HostBuffer | None:
        """Return a free slot, a new one while there may be more, or None when the reading is to end."""
        if self._stop.is_set():
            return None
        if self._free.empty() and len(self._made) < self._most:
            before = time.perf_counter()
            memory = "registered" if self._device.type == "cuda" else "system"
            self._made.append(HostBuffer(self._encoder.slot_bytes, memory))
            self._counts.buffers_s += time.perf_counter() - before
            return self._made[-1]
        return self._free.get()

    def _fill(self, reader: ThreadReader, file: DirectFile, cut: Cut, buffer: HostBuffer) -> None:
        end = min(cut.start + cut.nbytes, file.nbytes)
        whole = end // ALIGN * ALIGN - cut.start
        if whole:
            reader.read(file, cut.start, buffer.address + cut.at, whole, self._stop.is_set)
        if rest := end % ALIGN:  # the end of a file is off the grid, and direct reads do not reach it
            fd = self._encoder.open(cut.file)
            try:
                buffer.view()[cut.at + whole : cut.at + whole + rest] = _pread(fd, cut.file, end - rest, rest)
            finally:
                os.close(fd)
        self._encoder.check_same(cut.file, file.fd)  # after the read, so that a change during it is seen
        self._counts.bytes += end - cut.start


def _reading_failed(error: Exception) -> TextRefused:
    return TextRefused(Refusal(
        RefusalClass.PHYSICS, "encoder_unreadable",
        f"A layer of the text encoder could not be read: {error}. Keep the folder on a local drive that takes direct "
        "reads, and copy it again if the file is damaged."))


def _no_memory(error: Exception, needed: int) -> TextRefused:
    return TextRefused(Refusal(
        RefusalClass.CAPACITY, "text_memory_short",
        f"This machine gave no memory for a layer of the text encoder, {needed / 2**30:.2f} GiB: {error}. End other "
        "programs on this machine, or let the text stage take less, so that it holds fewer layers at once.",
        None, needed))


def _pread(fd: int, file: str, start: int, size: int) -> bytes:
    found = b""
    while len(found) < size:
        more = os.pread(fd, size - len(found), start + len(found))
        if not more:
            refuse("encoder_files_incomplete", f"{file} ends {size - len(found):,} bytes early. Copy it again.")
        found += more
    return found
