"""Reads fills ahead of the GPU, in the order of the plan.

One thread reads, and its backend keeps several reads at the drive at once. The
caller takes each fill in the same order, queues its kernels and releases it.
Whatever goes wrong on the way ends the clip with one error in the caller's
thread: the next ``take`` raises it, and so does every later one until ``start``
begins another clip.

``_turn`` guards everything that both threads use. Whoever holds it may ask the
pool for its own lock, and never the other way round.
"""
from __future__ import annotations

import ctypes
import os
import threading
import time
from collections import deque
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, NoReturn

from .buffers import ALIGN, HostBuffer
from .fills import Cut, Fill
from .reader import Backend, DirectFile, ReadError
from .slots import Lease, SlotError, SlotPool

WAIT_LIMIT_S = 120.0  # far above any read that still goes on; a longer wait means that something stands still
_FILE_CLOCK = 5  # CLOCK_REALTIME_COARSE of Linux, which stamps files and moves every few milliseconds only

_Key = tuple[int, int]  # layer, part

# What the reader is at, as the end of the sentence about a wait that took too long.
_AT_SLOTS = "no slot came free, because the GPU is not done with the fills before it"
_AT_ORDER = "the order of the clip does not say what comes next"
_AT_DRIVE = "the drive has not delivered it. Look at the drive and at what else uses it"


def _name(*keys: _Key) -> str:
    return ", ".join(f"layer {layer} part {part}" for layer, part in keys)


def _next_tick_ns() -> int:
    """Wait until the clock of the files has passed now. Files changed so far are older than the answer, later ones not."""
    called = time.time_ns()
    while (tick := time.clock_gettime_ns(_FILE_CLOCK)) <= called:
        time.sleep(0.0002)
        called = min(called, time.time_ns())  # somebody may set the clock back
    return tick


@dataclass(frozen=True)
class FillCounts:
    """What the reading of one clip came to. Bytes are those that left the drive, whole blocks included.

    ``waited_s`` is how long ``take`` held up its caller. ``waited_for_slot_s``
    is the share of it in which the drive had no slot to read into, because the
    GPU was not done with any. The rest was the drive's.
    """

    fills_read: int = 0
    bytes_read: int = 0
    waited_s: float = 0.0
    waited_for_slot_s: float = 0.0
    longest_wait_s: float = 0.0
    longest_wait_for: _Key | None = None


class _Source:
    """An open file, and what it looked like when it was opened.

    The time in the stamp is the system's own of the last change to the file. A
    program that writes can set the other one back.
    """

    def __init__(self, path: Path, began_ns: int) -> None:
        self._path = path
        self.file = DirectFile(path)
        found = os.fstat(self.file.fd)
        self._stamp = self._stamp_of(found)
        if found.st_ctime_ns >= began_ns:
            self.file.close()
            self._refuse()

    def check(self) -> None:
        """Refuse a file that is no longer the one that was opened."""
        try:
            now = self._stamp_of(os.stat(self._path))
        except OSError:
            now = None
        if now != self._stamp:
            self._refuse()

    def _refuse(self) -> NoReturn:
        raise ReadError(f"{self._path.name} was changed while the model was in use. Its weights would mix old and new "
                        "bytes. Open the model again and start the clip from the beginning")

    @staticmethod
    def _stamp_of(found: os.stat_result) -> tuple[int, ...]:
        return found.st_dev, found.st_ino, found.st_size, found.st_ctime_ns


@dataclass
class _Kept:
    """A fill that stays. Its slot is set aside before ``cuts`` says that all of it has arrived, in this clip or a later one."""

    lease: Lease
    cuts: tuple[Cut, ...] | None = None
    clip: _Clip | None = None  # the last clip whose order named it
    taken: bool = False
    open: int = 0  # how often it was taken and not released yet
    streams: list[Any] = field(default_factory=list)


@dataclass
class _Entry:
    """One entry of the order that the reader has come to and the caller has not taken."""

    key: _Key
    kept: bool
    lease: Lease | None = None  # of a fill that does not stay
    claimed_at: float | None = None
    ready: bool = False


class _Clip:
    """Everything that ends with a clip."""

    def __init__(self, order: Iterator[Fill], kept: frozenset[_Key], room: int) -> None:
        self.order, self.kept = order, kept
        self.room = room  # slots for the fills that do not stay
        self.ahead: deque[_Entry] = deque()
        self.recent: deque[_Key] = deque(maxlen=max(0, room - 1))
        self.named = 0
        self.stage = _AT_SLOTS
        self.complete = False  # the reader is through with the order
        self.over = threading.Event()
        self.error: BaseException | None = None
        self.thread: threading.Thread | None = None


class FillStream:
    """One thread that fills slots, for one clip after the other.

    The stream and its pool live as long as the model does, and so do the kept
    fills. Each clip brings its own order. ``start``, ``take`` and ``release``
    belong to one thread; ``stop`` may come from any.

    The pool needs a slot for every kept fill and, beside them, those that the
    other fills take turns in. ``wait_limit_s`` bounds every wait of ``take``.
    """

    def __init__(self, backend: Backend, pool: SlotPool) -> None:
        """Take over a reader and a pool. Nothing is read before ``start``, and ``stop`` closes both."""
        self.wait_limit_s = WAIT_LIMIT_S
        self._backend, self._pool = backend, pool
        self._turn = threading.Condition()
        self._sources: dict[Path, _Source] = {}
        self._kept: dict[_Key, _Kept] = {}
        self._held: dict[_Key, Lease] = {}  # taken and not released, without the kept ones
        self._clip: _Clip | None = None
        self._counts = FillCounts()
        self._began_ns: int | None = None  # when the first clip began; no file may be younger
        self._stopped = False

    @property
    def counts(self) -> FillCounts:
        """The counters of the clip that was started last. They stay until the next one begins."""
        with self._turn:
            return self._counts

    def start(self, order: Iterator[Fill], kept: frozenset[_Key]) -> None:
        """Begin to read a clip's fills. ``kept`` names those that stay in memory, as (layer, part).

        A kept fill that is there already is not read again, and one that is no
        longer named gives its slot back. Nothing is read after the last entry of
        ``order``. Every lease of the clip before is released by then, except for
        kept fills. What that clip left unread or untaken is dropped, as when it
        was cancelled in the middle.

        ``order`` runs in the reading thread. A fill that does not stay may come
        again only after as many others as there are slots to take turns in.
        A weight file must stay as it was when the first clip began.
        """
        self._end_clip()
        with self._turn:
            if self._stopped:
                raise SlotError("this stream was stopped for good; make a new one")
            if self._held:
                raise SlotError(f"the clip before still holds {_name(*self._held)}; release that before the next one starts")
            if len(kept) > len(self._pool):
                raise SlotError(f"{len(kept)} fills cannot stay in {len(self._pool)} slots; keep fewer layers")
            for key in sorted(self._kept.keys() - kept):
                self._give_back(key)
            self._began_ns = self._began_ns or _next_tick_ns()
            clip = _Clip(order, kept, len(self._pool) - len(kept))
            clip.thread = threading.Thread(target=self._run, args=(clip,), name="engine-fills", daemon=True)
            clip.thread.start()
            self._clip, self._counts = clip, FillCounts()

    def take(self, layer: int, part: int) -> Lease:
        """Claim a fill for the GPU; ``pool.buffer(lease)`` is its memory.

        It is the only place where the CPU may wait for the drive.
        """
        key, arrived = (layer, part), time.monotonic()
        with self._turn:
            clip = self._clip
            if clip is None:
                raise SlotError(f"{_name(key)} was asked for while no clip runs; call start first")
            self._wait(clip, key, arrived, lambda: bool(clip.ahead) or clip.complete)
            if not clip.ahead:
                self._fail(clip, SlotError(f"{_name(key)} was asked for after the last of {clip.named} fills in the order"))
            entry = clip.ahead[0]
            if entry.key != key:
                self._fail(clip, SlotError(f"{_name(key)} was asked for, but {_name(entry.key)} is next in the order; "
                                           "take the fills as the plan names them"))
            if not entry.kept:
                self._check_held(clip, key)
            waited = self._wait(clip, key, arrived, lambda: entry.ready)
            lease = self._claim(entry)
            clip.ahead.popleft()
            self._turn.notify_all()
            if waited:
                self._count_wait(entry, arrived)
            return lease

    def release(self, lease: Lease, *streams: Any) -> None:
        """Hand a slot back once its last kernel is queued on ``streams``. For a kept fill it does nothing.

        It remembers the streams of a kept fill, for the day when that one gives its slot back.
        """
        with self._turn:
            kept = next((each for each in self._kept.values() if each.lease == lease), None)
            if kept is None:
                self._pool.release(lease, *streams)
                self._held = {key: held for key, held in self._held.items() if held != lease}
                return
            if not streams:
                raise SlotError("name the streams that used the slot, also for a fill that stays")
            if not kept.open:
                name = _name(*(key for key, each in self._kept.items() if each is kept))
                raise SlotError(f"{name} was released more often than it was taken; release each use once")
            kept.open -= 1
            kept.streams.extend(stream for stream in streams if stream not in kept.streams)

    def stop(self) -> None:
        """End the reading for good, with the life of the model and not of a clip.

        When this returns, nothing writes into the slots any more, and the
        backend, its threads and the files are closed. The memory of the slots
        belongs to whoever made it; it is freed once the GPU is idle.
        """
        with self._turn:
            self._stopped = True
        self._end_clip()
        with self._turn:  # a second thread that stops waits here until everything is closed
            self._pool.close()
            self._backend.close()
            for source in self._sources.values():
                source.file.close()
            self._sources.clear()

    # The caller's side

    def _check_held(self, clip: _Clip, key: _Key) -> None:
        """Refuse what could never arrive, because the caller itself holds the slots it needs."""
        if key in self._held:
            self._fail(clip, SlotError(f"{_name(key)} was asked for again before it was released"))
        if len(self._held) >= clip.room:
            self._fail(clip, SlotError(
                f"no slot is left for {_name(key)}: {len(clip.kept)} of {len(self._pool)} slots keep their fills and "
                f"the caller holds {_name(*self._held)}. Release a fill first, or give the pool more slots"))

    def _claim(self, entry: _Entry) -> Lease:
        if not entry.kept:
            lease = self._pool.take(entry.key, 0)
            self._held[entry.key] = lease
            return lease
        kept = self._kept[entry.key]
        if not kept.taken:
            self._pool.take(entry.key, 0)
            kept.taken = True
        kept.open += 1
        return kept.lease

    def _wait(self, clip: _Clip, key: _Key, arrived: float, look: Callable[[], bool]) -> bool:
        """Wait for the reader, and return whether that was needed. What ended the clip comes before what is there."""
        waited = False
        while True:
            if clip.error is not None:
                raise type(clip.error)(str(clip.error)) from (clip.error.__cause__ or clip.error)
            if clip.over.is_set():
                raise SlotError(f"the clip was ended while {_name(key)} was asked for")
            if look():
                return waited
            left = arrived + self.wait_limit_s - time.monotonic()
            if left <= 0:
                self._fail(clip, self._too_late(clip, key))
            waited = True
            self._turn.wait(left)

    def _too_late(self, clip: _Clip, key: _Key) -> ReadError | SlotError:
        kind = ReadError if clip.stage == _AT_DRIVE else SlotError
        return kind(f"waited {self.wait_limit_s:g} s for {_name(key)}: {clip.stage}")

    def _count_wait(self, entry: _Entry, arrived: float) -> None:
        waited = time.monotonic() - arrived
        for_slot = min(max(0.0, (entry.claimed_at or 0.0) - arrived), waited)
        counts = self._counts
        self._counts = replace(counts, waited_s=counts.waited_s + waited,
                               waited_for_slot_s=counts.waited_for_slot_s + for_slot)
        if waited > counts.longest_wait_s:
            self._counts = replace(self._counts, longest_wait_s=waited, longest_wait_for=entry.key)

    def _fail(self, clip: _Clip, error: BaseException) -> NoReturn:
        """End the clip with ``error``, here in the caller's thread."""
        clip.error = type(error)(str(error))  # a copy: what is raised holds the caller's frames, and those hold tensors
        clip.over.set()
        self._turn.notify_all()
        self._pool.wake()
        raise error

    def _end_clip(self) -> None:
        """End the clip, if there is one. Afterwards nothing is read, and only kept fills and held leases have slots."""
        with self._turn:
            clip = self._clip
            if clip is None or clip.thread is None:
                return
            clip.over.set()
            self._turn.notify_all()
            self._pool.wake()
        clip.thread.join()  # a read in flight ends first
        with self._turn:
            if self._clip is not clip:
                return
            self._clip = None
            for entry in clip.ahead:
                if entry.lease is not None:
                    self._pool.drop(entry.lease)

    def _give_back(self, key: _Key) -> None:
        """Free the slot of a kept fill, after the last kernel that used it."""
        kept = self._kept[key]
        if kept.open:
            raise SlotError(f"{_name(key)} no longer stays, but it was taken and not released. Release it with the "
                            "streams that used it, so that its slot is not filled under a running kernel")
        if kept.taken:
            self._pool.release(kept.lease, *kept.streams)
        else:
            self._pool.drop(kept.lease)
        del self._kept[key]

    # The reader's side

    def _run(self, clip: _Clip) -> None:
        try:
            # First of all every kept fill gets its slot, so that the others can never take it.
            for key in sorted(clip.kept - self._kept.keys()):
                self._reserve(clip, key)
            while (fill := self._next(clip)) is not None:
                self._bring(clip, fill)
            with self._turn:
                clip.complete = True
                self._turn.notify_all()
        except BaseException as error:
            with self._turn:
                if not clip.over.is_set():  # otherwise this error is only the echo of the end
                    known = isinstance(error, (ReadError, SlotError))
                    clip.error = error if known else SlotError(
                        f"the reader of the fills failed: {type(error).__name__}: {error}")
                    if not known:
                        clip.error.__cause__ = error
                    clip.over.set()
                    self._turn.notify_all()

    def _reserve(self, clip: _Clip, key: _Key) -> None:
        lease = self._pool.begin_read(key, stopped=clip.over.is_set)
        with self._turn:
            self._kept[key] = _Kept(lease)

    def _next(self, clip: _Clip) -> Fill | None:
        """Return the next fill of the order, once the caller is near enough, and None after the last one."""
        with self._turn:
            # As many entries as there are slots always hold enough fills to read, and no order is too long for it.
            self._turn.wait_for(lambda: len(clip.ahead) < len(self._pool) or clip.over.is_set())
            if clip.over.is_set():
                raise SlotError("the clip was ended")
        clip.stage = _AT_ORDER
        try:
            fill = next(clip.order, None)
        except Exception as error:
            raise SlotError(f"the order of the clip failed behind {clip.named} fills: {error}") from error
        clip.named += fill is not None
        clip.stage = _AT_SLOTS
        return fill

    def _bring(self, clip: _Clip, fill: Fill) -> None:
        """Promise one fill to the caller, then see to it that it is there."""
        key = (fill.layer, fill.part)
        entry = _Entry(key, key in clip.kept)
        if not entry.kept:
            self._check_turns(clip, key)
        with self._turn:
            clip.ahead.append(entry)
            self._turn.notify_all()
        needed = True
        if entry.kept:
            needed = not self._is_there(clip, fill)
            lease = self._kept[key].lease
        else:
            lease = self._pool.begin_read(key, stopped=clip.over.is_set)
            with self._turn:
                entry.lease = lease
        entry.claimed_at, clip.stage = time.monotonic(), _AT_DRIVE
        if needed:
            self._read(clip, fill, lease)
            self._pool.finish_read(lease)
        with self._turn:
            if entry.kept:
                self._kept[key].cuts = fill.cuts
            entry.ready = True
            self._turn.notify_all()

    def _check_turns(self, clip: _Clip, key: _Key) -> None:
        if clip.room < 1:
            raise SlotError(f"no slot is left for {_name(key)}: all {len(self._pool)} keep their fills. "
                            "Keep fewer layers, or give the pool more slots")
        if key in clip.recent:
            raise SlotError(f"the order names {_name(key)} again before it can be released: {clip.room} slots are read "
                            "ahead further than that. Use fewer slots, or keep the fill in memory")
        clip.recent.append(key)

    def _is_there(self, clip: _Clip, fill: Fill) -> bool:
        """Whether a kept fill needs no read. One that was cut in another way since gives up its slot and is read again."""
        key = (fill.layer, fill.part)
        with self._turn:
            kept = self._kept[key]
            if kept.cuts is not None and kept.cuts != fill.cuts:
                if kept.clip is clip:
                    raise SlotError(f"the order names {_name(key)} twice with other bytes; it can stay with one only")
                self._give_back(key)
        if key not in self._kept:
            self._reserve(clip, key)
            kept = self._kept[key]
        seen, kept.clip = kept.clip, clip
        if kept.cuts is not None and seen is not clip:
            for cut in fill.cuts:
                self._source(cut.file).check()
        return kept.cuts is not None

    def _source(self, path: Path) -> _Source:
        if path not in self._sources:
            self._sources[path] = _Source(path, self._began_ns or 0)
        return self._sources[path]

    def _read(self, clip: _Clip, fill: Fill, lease: Lease) -> None:
        """Fill the slot. The files are looked at before and after, so bytes of a changed file never count as read."""
        name = _name((fill.layer, fill.part))
        buffer: HostBuffer = self._pool.buffer(lease)
        if fill.slot_bytes > buffer.nbytes:
            raise ReadError(f"{name} needs a slot of {fill.slot_bytes} bytes and this one has {buffer.nbytes}; "
                            "make the slots as large as the largest fill")
        sources = {cut.file: self._source(cut.file) for cut in fill.cuts}
        try:
            for source in sources.values():
                source.check()
            nbytes = sum(self._read_cut(clip, sources[cut.file].file, cut, buffer.address) for cut in fill.cuts)
        except (ReadError, OSError) as error:
            for source in sources.values():
                source.check()  # a file that was changed is the reason, whatever the read says
            raise ReadError(f"{name} could not be read: {error}") from error
        for source in sources.values():
            source.check()
        with self._turn:
            counts = self._counts
            self._counts = replace(counts, fills_read=counts.fills_read + 1, bytes_read=counts.bytes_read + nbytes)

    def _read_cut(self, clip: _Clip, file: DirectFile, cut: Cut, slot: int) -> int:
        """Read the blocks of one plane and return how many bytes came. Behind the end of the file nothing comes."""
        if cut.start + cut.nbytes > file.nbytes:
            raise ReadError(f"{cut.file.name} ends at byte {file.nbytes} and the plane at byte {cut.start + cut.nbytes}. "
                            "The file is not complete; get it again")
        start, at, nbytes = cut.blocks
        whole = min(nbytes, file.nbytes // ALIGN * ALIGN - start)
        if whole > 0:
            self._backend.read(file, start, slot + at, whole, clip.over.is_set)
        return whole if whole == nbytes else whole + _read_last_block(file, slot + at + whole)


def _read_last_block(file: DirectFile, address: int) -> int:
    """Read the piece of a block that a file ends with. A direct read asks for the whole block and gets that piece."""
    wanted = file.nbytes % ALIGN
    target = memoryview((ctypes.c_ubyte * ALIGN).from_address(address)).cast("B")
    count = os.preadv(file.fd, [target], file.nbytes - wanted)
    if count != wanted:
        raise ReadError(f"{count} bytes came from the end of the file instead of {wanted}")
    return count
