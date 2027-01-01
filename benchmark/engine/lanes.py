"""Lanes that keep the drive, the GPU and the cable busy, each on a thread of its own."""
from __future__ import annotations

import threading
import time
from collections.abc import Sequence
from typing import Any

import torch

from dgx_monarch.engine.weights.buffers import HostBuffer
from dgx_monarch.engine.weights.reader import Backend, DirectFile, LayerStream, Piece, ReadSample
from dgx_monarch.engine.weights.slots import SlotPool

GROUP = 10  # products, or exchanges, per sample


class _Passed:
    """The event of a slot that no kernel has used."""

    def query(self) -> bool:
        return True


def no_kernel_event(stream: object) -> _Passed:
    """An event source for runs that only read. Never use it where a kernel touches a slot."""
    return _Passed()


def layer_pieces(file_bytes: int, layer_bytes: int, most: int | None = None, again: bool = False) -> list[Piece]:
    """Cut a file into layers; a rest shorter than a layer is left out.

    With ``again`` a file with fewer than ``most`` layers is read from its front once more.
    """
    count = file_bytes // layer_bytes
    if not count or (most is not None and count < most and not again):
        raise ValueError(f"the file holds {count} layers of {layer_bytes} bytes and {most or 1} are needed")
    return [Piece(number, number % count * layer_bytes, layer_bytes) for number in range(most or count)]


class _Lane:
    """A thread that works until it is stopped and hands its error to whoever stops it."""

    def __init__(self, name: str) -> None:
        self._stop = threading.Event()
        self._error: BaseException | None = None
        self._thread = threading.Thread(target=self._guarded, name=name, daemon=True)

    def start(self) -> None:
        """Begin to work."""
        self._thread.start()

    def stop(self) -> None:
        """End the work and raise the lane's error, if it had one."""
        self.halt()
        self.raise_error()

    def halt(self) -> None:
        """Ask the lane to end and wait for it, without raising."""
        self._stop.set()
        if self._thread.ident is not None:
            self._thread.join()

    def raise_error(self) -> None:
        """Raise what ended the lane early. Call it now and then while the lane runs."""
        if self._error is not None:
            raise RuntimeError(f"{self._thread.name} failed") from self._error

    def _guarded(self) -> None:
        try:
            self._work()
        except BaseException as error:
            self._error = error

    def _work(self) -> None:
        raise NotImplementedError


class DriveLane(_Lane):
    """Reads layers over and over and hands each slot back at once."""

    def __init__(self, file: DirectFile, backend: Backend, buffers: Sequence[HostBuffer],
                 pieces: Sequence[Piece]) -> None:
        super().__init__("drive lane")
        self._pieces = pieces
        self._stream = LayerStream(file, backend, SlotPool(buffers, no_kernel_event), pieces)

    @property
    def samples(self) -> list[ReadSample]:
        """Every layer read so far."""
        return list(self._stream.samples)

    def _work(self) -> None:
        self._stream.start()
        try:
            while not self._stop.is_set():
                for piece in self._pieces:
                    if self._stop.is_set():
                        return
                    self._stream.release(self._stream.take(piece.key, timeout=300), None)
        finally:
            self._stream.stop()


class GpuLane(_Lane):
    """Multiplies BF16 matrices on a stream of its own. A sample is (end, seconds) of ten products."""

    def __init__(self, size: int = 8192) -> None:
        super().__init__("GPU lane")
        self.size = size
        self.samples: list[tuple[float, float]] = []

    def tflops(self, seconds: float) -> float:
        """Return the speed of one sample."""
        return GROUP * 2 * self.size**3 / seconds / 1e12

    def _work(self) -> None:
        stream = torch.cuda.Stream()
        with torch.cuda.stream(stream):
            left, right, out = (torch.randn(self.size, self.size, device="cuda").to(torch.bfloat16) for _ in range(3))
            stream.synchronize()
            before = time.perf_counter()
            while not self._stop.is_set():
                for _ in range(GROUP):
                    torch.matmul(left, right, out=out)
                stream.synchronize()
                now = time.perf_counter()
                self.samples.append((now, now - before))
                before = now


class CableLane(_Lane):
    """Gathers rows over and over. All ranks end after the same exchange. A sample is (end, seconds) of ten."""

    def __init__(self, link: Any, rows: Sequence[int], row_bytes: int) -> None:
        super().__init__("cable lane")
        self._link, self._rows = link, rows
        self.received = (sum(rows) - rows[link.rank]) * row_bytes
        self._row_values = row_bytes // 2
        self.samples: list[tuple[float, float]] = []

    def rate(self, seconds: float) -> float:
        """Return the bytes received per second, in GB/s, for one sample."""
        return GROUP * self.received / seconds / 1e9

    def _work(self) -> None:
        stream = torch.cuda.Stream()
        with torch.cuda.stream(stream):
            mine = torch.ones((self._rows[self._link.rank], self._row_values), dtype=torch.bfloat16, device="cuda")
            while not self._link.most(int(self._stop.is_set())):
                stream.synchronize()
                before = time.perf_counter()
                for _ in range(GROUP):
                    self._link.gather_rows(mine, self._rows)
                stream.synchronize()
                now = time.perf_counter()
                self.samples.append((now, now - before))


def stop_all(lanes: Sequence[_Lane]) -> None:
    """Stop every lane, the last one first, and only then raise the first error: a lane may not outlive its buffers."""
    for lane in reversed(lanes):
        lane.halt()
    for lane in lanes:
        lane.raise_error()
