"""Direct reads against a small file: right bytes, right order, and no write after an error."""
from __future__ import annotations

import os
import platform
import threading

import pytest

from dgx_monarch.engine.weights import reader as reading
from dgx_monarch.engine.weights.buffers import ALIGN, BufferMemoryError, HostBuffer
from dgx_monarch.engine.weights.reader import (
    DirectFile,
    LayerStream,
    Piece,
    ReadError,
    ReadStopped,
    make_backend,
)
from dgx_monarch.engine.weights.slots import SlotError, SlotPool

SIZE = 64 * ALIGN
BACKENDS = ("threads-1", "threads-4", "queue-1", "queue-8")


class _Passed:
    def query(self):
        return True


@pytest.fixture
def content(tmp_path):
    data = os.urandom(SIZE)
    path = tmp_path / "weights.bin"
    path.write_bytes(data)
    try:
        DirectFile(path).close()
    except ReadError:
        pytest.skip("this file system has no direct reads")
    return path, data


@pytest.fixture
def backend(request):
    if request.param.startswith("queue") and platform.machine() not in ("aarch64", "x86_64"):
        pytest.skip("queued reads are not set up for this machine")
    made = make_backend(request.param, 4 * ALIGN)
    yield made
    made.close()


@pytest.mark.parametrize("backend", BACKENDS, indirect=True)
@pytest.mark.parametrize(("offset", "nbytes"), [(0, SIZE), (3 * ALIGN, 10 * ALIGN), (SIZE - ALIGN, ALIGN)])
def test_every_backend_delivers_the_bytes_of_the_file(content, backend, offset, nbytes):
    path, data = content
    buffer = HostBuffer(SIZE, "system")
    try:
        buffer.view()[:] = b"\xee" * SIZE
        with DirectFile(path) as file:
            backend.read(file, offset, buffer.address, nbytes)
        assert bytes(buffer.view()[:nbytes]) == data[offset:offset + nbytes]
        assert set(bytes(buffer.view()[nbytes:])) <= {0xEE}
    finally:
        buffer.free()


@pytest.mark.parametrize("backend", ("threads-2", "queue-4"), indirect=True)
def test_reads_off_the_grid_or_past_the_end_are_refused(content, backend):
    buffer = HostBuffer(SIZE, "system")
    try:
        with DirectFile(content[0]) as file:
            for offset, address, nbytes in ((1, 0, ALIGN), (0, 1, ALIGN), (0, 0, 100), (0, 0, 0), (SIZE, 0, ALIGN)):
                with pytest.raises(ReadError):
                    backend.read(file, offset, buffer.address + address, nbytes)
    finally:
        buffer.free()


@pytest.mark.parametrize("backend", ("threads-2", "queue-4"), indirect=True)
def test_a_file_that_shrinks_is_an_error_and_nothing_stays_in_flight(content, backend):
    path, _ = content
    buffer = HostBuffer(SIZE, "system")
    try:
        with DirectFile(path) as file:
            os.truncate(path, 5 * ALIGN)
            with pytest.raises(ReadError, match="early"):
                backend.read(file, 0, buffer.address, SIZE)
            os.truncate(path, 0)
            if hasattr(backend, "_queue"):
                assert backend._queue.in_flight == 0
    finally:
        buffer.free()


@pytest.mark.parametrize("backend", ("threads-2", "queue-4"), indirect=True)
def test_a_read_can_be_stopped(content, backend):
    buffer = HostBuffer(SIZE, "system")
    try:
        with DirectFile(content[0]) as file, pytest.raises(ReadStopped):
            backend.read(file, 0, buffer.address, SIZE, lambda: True)
    finally:
        buffer.free()


def test_the_thread_reader_waits_for_all_threads_after_an_error(content, monkeypatch):
    import threading
    import time

    finished = []

    def slow_or_broken(fd, offset, address, nbytes):
        if offset == 0:
            raise ReadError("broken")
        time.sleep(0.1)
        finished.append(threading.current_thread().name)

    monkeypatch.setattr(reading, "_read_chunk", slow_or_broken)
    backend = make_backend("threads-4", ALIGN)
    try:
        with DirectFile(content[0]) as file:
            with pytest.raises(ReadError, match="broken"):
                backend.read(file, 0, 0, SIZE)
            seen = len(finished)
            time.sleep(0.2)
            assert len(finished) == seen
    finally:
        backend.close()


def test_a_thread_that_cannot_be_started_leaves_no_other_one_writing(content, monkeypatch):
    import threading
    import time

    started, ended = threading.Event(), []

    def slow(fd, offset, address, nbytes):
        started.set()
        time.sleep(0.2)
        ended.append(offset)

    monkeypatch.setattr(reading, "_read_chunk", slow)
    backend = make_backend("threads-4", ALIGN)
    submit = backend._pool.submit

    def only_one(work):
        if started.is_set():
            raise RuntimeError("can't start new thread")
        task = submit(work)
        assert started.wait(10)
        return task

    monkeypatch.setattr(backend._pool, "submit", only_one)
    try:
        with DirectFile(content[0]) as file, pytest.raises(RuntimeError, match="new thread"):
            backend.read(file, 0, 0, SIZE)
        assert ended == [0]
        time.sleep(0.3)
        assert ended == [0]
    finally:
        backend.close()


@pytest.mark.parametrize("name", ("threads", "threads-0", "uring-4", "queue--3"))
def test_unknown_backends_are_refused(name):
    with pytest.raises(ValueError, match="threads-N or queue-N"):
        make_backend(name)


def _stream(path, slots, count=4, check=None, buffer_size=16 * ALIGN):
    file, backend = DirectFile(path), make_backend("threads-2", 4 * ALIGN)
    buffers = [HostBuffer(buffer_size, "system") for _ in range(slots)]
    pieces = [Piece(number, number * 16 * ALIGN, 16 * ALIGN) for number in range(count)]
    return file, backend, buffers, LayerStream(file, backend, SlotPool(buffers, lambda stream: _Passed()), pieces, check)


def _close(file, backend, buffers, stream):
    stream.stop()
    backend.close()
    file.close()
    for buffer in buffers:
        buffer.free()


@pytest.mark.parametrize("slots", (1, 2, 6))
def test_the_stream_starts_again_at_the_front(content, slots):
    path, data = content
    parts = _stream(path, slots)
    stream = parts[-1]
    try:
        stream.start()
        for number in [*range(4), *range(4), *range(4)]:
            lease = stream.take(number, 10)
            assert bytes(stream.buffer(lease).view()) == data[number * 16 * ALIGN:(number + 1) * 16 * ALIGN]
            stream.release(lease, "stream")
        assert [sample.key for sample in stream.samples[:9]] == [0, 1, 2, 3, 0, 1, 2, 3, 0]
    finally:
        _close(*parts)


def test_a_failing_check_reaches_the_caller(content):
    used = threading.Event()

    def check(piece, view):
        if piece.key == 1:
            assert used.wait(10)  # the thread reads ahead, and a failure ends piece 0 too if nobody has taken it yet
            raise ValueError("damaged")

    parts = _stream(content[0], 2, check=check)
    try:
        parts[-1].start()
        parts[-1].release(parts[-1].take(0, 10), "stream")
        used.set()
        with pytest.raises(SlotError) as caught:
            parts[-1].take(1, 10)
        assert "damaged" in str(caught.value.__cause__)
    finally:
        _close(*parts)


def test_a_piece_larger_than_its_slot_is_never_read(content):
    parts = _stream(content[0], 1, buffer_size=ALIGN)
    try:
        parts[-1].start()
        with pytest.raises(SlotError) as caught:
            parts[-1].take(0, 10)
        assert isinstance(caught.value.__cause__, ReadError)
    finally:
        _close(*parts)


def test_a_tensor_shares_the_memory_of_its_buffer():
    import torch

    buffer = HostBuffer(3 * ALIGN + 5, "system")
    try:
        assert buffer.address % ALIGN == 0
        tensor = buffer.tensor("cpu")
        assert tensor.dtype == torch.uint8 and tensor.shape == (3 * ALIGN + 5,)
        assert tensor.data_ptr() == buffer.address
        buffer.view()[7] = 99
        tensor[8] = 42
        assert (int(tensor[7]), buffer.view()[8]) == (99, 42)
        del tensor
    finally:
        buffer.free()
    buffer.free()
    with pytest.raises(BufferMemoryError, match="freed"):
        buffer.view()


@pytest.mark.parametrize("memory", ("pinned", "registered"))
def test_memory_that_cuda_does_not_give_is_a_clear_refusal(monkeypatch, memory):
    import torch

    def nothing(*given, **options):
        raise RuntimeError("out of memory")

    monkeypatch.setattr(torch, "empty", nothing)
    monkeypatch.setattr(torch.cuda._pin_memory_utils, "pin_memory", nothing)
    with pytest.raises(BufferMemoryError, match=r"CUDA .*4096 bytes.*out of memory"):
        HostBuffer(ALIGN, memory)


def test_more_memory_than_there_is_is_a_clear_refusal(monkeypatch):
    from dgx_monarch.engine.weights import buffers

    def nothing(*given, **options):
        raise OSError(12, "Cannot allocate memory")

    monkeypatch.setattr(buffers.mmap, "mmap", nothing)
    with pytest.raises(BufferMemoryError, match="cannot be had"):
        HostBuffer(ALIGN)


def test_memory_the_gpu_cannot_reach_is_refused(monkeypatch):
    from dgx_monarch.engine.weights import buffers

    monkeypatch.setattr(buffers, "gpu_reads_system_memory", lambda: False)
    buffer = HostBuffer(ALIGN, "system")
    try:
        with pytest.raises(BufferMemoryError, match="use pinned"):
            buffer.tensor("cuda:0")
    finally:
        buffer.free()


@pytest.fixture
def registrations(monkeypatch):
    """Registration without a GPU: what CUDA would be told, as address and length."""
    from torch.cuda import _pin_memory_utils

    told = {}
    monkeypatch.setattr(_pin_memory_utils, "pin_memory", told.__setitem__)
    monkeypatch.setattr(_pin_memory_utils, "unpin_memory", told.__delitem__)
    yield told
    assert not told


@pytest.mark.parametrize("nbytes", (1, SIZE, (2 << 20) + 5))
def test_slots_are_registered_memory_on_the_grid_of_direct_reads(registrations, nbytes):
    buffer = HostBuffer(nbytes)
    try:
        assert buffer.memory == "registered" and buffer.address % ALIGN == 0
        (address, length), = registrations.items()
        assert address == buffer.address and length % (2 << 20) == 0 and nbytes <= length < nbytes + (2 << 20)
    finally:
        buffer.free()
    buffer.free()


@pytest.mark.parametrize("backend", BACKENDS, indirect=True)
def test_every_backend_reads_into_registered_memory(content, backend, registrations):
    path, data = content
    buffer = HostBuffer(SIZE)
    try:
        with DirectFile(path) as file:
            backend.read(file, ALIGN, buffer.address + ALIGN, SIZE - ALIGN)
        assert bytes(buffer.view()[ALIGN:]) == data[ALIGN:]
        assert bytes(buffer.tensor("cpu")[ALIGN:2 * ALIGN].tolist()) == data[ALIGN:2 * ALIGN]
    finally:
        buffer.free()


def test_memory_that_cuda_will_not_register_is_given_back(monkeypatch):
    from torch.cuda import _pin_memory_utils

    def refuse(address, nbytes):
        raise RuntimeError("no")

    freed, free = [], HostBuffer.free
    monkeypatch.setattr(_pin_memory_utils, "pin_memory", refuse)
    monkeypatch.setattr(HostBuffer, "free", lambda buffer: (freed.append(buffer), free(buffer)))
    with pytest.raises(RuntimeError, match="no"):
        HostBuffer(ALIGN)
    assert len(freed) == 1 and freed[0].address == 0


@pytest.mark.parametrize("step", ("MADV_DONTFORK", "_MADV_POPULATE_WRITE"))
def test_memory_that_cannot_be_prepared_is_given_back_with_a_clear_refusal(monkeypatch, step):
    import mmap

    from dgx_monarch.engine.weights import buffers

    made, refused = [], getattr(mmap, step, None) or getattr(buffers, step)

    class Refusing(mmap.mmap):
        def __init__(self, *given, **options):
            made.append(self)

        def madvise(self, advice):
            if advice == refused:
                raise OSError(12, "Cannot allocate memory")
            super().madvise(advice)

    monkeypatch.setattr(buffers.mmap, "mmap", Refusing)
    with pytest.raises(BufferMemoryError, match=r"2097152 bytes .*Cannot allocate memory"):
        HostBuffer(ALIGN, "system")
    assert len(made) == 1 and made[0].closed


def test_a_child_process_gets_no_share_of_a_slot():
    """A process started during a direct read into private memory could damage it, says open(2)."""
    from pathlib import Path

    buffer = HostBuffer(ALIGN, "system")
    try:
        flags, inside = None, False
        for line in Path("/proc/self/smaps").read_text().splitlines():
            head = line.split()[0]
            if "-" in head and not head.endswith(":"):
                first, last = (int(part, 16) for part in head.split("-"))
                inside = first <= buffer.address < last
            elif inside and head == "VmFlags:":
                flags = line.split()[1:]
        assert flags is not None and "dc" in flags
    finally:
        buffer.free()
