"""Every RDMA part names its range, and its buffer holds exactly that range.

``RDMABuffer.read_into`` (torchmonarch 0.6.0) fills ``size()`` bytes at the
front of its destination and refuses a destination shorter than that, so a
part whose buffer is shorter than the part leaves the rest of the tensor as
``torch.empty`` left it. The sender writes ``offset`` and ``nbytes`` on every
part (``transfer._register_parts``); the receiver refuses a part without them,
or whose buffer reports another size, before any read, and drops every buffer.
"""
from __future__ import annotations

import pytest
import torch

from dgx_monarch import transfer
from transfer_helpers import _FakeFuture, _isolate_process_lifetime_rdma_poison  # noqa: F401  (autouse)

SRC = torch.arange(1, 9, dtype=torch.uint8)  # eight nonzero bytes


class MonarchLikeBuffer:
    """read_into as Monarch's: ``dst`` at least ``size()`` bytes, filled at its front."""

    def __init__(self, data: torch.Tensor, size=None):
        self._src = data.clone()
        self._size = size
        self.reads = 0
        self.dropped = 0

    def size(self):
        if isinstance(self._size, Exception):
            raise self._size
        return int(self._src.numel()) if self._size is None else self._size

    def read_into(self, dst, timeout=None):
        if dst.numel() < self._src.numel():
            raise ValueError("dst smaller than the RDMA buffer")
        self.reads += 1
        dst[: self._src.numel()].copy_(self._src)
        return _FakeFuture(self._src.numel())

    def drop(self):
        self.dropped += 1
        return _FakeFuture(None)


def _read(parts):
    return transfer.read_latent_result({"kind": "rdma", "dtype": "uint8", "shape": [8], "parts": parts})


def _refused_unread(parts, match):
    with pytest.raises(ValueError, match=match):
        _read(parts)
    buffers = [part["buffer"] for part in parts]
    assert [buffer.reads for buffer in buffers] == [0] * len(buffers)
    assert [buffer.dropped for buffer in buffers] == [1] * len(buffers)
    assert not transfer._rdma_poisoned()


@pytest.mark.parametrize("part", [
    {"offset": 0},
    {},
    {"offset": 0, "length": 8},
    {"offset": 0, "nbytes": "8"},
    {"offset": 0.0, "nbytes": 8},
])
def test_a_lone_part_without_int_offset_and_nbytes_is_refused_before_any_read(part):
    """A lone part over a buffer of half the tensor filled only its front, the tail left unwritten."""
    _refused_unread([{"buffer": MonarchLikeBuffer(SRC[:4]), **part}], "offset/nbytes must be ints")


@pytest.mark.parametrize("held", [2, 6, True])
def test_a_part_whose_buffer_holds_another_size_is_refused_before_any_read(held):
    """The declared partition is exact; the buffer behind part 1 holds other than its 4 bytes."""
    parts = [{"buffer": MonarchLikeBuffer(SRC[:4]), "offset": 0, "nbytes": 4},
             {"buffer": MonarchLikeBuffer(SRC[4:4 + min(held, 4)], size=held), "offset": 4, "nbytes": 4}]
    _refused_unread(parts, "RDMA part 1 buffer holds")


def test_a_buffer_that_cannot_report_its_size_is_refused_before_any_read():
    parts = [{"buffer": MonarchLikeBuffer(SRC, size=RuntimeError("buffer gone")), "offset": 0, "nbytes": 8}]
    _refused_unread(parts, "could not report its size")


def test_the_senders_shape_reads_whole():
    parts = [{"buffer": MonarchLikeBuffer(SRC[:3]), "offset": 0, "nbytes": 3},
             {"buffer": MonarchLikeBuffer(SRC[3:]), "offset": 3, "nbytes": 5}]
    assert torch.equal(_read(parts), SRC)
    assert [part["buffer"].reads for part in parts] == [1, 1]
    lone = [{"buffer": MonarchLikeBuffer(SRC), "offset": 0, "nbytes": 8}]
    assert torch.equal(_read(lone), SRC)
