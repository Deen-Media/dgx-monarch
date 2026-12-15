"""The FSDP quantized weight's split and narrow take the bounds torch takes, and refuse the rest.

FSDP2 chunks a weight into a positive number of pieces and narrows from a
start of zero or more, so the ordinary path never hands the wrapper
(adapters/fsdp_quant.py) anything else. A caller that does must get what
torch gives for a plain tensor of the same rows, or a refusal that names the
value.

- A split size of zero or less reached the wrapper as it was called and its
  loop never advanced: it appended a piece on every turn until the host ran out
  of memory. It refuses now, and every test here runs under a bound on the
  pieces cut, so the loop's return fails a test at once and fills nothing.
- torch checks a chunk count and a narrow itself before the wrapper sees them
  (on torch 2.15 a narrow arrives as a slice whose start torch has already
  counted from the end), so through torch these were right before. The wrapper
  still holds a branch for each; the tests call those branches as a torch
  build that hands the call over unchanged would, and they must read the
  bounds as torch does: a negative narrow start returned no rows there.

Each case compares the wrapper's bytes with the same call on its own backing
tensor.
"""
from __future__ import annotations

import pytest
import torch

pytest.importorskip("comfy_kitchen.tensor")

from dgx_monarch.adapters import fsdp_quant
from test_fsdp_quant import _fp8, _int8_rowwise

ROWS = 8
aten = torch.ops.aten


def _same_bytes(mine: torch.Tensor, theirs: torch.Tensor) -> bool:
    """The same stored bytes in the same shape (torch has no equal for FP8 values)."""
    return mine.shape == theirs.shape and torch.equal(
        mine.contiguous().view(torch.uint8), theirs.contiguous().view(torch.uint8))


@pytest.fixture(autouse=True)
def _a_split_stops(monkeypatch):
    """No call here cuts more pieces than there are rows, so a split loop that does
    not advance fails at once with a reason, where it would otherwise fill the host's
    memory (the loop these tests are for appended a piece on every turn)."""
    klass = fsdp_quant.sharded_quant_class()
    slice_rows = klass._slice_rows
    cut = 0

    def bounded(self, start, stop):
        nonlocal cut
        cut += 1
        assert cut <= 4 * ROWS, (
            f"the split did not stop: {cut} pieces cut from {ROWS} rows (last {start}:{stop})")
        return slice_rows(self, start, stop)

    monkeypatch.setattr(klass, "_slice_rows", bounded)


@pytest.fixture(params=["fp8", "int8_rowwise"])
def wrapped(request):
    make = {"fp8": _fp8, "int8_rowwise": _int8_rowwise}[request.param]
    return fsdp_quant.sharded_quant_class().from_quantized(make(ROWS, 4))


def _handed_over(wrapped, func, *args):
    """The wrapper's own handling of ``func``, as if torch dispatched the call unchanged."""
    return type(wrapped).__torch_dispatch__(func, (type(wrapped),), (wrapped, *args), {})


NARROWS = [(-1, 1), (-ROWS, ROWS), (-3, 2), (-ROWS, 0), (0, ROWS), (ROWS, 0), (5, 3), (2, 0)]
BAD_NARROWS = [(-ROWS - 1, 1), (ROWS + 1, 0), (0, -1), (6, 3), (-1, 2)]


@pytest.mark.parametrize("start,length", NARROWS)
@pytest.mark.parametrize("through_torch", [True, False])
def test_narrow_returns_the_rows_torch_returns(wrapped, start, length, through_torch):
    """A negative start counts from the end, as in torch.narrow."""
    want = torch.narrow(wrapped._qdata, 0, start, length)
    got = (torch.narrow(wrapped, 0, start, length) if through_torch
           else _handed_over(wrapped, aten.narrow.default, 0, start, length))
    assert _same_bytes(got._qdata, want)
    if length:
        assert got._qdata.data_ptr() == want.data_ptr()   # a view of the same bytes


@pytest.mark.parametrize("start,length", BAD_NARROWS)
def test_narrow_refuses_a_range_torch_refuses_and_names_it(wrapped, start, length):
    with pytest.raises((RuntimeError, IndexError)):
        torch.narrow(wrapped._qdata, 0, start, length)   # torch refuses it on plain rows
    with pytest.raises((RuntimeError, IndexError)):
        torch.narrow(wrapped, 0, start, length)
    with pytest.raises(RuntimeError, match=f"FSDP quantized shard: narrow from start {start} "
                                           f"and length {length} does not fit {ROWS} rows"):
        _handed_over(wrapped, aten.narrow.default, 0, start, length)


@pytest.mark.parametrize("start,stop", [(-1, None), (-3, -1), (None, -2), (-ROWS - 4, 2),
                                        (6, ROWS + 5), (5, 2)])
def test_a_slice_with_negative_bounds_returns_the_rows_torch_returns(wrapped, start, stop):
    want = wrapped._qdata[start:stop]
    assert _same_bytes(wrapped[start:stop]._qdata, want)


def _least_split_size(rows: torch.Tensor) -> int:
    """The smallest split size torch takes for these plain rows."""
    for size in (-1, 0, 1):
        try:
            torch.split(rows, size, dim=0)
        except RuntimeError:
            continue
        return size
    raise AssertionError("torch took no split size from -1 to 1")


@pytest.mark.parametrize("size", [0, -1, -ROWS])
def test_a_split_size_below_one_refuses_by_name_and_does_not_loop(wrapped, size):
    """A size of zero or less never advanced the split's loop over a weight with
    rows. The refusal names the least size torch takes for those rows."""
    with pytest.raises(RuntimeError):
        torch.split(wrapped._qdata, size, dim=0)         # torch refuses it on plain rows
    least = _least_split_size(wrapped._qdata)
    assert least == 1
    with pytest.raises(RuntimeError, match=f"FSDP quantized shard: split size {size} cannot "
                                           f"split {ROWS} rows; it must be {least} or more$"):
        torch.split(wrapped, size, dim=0)


@pytest.mark.parametrize("chunks", [0, -1])
def test_a_chunk_count_below_one_refuses_by_name(wrapped, chunks):
    with pytest.raises(RuntimeError):
        torch.chunk(wrapped._qdata, chunks, dim=0)
    with pytest.raises(RuntimeError):
        torch.chunk(wrapped, chunks, dim=0)
    with pytest.raises(RuntimeError, match=f"FSDP quantized shard: chunk count {chunks} is not"):
        _handed_over(wrapped, aten.chunk.default, chunks, 0)


@pytest.mark.parametrize("size", [1, 3, ROWS, ROWS + 4])
def test_a_positive_split_size_returns_the_pieces_torch_returns(wrapped, size):
    want = torch.split(wrapped._qdata, size, dim=0)
    got = torch.split(wrapped, size, dim=0)
    assert len(got) == len(want)
    assert all(_same_bytes(mine._qdata, theirs) for mine, theirs in zip(got, want, strict=True))


@pytest.mark.parametrize("size", [0, 3])
def test_a_weight_with_no_rows_splits_as_torch_splits_it(size):
    """torch takes a size of zero only where there are no rows, and answers one piece
    of no rows; with no rows the loop has nothing to do, so zero is no hazard there."""
    empty = fsdp_quant.sharded_quant_class().from_quantized(_fp8(ROWS, 4))[0:0]
    want = torch.split(empty._qdata, size, dim=0)
    got = torch.split(empty, size, dim=0)
    assert [tuple(piece.shape) for piece in got] == [tuple(piece.shape) for piece in want]
    assert [tuple(piece.shape) for piece in got] == [(0, 4)]


@pytest.mark.parametrize("size", [-1, -ROWS])
def test_a_weight_with_no_rows_refuses_a_size_below_zero_and_names_zero(size):
    """With no rows torch takes a size of zero, so the refusal of a negative size
    says zero or more, not one or more."""
    empty = fsdp_quant.sharded_quant_class().from_quantized(_fp8(ROWS, 4))[0:0]
    with pytest.raises(RuntimeError):
        torch.split(empty._qdata, size, dim=0)
    least = _least_split_size(empty._qdata)
    assert least == 0
    with pytest.raises(RuntimeError, match=f"FSDP quantized shard: split size {size} cannot "
                                           f"split 0 rows; it must be {least} or more$"):
        torch.split(empty, size, dim=0)
