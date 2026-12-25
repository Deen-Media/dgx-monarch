"""The GEMM layout log and its replay probe (tests/gemm_layout_helpers.py), on any CPU.

The real-ComfyUI exactness tests hold a sharded forward to stock's bits only
where a probe shows that this host's GEMM gives a row the same bits on a rank
as in stock. These tests pin what that probe stands on, with no ComfyUI: the
log tells two layouts of the same rows apart, the pairs it replays come from
that key, the tensors it replays on have exactly the logged layout, and a
Linear that rounds a layout apart is found at that layout and at no other.
Every Linear here is exact by construction (each output is one input times
one), so no BLAS can change an answer.

They also hold the stand-ins for the ranks' exchange to the real library: a
rank gets its rows back from the head gather in a tensor of their own, never
as a view of the whole axis, from yunchang's own function and from each
stand-in alike.
"""
from __future__ import annotations

import importlib.machinery
import importlib.util
import math
import os
import sys
import threading
from collections import Counter

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

import pad_rows_comfy_helpers as pad_rows_helpers
import test_boogu_comfy_exactness as boogu_file
import test_chroma_pad_exclusion as chroma_file
import test_ernie_stock_equivalence as ernie_file
import test_flux3_comfy_exactness as flux3_file
import test_flux_pad_exclusion as flux_harness
import test_hunyuan_stock_equivalence as hunyuan_file
from gemm_layout_helpers import (
    Comparisons,
    Layout,
    a_gemm_of_one_row_at_a_time,
    a_gemm_of_these_rows_rounds_apart,
    a_gemm_per_batch_item_rounds_apart,
    attributed,
    bits_differ,
    counting,
    differing,
    forward_pairs,
    hand_back,
    in_a_view_torch_cannot_fold,
    laid_out,
    largest_difference,
    linear_in_single_steps,
    run_linears_in_single_steps,
    within_rounding,
)
from rank_thread_helpers import take_torch_thread_count

WORLD = 2


def test_the_gemm_log_tells_a_view_torch_cannot_fold_from_dense_rows():
    """The log keys a GEMM on its input's layout, not on its row count: the same
    rows as a dense tensor and as a slice of a longer axis are two entries, and
    the log says which of them folds into one GEMM and how many batch items the
    other runs. A log of row counts alone could not tell them apart, and a
    probe built on it measured dense rows where a forward had run a view."""
    weight = torch.eye(4)
    dense = torch.arange(24.0).reshape(2, 3, 4)
    view = torch.zeros(2, 5, 4)[:, :3]
    view.copy_(dense)
    seen: list = []
    logged = counting(torch.nn.functional.linear, seen)
    for rows in (dense, view):
        assert torch.allclose(logged(rows, weight), dense)   # the log changes no result
    (_, of_dense), (_, of_view) = seen
    assert of_dense != of_view, "the log cannot tell a view from dense rows of the same count"
    assert of_dense == Layout((2, 3, 4), (12, 4, 1)) and of_view == Layout((2, 3, 4), (20, 4, 1))
    assert of_dense.rows == of_view.rows == 6
    assert of_dense.folds and not of_view.folds
    assert of_dense.batch == of_view.batch == 2 and of_view == Layout.sliced(2, 3, 4, spare=2)
    assert "one GEMM over every row" in str(of_dense)
    assert "a GEMM of 3 rows for each of 2 batch items" in str(of_view)
    # The pairs the probe replays come from that key: a call the two forwards
    # ran on the same rows in two layouts is a pair, and the same layout is none.
    log = {("stock", "linear"): [of_dense, of_dense], (0, "linear"): [of_view, of_dense],
           (1, "linear"): [of_dense, of_dense]}
    assert forward_pairs(log, WORLD) == {"linear": {(of_dense, of_view)}}


def _views_as_a_matrix(tensor: torch.Tensor) -> bool:
    try:
        tensor.view(-1, tensor.shape[-1])
    except RuntimeError:
        return False
    return True


def test_the_fold_rule_is_the_rule_torch_views_rows_as_one_matrix_by():
    """``Layout.folds`` is torch's own answer to whether a tensor's rows can be
    viewed as one matrix with no copy, and a replayed tensor has exactly the
    layout asked for and holds the values given."""
    base = torch.arange(2.0 * 6 * 8).reshape(2, 6, 8)
    tensors = [base, base[:, :3], base[:1, :3], base[:, :1], base[:, ::2], base[:, :, ::2],
               base.transpose(0, 1), base[0], base[0, ::2], base.reshape(2, 2, 3, 8)[:, :, :2],
               base.reshape(1, 2, 6, 8)[:, :, :3], base.reshape(2, 1, 6, 8)[:, :, :3]]
    answers = []
    for tensor in tensors:
        layout = Layout.of(tensor)
        assert layout.folds is _views_as_a_matrix(tensor), layout
        answers.append(layout.folds)
        replayed = laid_out(tensor.contiguous(), layout)
        assert Layout.of(replayed) == layout and torch.equal(replayed, tensor)
    assert True in answers and False in answers
    # A slice of a longer axis folds at batch 1 and does not at batch 2.
    assert Layout.sliced(1, 3, 8).folds and not Layout.sliced(2, 3, 8).folds
    assert Layout.dense(2, 3, 8) == Layout((2, 3, 8), (24, 8, 1))


def test_a_layout_no_tensor_can_hold_rows_in_refuses_the_replay():
    """An expanded input repeats one row, so no replay on rows of its own can
    stand for it: the probe says so instead of measuring something else."""
    expanded = Layout.of(torch.zeros(1, 3, 4).expand(2, 3, 4))
    with pytest.raises(AssertionError, match="cannot replay"):
        laid_out(torch.zeros(2, 3, 4), expanded)


class _Exact(torch.nn.Linear):
    """A Linear whose product no BLAS can round (a permutation of the input),
    which moves every output by one unit in the last place where ``drifts``
    says so of the input's layout."""

    def __init__(self, drifts=lambda layout: False) -> None:
        super().__init__(4, 4, bias=False)
        with torch.no_grad():
            self.weight.copy_(torch.eye(4).roll(1, dims=0))
        self.requires_grad_(False)   # frozen as a ComfyUI model is; the probe refuses any other
        self.drifts = drifts
        self.handed: list[Layout] = []

    def forward(self, input):
        self.handed.append(Layout.of(input))
        out = torch.matmul(input, self.weight.t())
        assert torch.equal(out.double(), torch.matmul(input.double(), self.weight.double().t()))
        if self.drifts(Layout.of(input)):
            out = torch.nextafter(out, torch.full_like(out, float("inf")))
        return out


def _generator() -> torch.Generator:
    return torch.Generator().manual_seed(7)


@pytest.mark.parametrize("segments", [(9,), (5, 3), (1,), (2, 1, 4)])
@pytest.mark.parametrize("batch", [1, 2])
def test_the_probe_hands_the_linear_tensors_of_the_logged_layouts(segments, batch):
    """The replay runs the Linear on stock's rows in stock's layout and on each
    rank's share in the rank's layout: the tensors it hands over have exactly
    the two logged layouts, a Linear that keeps its bits is found the same, and
    one that rounds at either layout of the pair is found to differ."""
    rows = sum(segments)
    local = sum(-(-size // WORLD) for size in segments)
    with torch.no_grad():
        for rank_layout in (Layout.dense(batch, local, 4), Layout.sliced(batch, local, 4),
                            Layout.sliced(batch, local, 4, spare=3)):
            pair = (Layout.dense(batch, rows, 4), rank_layout)
            module, tried = _Exact(), set()
            assert not bits_differ(module, pair, segments, batch, WORLD, _generator(), tried=tried)
            assert tried == {pair}
            assert module.handed == [pair[0]] + [pair[1]] * WORLD
            for layout in set(pair) if pair[0] != pair[1] else ():
                rounds = _Exact(lambda handed, layout=layout: handed == layout)
                assert bits_differ(rounds, pair, segments, batch, WORLD, _generator())
            elsewhere = _Exact(lambda handed, pair=pair: handed not in pair)
            assert not bits_differ(elsewhere, pair, segments, batch, WORLD, _generator())


@pytest.mark.parametrize("batch", [1, 2])
def test_the_probe_replays_the_same_rows_where_only_the_layout_differs(batch):
    """Where a rank ran every row stock ran, on a view where stock's rows were
    dense, the replay hands the Linear the same rows in each layout once. A
    Linear that rounds where its input does not fold is found at batch 2, where
    the view does not fold, and not at batch 1, where it does."""
    pair = (Layout.dense(batch, 5, 4), Layout.sliced(batch, 5, 4))
    with torch.no_grad():
        module, tried = _Exact(), set()
        assert not bits_differ(module, pair, None, batch, WORLD, _generator(), tried=tried)
        assert tried == {pair} and module.handed == list(pair)
        unfolded = _Exact(lambda handed: not handed.folds)
        assert bits_differ(unfolded, pair, None, batch, WORLD, _generator()) is (batch == 2)


def test_the_words_of_a_loosened_comparison_name_the_linear_and_both_layouts():
    pair = (Layout.dense(2, 6, 32), Layout.sliced(2, 3, 32, spare=3))
    assert differing("noise_refiner.0.attn.to_out.0", pair) == (
        "noise_refiner.0.attn.to_out.0: stock ran it on [2, 6, 32] with strides (192, 32, 1) "
        "(one GEMM over every row), a rank on [2, 3, 32] with strides (192, 32, 1) "
        "(a GEMM of 3 rows for each of 2 batch items)")


def test_a_comparison_holds_bits_or_rounding_and_is_counted_as_which():
    """An exact comparison refuses one unit in the last place; a loosened one
    takes it, keeps a bound, and each is counted as what it was."""
    reference = torch.linspace(-3.0, 3.0, 24).reshape(2, 3, 4)
    nudged = torch.nextafter(reference, torch.full_like(reference, float("inf")))
    held = Comparisons()
    assert held.same(reference.clone(), reference, True)
    assert not held.same(nudged, reference, True)
    assert held.same(nudged, reference, False)
    assert not held.same(reference + 1e-3, reference, False)
    assert not held.same(reference[:, :2], reference[:, :2].reshape(2, 8), False)
    assert (held.exact, held.rounded, held.measured) == (2, 3, set())
    assert within_rounding(nudged, reference) and not within_rounding(reference + 1e-3, reference)
    # A comparison whose own claim is a largest difference keeps that bound
    # where it is exact, and is loosened to rounding like any other.
    assert held.same(reference + 5e-7, reference, True, bound=1e-6)
    assert not held.same(reference + 5e-6, reference, True, bound=1e-6)
    assert held.same(reference + 5e-6, reference, False, bound=1e-6)
    assert not held.same(reference[:, :2], reference, True, bound=1e-6)
    assert (held.exact, held.rounded) == (5, 4)
    # One that names a largest difference of its own for a host that rounds
    # keeps that where it is loosened, not the wider rounding bound.
    assert within_rounding(reference + 2e-5, reference)
    assert held.same(reference + 5e-6, reference, False, bound=1e-6, loosened=1e-5)
    assert not held.same(reference + 2e-5, reference, False, bound=1e-6, loosened=1e-5)
    assert not held.same(reference + 5e-6, reference, True, bound=1e-6, loosened=1e-5)
    assert not held.same(reference[:, :2], reference, False, bound=1e-6, loosened=1e-5)
    assert (held.exact, held.rounded) == (6, 7)
    assert largest_difference(torch.full((2, 3), 0.5), torch.zeros(2, 3)) == 0.5
    assert largest_difference(reference[:, :2], reference) == math.inf


def test_the_probe_refuses_a_model_whose_weights_require_grad():
    """ComfyUI freezes every diffusion model's weights, and torch folds every
    input of a Linear whose weight requires grad into one GEMM, whatever its
    strides. A toy model left with such a weight never runs the GEMM for each
    batch item that a ComfyUI model runs on a view (its own code makes such
    views: the Boogu double block's slices of the joint), so its forwards and
    a replay on it are blind to a host that rounds that GEMM apart. The log's
    reader and the replay both refuse it, and say why; frozen, the same model
    passes."""
    model = torch.nn.Sequential(torch.nn.Linear(4, 4, bias=False), torch.nn.LayerNorm(4))
    pair = (Layout.dense(2, 3, 4), Layout.sliced(2, 3, 4))
    words = "torch folds every input of a Linear whose weight requires grad into one GEMM"
    for frozen in ((), (model[0],), (model[1],)):   # no part, or one part alone, is not enough
        model.requires_grad_(True)
        for part in frozen:
            part.requires_grad_(False)
        with pytest.raises(AssertionError, match=words) as refused:
            attributed([], 2, {"stock": model}, Counter())
        assert "the model of stock" in str(refused.value) and "comfy/model_base.py" in str(refused.value)
        assert "requires_grad_(False)" in str(refused.value)
    model.requires_grad_(True)
    with pytest.raises(AssertionError, match=words) as refused:
        bits_differ(model[0], pair, None, 2, WORLD, _generator())
    assert "the Linear the probe replays" in str(refused.value) and "weight" in str(refused.value)
    model.requires_grad_(False)
    assert attributed([], 2, {"stock": model}, Counter()) == {}
    assert bits_differ(model[0], pair, None, 2, WORLD, _generator()) in (True, False)


def test_the_made_hosts_round_a_view_or_a_row_count_apart_or_keep_every_rows_bits():
    """The exactness files try three kinds of host on any CPU. The one that
    rounds a GEMM per batch item apart moves the outputs of a view torch cannot
    fold, at a batch above 1, and of nothing else. The one that rounds with the
    row count moves the outputs of a call on the named number of rows, in any
    layout, and of no other. The one that runs each row as a GEMM of its own
    gives a row the same bits dense, in a view and alone, because each is the
    same call on the same row. The view the made-host tests hand over holds
    the same rows and does not fold at a batch above 1."""
    linear = torch.nn.functional.linear
    weight = torch.randn(5, 4, generator=_generator())
    dense = torch.randn(2, 3, 4, generator=_generator())
    view = in_a_view_torch_cannot_fold(dense)
    assert torch.equal(view, dense) and Layout.of(view) == Layout.sliced(2, 3, 4)
    assert not Layout.of(view).folds and Layout.of(dense).folds
    assert Layout.of(in_a_view_torch_cannot_fold(dense[:1])).folds   # one batch item folds
    # Through the reshape the pack gives an attention's rows, it is still a view.
    heads = in_a_view_torch_cannot_fold(torch.randn(2, 3, 2, 4, generator=_generator()))
    assert Layout.of(heads.reshape(2, -1, 8)) == Layout.sliced(2, 3, 8)

    by_count = a_gemm_of_these_rows_rounds_apart(linear, {6})
    for kept in (dense[0], dense[:, :2], view[:1]):   # three, four and three rows
        assert torch.equal(by_count(kept, weight), linear(kept, weight))
    for six in (dense, view, dense.reshape(6, 4)):
        up = torch.full_like(linear(six, weight), float("inf"))
        assert torch.equal(by_count(six, weight),
                           torch.nextafter(torch.nextafter(linear(six, weight), up), up))

    drifting = a_gemm_per_batch_item_rounds_apart(linear)
    for kept in (dense, dense[0], view[:1], view[0]):   # folded, or one batch item
        assert torch.equal(drifting(kept, weight), linear(kept, weight))
    moved = drifting(view, weight)
    assert not torch.equal(moved, linear(view, weight)) and within_rounding(moved, linear(view, weight))
    # Two units in the last place: one unit on stock's side does not meet it.
    up = torch.full_like(moved, float("inf"))
    once = torch.nextafter(linear(view, weight), up)
    assert not torch.equal(moved, once) and torch.equal(moved, torch.nextafter(once, up))

    alone = a_gemm_of_one_row_at_a_time(linear)
    rows = torch.stack([alone(row, weight) for row in dense.reshape(6, 4)]).reshape(2, 3, 5)
    assert torch.equal(alone(dense, weight), rows) and torch.equal(alone(view, weight), rows)
    assert within_rounding(rows, linear(dense, weight))
    bias = torch.randn(5, generator=_generator())
    assert alone(view, weight, bias).shape == (2, 3, 5)
    assert within_rounding(alone(view, weight, bias), linear(dense, weight, bias))


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_a_linear_in_single_steps_gives_a_row_its_bits_in_any_company(dtype):
    """Dense, in a view, in any part of the rows, alone, on another thread and
    at another thread count, a row gets the same bits, and they are the product
    summed in float64 one column after another."""
    rows = torch.randn(2, 14, 64, generator=_generator()).to(dtype)
    weight, bias = (torch.randn(shape, generator=_generator()).to(dtype) for shape in ((48, 64), (48,)))
    whole = linear_in_single_steps(rows, weight, bias)
    assert whole.shape == (2, 14, 48) and whole.dtype == dtype
    assert torch.equal(linear_in_single_steps(in_a_view_torch_cannot_fold(rows), weight, bias), whole)
    for count in (1, 5, 8, 13):
        assert torch.equal(linear_in_single_steps(rows[:, -count:], weight, bias), whole[:, -count:])
    got: list = []
    thread = threading.Thread(target=lambda: got.append(linear_in_single_steps(rows[1, 3:11], weight, bias)))
    thread.start()
    thread.join()
    assert torch.equal(got[0], whole[1, 3:11])
    for item, row, column in ((0, 0, 0), (1, 13, 47), (0, 8, 31)):
        total = 0.0
        for value, factor in zip(rows[item, row].tolist(), weight[column].tolist(), strict=True):
            total += value * factor
        assert whole[item, row, column] == torch.tensor(total + bias[column].item(), dtype=torch.float64).to(dtype)
    if dtype == torch.float32:
        assert within_rounding(whole, torch.nn.functional.linear(rows, weight, bias))


class _Operations(TorchDispatchMode):
    """The names of the ATen operations that run while it is entered."""

    def __init__(self):
        super().__init__()
        self.names: set[str] = set()

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        self.names.add(func.overloadpacket.__name__)
        return func(*args, **(kwargs or {}))


# What picks out, converts, multiplies or adds single elements. A matrix product
# in any form (mm, addmm, bmm, mv, linear, einsum) runs an operation outside
# this set, and so does a sum along an axis.
_SINGLE_STEPS = {"zeros", "select", "slice", "unsqueeze", "_to_copy", "mul", "add_"}


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_a_linear_in_single_steps_runs_no_matrix_product(dtype):
    """Its bits alone do not show this: some CPUs' GEMMs also give a row the
    same bits in any company, so the operations themselves are held."""
    rows, weight, bias = (torch.ones(shape, dtype=dtype) for shape in ((2, 5, 4), (3, 4), (3,)))
    with _Operations() as ran:
        linear_in_single_steps(rows, weight, bias)
    assert {"mul", "add_"} <= ran.names <= _SINGLE_STEPS
    for product in (lambda: rows @ weight.T, lambda: rows[0].mm(weight.T), lambda: rows[0] @ weight[0],
                    lambda: torch.addmm(bias, rows[0], weight.T), lambda: rows.bmm(weight.T.expand(2, 4, 3)),
                    lambda: torch.einsum("bni,oi->bno", rows, weight),
                    lambda: torch.nn.functional.linear(rows, weight, bias)):
        with _Operations() as ran:
            product()
        assert not ran.names <= _SINGLE_STEPS, ran.names


def test_linears_in_single_steps_replace_every_gemm_or_all_but_a_quantized_one(monkeypatch):
    """A quantized weight is told by its class, and is dequantized or, where
    asked, left to its own kernel with its operands as they came."""
    class QuantizedTensor:
        def dequantize(self):
            return torch.full((3, 4), 2.0)

    own: list = []
    monkeypatch.setattr(torch.nn.functional, "linear", lambda *call: own.append(call))
    ones, quantized = torch.ones(1, 5, 4), QuantizedTensor()
    with monkeypatch.context() as inner:
        run_linears_in_single_steps(inner)
        assert torch.equal(torch.nn.functional.linear(ones, quantized), torch.full((1, 5, 3), 8.0))
        assert torch.equal(torch.nn.Linear(4, 3, bias=False).requires_grad_(False)(0 * ones), torch.zeros(1, 5, 3))
    assert not own
    run_linears_in_single_steps(monkeypatch, but_quantized=True)
    assert torch.equal(torch.nn.functional.linear(ones, torch.ones(3, 4)), torch.full((1, 5, 3), 4.0))
    assert not own
    torch.nn.functional.linear(ones, quantized)
    assert own == [(ones, quantized, None)]


# (batch, the rows a rank holds, heads, head dimension): shapes like those the
# exactness files exchange, a one-row share among them.
_EXCHANGED = [(1, 7, 2, 16), (2, 7, 2, 16), (2, 3, 4, 8), (2, 1, 4, 8)]
# The test files that install an all-to-all stand-in of their own, each through
# its ``_install_stubs`` and for its ``_Harness``; the Boogu file's whole-axis
# call is the third stand-in.
_ALL_TO_ALL_STAND_INS = (flux_harness, chroma_file)


def _attended(batch: int, local: int, heads: int, dim: int, transposed: bool) -> torch.Tensor:
    """An attention output over the whole axis, (B, L, H, D): dense, or as a
    kernel that works on (B, H, L, D) hands it back, which is not contiguous."""
    shape = (batch, WORLD * local, heads, dim)
    values = torch.arange(float(math.prod(shape))).reshape(shape)
    return values.transpose(1, 2).contiguous().transpose(1, 2) if transposed else values


def _as_the_pack_reshapes(back: torch.Tensor) -> Layout:
    """The layout of what the pack hands the Linear after an attention
    (adapters/base.py: ``out.reshape(b, -1, h * d)``)."""
    batch, _rows, heads, dim = back.shape
    return Layout.of(back.reshape(batch, -1, heads * dim))


@pytest.mark.parametrize("transposed", [False, True])
@pytest.mark.parametrize("batch,local,heads,dim", _EXCHANGED)
def test_the_stand_ins_hand_a_rank_its_rows_back_in_a_tensor_of_their_own(
    monkeypatch, batch, local, heads, dim, transposed
):
    """The three stand-ins for the head gather (the all-to-all of
    tests/test_flux_pad_exclusion.py, the all-to-all of
    tests/test_chroma_pad_exclusion.py and the whole-axis call of the Boogu
    file) hand a rank its rows of the whole axis as a contiguous tensor, which
    the pack's reshape turns into dense rows for the next Linear. A stand-in
    that hands a slice of the whole axis instead gives a rank a view no real
    rank holds: at batch 2 its Linear then runs another GEMM than stock's, and
    a test built on it fails on a host that rounds the two apart."""
    whole = _attended(batch, local, heads, dim, transposed)
    wanted = Layout.dense(batch, local, heads, dim)
    for harness_file in _ALL_TO_ALL_STAND_INS:
        harness_file._install_stubs(monkeypatch, harness_file._Harness(WORLD))
        all_to_all = sys.modules["yunchang.comm.all_to_all"].SeqAllToAll4D
        for rank in range(WORLD):
            monkeypatch.setattr(harness_file._LOCAL, "rank", rank, raising=False)
            back = all_to_all.apply(None, whole, 1, 2)
            where = (harness_file.__name__, rank, Layout.of(back))
            assert Layout.of(back) == wanted and back.is_contiguous(), where
            assert torch.equal(back, whole[:, rank * local:(rank + 1) * local]), where
            assert _as_the_pack_reshapes(back) == Layout.dense(batch, local, heads * dim), where
    # The Boogu file's stand-in for xfuser's own call, on two rank threads.
    for rank, back in enumerate(_whole_axis_call(monkeypatch, batch, local, dim)):
        assert Layout.of(back) == Layout.dense(batch, local, boogu_file.HEADS, dim), (
            rank, Layout.of(back))
        assert back.is_contiguous()
    # The four StockKernelHarness / _Recorder xfuser-entry stand-ins return dense rank rows too.
    for label, backs in _xfuser_harness_calls(monkeypatch, batch, local, heads, dim):
        for rank, back in enumerate(backs):
            assert Layout.of(back) == wanted and back.is_contiguous(), (label, rank, Layout.of(back))
            assert _as_the_pack_reshapes(back) == Layout.dense(batch, local, heads * dim), (label, rank)
    # A made-host test puts a view on those rows itself, and only then is one
    # there (one batch item, or a share of one row, folds all the same).
    hand_back(monkeypatch, sys.modules, in_a_view_torch_cannot_fold)
    made = sys.modules["yunchang.comm.all_to_all"].SeqAllToAll4D.apply(None, whole, 1, 2)
    assert torch.equal(made, whole[:, (WORLD - 1) * local:])
    assert _as_the_pack_reshapes(made).folds is (batch == 1 or local == 1)


def _whole_axis_call(monkeypatch, batch: int, local: int, dim: int) -> list:
    """What the Boogu file's ``_WholeAxisUSP`` hands each of two ranks back,
    with a stand-in for comfy's kernel that works on (B, H, L, D) as it does."""
    def kernel(q, _k, _v, _heads, _mask, **_kwargs):
        return q * 2.0
    harness = boogu_file._ComfyHarness(WORLD, kernel)
    flux_harness._install_stubs(monkeypatch, harness)
    repeats = boogu_file.HEADS // boogu_file.KV_HEADS
    generator = _generator()
    backs: list = [None] * WORLD
    errors: list = []

    def body(rank):
        take_torch_thread_count()
        try:
            flux_harness._LOCAL.rank = rank
            backs[rank] = boogu_file._WholeAxisUSP()(None, *operands[rank])
        except BaseException as exc:  # re-raised below
            errors.append(exc)
            harness.fabric.barrier.abort()

    operands = []
    for _rank in range(WORLD):
        q = torch.randn(batch, local, boogu_file.HEADS, dim, generator=generator)
        k, v = (torch.randn(batch, local, boogu_file.KV_HEADS, dim, generator=generator)
                .repeat_interleave(repeats, dim=2) for _ in range(2))
        operands.append((q, k, v))
    threads = [threading.Thread(target=body, args=(rank,)) for rank in range(WORLD)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=30)
    if errors:
        raise errors[0]
    return backs


def _xfuser_harness_calls(monkeypatch, batch: int, local: int, heads: int, dim: int) -> list[tuple[str, list]]:
    """Run the xfuser-entry attend stand-ins in pad_rows, Ernie, FLUX.3, and Hunyuan on two rank threads."""
    def flat_kernel(q, _k, _v, _heads):
        return q * 2.0

    generator = _generator()
    q_shards = [torch.randn(batch, local, heads, dim, generator=generator) for _ in range(WORLD)]
    k_full = torch.randn(batch, WORLD * local, heads, dim, generator=generator)
    v_full = torch.randn(batch, WORLD * local, heads, dim, generator=generator)
    results: list[tuple[str, list]] = []
    harnesses = (
        ("pad_rows_comfy_helpers.StockKernelHarness", pad_rows_helpers.StockKernelHarness(WORLD, flat_kernel)),
        ("test_ernie_stock_equivalence._StockKernelHarness", ernie_file._StockKernelHarness(WORLD, flat_kernel)),
        ("test_flux3_comfy_exactness._StockKernelHarness", flux3_file._StockKernelHarness(WORLD, flat_kernel)),
        ("test_hunyuan_stock_equivalence._Recorder", hunyuan_file._Recorder(WORLD)),
    )
    for label, harness in harnesses:
        backs: list = [None] * WORLD
        errors: list = []

        def body(rank, harness=harness, backs=backs, errors=errors):
            take_torch_thread_count()
            try:
                flux_harness._LOCAL.rank = rank
                backs[rank] = harness.attend("xfuser", q_shards[rank], k_full, v_full)
            except BaseException as exc:  # re-raised below
                errors.append(exc)
                harness.fabric.barrier.abort()

        threads = [threading.Thread(target=body, args=(rank,)) for rank in range(WORLD)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=30)
        if errors:
            raise errors[0]
        results.append((label, backs))
    return results


def _yunchangs_all_to_all():
    """yunchang's own all-to-all module, loaded from its file, so that neither
    the package's other imports nor a stand-in in sys.modules is in the way.
    None where yunchang is not installed."""
    spec = importlib.machinery.PathFinder.find_spec("yunchang")
    if spec is None or not spec.submodule_search_locations:
        return None
    path = os.path.join(next(iter(spec.submodule_search_locations)), "comm", "all_to_all.py")
    if not os.path.isfile(path):
        return None
    module_spec = importlib.util.spec_from_file_location("yunchangs_own_all_to_all", path)
    assert module_spec is not None and module_spec.loader is not None
    module = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(module)
    return module


class _TwoRanksOnOne:
    """Stands in for ``torch.distributed`` inside the library's function, on
    one rank with no process group: a world of two, and an all-to-all that
    copies this rank's send buffer into the receive buffer the library made.
    The values that come back are then not an exchange's. The tensor that
    comes back, its shape and its strides, is the library's own work."""

    @staticmethod
    def get_world_size(group=None) -> int:
        return WORLD

    @staticmethod
    def all_to_all_single(output, input, group=None) -> None:
        output.copy_(input)


@pytest.mark.parametrize("transposed", [False, True])
@pytest.mark.parametrize("batch,local,heads,dim", _EXCHANGED)
def test_yunchangs_own_all_to_all_returns_the_layout_the_stand_ins_return(
    monkeypatch, batch, local, heads, dim, transposed
):
    """The real head gather, ``SeqAllToAll4D.apply(group, out, 1, 2)`` as the
    pack calls it, returns a rank's rows in a contiguous tensor, whatever the
    layout of what it was handed, and each of the three stand-ins returns a
    tensor of that very shape and those very strides. So the Linear after a
    sharded attention gets the same layout in these tests as in a render. This
    runs the library's own code on one rank, with only ``torch.distributed``
    stood in for: it turns red if yunchang starts to return a view, or if a
    stand-in stops matching what yunchang returns."""
    library = _yunchangs_all_to_all()
    if library is None:
        pytest.skip("yunchang is not installed here; the test above still holds the stand-ins")
    monkeypatch.setattr(library, "dist", _TwoRanksOnOne)
    whole = _attended(batch, local, heads, dim, transposed)
    # The library gathers the heads the stand-in never scattered: handed this
    # rank's share of the heads, it returns every head of this rank's rows.
    real = library.SeqAllToAll4D.apply(None, whole[:, :, :heads // WORLD], 1, 2)
    assert real.is_contiguous()
    assert Layout.of(real) == Layout.dense(batch, local, heads, dim)
    assert _as_the_pack_reshapes(real) == Layout.dense(batch, local, heads * dim)
    for harness_file in _ALL_TO_ALL_STAND_INS:
        harness_file._install_stubs(monkeypatch, harness_file._Harness(WORLD))
        stand_in = sys.modules["yunchang.comm.all_to_all"].SeqAllToAll4D.apply(None, whole, 1, 2)
        assert Layout.of(stand_in) == Layout.of(real), harness_file.__name__
        assert _as_the_pack_reshapes(stand_in) == _as_the_pack_reshapes(real), harness_file.__name__
    # The Boogu file's whole-axis call, at the head count that file runs.
    like = library.SeqAllToAll4D.apply(
        None, torch.zeros(batch, WORLD * local, boogu_file.HEADS // WORLD, dim), 1, 2)
    for back in _whole_axis_call(monkeypatch, batch, local, dim):
        assert Layout.of(back) == Layout.of(like)
    for label, backs in _xfuser_harness_calls(monkeypatch, batch, local, heads, dim):
        for back in backs:
            assert Layout.of(back) == Layout.of(real), label
            assert _as_the_pack_reshapes(back) == _as_the_pack_reshapes(real), label
    # The other direction, the head scatter, returns contiguous rows too.
    assert library.SeqAllToAll4D.apply(None, whole[:, :local], 2, 1).is_contiguous()
