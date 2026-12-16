"""The GEMM layout log and its replay probe (tests/gemm_layout_helpers.py), on any CPU.

The real-ComfyUI exactness tests hold a sharded forward to stock's bits only
where a probe shows that this host's GEMM gives a row the same bits on a rank
as in stock. These tests pin what that probe stands on, with no ComfyUI: the
log tells two layouts of the same rows apart, the pairs it replays come from
that key, the tensors it replays on have exactly the logged layout, and a
Linear that rounds a layout apart is found at that layout and at no other.
Every Linear here is exact by construction (each output is one input times
one), so no BLAS can change an answer.
"""
from __future__ import annotations

from collections import Counter

import pytest
import torch

from gemm_layout_helpers import (
    Comparisons,
    Layout,
    a_gemm_of_one_row_at_a_time,
    a_gemm_per_batch_item_rounds_apart,
    attributed,
    bits_differ,
    counting,
    differing,
    forward_pairs,
    laid_out,
    within_rounding,
)

WORLD = 2


def test_the_gemm_log_tells_a_view_torch_cannot_fold_from_dense_rows():
    """The log keys a GEMM on its input's layout, not on its row count: the same
    rows as a dense tensor and as a slice of a longer axis are two entries, and
    the log says which of them folds into one GEMM and how many batch items the
    other runs. A log of row counts alone could not tell them apart, and a
    probe built on it measured dense rows where a rank had run a view."""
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


def test_the_probe_refuses_a_model_whose_weights_require_grad():
    """ComfyUI freezes every diffusion model's weights, and torch folds every
    input of a Linear whose weight requires grad into one GEMM, whatever its
    strides. A toy model left with such a weight never runs the GEMM for each
    batch item that the product runs on a view, so its forwards and a replay on
    it are blind to a host that rounds that GEMM apart. The log's reader and
    the replay both refuse it, and say why; frozen, the same model passes."""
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


def test_the_two_made_hosts_round_a_view_apart_and_keep_every_rows_bits():
    """The exactness files try both kinds of host on any CPU. The one that
    rounds a GEMM per batch item apart moves the outputs of a view torch cannot
    fold, at a batch above 1, and of nothing else. The one that runs each row
    as a GEMM of its own gives a row the same bits dense, in a view and alone,
    because each is the same call on the same row."""
    linear = torch.nn.functional.linear
    weight = torch.randn(5, 4, generator=_generator())
    dense = torch.randn(2, 3, 4, generator=_generator())
    view = torch.zeros(2, 5, 4)[:, :3]
    view.copy_(dense)
    assert not Layout.of(view).folds and Layout.of(dense).folds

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
