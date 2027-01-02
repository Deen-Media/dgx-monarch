"""The choice of experts: the kernel's real code in Triton's interpreter, against a stable sort."""
from __future__ import annotations

from typing import Any

import numpy as np
import pytest
import torch

pytest.importorskip("triton")

from benchmark.engine import a18_small_passes as a18
from benchmark.engine import guard, kernel_bench
from benchmark.engine.kernel_bench import same_bytes

from dgx_monarch.engine import ops
from dgx_monarch.engine.kernels.route import choose
from dgx_monarch.engine.maths.contract import MathsSizes, RouteRule
from dgx_monarch.engine.maths.plain import plain_maths
from engine_small_helpers import interpreted, small_kernels, watch_memory  # noqa: F401 (every test here runs in them)

FACTOR, FLOOR = a18.FACTOR, a18.FLOOR


def by_sort(logits: torch.Tensor, bias: torch.Tensor, chosen: int, on_logit: bool) -> tuple[torch.Tensor, torch.Tensor]:
    """The rule with NumPy, whose exponential the interpreter uses too, and the shares in FP64."""
    wide = logits.numpy()
    with np.errstate(over="ignore"):
        scores = (1.0 / (1.0 + np.exp(-wide))).astype(np.float32)
        true = 1.0 / (1.0 + np.exp(-wide.astype(np.float64)))
    experts = np.sort(np.argsort(-((wide if on_logit else scores) + bias.numpy()), axis=-1, kind="stable")[..., :chosen])
    held = np.take_along_axis(true, experts, -1)
    return torch.from_numpy(experts).int(), torch.from_numpy(FACTOR * held / np.maximum(held.sum(-1, keepdims=True), FLOOR))


@pytest.mark.parametrize("on_logit", (False, True), ids=("bias on the score", "bias on the logit"))
def test_every_kind_of_tie_goes_to_the_lower_expert(on_logit: bool) -> None:
    source = torch.Generator().manual_seed(1)
    kinds = a18.tied_logits(source)
    bias = a18.bias_for(torch.device("cpu")).clone()
    bias[0], bias[1] = 0.0, -0.0
    # Two heads without a bias, where whole rows are equal, and two with one.
    logits, bias = torch.stack([*kinds.values()])[:, :4], bias[:4].contiguous()
    experts, shares = choose(logits, bias, 8, FACTOR, FLOOR, on_logit)
    wanted, true = by_sort(logits, bias, 8, on_logit)
    for name, one, other in zip(kinds, experts, wanted, strict=True):
        assert torch.equal(one, other), name
    assert experts.dtype == torch.int32 and shares.dtype == torch.float32
    assert (shares.double() - true).abs().max() < 1e-6 * FACTOR
    equal = list(kinds).index("all equal")
    assert experts[equal, 0].tolist() == list(range(8)) and not torch.signbit(logits[equal]).any()
    if on_logit:
        zeros = list(kinds).index("both zeros")
        assert torch.signbit(logits[zeros]).any() and experts[zeros, 1].tolist() != list(range(0, 24, 3))


@pytest.mark.parametrize(("experts", "chosen"), ((16, 8), (16, 1), (16, 3), (8, 8), (2, 2), (1, 1)))
def test_other_counts_follow_the_same_rule(experts: int, chosen: int) -> None:
    source = torch.Generator().manual_seed(2)
    logits = torch.round(2.0 * torch.randn(41, 3, experts, generator=source))
    bias = torch.round(4.0 * torch.randn(3, experts, generator=source)) / 8.0
    found, shares = choose(logits, bias, chosen, FACTOR, FLOOR, False)
    wanted, true = by_sort(logits, bias, chosen, False)
    assert torch.equal(found, wanted) and (shares.double() - true).abs().max() < 1e-6 * FACTOR


def test_the_shares_of_the_specification_and_the_floor() -> None:
    """Two experts with the logits 1 and 0. The bias turns their order, and no share knows it."""
    bias = torch.tensor([[0.0, 9.0]])
    experts, shares = choose(torch.tensor([[[1.0, 0.0]]]), bias, 2, 5.16, 1e-12, False)
    assert experts[0, 0].tolist() == [0, 1]
    assert shares[0, 0].tolist() == pytest.approx([3.064243, 2.095757], abs=1e-6)
    low = choose(torch.full((1, 1, 2), -60.0), bias, 2, 5.16, 1e-12, False)[1]
    assert low[0, 0].tolist() == pytest.approx([5.16 * np.exp(-60.0) / 1e-12] * 2, rel=1e-5)


@pytest.mark.parametrize("on_logit", (False, True), ids=("bias on the score", "bias on the logit"))
def test_a_row_without_a_number_is_marked_and_the_others_stay_as_they_are(on_logit: bool) -> None:
    source = torch.Generator().manual_seed(3)
    logits, bias = torch.randn(7, 2, 16, generator=source), torch.randn(2, 16, generator=source)
    clean = choose(logits, bias, 4, FACTOR, FLOOR, on_logit)
    endless = float("inf")
    logits[1, 0, 9], logits[2, 1, 0], logits[3, 0, 5], logits[4, 1] = float("nan"), endless, -endless, -endless
    experts, shares = choose(logits, bias, 4, FACTOR, FLOOR, on_logit)
    lost = torch.zeros(7, 2, dtype=torch.bool)
    lost[1, 0] = True
    lost[2, 1] = lost[3, 0] = lost[4, 1] = on_logit  # a logistic score of 0 or 1 is a number
    assert (experts[lost] == torch.arange(4)).all() and shares[lost].isnan().all()
    assert shares[~lost].isfinite().all() and (experts.diff(dim=-1) > 0).all()
    same = torch.ones(7, 2, dtype=torch.bool)
    same[1, 0] = same[2, 1] = same[3, 0] = same[4, 1] = False
    assert torch.equal(experts[same], clean[0][same]) and same_bytes(shares[same], clean[1][same])
    bias[1, 3] = float("nan")
    shares = choose(logits[5:], bias, 4, FACTOR, FLOOR, on_logit)[1]
    assert shares[:, 1].isnan().all() and shares[:, 0].isfinite().all()


@pytest.mark.parametrize("on_logit", (False, True), ids=("bias on the score", "bias on the logit"))
def test_the_plain_twin_marks_the_same_rows_and_plain_maths_also_those_that_came_in_lost(on_logit: bool) -> None:
    source = torch.Generator().manual_seed(6)
    rows, router, bias = (torch.randn(shape, generator=source) for shape in ((9, 2, 16), (2, 16, 16), (2, 16)))
    rows[1, 0, 3], rows[2, 1, 5] = float("nan"), float("inf")
    logits = torch.stack([rows[:, head] @ router[head].T for head in range(2)], dim=1)
    found, parts = choose(logits, bias, 4, FACTOR, FLOOR, on_logit)
    rule = RouteRule(4, FACTOR, FLOOR, on_logit)
    experts, shares = ops.route_by_logistic(rows, router, bias, *rule, mark_lost=True)
    lost = torch.zeros(9, 2, dtype=torch.bool)
    lost[1, 0], lost[2, 1] = True, on_logit  # every score of the second one is 0 or 1, and that is a number
    assert torch.equal(found, experts.sort(dim=-1).values.int())
    assert torch.equal(parts.isnan().all(dim=-1), lost) and torch.equal(shares.isnan().all(dim=-1), lost)
    lost[2, 1] = True
    plain = plain_maths(MathsSizes(9, 9, 0, 128, 2, 16, 16, 1)).route(rows, router, bias, rule)
    assert torch.equal(plain.experts, found) and torch.equal(plain.shares.isnan().all(dim=-1), lost)


def test_a_row_has_the_same_bytes_in_any_place_any_share_and_either_order_in_memory() -> None:
    source = torch.Generator().manual_seed(4)
    logits, bias = torch.randn(29, 3, 32, generator=source), torch.randn(3, 32, generator=source)

    def run(part: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return choose(part, bias, 8, FACTOR, FLOOR, False)

    whole, order = run(logits), torch.randperm(29, generator=torch.Generator().manual_seed(5))
    shares = [run(logits[part]) for part in (slice(0, 1), slice(1, 22), slice(22, 29))]
    heads_first = logits.transpose(0, 1).contiguous().transpose(0, 1)
    assert not heads_first.is_contiguous()
    for place in (0, 1):
        assert same_bytes(run(logits[order])[place], whole[place][order])
        assert same_bytes(torch.cat([share[place] for share in shares]), whole[place])
        assert same_bytes(run(heads_first)[place], whole[place])
    assert [tuple(part.shape) for part in run(logits[:0])] == [(0, 3, 8)] * 2


def test_the_kernel_stays_inside_its_tensors(monkeypatch: pytest.MonkeyPatch) -> None:
    """15 pairs of row and head, so the second block is not full. Also where a whole row is no number."""
    logits, bias = torch.randn(5, 3, 16), torch.randn(3, 16)
    logits[4, 2] = float("nan")
    watch_memory(monkeypatch, logits, bias)
    choose(logits, bias, 4, FACTOR, FLOOR, False)


def test_tensors_that_do_not_fit_are_refused() -> None:
    logits, bias = torch.zeros(4, 2, 16), torch.zeros(2, 16)
    for wrong, other, chosen, words in ((logits.double(), bias, 8, "logits must be"), (logits[0], bias, 8, "logits must be"),
                                        (logits.transpose(1, 2), bias, 2, "side by side"), (logits, bias, 17, "cannot choose"),
                                        (logits, bias, 0, "cannot choose"), (logits[..., :12], bias, 8, "power of two"),
                                        (logits, bias[:1], 8, "bias must be"), (logits, bias.double(), 8, "bias must be")):
        with pytest.raises(ValueError, match=words):
            choose(wrong, other, chosen, FACTOR, FLOOR, False)


@pytest.mark.parametrize("name", a18.PASSES)
def test_the_measurement_runs_every_form(name: str, tmp_path: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """A18 with a few rows on a CPU: its marks are met, and plain torch gives the engine's numbers."""
    monkeypatch.setattr(a18, "NUMBER_ROWS", 7)
    args = kernel_bench.parser("a18", "A test.").parse_args(["--role", "worker", "--out", str(tmp_path)])
    bench = kernel_bench.Bench(guard.Run(args, args.role, args.out, tmp_path, tmp_path / "watch.jsonl"), device="cpu",
                               seconds=0.0, least_samples=1)
    work = a18.PASSES[name]
    a18.check_numbers(bench, name, work, 1)
    rows = work.make(5, torch.Generator().manual_seed(2))
    a18.time_forms(bench, name, work, rows, (2,))
    assert bench.written == 5
    if name != "choice":  # the interpreter's exponential is not torch's, so near scores may change places there
        assert not bench.missed
    fast, torch_form = work.fast(rows), work.in_torch(rows, 2)
    if name == "choice":
        assert torch.equal(torch_form[0], work.plain(rows)[0])
        assert (fast[0] == torch_form[0]).float().mean() > 0.99
    else:
        assert a18.distance(fast[0], torch_form[0])["far"] < 1e-5
