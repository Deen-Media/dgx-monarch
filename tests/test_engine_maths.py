"""Plain maths on the contract, sequences with borders, the calls of a clip, and the count of lost rows."""
from __future__ import annotations

from dataclasses import replace
from functools import partial
from pathlib import Path

import pytest
import torch

from dgx_monarch.engine import ops
from dgx_monarch.engine.link import NoLink, check_parts
from dgx_monarch.engine.loop import Work, load_step, run_steps
from dgx_monarch.engine.loop.work import need_no_lost_row
from dgx_monarch.engine.maths.contract import MathsSizes, RouteRule, TurnRule
from dgx_monarch.engine.maths.plain import plain_maths
from dgx_monarch.engine.models.magi2 import sublayers
from dgx_monarch.engine.models.magi2.choices import FIRST
from dgx_monarch.engine.models.magi2.small import SMALL, RandomWeights
from engine_border_model import BORDER, ROWS, TwoSequences
from engine_rank_helpers import run_ranks, seeded

SIZES = MathsSizes(300, 300, 0, 128, 4, 8, 16, 32)


def test_the_calls_of_a_rank_are_those_of_the_whole_clip() -> None:
    whole = replace(SIZES, borders=(100,))
    assert whole.sequences() == (range(0, 100), range(100, 300))
    assert whole.calls() == (range(0, 100), range(100, 228), range(228, 300))
    for first, rows, calls in ((0, 100, (range(0, 100),)), (100, 128, (range(0, 128),)),
                               (228, 72, (range(0, 72),)), (0, 228, (range(0, 100), range(100, 228)))):
        part = replace(whole, first_row=first, rows=rows)
        assert part.calls() == calls
        assert part.sequences(True) == whole.sequences() and part.calls(True) == whole.calls()
    assert replace(SIZES, rows_per_call=256).calls() == (range(0, 256), range(256, 300))
    assert replace(SIZES, first_row=300, rows=0).calls() == () and replace(SIZES, rows=0).sequences() == (range(0, 0),)


def test_a_clip_with_borders_gives_the_bytes_of_each_sequence_alone(tmp_path: Path) -> None:
    """On one rank, on two that are cut at the border or behind it, and with one of them that has no head or no row."""
    def final(name: str, model: TwoSequences) -> torch.Tensor:
        run_steps(model, NoLink(), rows=(model.rows,), heads=(model.heads,), folder=tmp_path / name)
        return load_step(tmp_path / name, 2, model.key).latent["state"]

    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        whole = final("whole", TwoSequences())
        first, second = final("first", TwoSequences(slice(0, BORDER))), final("second", TwoSequences(slice(BORDER, ROWS)))
    finally:
        torch.set_num_threads(threads)
    assert torch.equal(whole, torch.cat([first, second]))
    cuts = {"border": ([150, 270], [8, 8]), "behind": ([278, 142], [16, 0]), "before": ([128, 292], [0, 16]),
            "empty": ([420, 0], [6, 10])}
    ranks = run_ranks(tmp_path / "ranks", 2, [
        {"kind": "clip", "two_sequences": True, "folder": str(tmp_path / name), "rows": rows, "heads": heads}
        for name, (rows, heads) in cuts.items()])
    for at, name in enumerate(cuts):
        assert all("steps" in rank[at] for rank in ranks), (name, ranks[0][at])
        assert torch.equal(load_step(tmp_path / name, 2, TwoSequences().key).latent["state"], whole), name


def test_a_cut_inside_a_call_behind_a_border_is_refused() -> None:
    work = partial(Work, NoLink(), heads=(4,), piece_heads=2, cancelled=lambda: False)
    with pytest.raises(ValueError, match="behind one of the borders"):
        check_parts((256, 44), 300, 128, (100,))
    for heads in (0, 3):
        with pytest.raises(ValueError, match="choose a multiple of 2"):
            work(rows=(300,), heads_per_fill=heads)


@pytest.mark.parametrize(("per_fill", "fills"), [
    (None, (range(0, 2), range(2, 4), range(4, 6))), (4, (range(0, 4), range(4, 6))), (8, (range(0, 6),))])
def test_the_fills_of_a_rank_start_at_its_first_head(per_fill: int | None, fills: tuple[range, ...]) -> None:
    assert Work(NoLink(), (5,), (6,), 2, lambda: False, heads_per_fill=per_fill).fills() == fills


def test_counters_add_up_and_begin_again_with_each_step() -> None:
    work = Work(NoLink(), (5,), (4,), 1, lambda: False)
    number = torch.tensor(3)
    for _ in range(2):
        work.count("a", number)
    work.count("b", torch.tensor(5))
    assert number == 3 and list(work.counts().items()) == [("a", 6), ("b", 5)]
    work.begin_step(1)
    assert work.counts() == {}


def test_the_first_place_that_lost_a_row_is_named() -> None:
    work = Work(NoLink(), (5,), (4,), 1, lambda: False)
    rows = torch.zeros(5, 2, 3, dtype=torch.bfloat16)
    work.need_finite("layer 0", rows)
    need_no_lost_row(work.counts(), 4)
    rows[1, 0, 2], rows[1, 1, 1], rows[3, 0, 0] = torch.nan, torch.inf, -torch.inf
    work.need_finite("layer 1", rows)
    work.need_finite("layer 2", rows[1:2])
    with pytest.raises(FloatingPointError, match="step 4 went wrong in layer 1: 2 rows"):
        need_no_lost_row(work.counts(), 4)


def test_a_row_lost_on_one_rank_ends_the_clip_on_both_with_the_name_of_the_layer(tmp_path: Path) -> None:
    jobs = [{"kind": "clip", "magi2": {"job": "full"}, "folder": str(tmp_path / str(at)), "rows": [384, 257],
             "heads": [8, 8], "rank1": {"spoiled": f"block.layers.{name}.weight"}}
            for at, name in enumerate(("2.mlp.split_linear", "0.mlp.down_proj", "3.attention.linear_proj"))]
    for rank in run_ranks(tmp_path / "ranks", 2, jobs):
        for found, layer in zip(rank, (2, 0, 3), strict=True):
            assert found.get("error") == "FloatingPointError", found
            assert f"step 1 went wrong in layer {layer}: " in found["text"] and found["heard"] == []


def test_experts_rise_and_keep_their_own_share() -> None:
    maths, rule = plain_maths(SIZES), RouteRule(3, 2.0, 1e-12, False)
    rows, router, bias = seeded(1, 300, 4, 16), seeded(2, 4, 8, 16), seeded(3, 4, 8)
    rows[7, 2, 5] = torch.nan
    found = maths.route(rows, router, bias, rule)
    sound = rows.clone()
    sound[7, 2] = 0
    experts, shares = ops.route_by_logistic(sound, router, bias, *rule)
    assert found.experts.dtype == torch.int32 and bool((found.experts.diff(dim=-1) > 0).all())
    table, wanted = torch.zeros(300, 4, 8), torch.zeros(300, 4, 8)
    table.scatter_(2, found.experts.long(), found.shares)
    wanted.scatter_(2, experts, shares)
    assert bool(table[7, 2].isnan().sum() == 3)
    table[7, 2] = wanted[7, 2]
    assert torch.equal(table, wanted)


def test_the_expert_answers_do_not_depend_on_the_heads_of_a_bank() -> None:
    maths, weights, heads = plain_maths(replace(SIZES, heads=16)), RandomWeights(SMALL, 1), range(2, 6)
    rows = seeded(1, 300, 4, SMALL.expert_width).to(torch.bfloat16)
    router = seeded(2, 4, SMALL.experts, SMALL.expert_width)
    routed = maths.route(rows, router, torch.zeros(4, SMALL.experts), RouteRule(2, 1.0, 1e-12, False))
    numbers = ops.Activation(7.0, 1.702, 1.0)
    with weights.bank(1, heads) as bank:
        whole = maths.experts(rows, routed, bank, FIRST.gate_up_layout, numbers)
        with pytest.raises(ValueError, match="rows of 3 heads do not fit a bank of 4"):
            maths.experts(rows[:, 1:], routed, bank, FIRST.gate_up_layout, numbers)
    assert whole.loads.shape == (4, SMALL.experts) and int(whole.loads.sum()) == 300 * 4 * 2
    for at, head in enumerate(heads):
        with weights.bank(1, range(head, head + 1)) as bank:
            one = maths.experts(rows[:, at : at + 1], type(routed)(*(part[:, at : at + 1] for part in routed)), bank,
                                FIRST.gate_up_layout, numbers)
        assert torch.equal(one.rows[:, 0], whole.rows[:, at]) and torch.equal(one.loads[0], whole.loads[at])


def test_parts_add_up_from_the_first_to_the_last() -> None:
    parts = (torch.tensor([1e8]), torch.tensor([-1e8]), torch.tensor([1.0]))
    assert plain_maths(SIZES).add_up(parts, (1.0, 1.0, 0.5)).tolist() == [0.5]
    with pytest.raises(ValueError, match=r"shorter|longer"):
        plain_maths(SIZES).add_up(parts, (1.0, 1.0))


def test_a_walk_has_one_order_and_maths_take_only_the_rows_of_their_clip() -> None:
    weights = RandomWeights(SMALL, 1)
    maths, classes = plain_maths(replace(SIZES, rows=5, all_rows=5)), torch.zeros(5, dtype=torch.int64)
    state = seeded(1, 5, SMALL.state_width).to(torch.bfloat16)
    work = Work(NoLink(), (5,), (16,), 2, lambda: False)
    here = sublayers.Pass(SMALL, FIRST, weights, work, maths, classes, torch.zeros(5, SMALL.turned_pairs))
    wanted, before = here.wanted(1, sublayers.ATTENTION), state.clone()
    walk = maths.walk(sublayers.stream_recipe(SMALL, FIRST), state, classes, False)
    answer = torch.ones(5, SMALL.width, dtype=torch.bfloat16)
    for early in (lambda: walk.cross(answer, wanted), lambda: walk.finish(answer)):
        with pytest.raises(RuntimeError, match="begin with start"):
            early()
    assert walk.start(wanted).source is None
    with pytest.raises(RuntimeError, match="has started"):
        walk.start(wanted)
    assert not torch.equal(walk.finish(answer), before) and torch.equal(state, before)
    with pytest.raises(ValueError, match="6"):
        maths.linear(torch.zeros(6, SMALL.width), here.weight(1, "mlp.split_linear.weight"), torch.zeros(6, dtype=torch.int64))
    with pytest.raises(ValueError, match="6"):
        maths.turned(torch.zeros(5, 2, 8), torch.ones(1, 8), classes, 1e-6, torch.zeros(6, 2), TurnRule(2, 2))
