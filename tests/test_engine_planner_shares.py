"""Who gets how many rows and heads: every way is tried here, and none is better than the planner's.

The brute force has its own arithmetic and knows nothing of how the planner looks for a cut.
"""
from __future__ import annotations

from dataclasses import replace
from fractions import Fraction
from itertools import product
from random import Random

import pytest

from dgx_monarch.engine.api import RunPlan
from dgx_monarch.engine.planner import make_plan
from dgx_monarch.engine.planner.shares import Work, share_out, split_rows
from engine_sheet_helpers import job, machine, sheet, time_card

PACES = (1.0, 0.99, 0.95, 0.918, 0.9, 0.85, 0.8)


def work(pace: float, rows: float, parts: float, fixed: float = 0.0) -> Work:
    return Work(Fraction(fixed) / Fraction(pace), Fraction(rows) / Fraction(pace), Fraction(parts) / Fraction(pace))


def sums(cut: tuple, tokens: int, parts: int, each: list[Work]) -> list[tuple[Fraction, Fraction]]:
    """Seconds with rows and seconds with parts of every machine."""
    return [(one.fixed + one.rows * rows / tokens, one.parts * held / parts)
            for one, rows, held in zip(each, *cut, strict=True)]


def every_way(tokens: int, block: int, parts: int, count: int) -> list[tuple]:
    """Every cut on the grid in which each machine has something of both."""
    blocks = -(-tokens // block)
    short = blocks * block - tokens
    rows = [(*(one * block for one in way[:-1]), way[-1] * block - short)
            for way in product(range(1, blocks + 1), repeat=count) if sum(way) == blocks]
    heads = [way for way in product(range(1, parts + 1), repeat=count) if sum(way) == parts]
    return list(product(rows, heads))


def step(cut: tuple, tokens: int, parts: int, each: list[Work]) -> Fraction:
    """A step in which parts start when the rows of all machines are there, and rows when all parts are."""
    made = sums(cut, tokens, parts, each)
    return max(rows for rows, _ in made) + max(heads for _, heads in made)


@pytest.mark.parametrize("tokens", [300, 1_280, 2_000])
@pytest.mark.parametrize("parts", [2, 5, 8])
def test_no_cut_between_two_machines_gives_a_shorter_step(tokens: int, parts: int) -> None:
    ways = every_way(tokens, 128, parts, 2)
    for pace, other, (rows, heads) in product(PACES, (False, True), ((15.7, 9.9), (3.0, 20.0), (20.0, 1.0))):
        each = [work(1.0, rows, heads, 0.3), work(pace, rows, heads, 0.3)]
        if other:
            each.reverse()
        found = share_out(tokens, 128, parts, each)
        assert found in ways
        assert step(found, tokens, parts, each) == min(step(way, tokens, parts, each) for way in ways)


def test_no_cut_is_better_at_any_pace_and_any_cost() -> None:
    """Also with work that is not the machine's own, such as the cable, and with a machine that is very slow."""
    chance = Random(7)  # noqa: S311 - only to choose cases
    for _ in range(150):
        tokens, parts = chance.randint(256, 3_000), chance.randint(2, 16)
        rows, heads, fixed, cable = (Fraction(chance.randint(low, 400), 10) for low in (1, 1, 0, 0))
        each = [Work(fixed / pace, rows / pace + cable, heads / pace)
                for pace in (Fraction(1), Fraction(chance.randint(5, 100), 100))]
        chance.shuffle(each)
        found = share_out(tokens, 128, parts, each)
        assert found is not None
        assert step(found, tokens, parts, each) == min(
            step(way, tokens, parts, each) for way in every_way(tokens, 128, parts, 2))


def test_no_cut_between_three_machines_is_better() -> None:
    for paces in ((1.0, 0.9, 0.8), (0.5, 1.0, 0.7), (1.0, 1.0, 1.0)):
        each = [work(pace, 10.0, 6.0) for pace in paces]
        found = share_out(1_500, 128, 7, each)
        assert found is not None and min(found.parts) >= 1 and sum(found.parts) == 7 and sum(found.rows) == 1_500
        assert step(found, 1_500, 7, each) == min(
            step(way, 1_500, 7, each) for way in every_way(1_500, 128, 7, 3))


@pytest.mark.parametrize("tokens", [30_737, 57_617, 72_547, 226_800 + 450])
def test_equal_machines_get_equal_halves(tokens: int) -> None:
    for block in (128, 512, 1_024, 4_096):
        found = share_out(tokens, block, 16, [work(1.0, 15.7, 9.9)] * 2)
        assert found is not None and found.parts == (8, 8)
        assert abs(found.rows[0] - found.rows[1]) < block and found.rows[0] % block == 0
        assert found.rows == split_rows(tokens, block, (1.0, 1.0))
    assert share_out(30_737, 1_024, 16, [work(1.0, 15.7, 9.9)] * 2) == ((15_360, 15_377), (8, 8))


@pytest.mark.parametrize(("pace", "calls", "heads"), [
    (1.0, 15, 8), (0.99, 15, 8), (0.95, 15, 8), (0.918, 14, 8), (0.9, 14, 8), (0.85, 14, 7), (0.8, 13, 7), (0.5, 10, 5)])
def test_the_shares_of_the_first_clip(pace: float, calls: int, heads: int) -> None:
    """30,737 rows in calls of 1,024 for a slower and a faster machine. A count by hand, rows first: at 0.918 the slower
    one takes 14 / 0.918 = 15.25 calls of time and the other 16.02, and with 15 calls it would take 16.34. Its 8 heads
    take 8.71, and the 9 of the other would take 9."""
    for rows, parts in ((31.4, 19.8), (16.0, 19.8)):  # as measured, and with faster kernels for the rows
        found = share_out(30_737, 1_024, 16, [work(pace, rows, parts), work(1.0, rows, parts)])
        assert found == ((calls * 1_024, 30_737 - calls * 1_024), (heads, 16 - heads))


def test_work_that_cannot_be_shared_is_none() -> None:
    each = [work(1.0, 1.0, 1.0)] * 3
    assert share_out(256, 128, 8, each) is None and share_out(1_000, 128, 2, each) is None
    assert share_out(1_000, 128, 1, each[:1]) == ((1_000,), (1,))


def test_without_measured_times_each_is_cut_by_pace_alone() -> None:
    """And the plan gives no time."""
    for times in ((), (time_card("middle", "large"),)):
        plan = make_plan([machine("a", pace=0.8), machine("b")], sheet(times=times), "light", job("small"))
        assert isinstance(plan, RunPlan) and plan.no_time
        slow, fast = plan.machines
        assert (slow.parts, fast.parts) == (7, 9)
        assert slow.rows / fast.rows == pytest.approx(0.8, abs=0.01)


def test_a_plan_on_a_coarser_grid_cuts_nowhere_else() -> None:
    model = replace(sheet(), rows_per_call=1_024)
    for pace in PACES:
        plan = make_plan([machine("a"), machine("b", pace=pace)], model, "light", job("small"))
        assert isinstance(plan, RunPlan) and plan.rows_per_call == 1_024
        assert plan.machines[1].first_row % 1_024 == 0
    with pytest.raises(ValueError, match="inside a call of 131072 rows"):
        replace(plan, rows_per_call=131_072)
    with pytest.raises(ValueError, match="choose a multiple of 128"):
        replace(model, rows_per_call=100)
