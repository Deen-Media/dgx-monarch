"""Who gets how many rows and heads: every way is tried here, and none is better than the planner's.

The brute force has its own arithmetic and knows nothing of how the planner looks for a cut.
"""
from __future__ import annotations

from dataclasses import replace
from fractions import Fraction
from itertools import product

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


@pytest.mark.parametrize("tokens", [300, 1_280, 2_000])
@pytest.mark.parametrize("parts", [2, 5, 8])
def test_no_cut_between_two_machines_is_better(tokens: int, parts: int) -> None:
    """Better is a longest sum that is shorter by more than one call of rows, or an equal one with less waiting."""
    ways = every_way(tokens, 128, parts, 2)
    for pace, other, (rows, heads) in product(PACES, (False, True), ((15.7, 9.9), (3.0, 20.0), (20.0, 1.0))):
        each = [work(1.0, rows, heads, 0.3), work(pace, rows, heads, 0.3)]
        if other:
            each.reverse()
        found = share_out(tokens, 128, parts, each)
        assert found in ways
        mine = sums(found, tokens, parts, each)
        best = min(max(map(sum, sums(way, tokens, parts, each))) for way in ways)
        call = max(one.rows for one in each) * 128 / tokens
        longest = max(map(sum, mine))
        assert longest <= best + call
        # For these heads no other rows give a shorter sum, not by a hair.
        same_heads = [way for way in ways if way[1] == found.parts]
        assert longest == min(max(map(sum, sums(way, tokens, parts, each))) for way in same_heads)
        # And no other number of heads that is as good lets the machines wait less.
        waits = max(row[0] for row in mine) + max(row[1] for row in mine) - longest
        for count in range(1, parts):
            here = [sums(way, tokens, parts, each) for way in ways if way[1][0] == count]
            least = min(max(map(sum, row)) for row in here)
            if least <= best + call:
                assert waits <= max(max(a for a, _ in row) + max(b for _, b in row) - least
                                    for row in here if max(map(sum, row)) == least)


def test_no_rows_of_three_machines_are_better() -> None:
    for paces in ((1.0, 0.9, 0.8), (0.5, 1.0, 0.7), (1.0, 1.0, 1.0)):
        each = [work(pace, 10.0, 6.0) for pace in paces]
        found = share_out(1_500, 128, 7, each)
        assert found is not None and min(found.parts) >= 1 and sum(found.parts) == 7 and sum(found.rows) == 1_500
        ways = [way for way in every_way(1_500, 128, 7, 3) if way[1] == found.parts]
        assert max(map(sum, sums(found, 1_500, 7, each))) == min(
            max(map(sum, sums(way, 1_500, 7, each))) for way in ways)


@pytest.mark.parametrize("tokens", [30_737, 57_617, 72_547, 226_800 + 450])
def test_equal_machines_get_equal_halves(tokens: int) -> None:
    for block in (128, 512, 1_024, 4_096):
        found = share_out(tokens, block, 16, [work(1.0, 15.7, 9.9)] * 2)
        assert found is not None and found.parts == (8, 8)
        assert abs(found.rows[0] - found.rows[1]) < block and found.rows[0] % block == 0
        assert found.rows == split_rows(tokens, block, (1.0, 1.0))
    assert share_out(30_737, 1_024, 16, [work(1.0, 15.7, 9.9)] * 2) == ((15_360, 15_377), (8, 8))


@pytest.mark.parametrize("pace", PACES)
def test_the_sums_are_equal_on_both_whichever_is_slower(pace: float) -> None:
    """The plan's own case, 30,737 rows in calls of 1,024. Both sums end within one call of each other."""
    call = 15.7 * 2 * 1_024 / 30_737 / pace
    for each in ([work(1.0, 31.4, 19.8), work(pace, 31.4, 19.8)], [work(pace, 31.4, 19.8), work(1.0, 31.4, 19.8)]):
        found = share_out(30_737, 1_024, 16, each)
        assert found is not None
        first, last = (float(sum(row)) for row in sums(found, 30_737, 16, each))
        assert abs(first - last) <= call
        assert max(first, last) <= 51.2 / (1 + pace) + call
        slow = 0 if each[0].rows > each[1].rows else 1
        assert found.parts[slow] <= 8


def test_work_that_cannot_be_shared_is_none() -> None:
    each = [work(1.0, 1.0, 1.0)] * 3
    assert share_out(256, 128, 8, each) is None and share_out(1_000, 128, 2, each) is None
    assert share_out(1_000, 128, 1, each[:1]) == ((1_000,), (1,))


def test_without_measured_times_each_is_cut_by_pace_alone() -> None:
    """Nobody knows then how rows and parts weigh against each other, and the plan gives no time."""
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
