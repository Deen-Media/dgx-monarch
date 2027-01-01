"""The engine's clip times, by hand: which reads come before the clip and which step does the others.

Every job here has three streamed layers of 100 bytes and drives of 100 bytes
a second, so one read is one second.
"""
from __future__ import annotations

import pytest

from dgx_monarch.engine.api import Basis, Forecast, MachinePlan, Read, StagePlan
from dgx_monarch.engine.planner import (
    Growth,
    JobSize,
    LaneCost,
    MachineFacts,
    ModelSheet,
    Place,
    Size,
    StageCost,
    StepGroup,
    TimeCard,
    When,
)
from dgx_monarch.engine.planner.forecast import _read_bytes, forecast
from dgx_monarch.engine.planner.reading import read_order
from engine_sheet_helpers import level

QUICK, SLOW = 0.25, 10.0  # seconds of work in a step: reading sets the pace, or never does
LAYERS = (0, 1, 2)


def timed(steps: int, slots: int, *work: tuple[int | None, float], lent: int = 0, drives: tuple[float, ...] = (100.0,),
          ) -> Forecast:
    """Forecast a clip whose step groups take ``work``, given as steps and seconds."""
    groups = tuple(StepGroup(f"group {at}", count, (LaneCost("work", seconds, seconds, Growth.FIXED),))
                   for at, (count, seconds) in enumerate(work))
    size = Size("only", 128, steps, (), (StageCost("text", When.BEFORE, Place.EACH, 0, 20.0),
                                         StageCost("picture", When.AFTER, Place.EACH, 0, 5.0)))
    sheet = ModelSheet("made-up", 8, tuple(range(8)), len(drives), (), (), (level("light", 1.0, 2),), (size,),
                       (TimeCard("light", "only", len(drives), 128, 128, 128, groups),))
    machines = [MachineFacts(f"m{at}", 10_000, 10_000, 0, Basis.ASSUMED, drive) for at, drive in enumerate(drives)]
    plans = [MachinePlan(
        machine.name, 0, 128, at, 1, 10_000, (), tuple(range(3, 8)), LAYERS, 100, slots,
        read_order(LAYERS, steps, slots), (),
        (StagePlan("text", 0, Basis.ESTIMATED, tuple(range(3, 3 + lent))),)) for at, machine in enumerate(machines)]
    found = forecast(machines, plans, sheet, "light", size, JobSize("only", 128, steps))
    assert isinstance(found, Forecast), found
    return found


def reading(found: Forecast) -> list[tuple[int, float]]:
    """Each run of steps with the seconds its first machine reads in one of them."""
    return [(row.steps, next(lane.seconds.planned for lane in row.lanes if lane.lane == "reading"))
            for row in found.steps]


@pytest.mark.parametrize(("steps", "slots", "before", "runs"), [
    # Fewer slots than streamed layers: the last step has nothing to read ahead for.
    (1, 2, 2, [(1, 1)]),
    (2, 2, 2, [(1, 3), (1, 1)]),
    (4, 2, 2, [(3, 3), (1, 1)]),
    # As many slots: the first step is read before the clip, and each step reads the next one.
    (1, 3, 3, [(1, 0)]),
    (3, 3, 3, [(2, 3), (1, 0)]),
    # More slots: layer 0 of step 2 is read before the clip too, if there is a step 2.
    (1, 4, 3, [(1, 0)]),
    (2, 4, 4, [(1, 2), (1, 0)]),
    (3, 4, 4, [(1, 3), (1, 2), (1, 0)]),
])
def test_every_read_is_charged_once_and_where_it_happens(steps, slots, before, runs):
    found = timed(steps, slots, (None, QUICK))
    assert reading(found) == runs
    in_steps = sum(count * max(seconds, QUICK) for count, seconds in runs)
    assert found.clip is not None and found.clip.planned == pytest.approx(in_steps + 5.0)
    # A cold start also reads the five layers that stay, all in the first step.
    first = runs[0][1]
    assert found.whole is not None
    assert found.whole.planned == pytest.approx(20.0 + before + in_steps + 5.0 + (5 + first) - max(first, QUICK))
    assert before + sum(count * seconds for count, seconds in runs) == 3 * steps


def test_a_layer_read_in_two_parts_takes_the_time_of_one_layer():
    """Three parts of a layer of 100 bytes, two in the first read and one in the second."""
    whole = [Read(1, 0, 0, None, None), Read(1, 1, 1, None, None), Read(1, 2, 0, 1, 0)]
    halves = [Read(1, 0, 0, None, None), Read(1, 0, 1, None, None, part=1), Read(1, 1, 2, None, None),
              Read(1, 1, 3, None, None, part=1), Read(1, 2, 0, 1, 0), Read(1, 2, 1, 1, 0, part=1, after_part=1)]
    for reads, slots, each in ((whole, 2, None), (halves, 4, 2)):
        plan = MachinePlan("m0", 0, 128, 0, 3, 10_000, (), (), LAYERS, 100, slots, tuple(reads), (), (),
                           parts_per_read=each)
        assert dict(_read_bytes(plan)) == {None: 200, 1: 100}


def test_reading_behind_the_work_costs_the_clip_nothing():
    found = timed(4, 2, (None, SLOW))
    assert found.clip.planned == pytest.approx(4 * 10.0 + 5.0)
    assert not any(row.waits_for_reading for row in found.steps)
    assert found.whole is not None and found.whole.planned == pytest.approx(20.0 + 2 + 45.0)


def test_a_step_group_is_cut_only_where_the_reading_changes():
    found = timed(6, 2, (2, SLOW), (None, QUICK))
    assert [(row.name, row.steps) for row in found.steps] == [("group 0", 2), ("group 1", 3), ("group 1", 1)]
    assert found.clip.planned == pytest.approx(2 * 10 + 3 * 3 + 1 + 5)
    assert [(row.name, row.steps) for row in timed(2, 2, (2, SLOW), (None, QUICK)).steps] == [
        ("group 0", 1), ("group 0", 1)]


@pytest.mark.parametrize("lent", [0, 3])
def test_layers_that_stay_come_with_the_first_step_and_the_slowest_drive_sets_the_time(lent):
    """A layer that lent its memory to a stage before the steps is not read twice: none is there before step 1."""
    found = timed(2, 2, (None, QUICK), lent=lent, drives=(100.0, 50.0))
    assert [row.slowest_machine for row in found.steps] == ["m1", "m1"]
    assert found.clip is not None and found.clip.planned == pytest.approx(2 * (3 + 1) + 5)
    assert found.whole is not None and found.whole.planned == pytest.approx(20.0 + 2 * 2 + 13 + 2 * 5)
