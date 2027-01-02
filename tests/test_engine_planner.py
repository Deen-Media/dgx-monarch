"""The engine planner: the worked memory table, clip times, refusals and odd machines.

Every number comes from the made-up sheets of engine_sheet_helpers.
"""
from __future__ import annotations

from dataclasses import replace
from itertools import product

import pytest

from dgx_monarch.engine.api import Alternative, Basis, RunPlan, from_json, to_json
from dgx_monarch.engine.planner import (
    JobSize,
    MachineFacts,
    ModelSheet,
    Place,
    StageCost,
    StepGroup,
    TimeCard,
    When,
    make_plan,
)
from dgx_monarch.engine.planner.reading import read_order
from dgx_monarch.engine.planner.shares import split, split_rows, spread
from dgx_monarch.refusal import RefusalClass
from engine_sheet_helpers import GIB, STEPS, TOKENS, gib, job, lanes, level, machine, machines, sheet, size, time_card


def planned(pair: list[MachineFacts], model: ModelSheet, name: str, what: JobSize) -> RunPlan:
    plan = make_plan(pair, model, name, what)
    assert isinstance(plan, RunPlan), plan
    return plan


@pytest.mark.parametrize(("name", "what", "buffers", "allowed", "slots", "resident", "total", "read_gb"), [
    ("light", "small", (1.4, 0.6, 0.7, 1.4, 0.9), 22.3, (3, 10.1), (12, 40.5), 107.7, 87),
    ("middle", "large", (3.3, 1.4, 1.7, 3.3, 2.2), 28.9, (2, 12.1), (5, 30.2), 106.0, 201),
    ("full", "long", (4.3, 1.8, 2.2, 4.3, 2.9), 31.5, (2, 24.0), (1, 12.0), 102.3, 451),
])
def test_the_three_columns_of_the_memory_table(name, what, buffers, allowed, slots, resident, total, read_gb):
    plan = planned(machines(2), sheet(times=()), name, job(what))  # no times: as many layers stay as fit
    for row in plan.machines:
        amounts = [line.bytes / GIB for line in row.memory]
        assert amounts[0] == pytest.approx(10.4)
        assert amounts[1:6] == pytest.approx(buffers, abs=0.06)
        assert sum(amounts[:7]) == pytest.approx(allowed, abs=0.06)
        assert amounts[7] == pytest.approx(34.8)
        assert (row.slots, len(row.resident_layers)) == (slots[0], resident[0])
        assert amounts[8:] == pytest.approx((slots[1], resident[1]), abs=0.06)
        assert row.total_bytes / GIB == pytest.approx(total, abs=0.1)
        assert row.read_bytes_per_step / 1e9 == pytest.approx(read_gb, abs=0.5)


@pytest.mark.parametrize(("name", "what", "at_five", "at_four"), [
    ("light", "small", 17.4, 21.7), ("middle", "large", 44.1, 50.2), ("full", "long", 90.2, 112.7),
])
def test_reading_stays_hidden_at_both_drive_speeds(name, what, at_five, at_four):
    for speed, expected in ((5.0e9, at_five), (4.0e9, at_four)):
        plan = planned([machine("a", read=speed), machine("b", read=speed)], sheet(), name, job(what))
        assert plan.forecast is not None
        step = plan.forecast.steps[0]
        reading = [row.seconds.planned for row in step.lanes if row.lane == "reading"]
        assert reading == pytest.approx([expected] * 2, abs=0.06)
        assert not step.waits_for_reading


def clock(text: str) -> int:
    minutes, seconds = text.split(":")
    return int(minutes) * 60 + int(seconds)


@pytest.mark.parametrize(("name", "what", "times"), [
    ("light", "small", ("7:36", "7:52", "8:08")),
    ("middle", "large", ("23:48", "25:51", "27:53")),
    ("full", "long", ("33:52", "38:06", "42:20")),
])
def test_the_clip_times_of_equal_steps(name, what, times):
    forecast = planned(machines(2), sheet(), name, job(what)).forecast
    assert forecast is not None
    clip = forecast.clip
    assert (clip.quick, clip.planned, clip.slow) == pytest.approx([clock(text) for text in times], abs=0.6)
    assert forecast.whole is not None and forecast.whole.planned >= clip.planned + 20.0


def test_the_clip_time_with_protected_steps():
    """Three steps at the slower level and the rest at the faster one, with a surcharge on the rest."""
    slow_steps = time_card("middle", "large").groups[0].lanes
    quick_steps = lanes((24.68 + 2.47, 13.14, 4.9, 2.7, 1.4), 70.9 + 2.47)
    groups = (StepGroup("protected", 3, slow_steps), StepGroup("fast", None, quick_steps))
    card = replace(time_card("middle", "large"), groups=groups)
    forecast = planned(machines(2), sheet(times=(card,)), "middle", job("large")).forecast
    assert forecast is not None
    assert [(row.name, row.steps) for row in forecast.steps] == [("protected", 3), ("fast", 12), ("fast", 1)]
    clip = forecast.clip
    assert (clip.quick, clip.planned, clip.slow) == pytest.approx(
        [clock(text) for text in ("15:20", "18:19", "21:19")], abs=0.6)
    short = planned(machines(2), sheet(times=(card,)), "middle", job("large", steps=2)).forecast
    assert short is not None and [(row.name, row.steps) for row in short.steps] == [("protected", 1)] * 2


def test_slow_reading_sets_the_step_and_is_named():
    plan = planned([machine("a"), machine("b", read=1.0e9)], sheet(), "middle", job("large"))
    assert plan.forecast is not None
    step = plan.forecast.steps[0]
    assert (step.slowest_machine, step.waits_for_reading) == ("b", True)
    assert step.step.quick == step.step.slow == pytest.approx(201, abs=0.5)


def test_no_time_is_said_and_never_guessed():
    model = sheet()
    assert "3 machine(s)" in (planned(machines(3), model, "light", job("small")).no_time or "")
    assert "no measured step time" in (planned(machines(2), model, "light", job("large")).no_time or "")
    beyond = planned(machines(2), model, "light", job("small", tokens=TOKENS["small"] + 2_501))
    assert beyond.forecast is None and "tokens" in (beyond.no_time or "")
    untimed = replace(size("small"), stages=(replace(size("small").stages[1], seconds=None),))
    # The steps were measured, so they are said. What is not known is named, and no sum hides it.
    partly = planned(machines(2), sheet(sizes=(untimed, size("large"), size("long"))), "light", job("small")).forecast
    assert partly is not None and (partly.clip, partly.whole, partly.untimed) == (None, None, ("picture",))
    assert partly.all_steps.planned == pytest.approx(sum(row.steps * row.step.planned for row in partly.steps))
    text, picture = size("small").stages
    untimed = replace(size("small"), stages=(replace(text, seconds=None), picture))
    partly = planned(machines(2), sheet(sizes=(untimed, size("large"), size("long"))), "light", job("small")).forecast
    assert partly is not None and partly.clip is not None and (partly.whole, partly.untimed) == (None, ("text",))


def test_more_text_costs_more_time():
    model = sheet()
    short, long = (planned(machines(2), model, "light", job("small", tokens=tokens)).forecast
                   for tokens in (TOKENS["small"], TOKENS["small"] + 1_850))
    assert short is not None and long is not None
    assert 1.0 < long.steps[0].step.planned - short.steps[0].step.planned < 3.0


def test_an_unmeasured_stage_is_named_as_open():
    model = sheet(sizes=(size("small", decode=None), size("large"), size("long")))
    plan = planned(machines(2), model, "light", job("small"))
    assert plan.unmeasured == ("picture",)
    assert [stage.bytes for stage in plan.machines[0].stages] == [gib(4.0), None]
    assert planned(machines(2), model, "light", job("large")).unmeasured == ()


def test_a_stage_borrows_the_slots_first_and_then_whole_layers():
    plan = planned(machines(2), sheet(), "light", job("small"))
    first, last = plan.machines
    picture = first.stages[1]
    # The working buffers of the steps are gone by then: lines 1 to 5 of the table.
    spare = (first.limit_bytes - first.total_bytes + first.slots * first.layer_bytes
             + sum(line.bytes for line in first.memory[1:6]))
    lent = len(picture.lent_layers)
    assert lent == 1 and set(picture.lent_layers) <= set(first.resident_layers)
    assert spare + (lent - 1) * first.layer_bytes < gib(20.0) <= spare + lent * first.layer_bytes
    assert first.stages[0].lent_layers == ()  # four GiB fit beside the steps
    assert [stage.name for stage in last.stages] == ["text"]


def test_a_stage_that_never_fits_is_refused():
    model = sheet(sizes=(size("small", decode=70.0), size("large"), size("long")))
    refusal = make_plan(machines(2), model, "light", job("small"))
    assert not isinstance(refusal, RunPlan)
    assert (refusal.code, refusal.machine, refusal.refusal_class) == ("stage_memory", "a", RefusalClass.CAPACITY)
    assert "picture" in refusal.reason and refusal.memory[-1].bytes == gib(70.0)
    assert Alternative("light", "large") in refusal.alternatives


def smallest_limit(name: str, what: str) -> int:
    """The bytes the steps need on the first of two machines with no layer resident."""
    row = planned(machines(2), sheet(), name, job(what)).machines[0]
    return row.total_bytes - len(row.resident_layers) * row.layer_bytes


def test_the_limit_is_met_to_the_byte():
    model = sheet(sizes=(size("small", decode=0.0), size("large", decode=0.0), size("long", decode=0.0)))
    least = smallest_limit("full", "long")
    exact = replace(machine("a"), limit_bytes=least)
    plan = planned([exact, machine("b")], model, "full", job("long"))
    assert plan.machines[0].total_bytes == least
    assert plan.machines[0].resident_layers == ()
    assert len(plan.machines[1].resident_layers) == 1

    refusal = make_plan([replace(exact, limit_bytes=least - 1), machine("b")], model, "full", job("long"))
    assert not isinstance(refusal, RunPlan)
    assert (refusal.code, refusal.machine) == ("memory", "a")
    assert (refusal.needed_bytes, refusal.allowed_bytes) == (least, least - 1)
    assert sum(line.bytes for line in refusal.memory) == least
    assert Alternative("light", "small") in refusal.alternatives
    assert Alternative("full", "long") not in refusal.alternatives
    assert "light at size small" in refusal.reason


def test_one_more_layer_stays_as_soon_as_it_fits():
    row = planned(machines(2), sheet(), "light", job("small")).machines[0]
    enough = replace(machine("a"), limit_bytes=row.total_bytes + row.layer_bytes)
    for limit, kept in ((enough.limit_bytes, 13), (enough.limit_bytes - 1, 12)):
        plan = planned([replace(enough, limit_bytes=limit), machine("b")], sheet(), "light", job("small"))
        assert [len(each.resident_layers) for each in plan.machines] == [kept, 12]


def test_a_refusal_with_nothing_to_offer_says_so():
    refusal = make_plan([machine("a", limit=40.0), machine("b")], sheet(), "light", job("small"))
    assert not isinstance(refusal, RunPlan)
    assert refusal.alternatives == () and "No other level, size or length" in refusal.reason


@pytest.mark.parametrize(("name", "what", "code"), [("none", "small", "unknown_level"), ("light", "none", "unknown_size")])
def test_an_unknown_name_is_refused_with_the_known_ones(name, what, code):
    refusal = make_plan(machines(2), sheet(), name, JobSize(what, 30_000, STEPS))
    assert not isinstance(refusal, RunPlan)
    assert refusal.code == code and ("light" in refusal.reason or "small" in refusal.reason)


@pytest.mark.parametrize(("count", "resident", "slots"), [(1, 4, 3), (2, 12, 3), (4, 17, 3)])
def test_one_two_and_four_machines_are_different_plans(count, resident, slots):
    share = 2 / count
    model = sheet(times=(time_card("light", "small", count=count, share=share),))
    plan = planned(machines(count), model, "light", job("small"))
    assert [row.parts for row in plan.machines] == [16 // count] * count
    assert [row.first_part for row in plan.machines] == list(range(0, 16, 16 // count))
    ends = [row.first_row + row.rows for row in plan.machines]
    assert [row.first_row for row in plan.machines] == [0, *ends[:-1]] and ends[-1] == TOKENS["small"]
    assert all(row.first_row % 128 == 0 for row in plan.machines)
    assert {(len(row.resident_layers), row.slots) for row in plan.machines} == {(resident, slots)}
    assert all(bool(row.exchanges) == (count > 1) for row in plan.machines)
    assert plan.forecast is not None
    assert plan.forecast.steps[0].step.quick == pytest.approx(27.70 * share, abs=0.01)
    assert plan.counts[0].number == TOKENS["small"] * 16 * 8 * 36 * STEPS  # the same work on any number


def test_a_model_that_fits_whole_reads_nothing_in_the_steps():
    model = sheet(levels=(level("light", 1.0, 3),), times=())
    plan = planned(machines(2), model, "light", job("small"))
    for row in plan.machines:
        assert (row.slots, row.reads, row.streamed_layers, row.read_bytes_per_step) == (0, (), (), 0)
        assert len(row.resident_layers) == 36


def test_a_model_without_banks_is_planned_too():
    model = sheet(bank_layers=())
    row = planned(machines(2), model, "light", job("small")).machines[0]
    assert (row.resident_layers, row.streamed_layers, row.slots) == ((), (), 0)
    refusal = make_plan([machine("a", limit=50.0), machine("b")], model, "light", job("small"))
    assert not isinstance(refusal, RunPlan) and refusal.code == "memory"


def test_too_many_machines_for_the_work_is_refused():
    few_parts = make_plan(machines(4), sheet(parts=3), "light", job("small"))
    few_rows = make_plan(machines(4), sheet(), "light", job("small", tokens=3 * 128))
    for refusal in (few_parts, few_rows):
        assert not isinstance(refusal, RunPlan)
        assert (refusal.code, refusal.refusal_class) == ("too_many_machines", RefusalClass.PHYSICS)


def test_a_slower_machine_gets_fewer_rows_and_the_step_is_shorter():
    model = sheet()
    pair = [machine("a", pace=0.8), machine("b")]
    plan = planned(pair, model, "light", job("small"))
    slow, fast = plan.machines
    assert slow.rows < fast.rows and slow.rows % 128 == 0
    assert (slow.parts, fast.parts) == (7, 9)
    assert slow.layer_bytes < fast.layer_bytes
    assert len(slow.resident_layers) > len(fast.resident_layers)
    assert plan.forecast is not None
    # An even split would take 1/0.8 of the paced work on the slow machine.
    assert 27.70 < plan.forecast.steps[0].step.quick < 0.6 + 27.10 / 0.8


def test_a_small_gap_moves_rows_but_no_whole_part():
    plan = planned([machine("a", pace=0.97), machine("b")], sheet(), "light", job("small"))
    assert [row.parts for row in plan.machines] == [8, 8]
    assert plan.machines[0].rows < plan.machines[1].rows
    assert plan.forecast is not None and plan.forecast.steps[0].slowest_machine == "a"


def test_machines_with_unequal_memory_keep_unequal_layers():
    plan = planned([machine("a", used=20.0), machine("b", limit=115.0)], sheet(), "light", job("small"))
    assert [len(row.resident_layers) for row in plan.machines] == [10, 14]
    assert plan.forecast is not None
    reading = [row.seconds.planned for row in plan.forecast.steps[0].lanes if row.lane == "reading"]
    assert reading[0] > reading[1]


def test_the_read_order_wraps_into_the_next_step():
    reads = read_order((1, 3, 4), steps=2, slots=2)
    assert [(r.step, r.layer, r.slot, r.after_step, r.after_layer) for r in reads] == [
        (1, 1, 0, None, None), (1, 3, 1, None, None),  # before the first step
        (1, 4, 0, 1, 1),
        (2, 1, 1, 1, 3),  # the next step's first layer, while layer 4 is still to come
        (2, 3, 0, 1, 4), (2, 4, 1, 2, 1),
    ]


def test_a_whole_clip_never_reads_into_a_slot_in_use():
    plan = planned(machines(2), sheet(), "light", job("small"))
    row = plan.machines[0]
    assert len(row.reads) == STEPS * len(row.streamed_layers)
    held: dict[int, tuple[int, int]] = {}
    for read in row.reads:
        before = held.get(read.slot)
        assert before == (None if read.after_step is None else (read.after_step, read.after_layer))
        held[read.slot] = (read.step, read.layer)
    assert [(read.step, read.layer) for read in row.reads] == [
        (step, layer) for step in range(1, STEPS + 1) for layer in row.streamed_layers]


@pytest.mark.parametrize("count", [1, 5, 36])
def test_resident_layers_are_spread_evenly_around_the_loop(count):
    for keep in range(count + 1):
        kept = spread(range(count), keep)
        assert len(kept) == keep
        if keep:
            gaps = [(after - before) % count or count for before, after in zip(kept, kept[1:] + kept[:1], strict=True)]
            assert max(gaps) - min(gaps) <= 1


def test_shares_are_whole_and_complete():
    assert split(16, (1.0, 1.0)) == (8, 8)
    assert split(17, (1.0, 1.0)) == (9, 8)
    assert split(16, (0.5, 1.0, 0.5)) == (4, 8, 4)
    assert split(1, (1.0, 1.0)) is None
    assert split_rows(300, 128, (1.0, 1.0)) == (128, 172)  # the short block is the last one
    assert split_rows(30_737, 1024, (1.0, 1.0)) == (15_360, 15_377)
    assert split_rows(128, 128, (1.0,)) == (128,)


def test_every_machine_gets_a_unit_when_there_are_enough():
    assert split(2, (0.25, 1.0)) == (1, 1)
    assert split(2, (1.0, 0.25)) == (1, 1)
    assert split(10, (0.01, 1.0, 1.0)) == (1, 5, 4)  # pace decides the other nine
    # One unit each for the two slowest takes the third below one unit as well.
    assert split(4, (0.01, 0.01, 0.6, 1.0)) == (1, 1, 1, 1)
    assert split(3, (0.01, 0.01, 1.0, 1.0)) is None
    assert split_rows(200, 128, (0.25, 1.0)) == (128, 72)
    assert split_rows(200, 128, (1.0, 0.25)) == (128, 72)
    plan = planned([machine("a", pace=0.25), machine("b")], sheet(parts=2), "light", job("small", tokens=200))
    assert [(row.rows, row.parts) for row in plan.machines] == [(128, 1), (72, 1)]


@pytest.mark.parametrize("units", range(1, 13))
def test_a_split_keeps_the_slowest_machine_near_the_best(units):
    for paces in ((1.0, 1.0), (0.1, 1.0), (1.0, 0.3, 0.05), (0.2, 0.2, 1.0), (0.5, 0.9, 1.0, 2.5)):
        found = split(units, paces)
        if units < len(paces):
            assert found is None
            continue
        assert found is not None and sum(found) == units and min(found) >= 1
        ways = [way for way in product(range(1, units + 1), repeat=len(paces)) if sum(way) == units]
        best = min(max(count / pace for count, pace in zip(way, paces, strict=True)) for way in ways)
        # Rounding may leave one machine with a unit more than the best way gives it, never with two.
        assert all((count - 1) / pace <= best for count, pace in zip(found, paces, strict=True))


def test_exchanges_follow_the_layers_and_cover_what_others_hold():
    plan = planned([machine("a", pace=0.8), machine("b")], sheet(), "light", job("small"))
    slow, fast = plan.machines
    assert [entry.layer for entry in slow.exchanges] == [*sorted([*range(40), *range(2, 38), *range(2, 38)]), None]
    assert [entry.name for entry in slow.exchanges][2:5] == ["keys and values", "expert inputs", "expert results"]
    assert slow.exchanges[0].receive_bytes == fast.rows * 1_000
    assert slow.exchanges[3].receive_bytes == -(-fast.rows * 1_600 * 7 // 16)
    # On the way back a machine gets its own rows from the parts it does not hold.
    assert slow.exchanges[4].receive_bytes == -(-slow.rows * 1_600 * 9 // 16)
    assert fast.exchanges[4].receive_bytes == -(-fast.rows * 1_600 * 7 // 16)
    assert (slow.exchanges[-1].name, slow.exchanges[-1].receive_bytes) == ("prediction", fast.rows * 200)


def test_the_plan_is_pure_and_survives_json():
    first, second = (planned(machines(2), sheet(), "middle", job("large")) for _ in range(2))
    assert first == second and to_json(first) == to_json(second)
    assert from_json(to_json(first), RunPlan) == first


def test_facts_that_contradict_themselves_are_errors():
    with pytest.raises(ValueError, match="at least one machine"):
        make_plan([], sheet(), "light", job("small"))
    with pytest.raises(ValueError, match="twice"):
        make_plan([machine("a"), machine("a")], sheet(), "light", job("small"))
    with pytest.raises(ValueError, match="above its memory"):
        replace(machine("a"), total_bytes=gib(100))
    with pytest.raises(ValueError, match="beyond"):
        sheet(bank_layers=(40,))
    with pytest.raises(ValueError, match="does not have"):
        sheet(times=(replace(time_card("light", "small"), level="none"),))
    with pytest.raises(ValueError, match="slots"):
        level("light", 1.0, 1)
    with pytest.raises(ValueError, match="rest of the steps"):
        TimeCard("light", "small", 2, 10, 1, 20, (StepGroup("all", 4, lanes((1, 1, 1, 1, 1), 6)),))


def test_an_offer_with_an_unmeasured_stage_is_no_promise():
    """Nobody measured the decode of the small size, so it may not stand under "These fit"."""
    model = sheet(sizes=(size("small", decode=None), size("large"), size("long")))
    tight = [machine("a", limit=68.0), machine("b", limit=68.0)]
    refusal = make_plan(tight, model, "middle", job("small"))
    assert not isinstance(refusal, RunPlan)
    assert refusal.alternatives == (Alternative("light", "small", ("picture",)),)
    assert "These fit" not in refusal.reason
    assert "never measured: level light at size small (picture)" in refusal.reason
    wide = make_plan(machines(2), sheet(sizes=(size("small", decode=70.0), size("large", decode=None), size("long"))),
                     "light", job("small"))
    assert not isinstance(wide, RunPlan)
    sure, _, unsure = wide.reason.partition("These may fit")
    assert "level light at size long" in sure and "size large" not in sure
    assert "level light at size large (picture)" in unsure


def test_layers_lent_before_the_steps_and_the_first_slots_are_read_in():
    text, picture = size("small").stages
    model = sheet(sizes=(replace(size("small"), stages=(replace(text, bytes=gib(40.0)), picture)),), times=(
        time_card("light", "small"),))
    plan = planned([machine("a"), machine("b", read=4.0e9)], model, "light", job("small"))
    assert [len(row.stages[0].lent_layers) for row in plan.machines] == [7, 7]
    assert plan.forecast is not None and plan.forecast.whole is not None
    # Three slots before the first step, and the machine with the slower drive sets the time. All layers come in the
    # first step, those that stay too, and there the drive works for longer than the rest.
    row, first = plan.machines[1], plan.forecast.steps[0].step
    assert plan.forecast.clip is not None
    fill, every = 3 * row.layer_bytes / 4.0e9, 36 * row.layer_bytes / 4.0e9
    assert every > first.planned
    assert plan.forecast.whole.planned - plan.forecast.clip.planned == pytest.approx(20.0 + fill + every - first.planned)

    quick = planned([machine("a", read=9e9), machine("b", read=9e9)], sheet(), "light", job("small")).forecast
    assert quick is not None and quick.whole is not None and quick.clip is not None
    fill = 3 * plan.machines[0].layer_bytes / 9.0e9
    assert quick.whole.quick - quick.clip.quick == pytest.approx(20.0 + fill)  # all layers come beside the work


@pytest.mark.parametrize("count", [2, 4])
def test_each_place_runs_its_stage_on_the_right_machines(count):
    amount = gib(8.0) + 1
    stages = tuple(StageCost(place.value, When.AFTER, place, amount, 1.0, Basis.MEASURED) for place in Place)
    model = sheet(sizes=(replace(size("small"), stages=stages),), times=())
    plan = planned(machines(count), model, "light", job("small"))
    ran = {place.value: [(at, stage.bytes) for at, row in enumerate(plan.machines) for stage in row.stages
                         if stage.name == place.value] for place in Place}
    everywhere = range(count)
    assert ran == {
        "first": [(0, amount)], "last": [(count - 1, amount)], "each": [(at, amount) for at in everywhere],
        "split": [(at, gib(8.0) // count + 1) for at in everywhere]}
    assert {stage.basis for row in plan.machines for stage in row.stages} == {Basis.MEASURED}


def test_every_lane_follows_its_own_rule():
    """A slower machine and a longer text. The card was timed on 15,238 of 30,470 rows and 8 of 16 parts."""
    plan = planned([machine("a", pace=0.8), machine("b")], sheet(), "light", job("small", tokens=32_320))
    slow = plan.machines[0]
    assert (slow.rows, slow.parts) == (14_464, 7)
    assert plan.forecast is not None
    rows, longer = 14_464 / 15_238, 32_320 / 30_470
    lanes_of = {name: {row.lane: row.seconds.quick for row in plan.forecast.steps[0].lanes if row.machine == name}
                for name in "ab"}
    got = lanes_of["a"]
    # The step is the longest work with rows and the longest with parts, and who is done earlier waits.
    sums = {name: (row["attention"] + row["dense"] + row["streams"] + row["cable"], row["experts"])
            for name, row in lanes_of.items()}
    step = max(row[0] for row in sums.values()) + max(row[1] for row in sums.values())
    assert plan.forecast.steps[0].step.quick == pytest.approx(step)
    for name, row in sums.items():
        assert lanes_of[name].pop("waiting for the other machines") == pytest.approx(step - sum(row))
    assert got == pytest.approx({
        "attention": 8.84 * rows * longer / 0.8, "experts": 12.96 * 7 / 8 * longer / 0.8,
        "dense": 4.1 * rows / 0.8, "streams": 1.2 * rows / 0.8,
        "cable": 0.6 * rows,  # the cable is as fast as ever
        "reading": slow.read_bytes_per_step / 5.0e9})


def test_every_line_says_where_its_amount_comes_from():
    guessed = [replace(each, used_basis=Basis.ASSUMED) for each in machines(2)]
    measured = replace(level("light", 3.375, 3), basis=Basis.MEASURED)
    for pair, one, system, weights in (
            (machines(2), level("light", 3.375, 3), Basis.MEASURED, Basis.ESTIMATED),
            (guessed, measured, Basis.ASSUMED, Basis.MEASURED)):
        for row in planned(pair, sheet(levels=(one,), times=()), "light", job("small")).machines:
            assert row.memory[0].basis is system
            assert {line.basis for line in row.memory[7:]} == {weights}
    plan = planned(machines(2), sheet(sizes=(size("small", decode=None),), times=()), "light", job("small"))
    assert [stage.basis for stage in plan.machines[0].stages] == [Basis.ESTIMATED, None]
    with pytest.raises(TypeError, match="used_basis"):
        MachineFacts("a", 1, 1, 0, read_bytes_per_second=1.0)  # type: ignore[call-arg]
