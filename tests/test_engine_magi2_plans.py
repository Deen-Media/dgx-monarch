"""Run plans for real clips: the six cases that were counted by hand, and every clip that the model offers."""
from __future__ import annotations

from collections.abc import Iterator
from dataclasses import replace
from fractions import Fraction
from itertools import product
from pathlib import Path

import pytest

from dgx_monarch.engine.api import OPERATIONS, PLAIN, KernelChoice, MachinePlan, Refusal, RunPlan
from dgx_monarch.engine.models.magi2 import Magi2Job, Magi2Sheet
from dgx_monarch.engine.models.magi2.planning import (
    BLOCK,
    LAST_BANK,
    ROWS_PER_CALL,
    Known,
    kernel_lines,
    plain_lines,
    planner_sheet,
)
from dgx_monarch.engine.models.magi2.sizes import RATES, SIZES, clip_length
from dgx_monarch.engine.planner import (
    MOST_BYTES,
    Growth,
    LaneCost,
    MachineFacts,
    StepGroup,
    TimeCard,
    facts_as_read,
    make_plan,
)
from dgx_monarch.engine.planner.reading import fill_order, kept_fills

GIB = 2**30
REAL = Magi2Sheet()
WHOLE = round(121.6 * GIB)
KERNELS = tuple(KernelChoice(name, "a kernel") for name in OPERATIONS)
DRIVE = 5.6e9


def spark(name: str = "a", *, free: float = 110.6, pace: float = 1.0, keep: float = 0.0) -> MachineFacts:
    """A Spark on which other programs leave so many GiB. What is free by default leaves them 11."""
    return facts_as_read(name, available_bytes=round(free * GIB), whole_bytes=WHOLE, program_bytes=7 * GIB,
                         read_bytes_per_second=DRIVE, pace=pace, keep_free_bytes=round(keep * GIB))


def clip(width: int, height: int, rate: str, seconds: str | Fraction, rows: int | None = None, steps: int = 2) -> Magi2Job:
    """A clip with so many rows in all, or with 77 rows of text."""
    made = Magi2Job(width, height, Fraction(rate), Fraction(seconds), 77, 1, steps)
    return made if rows is None else replace(made, text_rows=77 + rows - made.rows(REAL))


def planned(made: Magi2Job, *machines: MachineFacts, level: str = "nvfp4", times: tuple[TimeCard, ...] = (),
            stages: dict[str, Known] | None = None) -> RunPlan | Refusal:
    sheet, size = planner_sheet(made, REAL, KERNELS, times, stages)
    return make_plan(machines, sheet, level, size)


SMALL, FAST, LARGE = (clip(896, 512, "12.5", "5.2", 30_737), clip(896, 512, "25", "5.04", 57_617),
                      clip(1280, 720, "12.5", "6", 72_547))
LINES = ("streams", "queries, keys, values and answers", "expert rows and their sums", "one piece of expert heads",
         "middle of the dense parts")


@pytest.mark.parametrize(("made", "count", "by_hand", "room", "kept", "total", "read"), [
    (SMALL, 2, (0.7, 0.6, 0.7, 1.2, 0.9), 0.9, 12, 108.1, 87.0),
    (FAST, 2, (1.3, 1.1, 1.3, 2.2, 1.8), 1.7, 11, 109.1, 90.6),
    (LARGE, 2, (1.7, 1.4, 1.7, 2.8, 2.2), 2.1, 10, 108.1, 94.2),
    (SMALL, 1, (1.4, 1.1, 1.4, 1.2, 1.9), 1.7, 5, 104.9, 224.7),
    (FAST, 1, (2.6, 2.0, 2.6, 2.2, 3.5), 3.2, 4, 105.7, 231.9),
    (LARGE, 1, (3.3, 2.5, 3.3, 2.8, 4.4), 4.0, 4, 109.9, 231.9),
])
def test_the_six_cases_that_were_counted_by_hand(made, count, by_hand, room, kept, total, read) -> None:
    """The same layers stay, and as much is read. The room for the kernels differs, because here each part of it is
    named: 0.1 to 0.9 GiB less on one Spark, where no rows travel, and up to 0.8 more on two. The program is 7.0 and
    not 6.6, as for a job that is checked before its start."""
    plan = planned(made, *[spark(name) for name in "ab"[:count]])
    assert isinstance(plan, RunPlan) and plan.tokens == made.rows(REAL)
    fuller = max(plan.machines, key=lambda row: row.total_bytes)
    lines = {row.name: row.bytes / GIB for row in fuller.memory}
    assert [lines.pop(name) for name in LINES] == pytest.approx(by_hand, abs=0.08)
    assert lines.pop("system and other programs") == pytest.approx(11.0, abs=0.001)
    assert lines.pop("the program itself") == 7.0
    assert lines.pop("weights held whole") == pytest.approx(34.8, abs=0.02)
    assert lines.pop("read slots") == pytest.approx(3 * 3.375, abs=0.001)
    assert lines.pop("resident layers") == pytest.approx(kept * 3.375 * 2 / count, abs=0.002)
    assert lines.pop("room for the kernels") + lines.pop("rows on their way between machines", 0.0) == pytest.approx(
        room, abs=0.95)
    assert not lines
    for row in plan.machines:
        assert (len(row.resident_layers), row.slots, row.parts_per_read, row.reads_per_layer) == (kept, 3, 8, 2 // count)
        assert row.read_bytes_per_step / 1e9 == pytest.approx(read, abs=0.06)
    assert -0.6 < fuller.total_bytes / GIB - total < 1.4


def need_whole(plan: RunPlan, layers: range) -> None:
    """No row, head or layer is missing or double, no machine passes its limit, and the reads are those of the order."""
    assert [row for part in plan.machines for row in (part.first_row, part.first_row + part.rows)][1:-1] == [
        row.first_row for row in plan.machines[1:] for _ in range(2)]
    assert sorted(head for row in plan.machines for head in range(row.first_part, row.first_part + row.parts)) == list(
        range(16))
    assert sum(row.rows for row in plan.machines) == plan.tokens and plan.machines[0].first_row == 0
    for row in plan.machines:
        assert row.total_bytes <= row.limit_bytes <= MOST_BYTES
        assert sorted(row.resident_layers + row.streamed_layers) == list(layers)
        assert row.first_row % ROWS_PER_CALL == 0 and row.slot_bytes is not None
        need_slots(row)
        stay = kept_fills(row)
        assert [(read.layer, read.part) for read in row.reads] == [
            each for each in fill_order(row, plan.steps) if each not in stay]


def need_slots(row: MachinePlan) -> None:
    lines = {line.name: line.bytes for line in row.memory}
    assert row.slot_bytes is not None
    assert lines["read slots"] == row.slots * row.slot_bytes
    assert lines["resident layers"] == len(kept_fills(row)) * row.slot_bytes
    assert row.parts_per_read is not None and row.parts_per_read <= 8
    assert row.parts_per_read * row.reads_per_layer >= row.parts


def offered() -> Iterator[tuple[int, int, str, Fraction]]:
    """Every listed size at both rates, in four lengths from one frame group to the longest."""
    for size, rate in product(SIZES, RATES):
        for seconds in (Fraction(1), Fraction(26, 5), Fraction(10), Fraction(30)):
            yield size.width, size.height, str(rate.frames_per_second), seconds


@pytest.mark.parametrize("case", list(offered()), ids=lambda case: f"{case[0]}x{case[1]}-{float(Fraction(case[2]))}-{float(case[3])}")
def test_every_clip_gets_a_sound_plan_or_a_refusal_with_its_arithmetic(case: tuple) -> None:
    made = clip(*case)
    sheet, size = planner_sheet(made, REAL, KERNELS)
    for free, pace, count in product(range(60, 121, 12), (1.0, 0.918, 0.80), (1, 2)):
        machines = [spark("a", free=free, pace=pace), spark("b", free=free)][:count]
        found = make_plan(machines, sheet, "nvfp4", size)
        if isinstance(found, RunPlan):
            need_whole(found, range(2, 38))
            continue
        assert found.needed_bytes is not None and found.allowed_bytes == MOST_BYTES
        assert found.missing_bytes == found.needed_bytes - found.allowed_bytes > 0
        assert sum(row.bytes for row in found.memory) == found.needed_bytes
        assert f"{found.missing_bytes / GIB:.2f} GiB are missing" in found.reason or found.missing_bytes < GIB // 100
        assert f"system and other programs {WHOLE / GIB - free:.2f}" in found.reason


def test_all_paces_and_all_amounts_of_free_memory() -> None:
    """Finer steps on the plan's own clip, with times, so that the heads move too. Either Spark may be the slower one."""
    kept: dict[tuple[int, int], int] = {}
    for free, hundredths, turned in product(range(60, 121, 4), range(80, 101, 4), (False, True)):
        machines = [spark("a", free=free, pace=hundredths / 100), spark("b", free=free)]
        plan = planned(SMALL, *(reversed(machines) if turned else machines), times=(card(quick=0.5),))
        if isinstance(plan, Refusal):
            assert free < 84
            continue
        need_whole(plan, range(2, 38))
        slow = next(row for row in plan.machines if row.machine == "a")
        assert slow.parts <= 8
        stay = len(plan.machines[0].resident_layers)
        assert stay >= kept.get((hundredths, turned), 0)  # more free memory never keeps fewer layers
        kept[hundredths, turned] = stay
    assert min(kept.values()) >= 9


def card(quick: float = 1.0) -> TimeCard:
    """The measured parts of a step of 25.6 seconds on each of two Sparks, all as long as ``quick`` says."""
    lanes = (("attention", 7.5, Growth.ROWS_TIMES_TOKENS, True), ("experts", 9.9, Growth.PARTS, True),
             ("dense", 4.3, Growth.ROWS, True), ("streams", 3.7, Growth.ROWS, True), ("cable", 0.2, Growth.ROWS, False))
    return TimeCard("nvfp4", "540p", 2, 30_737, 30_000, 31_500, (StepGroup("all", None, tuple(
        LaneCost(name, seconds * quick, seconds * quick, growth, paced) for name, seconds, growth, paced in lanes)),))


def test_times_that_were_handed_in_give_a_forecast_and_what_is_unknown_is_named() -> None:
    plan = planned(SMALL, spark("a"), spark("b"), times=(card(),))
    assert isinstance(plan, RunPlan) and plan.forecast is not None
    assert plan.forecast.steps[0].step.planned == pytest.approx(25.6, abs=0.01)
    assert plan.forecast.clip is None and plan.forecast.untimed == (
        "reading the text", "opening the weights", "making the pictures", "making the sound")
    known = {"reading the text": Known(GIB, 5.0), "opening the weights": Known(None, 2.0),
             "making the pictures": Known(None, 8.0), "making the sound": Known(GIB, 2.0)}
    plan = planned(replace(SMALL, steps=16), spark("a"), spark("b"), times=(card(),), stages=known)
    assert isinstance(plan, RunPlan) and plan.forecast is not None and plan.unmeasured == ()
    assert plan.forecast.clip is not None and plan.forecast.whole is not None
    assert plan.forecast.clip.planned == pytest.approx(16 * 25.6 + 10.0, abs=0.1)
    slots = 3 * 3.624 / 5.6  # the first step reads all 36 layers in 23.3 seconds, which is less than it takes
    assert plan.forecast.whole.planned - plan.forecast.clip.planned == pytest.approx(7.0 + slots, abs=0.1)
    alone = planned(SMALL, spark("a"), times=(card(),))
    assert isinstance(alone, RunPlan) and alone.forecast is None and "for 1 machine(s)" in (alone.no_time or "")


@pytest.mark.parametrize(("quick", "kept"), [(0.5, 12), (1.0, 12), (1.3, 11), (1.6, 5), (2.0, 0)])
def test_no_more_layers_stay_than_the_drive_makes_useful(quick: float, kept: int) -> None:
    """A layer is read in 0.647 seconds. The drive may be busy for half of the step: 12.8 s are 19 layers, so 17 would
    be useful where 12 fit. In a step of twice that length none has to stay."""
    plan = planned(SMALL, spark("a"), spark("b"), times=(card(quick),))
    assert isinstance(plan, RunPlan)
    assert [len(row.resident_layers) for row in plan.machines] == [kept, kept]


def test_an_uneven_share_is_read_in_two_fills_of_nearly_equal_size() -> None:
    """Nine heads are five and four. Eight and one would take two slots of eight for every layer that stays."""
    plan = planned(SMALL, spark("a", pace=0.8), spark("b"), times=(card(),))
    assert isinstance(plan, RunPlan)
    slow, fast = plan.machines
    assert (slow.parts, slow.parts_per_read, slow.reads_per_layer) == (7, 7, 1)
    assert (fast.parts, fast.parts_per_read, fast.reads_per_layer) == (9, 5, 2)
    assert [(read.layer, read.part) for read in fast.reads[:2]] == [(fast.streamed_layers[0], 0), (fast.streamed_layers[0], 1)]
    assert sum(fast.bytes_of(read) for read in fast.reads) == plan.steps * fast.read_bytes_per_step


def test_memory_that_shall_stay_free_comes_off_the_limit() -> None:
    plan, tight = planned(SMALL, spark()), planned(SMALL, spark(keep=10.0))
    assert isinstance(plan, RunPlan) and isinstance(tight, RunPlan)
    (most,), (less,) = plan.machines, tight.machines
    assert (most.limit_bytes, less.limit_bytes, less.kept_free_bytes) == (MOST_BYTES, MOST_BYTES - 10 * GIB, 10 * GIB)
    assert (len(most.resident_layers), len(less.resident_layers)) == (5, 4)
    refusal = planned(SMALL, spark(keep=60.0))
    assert isinstance(refusal, Refusal) and refusal.allowed_bytes == MOST_BYTES - 60 * GIB
    assert "because 60.00 GiB are to stay free" in refusal.reason
    with pytest.raises(ValueError, match="nothing is left for a clip"):
        spark(keep=111.0)


def test_a_refusal_says_what_would_fit_instead() -> None:
    """The longest clip at 720p and 25 pictures a second has 676,800 picture rows, too many for any Spark."""
    refusal = planned(clip(1280, 720, "25", 30), spark())
    assert isinstance(refusal, Refusal)
    offers = {(row.size, row.frames, row.machines) for row in refusal.alternatives if row.level == "nvfp4"}
    lengths = {size: frames for size, frames, _ in offers}
    assert set(lengths) == {"720p", "540p"} and lengths["720p"] < lengths["540p"]
    for size, pixels in (("720p", (1280, 720)), ("540p", (896, 512))):
        frames = lengths[size]
        fits = Fraction(frames, 25)
        assert clip_length(REAL, fits, 25).written_frames == frames
        assert isinstance(planned(clip(*pixels, "25", fits), spark()), RunPlan)
        assert isinstance(planned(clip(*pixels, "25", fits + 1), spark()), Refusal)
    assert f"level nvfp4 at size 720p with {lengths['720p']} frames" in refusal.reason
    middle = planned(clip(1280, 720, "25", "10"), spark())
    assert isinstance(middle, Refusal)
    assert ("nvfp4", "720p", 2) in {(row.level, row.size, row.machines) for row in middle.alternatives}
    assert "level nvfp4 at size 720p on 2 such machines" in middle.reason
    assert isinstance(planned(clip(1280, 720, "25", "10"), spark("a"), spark("b")), RunPlan)


def test_the_check_before_a_job_and_the_plan_tell_one_story() -> None:
    """With plain operations on one machine the lines of both are the same, name by name and byte by byte."""
    from dgx_monarch.engine.models.magi2.needs import count_needs, count_stages
    from dgx_monarch.engine.parts.picture.published import CODER
    from dgx_monarch.engine.parts.sound.published import EAR_44K, HELD_NUMBERS, PIECE

    made = clip(448, 256, "12.5", "5.2")
    asked = (made, REAL, CODER, EAR_44K, HELD_NUMBERS, PIECE, "cuda")
    needs, stages = count_needs(*asked), count_stages(*asked)
    sheet, size = planner_sheet(made, REAL, stages=stages)
    plan = make_plan([spark()], sheet, "nvfp4", size)
    assert isinstance(plan, RunPlan) and {row.kernel for row in plan.kernels} == {PLAIN}
    lines = {row.name: row.bytes for row in plan.machines[0].memory}
    bank = lines[LAST_BANK]
    for row in needs.steps[1:-1]:
        assert lines.pop(row.name) == row.bytes, row.name
    assert lines.pop("weights held whole") == needs.steps[0].bytes == needs.weights_held - bank
    assert set(lines) == {"system and other programs", "the program itself", "read slots", "resident layers"}
    film = {row.name: row.bytes for row in needs.film}
    both = {row.name: row.bytes or 0 for row in plan.machines[0].stages if row.name.startswith("making")}
    writer = film["the program that writes the film"]
    assert max(both["making the pictures"] - writer, both["making the sound"]) == film["the larger of both decoders"]


def test_the_plain_pass_holds_more_than_the_kernels() -> None:
    for rows, tokens, parts in ((15_377, 30_737, 8), (72_547, 72_547, 16), (1, 300, 1)):
        plain, fast = (sum(row.line(rows, tokens, parts).bytes for row in lines)
                       for lines in (plain_lines(REAL), kernel_lines(REAL)))
        assert plain > fast


def test_the_room_for_the_kernels_covers_what_they_ask_for() -> None:
    import torch

    from dgx_monarch.engine.kernels.expert_groups import Grouping, GroupRoom
    from dgx_monarch.engine.kernels.expert_layout import ExpertShape, tiles_bf16
    from dgx_monarch.engine.kernels.experts_bf16 import PieceBuffers

    shape = ExpertShape(REAL.expert_width, REAL.expert_hidden, REAL.experts, REAL.chosen, 8)
    tokens = 30_737
    spare = max(tile.rows for tile in tiles_bf16("bf16"))
    asked = PieceBuffers.planned_bytes(shape, shape.rows(tokens, 1), spare) + GroupRoom.planned_bytes(
        Grouping(buffers=2), shape, REAL.experts, torch.bfloat16)
    line = next(row for row in kernel_lines(REAL) if row.name == "one piece of expert heads").line(15_377, tokens, 8)
    assert asked <= line.bytes < asked + 2**21


def test_a_slot_holds_every_fill_with_its_whole_blocks() -> None:
    """The planes of the published files start anywhere, here at every odd place that the two kinds can have."""
    from dgx_monarch.engine.weights.buffers import ALIGN
    from dgx_monarch.engine.weights.fills import fill_of

    assert BLOCK == ALIGN
    plan = planned(SMALL, spark("a"), spark("b"))
    assert isinstance(plan, RunPlan)
    planes = (4096 * 256 * 2048, 512 * 1024 * 2048, 4096 * 32 * 2048, 512 * 128 * 2048)  # of eight heads
    for odd in (0, 1, 3, 2_048, 4_095):
        fill = fill_of(2, 0, [(Path("layer"), 10**9 * at + odd, nbytes) for at, nbytes in enumerate(planes)])
        assert plan.machines[0].slot_bytes is not None and fill.slot_bytes <= plan.machines[0].slot_bytes
        assert plan.machines[0].slot_bytes - fill.slot_bytes <= 9 * BLOCK + 8 * 2_048  # and the numbers of each expert
