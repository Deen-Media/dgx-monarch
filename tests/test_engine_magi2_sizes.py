"""Which clips MAGI-2 makes, what a client sees of it, and what a plan says. Chapter 15, and chapters 23 to 25 for bytes."""
from __future__ import annotations

from collections import Counter
from dataclasses import replace
from fractions import Fraction
from itertools import pairwise
from math import ceil

import pytest

from dgx_monarch.engine.api import Basis, InputFile, Job, Refusal, RunPlan
from dgx_monarch.engine.models.magi2 import Magi2Job, Magi2Sheet, sizes
from dgx_monarch.engine.models.magi2.planning import (
    LEVELS,
    ROUTED_ROWS,
    clip_of,
    description,
    planner_sheet,
    stored_sizes,
    writer_bytes,
)
from dgx_monarch.engine.models.magi2.sizes import LENGTHS, RATES, SIZES, Standing, clip_length, judge
from dgx_monarch.engine.models.magi2.small import SMALL, RandomWeights
from dgx_monarch.engine.models.magi2.tensors import BANK, tensor_table
from dgx_monarch.engine.planner import MachineFacts, make_plan

REAL = Magi2Sheet()
JOB = Job("magi2", "nvfp4", "720p", "a small red kite", 7)

# S-SIZE-5: width, height, rate, seconds; then T, FD, FW, J and picture rows.
CHECKED = (
    (896, 512, "12.5", "5.2", 17, 65, 65, 224, 30_464),
    (1280, 720, "12.5", "6", 20, 77, 77, 266, 72_000),
    (1280, 720, "12.5", "10", 32, 125, 125, 431, 115_200),
    (1280, 720, "25", "4", 26, 101, 102, 176, 93_600),
    (1280, 720, "25", "10", 63, 249, 250, 431, 226_800),
    (1280, 720, "25", "30", 188, 749, 750, 1_292, 676_800),
)


@pytest.mark.parametrize("row", CHECKED)
def test_the_printed_lengths_and_row_counts(row: tuple) -> None:
    """S-SIZE-3, S-SIZE-4 and S-SIZE-5."""
    width, height, rate, seconds, *wanted, rows = row
    found = clip_length(REAL, seconds, rate)
    assert list(found[:4]) == wanted
    job = Magi2Job(width, height, Fraction(rate), Fraction(seconds), 19, 0, 16)
    assert job.rows(REAL) == rows + found.sound_rows + 19
    if seconds == "4":
        assert job.rows(REAL) == 93_795  # the published total


def test_lengths_are_exact_fractions() -> None:
    """S-SIZE-3: in floating point some lengths land a hair above a whole number and add a slice."""
    traps = [hundredths for hundredths in range(1, 3001) for rate, extra in ((12.5, 0), (25.0, 1))
             if max(1, 1 + ceil((rate * (hundredths / 100) - 1 - extra) / 4))
             != clip_length(REAL, hundredths / 100, rate).slices]
    assert traps, "no length of two digits shows the trap any more"
    assert clip_length(REAL, 5.2, 12.5) == clip_length(REAL, "5.2", "12.5") == clip_length(REAL, Fraction(26, 5), 12.5)


def test_the_last_frame_is_written_twice_at_25_only_and_sound_follows_the_file() -> None:
    """S-SIZE-3, S-SIZE-4 and, against the smaller model's rule, S-SIZE-6."""
    for rate, extra in ((25, 1), (12.5, 0)):
        for tenths in range(1, 301):
            length = clip_length(REAL, Fraction(tenths, 10), rate)
            assert length.decoded_frames == 4 * length.slices - 3
            assert length.written_frames == length.decoded_frames + extra >= Fraction(tenths, 10) * Fraction(rate)
            seconds = Fraction(length.written_frames) / Fraction(rate)
            assert (length.sound_rows - 1) * 1024 < seconds * 44100 <= length.sound_rows * 1024
    assert clip_length(REAL, 10, 25).sound_rows != 25 * 10
    assert clip_length(REAL, "0.01", 25)[:3] == (1, 1, 2)  # a clip has one slice at least
    with pytest.raises(ValueError, match="longer than 0"):
        clip_length(REAL, 0, 25)
    with pytest.raises(ValueError, match="no other rate"):
        clip_length(REAL, 1, 24)


def test_the_listed_sizes() -> None:
    """S-SIZE-1: six shapes at two heights, all on the grid, width before height."""
    wanted = {"720p": "1280x720 720x1280 1120x832 832x1120 960x960 1472x640",
              "540p": "896x512 512x896 832x624 624x832 720x720 1120x480"}
    for name, text in wanted.items():
        rows = [row for row in SIZES if row.name == name]
        assert " ".join(f"{row.width}x{row.height}" for row in rows) == text
        assert [row.shape for row in rows] == ["16:9", "9:16", "4:3", "3:4", "1:1", "21:9"]
    assert all(row.width % 16 == row.height % 16 == 0 for row in SIZES)


def test_every_part_of_the_range_has_a_standing_and_a_reason() -> None:
    """S-SIZE-1 and S-SIZE-2. Nothing is called tested, because this engine has made no clip."""
    lines = [*SIZES, *RATES, *LENGTHS, sizes.OTHER_SIZE, sizes.OFF_THE_GRID, sizes.OTHER_RATE, sizes.OTHER_LENGTH]
    assert all(line.reason.endswith(".") for line in lines)
    assert {line.standing for line in lines} == {Standing.ADVANCED, Standing.REFUSED}
    assert not sizes.TESTED_CLIPS
    assert [float(row.frames_per_second) for row in RATES] == [25.0, 12.5]
    assert all(low.most == high.least for low, high in pairwise(LENGTHS))
    assert (LENGTHS[0].least, LENGTHS[-1].most) == (0, 30)


@pytest.mark.parametrize(("clip", "standing", "says"), [
    ((1280, 720, 25, 10), Standing.ADVANCED, "The makers list this size"),
    ((896, 512, 12.5, 5.2), Standing.ADVANCED, "The makers list this size"),
    ((848, 480, 25, 10), Standing.ADVANCED, "do not list this size"),
    ((1280, 720, 25, 1), Standing.ADVANCED, "shorter than 4 seconds"),
    ((1280, 720, 25, 30), Standing.ADVANCED, "up to 30 seconds"),
    ((1280, 720, 12.5, Fraction(377, 25) * 2), Standing.ADVANCED, "up to 30 seconds"),  # what 30 seconds give
    ((1280, 720, 25, 30.1), Standing.REFUSED, "at most 30 seconds"),
    ((1280, 720, 12.5, 31), Standing.REFUSED, "at most 30 seconds"),
    ((1280, 720, 25, 0), Standing.REFUSED, "longer than 0"),
    ((1280, 720, 24, 10), Standing.REFUSED, "25 or 12.5 frames per second"),
    ((1280, 724, 25, 10), Standing.REFUSED, "multiples of 16"),
    ((1288, 720, 30, 40), Standing.REFUSED, "multiples of 16"),
    ((0, 720, 25, 10), Standing.REFUSED, "multiples of 16"),
])
def test_the_standing_of_a_clip(clip: tuple, standing: Standing, says: str) -> None:
    """S-SIZE-1 and S-SIZE-2."""
    verdict = judge(REAL, *clip)
    assert verdict.standing is standing and says in verdict.reason


def test_a_clip_is_tested_only_when_this_very_one_is_on_record(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sizes, "TESTED_CLIPS", frozenset({(1280, 720, Fraction(25), 63)}))
    assert judge(REAL, 1280, 720, 25, 10).standing is Standing.TESTED
    for other in ((1280, 720, 25, 9), (1280, 720, 12.5, 10), (720, 1280, 25, 10)):
        assert judge(REAL, *other).standing is Standing.ADVANCED


def test_what_a_client_sees() -> None:
    """S-SIZE-1 and S-SIZE-2: every listed shape, both rates, one frame group to 30 seconds, and the usual clip first."""
    offer = description()
    assert [(size.name, len(size.shapes)) for size in offer.sizes] == [("720p", 6), ("540p", 6)]
    for size in offer.sizes:
        assert [(r.frames_per_second, r.frames, r.least_frames, r.most_frames, r.frame_step) for r in size.rates] == [
            (25.0, 250, 2, 750, 4), (12.5, 125, 1, 377, 4)]
        for shape in size.shapes:
            for rate in size.rates:
                for frames in (rate.least_frames, rate.frames, rate.most_frames):
                    seconds = Fraction(frames) / Fraction(rate.frames_per_second)
                    clip = (shape.width, shape.height, rate.frames_per_second, seconds)
                    assert judge(REAL, *clip).standing is not Standing.REFUSED
                    assert clip_length(REAL, seconds, rate.frames_per_second).written_frames == frames
    assert not any(level.installed for level in offer.levels)  # nothing can read weights yet


def test_a_job_becomes_a_clip() -> None:
    """S-SIZE-2: the usual clip is 720p, 25 frames per second, ten seconds."""
    usual = clip_of(JOB, text_rows=19)
    assert usual == Magi2Job(1280, 720, Fraction(25), Fraction(10), 19, 7, 16)
    assert isinstance(usual, Magi2Job) and usual.rows(REAL) == 226_800 + 431 + 19
    guessed = clip_of(JOB)
    assert isinstance(guessed, Magi2Job) and guessed.text_rows == len(JOB.text) + 2
    given = clip_of(replace(JOB, size="540p", shape="9:16", frames=102, files=(InputFile("first picture", "ab" * 32),)), 5)
    assert isinstance(given, Magi2Job) and given.locked_first
    assert (given.width, given.height, given.length(REAL).slices) == (512, 896, 26)


@pytest.mark.parametrize(("change", "code"), [
    ({"frames": 251}, "length_not_offered"), ({"frames": 754}, "length_not_offered"),
    ({"frames_per_second": 24.0}, "unknown_rate"), ({"shape": "2:1"}, "unknown_shape"), ({"steps": 100}, "steps_not_offered"),
    ({"level": "int4"}, "unknown_level"), ({"seed": 2**64}, "seed_too_large"), ({"text": " "}, "missing_input"),
    ({"files": (InputFile("reference", "ab" * 32),)}, "unknown_input_file"),
])
def test_what_is_not_offered_is_refused(change: dict, code: str) -> None:
    refusal = clip_of(replace(JOB, **change))
    assert isinstance(refusal, Refusal) and refusal.code == code


def _levels(sheet: Magi2Sheet) -> dict:
    return {row.name: row for row in planner_sheet(Magi2Job(1280, 720, Fraction(25), Fraction(10), 19, 7, 16), sheet)[0].levels}


def test_the_planned_weights_are_those_of_the_published_files() -> None:
    """S-NV-1, S-NV-2 and S-I8-1 against the bytes of chapter 23: what is left over are headers and markers."""
    published = {"nvfp4": (272_247_247_592, 304 * 19 + 72 * 40), "nvfp4-experts": (298_293_752_216, 72 * 37),
                 "int8": (485_841_366_288, 304 * 72 + 72 * 93)}
    for name, level in _levels(REAL).items():
        held, banks = stored_sizes(REAL, LEVELS[name])
        total = held + banks
        assert banks == 36 * 16 * level.part_bytes
        assert level.held_bytes == stored_sizes(REAL, LEVELS["bf16"])[0]  # widened to BF16 from every set
        if name == "bf16":
            assert total == 965_086_119_424
        else:
            files, markers = published[name]
            assert 0 < files - markers - total < 41 * 8_192, name


def test_the_planned_weights_of_the_small_copy_are_the_ones_it_holds() -> None:
    weights = RandomWeights(SMALL, 1)
    level = _levels(SMALL)["bf16"]
    table = tensor_table(SMALL)
    assert level.held_bytes == sum(weights[name].nbytes for name, row in table.items() if row.part != BANK)
    assert level.part_bytes == SMALL.piece_heads * sum(part.nbytes for part in weights.fused_expert_head(1, 0))


def _machines(gib: int) -> list[MachineFacts]:
    return [MachineFacts(name, gib * 2**30, gib * 2**30, 2**33, Basis.ASSUMED, 1e9) for name in ("a", "b")]


def test_a_plan_says_what_was_never_measured_and_gives_no_time() -> None:
    clip = clip_of(replace(JOB, size="540p", frames=102, files=(InputFile("first picture", "ab" * 32),)), 19)
    assert isinstance(clip, Magi2Job)
    sheet, size = planner_sheet(clip, REAL)
    plan = make_plan(_machines(128), sheet, "nvfp4", size)
    assert isinstance(plan, RunPlan), plan
    assert plan.tokens == clip.rows(REAL) == 26 * 32 * 56 + 176 + 19 and plan.steps == 16
    assert plan.unmeasured == ("reading the text", "reading the first picture", "making the sound")
    windows = [next(row.bytes for row in machine.stages if row.name == "making the pictures") for machine in plan.machines]
    # A whole window on each machine, at 896 x 512 pixels, and the program that writes the film.
    assert windows == [27 * 2**30 // 10 + writer_bytes(896 * 512)] * 2
    assert plan.forecast is None and plan.no_time
    assert {row.name: row.number for row in plan.counts} == {ROUTED_ROWS: plan.tokens * 16 * 16 * 8 * 36}
    each = Counter(row.name for row in plan.machines[0].exchanges)
    assert each == {"keys and values": 40, "expert inputs": 36, "expert results": 36, "prediction": 1}
    assert set(LEVELS) == {row.name for row in sheet.levels}


def test_a_clip_that_does_not_fit_is_refused_with_the_other_size_of_its_shape() -> None:
    clip = clip_of(replace(JOB, shape="9:16"), 19)
    assert isinstance(clip, Magi2Job)
    sheet, size = planner_sheet(clip, REAL)
    assert [row.name for row in sheet.sizes if row.shorter_of is None] == ["720p", "540p"]
    assert sheet.sizes[1].tokens == 63 * 56 * 32 + 431 + 19
    refusal = make_plan(_machines(100), sheet, "nvfp4", size)
    assert isinstance(refusal, Refusal) and refusal.needed_bytes and refusal.needed_bytes > 100 * 2**30
    assert ("nvfp4", "540p") in {(row.level, row.size) for row in refusal.alternatives}


def test_a_size_outside_the_list_can_be_planned_too() -> None:
    clip = Magi2Job(848, 480, Fraction(25), Fraction(4), 19, 7, 16, reference_rows=100)
    sheet, size = planner_sheet(clip, REAL)
    assert (size.name, size.tokens) == ("848x480", 26 * 30 * 53 + 176 + 119)
    assert [row.name for row in sheet.sizes if row.shorter_of is None] == ["848x480", "720p", "540p"]
    assert "reading the references" in {row.name for row in sheet.sizes[0].stages}
    for change in ({"text_rows": 0}, {"seed": -1}, {"steps": 0}, {"reference_rows": -1}):
        with pytest.raises(ValueError, match="at least"):
            replace(clip, **change)
