"""Where a plan stops to fit, what a refusal then says, and plans against the stream that carries them out."""
from __future__ import annotations

import re
from dataclasses import replace
from fractions import Fraction
from random import Random

import pytest

from dgx_monarch.engine.api import OPERATIONS, KernelChoice, MachinePlan, Refusal, RunPlan
from dgx_monarch.engine.models.magi2 import Magi2Job, Magi2Sheet
from dgx_monarch.engine.models.magi2.planning import Known, planner_sheet
from dgx_monarch.engine.planner import MOST_BYTES, MachineFacts, facts_as_read, make_plan
from dgx_monarch.engine.planner.reading import fill_order, kept_fills
from engine_fill_helpers import LateGpu, Rig, WeightSet, weight_set  # noqa: F401 - the last is the fixture weights
from engine_sheet_helpers import GIB, level, machine, sheet
from engine_sheet_helpers import job as made_up_job

REAL = Magi2Sheet()
WHOLE = round(121.6 * GIB)
KERNELS = tuple(KernelChoice(name, "a kernel") for name in OPERATIONS)
CLIP = Magi2Job(896, 512, Fraction(25, 2), Fraction(26, 5), 77, 1, 2)
STAGES = {"reading the text": Known(GIB), "making the pictures": Known(3 * GIB), "making the sound": Known(GIB)}


def spark(name: str = "a", free: int = round(110.6 * GIB), *, pace: float = 1.0, keep: int = 0) -> MachineFacts:
    return facts_as_read(name, available_bytes=free, whole_bytes=WHOLE, program_bytes=7 * GIB,
                         read_bytes_per_second=5.6e9, pace=pace, keep_free_bytes=keep)


def planned(made: Magi2Job, *machines: MachineFacts, stages: dict[str, Known] | None = None) -> RunPlan | Refusal:
    model, size = planner_sheet(made, REAL, KERNELS, stages=STAGES if stages is None else stages)
    return make_plan(machines, model, "nvfp4", size)


def tight(count: int) -> list[MachineFacts]:
    """Sparks of which the first has exactly the memory that the clip takes with no layer staying."""
    machines = [spark("a", 20 * GIB), spark("b")][:count]
    refusal = planned(CLIP, *machines)
    assert isinstance(refusal, Refusal) and refusal.machine == "a" and refusal.missing_bytes
    return [spark("a", 20 * GIB + refusal.missing_bytes), *machines[1:]]


# The measured run

def test_the_plan_covers_every_real_step_that_was_measured() -> None:
    """One Spark, 448 x 256, 65 frames, 7,917 rows, plain operations, published 4-bit weights (2027-01-01).

    The weights held 1.5 GiB more than every row uses: that is one bank in BF16, which the
    source keeps until the next one is asked for. The GPU's memory is that which torch had
    reserved: first in the whole clip, then in one step since the pass runs on ``Maths``, with
    equal bytes. The clip took the machine from 113 GiB available to 57.57.
    """
    from dgx_monarch.engine.models.magi2.needs import count_needs
    from dgx_monarch.engine.parts.picture.published import CODER
    from dgx_monarch.engine.parts.sound.published import EAR_44K, HELD_NUMBERS, PIECE

    weights, gpu, machine_wide = 38_983_796_224, max(57_323_552_768, 58_699_284_480), 113 * GIB - 61_818_843_136
    made = replace(CLIP, width=448, height=256)
    needs = count_needs(made, REAL, CODER, EAR_44K, HELD_NUMBERS, PIECE, "cuda")
    assert made.rows(REAL) == 7_917
    assert needs.weights_held == weights == needs.steps[0].bytes + needs.steps[1].bytes
    assert gpu <= needs.steps_bytes < gpu + GIB
    model, size = planner_sheet(made, REAL)
    plan = make_plan([spark()], model, "nvfp4", size)
    assert isinstance(plan, RunPlan)
    lines = {row.name: row.bytes for row in plan.machines[0].memory}
    streamed = ("system and other programs", "read slots", "resident layers")
    of_the_pass = sum(amount for name, amount in lines.items() if name not in streamed)
    assert of_the_pass - lines["the program itself"] >= gpu
    assert of_the_pass >= machine_wide


# The edge of what fits

@pytest.mark.parametrize("count", [1, 2])
def test_one_row_or_one_byte_more_than_fits_is_refused(count: int) -> None:
    machines = tight(count)
    plan = planned(CLIP, *machines)
    assert isinstance(plan, RunPlan)
    first = plan.machines[0]
    assert first.resident_layers == () and first.total_bytes == first.limit_bytes == MOST_BYTES
    assert first.streamed_layers == tuple(range(2, 38)) and first.slots == 3
    more = planned(replace(CLIP, text_rows=CLIP.text_rows + 1), *machines)
    less = planned(CLIP, replace(machines[0], used_bytes=machines[0].used_bytes + 1), *machines[1:])
    assert isinstance(more, Refusal) and isinstance(less, Refusal) and less.missing_bytes == 1
    assert "Less than 0.01 GiB is missing" in less.reason and " 0.00 GiB" not in less.reason


def test_a_plan_made_again_with_less_free_memory_keeps_fewer_layers_or_is_refused() -> None:
    """Other programs may take memory between a plan and its start. The plan that was made is then too large."""
    kept = []
    for free in range(108 * GIB, 50 * GIB, -GIB):
        plan = planned(CLIP, spark("a", free), spark("b"))
        if isinstance(plan, Refusal):
            assert plan.machine == "a" and len(kept) > 30
            break
        kept.append(len(plan.machines[0].resident_layers))
        assert len(plan.machines[1].resident_layers) == 12  # the other machine is not touched by it
    assert isinstance(plan, Refusal) and kept == sorted(kept, reverse=True) and kept[-1] == 0


def test_a_limit_below_the_smallest_plan_names_every_line() -> None:
    refusal = planned(CLIP, spark(keep=110 * GIB))
    assert isinstance(refusal, Refusal) and refusal.allowed_bytes == GIB and refusal.needed_bytes
    assert refusal.needed_bytes == sum(row.bytes for row in refusal.memory)


def test_all_layers_stay_where_they_fit_and_then_nothing_is_read() -> None:
    small = sheet(levels=(level("light", 0.5, 3),), times=())
    plan = make_plan([machine("a"), machine("b")], small, "light", made_up_job("small"))
    assert isinstance(plan, RunPlan)
    for row in plan.machines:
        assert row.streamed_layers == row.reads == () and row.slots == 0 and len(kept_fills(row)) == 36


@pytest.mark.parametrize(("pace", "heads"), [(0.5, 5), (0.2, 2), (0.05, 1), (0.01, 1)])
def test_a_spark_that_is_much_slower_still_gets_work_of_both_kinds(pace: float, heads: int) -> None:
    for turned in (False, True):
        pair = [spark("a", pace=pace), spark("b")]
        plan = planned(CLIP, *(reversed(pair) if turned else pair))
        assert isinstance(plan, RunPlan)
        slow = next(row for row in plan.machines if row.machine == "a")
        assert slow.parts == heads and 1 <= slow.rows <= 30_737 * pace / (1 + pace) + 1_024
        assert all(row.total_bytes <= MOST_BYTES for row in plan.machines)


def test_a_machine_with_less_memory_keeps_a_share_free_too() -> None:
    """A limit at the whole memory of a machine would let a plan fill it to the last byte."""
    for whole in (64 * GIB, 115 * GIB, WHOLE, 500 * GIB):
        facts = facts_as_read("a", available_bytes=whole - GIB, whole_bytes=whole, program_bytes=0,
                              read_bytes_per_second=5e9, pace=1.0)
        assert facts.limit_bytes == min(MOST_BYTES, whole - whole // 12)


# What a refusal says

def amounts(reason: str, way: str) -> int:
    """The amount of an advice, in bytes."""
    found = re.search(way, reason)
    assert found is not None, reason
    return round(float(found[1]) * GIB)


@pytest.mark.parametrize("keep", [0, 40 * GIB])
def test_the_advice_of_a_refusal_is_enough_when_it_is_followed(keep: int) -> None:
    for free in range(40, 72, 3):
        refusal = planned(CLIP, spark("a", free * GIB, keep=keep))
        assert isinstance(refusal, Refusal)
        closed = amounts(refusal.reason, r"close other programs that hold ([\d.]+) GiB")
        assert isinstance(planned(CLIP, spark("a", free * GIB + closed, keep=keep)), RunPlan)
        assert ("stay free" in refusal.reason) == bool(keep)
        if "less stay free" in refusal.reason:
            less = amounts(refusal.reason, r"let ([\d.]+) GiB less stay free")
            assert isinstance(planned(CLIP, spark("a", free * GIB, keep=keep - less)), RunPlan)


def test_no_advice_is_given_that_cannot_help() -> None:
    long = replace(CLIP, width=1280, height=720, frames_per_second=Fraction(25), seconds=Fraction(30))
    refusal = planned(long, spark())
    assert isinstance(refusal, Refusal) and refusal.missing_bytes and refusal.missing_bytes > 100 * GIB
    assert refusal.reason.endswith("Closing other programs on a cannot make enough room for this clip.")
    both = planned(CLIP, spark(keep=20 * GIB), stages={**STAGES, "making the pictures": Known(63 * GIB)})
    assert isinstance(both, Refusal) and both.code == "stage_memory"
    assert "close other programs and let less stay free" in both.reason


def test_a_decoder_that_was_counted_for_this_clip_grows_with_a_larger_one() -> None:
    """Else a decoder that is too large here would be offered for more pixels, as one that surely fits."""
    refusal = planned(CLIP, spark(), stages={**STAGES, "making the pictures": Known(60 * GIB)})
    assert isinstance(refusal, Refusal) and refusal.code == "stage_memory"
    assert "These fit" not in refusal.reason and refusal.alternatives == ()
    model, _ = planner_sheet(CLIP, REAL, KERNELS, stages=STAGES)
    pictures = {row.name: stage.bytes for row in model.sizes for stage in row.stages
                if stage.name == "making the pictures" and row.shorter_of is None}
    assert pictures == {"540p": 3 * GIB + 512 * 896 * 512,
                        "720p": round(3 * GIB * 1280 * 720 / (896 * 512)) + 512 * 1280 * 720}


def test_offers_of_the_level_that_was_asked_for_come_first() -> None:
    for name in ("light", "middle", "full"):
        refusal = make_plan([machine("a", used=45.0)], sheet(), name, made_up_job("long"))
        if isinstance(refusal, Refusal) and name in (said := [row.level for row in refusal.alternatives]):
            assert said == sorted(said, key=lambda each: each != name)
    big = planned(replace(CLIP, seconds=Fraction(30), frames_per_second=Fraction(25)), spark())
    assert isinstance(big, Refusal) and [row.level for row in big.alternatives][:2] == ["nvfp4", "nvfp4"]


# Plans against the stream that fills the slots

def carried_out(plan: MachinePlan, steps: int, weights: WeightSet, seed: int) -> None:
    """Read, take and release the whole clip as the plan says, from small files, with a GPU that is late."""
    kept, mine = kept_fills(plan), range(plan.first_part, plan.first_part + plan.parts)
    each = plan.parts_per_read or plan.parts
    fills = {(layer, part): weights.fill(layer, part, mine[each * part:each * (part + 1)])
             for layer, part in set(fill_order(plan, 1))}
    gpu = LateGpu(seed)
    rig = Rig(plan.slots + len(kept), max(fill.slot_bytes for fill in fills.values()), events=gpu.event)
    rig.stream.start((fills[key] for key in fill_order(plan, steps)), kept)
    for key in fill_order(plan, steps):
        lease = rig.stream.take(*key)
        view = rig.pool.buffer(lease).view()
        rig.stream.release(lease, gpu.queue(lambda fill=fills[key], view=view: weights.check(fill, view)))
    gpu.finish()
    assert gpu.wrong == [] and gpu.looked == steps * len(fills)
    assert rig.stream.counts.fills_read == len(kept) + len(plan.reads)
    rig.close()


@pytest.mark.parametrize("seed", range(10))
def test_the_stream_never_refuses_an_order_that_the_planner_made(seed: int, weights) -> None:
    """Thirty random plans for each seed: layers, heads, slots, paces, memory and machines."""
    chance, carried = Random(seed), 0  # noqa: S311 - only to choose cases
    while carried < 30:
        layers = tuple(sorted(chance.sample(range(6), chance.randint(1, 6))))
        light = replace(level("light", 3.375, chance.randint(2, 4)), part_bytes=GIB, held_bytes=0, buffers=(),
                        parts_per_read=chance.choice((None, 1, 2, 3)), spare_bytes_per_read=chance.choice((0, 32_768)))
        model = sheet(layers=6, bank_layers=layers, parts=4, exchanges=(), levels=(light,), times=())
        count, steps = chance.randint(1, 3), chance.randint(1, 3)
        machines = [machine(name, used=111.0 - chance.uniform(8.0, 50.0), pace=chance.choice((1.0, 0.918, 0.5)))
                    for name in "abc"[:count]]
        plan = make_plan(machines, model, "light", made_up_job("small", steps=steps))
        if isinstance(plan, Refusal):
            continue
        for row in plan.machines:
            carried_out(row, steps, weights, seed)
        carried += 1
