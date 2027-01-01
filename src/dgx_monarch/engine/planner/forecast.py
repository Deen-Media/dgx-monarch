"""Seconds per lane, per step and for the clip, from the sheet's time cards."""
from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from itertools import chain, groupby, islice, repeat

from ..api.plan import Forecast, LaneSeconds, MachinePlan, SecondsRange, StepForecast
from ..rows import BLOCK_ROWS
from .facts import JobSize, MachineFacts
from .shares import split, split_rows
from .sheet import Growth, LaneCost, ModelSheet, Size, StepGroup, TimeCard, When

READING = "reading"


def forecast(machines: Sequence[MachineFacts], plans: Sequence[MachinePlan], sheet: ModelSheet,
             level: str, size: Size, job: JobSize) -> Forecast | str:
    """The expected time, or the reason why there is none yet.

    Each step is timed on its own. A wait between two layers of a step is not
    seen, nor is reading that a slow step does ahead for a quick one.
    """
    card = next((row for row in sheet.times if (row.level, row.size, row.machines)
                 == (level, size.name, len(machines))), None)
    if card is None:
        return f"level {level} at size {size.name} has no measured step time for {len(machines)} machine(s)"
    if not card.least_tokens <= job.tokens <= card.most_tokens:
        return (f"the step times of level {level} at size {size.name} hold for {card.least_tokens} to "
                f"{card.most_tokens} tokens, and this job has {job.tokens}")
    after = [row.seconds for row in size.stages if row.when is When.AFTER]
    if None in after:
        return f"a stage after the last step of size {size.name} has no measured time"
    steps = []
    for group, reads, count in _runs(card, plans, job.steps):
        steps.append(_step(machines, plans, sheet, card, group, reads, count, job.tokens))
    tail = sum(seconds for seconds in after if seconds is not None)
    clip = _total([(row.step, row.steps) for row in steps], tail)
    before = [row.seconds for row in size.stages if row.when is When.BEFORE]
    if None in before:
        return Forecast(tuple(steps), clip, None)
    head = sum(seconds for seconds in before if seconds is not None) + _first_reads(machines, plans, size)
    return Forecast(tuple(steps), clip, _total([(clip, 1)], head))


def _runs(card: TimeCard, plans: Sequence[MachinePlan], steps: int) -> list[tuple[StepGroup, tuple[int, ...], int]]:
    """The job's steps in runs that cost the same: the step group, the bytes read on each machine, the count.

    A read belongs to the step in which its slot comes free. The reads that
    fill the slots belong to none, and the steps at the end of the clip have
    fewer, because nothing is read ahead for a step after the last one.
    """
    groups = chain.from_iterable(repeat(at, row.steps or steps) for at, row in enumerate(card.groups))
    freed = [_read_bytes(plan) for plan in plans]
    reads = (tuple(row[step] for row in freed) for step in range(1, steps + 1))
    return [(card.groups[at], each, len(list(run)))
            for (at, each), run in groupby(zip(islice(groups, steps), reads, strict=True))]


def _read_bytes(plan: MachinePlan) -> Counter[int | None]:
    """The bytes of a machine's reads by the step that frees their slot; None holds those before the first step."""
    found: Counter[int | None] = Counter()
    for read in plan.reads:
        found[read.after_step] += plan.bytes_of(read)
    return found


def _step(machines: Sequence[MachineFacts], plans: Sequence[MachinePlan], sheet: ModelSheet, card: TimeCard,
          group: StepGroup, reads: Sequence[int], count: int, tokens: int) -> StepForecast:
    """One step: each machine takes the longer of its work and its reading, the slowest sets the pace."""
    lanes: list[LaneSeconds] = []
    steps: list[tuple[SecondsRange, str, bool]] = []
    for machine, plan, nbytes in zip(machines, plans, reads, strict=True):
        work = []
        for lane in group.lanes:
            factor = _factor(lane, machine, plan, sheet, card, tokens)
            quick, slow = lane.quick * factor, lane.slow * factor
            work.append(SecondsRange(quick, quick + (slow - quick) / 2, slow))
            lanes.append(LaneSeconds(plan.machine, lane.name, work[-1]))
        reading = nbytes / machine.read_bytes_per_second
        lanes.append(LaneSeconds(plan.machine, READING, SecondsRange(reading, reading, reading)))
        planned = sum(row.planned for row in work)
        steps.append((SecondsRange(max(reading, sum(row.quick for row in work)), max(reading, planned),
                                   max(reading, sum(row.slow for row in work))), plan.machine, reading > planned))
    slowest = max(steps, key=lambda row: row[0].planned)
    pace = SecondsRange(max(row[0].quick for row in steps), slowest[0].planned, max(row[0].slow for row in steps))
    return StepForecast(group.name, count, tuple(lanes), pace, slowest[1], slowest[2])


def _factor(lane: LaneCost, machine: MachineFacts, plan: MachinePlan, sheet: ModelSheet, card: TimeCard,
            tokens: int) -> float:
    """How this machine's share of this job compares with the one the card measured.

    The card timed the slowest of equal machines, so it is set against the
    largest share of an even split.
    """
    even = (1.0,) * card.machines
    factor = 1.0
    if lane.growth in (Growth.ROWS, Growth.ROWS_TIMES_TOKENS):
        factor = plan.rows / max(split_rows(card.tokens, BLOCK_ROWS, even) or (card.tokens,))
    elif lane.growth is Growth.PARTS:
        factor = plan.parts / max(split(sheet.parts, even) or (sheet.parts,)) * tokens / card.tokens
    if lane.growth is Growth.ROWS_TIMES_TOKENS:
        factor *= tokens / card.tokens
    return factor / machine.pace if lane.paced else factor


def _first_reads(machines: Sequence[MachineFacts], plans: Sequence[MachinePlan], size: Size) -> float:
    """Reading before the first step: the layers that made room for a stage, and the first filling of the slots."""
    before = {row.name for row in size.stages if row.when is When.BEFORE}
    return max((_read_bytes(plan)[None]
                + plan.layer_bytes * max((len(row.lent_layers) for row in plan.stages if row.name in before), default=0))
               / machine.read_bytes_per_second for machine, plan in zip(machines, plans, strict=True))


def _total(parts: Sequence[tuple[SecondsRange, int]], extra: float) -> SecondsRange:
    return SecondsRange(sum(part.quick * count for part, count in parts) + extra,
                        sum(part.planned * count for part, count in parts) + extra,
                        sum(part.slow * count for part, count in parts) + extra)
