"""Seconds per lane, per step and for the clip, from the measured times that the sheet was given. None is ever guessed."""
from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from fractions import Fraction
from itertools import chain, groupby, islice, repeat
from math import floor

from ..api.plan import Forecast, LaneSeconds, MachinePlan, SecondsRange, StepForecast
from .facts import JobSize, MachineFacts
from .memory import Share
from .shares import Work, split, split_rows
from .sheet import Growth, LaneCost, ModelSheet, Size, StepGroup, TimeCard, When

READING = "reading"
WAITING = "waiting for the other machines"
# The drive keeps up when it could read twice what a step asks for. So a drive at half of its measured speed still does.
SPARE_SPEED = 2


def find_card(sheet: ModelSheet, level: str, size: str, machines: int, tokens: int) -> TimeCard | str:
    """The times that were measured for this case, or the reason why none fit."""
    card = next((row for row in sheet.times if (row.level, row.size, row.machines) == (level, size, machines)), None)
    if card is None:
        return f"level {level} at size {size} has no measured step time for {machines} machine(s)"
    if not card.least_tokens <= tokens <= card.most_tokens:
        return (f"the step times of level {level} at size {size} hold for {card.least_tokens} to "
                f"{card.most_tokens} tokens, and this job has {tokens}")
    return card


def whole_work(machines: Sequence[MachineFacts], sheet: ModelSheet, card: TimeCard, job: JobSize) -> list[Work] | None:
    """What each machine would take for all rows and all parts in the middle of a step, over the steps of the job.

    None when the card times no lane that follows the rows, or none that follows the parts: how
    both stand to each other is unknown then.
    """
    found = []
    groups = Counter(_groups(card, job.steps))
    for machine in machines:
        sums = {kind: Fraction(0) for kind in ("fixed", "rows", "parts")}
        for at, steps in groups.items():
            for lane in card.groups[at].lanes:
                factor = _factor(lane, machine, job.tokens, sheet.parts, sheet, card, job.tokens)
                sums[_follows(lane)] += Fraction((lane.quick + lane.slow) / 2 * factor) * steps / job.steps
        found.append(Work(sums["fixed"], sums["rows"], sums["parts"]))
    return found if all(row.rows and row.parts for row in found) else None


def useful_layers(shares: Sequence[Share], sheet: ModelSheet, card: TimeCard, part_bytes: int, job: JobSize) -> list[int]:
    """How many layers each machine has to keep so that the drive stays ahead of the shortest step."""
    steps = [_work(shares, sheet, card, card.groups[at], job.tokens)[1].quick for at in set(_groups(card, job.steps))]
    count = len(sheet.bank_layers)
    return [max(0, count - floor(min(steps) * share.machine.read_bytes_per_second
                                 / (SPARE_SPEED * part_bytes * share.parts))) for share in shares]


def forecast(machines: Sequence[MachineFacts], plans: Sequence[MachinePlan], sheet: ModelSheet,
             level: str, size: Size, job: JobSize) -> Forecast | str:
    """The expected time, or the reason why there is none yet.

    Each step is timed on its own. Two waits are seen: for reading, and for the
    machine that is later with its rows or with its parts. They are counted once for a
    step and not layer by layer, as if nothing else could be done meanwhile.
    Reading that a slow step does ahead for a quick one is not seen.
    """
    card = find_card(sheet, level, size.name, len(machines), job.tokens)
    if isinstance(card, str):
        return card
    shares = [Share(machine, at, len(machines), plan.first_row, plan.rows, plan.first_part, plan.parts)
              for at, (machine, plan) in enumerate(zip(machines, plans, strict=True))]
    steps = tuple(_step(shares, sheet, card, group, reads, count, job.tokens)
                  for group, reads, count in _runs(card, plans, job.steps))
    untimed = tuple(row.name for row in size.stages if row.seconds is None)
    whens = {row.when for row in size.stages if row.seconds is None}
    found = Forecast(steps, None, None, untimed)
    if When.AFTER in whens:
        return found
    clip = _add(found.all_steps, _seconds(size, When.AFTER))
    if untimed:
        return Forecast(steps, clip, None, untimed)
    return Forecast(steps, clip, _add(clip, _seconds(size, When.BEFORE) + _first_reads(machines, plans),
                                      instead=(steps[0].step, _cold_step(machines, plans))))


def _seconds(size: Size, when: When) -> float:
    return sum(row.seconds for row in size.stages if row.when is when and row.seconds is not None)


def _groups(card: TimeCard, steps: int) -> list[int]:
    """The step group of each step, by its place on the card."""
    return list(islice(chain.from_iterable(repeat(at, row.steps or steps) for at, row in enumerate(card.groups)), steps))


def _runs(card: TimeCard, plans: Sequence[MachinePlan], steps: int) -> list[tuple[StepGroup, tuple[int, ...], int]]:
    """The job's steps in runs that cost the same: the step group, the bytes read on each machine, the count.

    A read belongs to the step in which its slot comes free. The reads that
    fill the slots belong to none, and the steps at the end of the clip have
    fewer, because nothing is read ahead for a step after the last one.
    """
    freed = [_read_bytes(plan) for plan in plans]
    reads = (tuple(row[step] for row in freed) for step in range(1, steps + 1))
    return [(card.groups[at], each, len(list(run)))
            for (at, each), run in groupby(zip(_groups(card, steps), reads, strict=True))]


def _read_bytes(plan: MachinePlan) -> Counter[int | None]:
    """The bytes of a machine's reads by the step that frees their slot; None holds those before the first step."""
    found: Counter[int | None] = Counter()
    for read in plan.reads:
        found[read.after_step] += plan.bytes_of(read)
    return found


def _work(shares: Sequence[Share], sheet: ModelSheet, card: TimeCard, group: StepGroup, tokens: int,
          ) -> tuple[list[dict[str, SecondsRange]], SecondsRange]:
    """The lanes of every machine in one step, with its waiting for the others, and how long the step takes all of them.

    Parts can start when the rows of all machines are there, and rows when the parts are.
    """
    lanes, sums = [], []
    for share in shares:
        mine, own = {}, {"fixed": (0.0, 0.0), "rows": (0.0, 0.0), "parts": (0.0, 0.0)}
        for lane in group.lanes:
            factor = _factor(lane, share.machine, share.rows, share.parts, sheet, card, tokens)
            quick, slow = lane.quick * factor, lane.slow * factor
            mine[lane.name] = _between(quick, slow)
            before = own[_follows(lane)]
            own[_follows(lane)] = before[0] + quick, before[1] + slow
        lanes.append(mine)
        # What does not grow is done beside the rows.
        sums.append([(own["fixed"][end] + own["rows"][end], own["parts"][end]) for end in (0, 1)])
    ends = [max(row[end][0] for row in sums) + max(row[end][1] for row in sums) for end in (0, 1)]
    if len(shares) > 1:
        for mine, row in zip(lanes, sums, strict=True):
            waits = sorted(max(0.0, ends[end] - sum(row[end])) for end in (0, 1))
            mine[WAITING] = _between(*waits)
    return lanes, _between(*ends)


def _step(shares: Sequence[Share], sheet: ModelSheet, card: TimeCard, group: StepGroup, reads: Sequence[int],
          count: int, tokens: int) -> StepForecast:
    """One step takes the longer of its work and of the slowest reading.

    The slowest machine is the one that is read for the longest, or else the one that waits least.
    """
    work, step = _work(shares, sheet, card, group, tokens)
    lanes: list[LaneSeconds] = []
    reading: list[float] = []
    for share, mine, nbytes in zip(shares, work, reads, strict=True):
        reading.append(nbytes / share.machine.read_bytes_per_second)
        mine = {**mine, READING: SecondsRange(reading[-1], reading[-1], reading[-1])}
        lanes.extend(LaneSeconds(share.machine.name, name, seconds) for name, seconds in mine.items())
    longest = max(reading)
    waits = longest > step.planned
    slowest = (reading.index(longest) if waits
               else min(range(len(shares)), key=lambda at: work[at][WAITING].planned if WAITING in work[at] else 0.0))
    return StepForecast(group.name, count, tuple(lanes), _at_least(step, longest), shares[slowest].machine.name, waits)


def _follows(lane: LaneCost) -> str:
    return {Growth.FIXED: "fixed", Growth.PARTS: "parts"}.get(lane.growth, "rows")


def _factor(lane: LaneCost, machine: MachineFacts, rows: int, parts: int, sheet: ModelSheet, card: TimeCard,
            tokens: int) -> float:
    """How a share of this job on this machine compares with the one the card measured.

    The card timed the slowest of equal machines, so it is set against the
    largest share of an even split.
    """
    even = (1.0,) * card.machines
    factor = 1.0
    if lane.growth in (Growth.ROWS, Growth.ROWS_TIMES_TOKENS):
        factor = rows / max(split_rows(card.tokens, sheet.rows_per_call, even) or (card.tokens,))
    elif lane.growth is Growth.PARTS:
        factor = parts / max(split(sheet.parts, even) or (sheet.parts,)) * tokens / card.tokens
    if lane.growth is Growth.ROWS_TIMES_TOKENS:
        factor *= tokens / card.tokens
    return factor / machine.pace if lane.paced else factor


def _first_reads(machines: Sequence[MachineFacts], plans: Sequence[MachinePlan]) -> float:
    """The first filling of the slots, which is over before the first step begins."""
    return max(_read_bytes(plan)[None] / machine.read_bytes_per_second
               for machine, plan in zip(machines, plans, strict=True))


def _cold_step(machines: Sequence[MachineFacts], plans: Sequence[MachinePlan]) -> float:
    """Reading in the first step of a cold start: the layers that stay come then too, each as the step passes it."""
    return max((_read_bytes(plan)[1] + plan.layer_bytes * len(plan.resident_layers)) / machine.read_bytes_per_second
               for machine, plan in zip(machines, plans, strict=True))


def _between(quick: float, slow: float) -> SecondsRange:
    return SecondsRange(quick, quick + (slow - quick) / 2, slow)


def _at_least(seconds: SecondsRange, least: float) -> SecondsRange:
    return SecondsRange(max(seconds.quick, least), max(seconds.planned, least), max(seconds.slow, least))


def _add(seconds: SecondsRange, extra: float, instead: tuple[SecondsRange, float] | None = None) -> SecondsRange:
    """Add a time to every end. ``instead`` is a step in it that takes at least so long."""
    step, least = instead or (SecondsRange(0.0, 0.0, 0.0), 0.0)
    longer = _at_least(step, least)
    return SecondsRange(seconds.quick + extra + longer.quick - step.quick,
                        seconds.planned + extra + longer.planned - step.planned,
                        seconds.slow + extra + longer.slow - step.slow)
