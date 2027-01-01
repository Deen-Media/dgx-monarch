"""From facts to a run plan, or to a refusal that says what would fit."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from fractions import Fraction
from math import ceil

from ...refusal import RefusalClass
from ..api.checks import need_unique
from ..api.plan import (
    Alternative,
    Count,
    Exchange,
    ExchangeKind,
    Forecast,
    MachinePlan,
    Refusal,
    RunPlan,
)
from .choice import unknown
from .facts import JobSize, MachineFacts
from .forecast import find_card, forecast, useful_layers, whole_work
from .memory import Fit, Share, Shortage, fit_memory
from .reading import read_order
from .shares import Work, share_out
from .sheet import Level, ModelSheet, Size, TimeCard

GIB = 1024**3


def make_plan(machines: Sequence[MachineFacts], sheet: ModelSheet, level: str, job: JobSize) -> RunPlan | Refusal:
    """Write down the whole clip, or say why it cannot run.

    The result depends on the arguments alone. Nothing is opened, allocated or
    measured, so a plan for machines nobody here owns is an ordinary call.
    """
    if not machines:
        raise ValueError("a plan needs at least one machine")
    need_unique("machines", (machine.name for machine in machines))
    chosen = next((row for row in sheet.levels if row.name == level), None)
    if chosen is None:
        return unknown("level", level, [row.name for row in sheet.levels])
    size = next((row for row in sheet.sizes if row.name == job.name), None)
    if size is None:
        return unknown("size", job.name, [row.name for row in sheet.sizes if row.shorter_of is None])
    shares = _shares(machines, sheet, level, job)
    if shares is None:
        return Refusal(RefusalClass.PHYSICS, "too_many_machines",
                       f"{len(machines)} machines cannot share {job.tokens} tokens in calls of {sheet.rows_per_call} "
                       f"and {sheet.parts} parts so that each has work. Use fewer machines.")
    plans = []
    for share, fit in _fits(shares, sheet, chosen, size, job):
        if isinstance(fit, Shortage):
            return _over_limit(share, fit, _alternatives(machines, sheet, level, size, job))
        plans.append(_machine_plan(share, fit, sheet, job))
    time = forecast(machines, plans, sheet, level, size, job)
    return RunPlan(
        model=sheet.model, level=level, size=size.name, tokens=job.tokens, steps=job.steps,
        machines=tuple(plans), kernels=chosen.kernels,
        counts=tuple(Count(row.name, row.per_token_and_step * job.tokens * job.steps) for row in sheet.counts),
        unmeasured=_unmeasured(size),
        forecast=time if isinstance(time, Forecast) else None,
        no_time=None if isinstance(time, Forecast) else time, rows_per_call=sheet.rows_per_call)


def _card(sheet: ModelSheet, level: str, job: JobSize, machines: int) -> TimeCard | None:
    found = find_card(sheet, level, job.name, machines, job.tokens)
    return found if isinstance(found, TimeCard) else None


def _shares(machines: Sequence[MachineFacts], sheet: ModelSheet, level: str, job: JobSize) -> list[Share] | None:
    """Rows and parts of each machine, or None when one would have no work.

    With measured times every machine has its own for rows and for parts. Without
    them both follow its pace alone.
    """
    card = _card(sheet, level, job, len(machines))
    work = None if card is None else whole_work(machines, sheet, card, job)
    if work is None:
        by_pace = [1 / Fraction(machine.pace) for machine in machines]
        work = [Work(Fraction(0), each, each) for each in by_pace]
    cut = share_out(job.tokens, sheet.rows_per_call, sheet.parts, work)
    if cut is None:
        return None
    rows, parts = cut
    return [Share(machine, at, len(machines), sum(rows[:at]), rows[at], sum(parts[:at]), parts[at])
            for at, machine in enumerate(machines)]


def _fits(shares: Sequence[Share], sheet: ModelSheet, level: Level, size: Size, job: JobSize,
          ) -> list[tuple[Share, Fit | Shortage]]:
    """The memory of every machine, with no more staying layers than the drive makes useful."""
    card = _card(sheet, level.name, job, len(shares))
    useful: Sequence[int | None] = [None] * len(shares)
    if card is not None:
        useful = useful_layers(shares, sheet, card, level.part_bytes, job)
    return [(share, fit_memory(share, sheet, level, size, job.tokens, most))
            for share, most in zip(shares, useful, strict=True)]


def _machine_plan(share: Share, fit: Fit, sheet: ModelSheet, job: JobSize) -> MachinePlan:
    return MachinePlan(
        machine=share.machine.name, first_row=share.first_row, rows=share.rows,
        first_part=share.first_part, parts=share.parts, limit_bytes=share.machine.allowed_bytes,
        memory=fit.lines, resident_layers=fit.resident, streamed_layers=fit.streamed,
        layer_bytes=fit.layer_bytes, slots=fit.slots,
        reads=read_order(fit.streamed, job.steps, fit.slots, fit.reading.reads_per_layer) if fit.streamed else (),
        exchanges=_exchanges(share, sheet, job.tokens), stages=fit.stages,
        parts_per_read=fit.reading.parts_per_read, slot_bytes=fit.reading.slot_bytes,
        kept_free_bytes=share.machine.keep_free_bytes)


def _exchanges(share: Share, sheet: ModelSheet, tokens: int) -> tuple[Exchange, ...]:
    """What one machine receives in a step, in layer order. Alone it receives nothing."""
    if share.of == 1:
        return ()
    others = tokens - share.rows
    # In units of one row with one part, so that nothing is rounded before the end.
    units = {
        ExchangeKind.GATHER_ROWS: others * sheet.parts,
        ExchangeKind.SWAP_PARTS: others * share.parts,
        ExchangeKind.SWAP_BACK: share.rows * (sheet.parts - share.parts),
    }
    found: list[tuple[int, int, Exchange]] = []
    for at, row in enumerate(sheet.exchanges):
        received = -(-units[row.kind] * row.bytes_per_row // sheet.parts)
        layers: tuple[int | None, ...] = (None,) if row.layers is None else row.layers
        found.extend((sheet.layers if layer is None else layer, at, Exchange(layer, row.name, row.kind, received))
                     for layer in layers)
    return tuple(entry for _, _, entry in sorted(found, key=lambda item: item[:2]))


def _alternatives(machines: Sequence[MachineFacts], sheet: ModelSheet, level: str, size: Size, job: JobSize,
                  ) -> tuple[Alternative, ...]:
    """What fits instead: the same clip on two machines, every other level and size, and else a shorter clip.

    A second machine is offered as if it was like the first one. The level that was
    asked for comes first, because its files are there. Of the shorter clips of a
    size only the longest is named, and none when the whole one fits.
    """
    found = []
    asked = next(row for row in sheet.levels if row.name == level)
    if len(machines) == 1 and _all_fit([machines[0], replace(machines[0], name=f"{machines[0].name}, again")],
                                       sheet, asked, size, job.tokens):
        found.append(Alternative(level, size.name, _unmeasured(size), machines=2))
    for other in sorted(sheet.levels, key=lambda row: row.name != level):
        for offer in (row for row in sheet.sizes if row.shorter_of is None):
            own = (other.name, offer.name) == (level, size.name)
            if not own and _all_fit(machines, sheet, other, offer, offer.tokens):
                found.append(Alternative(other.name, offer.name, _unmeasured(offer)))
                continue
            shorter = sorted((row for row in sheet.sizes if row.shorter_of == offer.name),
                             key=lambda row: row.tokens, reverse=True)
            fitting = next((row for row in shorter if _all_fit(machines, sheet, other, row, row.tokens)), None)
            if fitting is not None:
                found.append(Alternative(other.name, offer.name, _unmeasured(fitting), fitting.frames))
    return tuple(found)


def _unmeasured(size: Size) -> tuple[str, ...]:
    return tuple(row.name for row in size.stages if row.bytes is None)


def _all_fit(machines: Sequence[MachineFacts], sheet: ModelSheet, level: Level, size: Size, tokens: int) -> bool:
    job = JobSize(size.name, tokens, size.steps)
    shares = _shares(machines, sheet, level.name, job)
    return shares is not None and all(isinstance(fit, Fit) for _, fit in _fits(shares, sheet, level, size, job))


def _over_limit(share: Share, fault: Shortage, others: tuple[Alternative, ...]) -> Refusal:
    machine, limit = share.machine, share.machine.allowed_bytes
    what = f"stage {fault.stage}" if fault.stage else "the steps"
    free = f", because {machine.keep_free_bytes / GIB:.2f} GiB are to stay free" if machine.keep_free_bytes else ""
    held = "; ".join(f"{row.name} {row.bytes / GIB:.2f}"
                     for row in sorted(fault.lines, key=lambda row: -row.bytes) if row.bytes)
    missing = fault.needed - limit
    said = f"{missing / GIB:.2f} GiB are missing" if missing >= GIB // 100 else "Less than 0.01 GiB is missing"
    return Refusal(
        RefusalClass.CAPACITY, "stage_memory" if fault.stage else "memory",
        f"{machine.name} needs {fault.needed / GIB:.2f} GiB for {what} and may use {limit / GIB:.2f} GiB{free}, "
        f"even with no layer kept in memory. {said}. The memory goes to, in GiB: {held}. {_offer(others)} "
        f"{_room(machine, missing)}",
        machine=machine.name, needed_bytes=fault.needed, allowed_bytes=limit, memory=fault.lines, alternatives=others)


def _room(machine: MachineFacts, missing: int) -> str:
    """Say what would give this machine the memory that is missing, and only what would be enough."""
    amount = f"{ceil(missing * 100 / GIB) / 100:.2f} GiB"  # never rounded down: who follows it has enough
    ways = []
    if missing <= machine.keep_free_bytes:
        ways.append(f"let {amount} less stay free")
    if missing <= machine.used_bytes:
        ways.append(f"close other programs that hold {amount}")
    if ways:
        return f"To make room for this clip on {machine.name}, {' or '.join(ways)}."
    if missing <= machine.keep_free_bytes + machine.used_bytes:
        return (f"To make room for this clip on {machine.name}, close other programs and let less stay free, {amount} "
                "together.")
    return f"Closing other programs on {machine.name} cannot make enough room for this clip."


def _offer(others: tuple[Alternative, ...]) -> str:
    """Name what would fit, and keep apart what nobody can promise yet."""
    sure = [_named(row) for row in others if not row.unmeasured]
    unsure = [f"{_named(row)} ({', '.join(row.unmeasured)})" for row in others if row.unmeasured]
    said = []
    if sure:
        said.append(f"These fit: {'; '.join(sure)}.")
    if unsure:
        said.append(f"These may fit, but the memory of the stage in brackets was never measured: {'; '.join(unsure)}.")
    return " ".join(said) or "No other level, size or length of this model fits either."


def _named(row: Alternative) -> str:
    return (f"level {row.level} at size {row.size}" + (f" with {row.frames} frames" if row.frames else "")
            + (f" on {row.machines} such machines" if row.machines else ""))
