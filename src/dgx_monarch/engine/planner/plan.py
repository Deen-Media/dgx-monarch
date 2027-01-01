"""From facts to a run plan, or to a refusal that says what would fit."""
from __future__ import annotations

from collections.abc import Sequence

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
from ..rows import BLOCK_ROWS
from .choice import unknown
from .facts import JobSize, MachineFacts
from .forecast import forecast
from .memory import Fit, Share, Shortage, fit_memory
from .reading import read_order
from .shares import split, split_rows
from .sheet import Level, ModelSheet, Size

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
        return unknown("size", job.name, [row.name for row in sheet.sizes])
    shares = _shares(machines, sheet, job.tokens)
    if shares is None:
        return Refusal(RefusalClass.PHYSICS, "too_many_machines",
                       f"{len(machines)} machines cannot share {job.tokens} tokens in blocks of {BLOCK_ROWS} "
                       f"and {sheet.parts} parts so that each has work. Use fewer machines.")
    plans = []
    for share in shares:
        fit = fit_memory(share, sheet, chosen, size, job.tokens)
        if isinstance(fit, Shortage):
            return _over_limit(share, fit, _alternatives(machines, sheet, level, size.name))
        plans.append(_machine_plan(share, fit, sheet, job))
    time = forecast(machines, plans, sheet, level, size, job)
    return RunPlan(
        model=sheet.model, level=level, size=size.name, tokens=job.tokens, steps=job.steps,
        machines=tuple(plans), kernels=chosen.kernels,
        counts=tuple(Count(row.name, row.per_token_and_step * job.tokens * job.steps) for row in sheet.counts),
        unmeasured=tuple(row.name for row in size.stages if row.bytes is None),
        forecast=time if isinstance(time, Forecast) else None,
        no_time=None if isinstance(time, Forecast) else time)


def _shares(machines: Sequence[MachineFacts], sheet: ModelSheet, tokens: int) -> list[Share] | None:
    """Rows and parts of each machine, or None when one would have no work."""
    paces = [machine.pace for machine in machines]
    rows = split_rows(tokens, BLOCK_ROWS, paces)
    parts = split(sheet.parts, paces)
    if rows is None or parts is None:
        return None
    return [Share(machine, at, len(machines), sum(rows[:at]), rows[at], sum(parts[:at]), parts[at])
            for at, machine in enumerate(machines)]


def _machine_plan(share: Share, fit: Fit, sheet: ModelSheet, job: JobSize) -> MachinePlan:
    return MachinePlan(
        machine=share.machine.name, first_row=share.first_row, rows=share.rows,
        first_part=share.first_part, parts=share.parts, limit_bytes=share.machine.limit_bytes,
        memory=fit.lines, resident_layers=fit.resident, streamed_layers=fit.streamed,
        layer_bytes=fit.layer_bytes, slots=fit.slots,
        reads=read_order(fit.streamed, job.steps, fit.slots) if fit.streamed else (),
        exchanges=_exchanges(share, sheet, job.tokens), stages=fit.stages)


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


def _alternatives(machines: Sequence[MachineFacts], sheet: ModelSheet, level: str, size: str,
                  ) -> tuple[Alternative, ...]:
    """Every other level and size that fits on these machines, each with its stages nobody has measured."""
    return tuple(Alternative(other.name, offer.name, tuple(row.name for row in offer.stages if row.bytes is None))
                 for other in sheet.levels for offer in sheet.sizes
                 if (other.name, offer.name) != (level, size) and _fits(machines, sheet, other, offer))


def _fits(machines: Sequence[MachineFacts], sheet: ModelSheet, level: Level, size: Size) -> bool:
    shares = _shares(machines, sheet, size.tokens)
    return shares is not None and all(
        isinstance(fit_memory(share, sheet, level, size, size.tokens), Fit) for share in shares)


def _over_limit(share: Share, fault: Shortage, others: tuple[Alternative, ...]) -> Refusal:
    limit = share.machine.limit_bytes
    what = f"stage {fault.stage}" if fault.stage else "the steps"
    return Refusal(
        RefusalClass.CAPACITY, "stage_memory" if fault.stage else "memory",
        f"{share.machine.name} needs {fault.needed / GIB:.2f} GiB for {what} and may use {limit / GIB:.2f} GiB, "
        f"even with no layer kept in memory. {_offer(others)}",
        machine=share.machine.name, needed_bytes=fault.needed, allowed_bytes=limit,
        memory=fault.lines, alternatives=others)


def _offer(others: tuple[Alternative, ...]) -> str:
    """Name what would fit, and keep apart what nobody can promise yet."""
    sure = [f"level {row.level} at size {row.size}" for row in others if not row.unmeasured]
    unsure = [f"level {row.level} at size {row.size} ({', '.join(row.unmeasured)})" for row in others if row.unmeasured]
    said = []
    if sure:
        said.append(f"These fit: {'; '.join(sure)}.")
    if unsure:
        said.append(f"These may fit, but the memory of the stage in brackets was never measured: {'; '.join(unsure)}.")
    return " ".join(said) or "No other level or size of this model fits either."
