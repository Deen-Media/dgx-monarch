"""One machine's memory: named lines, slots, and as many resident layers as fit."""
from __future__ import annotations

from dataclasses import dataclass

from ..api.plan import MemoryLine, StagePlan
from .facts import MachineFacts
from .shares import spread
from .sheet import Level, ModelSheet, Place, Size

SYSTEM = "system and other programs"
HELD = "weights held whole"
SLOTS = "read slots"
RESIDENT = "resident layers"


@dataclass(frozen=True, slots=True)
class Share:
    """One machine's place in the line and what it owns."""

    machine: MachineFacts
    at: int
    of: int
    first_row: int
    rows: int
    first_part: int
    parts: int


@dataclass(frozen=True, slots=True)
class Fit:
    """A memory layout that stays under the limit."""

    lines: tuple[MemoryLine, ...]
    resident: tuple[int, ...]
    streamed: tuple[int, ...]
    layer_bytes: int
    slots: int
    stages: tuple[StagePlan, ...]


@dataclass(frozen=True, slots=True)
class Shortage:
    """A layout that is over the limit even at its smallest. ``stage`` names a stage at fault."""

    lines: tuple[MemoryLine, ...]
    needed: int
    stage: str | None = None


def fit_memory(share: Share, sheet: ModelSheet, level: Level, size: Size, tokens: int) -> Fit | Shortage:
    """Lay out one machine's memory, with the most resident layers that fit."""
    fixed = _fixed_lines(share, level, size, tokens)
    layer_bytes = level.part_bytes * share.parts
    count = len(sheet.bank_layers)
    room = share.machine.limit_bytes - _sum(fixed)
    if count * layer_bytes <= room:
        keep, slots = count, 0
    else:
        # A streamed layer needs the slots, and with no more streamed layers
        # than slots every layer would stay in memory anyway.
        slots = min(level.slots, count)
        keep = min(room // layer_bytes - slots, count - slots - 1)
    if keep < 0:
        return Shortage((*fixed, MemoryLine(SLOTS, slots * layer_bytes, level.basis)),
                        _sum(fixed) + slots * layer_bytes)
    resident = spread(sheet.bank_layers, keep)
    lines = (*fixed, MemoryLine(SLOTS, slots * layer_bytes, level.basis),
             MemoryLine(RESIDENT, keep * layer_bytes, level.basis))
    stages = []
    for stage in size.stages:
        if not _runs_here(stage.place, share):
            continue
        need = stage.bytes
        if need is not None and stage.place is Place.SPLIT:
            need = -(-need // share.of)
        # A stage uses free memory first, then the idle slots, then whole layers.
        short = (need or 0) - (share.machine.limit_bytes - _sum(lines)) - slots * layer_bytes
        lent = max(0, -(-short // layer_bytes))
        if lent > keep:
            return Shortage((*fixed, MemoryLine(stage.name, need or 0, stage.basis)),
                            _sum(fixed) + (need or 0), stage.name)
        stages.append(StagePlan(stage.name, need, None if need is None else stage.basis, resident[keep - lent:]))
    streamed = tuple(layer for layer in sheet.bank_layers if layer not in set(resident))
    return Fit(lines, resident, streamed, layer_bytes, slots, tuple(stages))


def _fixed_lines(share: Share, level: Level, size: Size, tokens: int) -> tuple[MemoryLine, ...]:
    """Everything that does not depend on how many layers stay in memory."""
    buffers = (MemoryLine(row.name, row.fixed_bytes + row.bytes_per_row * share.rows + row.bytes_per_token * tokens,
                          row.basis) for row in level.buffers)
    return (MemoryLine(SYSTEM, share.machine.used_bytes, share.machine.used_basis), *buffers, *size.allowances,
            MemoryLine(HELD, level.held_bytes, level.basis))


def _runs_here(place: Place, share: Share) -> bool:
    if place is Place.FIRST:
        return share.at == 0
    if place is Place.LAST:
        return share.at == share.of - 1
    return True


def _sum(lines: tuple[MemoryLine, ...]) -> int:
    return sum(line.bytes for line in lines)
