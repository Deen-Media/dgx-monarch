"""One machine's memory: named lines, slots, and as many resident layers as fit and are of use."""
from __future__ import annotations

from dataclasses import dataclass

from ..api.plan import Basis, MemoryLine, StagePlan
from .facts import MachineFacts
from .shares import spread
from .sheet import Level, ModelSheet, Place, Size

SYSTEM = "system and other programs"
PROGRAM = "the program itself"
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
class Slots:
    """How a machine reads its parts of one layer: so many reads, each into a slot of this size."""

    parts_per_read: int
    reads_per_layer: int
    slot_bytes: int

    @property
    def layer_bytes(self) -> int:
        """What a layer that stays takes: a slot for each of its reads, full or not."""
        return self.reads_per_layer * self.slot_bytes


@dataclass(frozen=True, slots=True)
class Fit:
    """A memory layout that stays under the limit."""

    lines: tuple[MemoryLine, ...]
    resident: tuple[int, ...]
    streamed: tuple[int, ...]
    layer_bytes: int
    slots: int
    reading: Slots
    stages: tuple[StagePlan, ...]


@dataclass(frozen=True, slots=True)
class Shortage:
    """A layout that is over the limit even at its smallest. ``stage`` names a stage at fault."""

    lines: tuple[MemoryLine, ...]
    needed: int
    stage: str | None = None


def slots_of(level: Level, parts: int) -> Slots:
    """One read for a layer, or as few as give slots that the level allows. They are as equal as whole parts can be.

    All slots of a machine have one size, so nine parts go in five and four and not in eight and one.
    """
    reads = -(-parts // (level.parts_per_read or parts))
    each = -(-parts // reads)
    return Slots(each, reads, each * level.part_bytes + level.spare_bytes_per_read)


def fit_memory(share: Share, sheet: ModelSheet, level: Level, size: Size, tokens: int,
               useful: int | None = None) -> Fit | Shortage:
    """Lay out one machine's memory, with the most resident layers that fit.

    ``useful`` is how many of them help, when the times are known: with that many
    the drive keeps up with the work, and more would only hold memory. A model
    that fits whole stays whole.
    """
    machine, allowed = share.machine, share.machine.allowed_bytes
    buffers = tuple(row.line(share.rows, tokens, share.parts) for row in level.buffers
                    if share.of > 1 or not row.only_shared)
    others = (MemoryLine(SYSTEM, machine.used_bytes, machine.used_basis),
              *((MemoryLine(PROGRAM, machine.program_bytes, Basis.ESTIMATED),) if machine.program_bytes else ()))
    held = (*size.allowances, MemoryLine(HELD, level.held_bytes, level.basis))
    fixed = (*others, *buffers, *held)
    reading = slots_of(level, share.parts)
    count, room = len(sheet.bank_layers), allowed - _sum(fixed)
    if count * reading.layer_bytes <= room:
        keep, slots = count, 0
    else:
        # A streamed layer needs the slots, and with no more streamed reads
        # than slots every layer would stay in memory anyway.
        slots = min(level.slots, count * reading.reads_per_layer)
        keep = min((room - slots * reading.slot_bytes) // reading.layer_bytes,
                   count - slots // reading.reads_per_layer - 1)
        if useful is not None:
            keep = min(keep, useful)
    slot_line = MemoryLine(SLOTS, slots * reading.slot_bytes, level.basis)
    if keep < 0:
        return Shortage((*fixed, slot_line), _sum((*fixed, slot_line)))
    resident = spread(sheet.bank_layers, keep)
    lines = (*fixed, slot_line, MemoryLine(RESIDENT, keep * reading.layer_bytes, level.basis))
    stages = []
    for stage in size.stages:
        if not _runs_here(stage.place, share):
            continue
        need = stage.bytes
        if need is not None and stage.place is Place.SPLIT:
            need = -(-need // share.of)
        # A stage uses free memory and that of the working buffers first, then the idle slots, then whole layers.
        short = (need or 0) - (allowed - _sum(lines)) - _sum(buffers) - slot_line.bytes
        lent = max(0, -(-short // reading.layer_bytes))
        if lent > keep:
            least = (*others, *held, MemoryLine(stage.name, need or 0, stage.basis))
            return Shortage(least, _sum(least), stage.name)
        stages.append(StagePlan(stage.name, need, None if need is None else stage.basis, resident[keep - lent:]))
    streamed = tuple(layer for layer in sheet.bank_layers if layer not in set(resident))
    return Fit(lines, resident, streamed, level.part_bytes * share.parts, slots, reading, tuple(stages))


def _runs_here(place: Place, share: Share) -> bool:
    if place is Place.FIRST:
        return share.at == 0
    if place is Place.LAST:
        return share.at == share.of - 1
    return True


def _sum(lines: tuple[MemoryLine, ...]) -> int:
    return sum(line.bytes for line in lines)
