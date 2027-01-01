"""The run plan: one clip written down before its first step, or a refusal.

Memory is in bytes and time in seconds. Steps count from 1, layers from 0.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

from ...refusal import RefusalClass
from ..rows import BLOCK_ROWS
from .checks import need_at_least, need_rising, need_text, need_unique


class Basis(StrEnum):
    """Where a number comes from."""

    MEASURED = "measured"
    ESTIMATED = "estimated"
    ASSUMED = "assumed"


# What a forward pass asks of the maths, one kernel each: the methods of ``Maths`` in maths/contract.py, named
# here because a plan is made without torch. PLAIN is the kernel without a card that every one of them has.
OPERATIONS = ("walk", "linear", "gated", "turned", "attend", "add_up", "route", "experts")
PLAIN = "plain"


class ExchangeKind(StrEnum):
    """What a machine receives: rows of all, rows for its parts, or its own rows back from all parts."""

    GATHER_ROWS = "gather_rows"
    SWAP_PARTS = "swap_parts"
    SWAP_BACK = "swap_back"


@dataclass(frozen=True, slots=True)
class MemoryLine:
    """One named amount of one machine's memory."""

    name: str
    bytes: int
    basis: Basis

    def __post_init__(self) -> None:
        need_text(name=self.name)
        need_at_least(0, bytes=self.bytes)


@dataclass(frozen=True, slots=True)
class Read:
    """One layer, or one part of it, read into one slot.

    ``part`` counts the reads of a layer from 0; a layer whose parts do not fit
    into one slot takes several (``MachinePlan.parts_per_read``). The read may
    start when part ``after_part`` of layer ``after_layer`` of step
    ``after_step`` is computed, because that frees the slot. Step and layer are
    None for a read before the first step, and the part is 0 then.
    """

    step: int
    layer: int
    slot: int
    after_step: int | None
    after_layer: int | None
    part: int = 0
    after_part: int = 0

    def __post_init__(self) -> None:
        need_at_least(1, step=self.step, after_step=self.after_step)
        need_at_least(0, layer=self.layer, slot=self.slot, after_layer=self.after_layer, part=self.part,
                      after_part=self.after_part)
        if (self.after_step is None) != (self.after_layer is None) or (self.after_step is None and self.after_part):
            raise ValueError("after_step, after_layer and after_part go together")
        if (self.after_step is not None and self.after_layer is not None
                and (self.after_step, self.after_layer, self.after_part) >= (self.step, self.layer, self.part)):
            raise ValueError("a read must be able to start before its layer is due")


@dataclass(frozen=True, slots=True)
class Exchange:
    """What one machine receives over the cable at one layer of every step.

    ``layer`` None is the exchange after the last layer.
    """

    layer: int | None
    name: str
    kind: ExchangeKind
    receive_bytes: int

    def __post_init__(self) -> None:
        need_text(name=self.name)
        need_at_least(0, layer=self.layer, receive_bytes=self.receive_bytes)


@dataclass(frozen=True, slots=True)
class StagePlan:
    """Work before or after the steps. ``bytes`` and ``basis`` None were never measured.

    ``lent_layers`` are resident layers that make room and are read back later.
    """

    name: str
    bytes: int | None
    basis: Basis | None
    lent_layers: tuple[int, ...]

    def __post_init__(self) -> None:
        need_text(name=self.name)
        need_at_least(0, bytes=self.bytes)
        need_rising("lent_layers", self.lent_layers)
        if (self.bytes is None) != (self.basis is None):
            raise ValueError("a stage has an amount and its basis, or neither")


@dataclass(frozen=True, slots=True)
class MachinePlan:
    """One machine's part of the clip: its rows, memory, reads and exchanges.

    ``layer_bytes`` is a whole layer with all ``parts`` of this machine.
    ``parts_per_read`` says how many of them one slot holds, None for all. The
    reads of a layer take them from ``first_part`` upwards, and the last read
    may bring fewer. ``slot_bytes`` is what every slot must hold, with the whole
    blocks that a read is widened to; None in a plan that did not say it.

    ``limit_bytes`` is what the whole machine may use in the end, other programs
    included. ``kept_free_bytes`` were taken off it, because the user wants them free.
    """

    machine: str
    first_row: int
    rows: int
    first_part: int
    parts: int
    limit_bytes: int
    memory: tuple[MemoryLine, ...]
    resident_layers: tuple[int, ...]
    streamed_layers: tuple[int, ...]
    layer_bytes: int
    slots: int
    reads: tuple[Read, ...]
    exchanges: tuple[Exchange, ...]
    stages: tuple[StagePlan, ...]
    parts_per_read: int | None = None
    slot_bytes: int | None = None
    kept_free_bytes: int = 0

    def __post_init__(self) -> None:
        need_text(machine=self.machine)
        need_at_least(1, parts_per_read=self.parts_per_read, slot_bytes=self.slot_bytes)
        need_at_least(0, kept_free_bytes=self.kept_free_bytes)
        need_at_least(0, first_row=self.first_row, first_part=self.first_part, slots=self.slots,
                      layer_bytes=self.layer_bytes)
        need_at_least(1, rows=self.rows, parts=self.parts, limit_bytes=self.limit_bytes)
        need_unique("memory", (line.name for line in self.memory))
        need_rising("resident_layers", self.resident_layers)
        need_rising("streamed_layers", self.streamed_layers)
        need_unique("layers", self.resident_layers + self.streamed_layers)
        if self.total_bytes > self.limit_bytes:
            raise ValueError(f"the plan of {self.machine} is over its memory limit")
        if any(read.slot >= self.slots or read.layer not in self.streamed_layers
               or max(read.part, read.after_part) >= self.reads_per_layer for read in self.reads):
            raise ValueError("a read names a slot, a layer or a part that the plan does not have")

    @property
    def total_bytes(self) -> int:
        """The sum of every memory line."""
        return sum(line.bytes for line in self.memory)

    @property
    def reads_per_layer(self) -> int:
        """How many slots one layer fills."""
        return -(-self.parts // (self.parts_per_read or self.parts))

    def bytes_of(self, read: Read) -> int:
        """What one read takes from the drive. The reads of a layer add up to ``layer_bytes``."""
        each = self.parts_per_read or self.parts
        start, stop = (self.layer_bytes * min(at * each, self.parts) // self.parts for at in (read.part, read.part + 1))
        return stop - start

    @property
    def read_bytes_per_step(self) -> int:
        """What a step takes from the drive, except at the end of the clip, where no next step is read ahead."""
        return self.layer_bytes * len(self.streamed_layers)


@dataclass(frozen=True, slots=True)
class SecondsRange:
    """A time with both ends. ``planned`` lies midway between the ends of the work."""

    quick: float
    planned: float
    slow: float

    def __post_init__(self) -> None:
        need_at_least(0, quick=self.quick)
        if not self.quick <= self.planned <= self.slow < float("inf"):
            raise ValueError("a time range must rise from quick to planned to slow")


@dataclass(frozen=True, slots=True)
class LaneSeconds:
    """One lane of one machine in one step. Reading runs beside the other lanes."""

    machine: str
    lane: str
    seconds: SecondsRange

    def __post_init__(self) -> None:
        need_text(machine=self.machine, lane=self.lane)


@dataclass(frozen=True, slots=True)
class StepForecast:
    """A run of steps that cost the same. The slowest machine sets the pace.

    ``name`` is the step group. A group comes in several runs when its steps
    differ in reading, as the last steps of a clip do.
    """

    name: str
    steps: int
    lanes: tuple[LaneSeconds, ...]
    step: SecondsRange
    slowest_machine: str
    waits_for_reading: bool

    def __post_init__(self) -> None:
        need_text(name=self.name, slowest_machine=self.slowest_machine)
        need_at_least(1, steps=self.steps)


@dataclass(frozen=True, slots=True)
class Forecast:
    """The expected time of a clip.

    ``clip`` runs from a ready model, with its read slots full and its staying
    layers in memory, to the finished file. It is None while a stage after the
    steps has no time. ``whole`` is a cold start: it adds the stages before the
    first step, the first filling of the slots, and the layers that stay, which the
    first step reads as it passes. It is None while any stage has no time.
    ``untimed`` names the stages without one. ``all_steps`` is there always.
    """

    steps: tuple[StepForecast, ...]
    clip: SecondsRange | None
    whole: SecondsRange | None
    untimed: tuple[str, ...] = ()

    @property
    def all_steps(self) -> SecondsRange:
        """The steps alone, without any stage around them."""
        return SecondsRange(*(sum(getattr(row.step, end) * row.steps for row in self.steps)
                              for end in ("quick", "planned", "slow")))


@dataclass(frozen=True, slots=True)
class KernelChoice:
    """Which kernel computes one of ``OPERATIONS``, and how many parts it takes at once."""

    operation: str
    kernel: str
    parts_at_once: int | None = None

    def __post_init__(self) -> None:
        need_text(operation=self.operation, kernel=self.kernel)
        if self.operation not in OPERATIONS:
            raise ValueError(f"there is no operation {self.operation}; a kernel computes one of {', '.join(OPERATIONS)}")
        need_at_least(1, parts_at_once=self.parts_at_once)


@dataclass(frozen=True, slots=True)
class Count:
    """How often something happens in a whole clip, on all machines together."""

    name: str
    number: int

    def __post_init__(self) -> None:
        need_text(name=self.name)
        need_at_least(0, number=self.number)


@dataclass(frozen=True, slots=True)
class RunPlan:
    """One clip on a given set of machines.

    ``no_time`` says why there is no forecast yet. ``unmeasured`` names stages
    whose memory nobody has measured: until it is empty the plan is no promise.
    ``rows_per_call`` is the grid of every cut between two machines: a product may
    round otherwise when its call has another number of rows.
    """

    model: str
    level: str
    size: str
    tokens: int
    steps: int
    machines: tuple[MachinePlan, ...]
    kernels: tuple[KernelChoice, ...]
    counts: tuple[Count, ...]
    unmeasured: tuple[str, ...]
    forecast: Forecast | None
    no_time: str | None
    rows_per_call: int = BLOCK_ROWS

    def __post_init__(self) -> None:
        need_text(model=self.model, level=self.level, size=self.size)
        need_at_least(1, tokens=self.tokens, steps=self.steps, rows_per_call=self.rows_per_call)
        need_unique("machines", (row.machine for row in self.machines))
        need_unique("kernels", (row.operation for row in self.kernels))
        need_unique("counts", (row.name for row in self.counts))
        if sum(row.rows for row in self.machines) != self.tokens:
            raise ValueError("the machines together do not hold every token exactly once")
        rows = parts = 0
        for row in self.machines:
            if (row.first_row, row.first_part) != (rows, parts):
                raise ValueError(f"{row.machine} starts at row {row.first_row} and part {row.first_part}, and the "
                                 f"machines before it end at row {rows} and part {parts}")
            if row.first_row % self.rows_per_call:
                raise ValueError(f"row {row.first_row} lies inside a call of {self.rows_per_call} rows")
            rows, parts = rows + row.rows, parts + row.parts
        if missing := [name for name in OPERATIONS if name not in {row.operation for row in self.kernels}]:
            raise ValueError(f"the plan names no kernel for {', '.join(missing)}")
        if (self.forecast is None) == (self.no_time is None):
            raise ValueError("a plan has either a forecast or the reason why there is none")
        if self.forecast is not None and sum(row.steps for row in self.forecast.steps) != self.steps:
            raise ValueError("the forecast covers another number of steps")


@dataclass(frozen=True, slots=True)
class Alternative:
    """A level and size of the same model that fits by everything that was measured.

    ``unmeasured`` names its stages whose memory nobody has measured. Until it
    is empty the offer is no promise. ``frames`` is the length of a shorter clip, None
    for the length that was asked for. ``machines`` is given when it takes more of
    them than the job has, each with as much memory as the first one.
    """

    level: str
    size: str
    unmeasured: tuple[str, ...] = ()
    frames: int | None = None
    machines: int | None = None

    def __post_init__(self) -> None:
        need_text(level=self.level, size=self.size)
        need_at_least(1, frames=self.frames)
        need_at_least(2, machines=self.machines)


@dataclass(frozen=True, slots=True)
class Refusal:
    """Why a job cannot run. The classes are those of ``dgx_monarch.refusal``.

    A capacity refusal names the machine, what it needs, what it may use, and
    what would fit instead.
    """

    refusal_class: RefusalClass
    code: str
    reason: str
    machine: str | None = None
    needed_bytes: int | None = None
    allowed_bytes: int | None = None
    memory: tuple[MemoryLine, ...] = ()
    alternatives: tuple[Alternative, ...] = ()

    def __post_init__(self) -> None:
        need_text(code=self.code, reason=self.reason)
        need_at_least(0, needed_bytes=self.needed_bytes, allowed_bytes=self.allowed_bytes)

    @property
    def missing_bytes(self) -> int | None:
        """How much more the machine would have to give, None for a refusal that is not about room."""
        if self.needed_bytes is None or self.allowed_bytes is None:
            return None
        return max(0, self.needed_bytes - self.allowed_bytes)
