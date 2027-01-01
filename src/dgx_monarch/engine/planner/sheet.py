"""The model sheet: everything the planner knows about a model, as plain data.

Three things are split between machines. *Rows* are a machine's own tokens.
*Parts* are the equal pieces of a bank, the large weights of a layer that can
be streamed. Everything else is held whole by every machine.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

from ..api.checks import need_above_zero, need_at_least, need_rising, need_text, need_unique
from ..api.plan import Basis, ExchangeKind, KernelChoice, MemoryLine
from ..rows import BLOCK_ROWS


@dataclass(frozen=True, slots=True)
class BufferLine:
    """A working buffer: a fixed amount, plus bytes per own row, per token, and per token with each own part.

    ``only_shared`` marks one that a machine needs only when it shares the clip with others.
    """

    name: str
    fixed_bytes: int = 0
    bytes_per_row: int = 0
    bytes_per_token: int = 0
    bytes_per_token_and_part: int = 0
    only_shared: bool = False
    basis: Basis = Basis.ESTIMATED

    def __post_init__(self) -> None:
        need_text(name=self.name)
        need_at_least(0, fixed_bytes=self.fixed_bytes, bytes_per_row=self.bytes_per_row,
                      bytes_per_token=self.bytes_per_token, bytes_per_token_and_part=self.bytes_per_token_and_part)

    def line(self, rows: int, tokens: int, parts: int) -> MemoryLine:
        """What it takes on a machine with so many rows of all tokens and so many parts."""
        return MemoryLine(self.name, self.fixed_bytes + self.bytes_per_row * rows
                          + (self.bytes_per_token + self.bytes_per_token_and_part * parts) * tokens, self.basis)


@dataclass(frozen=True, slots=True)
class ExchangeLine:
    """One exchange at the named layers. ``bytes_per_row`` covers all parts.

    ``layers`` None is a single exchange after the last layer of the step.
    """

    name: str
    kind: ExchangeKind
    layers: tuple[int, ...] | None
    bytes_per_row: int

    def __post_init__(self) -> None:
        need_text(name=self.name)
        need_rising("layers", self.layers or ())
        need_at_least(1, bytes_per_row=self.bytes_per_row)


@dataclass(frozen=True, slots=True)
class CountLine:
    """Work that the receipt counts, per token and step on all machines together."""

    name: str
    per_token_and_step: int

    def __post_init__(self) -> None:
        need_text(name=self.name)
        need_at_least(1, per_token_and_step=self.per_token_and_step)


class Growth(StrEnum):
    """What a lane's time follows: nothing, own rows, own rows times all tokens, or own parts."""

    FIXED = "fixed"
    ROWS = "rows"
    ROWS_TIMES_TOKENS = "rows_times_tokens"
    PARTS = "parts"


@dataclass(frozen=True, slots=True)
class LaneCost:
    """Seconds of one lane in one step, as its time card measured them.

    ``paced`` is False for a lane whose speed is not the machine's own, such as the cable.
    """

    name: str
    quick: float
    slow: float
    growth: Growth
    paced: bool = True

    def __post_init__(self) -> None:
        need_text(name=self.name)
        need_at_least(0, quick=self.quick, slow=self.slow)
        if self.slow < self.quick:
            raise ValueError(f"lane {self.name} has its slow end below its quick end")


@dataclass(frozen=True, slots=True)
class StepGroup:
    """Steps that cost the same. ``steps`` None, for the last group, means the rest."""

    name: str
    steps: int | None
    lanes: tuple[LaneCost, ...]

    def __post_init__(self) -> None:
        need_text(name=self.name)
        need_at_least(1, steps=self.steps)
        need_unique("lanes", (lane.name for lane in self.lanes))
        if not self.lanes:
            raise ValueError(f"step group {self.name} has no lanes")


@dataclass(frozen=True, slots=True)
class TimeCard:
    """Step times for one level, size and number of equal machines.

    They hold for a job of ``tokens`` and are scaled for token counts from
    ``least_tokens`` to ``most_tokens``. Outside that range there is no time.
    """

    level: str
    size: str
    machines: int
    tokens: int
    least_tokens: int
    most_tokens: int
    groups: tuple[StepGroup, ...]

    def __post_init__(self) -> None:
        need_text(level=self.level, size=self.size)
        need_at_least(1, machines=self.machines, least_tokens=self.least_tokens)
        if not self.least_tokens <= self.tokens <= self.most_tokens:
            raise ValueError("a time card must cover the token count it was measured at")
        if not self.groups or self.groups[-1].steps is not None or any(row.steps is None for row in self.groups[:-1]):
            raise ValueError("the last step group, and only that one, takes the rest of the steps")


class When(StrEnum):
    """Whether a stage runs before the first step or after the last one."""

    BEFORE = "before"
    AFTER = "after"


class Place(StrEnum):
    """Which machines run a stage. ``split`` divides its memory evenly."""

    FIRST = "first"
    LAST = "last"
    EACH = "each"
    SPLIT = "split"


@dataclass(frozen=True, slots=True)
class StageCost:
    """A stage around the steps. Bytes or seconds are None until measured; ``basis`` is that of the bytes.

    While it runs, the working buffers of the steps are not there: they are made after the stages before the
    steps, and given back before those that follow. The weights that every machine holds whole stay.
    """

    name: str
    when: When
    place: Place
    bytes: int | None
    seconds: float | None
    basis: Basis = Basis.ESTIMATED

    def __post_init__(self) -> None:
        need_text(name=self.name)
        need_at_least(0, bytes=self.bytes, seconds=self.seconds)


@dataclass(frozen=True, slots=True)
class Size:
    """A size the sheet knows, with what is set aside for it on each machine.

    ``tokens`` and ``steps`` are its usual ones; they serve to offer this size
    in place of one that does not fit. A model folder builds its sizes for the
    job at hand, because the memory and seconds of a stage, such as making the
    pictures, follow the clip's shape, length and frame rate.

    ``shorter_of`` names the size of which this is a shorter clip, with so many
    ``frames``. Such a size is there to be offered only, and of those that fit
    the longest one is.
    """

    name: str
    tokens: int
    steps: int
    allowances: tuple[MemoryLine, ...]
    stages: tuple[StageCost, ...]
    shorter_of: str | None = None
    frames: int | None = None

    def __post_init__(self) -> None:
        need_text(name=self.name)
        need_at_least(1, tokens=self.tokens, steps=self.steps, frames=self.frames)
        if (self.shorter_of is None) != (self.frames is None):
            raise ValueError("a shorter clip names its size and its frames, and no other size does")
        need_unique("stages", (row.name for row in self.stages))


@dataclass(frozen=True, slots=True)
class Level:
    """One level: its weights, its slots and its kernels.

    ``held_bytes`` are the weights every machine holds whole. ``part_bytes`` is
    one part of one bank layer, so a machine's share of a layer is its parts
    times this. ``basis`` says where these two amounts come from.

    ``parts_per_read`` is the most that one slot may hold, None for any number:
    a machine with more parts reads each layer in several fills. A read is
    widened by up to ``spare_bytes_per_read`` to whole blocks of the drive, and
    the slot must hold them too.
    """

    name: str
    held_bytes: int
    part_bytes: int
    slots: int
    buffers: tuple[BufferLine, ...]
    kernels: tuple[KernelChoice, ...]
    basis: Basis = Basis.ESTIMATED
    parts_per_read: int | None = None
    spare_bytes_per_read: int = 0

    def __post_init__(self) -> None:
        need_text(name=self.name)
        need_at_least(0, held_bytes=self.held_bytes)
        need_at_least(1, part_bytes=self.part_bytes, parts_per_read=self.parts_per_read)
        need_at_least(0, spare_bytes_per_read=self.spare_bytes_per_read)
        need_at_least(2, slots=self.slots)  # one is computed while the next is read


@dataclass(frozen=True, slots=True)
class ModelSheet:
    """One model. ``bank_layers`` are the layers whose bank can be streamed.

    ``rows_per_call`` is the grid on which rows may be cut between machines.
    """

    model: str
    layers: int
    bank_layers: tuple[int, ...]
    parts: int
    exchanges: tuple[ExchangeLine, ...]
    counts: tuple[CountLine, ...]
    levels: tuple[Level, ...]
    sizes: tuple[Size, ...]
    times: tuple[TimeCard, ...]
    rows_per_call: int = BLOCK_ROWS

    def __post_init__(self) -> None:
        need_text(model=self.model)
        need_above_zero(layers=self.layers, parts=self.parts)
        if self.rows_per_call < 1 or self.rows_per_call % BLOCK_ROWS:
            raise ValueError(f"{self.rows_per_call} rows per call; choose a multiple of {BLOCK_ROWS}")
        need_rising("bank_layers", self.bank_layers)
        for layers in (self.bank_layers, *(row.layers or () for row in self.exchanges)):
            if layers and layers[-1] >= self.layers:
                raise ValueError(f"layer {layers[-1]} is beyond the model's {self.layers} layers")
        for name, rows in (("exchanges", self.exchanges), ("counts", self.counts),
                           ("levels", self.levels), ("sizes", self.sizes)):
            need_unique(name, (row.name for row in rows))
        need_unique("times", ((row.level, row.size, row.machines) for row in self.times))
        if lost := {row.shorter_of for row in self.sizes} - {row.name for row in self.sizes} - {None}:
            raise ValueError(f"a shorter clip names the size {lost.pop()}, which the sheet does not have")
        known = {(level.name, size.name) for level in self.levels for size in self.sizes}
        for card in self.times:
            if (card.level, card.size) not in known:
                raise ValueError(f"a time card names level {card.level} and size {card.size}, "
                                 "which the sheet does not have")
