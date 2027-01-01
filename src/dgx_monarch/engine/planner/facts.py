"""What the planner is told about each machine and about the job."""
from __future__ import annotations

from dataclasses import dataclass

from ..api.checks import need_above_zero, need_at_least, need_text
from ..api.plan import Basis


@dataclass(frozen=True, slots=True)
class MachineFacts:
    """One machine. ``used_bytes`` is what the system and other programs hold, and
    ``used_basis`` says whether that was measured.

    ``limit_bytes`` is the ceiling for the whole system, those programs
    included. ``pace`` is its speed at the maths, relative to the machine the
    time cards were measured on.
    """

    name: str
    total_bytes: int
    limit_bytes: int
    used_bytes: int
    used_basis: Basis
    read_bytes_per_second: float
    pace: float = 1.0

    def __post_init__(self) -> None:
        need_text(name=self.name)
        need_at_least(1, limit_bytes=self.limit_bytes)
        need_at_least(0, used_bytes=self.used_bytes)
        need_above_zero(read_bytes_per_second=self.read_bytes_per_second, pace=self.pace)
        if self.limit_bytes > self.total_bytes:
            raise ValueError(f"the limit of {self.name} is above its memory")


@dataclass(frozen=True, slots=True)
class JobSize:
    """One job in the planner's terms: a size of the sheet, its tokens and steps.

    The token count includes the text, so two jobs of one size can differ.
    """

    name: str
    tokens: int
    steps: int

    def __post_init__(self) -> None:
        need_text(name=self.name)
        need_at_least(1, tokens=self.tokens, steps=self.steps)
