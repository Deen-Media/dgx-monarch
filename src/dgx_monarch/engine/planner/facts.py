"""What the planner is told about each machine and about the job."""
from __future__ import annotations

from dataclasses import dataclass

from ..api.checks import need_above_zero, need_at_least, need_text
from ..api.plan import Basis

# What one machine may use in all, other programs included. A Spark that is filled further begins to swap.
# A machine with less memory keeps the same share free, one part in so many.
MOST_BYTES, SHARE_LEFT_FREE = 111 * 1024**3, 12


@dataclass(frozen=True, slots=True)
class MachineFacts:
    """One machine. ``used_bytes`` is what the system and other programs hold, and
    ``used_basis`` says whether that was measured.

    ``limit_bytes`` is the ceiling for the whole system, those programs
    included. ``keep_free_bytes`` come off it: memory that the user wants to
    stay free beyond that. ``program_bytes`` is what the engine's own process
    takes before it holds anything of a job, 0 when ``used_bytes`` has it already.
    ``pace`` is its speed at the maths, relative to the machine the time cards
    were measured on. Each machine has its own, and nobody knows beforehand
    which one is slower.
    """

    name: str
    total_bytes: int
    limit_bytes: int
    used_bytes: int
    used_basis: Basis
    read_bytes_per_second: float
    pace: float = 1.0
    keep_free_bytes: int = 0
    program_bytes: int = 0

    def __post_init__(self) -> None:
        need_text(name=self.name)
        need_at_least(1, limit_bytes=self.limit_bytes)
        need_at_least(0, used_bytes=self.used_bytes, keep_free_bytes=self.keep_free_bytes,
                      program_bytes=self.program_bytes)
        need_above_zero(read_bytes_per_second=self.read_bytes_per_second, pace=self.pace)
        if self.limit_bytes > self.total_bytes:
            raise ValueError(f"the limit of {self.name} is above its memory")
        if self.keep_free_bytes >= self.limit_bytes:
            raise ValueError(f"{self.name} may use {self.limit_bytes} bytes, and {self.keep_free_bytes} of them are to "
                             "stay free, so nothing is left for a clip. Keep less memory free")

    @property
    def allowed_bytes(self) -> int:
        """The ceiling for a plan: the limit without what stays free for the user."""
        return self.limit_bytes - self.keep_free_bytes


def facts_as_read(
    name: str, *, available_bytes: int, whole_bytes: int, program_bytes: int, read_bytes_per_second: float,
    pace: float, keep_free_bytes: int = 0,
) -> MachineFacts:
    """Turn what a machine says about its memory right now into facts for a plan.

    Everything that is not available is counted as held by the system and other
    programs, so their share is read and never assumed.
    """
    return MachineFacts(
        name, whole_bytes, min(MOST_BYTES, whole_bytes - whole_bytes // SHARE_LEFT_FREE), max(0, whole_bytes - available_bytes), Basis.MEASURED,
        read_bytes_per_second, pace, keep_free_bytes, program_bytes)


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
