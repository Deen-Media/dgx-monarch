"""A job that does not start, with the record that says why and what to do."""
from __future__ import annotations

from ...refusal import RefusalClass
from ..api.plan import MemoryLine, Refusal


class JobRefused(Exception):
    """The job was not started and nothing was written. ``refusal`` is the record for a client."""

    def __init__(self, refusal: Refusal) -> None:
        super().__init__(refusal.reason)
        self.refusal = refusal


def cannot(code: str, reason: str) -> JobRefused:
    """The job as it is written can never run here; another job file or another command is needed."""
    return JobRefused(Refusal(RefusalClass.PHYSICS, code, reason))


def no_room(code: str, reason: str, needed: int, allowed: int, memory: tuple[MemoryLine, ...] = ()) -> JobRefused:
    """This machine has too little memory or drive space at the moment."""
    return JobRefused(Refusal(RefusalClass.CAPACITY, code, reason, None, needed, max(0, allowed), memory))
