"""The error of everything that has its signature but not its code yet."""
from __future__ import annotations


class NotBuiltYet(NotImplementedError):
    """A caller reached a part of the engine that nobody has written yet.

    The signature is there so that other parts can be written against it. The text names the part, the piece of
    work that brings it, and what can be used until then.
    """

    def __init__(self, part: str, task: str, until_then: str) -> None:
        super().__init__(f"{part} does not exist yet. It comes with the task '{task}'. Until then {until_then}.")
