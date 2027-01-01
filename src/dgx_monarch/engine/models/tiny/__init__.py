"""Tiny: our own small model with random weights, to prove the core on a CPU.

It means nothing and shows nothing. It has the kinds of part that a large
video and sound model has, so every path of the core runs in every test.

``TinyClip`` needs torch and loads when it is first asked for. The sheet and
planning.py do without, so a process that only describes or plans stays light.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Any

from .sheet import TinyConfig, TinyJob

if TYPE_CHECKING:
    from .clip import TinyClip as TinyClip

__all__ = ["TinyClip", "TinyConfig", "TinyJob"]


def __getattr__(name: str) -> Any:
    if name == "TinyClip":
        from .clip import TinyClip

        return TinyClip
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
