"""The Python versions on which this release can check a VAE decoder's code.

A split compares the instructions that Python compiled the decoder to, and each minor version compiles to
other ones. One is listed here once every case of that check is decided on it as on the versions before it.
Leaf module: the standard library only.
"""
from __future__ import annotations

import sys
from collections.abc import Mapping
from typing import Any

from .vae_decode_compare import PYTHON

PROVEN: tuple[tuple[int, int], ...] = ((3, 11), (3, 12), (3, 13), (3, 14))


def listed() -> str:
    """The proven versions as a sentence names them: ``3.12``, or ``3.11 and 3.12``."""
    names = [f"{major}.{minor}" for major, minor in PROVEN]
    return " and ".join(filter(None, (", ".join(names[:-1]), names[-1])))


def running() -> str:
    return ".".join(str(part) for part in sys.version_info[:3])


def unproven(host: str) -> str:
    """Why ``host``, this process's, takes no part in a split, or nothing on a proven Python."""
    if tuple(sys.version_info[:2]) in PROVEN:
        return ""
    return (f"{host} runs Python {running()}, and this release checks a VAE decoder's code, which a split needs, "
            f"on Python {listed()} only")


def unlike_driver(census: Any) -> str:
    """Why this Worker cannot be compared with the driver that sent ``census``, or nothing."""
    theirs = census.get(PYTHON) if isinstance(census, Mapping) else None
    if type(theirs) is not str or theirs.split(".")[:2] == running().split(".")[:2]:
        return ""  # a census without the label is judged by its entries
    return (f"this host runs Python {running()} and the driver Python {theirs}, which compile a decoder to different "
            "instructions, so its code cannot be compared")
