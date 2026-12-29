"""Doctor's yunchang rows: whether the yunchang here, and on each Worker host, loads on its torch.

The rule and its words live in ``yunchang_load``, which Worker setup refuses by too. A
reading that gave no answer is a WARN that says so, never an ok.
"""
from __future__ import annotations

import sys
from collections.abc import Sequence

from .. import yunchang_load
from .probe_certainty import FAIL, OK, WARN

NAME = "yunchang"
PROBE_SOURCE = yunchang_load.PROBE_SOURCE


def _row(name: str, line: str, python: str) -> tuple[str, str, str]:
    found = yunchang_load.fields(line)
    fault = yunchang_load.fault(found)
    if fault is not None:
        return FAIL, name, f"{python} {fault}. {yunchang_load.FIX}"
    if found.get("yunchang") == yunchang_load.MISSING:
        return WARN, name, f"{python} has no yunchang installed, and xFuser's attention needs it"
    pair = f"yunchang {found.get('yunchang', 'unknown')} with torch {found.get('torch', 'unknown')}"
    if found.get("yunchang_load") == yunchang_load.OK:
        return OK, name, pair
    return WARN, name, (f"unobserved: {python} gave no reading of whether yunchang, which xFuser's attention "
                        f"needs, loads on the torch there ({pair})")


def driver_row() -> tuple[str, str, str]:
    """The (status, name, detail) row for this interpreter, the driver's."""
    return _row(NAME, yunchang_load.yunchang_reading(), sys.executable)


def host_row(host: str, lines: Sequence[str], python: str) -> tuple[str, str, str]:
    """The row for one Worker host, from the lines its probe printed."""
    line = next((ln for ln in lines if ln.startswith(yunchang_load.LINE_PREFIX)), "")
    return _row(f"{host} {NAME}", line, python)
