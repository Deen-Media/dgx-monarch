"""Ask the operator a question on the terminal, and tell a missing answer from a given one."""
from __future__ import annotations

import sys
from collections.abc import Callable


def ask(*prompt: str) -> str:
    """``input``, with EOFError whenever standard input can give no answer.

    ``input`` itself raises EOFError at the end of the input, RuntimeError when
    it is closed, and OSError when it is open for writing only, as ``nohup``
    leaves it.
    """
    try:
        return input(*prompt)
    except (OSError, RuntimeError) as exc:
        raise EOFError("standard input gives no answer") from exc


def confirmed(prompt: str, read: Callable[[str], str] = ask) -> bool:
    """Whether the operator answered y. No answer counts as no, and the reason is printed.

    For a question that ``--yes`` answers beforehand.
    """
    try:
        return read(prompt).strip().lower() == "y"
    except EOFError:
        print("\nno answer could be read, which counts as no; run this in a terminal, or add --yes",
              file=sys.stderr)
        return False
