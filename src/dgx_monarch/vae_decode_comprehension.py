"""List, set and dict comprehensions on Python 3.11, where each is a function of its own.

From Python 3.12 the compiler writes a comprehension into the function around
it. Before that it makes a function, calls it once and drops it, and a name
that both read lies in a cell. That cell is a local variable like any other:
nothing outlives the call that could hold it. So the check of a decoder's code
follows a comprehension where it stands, with the values it is given there
(``vae_decode_buffers.py``), and finds the same as on 3.12.

A generator expression is a function on every version, and it can outlive the
code around it. It is none of these. The standard library only.
"""
from __future__ import annotations

import functools
import types
from typing import Any

_KINDS = ("<listcomp>", "<setcomp>", "<dictcomp>")
_GENERATORS = 0x20 | 0x80 | 0x100 | 0x200


def is_comprehension(code: Any) -> bool:
    return (type(code) is types.CodeType and code.co_name in _KINDS and code.co_argcount == 1
            and code.co_varnames[:1] == (".0",) and not code.co_flags & _GENERATORS)


@functools.lru_cache(maxsize=4096)
def comprehension_cells(code: types.CodeType) -> frozenset[str]:
    """The cells of ``code`` that only comprehensions share, which are plain local variables on Python 3.12."""
    def only_comprehensions(outer: types.CodeType, name: str) -> bool:
        return all(is_comprehension(inner) and only_comprehensions(inner, name) for inner in readers(outer, name))

    def readers(outer: types.CodeType, name: str) -> list[types.CodeType]:
        return [c for c in outer.co_consts if type(c) is types.CodeType and name in c.co_freevars]

    return frozenset(name for name in code.co_cellvars if readers(code, name) and only_comprehensions(code, name))
