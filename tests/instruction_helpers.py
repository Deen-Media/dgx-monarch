"""Finds an instruction of a function by what it does, on every Python the project supports.

The tests that stop a function between two instructions look for one of them in
its bytecode. CPython renames and joins instructions between versions: a call
with keywords is CALL_KW since 3.13, two locals can be read or stored in one
instruction since 3.13, and 3.14 borrows a local that it reads and has no
instruction that returns a constant. A test that asks for one name can then miss
its place, or find a later one that matches and pass without testing anything.
"""
from __future__ import annotations

import dis


def is_call(instruction: dis.Instruction) -> bool:
    """Whether it calls a function, with keywords or without."""
    return instruction.opname in {"CALL", "CALL_KW"}


def loads_local(instruction: dis.Instruction, name: str) -> bool:
    """Whether it reads the local ``name``, alone or together with another one."""
    kind, value = instruction.opname, instruction.argval
    if not kind.startswith("LOAD_FAST"):
        return kind == "STORE_FAST_LOAD_FAST" and value[1] == name
    return name in value if isinstance(value, tuple) else value == name


def stores_local(instruction: dis.Instruction, name: str) -> bool:
    """Whether the first thing it does is to store the local ``name``."""
    kind, value = instruction.opname, instruction.argval
    return kind.startswith("STORE_FAST") and (value[0] if isinstance(value, tuple) else value) == name


def constant_return(instructions: list[dis.Instruction], value: object) -> dis.Instruction:
    """The first instruction of ``return value`` for a constant: nothing of the return has run before it."""
    for instruction, following in zip(instructions, [*instructions[1:], None], strict=True):
        if instruction.argval == value and (
                instruction.opname == "RETURN_CONST"
                or (instruction.opname == "LOAD_CONST" and following is not None
                    and following.opname == "RETURN_VALUE")):
            return instruction
    raise AssertionError(f"no instruction returns the constant {value!r}")


def lines_of(code) -> list[int]:
    """The source lines that have an instruction. Some instructions have none since 3.13."""
    return sorted({line for _offset, line in dis.findlinestarts(code) if line is not None})
