"""Which instructions the check of a VAE decoder's code knows, and what each does to a value that the check follows.

``vae_decode_buffers.py`` follows a decoder's buffers and parameters through
its bytecode: a decode may read them, and it may not change them or keep them.
A step that the check does not know could lose sight of one, so the list here
is closed. ``check_code`` refuses an instruction, an argument of the few that
do many things by argument, and a kind of constant that it does not name.

The bytecode is another one in every minor version of Python. A name is here
only when its meaning was read for each version in ``vae_decode_pythons.PROVEN``
that has it.

The standard library only.
"""
from __future__ import annotations

import dis
import functools
import sys
import types
from typing import Any

from .vae_decode_code import NoCensus

# Nothing on the stack that the check follows: these leave it as it is.
_STILL = frozenset(
    "CACHE COPY_FREE_VARS DELETE_DEREF DELETE_FAST DELETE_GLOBAL EXTENDED_ARG KW_NAMES MAKE_CELL NOP "
    "NOT_TAKEN PRECALL RESUME".split())
# How many values each takes and gives. What it gives can hold what it took, so each given value is followed when a
# taken one was. ``None``: as many as the argument says.
_MOVES: dict[str, tuple[int | None, int]] = {
    "ASYNC_GEN_WRAP": (1, 1), "BEFORE_ASYNC_WITH": (1, 2), "BEFORE_WITH": (1, 2), "BUILD_SLICE": (None, 1),
    "BUILD_STRING": (None, 1), "CALL_INTRINSIC_1": (1, 1), "CALL_INTRINSIC_2": (2, 1), "CHECK_EG_MATCH": (2, 2),
    "CLEANUP_THROW": (3, 2), "CONVERT_VALUE": (1, 1), "END_SEND": (2, 1), "FORMAT_SIMPLE": (1, 1), "FORMAT_VALUE": (None, 1),
    "FORMAT_WITH_SPEC": (2, 1), "GET_AITER": (1, 1), "GET_ANEXT": (1, 2), "GET_AWAITABLE": (1, 1), "LIST_TO_TUPLE": (1, 1),
    "MAKE_FUNCTION": (None, 1), "MATCH_CLASS": (3, 1), "MATCH_KEYS": (2, 3), "PREP_RERAISE_STAR": (2, 1),
    "PUSH_EXC_INFO": (1, 2), "SET_FUNCTION_ATTRIBUTE": (2, 1), "UNARY_INVERT": (1, 1), "UNARY_NEGATIVE": (1, 1),
    "UNARY_POSITIVE": (1, 1),
}
# What these give is new, or holds nothing of what they took: a number, a truth value, a name's binding.
# CHECK_EXC_MATCH, GET_LEN and the two tests of a pattern leave the value that they look at on the stack.
_FRESH: dict[str, tuple[int, int]] = {
    "CHECK_EXC_MATCH": (1, 1), "DELETE_ATTR": (1, 0), "END_ASYNC_FOR": (2, 0),
    "END_FOR": (1 if sys.version_info >= (3, 13) else 2, 0), "GET_LEN": (0, 1),  # from 3.13 a POP_TOP after it drops the iterator
    "LOAD_ASSERTION_ERROR": (0, 1), "LOAD_CLOSURE": (0, 1), "LOAD_COMMON_CONSTANT": (0, 1),
    "MATCH_MAPPING": (0, 1), "MATCH_SEQUENCE": (0, 1), "POP_EXCEPT": (1, 0), "POP_ITER": (1, 0),
    "RETURN_GENERATOR": (0, 1),
    "WITH_EXCEPT_START": (0, 1),
}
# A comparison gives a new value too. The check has always followed it when its left side was followed.
_COMPARES = frozenset({"COMPARE_OP", "CONTAINS_OP", "IS_OP"})
# These have a branch of their own in the trace (vae_decode_buffers.py) or in ``step`` below.
_NAMED = frozenset(
    "BINARY_OP BINARY_SLICE BINARY_SUBSCR BUILD_CONST_KEY_MAP BUILD_LIST BUILD_MAP BUILD_SET BUILD_TUPLE CALL "
    "CALL_FUNCTION_EX CALL_KW COPY DELETE_SUBSCR DICT_MERGE DICT_UPDATE FOR_ITER GET_ITER GET_YIELD_FROM_ITER IMPORT_FROM "
    "IMPORT_NAME JUMP_BACKWARD JUMP_BACKWARD_NO_INTERRUPT JUMP_FORWARD JUMP_IF_FALSE_OR_POP JUMP_IF_TRUE_OR_POP "
    "LIST_APPEND LIST_EXTEND LOAD_ATTR LOAD_CONST LOAD_DEREF LOAD_FAST LOAD_FAST_AND_CLEAR "
    "LOAD_FAST_BORROW LOAD_FAST_BORROW_LOAD_FAST_BORROW LOAD_FAST_CHECK LOAD_FAST_LOAD_FAST LOAD_FROM_DICT_OR_DEREF LOAD_FROM_DICT_OR_GLOBALS LOAD_GLOBAL LOAD_METHOD "
    "LOAD_SMALL_INT LOAD_SPECIAL LOAD_SUPER_ATTR MAP_ADD POP_JUMP_BACKWARD_IF_FALSE POP_JUMP_BACKWARD_IF_NONE POP_JUMP_BACKWARD_IF_NOT_NONE "
    "POP_JUMP_BACKWARD_IF_TRUE POP_JUMP_FORWARD_IF_FALSE POP_JUMP_FORWARD_IF_NONE POP_JUMP_FORWARD_IF_NOT_NONE "
    "POP_JUMP_FORWARD_IF_TRUE POP_JUMP_IF_FALSE POP_JUMP_IF_NONE POP_JUMP_IF_NOT_NONE POP_JUMP_IF_TRUE POP_TOP "
    "PUSH_NULL RAISE_VARARGS RERAISE RETURN_CONST RETURN_VALUE SEND SET_ADD SET_UPDATE STORE_ATTR STORE_DEREF "
    "STORE_FAST STORE_FAST_LOAD_FAST STORE_FAST_STORE_FAST STORE_GLOBAL STORE_SLICE STORE_SUBSCR SWAP TO_BOOL "
    "UNARY_NOT UNPACK_EX UNPACK_SEQUENCE "
    "YIELD_VALUE".split())
# What makes a class, and what only the body of one holds. Both hosts' code can be compared with them in it, and the trace
# knows none of them: ``refuse_a_class_made_here`` turns such a decoder down.
_A_CLASS = frozenset("DELETE_NAME LOAD_BUILD_CLASS LOAD_CLASSDEREF LOAD_LOCALS LOAD_NAME SETUP_ANNOTATIONS STORE_NAME".split())
KNOWN = _STILL | frozenset(_MOVES) | frozenset(_FRESH) | _COMPARES | _NAMED | _A_CLASS
# The instructions that do another thing for every argument, and the arguments read. A print at the prompt and an
# ``import *`` are left out: no function holds them, and the first hands its value to a hook that nobody reads.
_ARGUMENTS: dict[str, frozenset[int]] = {
    "BINARY_OP": frozenset(range(27 if sys.version_info >= (3, 14) else 26)),  # 26 is a[b]
    "CALL_INTRINSIC_1": frozenset(range(3, 12)),
    "CALL_INTRINSIC_2": frozenset(range(1, 5)),
    "LOAD_COMMON_CONSTANT": frozenset(range(5)),  # AssertionError, NotImplementedError, tuple, all, any
    "LOAD_SPECIAL": frozenset(range(4)),  # __enter__, __exit__ and the same two for async with
}
_CONSTANTS = (type(None), bool, int, float, complex, str, bytes, type(Ellipsis), types.CodeType)


def _check_constant(value: Any, depth: int = 0) -> None:
    kind = type(value)
    if (kind is tuple or kind is frozenset) and depth < 32:
        for item in value:
            _check_constant(item, depth + 1)
    elif kind is slice and sys.version_info >= (3, 14):  # a slice of constants is one constant since then
        for part in (value.start, value.stop, value.step):
            _check_constant(part, depth + 1)
    elif not any(kind is known for known in _CONSTANTS):
        raise NoCensus(f"the decoder's code holds a constant of a kind that this check does not know ({kind.__name__})")


MADE_A_CLASS = "the decoder makes a class while it decodes, and this check cannot read that class before"


@functools.lru_cache(maxsize=4096)  # more than the decoders of a process have code objects
def instructions_of(code: types.CodeType) -> tuple[dis.Instruction, ...]:
    """``dis.get_instructions(code)``, made once for each code object.

    A kept list may depend on the code object alone, which cannot change; equal code objects have equal lists.
    Every check reads the rest again: which code a function has now, globals, defaults, closure cells, classes,
    instances, hooks, tensors and settings.
    """
    return tuple(dis.get_instructions(code))


def _names(code: types.CodeType) -> set[str]:
    return {dis.opname[number] for number in set(code.co_code[::2])}


def refuse_a_class_made_here(code: types.CodeType) -> None:
    """Refuse a function with a ``class`` statement: the check reads the methods of the classes that exist before a decode."""
    if not _A_CLASS.isdisjoint(_names(code)):
        raise NoCensus(MADE_A_CLASS)


def check_code(code: types.CodeType) -> None:
    """Refuse a code object with an instruction, an argument or a constant that is not in the lists above."""
    raw, names = code.co_code, _names(code)
    for name in sorted(names - KNOWN):
        raise NoCensus(f"the decoder's code holds the Python instruction {name}, which this check does not know")
    if not names.isdisjoint(_ARGUMENTS):
        before = ""
        for number, arg in zip(raw[::2], raw[1::2], strict=True):
            name, last, before = dis.opname[number], before, dis.opname[number]
            if name in _ARGUMENTS and (arg not in _ARGUMENTS[name] or last == "EXTENDED_ARG"):
                raise NoCensus(f"the decoder's code holds the Python instruction {name} {arg}, which this check does not know")
    for value in code.co_consts:
        _check_constant(value)


def step(nm: str, op: dis.Instruction, stk: list[Any], empty: Any) -> None:
    """Apply to ``stk`` an instruction that neither jumps, calls, nor reads or writes a name."""
    def take(count: int) -> list[Any]:
        return [stk.pop() if stk else empty for _ in range(count)]

    if nm == "COPY":
        pos_c = int(op.arg or 1)
        stk.append(stk[-pos_c] if len(stk) >= pos_c else empty)
    elif nm == "SWAP":
        pos_s = int(op.arg or 2)
        if len(stk) >= pos_s >= 2:
            stk[-1], stk[-pos_s] = stk[-pos_s], stk[-1]
    elif nm in ("BUILD_TUPLE", "BUILD_LIST", "BUILD_SET", "BUILD_MAP", "BUILD_CONST_KEY_MAP"):
        has_t = any(s[0] for s in take(int(op.arg or 0) * (2 if nm == "BUILD_MAP" else 1) + (nm == "BUILD_CONST_KEY_MAP")))
        stk.append((has_t, None, None, None, None, has_t))
    elif nm in ("LIST_EXTEND", "SET_UPDATE", "DICT_UPDATE", "DICT_MERGE", "LIST_APPEND", "SET_ADD", "MAP_ADD"):
        vals, pos_u = take(2 if nm == "MAP_ADD" else 1), int(op.arg or 1)
        if any(s[0] for s in vals) and len(stk) >= pos_u:
            stk[-pos_u] = (True, None, None, None, None, True)
    elif nm == "UNPACK_SEQUENCE":
        src, = take(1)
        stk.extend([(src[0], None, None, None, None, src[5])] * int(op.arg or 0))
    elif nm == "UNPACK_EX":
        src, = take(1)
        arg = int(op.arg or 0)
        item = (src[0], None, None, None, None, src[5])
        stk.extend([item] * (arg >> 8) + [(src[0], None, None, None, None, src[0])] + [item] * (arg & 0xFF))
    elif nm in ("GET_ITER", "GET_YIELD_FROM_ITER"):
        src, = take(1)
        stk.append((src[0], None, None, None, None, src[5]))
    elif nm in ("TO_BOOL", "UNARY_NOT"):
        take(1)
        stk.append(empty)
    elif nm == "POP_TOP":
        take(1)
    elif nm == "LOAD_SPECIAL":  # with: the method that the next CALL runs, and the object it belongs to
        src, = take(1)
        stk.extend([(src[0], "other", "__enter__", None, None, src[5]) if op.arg == 0 else (src[0], None, None, None, None, src[5]),
                    (src[0], None, None, None, None, src[5])])
    elif nm in _COMPARES:
        take(1)
    elif nm in _FRESH:
        taken, given = _FRESH[nm]
        take(taken)
        stk.extend([empty] * given)
    elif nm in _MOVES:
        known, given = _MOVES[nm]
        if known == given == 1:
            return
        arg = int(op.arg or 0)
        count = (known if known is not None else 1 + bool(arg & 4) if nm == "FORMAT_VALUE"
                 else 1 + (arg & 0xF).bit_count() if nm == "MAKE_FUNCTION" else arg)
        slots = take(count)
        if nm == "SET_FUNCTION_ATTRIBUTE" and arg == 8:  # its cells: what the function reads is followed in its own code
            slots = slots[:1]
        has_t = any(s[0] for s in slots)
        known_by = slots[0][4] if nm == "SET_FUNCTION_ATTRIBUTE" else None  # it is still that function
        stk.extend([(has_t, None, None, None, known_by, has_t and (nm in ("BUILD_SLICE", "MATCH_CLASS", "MATCH_KEYS")
                                                              or any(s[0] and s[5] for s in slots)))] * given)
    elif nm not in _STILL:
        raise NoCensus(f"the decoder's code holds the Python instruction {nm}, which this check does not know")
