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
import types
from typing import Any

from .vae_decode_code import NoCensus

# These have a branch of their own in the trace (vae_decode_buffers.py) or in ``step`` below.
_NAMED = frozenset(
    "BINARY_OP BINARY_SLICE BINARY_SUBSCR BUILD_CONST_KEY_MAP BUILD_LIST BUILD_MAP BUILD_SET BUILD_TUPLE CALL "
    "CALL_FUNCTION_EX COPY DELETE_SUBSCR DICT_MERGE DICT_UPDATE FOR_ITER GET_ITER GET_YIELD_FROM_ITER IMPORT_FROM "
    "IMPORT_NAME JUMP_BACKWARD JUMP_BACKWARD_NO_INTERRUPT JUMP_FORWARD JUMP_IF_FALSE_OR_POP JUMP_IF_TRUE_OR_POP "
    "LIST_APPEND LIST_EXTEND LOAD_ATTR LOAD_CLASSDEREF LOAD_CONST LOAD_DEREF LOAD_FAST LOAD_FAST_AND_CLEAR "
    "LOAD_FAST_CHECK LOAD_FROM_DICT_OR_DEREF LOAD_FROM_DICT_OR_GLOBALS LOAD_GLOBAL LOAD_METHOD LOAD_NAME "
    "LOAD_SUPER_ATTR MAP_ADD POP_JUMP_BACKWARD_IF_FALSE POP_JUMP_BACKWARD_IF_NONE POP_JUMP_BACKWARD_IF_NOT_NONE "
    "POP_JUMP_BACKWARD_IF_TRUE POP_JUMP_FORWARD_IF_FALSE POP_JUMP_FORWARD_IF_NONE POP_JUMP_FORWARD_IF_NOT_NONE "
    "POP_JUMP_FORWARD_IF_TRUE POP_JUMP_IF_FALSE POP_JUMP_IF_NONE POP_JUMP_IF_NOT_NONE POP_JUMP_IF_TRUE POP_TOP "
    "PUSH_NULL RAISE_VARARGS RERAISE RETURN_CONST RETURN_VALUE SEND SET_ADD SET_UPDATE STORE_ATTR STORE_DEREF "
    "STORE_FAST STORE_GLOBAL STORE_SLICE STORE_SUBSCR SWAP UNARY_NOT UNPACK_EX UNPACK_SEQUENCE "
    "YIELD_VALUE".split())
# Of these the trace needs only how many values they take from the stack and put there.
_BY_EFFECT = frozenset(
    "ASYNC_GEN_WRAP BEFORE_ASYNC_WITH BEFORE_WITH BUILD_SLICE BUILD_STRING CACHE CALL_INTRINSIC_1 CALL_INTRINSIC_2 "
    "CHECK_EG_MATCH CHECK_EXC_MATCH CLEANUP_THROW COMPARE_OP CONTAINS_OP COPY_FREE_VARS DELETE_ATTR DELETE_DEREF "
    "DELETE_FAST DELETE_GLOBAL DELETE_NAME END_ASYNC_FOR END_FOR END_SEND EXTENDED_ARG FORMAT_VALUE GET_AITER "
    "GET_ANEXT GET_AWAITABLE GET_LEN IS_OP KW_NAMES LIST_TO_TUPLE LOAD_ASSERTION_ERROR LOAD_BUILD_CLASS "
    "LOAD_CLOSURE LOAD_LOCALS MAKE_CELL MAKE_FUNCTION MATCH_CLASS MATCH_KEYS MATCH_MAPPING MATCH_SEQUENCE NOP "
    "POP_EXCEPT PRECALL PREP_RERAISE_STAR PUSH_EXC_INFO RESUME RETURN_GENERATOR SETUP_ANNOTATIONS STORE_NAME UNARY_INVERT "
    "UNARY_NEGATIVE UNARY_POSITIVE WITH_EXCEPT_START".split())
KNOWN = _NAMED | _BY_EFFECT
# The instructions that do another thing for every argument, and the arguments read. A print at the prompt and an
# ``import *`` are left out: no function holds them, and the first hands its value to a hook that nobody reads.
_ARGUMENTS: dict[str, frozenset[int]] = {
    "BINARY_OP": frozenset(range(26)),
    "CALL_INTRINSIC_1": frozenset(range(3, 12)),
    "CALL_INTRINSIC_2": frozenset(range(1, 5)),
}
_CONSTANTS = (type(None), bool, int, float, complex, str, bytes, type(Ellipsis), types.CodeType)


def _check_constant(value: Any, depth: int = 0) -> None:
    kind = type(value)
    if (kind is tuple or kind is frozenset) and depth < 32:
        for item in value:
            _check_constant(item, depth + 1)
    elif not any(kind is known for known in _CONSTANTS):
        raise NoCensus(f"the decoder's code holds a constant of a kind that this check does not know ({kind.__name__})")


def check_code(code: types.CodeType) -> None:
    """Refuse a code object with an instruction, an argument or a constant that is not in the lists above."""
    raw = code.co_code
    names = {dis.opname[number] for number in set(raw[::2])}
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
    elif nm in _BY_EFFECT:
        try:
            eff = dis.stack_effect(op.opcode, op.arg) if op.opcode else 0
        except ValueError:
            eff = 0
        if eff < 0:
            take(-eff)
        stk.extend([empty] * eff)
    else:
        raise NoCensus(f"the decoder's code holds the Python instruction {nm}, which this check does not know")
