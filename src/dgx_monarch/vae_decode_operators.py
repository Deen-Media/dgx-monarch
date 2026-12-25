"""Which methods of a decoder's own classes an instruction runs without naming them, for ``vae_decode_buffers.py``.

``a + b`` calls ``__add__`` or ``__radd__``, ``a[b]`` calls ``__getitem__``,
and so on. When a value that the check follows takes part, such a method of
the decoder's own classes gets it as an argument, as from a call by name.

The standard library only.
"""
from __future__ import annotations

import dis
import sys
import types
from typing import Any

_SIGNS = {"+": "add", "&": "and", "//": "floordiv", "<<": "lshift", "@": "matmul", "*": "mul", "%": "mod", "|": "or",
          "**": "pow", ">>": "rshift", "-": "sub", "/": "truediv", "^": "xor"}
_ORDERS = ("__eq__", "__ne__", "__lt__", "__le__", "__gt__", "__ge__")
# Many ways lead to these: f'{a:3}', '%s' % [a], str.format, a logger, the text of an exception. But an object that holds a
# buffer was made by a call that was given the buffer. So that call counts as one of them, whatever writes the text later.
TEXT = ("__format__", "__str__", "__repr__")
_UNARY = {"UNARY_NEGATIVE": ("__neg__",), "UNARY_POSITIVE": ("__pos__",), "UNARY_INVERT": ("__invert__",),
          "CALL_INTRINSIC_1": ("__pos__",), "GET_ITER": ("__iter__", "__getitem__", "__len__"), "FOR_ITER": ("__next__", "__getitem__"),
          "UNARY_NOT": ("__bool__", "__len__"), "TO_BOOL": ("__bool__", "__len__"), "BEFORE_WITH": ("__enter__", "__exit__"),
          "LOAD_SPECIAL": ("__enter__", "__exit__")}
_KEYED = ("__hash__", "__eq__")
METHODS = frozenset({f"__{p}{sign}__" for sign in _SIGNS.values() for p in ("", "r", "i")} | set(_ORDERS) | {
    "__getitem__", "__setitem__", "__delitem__", "__missing__", "__class_getitem__", "__contains__", "__exit__", *_KEYED, *TEXT,
    *(name for names in _UNARY.values() for name in names)})
# Library functions that apply an operator to what they are given: every C function outside torch, and these methods.
_LOOKUPS = frozenset({"index", "count", "remove", "discard", "get", "pop", "setdefault", "fromkeys"})


def _operands(nm: str, op: dis.Instruction, stk: list[Any], empty: Any) -> list[tuple[str, tuple[Any, ...]]]:
    """The methods that ``op`` may run, each with the values that it hands them."""
    def top(at: int) -> Any:
        return stk[-at] if len(stk) >= at else empty

    def either(names: tuple[str, ...]) -> list[tuple[str, tuple[Any, ...]]]:
        return [(name, pair) for name in names for pair in ((top(2), top(1)), (top(1), top(2)))]

    if nm == "BINARY_OP":
        text = str(op.argrepr)
        name = _SIGNS.get(text.removesuffix("="), "")
        found = [(f"__{name}__", (top(2), top(1))), (f"__r{name}__", (top(1), top(2)))]
        return [*found, (f"__i{name}__", (top(2), top(1)))] if text.endswith("=") else found
    if nm in ("LOAD_ATTR", "LOAD_METHOD"):  # ``value.__str__()``, by its name
        return [(str(op.argval), (top(1),))]
    if nm == "COMPARE_OP":
        # From Python 3.13 it can also make a truth value of the answer itself, which may be the other operand.
        return either((*_ORDERS, "__bool__", "__len__") if sys.version_info >= (3, 13) else _ORDERS)
    if nm == "CONTAINS_OP":
        return [("__contains__", (top(1), top(2))), *((name, (top(1),)) for name in ("__iter__", "__next__")), *either(("__eq__",)),
                ("__hash__", (top(2),))]
    if nm in ("BINARY_SUBSCR", "STORE_SUBSCR", "DELETE_SUBSCR", "BINARY_SLICE", "STORE_SLICE"):
        sliced = nm.endswith("_SLICE")
        key = top(1) if not sliced else (top(1)[0] or top(2)[0], None, None, None, None, True)
        held, value = top(3 if sliced else 2), top(4 if sliced else 3)
        lookups = [("__hash__", (key,)), ("__eq__", (key, held)), ("__eq__", (held, key))]
        if nm.startswith("STORE"):
            return [("__setitem__", (held, key, value)), *lookups]
        if nm.startswith("DELETE"):
            return [("__delitem__", (held, key)), *lookups]
        return [*((name, (held, key)) for name in ("__getitem__", "__missing__", "__class_getitem__")), *lookups]
    if nm == "WITH_EXCEPT_START":
        return [("__exit__", (empty, top(1), top(1), top(1)))]
    if nm in _UNARY or nm.startswith(("POP_JUMP_", "JUMP_IF_")):
        return [(name, (top(1),)) for name in _UNARY.get(nm, ("__bool__", "__len__"))]
    return []


def _handed(given: list[Any], refs: dict[int, Any], methods: frozenset[str]) -> set[str]:
    """The names of the functions among ``given``. Whoever is called with one and a buffer can run the one on the other."""
    held = [refs.get(ref) for slot in given for ref in slot[4] or ()]
    codes = [fn.__code__ if type(fn) is types.FunctionType else fn for fn in held]
    named = {name for slot in given if slot[2] and not slot[0] for name in slot[2].split(",")}
    return named & methods | {code.co_name for code in codes if type(code) is types.CodeType}


def operator_calls(
    nm: str, op: dis.Instruction, stk: list[Any], empty: Any, own: frozenset[str], refs: dict[int, Any], methods: frozenset[str],
) -> set[tuple[str, int | str]]:
    """The arguments of the decoder's ``own`` operator methods that ``op`` fills with a followed value."""
    if nm in ("CALL", "CALL_KW"):
        count = int(op.arg or 0) + (nm == "CALL_KW")
        given = stk[-count:] if count else []
        if not any(slot[0] for slot in given):
            return set()
        run = own.intersection(TEXT)
        for slot in stk[-count - 2:-count]:
            called = [refs.get(ref) for ref in slot[4] or ()]
            if slot[2] in _LOOKUPS or any(
                    type(fn) is types.BuiltinFunctionType and not str(fn.__module__).startswith("torch") for fn in called):
                run = own
        return {(p + name, at) for name in (*run, *_handed(given, refs, methods)) for at in (0, 1, 2, "*") for p in ("", "c:")}
    out: set[tuple[str, int | str]] = set()
    for name, slots in _operands(nm, op, stk, empty):
        if name in own:
            for at, slot in enumerate(slots):
                if slot[0]:
                    for prefix in ("", "c:") if slot[5] else ("",):
                        out.update(((prefix + name, at), (prefix + name, "*")))
    return out
