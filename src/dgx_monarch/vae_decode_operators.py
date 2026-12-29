"""Which methods of a decoder's own classes an instruction runs without naming them, for ``vae_decode_buffers.py``.

``a + b`` calls ``__add__`` or ``__radd__``, ``a[b]`` calls ``__getitem__``,
and so on; ``[*a]`` walks it, ``{a}`` hashes it and ``a.b`` can run a property
or ``__getattr__``. When a value that the check follows takes part, such a method
of the decoder's own classes gets it as an argument, as from a call by name.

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
# The same holds for ``__del__``, which no instruction names at all.
TEXT = ("__format__", "__str__", "__repr__", "__del__")
_ANY_CALL = (*TEXT, "__copy__", "__deepcopy__", "__reduce__", "__reduce_ex__", "__getstate__")  # copy and pickle are Python's own code
# What walks a value: a loop, an unpacking, a star in a call or a display. ``__next__`` where it is its own iterator.
_WALKS = ("__iter__", "__next__", "__getitem__", "__len__", "__length_hint__")
_UNARY = {"UNARY_NEGATIVE": ("__neg__",), "UNARY_POSITIVE": ("__pos__",), "UNARY_INVERT": ("__invert__",),
          "CALL_INTRINSIC_1": ("__pos__",), "GET_ITER": _WALKS, "GET_YIELD_FROM_ITER": _WALKS, "FOR_ITER": ("__next__", "__getitem__"),
          "UNPACK_SEQUENCE": _WALKS, "UNPACK_EX": _WALKS, "LIST_EXTEND": _WALKS,
          "UNARY_NOT": ("__bool__", "__len__"), "TO_BOOL": ("__bool__", "__len__"), "BEFORE_WITH": ("__enter__", "__exit__"),
          "LOAD_SPECIAL": ("__enter__", "__exit__")}
_KEYED = ("__hash__", "__eq__")
_ATTRIBUTES = ("__getattr__", "__getattribute__")
# Python runs these for a function of its own that is named or given: abs, divmod, round, int, reversed, isinstance.
_BY_CALL = ("__abs__", "__divmod__", "__rdivmod__", "__round__", "__trunc__", "__floor__", "__ceil__", "__int__", "__float__",
            "__complex__", "__bytes__", "__reversed__", "__instancecheck__", "__subclasscheck__", "__dir__", "__sizeof__")
METHODS = frozenset({f"__{p}{sign}__" for sign in _SIGNS.values() for p in ("", "r", "i")} | set(_ORDERS) | {
    "__getitem__", "__setitem__", "__delitem__", "__missing__", "__class_getitem__", "__contains__", "__exit__", "__index__", "keys",
    *_KEYED, *_ANY_CALL, *_ATTRIBUTES, *_BY_CALL, *(name for names in _UNARY.values() for name in names)})
# Library functions that apply an operator to what they are given: every C function outside torch, every class of Python's
# own library, as in ``list(a)``, and these methods.
_LOOKUPS = frozenset({
    "index", "count", "remove", "discard", "get", "pop", "setdefault", "fromkeys", "add", "extend", "update", "join", "union",
    "intersection", "difference", "symmetric_difference", "isdisjoint", "issubset", "issuperset", "intersection_update",
    "difference_update", "symmetric_difference_update", "sort", "format_map", "translate"})


def _applies(fn: Any) -> bool:
    """Whether calling ``fn``, a function or class of a library, can run operators on what it is given."""
    owner = str(getattr(fn, "__module__", ""))
    if type(fn) is types.BuiltinFunctionType:
        return not owner.startswith("torch")
    return type(fn) is type and owner.partition(".")[0] in sys.stdlib_module_names


def _operands(nm: str, op: dis.Instruction, stk: list[Any], empty: Any) -> list[tuple[str, tuple[Any, ...]]]:
    """The methods that ``op`` may run, each with the values that it hands them."""
    def top(at: int) -> Any:
        return stk[-at] if len(stk) >= at else empty

    def either(names: tuple[str, ...]) -> list[tuple[str, tuple[Any, ...]]]:
        return [(name, pair) for name in names for pair in ((top(2), top(1)), (top(1), top(2)))]

    if nm == "BINARY_OP":
        text = str(op.argrepr)
        name = _SIGNS.get(text.removesuffix("="), "")
        found: list[tuple[str, tuple[Any, ...]]] = [(f"__{name}__", (top(2), top(1))), (f"__r{name}__", (top(1), top(2)))]
        if name in ("mul", "mod"):  # ``[1] * a`` and ``"%d" % a`` take a number from ``a``
            found += [(number, (top(at),)) for number in ("__index__", "__int__", "__float__") for at in (1, 2)]
        return [*found, (f"__i{name}__", (top(2), top(1)))] if text.endswith("=") else found
    if nm in ("LOAD_ATTR", "LOAD_METHOD"):  # ``value.__str__()`` or a property, by its name
        return [(name, (top(1),)) for name in (str(op.argval), *_ATTRIBUTES)]
    if nm in ("BUILD_SET", "BUILD_MAP", "SET_ADD", "MAP_ADD", "SET_UPDATE", "DICT_UPDATE", "DICT_MERGE"):
        count, keys = int(op.arg or 0), [top(2 if nm == "MAP_ADD" else 1)]
        if nm.startswith("BUILD"):
            keys = [top(at) for at in (range(1, count + 1) if nm == "BUILD_SET" else range(2, 2 * count + 1, 2))]
        walked = {"SET_UPDATE": _WALKS, "DICT_UPDATE": ("keys", *_WALKS), "DICT_MERGE": ("keys", *_WALKS)}.get(nm, ())
        return [*((name, (top(1),)) for name in walked), *(("__hash__", (key,)) for key in keys), *(("__eq__", (key, key)) for key in keys)]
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
        lookups = [("__hash__", (key,)), ("__index__", (key,)), ("__eq__", (key, held)), ("__eq__", (held, key))]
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
    """The arguments of the decoder's ``own`` operator methods and properties that ``op`` fills with a followed value."""
    if nm in ("CALL", "CALL_KW", "CALL_FUNCTION_EX"):
        starred = nm == "CALL_FUNCTION_EX"  # f(*a, **k): what the stars hold is walked
        count = 2 if starred else int(op.arg or 0) + (nm == "CALL_KW")
        given = stk[-count:] if count else []
        callee = stk[max(0, len(stk) - count - 2):len(stk) - (1 if starred else count)]
        # ``held.sort()`` is given nothing, and compares what ``held`` holds.
        walks_its_own = any(slot[0] for slot in callee) and any(slot[2] in _LOOKUPS for slot in callee)
        if not walks_its_own and not any(slot[0] for slot in given):
            return set()
        run = own.intersection((*_ANY_CALL, "keys", *_WALKS) if starred else _ANY_CALL)
        for slot in callee:
            called = [refs.get(ref) for ref in slot[4] or ()]
            if slot[2] in _LOOKUPS or any(_applies(fn) for fn in called):
                run |= own if any(fn in (getattr, hasattr) for fn in called) else own & METHODS  # those two can run a property
        return {(p + name, at) for name in (*run, *_handed(given, refs, methods)) for at in (0, 1, 2, "*") for p in ("", "c:")}
    out: set[tuple[str, int | str]] = set()
    for name, slots in _operands(nm, op, stk, empty):
        if name in own:
            for at, slot in enumerate(slots):
                if slot[0]:
                    for prefix in ("", "c:") if slot[5] else ("",):
                        out.update(((prefix + name, at), (prefix + name, "*")))
    return out
