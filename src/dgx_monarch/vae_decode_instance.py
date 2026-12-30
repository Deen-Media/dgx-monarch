"""A decoder object's own attributes, read without running any of its code.

A layer that ComfyUI built without weights reads here as torch's constructor
leaves it (``as_constructed``). Leaf module: the standard library,
``vae_decode_code`` and ``vae_decode_instructions`` only.
"""
from __future__ import annotations

import sys
import types
from typing import Any

from .vae_decode_code import NoCensus
from .vae_decode_instructions import instructions_of

STORES = ("_modules", "_parameters", "_buffers")
_MISSING = object()
_NO_MODEL = "the VAE has no decoder model whose modules can be listed"


def _members(owner: type) -> Any:
    return vars(type)["__dict__"].__get__(owner)


def _bases(cls: type) -> tuple[type, ...]:
    return vars(type)["__mro__"].__get__(cls)


def _lookup(cls: type, name: str) -> Any:
    for owner in _bases(cls):
        namespace = _members(owner)
        if name in namespace:
            return namespace[name]
    return _MISSING


def _names(values: Any) -> None:
    if len(values) > 4096 or any(type(k) is not str or len(k) > 1024 for k in values):
        raise NoCensus("the decoder has invalid or excessive attribute names")


def attributes(obj: Any) -> dict[str, Any]:
    """Reach the real instance dictionary without running a user getter."""
    cls = type(obj)
    if cls is types.SimpleNamespace or cls is types.ModuleType:
        result = vars(obj)
    else:
        if _lookup(cls, "__getattribute__") is not object.__getattribute__:
            raise NoCensus("the decoder overrides attribute access")
        for owner in _bases(cls):
            descriptor = _members(owner).get("__dict__", _MISSING)
            if descriptor is _MISSING:
                continue
            if (type(descriptor) is not types.GetSetDescriptorType or descriptor.__objclass__ is not owner
                    or descriptor.__name__ != "__dict__"):
                raise NoCensus("the decoder overrides its attribute dictionary")
            result = descriptor.__get__(obj, cls)
            break
        else:
            raise NoCensus(_NO_MODEL)
    if type(result) is not dict:
        raise NoCensus("the decoder has an unreadable attribute dictionary")
    _names(result)
    return result


def memo_owner(vae: Any) -> Any:
    """WeakKeyDictionary calls the object's hash and equality. Only use identity semantics."""
    try:
        obj = attributes(vae).get("first_stage_model")
        if (_lookup(type(obj), "__hash__") is object.__hash__
                and _lookup(type(obj), "__eq__") is object.__eq__):
            return obj
    except NoCensus:
        pass
    return None


def _store(entries: Any) -> None:
    if type(entries) is not dict:
        raise NoCensus("a decoder registration table is not a plain dictionary")
    _names(entries)


def as_constructed(obj: Any, own: dict[str, Any]) -> dict[str, Any]:
    """``own`` with the parameters as torch's own constructor registers them.

    With DynamicVRAM on, ComfyUI builds a ``Linear`` without weights and
    registers each one as the file is read. The order is then the file's,
    and a layer without a bias keeps a plain ``bias = None`` where torch
    registers None. Both read the same, and a Worker's layer is torch's.
    """
    ops = sys.modules.get("comfy.ops")
    outer = vars(ops).get("disable_weight_init") if type(ops) is types.ModuleType else None
    linear = _members(outer).get("Linear") if type(outer) is type else None
    parameters = own.get("_parameters")
    if (type(linear) is not type or type(parameters) is not dict or "comfy_need_lazy_init_bias" not in own
            or _lookup(type(obj), "__init__") is not _members(linear).get("__init__")
            or not {"weight"} <= parameters.keys() <= {"weight", "bias"}
            or ("bias" in own) is ("bias" in parameters) or own.get("bias") is not None):
        return own
    view = {name: value for name, value in own.items() if name != "bias"}
    view["_parameters"] = {"weight": parameters["weight"], "bias": parameters.get("bias")}
    return view


def held(obj: Any) -> dict[str, Any]:
    """Include torch's redirected names when checking for method overrides."""
    own = as_constructed(obj, attributes(obj)).copy()
    for key in STORES:
        if key not in own:
            continue
        entries = own[key]
        _store(entries)
        for name, value in entries.items():
            if not name or "." in name or name in own:
                raise NoCensus("a decoder registration is ambiguous")
            own[name] = value
    return own


def _empty(obj: Any) -> bool:
    """A precision-only stand-in can declare a literal empty list of sites."""
    named = _lookup(type(obj), "named_modules")
    return (type(named) is types.FunctionType and not attributes(obj)
            and [(i.opname, i.arg) for i in instructions_of(named.__code__) if i.opname not in ("RESUME", "NOP")]
            == [("BUILD_LIST", 0), ("RETURN_VALUE", None)])


def _module(obj: Any, base: type) -> dict[str, Any]:
    cls = type(obj)
    if not any(owner is base for owner in _bases(cls)):
        raise NoCensus(_NO_MODEL)
    own = attributes(obj)
    for name in ("named_modules", "__getattr__", "__setattr__"):
        if name in own or _lookup(cls, name) is not _members(base)[name]:
            raise NoCensus("a decoder module overrides traversal or attribute access")
    for owner in _bases(cls):
        if "__slots__" in _members(owner):
            raise NoCensus("a decoder module stores settings in slots")
    for name in STORES:
        if _lookup(cls, name) is not _MISSING:
            raise NoCensus("a decoder registration store is shadowed")
        _store(own.get(name))
    if _lookup(cls, "optimized_attention") is not _MISSING:
        raise NoCensus("the decoder holds attention on a class")
    return as_constructed(obj, own)
