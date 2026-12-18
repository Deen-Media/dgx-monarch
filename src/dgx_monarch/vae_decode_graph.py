"""Read the decoder's registered links and instance data without invoking the decoder."""

from __future__ import annotations

import dis
import hashlib
import sys
import types
from collections import OrderedDict
from typing import Any

from .vae_decode_code import _BUILTIN, _PLAIN, NoCensus, _Reader, qualified

STORES = ("_modules", "_parameters", "_buffers")
_HOOKS = frozenset({
    "_backward_hooks", "_backward_pre_hooks", "_forward_hooks", "_forward_hooks_always_called",
    "_forward_hooks_with_kwargs", "_forward_pre_hooks", "_forward_pre_hooks_with_kwargs",
    "_load_state_dict_post_hooks", "_load_state_dict_pre_hooks", "_state_dict_hooks", "_state_dict_pre_hooks",
})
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


def held(obj: Any) -> dict[str, Any]:
    """Include torch's redirected names when checking for method overrides."""
    own = attributes(obj).copy()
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
            and [(i.opname, i.arg) for i in dis.get_instructions(named) if i.opname not in ("RESUME", "NOP")]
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
    return own


class Graph:
    """One node per instance, one edge per registration, including None and aliases."""

    def __init__(self, root: Any, *, precision_only: bool = False) -> None:
        self.nodes: list[tuple[str, Any]] = []
        self.transient: list[tuple[int, str, str, Any]] = []
        persistent: set[int] = set()
        self.digest = hashlib.sha256()
        torch = sys.modules.get("torch.nn.modules.module")
        base = vars(torch).get("Module") if type(torch) is types.ModuleType else None
        if type(base) is not type or not any(c is base for c in _bases(type(root))):
            if precision_only and _empty(root):
                return
            raise NoCensus(_NO_MODEL)
        seen: dict[int, int] = {}
        active: set[int] = set()
        remaining = 32768
        text = 4 << 20

        def visit(obj: Any, path: str) -> int:
            nonlocal remaining, text
            if id(obj) in active:
                raise NoCensus("the decoder has a cycle of child modules")
            if id(obj) in seen:
                return seen[id(obj)]
            if len(active) >= 64 or len(seen) >= 8192:
                raise NoCensus("the decoder has too many modules or levels")
            index = seen[id(obj)] = len(self.nodes)
            self.nodes.append((path, obj))
            active.add(id(obj))
            state = _module(obj, base)
            remaining -= sum(len(state[k]) for k in STORES)
            if remaining < 0:
                raise NoCensus("the decoder has too many registered entries")
            for key in STORES:
                entries = state[key]
                for name, child in entries.items():
                    if not name or "." in name or name in state:
                        raise NoCensus("a decoder registration is ambiguous")
                    full = path + "." + name if path else name
                    text -= len(full)
                    if text < 0:
                        raise NoCensus("the decoder registration paths are too long")
                    target = None if child is None else visit(child, full) if key == "_modules" else "tensor"
                    self.digest.update(ascii((index, key, name, target)).encode() + b"\0")
            transient = state.get("_non_persistent_buffers_set")
            if (type(transient) is not set or len(transient) > len(state["_buffers"])
                    or any(type(k) is not str or k not in state["_buffers"] for k in transient)):
                raise NoCensus("the decoder has unreadable buffer persistence metadata")
            persistent.update(id(v) for v in state["_parameters"].values() if v is not None)
            for name, tensor in state["_buffers"].items():
                if name in transient:
                    self.transient.append((index, path, name, tensor))
                elif tensor is not None:
                    persistent.add(id(tensor))
            self.digest.update(ascii((index, sorted(transient))).encode() + b"\0")
            active.remove(id(obj))
            return index

        visit(root, "")
        self.transient.sort(key=lambda entry: entry[0])
        if any(id(tensor) in persistent for _, _, _, tensor in self.transient):
            raise NoCensus("a decoder buffer is both persistent and nonpersistent")


class Settings:
    """Preserve setting order, scalar bits and references across decoder modules."""

    def __init__(self, reader: _Reader) -> None:
        self.reader = reader
        self.remaining = 65536
        self.references: dict[int, tuple[int, Any]] = {}
        self.active: set[int] = set()
        self.shared: set[int] = set()
        self.names: set[str] = set()
        self.containers: dict[str, dict[int, Any]] = {}
        self.tracked: set[str] = set()

    def watch_store(self, name: str, value: Any) -> None:
        self.names.add(name)
        self.containers.setdefault(name, {})[id(value)] = value

    def field(self, name: str, value: Any) -> str:
        from .vae_decode_state import _mutable

        text = self.read(value)
        self.names.add(name)
        if _mutable(value):
            self.containers.setdefault(name, {})[id(value)] = value
        return text

    def read(self, value: Any, depth: int = 0) -> str:
        self.remaining -= 1
        if depth > 12 or self.remaining < 0:
            raise NoCensus("the decoder settings are too large or nested to compare")
        kind = type(value)
        if any(kind is t for t in _PLAIN):
            return self.reader._capture(value)
        torch_mod = sys.modules.get("torch")
        if type(torch_mod) is types.ModuleType and kind is vars(torch_mod).get("dtype"):
            return self.reader._capture(value)
        if kind is not list and kind is not dict and kind is not tuple:
            raise NoCensus("the decoder holds an unsupported instance setting")
        if id(value) in self.active:
            raise NoCensus("a decoder setting contains a cycle")
        if kind is not tuple:
            if id(value) in self.references:
                self.shared.add(id(value))
                return "reference:" + str(self.references[id(value)][0])
            self.references[id(value)] = (len(self.references), value)
        self.active.add(id(value))
        if kind is dict:
            fields: list[Any] = [(self.read(k, depth + 1), self.read(v, depth + 1)) for k, v in value.items()]
        else:
            fields = [self.read(item, depth + 1) for item in value]
        self.active.remove(id(value))
        return kind.__name__ + ":" + hashlib.sha256(repr(fields).encode()).hexdigest()


def empty_store(name: str, value: Any) -> bool:
    """Only the empty, standard torch registries are inert."""
    if name in _HOOKS:
        return (type(value) is OrderedDict or type(value) is dict) and len(value) == 0
    return False


def pure_store_read(ops: Any, idx: int) -> bool:
    """True for a direct read-only membership check or zero-arg keys/values/items view on a torch store."""
    if idx + 1 >= len(ops):
        return False
    nxt = ops[idx + 1]
    if nxt.opname == "CONTAINS_OP":
        return True
    if nxt.opname not in ("LOAD_ATTR", "LOAD_METHOD") or nxt.argval not in ("keys", "values", "items") or idx + 2 >= len(ops):
        return False
    c = ops[idx + 3] if ops[idx + 2].opname == "PRECALL" and ops[idx + 2].arg == 0 and idx + 3 < len(ops) else ops[idx + 2]
    return c.opname == "CALL" and c.arg == 0


def external_entry(reader: _Reader, ext: tuple[str, str, Any, dict[str, Any]]) -> str:
    """Stable digest entry for an external-module read without invoking descriptors."""
    mod, attr, val, _source = ext
    cls = type(val)
    if cls in _PLAIN:
        return f"{mod}.{attr}:{reader.value(val)}"
    if cls in _BUILTIN:
        owner = getattr(val, "__self__", None)
        om = (vars(owner).get("__name__", "") if type(owner) is types.ModuleType
              else str(getattr(val, "__module__", "") or ""))
        return f"{mod}.{attr}:{qualified(cls)}:{om}:{getattr(val, '__qualname__', getattr(val, '__name__', ''))}"
    if cls is types.FunctionType:
        return f"{mod}.{attr}:fn:{val.__globals__.get('__name__', '')}:{val.__code__.co_qualname}:{reader.code(val.__code__)}"
    return f"{mod}.{attr}:{qualified(cls)}"
