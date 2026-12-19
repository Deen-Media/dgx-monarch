"""Read the decoder's registered links and instance data without invoking the decoder."""

from __future__ import annotations

import argparse
import builtins
import dis
import functools
import hashlib
import importlib.util
import sys
import types
from collections import OrderedDict
from enum import EnumType
from typing import Any

from .vae_decode_code import _BUILTIN, _PLAIN, NoCensus, _owner_state, _Reader, qualified
from .vae_decode_declarations import enum_descriptor_digest, only_isinstance_ref, safe_enum_class, safe_enum_state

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
        self.buffers: set[str] = set()
        self.params: set[str] = set()
        self.mod_callees: dict[str, set[type]] = {}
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
        remaining, text = 32768, 4 << 20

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
            if (remaining := remaining - sum(len(state[k]) for k in STORES)) < 0:
                raise NoCensus("the decoder has too many registered entries")
            for key in STORES:
                entries = state[key]
                for name, child in entries.items():
                    if not name or "." in name or name in state:
                        raise NoCensus("a decoder registration is ambiguous")
                    full = path + "." + name if path else name
                    if (text := text - len(full)) < 0:
                        raise NoCensus("the decoder registration paths are too long")
                    target = None if child is None else visit(child, full) if key == "_modules" else "tensor"
                    self.digest.update(ascii((index, key, name, target)).encode() + b"\0")
            transient = state.get("_non_persistent_buffers_set")
            if (type(transient) is not set or len(transient) > len(state["_buffers"])
                    or any(type(k) is not str or k not in state["_buffers"] for k in transient)):
                raise NoCensus("the decoder has unreadable buffer persistence metadata")
            persistent.update(id(v) for v in state["_parameters"].values() if v is not None)
            self.buffers.update(state["_buffers"])
            self.params.update(state["_parameters"])
            for name, child in ((n, c) for n, c in state["_modules"].items() if c is not None):
                self.mod_callees.setdefault(name, set()).add(type(child))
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
        self.reader, self.remaining = reader, 65536
        self.references: dict[int, tuple[int, Any]] = {}
        self.active: set[int] = set()
        self.shared: set[int] = set()
        self.names: set[str] = set()
        self.containers: dict[str, dict[int, Any]] = {}
        self.tracked: set[str] = set()
        self.buffers: set[str] = set()
        self.mod_callees: dict[str, set[type]] = {}
        self.active_inits: set[types.FunctionType] = set()
        self.dead_methods: set[types.FunctionType] = set()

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
        fields: list[Any] = ([(self.read(k, depth + 1), self.read(v, depth + 1)) for k, v in value.items()]
                             if kind is dict else [self.read(item, depth + 1) for item in value])
        self.active.remove(id(value))
        return kind.__name__ + ":" + hashlib.sha256(repr(fields).encode()).hexdigest()


def empty_store(name: str, value: Any) -> bool:
    """Only the empty, standard torch registries are inert."""
    return name in _HOOKS and (type(value) is OrderedDict or type(value) is dict) and len(value) == 0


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


TORCH_STORES = frozenset(("_modules", "_parameters", "_buffers", "_non_persistent_buffers_set"))
MODULE_MUTATORS = frozenset((
    "register_buffer", "register_parameter", "add_module", "register_module", "set_submodule",
    "load_state_dict", "register_forward_hook", "register_forward_pre_hook", "register_backward_hook",
    "register_full_backward_hook", "register_full_backward_pre_hook", "register_state_dict_pre_hook",
    "register_state_dict_post_hook", "_register_state_dict_hook", "register_load_state_dict_pre_hook",
    "register_load_state_dict_post_hook", "_register_load_state_dict_pre_hook", "_apply", "requires_grad_", "zero_grad",
))


def check_module_mutators(fn: types.FunctionType, code: types.CodeType, ops: list[dis.Instruction], is_ctor: bool,
                          self_name: str | None, lookup_strings: Any, top_fast: Any, writes_local: Any) -> None:
    if not is_ctor:
        if (MODULE_MUTATORS.intersection(code.co_names)
                or (("getattr" in code.co_names or "setattr" in code.co_names) and lookup_strings(fn, code).intersection(MODULE_MUTATORS))):
            raise NoCensus("the decoder may mutate registered module state")
        return
    if MODULE_MUTATORS.intersection(code.co_names) and (
        code is not fn.__code__ or self_name is None or self_name in code.co_cellvars
        or any(writes_local(ins, self_name) for ins in ops)
        or any(i < 1 or ins.opname not in ("LOAD_ATTR", "LOAD_METHOD") or top_fast(ops[i - 1]) != self_name
               for i, ins in enumerate(ops) if ins.argval in MODULE_MUTATORS and ins.opname != "LOAD_CONST")
    ):
        raise NoCensus("the decoder may mutate registered module state")


def active_constructors(
    graph: Graph, reader: _Reader, inactive: set[types.FunctionType],
) -> tuple[set[types.FunctionType], set[types.FunctionType]]:
    """Return ``(active_inits, dead_methods)`` for constructors reachable during decode."""
    graph_classes = {id(o) for _, node in graph.nodes for o in vars(type)["__mro__"].__get__(type(node))}
    active: set[types.FunctionType] = set()
    live: set[int] = set()
    for _ in range(len(reader._classes) + 1):
        live = {cid for c, cid, direct in reader.bound_classes
                if c is not None and (c not in inactive or c in active)
                and not (direct and cid in reader._classes and only_isinstance_ref(c, reader._classes[cid][0]))}
        live.update(id(b) for cid in list(live) if cid in reader._classes
                    for b in _bases(reader._classes[cid][0]))
        nxt = {fn for cid, (o, _) in reader._classes.items() if cid in live
               and type(fn := _members(o).get("__init__")) is types.FunctionType}
        if nxt == active:
            break
        active = nxt
    from .vae_decode_placement import dead_class_methods

    dead_cls = {cid for cid in reader._classes if cid not in graph_classes and cid not in live}
    return active, dead_class_methods(reader, dead_cls)


def check_store_and_tensors(
    ops: list[dis.Instruction], idx: int, op: dis.Instruction, is_reviewed: bool,
) -> bool:
    if not is_reviewed and op.argval in TORCH_STORES:
        if op.argval == "_modules" and pure_store_read(ops, idx):
            return True
        raise NoCensus(f"the decoder accesses internal module store {op.argval}")
    return False


def read_key(namespace: dict[str, Any], read: tuple[Any, ...]) -> str:
    from .vae_decode_reads import IMPORT

    parts = ("import", *map(str, read[1:])) if read and read[0] is IMPORT else tuple(map(str, read))
    return f"ext {namespace.get('__name__', '')}.{'.'.join(parts)}"


def bare_module(namespace: dict[str, Any], read: tuple[Any, ...]) -> str | None:
    from .vae_decode_reads import IMPORT, is_plain_module

    if read[0] is IMPORT:
        _mark, level, mod_name, attr_name = read
        try:
            resolved = importlib.util.resolve_name("." * level + mod_name, namespace.get("__package__")) if level else mod_name
        except (ImportError, ValueError):
            return None
        mod_obj = sys.modules.get(resolved)
        val: Any = vars(mod_obj)[attr_name] if is_plain_module(mod_obj) and attr_name in vars(mod_obj) else None
    else:
        if read[0] not in namespace:
            return None
        val = namespace[read[0]]
        for attr in read[1:]:
            if not ((is_plain_module(val) or type(val) is argparse.Namespace or type(val) is types.SimpleNamespace) and attr in vars(val)):
                return None
            val = vars(val)[attr]
    return f"module:{vars(val).get('__name__', '')}" if is_plain_module(val) else None


def _safe_ext_part(reader: _Reader, item: Any, depth: int = 0) -> str:
    cls, plain_cls = type(item), type(type(item)) is type
    if depth > 4:
        return qualified(cls)
    if plain_cls and cls in _PLAIN:
        return reader._capture(item)
    if plain_cls and cls in (tuple, list):
        return f"{cls.__name__}(" + ",".join(_safe_ext_part(reader, x, depth + 1) for x in item) + ")"
    return ("dict(" + ",".join(f"{_safe_ext_part(reader, k, depth + 1)}:{_safe_ext_part(reader, v, depth + 1)}" for k, v in item.items()) + ")"
            if cls is dict else qualified(cls))


def _ext_digest(reader: _Reader, val: Any, seen: set[int], budget: list[int], depth: int = 0) -> str:
    """Hash an external value recursively without invoking foreign descriptors."""
    from .vae_decode_classes import is_real_state_library, stateless_callable_ok
    from .vae_decode_placement import contextmanager_wrapped
    from .vae_decode_reads import bound, global_reads, is_plain_module
    from .vae_decode_state import is_real_external_module

    budget[0] -= 1
    if depth > 8 or budget[0] < 0:
        raise NoCensus("an external decoder value is too large or nested to compare")
    cls, plain_cls = type(val), type(type(val)) is type
    if plain_cls and cls in _PLAIN:
        return reader._capture(val)
    if cls is types.CodeType:
        return "code:" + reader.code(val)
    if is_plain_module(val):
        return f"module:{vars(val).get('__name__', '')}"
    if plain_cls and cls in _BUILTIN:
        owner, cls_o = getattr(val, "__self__", None), getattr(val, "__objclass__", None)
        om = (vars(owner).get("__name__", "") if type(owner) is types.ModuleType else qualified(owner) if type(owner) is type
              else qualified(cls_o) if type(cls_o) is type else str(getattr(val, "__module__", "") or ""))
        return f"builtin:{qualified(cls)}:{om}:{getattr(val, '__qualname__', getattr(val, '__name__', ''))}"
    if cls is slice:
        return "slice:" + repr([_ext_digest(reader, p, seen, budget, depth + 1) for p in (val.start, val.stop, val.step)])
    if cls is getattr(functools, "_lru_cache_wrapper", None):
        return f"lru:{_ext_digest(reader, vars(val).get('__wrapped__'), seen, budget, depth + 1)}"
    if (plain_cls and cls in (tuple, list, set, frozenset, dict, types.SimpleNamespace,
                              functools.partial, types.MethodType, types.FunctionType)) or issubclass(cls, type):
        if id(val) in seen:
            return f"cycle:{qualified(val) if issubclass(cls, type) else cls.__name__}"
        seen.add(id(val))
        try:
            def sub(item: Any) -> str:
                return _ext_digest(reader, item, seen, budget, depth + 1)
            sha = lambda items: hashlib.sha256(repr(items).encode()).hexdigest()  # noqa: E731

            if plain_cls and cls in (tuple, list, set, frozenset):
                seq = [sub(x) for x in val]
                return f"{cls.__name__}:" + sha(sorted(seq) if cls in (set, frozenset) else seq)
            if cls is dict:
                return "dict:" + sha([(sub(k), sub(v)) for k, v in val.items()])
            if cls is types.SimpleNamespace:
                return "ns:" + sha([(k, sub(v)) for k, v in sorted(vars(val).items())])
            if cls is functools.partial:
                return "partial:" + sha([sub(p) for p in (val.func, val.args, val.keywords, vars(val))])
            if cls is types.MethodType:
                t, is_t = val.__self__, issubclass(type(val.__self__), type)
                return "method:" + sha([sub(val.__func__), sub(t if is_t else type(t)), sub(None if is_t else _owner_state(t))])
            if cls is types.FunctionType:
                if (cm_fn := contextmanager_wrapped(val)) is not None:
                    return "cm:" + sha([sub(cm_fn), [(k, sub(x)) for k, x in sorted(vars(val).items()) if k != "__wrapped__"]])
                ns = val.__globals__
                mstr = ns.get("__name__") if type(ns.get("__name__")) is str else ""
                h = hashlib.sha256(f"{mstr}:{val.__code__.co_qualname}:{reader.code(val.__code__)}".encode() + b"\0")
                if is_real_external_module(ns)[1] or is_real_state_library(mstr, ns):
                    h.update(f"{_safe_ext_part(reader, val.__defaults__)}\0{_safe_ext_part(reader, val.__kwdefaults__)}\0".encode())
                    return f"fn:{mstr}:{val.__code__.co_qualname}:{h.hexdigest()}"
                b_obj = None if val.__builtins__ is vars(builtins) else val.__builtins__
                h.update(sub((val.__name__, val.__qualname__, val.__module__, val.__doc__, b_obj, val.__defaults__, val.__kwdefaults__)).encode() + b"\0")
                for cell in val.__closure__ or ():
                    try:
                        h.update(sub(cell.cell_contents).encode() + b"\0")
                    except ValueError:
                        h.update(b"empty\0")
                for k, v in sorted(vars(val).items()):
                    h.update(f"attr:{k}:{sub(v)}\0".encode())
                for r in sorted(global_reads(val.__code__), key=repr):
                    if (fnd := bound(ns, r, None)) is not None:
                        h.update(f"read:{read_key(ns, r)}:{fnd[0]}.{fnd[1]}:{sub(fnd[2])}\0".encode())
                    elif (bm := bare_module(ns, r)) is not None:
                        h.update(f"read:{read_key(ns, r)}:{bm}\0".encode())
                return f"fn:{mstr}:{val.__code__.co_qualname}:{h.hexdigest()}"
            modname = vars(type)["__module__"].__get__(val)
            if is_plain_module(mobj := sys.modules.get(modname) if type(modname) is str else None) and is_real_state_library(modname, vars(mobj)):
                return f"class:{qualified(val)}"
            if cls is EnumType:
                if (ec := safe_enum_class(val)) is None:
                    raise NoCensus(f"an external enum class {qualified(val)} cannot be verified")
                ep = [(m[0], reader._capture(m[1]), [(k, sub(v)) for k, v in m[2].items()]) for m in ec]
                return f"enumcls:{qualified(val)}:{sha((ep, [(k, enum_descriptor_digest(v, sub)) for k, v in ec[0][3]]))}"
            h = hashlib.sha256(qualified(val).encode() + b"\0")
            skip = ("__dict__", "__weakref__", "__doc__", "__module__", "__qualname__", "__firstlineno__", "__static_attributes__")
            for base in (b for b in _bases(val) if b is not object):
                for k, v in sorted(_members(base).items()):
                    if k in skip or (type(v) is types.WrapperDescriptorType and v.__objclass__ is base and v.__name__ == k):
                        continue
                    vt = type(v)
                    vtxt = (f"{vt.__name__}:{sub(v.__func__)}" if vt is staticmethod or vt is classmethod
                            else f"prop:{[sub(a) if a is not None else '-' for a in (v.fget, v.fset, v.fdel)]}" if vt is property
                            else f"cached:{sub(v.func)}" if vt is functools.cached_property else sub(v))
                    h.update(f"{k}:{vtxt}\0".encode())
            return f"class:{qualified(val)}:{h.hexdigest()}"
        finally:
            seen.discard(id(val))
    torch_mod = sys.modules.get("torch")
    if type(torch_mod) is types.ModuleType and cls is vars(torch_mod).get("dtype"):
        return f"dtype:{val}"
    if (es := safe_enum_state(val, cls)) is not None:
        if (ec := safe_enum_class(cls)) is None:
            raise NoCensus(f"an external enum value of type {qualified(cls)} cannot be verified")
        eparts = [(m[0], reader._capture(m[1]), [(k, _ext_digest(reader, v, seen, budget, depth + 1)) for k, v in m[2].items()]) for m in (es, *ec)]
        cparts = [(k, enum_descriptor_digest(v, lambda it: _ext_digest(reader, it, seen, budget, depth + 1))) for k, v in es[3]]
        return f"enum:{qualified(cls)}.{es[0]}:{hashlib.sha256(repr((eparts, cparts)).encode()).hexdigest()}"
    return f"callable:{_ext_digest(reader, cls, seen, budget, depth + 1)}" if callable(val) and stateless_callable_ok(val, cls) else f"obj:{qualified(cls)}"


def record_external(reader: _Reader, fn: types.FunctionType, read: tuple[Any, ...],
                    out: dict[str, str], seen: dict[str, tuple[str, str]]) -> None:
    from .vae_decode_reads import bound

    ns = fn.__globals__
    if (ext := bound(ns, read, None)) is not None:
        reader.external_reads.append((fn, read, ext[0], ext[2], ext[3]))
        ekey, eval_s = read_key(ns, read), f"{ext[0]}.{ext[1]}:{_ext_digest(reader, ext[2], set(), [4096])}"
    elif (mod_s := bare_module(ns, read)) is not None:
        ekey, eval_s = read_key(ns, read), mod_s
    else:
        return
    if seen.setdefault(ekey, ("ext", eval_s)) != ("ext", eval_s):
        raise NoCensus(f"the decoder reads conflicting external bindings for {ekey}")
    out[ekey] = eval_s
