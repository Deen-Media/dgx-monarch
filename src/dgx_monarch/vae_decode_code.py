"""Digests of Python code, for the census of a VAE's code (vae_decode_census.py).

A digest reads what a function runs and leaves out what differs from host to
host for the same code: the file name and the line numbers. It reads the
bytecode, the names and the constants of the code and of the code nested in
it, a function's defaults and what it closes over, and the functions a class
defines. This package's own wrappers on ComfyUI are read through to the
function they stand in for, since the driver and a Worker hold different ones.

A leaf: outside its functions it imports the standard library only.
"""
from __future__ import annotations

import builtins
import functools
import hashlib
import struct
import sys
import types
from contextlib import suppress
from typing import Any

# functools.wraps copies a shim's markers to an extension's own function. Only read through wrappers
# whose code belongs to the original factory and whose closure cell still binds the same wrapped target.
_SHIMS = {
    "vae_decode_route": (("_entry_wrapper", "__wrapped__", "original"), ("_tiled_wrapper", "__wrapped__", "original")),
    "vae_decode_relief": (("with_relief", "__wrapped__", "original"), ("with_sampler_guard", "__wrapped__", "original")),
    "vae_encode_item": (("by_item", "__wrapped__", "original"),),
    "driver_uma_memory": (("corrected_reading", "__wrapped__", "original"),),
    "actor.comfy_bridge": (("_patch_uma_free_memory", "__wrapped__", "original"), ("_instrument_gpu_load", "__wrapped__", "inner")),
    "actor.comfy_shard_size": (("install", "_dgxm_orig", "original"),),
    "actor.pread_backend": (("_enable_pread_backend", "_dgxm_orig", "_orig"),),
    "actor.lora_cast_time": (("_patch_weight_to_device", "_dgxm_stock", "stock"), ("_then_keep_full_load_weights", "_dgxm_stock", "stock")),
}
_BUILTIN = (types.BuiltinFunctionType, types.WrapperDescriptorType, types.MethodDescriptorType,
            types.ClassMethodDescriptorType, types.MethodWrapperType, types.GetSetDescriptorType, types.MemberDescriptorType)
_PLAIN = (type(None), bool, int, float, complex, str, bytes, type(Ellipsis))
_DEPTH = 8
# Compiler and type machinery metadata. Exclude only these named fields.
_METADATA = frozenset({"__module__", "__doc__", "__qualname__", "__annotations__", "__dict__", "__weakref__",
                       "__firstlineno__", "__static_attributes__", "__classcell__", "__slots__",
                       "__annotate_func__", "__annotations_cache__", "__classdictcell__"})


class NoCensus(Exception):
    """Why this VAE's code cannot be held equal on a Worker; the text is the reason given."""


def qualified(cls: type) -> str:
    # Read class metadata from type itself. Do not call a custom metaclass or ask a non-string value to format itself.
    module = vars(type)["__module__"].__get__(cls)
    name = vars(type)["__qualname__"].__get__(cls)
    if type(module) is not str or type(name) is not str:
        raise NoCensus("a class has unreadable identity")
    return module + "." + name


def canonical(cls: type, allowed: frozenset[str]) -> bool:
    """Check identity at a reviewed, already loaded binding without resolving a descriptor."""
    if qualified(cls) not in allowed:
        return False
    module = vars(type)["__module__"].__get__(cls)
    name = vars(type)["__qualname__"].__get__(cls)
    current: Any = sys.modules.get(module)
    if type(current) is not types.ModuleType:
        return False
    namespace = vars(current)
    for part in name.split("."):
        current = namespace.get(part)
        if not issubclass(type(current), type):
            return False
        namespace = vars(type)["__dict__"].__get__(current)
    return current is cls


# These are constructor defaults on the supported video decoders. Each class
# is also queued for the same code and setting checks as a global binding.
_DEFAULT_CLASSES = frozenset({
    "comfy.ops.disable_weight_init",
    "comfy.ops.disable_weight_init.Conv2d",
    "comfy.ldm.modules.diffusionmodules.model.ResnetBlock",
    "comfy.ldm.modules.diffusionmodules.model.AttnBlock",
})


def _outside_module(module: str) -> bool:
    return any(module == name or module.startswith(name + ".") for name in ("torch", "builtins"))


def _outside(cls: type) -> bool:
    return _outside_module(qualified(cls).split(".", 1)[0])


def _own_original(fn: Any) -> Any:
    """What this package's marked wrapper ``fn`` stands in for, or None when ``fn`` is no such wrapper."""
    if type(fn) is not types.FunctionType:
        return None
    namespace = fn.__globals__
    module = str(namespace.get("__name__", ""))
    if (not module.startswith(f"{__package__}.") or sys.modules.get(module) is None
            or vars(sys.modules[module]) is not namespace):
        return None
    source = module[len(__package__) + 1:]
    for factory, attr, cell_name in _SHIMS.get(source, ()):
        code = getattr(namespace.get(factory), "__code__", None)
        if code is None or not any(fn.__code__ is c for c in code.co_consts):
            continue
        original, closure = vars(fn).get(attr), fn.__closure__
        if not callable(original) or closure is None:
            return None
        try:
            index = fn.__code__.co_freevars.index(cell_name)
            captured = closure[index].cell_contents
        except (ValueError, IndexError):
            return None
        return original if captured is original else None
    return None


def unwrapped(fn: Any) -> Any:
    """``fn`` with this package's own wrappers taken off, to the first object that is none."""
    for _ in range(32):
        inner = _own_original(fn)
        if inner is None:
            return fn
        fn = inner
    raise NoCensus("this package's wrappers nest too deep to read")


def _owner_state(owner: Any) -> Any:
    """Read an ordinary method receiver's instance dictionary without calling a getter."""
    cls = type(owner)
    if cls is not type and type(cls) is type and len(cls.__bases__) == 1 and cls.__base__ is object:
        namespace = vars(cls)
        # The instance dictionary does not show a receiver setting stored on a class or behind a descriptor.
        for name, member in namespace.items():
            if name not in ("__module__", "__dict__", "__weakref__", "__doc__", "__qualname__",
                            "__firstlineno__", "__static_attributes__", "__annotations_cache__") and type(member) is not types.FunctionType:
                raise NoCensus("a bound method's class holds additional state")
        descriptor = namespace.get("__dict__")
        if (type(descriptor) is types.GetSetDescriptorType and descriptor.__objclass__ is cls
                and "__slots__" not in namespace and "__getattribute__" not in namespace
                and "__getattr__" not in namespace):
            return descriptor.__get__(owner, cls)
    raise NoCensus("a bound method's owner cannot be compared")


_MUTATING_BUILTINS = frozenset({"setattr", "delattr", "exec", "eval", "compile", "globals", "locals", "vars", "__import__"})
_TRUSTED_BUILTIN_PACKAGES = frozenset({"builtins", "torch", "einops", "comfy_kitchen"})


def _safe_type(val: Any) -> type:
    cls = type(val)
    if any("__class__" in vars(type)["__dict__"].__get__(b) for b in vars(type)["__mro__"].__get__(cls) if b is not object):
        raise NoCensus("a decoder value defines a custom __class__ descriptor")
    return cls


def check_bound_builtin(value: Any, *, allow_descriptor: bool = False) -> None:
    """Reject bound builtins and method wrappers that can mutate or hold state."""
    if type(value) is types.MethodWrapperType:
        raise NoCensus("a bound builtin method cannot be compared")
    if not allow_descriptor and getattr(value, "__name__", "") in ("__setattr__", "__delattr__"):
        raise NoCensus("a bound builtin method cannot be compared")
    owner = getattr(value, "__self__", None)
    if owner is None:
        return
    if type(owner) is types.ModuleType:
        modname = vars(owner).get("__name__")
        if (type(modname) is str and sys.modules.get(modname) is owner
                and (modname.split(".", 1)[0] in _TRUSTED_BUILTIN_PACKAGES
                     or modname.split(".", 1)[0] in sys.stdlib_module_names)):
            if owner is builtins and getattr(value, "__name__", "") in _MUTATING_BUILTINS:
                raise NoCensus("a bound builtin method cannot be compared")
            return
        raise NoCensus("a bound builtin method cannot be compared")
    if type(owner) is type:
        name = qualified(owner)
        pkg = name.split(".", 1)[0]
        if (pkg in ("builtins", "torch") or pkg in sys.stdlib_module_names) and canonical(owner, frozenset((name,))):
            return
    raise NoCensus("a bound builtin method cannot be compared")


class _Reader:
    """One census pass: digests of code, with every class and function read once."""

    @staticmethod
    def canonical_builtins(fn: types.FunctionType) -> bool:
        """True when ``fn.__builtins__`` is standard builtins or a canonical subset dict."""
        b = fn.__builtins__
        return b is vars(builtins) or (
            type(b) is dict and all(k in vars(builtins) and v is vars(builtins)[k] for k, v in b.items()))

    def __init__(self, vae: Any = None) -> None:
        self.vae = vae
        # Each function read is held beside its digest: an id is reused once its object is freed.
        self._functions: dict[int, tuple[Any, str]] = {}
        self._classes: dict[int, tuple[type, str]] = {}
        self._contributions: dict[str, str] = {}
        self._open: set[int] = set()
        self._mutable: dict[int, Any] = {}
        self._remaining = 65536
        self._bytes = 1 << 20
        # While set, every function read is also queued for the names it reads (vae_decode_census._follow).
        self.following = False
        self.pending: list[types.FunctionType] = []
        self.entry: types.FunctionType | None = None
        self.references, self.followed_fns = list[types.FunctionType](), list[types.FunctionType]()
        self.table_reads: list[tuple[types.FunctionType, tuple[Any, ...], Any]] = []
        self.external_fns, self.library_fns = list[types.FunctionType](), list[types.FunctionType]()
        self.external_reads: list[tuple[types.FunctionType, tuple[Any, ...], str, Any, dict[str, Any]]] = []
        # Diagnostic code is hashed without following globals; retain capture edges for later consumers.
        self._parents: list[int] = []
        self._edges: dict[int, list[types.FunctionType | type]] = {}
        self._edge_budget = 65536
        self.approved: dict[int, int] = {}
        self.defaults: list[type] = []
        self.settings: dict[int, str] = {}
        self.orders: dict[int, tuple[type, ...]] = {}
        self.bound_classes: set[tuple[Any, int, bool]] = set()
        self.fn_sources: dict[int, set[int | None]] = {}
        self._owner: type | None = None

    def _reference(self, item: types.FunctionType | type) -> None:
        if type(item) is types.FunctionType:
            self.fn_sources.setdefault(id(item), set()).add(self._parents[-1] if self._parents else None)
        if not self.following:
            if self._parents:
                self._edge_budget -= 1
                if self._edge_budget < 0:
                    raise NoCensus("too many decoder captures to follow")
                self._edges.setdefault(self._parents[-1], []).append(item)
            return
        # Consume each saved list once without rehashing mutable defaults.
        pending = [item]
        while pending:
            target = pending.pop()
            if type(target) is types.FunctionType:
                if len(self.references) >= 65536:
                    raise NoCensus("too many decoder function references to compare")
                self.references.append(target)
                self.pending.append(target)
            pending.extend(self._edges.pop(id(target), ()))

    def check_placement(self, omitted: set[str], vae: Any = None, graph: Any = None) -> None:
        """Only unused loader fields may be left out of an extension's proof."""
        if not omitted:
            return
        from .vae_decode_loader import check_links, check_patcher, dynamic_loader
        from .vae_decode_placement import reviewed_placement_consumer
        from .vae_decode_reads import check_placement

        if self.pending or self.defaults:
            raise NoCensus("the decoder placement traversal is incomplete")
        stock_ok = False
        if vae is not None or graph is not None:
            from .vae_decode_graph import Graph
            from .vae_decode_instance import attributes

            if (type(graph) is not Graph or not graph.nodes
                    or attributes(vae).get("first_stage_model") is not graph.nodes[0][1]):
                raise NoCensus("the decoder placement graph no longer belongs to this VAE")
            sd = sys.modules.get("comfy.sd")
            owner = vars(sd).get("VAE") if type(sd) is types.ModuleType else None
            if type(owner) is type and type(vae) is owner:
                patcher = check_links(vae, graph.nodes[0][1])
                check_patcher(patcher, dynamic_loader(patcher))
                stock_ok = True
        reached = dict.fromkeys(self.references)
        for fn in reached:
            if stock_ok and reviewed_placement_consumer(fn):
                continue
            check_placement(fn, omitted)
        # Outer definitions remain part of the comparison. A declaration alone cannot justify exempting a placement read.
        for fn, _ in self._functions.values():
            if fn not in reached:
                if stock_ok and reviewed_placement_consumer(fn):
                    continue
                check_placement(fn, omitted)

    def _capture(self, value: Any, depth: int = 0) -> str:
        """Hash an argument or cell without running protocols on foreign objects."""
        self._remaining -= 1
        if depth > _DEPTH or self._remaining < 0:
            raise NoCensus("a function's inputs are too large or nested to compare")
        kind = type(value)
        if any(kind is scalar for scalar in _PLAIN):
            if kind is int and value.bit_length() > 4096:
                raise NoCensus("a captured integer is too large to compare")
            if kind is str or kind is bytes:
                self._bytes -= len(value)
                if self._bytes < 0:
                    raise NoCensus("too much data captured by the decoder")
                raw = value if kind is bytes else value.encode("utf8", "surrogatepass")
                return kind.__name__ + ":" + hashlib.sha256(raw).hexdigest()
            return self.value(value)

        def read(item: Any) -> str:
            return self._capture(item, depth + 1)

        if kind is list or kind is dict:
            # Two references to the same mutable argument can affect each other.
            if id(value) in self._mutable:
                raise NoCensus("a captured container is shared or cyclic")
            self._mutable[id(value)] = value
        if kind is dict:
            parts: list[Any] = [(read(k), read(v)) for k, v in value.items()]
        elif kind is list or kind is tuple:
            parts = [read(item) for item in value]
        elif kind is slice:
            parts = [read(value.start), read(value.stop), read(value.step)]
        elif kind is types.FunctionType:
            return "function:" + self.function(value, depth + 1)
        elif kind is functools.partial:
            from .vae_decode_state import partial

            parts = [read(value.func), read(value.args), read(value.keywords), read(vars(value))]
            partial(value)
        elif kind is types.MethodType:
            owner = value.__self__
            state = _owner_state(owner)
            # An ordinary method can delegate to another method on its receiver.
            from .vae_decode_state import receiver

            parts = [read(value.__func__), read(state), self.of_class(type(owner))]
            receiver(value.__func__, state, type(owner))
        else:
            torch = sys.modules.get("torch")
            attrs = vars(torch) if type(torch) is types.ModuleType else {}
            if kind is attrs.get("dtype"):
                return "dtype:" + str(value)
            if any(value is cls for cls in (dict, tuple, map, zip)) or value is attrs.get("Tensor"):
                return "class:" + qualified(value)
            if kind is type and canonical(value, _DEFAULT_CLASSES):
                self.defaults.append(value)
                return "class:" + qualified(value)
            # A wrapper may retain the unbound Tensor operation it replaces. It has no receiver; a bound method has.
            if kind is types.MethodDescriptorType and attrs.get("Tensor") is not None:
                base = vars(type)["__base__"].__get__(attrs["Tensor"])
                if (value.__objclass__ is base
                        and vars(type)["__dict__"].__get__(base).get(value.__name__) is value):
                    return "torch.Tensor." + value.__name__
            if kind is types.BuiltinFunctionType:
                with suppress(NoCensus):
                    check_bound_builtin(value)
                    return self.value(value)
            if value is self.vae and not self.following:  # ComfyUI prices a MiniMax H3 decode from the VAE's own fields
                return "the VAE object"
            if qualified(kind) == "typing._Sentinel" and value is vars(sys.modules["typing"]).get("_sentinel"):
                return "typing's mark for no value"  # what typing.NamedTuple takes for its fields since Python 3.13
            raise NoCensus("a function captures an input that cannot be compared")
        # Only built-in lists, pairs and strings reach repr, which keeps their order and bounds whatever they hold.
        return kind.__name__ + ":" + hashlib.sha256(repr(parts).encode()).hexdigest()

    def value(self, value: Any, depth: int = 0) -> str:
        """Stable text for code constants and for bindings outside an argument or cell."""
        cls = _safe_type(value)
        if isinstance(value, _PLAIN):
            if isinstance(value, float):
                tag = "float" if cls is float else qualified(cls)
                return f"{tag}:{struct.pack('>d', float.__float__(value)).hex()}"
            if isinstance(value, complex):
                tag = "complex" if cls is complex else qualified(cls)
                return f"{tag}:{struct.pack('>dd', complex.real.__get__(value), complex.imag.__get__(value)).hex()}"
            return f"{cls.__name__}:{value!r}"
        if depth > _DEPTH:
            raise NoCensus("a function's constants nest too deep to read")
        if cls is types.CodeType:
            return "code:" + self.code(value, depth + 1)
        if isinstance(value, dict):
            return "dict:" + repr([(self.value(k, depth + 1), self.value(v, depth + 1)) for k, v in value.items()])
        if isinstance(value, (tuple, list)):
            return f"{cls.__name__}[" + ",".join(self.value(item, depth + 1) for item in value) + "]"
        if cls is slice:  # from Python 3.14 a slice of constants is a constant of the code
            return "slice[" + ",".join(self.value(item, depth + 1) for item in (value.start, value.stop, value.step)) + "]"
        if isinstance(value, (set, frozenset)):  # a set's order follows the hash seed
            return "set[" + ",".join(sorted(self.value(item, depth + 1) for item in value)) + "]"
        if cls is types.FunctionType:
            return "function:" + self.function(value, depth + 1)
        if cls is types.MethodType or cls is functools.partial:
            return self._capture(value)
        if issubclass(cls, type):
            return "class:" + qualified(value)
        if any(cls is t for t in _BUILTIN):
            check_bound_builtin(value)
            owner, cls_owner = getattr(value, "__self__", None), getattr(value, "__objclass__", None)
            qname = getattr(value, "__qualname__", getattr(value, "__name__", ""))
            mod = (vars(owner).get("__name__", "") if type(owner) is types.ModuleType
                   else qualified(owner) if type(owner) is type
                   else qualified(cls_owner) if type(cls_owner) is type else str(getattr(value, "__module__", "") or ""))
            return f"builtin:{qname}" if owner is builtins else f"builtin:{mod}:{qname}"
        return "object:" + qualified(cls)

    def callable(self, value: Any, depth: int = 0) -> str:
        """As ``value``, but a callable that is none of the kinds above cannot be read."""
        cls = _safe_type(value)
        if not any(cls is t for t in (functools.partial, types.FunctionType, types.MethodType, *_BUILTIN)):
            raise NoCensus(f"a {qualified(cls)} object is called where a function is expected, and its code cannot be read")
        return self.value(value, depth)

    def code(self, code: types.CodeType, depth: int = 0) -> str:
        """A code object without what differs from host to host: file name and line numbers."""
        from .vae_decode_instructions import check_code

        check_code(code)
        digest = hashlib.sha256()
        for part in (code.co_name, code.co_argcount, code.co_posonlyargcount, code.co_kwonlyargcount,
                     code.co_flags, code.co_names, code.co_varnames, code.co_freevars, code.co_cellvars):
            digest.update(repr(part).encode() + b"\0")
        digest.update(code.co_code + b"\0" + getattr(code, "co_exceptiontable", b"") + b"\0")
        for constant in code.co_consts:
            digest.update(self.value(constant, depth + 1).encode() + b"\0")
        return digest.hexdigest()

    def function(self, fn: types.FunctionType, depth: int = 0) -> str:
        inner = unwrapped(fn)
        fn = inner if type(inner) is types.FunctionType else fn
        if not self.canonical_builtins(fn):
            raise NoCensus("the decoder uses non-standard builtins")
        self._reference(fn)
        known = self._functions.get(id(fn))
        if known is not None:
            return known[1]
        if id(fn) in self._open:  # a function that closes over itself
            return "again"
        self._open.add(id(fn))
        self._parents.append(id(fn))
        try:
            digest = hashlib.sha256(self.code(fn.__code__, depth).encode())
            b_keys = None if fn.__builtins__ is vars(builtins) else tuple(sorted(fn.__builtins__))
            meta = (fn.__name__, fn.__qualname__, fn.__module__, fn.__doc__, b_keys, fn.__defaults__, fn.__kwdefaults__)
            digest.update(self._capture(meta, depth + 1).encode() + b"\0")
            for name, cell in zip(fn.__code__.co_freevars, fn.__closure__ or (), strict=True):
                try:
                    held = cell.cell_contents
                except ValueError:
                    digest.update(b"empty\0")
                    continue
                if name == "__class__" and self._owner is not None and held is self._owner:
                    # The enclosing class is itself being hashed, including its methods.
                    digest.update(b"owner:" + qualified(held).encode() + b"\0")
                else:
                    digest.update(self._capture(held, depth + 1).encode() + b"\0")
            from .vae_decode_outside import runs_uncompiled
            for attr, val in sorted((k, v) for k, v in vars(fn).items() if k != "__dynamo_disable" or not runs_uncompiled(v, fn)):
                digest.update(f"attr:{attr}:".encode() + self._capture(val, depth + 1).encode() + b"\0")
        finally:
            self._parents.pop()
            self._open.discard(id(fn))
        from .vae_decode_state import captures

        captures(fn, entry=self.entry is fn, owner=self._owner)
        self._functions[id(fn)] = (fn, digest.hexdigest())
        return self._functions[id(fn)][1]

    def defined(self, name: str, value: Any) -> str | None:
        """What a class defines under ``name``, as text, or None for plain data."""
        if type(value) is staticmethod or type(value) is classmethod:
            return f"{type(value).__name__}:" + self.callable(value.__func__)
        if type(value) is property:
            return "property:" + ",".join("-" if part is None else self.callable(part) for part in (value.fget, value.fset, value.fdel))
        if type(value) is functools.cached_property:
            return "cached:" + self.callable(value.func)
        if issubclass(type(value), type):
            return "class:" + qualified(value)
        if (type(value) is types.WrapperDescriptorType and value.__name__ == name
                and value.__objclass__ is self._owner):
            check_bound_builtin(value, allow_descriptor=True)
            return f"builtin:{getattr(value, '__qualname__', value.__name__)}"
        if callable(value):
            return self.callable(value)
        return None

    def of_class(self, cls: type) -> str:
        self._reference(cls)
        known = self._classes.get(id(cls))
        if known is None:
            digest = hashlib.sha256()
            namespace = vars(type)["__dict__"].__get__(cls)
            if len(namespace) > 4096 or len(self._classes) >= 4096 or any(type(k) is not str for k in namespace):
                raise NoCensus("too many class definitions to compare")
            previous, self._owner = self._owner, cls
            self._parents.append(id(cls))
            try:
                for name, value in sorted(item for item in namespace.items() if item[0] != "__annotations_cache__"):
                    text = self.code(value.__code__) if name == "__annotate_func__" and type(value) is types.FunctionType else self.defined(name, value)
                    if name not in _METADATA and any(type(value) is scalar for scalar in _PLAIN):
                        text = self._capture(value)
                    if text is not None:
                        digest.update(f"{name}={text}\0".encode())
            finally:
                self._parents.pop()
                self._owner = previous
            key = qualified(cls)
            proof = digest.hexdigest()
            if self._contributions.setdefault(key, proof) != proof:
                raise NoCensus(f"the decoder reads conflicting definitions of {key}")
            known = self._classes[id(cls)] = (cls, proof)
        return known[1]
