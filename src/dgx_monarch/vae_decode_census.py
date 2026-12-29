"""Code census for Worker-assisted VAE decode (DESIGN.md section 5.6).

Driver and Worker compare decoder code, class settings, MRO, helper bindings,
instance callables, and bounded nonpersistent buffers; shadowing, hooks,
patcher patches, and weight transforms refuse. Outer VAE contributes code and
base order only. Leaf module: stdlib and sibling ``vae_decode_*`` leaves only.
"""
from __future__ import annotations

import _thread
import functools
import hashlib
import inspect
import sys
import threading
import types
import weakref
from collections.abc import Callable, Iterator
from typing import Any

from .vae_decode_capacity import check_capacity, consumer
from .vae_decode_classes import _class_binding, _record_class, _record_order
from .vae_decode_code import _BUILTIN, _PLAIN, NoCensus, _outside, _Reader, qualified, unwrapped
from .vae_decode_compare import PYTHON, digest
from .vae_decode_compare import causes as causes
from .vae_decode_compare import differences as differences
from .vae_decode_compare import interpreters as interpreters
from .vae_decode_declarations import enum_descriptor_digest, safe_enum_class, safe_enum_state
from .vae_decode_graph import Graph, Settings, empty_store, record_external
from .vae_decode_history import check_declarations, check_history
from .vae_decode_instance import STORES, as_constructed, attributes, memo_owner
from .vae_decode_instance import held as held
from .vae_decode_loader import LOADER_STATE
from .vae_decode_outside import cached, check_comfys_own, check_library, check_overrides, home, naming_methods, refuse
from .vae_decode_placement import is_asynccontextmanager
from .vae_decode_process import process_state
from .vae_decode_reads import bound, global_reads, is_type, stock_consumer, top
from .vae_decode_state import _EXTERNAL_PACKAGES as _EXTERNAL
from .vae_decode_state import check_decoder_state, global_writes, is_real_external_module, table_use, unresolved_module

# vae_decode_env compares this name and rebinds it on the Worker.
LEFT_TO_ENVIRONMENT = ("optimized_attention",)
_HELD = (types.FunctionType, types.MethodType, functools.partial)
_HERE = ("a Worker's copy of this VAE would not run the same code, so every unit is decoded here "
         "with this driver's code")


def _defines(order: tuple[type, ...], name: str) -> type | None:
    """The first class defining a function or method at this name, if any.

    A loader can store placement flags and empty transform lists on the
    instance in front of class data. Active transforms are checked separately.
    """
    for owner in order:
        namespace = vars(type)["__dict__"].__get__(owner)
        if name in namespace:
            if any(b is types.FunctionType or b is staticmethod or b is classmethod
                   for b in vars(type)["__mro__"].__get__(type(namespace[name]))):
                return owner
            return None
    return None


def _forward_hooks(holder: Any) -> Iterator[str]:
    """Refuse nonempty or unverifiable forward hook maps."""
    for name, value in attributes(holder).items():
        field = name.removeprefix("_global") if type(holder) is types.ModuleType else name
        if field.startswith(("_forward_hooks", "_forward_pre_hooks")) and not empty_store(field, value):
            yield name


def _code_text(
    reader: _Reader, out: dict[str, str], value: Any, scope: frozenset[str], caller: Any = None, direct: bool = False,
) -> str | None:
    """Text for the code a name is bound to, or None for anything that is not code."""
    if issubclass(type(value), type):
        return _class_binding(reader, out, value, scope, caller, direct)
    value = unwrapped(value)
    if type(value) is types.FunctionType:
        return "function:" + reader.function(value)
    if is_type(value, (functools.partial, types.MethodType, *_BUILTIN)):
        return reader.value(value)
    if type(value) is getattr(functools, "_lru_cache_wrapper", None):
        return f"wrapper {qualified(type(value))}:" + reader.function(cached(value))
    return None


def attention_code(fn: Any, own: frozenset[str] = frozenset()) -> str:
    """A digest of an attention function of ComfyUI, this package or the packages ``own``, or ``NoCensus``.

    A function of any other package is refused, as it is in the decoder: it
    can read a setting this check does not see.
    """
    if type(fn) is not types.FunctionType:
        raise NoCensus(f"the decoder's attention is a {qualified(type(fn))}, whose code cannot be read")
    reader, scope = _Reader(), own | {"comfy", top(__name__)}
    reader.following, reader.entry = True, fn
    try:
        entries = {"attention": reader.function(fn)}
        refuse([f for f in reader.pending if is_real_external_module(f.__globals__)[0] not in scope])
        _follow(reader, entries, scope, frozenset())
        inactive = check_declarations(reader)
        check_decoder_state(reader.followed_fns, reader.table_reads, inactive, _bookkeeping,
                            reader.external_fns, reader.external_reads, reader._classes,
                            scope=scope, attention_only=True)
        check_library(reader.orders.values(), reader.followed_fns, reader.library_fns)
        return digest(entries)
    except NoCensus:
        raise
    except Exception as exc:
        raise NoCensus(f"the decoder's attention code could not be read ({type(exc).__name__}: {exc})") from exc


def attention_digest(fn: Any, own: frozenset[str] = frozenset()) -> str | None:
    """``attention_code``, or None for a function no two processes can be held to."""
    try:
        return attention_code(fn, own)
    except NoCensus:
        return None


def _table(value: Any, reader: _Reader, out: dict[str, str], scope: frozenset[str],
           budget: list[int], depth: int = 0, caller: types.FunctionType | None = None) -> str:
    """Keep key, value and container type together. Refuse cycles and excessive nesting."""
    budget[0] -= 1
    if budget[0] < 0:
        raise NoCensus("a decoder table has too many entries to compare")
    if depth > 8:
        raise NoCensus("a decoder table nests too deeply to compare")
    cls, plain_cls = type(value), type(type(value)) is type
    if plain_cls and cls in _PLAIN:
        return reader.value(value)

    def entry(item: Any) -> str:
        return _table(item, reader, out, scope, budget, depth + 1, caller)

    if cls is dict:
        parts = [(entry(key), entry(item)) for key, item in value.items()]
        return "dict:" + repr(parts)
    if plain_cls and cls in (tuple, list, set, frozenset):
        items = [entry(item) for item in value]
        if cls in (set, frozenset):
            items.sort()
        return cls.__name__ + ":" + repr(items)
    text = _code_text(reader, out, value, scope, caller)
    if text is not None:
        return text
    if cls is getattr(sys.modules.get("torch"), "dtype", None):
        return str(value)
    if cls is getattr(sys.modules.get("torch.nn.attention"), "SDPBackend", None):
        return f"{qualified(cls)}.{value.name}"  # a compiled enum
    if (es := safe_enum_state(value, cls)) is not None and (ec := safe_enum_class(cls)) is not None:
        from .vae_decode_graph import _ext_digest

        if caller is not None:
            reader.external_reads.append((caller, (), "", cls, {}))

        def _eitem(it: Any) -> str:
            txt = entry(it)
            return txt if is_type(it, _PLAIN) else f"{txt}|{_ext_digest(reader, it, set(), [4096])}"

        eparts = [(m[0], reader.value(m[1]), [(k, _eitem(v)) for k, v in m[2].items()]) for m in (es, *ec)]
        cparts = [(k, enum_descriptor_digest(v, _eitem)) for k, v in es[3]]
        return f"{qualified(cls)}.{es[0]}:{hashlib.sha256(repr((eparts, cparts)).encode()).hexdigest()}"
    raise NoCensus(f"a decoder value of type {qualified(cls)} cannot be compared")


def _tensor_methods(fn: types.FunctionType, reader: _Reader, out: dict[str, str]) -> None:
    """Method calls on a local tensor do not name torch as a global."""
    tensor = getattr(sys.modules.get("torch"), "Tensor", None)
    if tensor is None:
        return
    for name in fn.__code__.co_names:
        key = f"method torch.Tensor.{name}"
        if key in out:
            continue
        for owner in tensor.__mro__:
            if name in vars(owner):
                method = vars(owner)[name]
                if is_type(method, (types.FunctionType, *_BUILTIN)):
                    out[key] = reader.value(method)
                break


# Only the named functions use these as process bookkeeping. The same
# attributes read from another function still participate in the comparison.
_BOOKKEEPING = {
    # These locate cgroup limits. The limits and available memory can differ by host.
    ("comfy.system_memory", "_own_cgroup_dirs"): {"PROC_SELF_CGROUP", "CGROUP_V1_MEMORY_ROOT", "CGROUP_V2_ROOT"},
    ("comfy.system_memory", "_cgroup_directories"): {"_cgroup_dirs", "CGROUP_V1_MEMORY_ROOT", "CGROUP_V2_ROOT"},
    # The lock guards a cancellation flag. The flag itself is still compared.
    ("comfy.model_management", "throw_exception_if_processing_interrupted"): {"interrupt_processing_mutex"},
    ("comfy.model_management", "processing_interrupted"): {"interrupt_processing_mutex"},
    ("comfy.model_management", "interrupt_current_processing"): {"interrupt_processing_mutex"},
    # Each process tracks its own residents for pin eviction and buffer release.
    ("comfy.model_management", "models_for_pin_eviction"): {"current_loaded_models"},
    ("comfy.model_management", "reset_cast_buffers"): {"current_loaded_models"},
}


# On a CUDA host ComfyUI's attention function hands these to torch's sdpa_kernel, which only goes through them: the
# attention kernels in the order to try them, and other orders for some GPUs under Windows. Their content is compared.
_READ_ONLY = {("comfy.ops", "SDPA_BACKEND_PRIORITY"), ("comfy.ops", "SDPA_PRIORITY_OVERRIDES")}


def _bookkeeping(fn: types.FunctionType, module: str, name: str, value: Any) -> bool:
    if name not in _BOOKKEEPING.get((module, fn.__code__.co_qualname), ()):
        return False
    if not stock_consumer(fn, module, name, value):
        return False
    if name == "interrupt_processing_mutex":
        return type(value) is _thread.RLock
    if name == "current_loaded_models":
        return type(value) is list
    if name == "_cgroup_dirs":
        return value is None or (type(value) is list and all(type(path) is str for path in value))
    return type(value) is str


def _follow(reader: _Reader, out: dict[str, str], scope: frozenset[str], owners: frozenset[str]) -> None:
    """Read what each queued function reads by name, as far as ``scope`` goes, queueing what it reaches."""
    followed: dict[int, Any] = {}  # each function held, so no id is reused while this runs
    seen: dict[str, tuple[str, str]] = {}
    while reader.pending or reader.defaults:
        if reader.defaults:
            _class_binding(reader, out, reader.defaults.pop(), scope)
            continue
        fn = reader.pending.pop()
        if id(fn) in followed:
            continue
        if len(followed) >= 4096:
            raise NoCensus("the decoder calls too many functions to compare")
        followed[id(fn)] = fn
        namespace = fn.__globals__
        package, skip_external = is_real_external_module(namespace)
        # Torch modules delegate from forward to torch.nn.functional. Read
        # this direct binding too, without traversing the entire framework.
        if package not in scope and not (package == "torch" and fn.__name__ == "forward"):
            if is_asynccontextmanager(fn):
                raise NoCensus("the decoder uses an async context manager")
            if skip_external:
                reader.library_fns.append(fn)
                continue
            reader.external_fns.append(fn)
            continue
        if fn.__name__ == "reset_parameters":
            continue  # runs only while a layer is built, and the weights are compared by value
        if package == "comfy":
            check_comfys_own(fn)
        _tensor_methods(fn, reader, out)
        if reader.entry is not None:
            for key in global_writes(fn):
                if not _bookkeeping(fn, namespace.get("__name__", ""), key, namespace.get(key)):
                    raise NoCensus("the attention operation may rebind a global")
        reader.followed_fns.append(fn)
        for read in sorted(global_reads(fn.__code__), key=repr):
            found = bound(namespace, read, scope | _EXTERNAL | {"comfy"})
            if found is None:
                unresolved_module(namespace, read)
                record_external(reader, fn, read, out, seen)
                continue
            module, name, value, source = found
            if (module == namespace.get("__name__") and len(read) == 1
                    and _bookkeeping(fn, module, name, value)) or process_state(fn, module, name, value, source):
                continue
            if name in LEFT_TO_ENVIRONMENT and module in owners:
                # Adoption changes only the currently published module.
                current = sys.modules.get(module)
                if type(current) is not types.ModuleType or vars(current) is not source or not callable(value):
                    raise NoCensus(f"the decoder reads an unverified attention binding in {module}")
                continue
            where = f"{module}.{name}"
            if is_type(value, _PLAIN):
                if top(module) not in scope:
                    continue
                kind, text = "data", reader.value(value)
                if type(value) is str or type(value) is bytes:
                    text = hashlib.sha256(text.encode()).hexdigest()
            elif is_type(value, (dict, list, tuple, set, frozenset)):
                table = _table(value, reader, out, scope, [4096], caller=fn)
                if (module, name) in _READ_ONLY:
                    pass
                elif reader.entry is not None:
                    table_use(fn, read, value)
                else:
                    reader.table_reads.append((fn, read, value))
                kind, text = "table", hashlib.sha256(table.encode()).hexdigest()
            else:
                consumer(reader, fn, value, name)
                binding = _code_text(reader, out, value, scope, fn, len(read) == 1)
                if binding is not None:
                    kind, text = "global", binding
                else:
                    if top(module) not in scope:
                        continue
                    kind, text = "data", _table(value, reader, out, scope, [4096], caller=fn)
            # Separate load contexts may retain different globals under the same
            # qualified name. Never overwrite one context's evidence with another.
            if seen.setdefault(where, (kind, text)) != (kind, text):
                raise NoCensus(f"the decoder reads conflicting bindings for {where}")
            out[f"{kind} {where}"] = text
    check_capacity(reader)


def census(vae: Any, *, ignore_h3_shadow: Any = None) -> dict[str, str]:
    """``{entry: digest}`` for the code ``vae`` decodes with, or ``NoCensus`` with the reason.

    Both sides compare entries: ``class <name>`` for each class's own
    functions, ``bases <name>`` for what a class inherits from and
    ``settings <name>`` for its plain values, ``method <name>`` for a method
    reached another way than through its class, ``held <where>.<name>`` for
    each function an object holds as an attribute of its own,
    ``global <module>.<name>`` for the code a name the decoder's code reads is
    bound to, ``table <module>.<name>`` for a list, tuple, set or dict read
    so, whatever it holds, ``data <module>.<name>`` for another value read in a
    decoder or helper module in the package, ``ext <module>.<name>`` for a name
    of that module bound to something outside it, ``nonpersistent buffers`` for the buffers a file
    does not hold, and ``tree`` for which class sits where. A name says where
    two sides differ; no entry carries code. ``python`` is a label for a
    decline's reason and is not compared.
    """
    try:
        return _census(vae, ignore_h3_shadow=ignore_h3_shadow)
    except NoCensus:
        raise
    except Exception as exc:
        raise NoCensus(f"the VAE's code could not be read ({type(exc).__name__}: {exc})") from exc


def pending_transforms(vae: Any) -> bool:
    """A pending cast wrapper changes the math without changing any stored weight."""
    patcher = attributes(vae).get("patcher")
    pending = inspect.getattr_static(patcher, "weight_wrapper_patches", {})
    return type(pending) is not dict or len(pending) != 0


def _check_transforms(module: Any, where: str, attributes: dict[str, Any]) -> None:
    """Stock loads leave empty lists. Low-memory loads install callables only for actual patches."""
    # PyTorch exposes registered children via __getattr__. Static lookup alone
    # misses a callable module or a ModuleList stored under a transform name.
    for name in ("weight_function", "bias_function"):
        value = inspect.getattr_static(module, name, attributes.get(name, ()))
        if (type(value) is not list and type(value) is not tuple) or len(value) != 0:
            raise NoCensus(f"{where}.{name} may transform a weight during the decode")
    for name in ("weight_lowvram_function", "bias_lowvram_function"):
        if inspect.getattr_static(module, name, attributes.get(name)) is not None:
            raise NoCensus(f"{where}.{name} may transform a weight during the decode")


def _census(vae: Any, *, ignore_h3_shadow: Any = None) -> dict[str, str]:
    reader, out, omitted = _Reader(vae), dict[str, str](), set[str]()
    root = attributes(vae)
    graph, settings = Graph(root.get("first_stage_model")), Settings(reader)
    check_overrides(attributes(module).get("_parameters", {}) for _, module in graph.nodes)
    tree = graph.digest
    patches = inspect.getattr_static(root.get("patcher"), "object_patches", None)
    if patches is not None and (type(patches) is not dict or any(type(k) is not str for k in patches)):
        raise NoCensus("the VAE's patcher has unreadable object patches")
    if patches:
        raise NoCensus(f"a node patched {', '.join(sorted(map(str, patches)))} on this VAE's patcher")
    if pending_transforms(vae):
        raise NoCensus("the VAE's patcher may transform weights while loading a layer")
    torch_module = sys.modules.get("torch.nn.modules.module")
    for name in _forward_hooks(torch_module) if torch_module is not None else ():
        raise NoCensus(f"a forward hook is set for every torch module in this process ({name})")
    owners, held_vals = set(), []
    for path, obj in [("", vae), *graph.nodes]:
        where = "the VAE object" if obj is vae else "first_stage_model" + ("." + path if path else "")
        cls = type(obj)
        # Follow the decoder's reads. The outer VAE contributes code and base order only.
        reader.following = obj is not vae
        order = _record_order(reader, out, cls)
        own, fields = as_constructed(obj, attributes(obj)), held(obj)
        if reader.following:
            _check_transforms(obj, where, fields)
            owners.add(vars(type)["__module__"].__get__(cls))
        tree.update(ascii((where, qualified(cls))).encode() + b"\0")
        for owner in order:
            if not _outside(owner):
                _record_class(reader, out, owner, settings=obj is not vae)
            elif "forward" in vars(owner):
                out.setdefault(f"method {qualified(owner)}.forward", reader.value(vars(owner)["forward"]))
        for name in _forward_hooks(obj):
            raise NoCensus(f"a forward hook is set on {where} ({name})")
        for name, value in sorted(fields.items()):
            if name in LEFT_TO_ENVIRONMENT:
                continue
            if (ignore_h3_shadow is not None and where == "first_stage_model"
                    and name == "decode_temporal" and value is ignore_h3_shadow):
                continue
            behind = _defines(order, name)
            if behind is not None:
                raise NoCensus(f"{where} holds a {name} of its own in front of {qualified(behind)}.{name}")
            if name not in own or name in STORES or name == "_non_persistent_buffers_set":
                continue
            if any(type(value) is kind for kind in _HELD):
                out[f"held {where}.{name}"] = reader.value(value)
                held_vals.append(value)
            elif reader.following and empty_store(name, value):
                settings.watch_store(name, value)
            elif reader.following:
                if where == "first_stage_model" and name == "device":
                    torch_mod = sys.modules.get("torch")
                    if type(torch_mod) is types.ModuleType and type(value) is vars(torch_mod).get("device"):
                        omitted.add(name)
                        continue
                if name in LOADER_STATE:
                    omitted.add(name)
                    continue
                if name.endswith("_comfy_model_dtype"):
                    base = name.removesuffix("_comfy_model_dtype")
                    torch_mod = sys.modules.get("torch")
                    if (type(torch_mod) is not types.ModuleType
                            or (value is not None and type(value) is not vars(torch_mod).get("dtype"))
                            or (base not in own.get("_parameters", ()) and base not in own.get("_buffers", ()))):
                        raise NoCensus(f"{where}.{name}: the decoder holds an unsupported model dtype setting")
                    omitted.add(name)
                    continue
                try:
                    text = settings.field(name, value)
                except NoCensus as exc:
                    raise NoCensus(f"{where}.{name}: {exc}") from exc
                tree.update(ascii((where, name, text)).encode() + b"\0")
    reader.following = True
    scope = home(module for _, module in graph.nodes)
    _follow(reader, out, scope, frozenset(owners))
    reader.check_placement(omitted, vae, graph)
    with naming_methods(reader.orders.values()):
        inactive = check_history(graph, settings)
        check_decoder_state(reader.followed_fns, reader.table_reads, inactive, _bookkeeping,
                            reader.external_fns, reader.external_reads, reader._classes,
                            scope=scope, held_vals=held_vals, settings=settings)
    check_library(reader.orders.values(), reader.followed_fns, reader.library_fns)
    out["tree"] = tree.hexdigest()
    if graph.transient:
        from .vae_decode_buffers import proof

        out["nonpersistent buffers"] = proof(graph.transient)
    # A Worker on another minor version declines before it compares an entry (vae_decode_pythons.py).
    out[PYTHON] = ".".join(str(part) for part in sys.version_info[:3])
    return out


# A driver VAE's decoder model, weakly: the reason its split is off (a Worker answered with other
# code), and whether the reason has been said. Process lifetime of the model; set under _LOCK.
_LOCK = threading.Lock()
_DIFFERS: weakref.WeakKeyDictionary[Any, tuple[str, str]] = weakref.WeakKeyDictionary()
_SAID: weakref.WeakKeyDictionary[Any, set[str]] = weakref.WeakKeyDictionary()


def remember_difference(vae: Any, sent: str, reason: str) -> None:
    """A Worker's code differs from the census ``sent``: keep this VAE on the driver while that census holds."""
    fsm = memo_owner(vae)
    try:
        with _LOCK:
            _DIFFERS.setdefault(fsm, (sent, reason))
    except TypeError:  # an object that takes no weak reference: nothing is kept
        pass


def for_driver(vae: Any, say: Callable[[str], None]) -> tuple[dict[str, str] | None, str]:
    """``(census, "")`` for a split, or ``(None, why the decode stays on the driver)``.

    ``say`` gets the reason the first time this VAE meets it, so a decode that
    stays here for its code is told once and not at every decode.
    """
    fsm = memo_owner(vae)
    from .vae_decode_attention import check_attention

    try:
        entries: dict[str, str] | None = census(vae)
        check_attention(attributes(vae).get("first_stage_model"))
        reason = ""
    except NoCensus as exc:
        entries, reason = None, f"{exc}; {_HERE}"
    if entries is not None:
        try:
            with _LOCK:
                kept = _DIFFERS.get(fsm)
                if kept is not None and kept[0] != digest(entries):
                    del _DIFFERS[fsm]  # the driver's code changed since: ask the Workers again
                    kept = None
        except TypeError:
            kept = None
        if kept is None:
            return entries, ""
        reason = f"{kept[1]}; {_HERE}"
    try:
        with _LOCK:
            said = _SAID.setdefault(fsm, set())
            first = reason not in said
            said.add(reason)
    except TypeError:
        first = True
    if first:
        say(reason)
    return None, reason
