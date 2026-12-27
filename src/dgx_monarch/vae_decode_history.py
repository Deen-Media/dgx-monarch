"""Read-only uses of the instance settings compared by the decode census."""

from __future__ import annotations

import _thread
import builtins
import dis
import functools
import sys
import threading
import types
from bisect import bisect_right
from collections import Counter
from collections.abc import Mapping, Sequence
from typing import Any, cast

from .vae_decode_classes import _top_fast_local
from .vae_decode_code import _BUILTIN, _METADATA, _PLAIN, NoCensus, _outside, _Reader, canonical, qualified
from .vae_decode_declarations import enum_descriptor_items, safe_enum_class, safe_enum_state
from .vae_decode_graph import Graph, Settings, active_constructors
from .vae_decode_instance import attributes
from .vae_decode_instructions import instructions_of
from .vae_decode_outside import cached, naming, refuse
from .vae_decode_reads import _nested, bound, global_reads, is_type, reviewed_use, top
from .vae_decode_state import _arguments, _selection, captures, global_writes, is_real_external_module, table_use
from .vae_decode_wrappers import unsafe_init_ref, writes_local

_LTX, _CACHE = "comfy.ldm.lightricks.vae.", "temporal_cache_state"
_VIDEO, _CONV, _NA = _LTX + "causal_video_autoencoder", _LTX + "causal_conv3d", _LTX + "na_diffusion_decoder"
_BLOCKS = frozenset({_CONV + ".CausalConv3d", _VIDEO + ".ResnetBlock3D", _VIDEO + ".DepthToSpaceUpsample", _VIDEO + ".SpaceToDepthDownsample"})
_ROOTS = frozenset({_VIDEO + ".VideoVAE", _NA + ".CausalDiffusionVAE"})
_CACHE_CALLS = {c + ".forward" for c in _BLOCKS} | {_VIDEO + ".mark_conv3d_ended", _VIDEO + ".Encoder.forward", _VIDEO + ".Decoder.forward"}


def _reviewed_method(cls: type, name: str) -> bool:
    fn = vars(type)["__dict__"].__get__(cls).get(name)
    module = vars(type)["__module__"].__get__(cls)
    return (type(fn) is types.FunctionType and type(module) is str
            and module + "." + fn.__code__.co_qualname == qualified(cls) + "." + name
            and reviewed_use(fn, module))


def _cache_owners(graph: Graph, settings: Settings) -> None:
    """Only an empty private map beneath a matching cleanup boundary is transient."""
    root = graph.nodes[0][1]
    cls = type(root)
    if not canonical(cls, _ROOTS) or not _reviewed_method(cls, "decode"):
        raise NoCensus("the decoder has no verified temporal cache boundary")
    top = attributes(root)["_modules"]
    names = ("encoder", "decoder") if qualified(cls) == _VIDEO + ".VideoVAE" else ("encoder",)
    for name in names:
        boundary = type(top.get(name))
        if (not canonical(boundary, frozenset({_VIDEO + "." + name.capitalize()}))
                or not _reviewed_method(boundary, "forward")):
            raise NoCensus("the decoder cannot prove temporal cache cleanup")
    seen: set[int] = set()
    for path, block in graph.nodes:
        state = attributes(block)
        if _CACHE not in state:
            continue
        cache = state[_CACHE]
        if (type(cache) is not dict or cache or id(cache) in settings.shared
                or path.partition(".")[0] not in names or not canonical(type(block), _BLOCKS)
                or (id(type(block)) not in seen and not _reviewed_method(type(block), "forward"))):
            raise NoCensus("the decoder has an active, shared or unverified temporal cache")
        seen.add(id(type(block)))


def _cache_use(fn: types.FunctionType) -> bool:
    module = fn.__globals__.get("__name__")
    return (type(module) is str and module + "." + fn.__code__.co_qualname in _CACHE_CALLS
            and fn.__globals__.get("threading") is threading and threading.get_ident is _thread.get_ident
            and reviewed_use(fn, module))


# Only class definitions, never dispatch targets. The two load methods
# delegate to the static helper. The reset methods set an empty bias.
_INITIALIZERS = {
    "disable_weight_init._lazy_load_from_state_dict", "disable_weight_init.Embedding.reset_parameters",
    "disable_weight_init.RMSNorm.reset_parameters", "disable_weight_init.Embedding._load_from_state_dict",
    "disable_weight_init.Linear._load_from_state_dict",
}
_INIT_NAMES = frozenset({"_load_from_state_dict", "reset_parameters", "_lazy_load_from_state_dict"})


def _lookup_strings(fn: types.FunctionType, code: types.CodeType) -> set[str]:
    result = {item for item in code.co_consts if type(item) is str}
    result.update(item for item in _arguments(fn).values() if type(item) is str)
    if type(fn.__globals__) is dict:
        result.update(item for name in code.co_names if type(item := fn.__globals__.get(name)) is str)
    return result


def check_declarations(reader: _Reader) -> set[types.FunctionType]:
    """Inspect class callbacks and return the verified inactive initializers."""
    definitions = set()
    constructors: dict[types.FunctionType, int] = {}
    for owner, _ in reader._classes.values():
        members = vars(type)["__dict__"].__get__(owner)
        for value in members.values():
            if type(value) is classmethod and type(value.__func__) is types.FunctionType:
                _entry_reads(value.__func__, set())
        for name in (*_INIT_NAMES, "__init__"):
            member = members.get(name)
            if name == "__init__":
                if (type(member) is staticmethod or type(member) is classmethod) and type(member.__func__) is types.FunctionType:
                    _entry_reads(member.__func__, set())
                elif type(member) is types.FunctionType and member.__code__.co_name == "__init__":
                    constructors[member] = id(owner)
                continue
            if type(member) is staticmethod:
                member = member.__func__
            if type(member) is types.FunctionType and member.__code__.co_qualname in _INITIALIZERS:
                definitions.add(member)

    inactive = set()
    for fn, count in Counter(reader.references).items():
        if fn in constructors:
            if count != 1:
                raise NoCensus("a decoder constructor also appears as a callback")
            inactive.add(fn)
        if fn.__code__.co_qualname in _INITIALIZERS:
            if fn not in definitions or count != 1 or not reviewed_use(fn, "comfy.ops"):
                raise NoCensus("the decoder references an unverified parameter initializer")
            inactive.add(fn)
            continue
        for code in _nested(fn.__code__):
            if code is fn.__code__ and fn in constructors:
                if unsafe_init_ref(fn, code, _lookup_strings):
                    raise NoCensus("the decoder may call a parameter initializer during a unit")
                continue
            if (_INIT_NAMES.intersection(code.co_names) or unsafe_init_ref(fn, code, _lookup_strings)
                    or any(type(v) is str and v in _INIT_NAMES for v in code.co_consts)
                    or ("getattr" in code.co_names and _INIT_NAMES.intersection(_lookup_strings(fn, code)))):
                raise NoCensus("the decoder may call a parameter initializer during a unit")
    return inactive


def _entry_reads(fn: types.FunctionType, buffers: set[str]) -> None:
    """Catch direct state changes even when the target has no instance field yet.

    These early diagnostics also apply to a structural comparison on its own.
    They cannot establish that an arbitrary implementation is safe to split.
    """
    for code in _nested(fn.__code__):
        if {"vars", "__dict__"}.intersection(code.co_names):
            raise NoCensus("a decoder operation accesses mutable attribute storage")
        ops = list(instructions_of(code))
        for index, op in enumerate(ops):
            if op.opname in ("STORE_ATTR", "DELETE_ATTR"):
                raise NoCensus("a decoder operation may change attributes between units")
            if op.opname not in ("LOAD_ATTR", "LOAD_METHOD") or op.argval not in buffers:
                continue
            # The entry can read a scalar buffer or use it as the right operand
            # of plain arithmetic. Passing the reference on is not a proven read.
            use = ops[index + 1]
            if use.opname in ("LOAD_ATTR", "LOAD_METHOD") and use.argval == "item":
                continue
            if use.opname == "BINARY_OP" and use.argrepr in ("+", "-", "*", "/"):
                continue
            raise NoCensus("a decoder entry has an unverified buffer use")


_DELETE = builtins.delattr


def _deletions(fn: types.FunctionType, code: types.CodeType, tracked: set[str]) -> None:
    """Prove the deleted names without attributing other constants to this call."""
    namespace = fn.__globals__
    if (any(value is _DELETE for value in _arguments(fn).values())
            or any(dict.get(namespace, name) is _DELETE for name in code.co_names)
            or "delattr" in code.co_varnames or "delattr" in code.co_freevars
            or "delattr" in code.co_cellvars
            or (("getattr" in code.co_names or "__dict__" in code.co_names)
                and "delattr" in _lookup_strings(fn, code))):
        raise NoCensus("the decoder may use an alias for attribute deletion")
    if "delattr" not in code.co_names:
        return
    if (type(namespace) is not dict or "delattr" in namespace
            or fn.__builtins__ is not vars(builtins) or builtins.delattr is not _DELETE
            or type(_DELETE) is not types.BuiltinFunctionType or _DELETE.__self__ is not builtins
            or _DELETE.__name__ != "delattr"):
        raise NoCensus("the decoder has an unverified attribute deletion operation")

    # Accept only LOAD_GLOBAL (with NULL), one local receiver, a literal
    # key and the positional two-argument call. CPython 3.11 also emits
    # PRECALL. Entry at the first instruction is safe, for example after a
    # loop. Entry after it could instead supply a different value or key.
    ops = list(instructions_of(code))
    handlers = getattr(dis.Bytecode(code), "exception_entries", None)
    if handlers is None:
        raise NoCensus("the decoder's exception targets cannot be read")
    targets = set(dis.findlabels(cast(Any, code.co_code)))
    targets.update(entry.target for entry in handlers)
    entries = sorted(targets)
    found = False
    for i, op in enumerate(ops):
        if type(op.argval) is not str or op.argval != "delattr" or op.opname == "LOAD_CONST":
            continue
        if op.opname != "LOAD_GLOBAL" or op.arg is None or not (op.arg & 1) or i + 3 >= len(ops):
            raise NoCensus("the decoder has an indirect attribute deletion")
        receiver, key, call = ops[i + 1:i + 4]
        if call.opname == "PRECALL" and call.arg == 2 and i + 4 < len(ops):
            call = ops[i + 4]
        next_target = bisect_right(entries, op.offset)
        if (receiver.opname not in ("LOAD_FAST", "LOAD_FAST_BORROW")
                or key.opname != "LOAD_CONST" or type(key.argval) is not str
                or call.opname != "CALL" or call.arg != 2
                or (next_target < len(entries) and entries[next_target] <= call.offset)):
            raise NoCensus("the decoder has an ambiguous attribute deletion")
        if key.argval in tracked:
            raise NoCensus(f"the decoder may delete its {key.argval} setting between units")
        found = True
    if not found:
        raise NoCensus("the decoder has no direct attribute deletion")


def _check_settings_uses(
    fns: Any, inactive: set[types.FunctionType], settings: Settings, tracked: set[str],
) -> None:
    remaining = 65536
    for fn in fns:
        is_active_init = fn in settings.active_inits
        for code in _nested(fn.__code__):
            if code is fn.__code__ and fn in inactive:
                continue
            _deletions(fn, code, tracked)
            names = settings.names.intersection(code.co_names)
            if any(key in code.co_names for key in ("getattr", "setattr", "vars", "__dict__")):
                writes = "setattr" in code.co_names
                watched = settings.names if writes else settings.containers.keys()
                if _lookup_strings(fn, code).intersection(watched):
                    raise NoCensus("the decoder inspects instance settings dynamically")
            ops = list(instructions_of(code))
            if any(op.opname.startswith("MATCH_") for op in ops):
                raise NoCensus("the decoder inspects instance settings via pattern matching")
            if not names:
                continue
            self_ok = (is_active_init and code is fn.__code__ and code.co_argcount >= 1
                       and code.co_varnames[0] not in code.co_cellvars
                       and not any(writes_local(ins, code.co_varnames[0]) for ins in ops))
            for index, op in enumerate(ops):
                if op.opname not in ("LOAD_ATTR", "LOAD_METHOD", "STORE_ATTR", "DELETE_ATTR"):
                    continue
                name = op.argval
                if name not in names:
                    continue
                if op.opname == "STORE_ATTR" and self_ok and index >= 1 and _top_fast_local(ops[index - 1]) == code.co_varnames[0]:
                    continue
                if op.opname in ("STORE_ATTR", "DELETE_ATTR"):
                    raise NoCensus(f"the decoder may update its {name} setting between units")
                if name == _CACHE and _cache_use(fn):
                    continue
                for value in settings.containers.get(name, {}).values():
                    remaining -= 1
                    if remaining < 0:
                        raise NoCensus("too many instance setting reads to verify")
                    _selection(value, ops, index + 1, alternatives=True)


def check_history(graph: Graph, settings: Settings) -> set[types.FunctionType]:
    """Inspect each use across owners, including helpers and nested functions."""
    if _CACHE in settings.names:
        _cache_owners(graph, settings)
    inactive = check_declarations(settings.reader)
    settings.buffers, settings.mod_callees = graph.buffers | graph.params, graph.mod_callees
    settings.active_inits, settings.dead_methods = active_constructors(graph, settings.reader, inactive)
    root = graph.nodes[0][1]
    state = attributes(root)
    tracked = settings.names.union(state["_modules"], state["_parameters"], state["_buffers"])
    settings.tracked = tracked
    for owner in vars(type)["__mro__"].__get__(type(root)):
        for name in ("decode", "_adaptive_decode"):
            entry = vars(type)["__dict__"].__get__(owner).get(name)
            if type(entry) is types.FunctionType:
                _entry_reads(entry, state["_non_persistent_buffers_set"])
    _check_settings_uses(dict.fromkeys(settings.reader.references), inactive - settings.active_inits, settings, tracked)
    return inactive


def _cm_inner(fn: types.FunctionType, ctx: tuple[Any, ...], budget: list[int], depth: int) -> types.FunctionType:
    from .vae_decode_placement import contextmanager_wrapped, is_asynccontextmanager
    if is_asynccontextmanager(fn):
        raise NoCensus("the decoder uses an async context manager")
    if (cm := contextmanager_wrapped(fn)) is None:
        return fn
    captures(fn, entry=False, owner=None)
    for k, x in vars(fn).items():
        _scan_external_value(x, ctx, budget, depth + 1) if k != "__wrapped__" else None
    return cm


def _scan_external_value(
    value: Any, ctx: tuple[list[types.FunctionType], dict[int, Any], dict[int, type], set[int], dict[int, tuple[types.FunctionType, int]]],
    budget: list[int], depth: int = 0, *, instance_only: bool = False,
) -> None:
    """Validate external values, captures, classes, and callables without altering census digests."""
    from .vae_decode_classes import is_canonical_outside, stateless_callable_ok
    from .vae_decode_code import _owner_state, check_bound_builtin, unwrapped
    from .vae_decode_state import partial, receiver

    pending, seen, seen_classes, direct, ext_ctors = ctx
    budget[0] -= 1
    if budget[0] < 0 or depth > 8:
        raise NoCensus("an external decoder reference nests too deep to verify")
    cls, plain_cls = type(value), type(type(value)) is type
    if plain_cls and cls in _PLAIN:
        return
    if cls is dict:
        for pair in value.items():
            _scan_external_value(pair[0], ctx, budget, depth + 1)
            _scan_external_value(pair[1], ctx, budget, depth + 1)
        return
    if plain_cls and cls in (list, tuple, set, frozenset):
        for item in value:
            _scan_external_value(item, ctx, budget, depth + 1)
        return
    if plain_cls and cls in _BUILTIN:
        check_bound_builtin(value)
        return
    if type(value) is functools.partial:
        partial(value)
        for item in (value.func, *value.args, *value.keywords.values(), *vars(value).values()):
            _scan_external_value(item, ctx, budget, depth + 1)
        return
    if type(value) is types.MethodType:
        if type(value.__func__) is not types.FunctionType:
            raise NoCensus("an external decoder method cannot be verified")
        inner, target = _cm_inner(value.__func__, ctx, budget, depth), value.__self__
        direct.add(id(inner))
        if issubclass(type(target), type):
            pending.append(inner) if id(inner) not in seen else None
            return _scan_external_value(target, ctx, budget, depth + 1)
        state = _owner_state(target)
        siblings = receiver(inner, state, type(target))
        _scan_external_value(state, ctx, budget, depth + 1)
        for sib in (_cm_inner(s, ctx, budget, depth) for s in siblings):
            direct.add(id(sib))
            pending.append(sib) if id(sib) not in seen else None
        return _scan_external_value(type(target), ctx, budget, depth + 1, instance_only=True)
    if type(value) is types.FunctionType:
        if type(u := unwrapped(value)) is types.FunctionType:
            inner = _cm_inner(u, ctx, budget, depth)
            direct.add(id(inner))
            pending.append(inner) if id(inner) not in seen else None
        else:
            _scan_external_value(u, ctx, budget, depth + 1)
        return
    if type(value) is getattr(functools, "_lru_cache_wrapper", None):
        inner = _cm_inner(cached(value), ctx, budget, depth)
        direct.add(id(inner))
        pending.append(inner) if id(inner) not in seen else None
        return
    if issubclass(type(value), type):
        if not instance_only:
            direct.add(id(value))
        if id(value) in seen_classes:
            return
        from .vae_decode_classes import _BASES, _LIBRARY_CLASSES

        if is_canonical_outside(value) or canonical(value, _LIBRARY_CLASSES) or canonical(value, _BASES):
            return
        if type(value) is not type:
            if (ec := safe_enum_class(value)) is None:
                raise NoCensus("an external decoder class uses a custom metaclass")
            seen_classes[id(value)] = value
            for entry in ec:
                for _k, v in (*entry[2].items(), *entry[3]):
                    for item in enum_descriptor_items(v):
                        _scan_external_value(item, ctx, budget, depth + 1)
            return
        seen_classes[id(value)] = value
        for owner in vars(type)["__mro__"].__get__(value):
            if is_canonical_outside(owner) or canonical(owner, _BASES) or canonical(owner, _LIBRARY_CLASSES):
                continue
            if type(owner) is not type:
                raise NoCensus("an external decoder class inherits from a custom metaclass")
            if _outside(owner) and not issubclass(owner, BaseException):
                raise NoCensus(f"an external decoder class inherits from an unverified class {qualified(owner)}")
            seen_classes.setdefault(id(owner), owner)
            for name, member in vars(type)["__dict__"].__get__(owner).items():
                if name in _METADATA:
                    continue
                if type(member) is types.FunctionType:
                    if type(u := unwrapped(member)) is types.FunctionType:
                        inner = _cm_inner(u, ctx, budget, depth)
                        ext_ctors.setdefault(id(inner), (inner, id(value))) if name == "__init__" and inner.__code__.co_name == "__init__" else None
                        pending.append(inner) if id(inner) not in seen else None
                    else:
                        _scan_external_value(u, ctx, budget, depth + 1)
                elif type(member) is staticmethod or type(member) is classmethod:
                    _scan_external_value(member.__func__, ctx, budget, depth + 1)
                elif type(member) is property:
                    for acc in (member.fget, member.fset, member.fdel):
                        _scan_external_value(acc, ctx, budget, depth + 1) if acc is not None else None
                elif type(member) is functools.cached_property:
                    _scan_external_value(member.func, ctx, budget, depth + 1)
                else:
                    _scan_external_value(member, ctx, budget, depth + 1)
        return
    if cls is getattr(sys.modules.get("torch"), "dtype", None):
        return
    if (es := safe_enum_state(value, cls)) is not None and safe_enum_class(cls) is not None:
        for _k, v in (*es[2].items(), *es[3]):
            for item in enum_descriptor_items(v):
                _scan_external_value(item, ctx, budget, depth + 1)
        _scan_external_value(cls, ctx, budget, depth + 1, instance_only=True)
        return
    if callable(value) and stateless_callable_ok(value, cls):
        _entry_reads(vars(type)["__dict__"].__get__(cls)["__call__"], set())
        _scan_external_value(cls, ctx, budget, depth + 1, instance_only=True)
        return
    raise NoCensus(f"an external decoder value of type {qualified(cls)} cannot be verified")


def _check_external_captures(fn: types.FunctionType, ctx: tuple[Any, ...]) -> None:
    """Validate defaults and closure cells of transitively discovered external functions."""
    captures(fn, entry=False, owner=None)
    budget = [4096]
    for item in (*(fn.__defaults__ or ()), *((fn.__kwdefaults__ or {}).values()), *vars(fn).values()):
        _scan_external_value(item, ctx, budget)
    for cell in fn.__closure__ or ():
        try:
            _scan_external_value(cell.cell_contents, ctx, budget)
        except ValueError as exc:
            raise NoCensus("an external decoder function has an empty closure cell") from exc


def check_external_and_class_state(
    followed: Sequence[types.FunctionType], inactive: set[types.FunctionType], bookkeeping: Any,
    external_fns: Sequence[types.FunctionType],
    external_reads: Sequence[tuple[types.FunctionType, tuple[Any, ...], str, Any, dict[str, Any]]],
    classes: Mapping[int, tuple[type, str]], *, scope: frozenset[str] = frozenset(),
    attention_only: bool = False, held_vals: Sequence[Any] = (), settings: Settings | None = None,
) -> None:
    """Verify outside-package helpers, cross-package reads, module uses, and class-held state safety."""
    from .vae_decode_capacity import check_async_and_dispatch
    from .vae_decode_classes import _STATE_LIBRARY_PACKAGES, check_class_state, is_real_state_library
    from .vae_decode_state import (
        _reviewed_stock_global_write,
        _reviewed_stock_table_read,
        check_module_uses,
        unresolved_module,
    )

    pending, seen, seen_classes = list[types.FunctionType](), dict[int, types.FunctionType](), dict[int, type]()
    direct, ext_ctors = set[int](), dict[int, tuple[types.FunctionType, int]]()
    ctx, outside = (pending, seen, seen_classes, direct, ext_ctors), list[types.FunctionType]()
    via = dict[int, types.FunctionType]()  # for a function of ComfyUI's, the outside one that led to it
    for fn in external_fns:
        inner = _cm_inner(fn, ctx, [4096], 0)
        direct.add(id(inner))
        pending.append(inner)
    for fn in followed:
        for item in _arguments(fn).values():
            _scan_external_value(item, ctx, [4096]) if type(item) in (types.MethodType, functools.partial) else None
    for fn, read, mod, value, source in external_reads:
        if not is_real_state_library(mod, source):
            if is_type(value, (dict, list, tuple, set, frozenset)) and not _reviewed_stock_table_read(fn, read):
                table_use(fn, read, value)
            _scan_external_value(value, ctx, [4096])
    while pending:
        fn = pending.pop()
        if id(fn) in seen:
            continue
        if len(seen) >= 4096:
            raise NoCensus("the decoder calls too many external functions to verify")
        seen[id(fn)], namespace = fn, fn.__globals__
        module = modname if type(modname := namespace.get("__name__")) is str else ""
        if is_real_external_module(namespace)[1] or is_real_state_library(module, namespace):
            continue
        outside.append(fn)
        root, held = via.get(id(fn), fn) if top(module) == "comfy" else fn, len(pending)
        with naming(root):
            for key in global_writes(fn):
                if not (bookkeeping(fn, module, key, namespace.get(key)) or _reviewed_stock_global_write(fn, key)):
                    raise NoCensus("the decoder may rebind a global")
            _check_external_captures(fn, ctx)
            for read in sorted(global_reads(fn.__code__), key=repr):
                if (found := bound(namespace, read, None)) is None:
                    unresolved_module(namespace, read)
                elif not is_real_state_library(found[0], found[3]):
                    if is_type(found[2], (dict, list, tuple, set, frozenset)) and not _reviewed_stock_table_read(fn, read):
                        table_use(fn, read, found[2])
                    _scan_external_value(found[2], ctx, [4096])
        via.update((id(child), root) for child in pending[held:])
    all_classes = [cls for cls, _ in classes.values()] + [cls for cid, cls in seen_classes.items() if cid not in classes]
    all_fns = list(dict.fromkeys([*followed, *seen.values()]))
    check_async_and_dispatch(all_fns, all_classes, _nested)
    no_init = not any(unsafe_init_ref(fn, code, _lookup_strings) for fn in all_fns for code in _nested(fn.__code__))
    ext_inactive = {fn for fid, (fn, cid) in ext_ctors.items() if no_init and fid not in direct and cid not in direct}
    if settings is not None and seen:
        settings.dead_methods -= set(seen.values())
        _check_settings_uses(seen.values(), ext_inactive, settings, settings.tracked)
    check_module_uses(all_fns, scope, is_real_state_library, _STATE_LIBRARY_PACKAGES)
    check_class_state(
        all_fns, inactive | ext_inactive, all_classes, _lookup_strings,
        has_external=bool(seen or external_reads), attention_only=attention_only, direct_fns=direct,
        extra_vals=held_vals, settings=settings)
    refuse([fn for fn in outside if fn not in followed])  # a bound method can lead back to a compared one
