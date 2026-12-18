"""Read-only uses of the instance settings compared by the decode census."""

from __future__ import annotations

import _thread
import builtins
import dis
import threading
import types
from bisect import bisect_right
from collections import Counter
from typing import Any, cast

from .vae_decode_code import NoCensus, _Reader, canonical, qualified
from .vae_decode_graph import Graph, Settings, attributes
from .vae_decode_reads import _nested, reviewed_use
from .vae_decode_state import _arguments, _selection

_LTX = "comfy.ldm.lightricks.vae."
_VIDEO = _LTX + "causal_video_autoencoder"
_CONV = _LTX + "causal_conv3d"
_NA = _LTX + "na_diffusion_decoder"
_CACHE = "temporal_cache_state"
_BLOCKS = frozenset({
    _CONV + ".CausalConv3d", _VIDEO + ".ResnetBlock3D",
    _VIDEO + ".DepthToSpaceUpsample", _VIDEO + ".SpaceToDepthDownsample",
})
_ROOTS = frozenset({_VIDEO + ".VideoVAE", _NA + ".CausalDiffusionVAE"})
_CACHE_CALLS = {cls + ".forward" for cls in _BLOCKS} | {
    _VIDEO + ".mark_conv3d_ended", _VIDEO + ".Encoder.forward", _VIDEO + ".Decoder.forward",
}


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
    "disable_weight_init._lazy_load_from_state_dict",
    "disable_weight_init.Embedding.reset_parameters",
    "disable_weight_init.RMSNorm.reset_parameters",
    "disable_weight_init.Embedding._load_from_state_dict",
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
    constructors = set()
    for owner, _ in reader._classes.values():
        members = vars(type)["__dict__"].__get__(owner)
        for value in members.values():
            if type(value) is classmethod and type(value.__func__) is types.FunctionType:
                _entry_reads(value.__func__, set())
        for name in (*_INIT_NAMES, "__init__"):
            member = members.get(name)
            if type(member) is staticmethod:
                member = member.__func__
            if type(member) is types.FunctionType:
                if name == "__init__" and member.__code__.co_name == "__init__":
                    constructors.add(member)
                elif member.__code__.co_qualname in _INITIALIZERS:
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
                continue
            if (_INIT_NAMES.intersection(code.co_names) or "__init__" in code.co_names
                    or any(type(v) is str and v in _INIT_NAMES for v in code.co_consts)
                    or ("getattr" in code.co_names
                        and (_INIT_NAMES | {"__init__"}).intersection(_lookup_strings(fn, code)))):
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
        ops = list(dis.get_instructions(code))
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
    ops = list(dis.get_instructions(code))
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


def check_history(graph: Graph, settings: Settings) -> set[types.FunctionType]:
    """Inspect each use across owners, including helpers and nested functions."""
    if _CACHE in settings.names:
        _cache_owners(graph, settings)
    inactive = check_declarations(settings.reader)
    root = graph.nodes[0][1]
    state = attributes(root)
    tracked = settings.names.union(state["_modules"], state["_parameters"], state["_buffers"])
    for owner in vars(type)["__mro__"].__get__(type(root)):
        for name in ("decode", "_adaptive_decode"):
            entry = vars(type)["__dict__"].__get__(owner).get(name)
            if type(entry) is types.FunctionType:
                _entry_reads(entry, state["_non_persistent_buffers_set"])
    remaining = 65536
    for fn in dict.fromkeys(settings.reader.references):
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
            if not names:
                continue
            ops = list(dis.get_instructions(code))
            for index, op in enumerate(ops):
                if op.opname not in ("LOAD_ATTR", "LOAD_METHOD", "STORE_ATTR", "DELETE_ATTR"):
                    continue
                name = op.argval
                if name not in names:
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
    return inactive
