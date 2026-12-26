"""Reject a decoder callback whose answer can depend on the number of earlier calls."""

from __future__ import annotations

import argparse
import builtins
import dis
import functools
import importlib.util
import sys
import types
from bisect import bisect_right
from collections import OrderedDict
from collections.abc import Callable, Mapping, Sequence
from typing import Any, cast

from .vae_decode_code import _PLAIN, NoCensus, canonical
from .vae_decode_instructions import instructions_of
from .vae_decode_reads import IMPORT, _nested, global_reads, is_plain_module, is_type, reviewed_use, top
from .vae_decode_wrappers import is_direct_bound_call, loaded_locals, writes_local


def _mutable(value: Any) -> bool:
    if type(value) is tuple:
        return any(_mutable(item) for item in value)
    if type(value) is slice:
        return any(_mutable(item) for item in (value.start, value.stop, value.step))
    return is_type(value, (list, dict, OrderedDict, set, frozenset, bytearray, functools.partial))


_SUM = builtins.sum


def _jump_targets(code: types.CodeType) -> list[int] | None:
    handlers = getattr(dis.Bytecode(code), "exception_entries", None)
    if handlers is None:
        return None
    targets = set(dis.findlabels(cast(Any, code.co_code)))
    targets.update(entry.target for entry in handlers)
    return sorted(targets)


def _has_interior_target(entries: list[int], start_offset: int, end_offset: int) -> bool:
    next_target = bisect_right(entries, start_offset)
    return next_target < len(entries) and entries[next_target] <= end_offset


def _pure_set_sum(fn: types.FunctionType | None, code: types.CodeType | None, instructions: list[dis.Instruction],
                  load_pos: int | None, end_pos: int, value: Any) -> bool:
    """Permit ``sum(s)`` over a set of plain integers when ``sum`` is the real builtin."""
    if (fn is None or code is None or load_pos is None or load_pos < 1
            or (type(value) is not set and type(value) is not frozenset)
            or not all(type(item) is int or type(item) is bool for item in value)):
        return False
    namespace = fn.__globals__
    if (type(namespace) is not dict or "sum" in namespace or fn.__builtins__ is not vars(builtins)
            or builtins.sum is not _SUM or type(_SUM) is not types.BuiltinFunctionType
            or _SUM.__self__ is not builtins or _SUM.__name__ != "sum"):
        return False
    prev = instructions[load_pos - 1]
    if prev.opname != "LOAD_GLOBAL" or prev.argval != "sum" or prev.arg is None or not (prev.arg & 1):
        return False
    call_pos = end_pos
    if call_pos < len(instructions) and instructions[call_pos].opname == "PRECALL" and instructions[call_pos].arg == 1:
        call_pos += 1
    if call_pos >= len(instructions):
        return False
    call = instructions[call_pos]
    if call.opname != "CALL" or call.arg != 1:
        return False
    entries = _jump_targets(code)
    return entries is not None and not _has_interior_target(entries, prev.offset, call.offset)


def _pure_frozenset_contains(
    value: Any, code: types.CodeType | None, ops: list[dis.Instruction], load_pos: int | None, pos: int,
) -> bool:
    if (type(value) is not frozenset or code is None or load_pos is None or load_pos < 1 or pos >= len(ops)
            or ops[pos].opname != "CONTAINS_OP"
            or (ops[load_pos].opname == "LOAD_GLOBAL" and bool((ops[load_pos].arg or 0) & 1))
            or not all(is_type(i, (type(None), bool, int, float, str, bytes)) for i in value)):
        return False
    lhs = ops[load_pos - 1]
    return (lhs.opname in ("LOAD_CONST", "LOAD_SMALL_INT") and is_type(lhs.argval, (type(None), bool, int, float, str, bytes))
            and (et := _jump_targets(code)) is not None and not _has_interior_target(et, lhs.offset, ops[pos].offset))


def _selection(
    value: Any, instructions: list[dis.Instruction], pos: int, *, alternatives: bool = False,
    fn: types.FunctionType | None = None, code: types.CodeType | None = None, load_pos: int | None = None,
) -> None:
    """A mutable or unordered reference may only feed literal indexing or order-independent checks."""
    while _mutable(value):
        if pos + 1 >= len(instructions):
            break
        if type(value) is set or type(value) is frozenset:
            break
        key, op = instructions[pos:pos + 2]
        if op.opname != "BINARY_SUBSCR" and (op.opname != "BINARY_OP" or op.argrepr != "[]"):
            break
        if type(value) is list and len(loaded_locals(key)) == 1 and all(is_type(item, _PLAIN) for item in value):
            return  # Any index gives a plain item, and the list goes no further.
        if key.opname not in ("LOAD_CONST", "LOAD_SMALL_INT"):
            break
        if type(value) is dict or type(value) is OrderedDict:
            # No lookup could be trusted until every key is known inert.
            if any(type(k) is not str and type(k) is not int for k in value):
                break
            if type(key.argval) is not str and type(key.argval) is not int:
                break
        elif type(key.argval) is not int:
            if alternatives and type(key.argval) is str:
                return  # A list or tuple cannot supply a field from the mapping branch.
            break
        try:
            value = value[key.argval]
        except (LookupError, OverflowError):
            if alternatives:
                return  # This constant key cannot yield a reference on this instance.
            break
        pos += 2
    if _mutable(value):
        if _pure_set_sum(fn, code, instructions, load_pos, pos, value) or _pure_frozenset_contains(value, code, instructions, load_pos, pos):
            return
        raise NoCensus("the decoder may change or share an input across calls")


def _arguments(fn: types.FunctionType) -> dict[str, Any]:
    code = fn.__code__
    values = fn.__defaults__ or ()
    end = code.co_argcount
    names = code.co_varnames[end - len(values):end]
    out = dict(zip(names, values, strict=True))
    out.update(fn.__kwdefaults__ or {})
    for name, cell in zip(code.co_freevars, fn.__closure__ or (), strict=True):
        try:
            out[name] = cell.cell_contents
        except ValueError:
            continue
    return out


def receiver(fn: types.FunctionType, state: dict[str, Any], owner: type) -> list[types.FunctionType]:
    """Follow ordinary delegated methods with the original receiver state and return all visited methods."""
    namespace = vars(owner)
    pending = [fn]
    seen: dict[int, types.FunctionType] = {}
    while pending:
        method = pending.pop()
        if id(method) in seen:
            continue
        seen[id(method)] = method
        if not method.__code__.co_argcount:
            raise NoCensus("the decoder's bound method has no visible receiver")
        name = method.__code__.co_varnames[0]
        if name in method.__code__.co_cellvars:
            raise NoCensus("the decoder may rebind a method receiver")
        for code in _nested(method.__code__):
            ops = list(instructions_of(code))
            if any(writes_local(ins, name) for ins in ops):
                raise NoCensus("the decoder may rebind a method receiver")
            for i, op in enumerate(ops):
                loaded = loaded_locals(op)
                if name not in loaded:
                    continue
                if name in loaded[:-1] or loaded[-1] != name or i + 1 >= len(ops):
                    raise NoCensus("the decoder may change or pass on a bound receiver")
                access = ops[i + 1]
                if access.opname not in ("LOAD_ATTR", "LOAD_METHOD"):
                    raise NoCensus("the decoder may change or pass on a bound receiver")
                if access.argval in state:
                    _selection(state[access.argval], ops, i + 2, code=code)
                else:
                    sibling = namespace.get(access.argval)
                    if type(sibling) is not types.FunctionType or access.argval.startswith("__"):
                        raise NoCensus("the decoder inspects a method receiver dynamically")
                    pending.append(sibling)
    return list(seen.values())


def global_writes(fn: types.FunctionType) -> set[str]:
    return {op.argval for code in _nested(fn.__code__) for op in instructions_of(code)
            if op.opname in ("STORE_GLOBAL", "DELETE_GLOBAL")}


def _reviewed_default(fn: types.FunctionType, name: str) -> bool:
    module = fn.__globals__.get("__name__")
    if type(module) is not str:
        return False
    # The installed decode chain supplies its own cache index to its layers.
    # The attention layer has the same parameter but never reads it.
    if module in ("comfy.ldm.wan.vae", "comfy.ldm.wan.vae2_2") and name == "feat_idx":
        return reviewed_use(fn, module)
    # The caller's empty options are read by the outer VAE, before the
    # independent per-unit decoder calls.
    if module == "comfy.sd" and name == "vae_options" and fn.__code__.co_qualname == "VAE.decode":
        return reviewed_use(fn, module)
    # The distribution helper uses the default as the reduction axes only.
    if module == "comfy.ldm.modules.distributions.distributions" and name == "dims":
        return reviewed_use(fn, module)
    return False


# These defaults configure modules at construction. The already constructed
# instances have their own, independently compared settings.
_CONSTRUCTORS = {
    "comfy.ldm.wan.vae": ("WanVAE", "Encoder3d", "Decoder3d"),
    "comfy.ldm.wan.vae2_2": ("WanVAE", "Encoder3d", "Decoder3d"),
    "comfy.ldm.lightricks.vae.causal_video_autoencoder": ("Encoder", "Decoder"),
}


def _configuration(fn: types.FunctionType, owner: type | None, name: str) -> bool:
    module = fn.__globals__.get("__name__")
    if owner is None or type(module) is not str or module not in _CONSTRUCTORS:
        return False
    return (name in ("blocks", "attn_scales", "dim_mult", "temperal_downsample", "temperal_upsample")
            and fn.__code__.co_name == "__init__" and vars(type)["__dict__"].__get__(owner).get("__init__") is fn
            and canonical(owner, frozenset(module + "." + cls for cls in _CONSTRUCTORS[module])))


def captures(fn: types.FunctionType, *, entry: bool, owner: type | None) -> None:
    """Only inspect captured values after the reader has bounded and checked their types."""
    if ((fn.__doc__ is not None and type(fn.__doc__) is not str)
            or (fn.__module__ is not None and type(fn.__module__) is not str)
            or any(_mutable(val) for val in vars(fn).values())):
        raise NoCensus("a decoder function carries mutable attribute state")
    args = _arguments(fn)
    mutable = {name: item for name, item in args.items() if _mutable(item) or type(item) is types.MethodType}
    if not mutable and not fn.__code__.co_freevars:
        return
    for code in _nested(fn.__code__):
        if code is not fn.__code__ and not set(code.co_freevars).intersection(args):
            continue
        ops = list(instructions_of(code))
        for pos, op in enumerate(ops):
            if op.opname in ("STORE_DEREF", "DELETE_DEREF") and op.argval in code.co_freevars:
                raise NoCensus("the decoder rebinds a captured value")
            loaded = loaded_locals(op)
            if not loaded:
                continue
            for slot_idx, var in enumerate(loaded):
                if var not in mutable:
                    continue
                if code is fn.__code__ and var not in code.co_freevars:
                    if _configuration(fn, owner, var) or _reviewed_default(fn, var):
                        continue
                if slot_idx != len(loaded) - 1:
                    raise NoCensus(f"{code.co_qualname}.{var}: a mutable input may escape via fused load")
                value = mutable[var]
                if type(value) is functools.partial or type(value) is types.MethodType:
                    entries = _jump_targets(code)
                    if entries is None or not is_direct_bound_call(ops, pos, entries, method_load=False, allow_call=True):
                        raise NoCensus(f"{code.co_qualname}.{var}: a captured callable may expose mutable state")
                    continue
                if (entry and len(loaded) == 1 and code is fn.__code__ and not code.co_argcount
                        and type(value) is tuple and pos + 2 == len(ops) and ops[-1].opname == "RETURN_VALUE"):
                    continue
                try:
                    _selection(value, ops, pos + 1, code=code)
                except NoCensus as exc:
                    raise NoCensus(f"{code.co_qualname}.{var}: {exc}") from exc


def partial(value: functools.partial[Any]) -> None:
    if (_mutable(value.args) or any(_mutable(item) for item in value.keywords.values())
            or any(_mutable(item) for item in vars(value).values())):
        raise NoCensus("a partial decoder callback passes on mutable state")


def table_use(fn: types.FunctionType, read: tuple[Any, ...], value: Any) -> None:
    """Global mutable tables may only supply statically selected immutable entries."""
    if not _mutable(value):
        return
    matched = False
    for code in _nested(fn.__code__):
        ops = list(instructions_of(code))
        for pos, op in enumerate(ops):
            if op.opname not in ("LOAD_GLOBAL", "LOAD_NAME", "LOAD_FROM_DICT_OR_GLOBALS") or op.argval != read[0]:
                continue
            start = pos + 1
            for name in read[1:]:
                if start >= len(ops):
                    break
                next_op = ops[start]
                if next_op.opname not in ("LOAD_ATTR", "LOAD_METHOD") or next_op.argval != name:
                    break
                start += 1
            else:
                matched = True
                _selection(value, ops, start, fn=fn, code=code, load_pos=pos)
    if not matched:
        raise NoCensus("the decoder reads mutable state through an unverified table lookup")


def unresolved_module(namespace: dict[str, Any], read: tuple[Any, ...]) -> None:
    """A local alias to the whole memory module can hide the consumer from global_reads."""
    helpers = ("comfy.system_memory", "comfy.model_management")
    if read[0] == "<import>" and (read[2] in helpers or read[-1] in ("system_memory", "model_management")):
        raise NoCensus("the decoder imports an unverified memory helper")
    value = namespace.get(read[0])
    if type(value) is types.ModuleType and (module := vars(value).get("__name__")) in helpers:
        if len(read) > 1 and read[1] not in vars(value):
            raise NoCensus(f"the decoder reads {module}.{read[1]}, which this ComfyUI does not have")
        raise NoCensus("the decoder has an indirect memory helper reference")


# Stock ComfyUI infrastructure helpers verified by reviewed_use that legitimately
# read or update process-level cast/stream/eviction tables outside decoder math.
_STOCK_TABLE_READS: dict[tuple[str, str], frozenset[tuple[str, ...]]] = {
    ("comfy.model_management", "get_aimdo_cast_buffer"): frozenset({("STREAM_AIMDO_CAST_BUFFERS",), ("STREAM_AIMDO_CAST_BUFFERS", "get")}),
    ("comfy.model_management", "get_cast_buffer"): frozenset({("STREAM_CAST_BUFFERS",), ("STREAM_CAST_BUFFERS", "get")}),
    ("comfy.model_management", "get_offload_stream"): frozenset({("STREAMS",), ("stream_counters",), ("stream_counters", "get")}),
    ("comfy.model_management", "mark_mmap_dirty"): frozenset({("DIRTY_MMAPS", "add")}),
    ("comfy.model_management", "pin_eviction_tiers"): frozenset({("FAST_PIN_SUBSETS",), ("LOADED_PIN_SUBSETS",), ("PIN_SUBSETS",)}),
    ("comfy.model_management", "registration_eviction_tiers"): frozenset({("FAST_PIN_SUBSETS",), ("LOADED_PIN_SUBSETS",), ("PIN_SUBSETS",)}),
    ("comfy.model_management", "sync_all_offload_streams"): frozenset({("STREAMS", "values")}),
    ("comfy.model_management", "uncast_weights"): frozenset({("PENDING_VBAR_CASTS", "pop")}),
    ("comfy.ops", "MixedPrecisionOp.can_use_quantized_matmul"): frozenset({("QUANT_ALGOS",)}),
    ("comfy.ops", "_eager_input_act"): frozenset({("INPUT_ACT_EAGER",)}),
    ("comfy.ops", "cast_bias_weight"): frozenset({("comfy", "model_management", "PENDING_VBAR_CASTS")}),
}
_STOCK_CONSTRUCTOR_TABLE_READS: dict[tuple[str, str], frozenset[tuple[str, ...]]] = {
    ("comfy.ldm.lightricks.vae.na_diffusion_decoder", "CausalDiffusionVAE.__init__"): frozenset({("LTX_24_VAE_CONFIG",)}),
    ("comfy.ldm.minimax.vae", "MiniMaxH3VideoVAE.__init__"): frozenset({("LATENTS_MEAN",), ("LATENTS_STD",)}),
}
_STOCK_GLOBAL_WRITES: dict[tuple[str, str], frozenset[str]] = {
    ("comfy.model_management", "get_cast_buffer"): frozenset({"LARGEST_CASTED_WEIGHT"}),
    ("comfy.model_management", "throw_exception_if_processing_interrupted"): frozenset({"interrupt_processing"}),
}


def _reviewed_stock_table_read(
    fn: types.FunctionType, read: tuple[Any, ...], *, is_inactive: bool = False,
) -> bool:
    module = fn.__globals__.get("__name__")
    if type(module) is not str:
        return False
    key = (module, fn.__code__.co_qualname)
    allowed = _STOCK_TABLE_READS.get(key)
    if allowed is not None and read in allowed and reviewed_use(fn, module):
        return True
    if is_inactive:
        ctor_allowed = _STOCK_CONSTRUCTOR_TABLE_READS.get(key)
        if ctor_allowed is not None and read in ctor_allowed and reviewed_use(fn, module):
            return True
    return False


def _reviewed_stock_global_write(fn: types.FunctionType, key: str) -> bool:
    module = fn.__globals__.get("__name__")
    if type(module) is not str:
        return False
    allowed = _STOCK_GLOBAL_WRITES.get((module, fn.__code__.co_qualname))
    return allowed is not None and key in allowed and reviewed_use(fn, module)


_EXTERNAL_PACKAGES = frozenset({"torch", "einops", "comfy_kitchen"})


def is_real_external_module(namespace: dict[str, Any]) -> tuple[str, bool]:
    """Return ``(top_package, is_real_external_or_stdlib_module)`` for a function's globals."""
    modname = namespace.get("__name__")
    package = top(modname if type(modname) is str else "")
    real_module = (type(modname) is str
                   and is_plain_module(sys.modules.get(modname))
                   and vars(sys.modules[modname]) is namespace)
    return package, real_module and (package in _EXTERNAL_PACKAGES or package in sys.stdlib_module_names)


def check_decoder_state(
    followed: list[types.FunctionType],
    table_reads: list[tuple[types.FunctionType, tuple[Any, ...], Any]],
    inactive: set[types.FunctionType],
    bookkeeping: Any,
    external_fns: Sequence[types.FunctionType] = (),
    external_reads: Sequence[tuple[types.FunctionType, tuple[Any, ...], str, Any, dict[str, Any]]] = (),
    classes: Mapping[int, tuple[type, str]] | None = None,
    *,
    scope: frozenset[str] = frozenset(),
    attention_only: bool = False,
    held_vals: Sequence[Any] = (),
    settings: Any = None,
) -> None:
    """Reject decoder functions with unverified global, table, external, or class-state mutations."""
    from .vae_decode_history import check_external_and_class_state

    for fn in followed:
        namespace = fn.__globals__
        module = namespace.get("__name__", "")
        for key in global_writes(fn):
            if bookkeeping(fn, module, key, namespace.get(key)) or _reviewed_stock_global_write(fn, key):
                continue
            raise NoCensus("the decoder may rebind a global")
    for fn, read, value in table_reads:
        if _reviewed_stock_table_read(fn, read, is_inactive=fn in inactive and (settings is None or fn not in settings.active_inits)):
            continue
        table_use(fn, read, value)
    check_external_and_class_state(
        followed, inactive, bookkeeping, external_fns, external_reads, classes or {},
        scope=scope, attention_only=attention_only, held_vals=held_vals, settings=settings)


_RESTRICTED_MODULES = frozenset({"builtins", "operator", "_operator", "importlib", "ctypes", "sys"})
_RESTRICTED_ATTRS = frozenset({
    "sys", "_sys", "builtins", "importlib", "ctypes", "operator", "_operator",
    "_getframe", "currentframe", "_current_frames", "get_objects", "get_referrers", "get_referents",
})


def check_module_uses(
    all_fns: Sequence[types.FunctionType],
    scope: frozenset[str],
    is_library: Callable[[str, dict[str, Any]], bool],
    library_packages: frozenset[str],
) -> None:
    """Refuse unresolved, restricted, or non-library bare module aliases and local imports."""
    lib_pkgs = library_packages | sys.stdlib_module_names
    for fn in all_fns:
        ns = fn.__globals__
        fn_mod = str(ns.get("__name__", ""))
        is_rev = reviewed_use(fn, fn_mod)
        for read in global_reads(fn.__code__):
            if read[0] == IMPORT:
                _mark, level, mod_name, attr_name = read
                try:
                    resolved = (importlib.util.resolve_name("." * level + mod_name, ns.get("__package__"))
                                if level else mod_name)
                except (ImportError, ValueError):
                    raise NoCensus("the decoder imports an unverified module") from None
                if top(resolved) in _RESTRICTED_MODULES and not is_rev:
                    raise NoCensus(f"the decoder imports an unverified symbol {resolved}.{attr_name}")
                mod_obj = sys.modules.get(resolved)
                if top(resolved) not in lib_pkgs:
                    if not is_plain_module(mod_obj) or attr_name not in vars(mod_obj):
                        raise NoCensus(f"the decoder imports an unverified symbol {resolved}.{attr_name}")
                val = vars(mod_obj).get(attr_name) if is_plain_module(mod_obj) else None
                if is_plain_module(val):
                    sub = str(vars(val).get("__name__", ""))
                    if (top(sub) in _RESTRICTED_MODULES and not is_rev) or not is_library(sub, vars(val)):
                        raise NoCensus(f"the decoder references an unverified module {sub}")
                continue
            if read[0] not in ns:
                continue
            val = ns[read[0]]
            for attr in (None, *read[1:]):
                if attr is not None:
                    if not ((is_plain_module(val) or is_type(val, (argparse.Namespace, types.SimpleNamespace))) and attr in vars(val)):
                        val = None
                        break
                    val = vars(val)[attr]
                if is_plain_module(val) and top(str(vars(val).get("__name__", ""))) in _RESTRICTED_MODULES and not is_rev:
                    raise NoCensus(f"the decoder references an unverified module {vars(val).get('__name__', '')}")
            if is_plain_module(val):
                mod = str(vars(val).get("__name__", ""))
                if not (is_library(mod, vars(val)) or (top(mod) in scope and is_rev)):
                    raise NoCensus(f"the decoder references an unverified module {mod}")
        mods: list[types.ModuleType] = [
            m for v in ns.values() for m in ([v] if is_plain_module(v)
                                             else [x for x in vars(v).values() if is_plain_module(x)]
                                             if is_type(v, (argparse.Namespace, types.SimpleNamespace)) else ())]
        for code in _nested(fn.__code__):
            ops = list(instructions_of(code))
            if not is_rev and _RESTRICTED_ATTRS.intersection(code.co_names):
                raise NoCensus("the decoder references an unverified restricted module attribute")
            consts: list[Any] = []
            for op in ops:
                if op.opname in ("LOAD_CONST", "LOAD_SMALL_INT"):
                    consts = [*consts, op.argval][-2:]
                    continue
                if op.opname == "IMPORT_NAME":
                    level = consts[0] if len(consts) == 2 and type(consts[0]) is int else 0
                    fromlist = consts[1] if len(consts) == 2 else None
                    try:
                        resolved = (importlib.util.resolve_name("." * level + str(op.argval), ns.get("__package__"))
                                    if level else str(op.argval))
                    except (ImportError, ValueError):
                        raise NoCensus("the decoder imports an unverified module") from None
                    if top(resolved) in _RESTRICTED_MODULES and not is_rev:
                        raise NoCensus(f"the decoder imports an unverified module {resolved}")
                    mod_obj = sys.modules.get(resolved)
                    if is_plain_module(mod_obj):
                        mods.append(mod_obj)
                    if top(resolved) not in lib_pkgs:
                        if not fromlist or not isinstance(fromlist, tuple) or "*" in fromlist:
                            raise NoCensus(f"the decoder imports an unverified module {resolved}")
                        if not is_plain_module(mod_obj) or any(
                                str(a) not in vars(mod_obj) for a in fromlist):
                            raise NoCensus(f"the decoder imports an unverified module {resolved}")
                consts = []
            if not is_rev and mods:
                for m in mods:
                    mvars = vars(m)
                    for attr in code.co_names:
                        sub_val = mvars.get(attr)
                        if is_plain_module(sub_val):
                            sub_mod = str(vars(sub_val).get("__name__", ""))
                            if (top(sub_mod) in _RESTRICTED_MODULES
                                    or (top(sub_mod) not in scope and not is_library(sub_mod, vars(sub_val)))):
                                raise NoCensus(f"the decoder references an unverified module {sub_mod}")
