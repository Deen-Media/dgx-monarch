"""Verified consumers of host-local memory information in the decoder graph."""

from __future__ import annotations

import argparse
import dis
import functools
import heapq
import importlib.util
import itertools
import operator
import sys
import types
from collections.abc import Sequence
from typing import Any

from .vae_decode_code import NoCensus, _Reader, unwrapped
from .vae_decode_declarations import is_inplace_attr, is_native_tensor_mutator
from .vae_decode_reads import is_plain_module, reviewed_use
from .vae_decode_stock import is_store_callable

_MEMORY = "comfy.system_memory"
_MANAGEMENT = "comfy.model_management"
_ATTENTION = "comfy.ldm.modules.attention"

# Stop only when the reviewed code uses capacity to size chunks, attention
# work or pin buffers. A read by any other function is not this exception.
_CONSUMERS = {
    (_MEMORY, "_own_cgroup_dirs"): {(_MEMORY, "_cgroup_directories")},
    (_MEMORY, "_cgroup_directories"): {(_MEMORY, "_limited")},
    (_MEMORY, "_limited"): {(_MEMORY, "virtual_memory_available"), (_MEMORY, "virtual_memory_total")},
    (_MEMORY, "virtual_memory_available"): {(_MANAGEMENT, "get_free_memory"), (_MANAGEMENT, "ensure_pin_budget")},
    (_MEMORY, "virtual_memory_total"): {(_MANAGEMENT, "get_total_memory")},
    (_MANAGEMENT, "get_free_memory"): {
        (_ATTENTION, "attention_sub_quad"), (_ATTENTION, "attention_split"),
        ("comfy.ldm.modules.diffusionmodules.model", "slice_attention"),
        ("comfy.ldm.minimax.vae", "MiniMaxH3VideoVAE._decode_tile_row"),
    },
    (_MANAGEMENT, "get_total_memory"): {("comfy.ldm.lightricks.vae.causal_video_autoencoder", "get_max_chunk_size"), ("comfy.sd", "VAE.decode")},
    (_MANAGEMENT, "ensure_pin_budget"): {(_MANAGEMENT, "HostWriter.__init__"), ("comfy.pinned_memory", "pin_memory")},
    (_MANAGEMENT, "models_for_pin_eviction"): {(_MANAGEMENT, "free_model_pins")},
}


def _sensitive(fn: types.FunctionType) -> tuple[str, str] | None:
    if type(module := fn.__globals__.get("__name__")) is not str or (key := (module, fn.__code__.co_qualname)) not in _CONSUMERS:
        return None
    source = sys.modules.get(module)
    if (type(source) is types.ModuleType and fn.__globals__ is vars(source)
            and unwrapped(vars(source).get(key[1])) is fn and type(vars(source).get("__file__")) is str):
        return key
    return None


def consumer(reader: _Reader, caller: types.FunctionType, value: Any, name: str) -> None:
    """Grant one edge only for a direct reference from the reviewed declaration."""
    if type(value) is not types.FunctionType or type(fn := unwrapped(value)) is not types.FunctionType or (key := _sensitive(fn)) is None:
        return
    module = caller.__globals__.get("__name__")
    if (type(module) is not str or (module, caller.__code__.co_qualname) not in _CONSUMERS[key]
            or key[1] != name or not reviewed_use(caller, module)):
        raise NoCensus(f"the decoder has an unverified use of {key[1]} in {caller.__code__.co_qualname}")
    reader.approved[id(fn)] = reader.approved.get(id(fn), 0) + 1


def check_capacity(reader: _Reader) -> None:
    """A second alias, table, argument or closure cannot borrow a caller's approval."""
    for fn in reader.references:
        if (key := _sensitive(fn)) is not None:
            if not (remaining := reader.approved.get(id(fn), 0)):
                raise NoCensus(f"the decoder holds an unverified reference to {key[1]}")
            reader.approved[id(fn)] = remaining - 1


_UNK_REF = -1
Slot = tuple[bool, str | None, str | None, int | str | tuple[str, ...] | None, frozenset[int] | None, bool]
EMPTY_SLOT: Slot = (False, None, None, None, None, False)
NULL_SLOT: Slot = (False, "null", None, None, None, False)
_HO_ARG0_NAMES = frozenset({"map", "filter", "starmap", "reduce", "dropwhile", "takewhile", "filterfalse", "call"})
_HO_ARG0_IDS = frozenset(map(id, (map, filter, itertools.starmap, functools.reduce,
                                  itertools.dropwhile, itertools.takewhile, itertools.filterfalse, operator.call)))
_HO_ARG1_NAMES = frozenset({"accumulate", "groupby"})
_HO_ARG1_IDS = frozenset(map(id, (itertools.accumulate, itertools.groupby)))
_HO_ARG2_NAMES = frozenset({"nsmallest", "nlargest"})
_HO_ARG2_IDS = frozenset(map(id, (heapq.nsmallest, heapq.nlargest)))
TAINT_OPS = types.SimpleNamespace(
    accessors=frozenset({"get_buffer", "buffers", "named_buffers", "get_parameter", "parameters", "named_parameters", "state_dict"}),
    meta=frozenset({"dtype", "device", "shape", "ndim", "numel", "size", "item", "is_cuda", "is_floating_point"}),
    partial_inplace=frozenset({"rms_rope_", "rms_rope_split_half_", "linear_input_act_"}),
    pure_methods=frozenset({
        "view", "reshape", "to", "expand", "squeeze", "unsqueeze", "float", "half", "bfloat16", "double", "int", "long",
        "type_as", "contiguous", "clone", "detach", "chunk", "split", "unbind", "permute", "transpose", "repeat",
        "flatten", "narrow", "select", "movedim", "swapaxes", "diagonal", "as_strided", "unfold", "view_as", "expand_as",
    }),
    container_calls=frozenset({
        "list", "tuple", "dict", "set", "frozenset", "iter", "reversed", "enumerate", "zip", "map", "filter", "sorted",
        "chunk", "split", "unbind", "tensor_split", "hsplit", "vsplit", "dsplit", "broadcast_tensors", "meshgrid",
        "buffers", "named_buffers", "parameters", "named_parameters", "state_dict",
    }),
    store_methods=frozenset({
        "add", "append", "appendleft", "extend", "extendleft", "insert", "update", "setdefault",
        "symmetric_difference_update", "heappush", "heappushpop", "heapreplace", "insort", "insort_left", "insort_right", "__iadd__", "__ior__",
    }),
    pure_calls=frozenset({"next", "iter", "list", "tuple", "dict", "len", "sum", "getattr"}),
    rhs_safe=frozenset({"add_", "sub_", "mul_", "div_"}),
    uncond_jumps=frozenset({"JUMP", "JUMP_FORWARD", "JUMP_BACKWARD", "JUMP_BACKWARD_NO_INTERRUPT", "JUMP_NO_INTERRUPT"}),
    or_pop_jumps=frozenset({"JUMP_IF_TRUE_OR_POP", "JUMP_IF_FALSE_OR_POP"}),
    pop_jumps=frozenset({
        "POP_JUMP_IF_FALSE", "POP_JUMP_IF_TRUE", "POP_JUMP_IF_NONE", "POP_JUMP_IF_NOT_NONE",
        "POP_JUMP_FORWARD_IF_FALSE", "POP_JUMP_FORWARD_IF_TRUE", "POP_JUMP_FORWARD_IF_NONE",
        "POP_JUMP_FORWARD_IF_NOT_NONE", "POP_JUMP_BACKWARD_IF_FALSE", "POP_JUMP_BACKWARD_IF_TRUE",
        "POP_JUMP_BACKWARD_IF_NONE", "POP_JUMP_BACKWARD_IF_NOT_NONE", "JUMP_IF_NOT_EXC_MATCH",
    }),
)


def eval_taint_call(
    top1: Slot, top2: Slot, ordered: list[Slot], knames: tuple[str, ...], *,
    sources: frozenset[str], known_py: frozenset[str], param_escapers: frozenset[tuple[str, int | str]],
    param_c_escapers: frozenset[tuple[str, int | str]] = frozenset(),
    param_storers: frozenset[tuple[str, int | str]] = frozenset(), anon_storers: bool = False,
    safe_output_ids: frozenset[int], ro_rope_ids: frozenset[int], py_under_ids: frozenset[int],
    traced_fn_ids: frozenset[int], allow_quant_linear: bool, refs: dict[int, Any] | None = None, store_attrs: frozenset[str] = frozenset(),
) -> tuple[bool, list[tuple[str | None, int | str]], bool, bool, bool]:
    """Evaluate one CALL/CALL_KW instruction and return ``(mutates, call_slots, res_t, res_c, stores)``."""
    fn_slot, rec_slot, is_method_call = (
        (top2, EMPTY_SLOT, False) if top1[1] == "null" else (top1, EMPTY_SLOT, False) if top2[1] == "null"
        else (top1, top2, True) if top1[1] is not None else (top2, top1, False))
    call_kind, cname, fn_refs, fn_t, fn_c = fn_slot[1], fn_slot[2], fn_slot[4], fn_slot[0] or rec_slot[0], fn_slot[5] or rec_slot[5]
    n_args, n_kw = len(ordered), min(len(knames), len(ordered))
    n_pos, kw_pairs = n_args - n_kw, list(zip(knames[:n_kw], ordered[n_args - n_kw:], strict=True))
    any_arg_t, any_arg_c = any(a[0] for a in ordered), any(a[0] and a[5] for a in ordered)
    all_safe_ref = fn_refs is not None and bool(fn_refs) and all(rid in safe_output_ids for rid in fn_refs)
    has_ro_rope = fn_refs is not None and any(rid in ro_rope_ids for rid in fn_refs)
    all_ro_rope = (has_ro_rope and fn_refs is not None
                   and all(rid in safe_output_ids and rid not in py_under_ids for rid in fn_refs))
    all_py_under = fn_refs is not None and bool(fn_refs) and all(rid in py_under_ids for rid in fn_refs)
    all_traced_py = fn_refs is not None and bool(fn_refs) and all(rid in traced_fn_ids for rid in fn_refs)
    call_slots: list[tuple[str | None, int | str]] = []
    mutates = False
    is_self_bound, is_inst_bound = call_kind == "self_bound", call_kind == "inst_bound"
    if (any(k == "out" and s[0] for k, s in kw_pairs)
            or (any(k == "inplace" for k, _ in kw_pairs) and (fn_t or any_arg_t))
            or (call_kind == "inplace" and (fn_t or any_arg_t))):
        mutates = True
    elif call_kind == "bound_rhs":
        if fn_t or (n_pos >= 2 and ordered[0][0]):
            mutates = True
    elif call_kind == "pure":
        pass
    elif fn_t or any_arg_t:
        if has_ro_rope and (fn_t or any(s[0] for s in ordered[:min(2, n_pos)]) or any(s[0] for _, s in kw_pairs)):
            mutates = True
        cnames: list[str | None] = list(cname.split(",")) if cname is not None else [None]
        def _emit(key: str | None, idx: int | str, is_c: bool) -> None:
            call_slots.append((key, idx))
            if is_c and key is not None:
                call_slots.append(("c:" + key, idx))

        for cn in cnames:
            if cn is not None and is_inplace_attr(cn) and not all_py_under and not all_ro_rope:
                mutates = True
            mkey = "." + cn if (is_inst_bound and cn is not None) else cn
            if fn_t:
                _emit("." + cn if (is_method_call and cn is not None) else cn, 0, fn_c)
            for pos_i, arg_slot in enumerate(ordered[:n_pos]):
                if arg_slot[0]:
                    if not is_self_bound and not is_inst_bound:
                        _emit(cn, pos_i, arg_slot[5])
                    if is_self_bound or is_inst_bound or is_method_call or fn_slot[1] == "other":
                        _emit(mkey, pos_i + 1, arg_slot[5])
                    _emit(mkey, "*", arg_slot[5])
            for kname, arg_slot in kw_pairs:
                if arg_slot[0]:
                    _emit(mkey, kname, arg_slot[5])
                    _emit(mkey, "**", arg_slot[5])
    c_parts = cname.split(",") if cname is not None else ()
    all_traced_named = all_traced_py and bool(c_parts) and "?" not in c_parts
    slot_esc = any(s[0] is not None and (s[0], s[1]) in param_escapers for s in call_slots)
    slot_c_esc = any(s[0] is not None and (s[0], s[1]) in param_c_escapers for s in call_slots)
    slot_sto = any((s[0] in (None, "?") and anon_storers) or (s[0] is not None and (s[0], s[1]) in param_storers) for s in call_slots)
    is_meta = is_method_call and fn_t and not slot_esc and bool(c_parts) and all(cn in TAINT_OPS.meta and cn not in sources for cn in c_parts)
    is_quant_lin = allow_quant_linear and is_method_call and not slot_esc and cname == "linear_input_act"
    res_t = (
        True if slot_esc else False if (is_meta or is_quant_lin)
        else True if (any(cn in TAINT_OPS.accessors for cn in c_parts) or (fn_t and not all_safe_ref))
        else fn_t if call_kind == "bound_rhs" else False if (all_safe_ref or all_traced_named)
        else False if (any_arg_t and (is_self_bound or (known_py and bool(c_parts) and all(cn in known_py for cn in c_parts))))
        else any_arg_t)
    is_anon = (not c_parts or "?" in c_parts or "__call__" in c_parts) and not all_safe_ref and not all_traced_named and call_kind != "pure"
    is_ho0 = any(cn in _HO_ARG0_NAMES for cn in c_parts) or (fn_refs is not None and bool(fn_refs & _HO_ARG0_IDS))
    is_ho1 = any(cn in _HO_ARG1_NAMES for cn in c_parts) or (fn_refs is not None and bool(fn_refs & _HO_ARG1_IDS))
    is_ho2 = any(cn in _HO_ARG2_NAMES for cn in c_parts) or (fn_refs is not None and bool(fn_refs & _HO_ARG2_IDS))
    def _safe_cb(s: Slot) -> bool:
        return s[4] is not None and bool(s[4]) and all(rid in safe_output_ids for rid in s[4])
    if ((fn_t and is_anon) or (any_arg_t and any(cn in ("send", "throw", "asend", "athrow") for cn in c_parts))
            or ((fn_t or any_arg_t) and any(k in ("key", "func", "function") and not _safe_cb(s) for k, s in kw_pairs))
            or (any_arg_t and is_ho0 and n_pos >= 1 and not _safe_cb(ordered[0]))
            or (any_arg_t and is_ho1 and n_pos >= 2 and not _safe_cb(ordered[1]))
            or (any_arg_t and is_ho2 and n_pos >= 3 and not _safe_cb(ordered[2]))):
        mutates = True
    is_store_ref = (fn_refs is not None and refs is not None
                    and any(rid in refs and is_store_callable(refs[rid]) for rid in fn_refs))
    stores = slot_sto or (any_arg_t and not all_safe_ref and (
        is_store_ref or is_anon or any(cn in TAINT_OPS.store_methods or cn in store_attrs for cn in c_parts)))
    is_c_call = (any(cn in TAINT_OPS.container_calls for cn in c_parts)
                 or (fn_refs is not None and bool(fn_refs & _CONTAINER_BUILTIN_IDS)))
    return mutates, call_slots, res_t, res_t and (fn_c or any_arg_c or slot_c_esc or is_c_call or is_anon), stores


_CONTAINER_BUILTIN_IDS = frozenset(id(x) for x in (list, tuple, dict, set, frozenset, iter, reversed, enumerate, zip, map, filter, sorted))


def _unwrap_callable_alias(raw: Any) -> tuple[Any, int]:
    """Unwrap staticmethod/classmethod/partial/MethodType/__call__ and return ``(target, pos_shift)``."""
    v, shift = raw, 0
    for _ in range(8):
        if type(v) is staticmethod or type(v) is classmethod:
            v = v.__func__
        elif type(v) is functools.partial:
            shift, v = shift + len(v.args), v.func
        elif type(v) is types.MethodType:
            shift, v = shift + 1, v.__func__
        elif type(v) is types.MethodWrapperType and v.__name__ == "__call__":
            v = v.__self__
        else:
            break
    return v, shift


def param_keys(
    code: types.CodeType, p_idx: int, p_name: str, ctor_names: list[str], *,
    is_method: bool = False, fn_alias_names: Sequence[tuple[str, int]] = (),
) -> list[tuple[str, int | str]]:
    """Return positional, keyword, varargs, and constructor/alias slot keys for parameter ``p_idx``."""
    pos_count, kw_end = code.co_argcount, code.co_argcount + code.co_kwonlyargcount
    base: list[tuple[str, int]] = [(code.co_name, 0), *fn_alias_names]
    if is_method:
        base.append(("." + code.co_name, 0))
        base.extend(("." + name, shift) for name, shift in fn_alias_names)
    keys: list[tuple[str, int | str]] = []
    if p_idx < pos_count:
        for name, shift in base:
            if p_idx >= shift:
                keys.append((name, p_idx - shift))
            if p_idx >= code.co_posonlyargcount:
                keys.append((name, p_name))
        if p_idx >= 1:
            for alias in ctor_names:
                keys.append((alias, p_idx - 1))
                if p_idx >= code.co_posonlyargcount:
                    keys.append((alias, p_name))
    elif p_idx < kw_end:
        keys.extend((n, p_name) for n in (*(x for x, _ in base), *ctor_names))
    elif (code.co_flags & 0x04) and p_idx == kw_end:
        keys.extend((n, "*") for n in (*(x for x, _ in base), *ctor_names))
    elif code.co_flags & 0x08:
        keys.extend((n, "**") for n in (*(x for x, _ in base), *ctor_names))
    return keys


def _mro_member(cls: Any, name: str) -> Any:
    for base in vars(type)["__mro__"].__get__(cls):
        if name in (bdict := vars(type)["__dict__"].__get__(base)):
            return bdict[name]
    return None


def _is_isinstance_arg2(ns: dict[str, Any], ops: list[dis.Instruction], i: int, j: int) -> bool:
    if "isinstance" in ns or j + 1 >= len(ops) or ops[j + 1].opname != "CALL" or ops[j + 1].arg != 2:
        return False
    for k in range(i - 1, max(-1, i - 8), -1):
        if ops[k].opname in ("LOAD_GLOBAL", "LOAD_NAME", "LOAD_FROM_DICT_OR_GLOBALS") and ops[k].argval == "isinstance":
            return True
        if ops[k].opname not in ("LOAD_FAST", "LOAD_FAST_BORROW", "LOAD_FAST_CHECK", "LOAD_ATTR", "BINARY_SUBSCR", "LOAD_CONST"):
            return False
    return False


def _passed_owner_attrs(all_fns: Sequence[types.FunctionType]) -> set[str]:
    attrs: set[str] = set()
    for fn in all_fns:
        ns, stack = fn.__globals__, [fn.__code__]
        while stack:
            code = stack.pop()
            stack.extend(c for c in code.co_consts if type(c) is types.CodeType)
            ops = [o for o in dis.get_instructions(code) if o.opname not in ("CACHE", "NOP", "EXTENDED_ARG", "PRECALL")]
            i = 0
            while i < len(ops):
                op = ops[i]
                if op.opname in ("LOAD_GLOBAL", "LOAD_NAME", "LOAD_FROM_DICT_OR_GLOBALS") and (
                    is_plain_module(v := ns.get(op.argval)) or issubclass(type(v), type)
                ):
                    j = i
                    while j + 1 < len(ops) and ops[j + 1].opname in ("LOAD_ATTR", "LOAD_METHOD"):
                        j += 1
                        v = (vars(v).get(ops[j].argval) if is_plain_module(v)
                             else _mro_member(v, ops[j].argval) if issubclass(type(v), type) else None)
                    if (is_plain_module(v) or issubclass(type(v), type)) and not _is_isinstance_arg2(ns, ops, i, j):
                        attrs.update(vars(v).keys() if is_plain_module(v) else (k for b in vars(type)["__mro__"].__get__(v) for k in vars(type)["__dict__"].__get__(b)))
                    i = j + 1
                    continue
                i += 1
    return attrs


def collect_callee_aliases(
    classes: Sequence[type], mod_callees: dict[str, set[type]], all_fns: Sequence[types.FunctionType],
    g_bufs: frozenset[str], ro_rope_ids: frozenset[int] = frozenset(),
) -> tuple[
    dict[int, list[str]], dict[int, list[tuple[str, int]]], set[str], set[str], set[str], set[int],
    dict[int, set[str]], dict[int, set[str]], set[str], set[str], set[str],
]:
    """Map constructors, function/class aliases, module forwards, methods, properties, globals, and native mutators/storers."""
    aliases, fn_ext_aliases, raw_props = dict[int, list[str]](), dict[int, list[tuple[str, int]]](), dict[int, set[str]]()
    all_fn_ids, non_inst = {id(f) for f in all_fns}, set(mod_callees) | set(g_bufs)
    class_fn_ids, method_fn_ids, cand_methods, native_mut_attrs, store_attrs = set(), set(), set(), set(), set()
    for cls in classes:
        for name, item in vars(type)["__dict__"].__get__(cls).items():
            if is_native_tensor_mutator(item, ro_rope_ids) or id(item) in ro_rope_ids:
                native_mut_attrs.add(name)
            if is_store_callable(item):
                store_attrs.add(name)
            if type(item) is types.FunctionType:
                class_fn_ids.add(id(item))
                if not name.startswith("__"):
                    method_fn_ids.add(id(item))
                    cand_methods.add(name)
                if id(item) in all_fn_ids and name != item.__code__.co_name:
                    fn_ext_aliases.setdefault(id(item), []).append((name, 0))
            elif type(item) is property and type(item.fget) is types.FunctionType:
                raw_props.setdefault(id(item.fget), set()).add(name)
                non_inst.add(name)
            else:
                if not name.startswith("__"):
                    non_inst.add(name)
                inner, shift = _unwrap_callable_alias(item)
                if type(inner) is types.FunctionType and id(inner) in all_fn_ids and (name != inner.__code__.co_name or shift):
                    fn_ext_aliases.setdefault(id(inner), []).append((name, shift))
                elif issubclass(type(inner), type):
                    for dunder in ("__init__", "__new__"):
                        if type(mem := _mro_member(inner, dunder)) is types.FunctionType and id(mem) in all_fn_ids:
                            aliases.setdefault(id(mem), []).append(name)
        for dunder in ("__init__", "__new__"):
            if type(member := _mro_member(cls, dunder)) is types.FunctionType:
                aliases.setdefault(id(member), []).append(cls.__name__)
    global_fn_ids, free_fn_names, bound_globals, seen_ns = set(), set(), set(), set()
    for fn in all_fns:
        if id(fn) not in class_fn_ids:
            free_fn_names.add(fn.__code__.co_name)
        for k, v in fn.__globals__.items():
            if type(v) is types.FunctionType:
                global_fn_ids.add(id(v))
            elif type(v) is types.MethodType:
                bound_globals.add(k)
        non_inst.update(op.argval for op in dis.get_instructions(fn.__code__) if op.opname == "STORE_ATTR" and type(op.argval) is str)
        for ns in (fn.__globals__, *(vars(m) for m in fn.__globals__.values() if is_plain_module(m))):
            if id(ns) in seen_ns:
                continue
            seen_ns.add(id(ns))
            for k, raw in ns.items():
                v, shift = _unwrap_callable_alias(raw)
                if type(v) is types.FunctionType and id(v) in all_fn_ids and (k != v.__code__.co_name or shift):
                    fn_ext_aliases.setdefault(id(v), []).append((k, shift))
                elif issubclass(type(v), type):
                    for dunder in ("__init__", "__new__"):
                        if type(mem := _mro_member(v, dunder)) is types.FunctionType and id(mem) in all_fn_ids:
                            aliases.setdefault(id(mem), []).append(k)
    prop_getters = {fid: names for fid, names in raw_props.items() if fid not in class_fn_ids and fid not in global_fn_ids}
    dual_props = {fid: names for fid, names in raw_props.items() if fid in class_fn_ids or fid in global_fn_ids}
    bound_methods = {
        name for name in cand_methods - non_inst - free_fn_names
        if all((m := _mro_member(cls, name)) is None or (type(m) is types.FunctionType and id(m) in all_fn_ids) for cls in classes)
    }
    inst_methods = cand_methods - non_inst - _passed_owner_attrs(all_fns)
    fn_names, safe_mod_names = {f.__code__.co_name for f in all_fns}, set()
    for mname, mtypes in mod_callees.items():
        if mname in fn_names:
            continue
        fwds = [m for mt in mtypes if type(m := _mro_member(mt, "forward")) is types.FunctionType and id(m) in all_fn_ids]
        if len(fwds) == len(mtypes) and fwds:
            safe_mod_names.add(mname)
            for f in fwds:
                aliases.setdefault(id(f), []).append(mname)
    return (aliases, fn_ext_aliases, safe_mod_names, bound_methods, inst_methods, method_fn_ids,
            prop_getters, dual_props, bound_globals, native_mut_attrs, store_attrs)


def merge_slot(a: Slot, b: Slot) -> Slot:
    """Sound lattice join of two abstract stack slots at a control-flow merge point."""
    if a == b:
        return a
    if a[1] == "null" and b[1] == "null":
        return NULL_SLOT
    kind = "inplace" if "inplace" in (a[1], b[1]) else (a[1] if a[1] == b[1] else "other")
    name = (a[2] if a[2] == b[2] else ",".join(sorted({*(a[2].split(",") if a[2] is not None else ("?",)),
                                                       *(b[2].split(",") if b[2] is not None else ("?",))})))
    refs = None if (a[4] is None and b[4] is None) else (a[4] or frozenset({_UNK_REF})) | (b[4] or frozenset({_UNK_REF}))
    return (a[0] or b[0], kind, name, a[3] if a[3] == b[3] else None, refs, a[5] or b[5])


def merge_stack(s1: tuple[Slot, ...], s2: tuple[Slot, ...], cap: int) -> tuple[Slot, ...]:
    """Align two stacks from the top and join slotwise, bounded by ``cap``."""
    a, b = s1[-cap:], s2[-cap:]
    n = max(len(a), len(b))
    a, b = (EMPTY_SLOT,) * (n - len(a)) + a, (EMPTY_SLOT,) * (n - len(b)) + b
    return tuple(merge_slot(x, y) for x, y in zip(a, b, strict=True))


def resolve_attr(rec_refs: frozenset[int] | None, attr: str, refs: dict[int, Any]) -> frozenset[int] | None:
    """Resolve an attribute off statically known modules, namespaces, or classes without invoking descriptors."""
    if not rec_refs:
        return None
    out: set[int] = set()
    for rid in rec_refs:
        obj = None if rid == _UNK_REF else refs.get(rid)
        if is_plain_module(obj) or type(obj) is types.SimpleNamespace or type(obj) is argparse.Namespace:
            if attr in (mvars := vars(obj)):
                v = mvars[attr]
                refs[id(v)] = v
                out.add(id(v))
                continue
        elif issubclass(type(obj), type) and (v := _mro_member(obj, attr)) is not None:
            v = v.__func__ if (type(v) is staticmethod or type(v) is classmethod) else v
            refs[id(v)] = v
            out.add(id(v))
            continue
        out.add(_UNK_REF)
    return None if not out or out == {_UNK_REF} else frozenset(out)


def eval_getattr_call(
    top1: Slot, top2: Slot, ordered: list[Slot], refs: dict[int, Any], ro_rope_ids: frozenset[int],
    sources: frozenset[str], container_sources: frozenset[str], native_mut_attrs: frozenset[str],
    bound_methods: frozenset[str], inst_methods: frozenset[str],
) -> tuple[bool, Slot] | None:
    """Resolve ``getattr(obj, 'attr')`` with a literal attribute name into ``(mutates, slot)``."""
    from .vae_decode_stock import eval_attr_load

    fn_slot = top2 if top1[1] == "null" else (top1 if top2[1] == "null" else (top1 if top1[1] is not None else top2))
    if fn_slot[1] != "pure" or fn_slot[2] != "getattr" or len(ordered) < 2 or type(ordered[1][3]) is not str:
        return None
    obj_s, attr = ordered[0], ordered[1][3]
    vrefs = resolve_attr(obj_s[4], attr, refs)
    has_mut = vrefs is not None and any(rid != _UNK_REF and is_native_tensor_mutator(refs[rid], ro_rope_ids) for rid in vrefs)
    val_t, ckind, val_c = eval_attr_load(
        attr, obj_s, False, vrefs, has_mut, sources, container_sources, native_mut_attrs, bound_methods, inst_methods, TAINT_OPS)
    res: Slot = (val_t, ckind, attr, None, vrefs, val_c)
    return (obj_s[0] and is_inplace_attr(attr)), (merge_slot(res, ordered[2]) if len(ordered) >= 3 else res)


def resolve_import(mod_name: str, level: int, package: str | None, refs: dict[int, Any]) -> frozenset[int] | None:
    try:
        resolved = importlib.util.resolve_name("." * level + mod_name, package) if level else mod_name
    except (ImportError, ValueError):
        return None
    if is_plain_module(mod := sys.modules.get(resolved)):
        refs[id(mod)] = mod
        return frozenset({id(mod)})
    return None


def propagate_param_relays(
    param_relays: list[tuple[list[tuple[str, int | str]], set[tuple[str | None, int | str]]]],
    param_mutators: set[tuple[str, int | str]], param_storers: set[tuple[str, int | str]],
    anon_mutators: bool, anon_storers: bool,
) -> None:
    for _ in range(len(param_relays) + 1):
        before = (len(param_mutators), len(param_storers))
        for pkeys, targets in param_relays:
            for dest, anon in ((param_mutators, anon_mutators), (param_storers, anon_storers)):
                if any((t[0] in (None, "?") and anon) or (t[0] is not None and (t[0], t[1]) in dest) for t in targets):
                    dest.update(pkeys)
        if (len(param_mutators), len(param_storers)) == before:
            break


def passed_calls_mutator(
    passed_to: set[tuple[str | None, int | str]], ns: dict[str, Any],
    param_mutators: set[tuple[str, int | str]], anon_mutators: bool,
) -> bool:
    for target_name, slot_key in passed_to:
        if target_name is None or target_name == "?":
            if anon_mutators:
                return True
            continue
        if (target_name, slot_key) in param_mutators:
            return True
        pfx, raw = ("c:", target_name[2:]) if target_name.startswith("c:") else ("", target_name)
        obj = obj.func if type(obj := ns.get(raw)) is functools.partial else obj
        alt = (obj.__code__.co_name if type(obj) is types.FunctionType
               else vars(type)["__name__"].__get__(obj) if issubclass(type(obj), type) else None)
        if alt is not None and (pfx + alt, slot_key) in param_mutators:
            return True
    return False
