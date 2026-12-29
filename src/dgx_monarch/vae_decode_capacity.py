"""Verified consumers of host-local memory information and call evaluation in the decoder graph."""

from __future__ import annotations

import dis
import functools
import sys
import types
from collections.abc import Mapping, Sequence
from typing import Any

from .vae_decode_code import NoCensus, _Reader, unwrapped
from .vae_decode_comprehension import comprehension_cells
from .vae_decode_declarations import is_inplace_attr, is_native_tensor_mutator
from .vae_decode_instructions import instructions_of
from .vae_decode_reads import is_plain_module, reviewed_use
from .vae_decode_stock import is_store_callable
from .vae_decode_taint import (
    _CONTAINER_BUILTIN_IDS,
    _HO_ARG0_NAMES,
    _HO_ARG1_NAMES,
    _HO_ARG2_NAMES,
    _UNK_REF,
    EMPTY_SLOT,
    TAINT_OPS,
    MutSpec,
    Slot,
    ho_cb_pos,
    mro_member,
    non_underscore_call_mutates,
    non_underscore_mut_by_name,
    non_underscore_mut_spec,
)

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


def eval_taint_call(
    top1: Slot, top2: Slot, ordered: list[Slot], knames: tuple[str, ...], *,
    sources: frozenset[str], known_py: frozenset[str], param_escapers: frozenset[tuple[str, int | str]],
    param_c_escapers: frozenset[tuple[str, int | str]] = frozenset(),
    param_storers: frozenset[tuple[str, int | str]] = frozenset(), anon_storers: bool = False,
    safe_output_ids: frozenset[int], ro_rope_ids: frozenset[int], py_under_ids: frozenset[int],
    traced_fn_ids: frozenset[int], allow_quant_linear: bool, refs: dict[int, Any] | None = None,
    store_attrs: frozenset[str] = frozenset(), ho_attrs: Mapping[str, frozenset[int]] | None = None,
    mut_op_attrs: Mapping[str, frozenset[MutSpec]] | None = None,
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
    ho_pos = {p for cn in c_parts for p in ((ho_attrs or {}).get(cn, ()) if ho_attrs else ())}
    mut_specs: set[MutSpec] = set()
    for cn in c_parts:
        ho_pos.add(0) if cn in _HO_ARG0_NAMES else ho_pos.add(1) if cn in _HO_ARG1_NAMES else ho_pos.add(2) if cn in _HO_ARG2_NAMES else None
    if fn_refs is not None and refs is not None:
        for rid in fn_refs:
            if rid in refs:
                if (hp := ho_cb_pos(refs[rid], safe_output_ids)) is not None:
                    ho_pos.add(hp)
                if (ms := non_underscore_mut_spec(refs[rid])) is not None:
                    mut_specs.add(ms)
    if fn_refs is None or refs is None or _UNK_REF in fn_refs:
        for cn in c_parts:
            if mut_op_attrs and cn in mut_op_attrs:
                mut_specs.update(mut_op_attrs[cn])
            if (ms := non_underscore_mut_by_name(cn)) is not None:
                mut_specs.add(ms)
    def _safe_cb(s: Slot) -> bool:
        return (s[4] is not None and bool(s[4])
                and all(rid in safe_output_ids and (refs is None or rid not in refs or non_underscore_mut_spec(refs[rid]) is None) for rid in s[4]))
    if ((fn_t and is_anon) or (any_arg_t and any(cn in ("send", "throw", "asend", "athrow") for cn in c_parts))
            or ((fn_t or any_arg_t) and any(k in ("key", "func", "function") and not _safe_cb(s) for k, s in kw_pairs))
            or (any_arg_t and any(p < 0 or (n_pos > p and not _safe_cb(ordered[p])) for p in ho_pos))
            or ((fn_t or any_arg_t) and mut_specs and non_underscore_call_mutates(mut_specs, fn_t, ordered, n_pos, kw_pairs))):
        mutates = True
    is_store_ref = (fn_refs is not None and refs is not None
                    and any(rid in refs and is_store_callable(refs[rid]) for rid in fn_refs))
    stores = slot_sto or (any_arg_t and not all_safe_ref and (
        is_store_ref or is_anon or any(cn in TAINT_OPS.store_methods or cn in store_attrs for cn in c_parts)))
    is_c_call = (any(cn in TAINT_OPS.container_calls for cn in c_parts)
                 or (fn_refs is not None and bool(fn_refs & _CONTAINER_BUILTIN_IDS)))
    return mutates, call_slots, res_t, res_t and (fn_c or any_arg_c or slot_c_esc or is_c_call or is_anon), stores


def _unwrap_callable_alias(raw: Any) -> tuple[Any, int]:
    """Unwrap staticmethod/classmethod/partial/MethodType/contextmanager/__call__ and return ``(target, pos_shift)``."""
    from .vae_decode_placement import contextmanager_wrapped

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
        elif type(v) is types.FunctionType and (cm := contextmanager_wrapped(v)) is not None:
            v = cm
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


def _is_isinstance_arg2(ns: dict[str, Any], ops: list[dis.Instruction], i: int, j: int, cells: frozenset[str]) -> bool:
    if "isinstance" in ns or j + 1 >= len(ops) or ops[j + 1].opname != "CALL" or ops[j + 1].arg != 2:
        return False
    for k in range(i - 1, max(-1, i - 8), -1):
        if ops[k].opname in ("LOAD_GLOBAL", "LOAD_NAME", "LOAD_FROM_DICT_OR_GLOBALS") and ops[k].argval == "isinstance":
            return True
        if (ops[k].opname not in ("LOAD_FAST", "LOAD_FAST_BORROW", "LOAD_FAST_CHECK", "LOAD_ATTR", "BINARY_SUBSCR", "LOAD_CONST", "LOAD_SMALL_INT")
                and (ops[k].opname, ops[k].argrepr) != ("BINARY_OP", "[]")
                and not (ops[k].opname == "LOAD_DEREF" and ops[k].argval in cells)):
            return False
    return False


def _passed_owner_attrs(all_fns: Sequence[types.FunctionType]) -> set[str]:
    attrs: set[str] = set()
    for fn in all_fns:
        ns, stack = fn.__globals__, [fn.__code__]
        while stack:
            code = stack.pop()
            stack.extend(c for c in code.co_consts if type(c) is types.CodeType)
            ops = [o for o in instructions_of(code) if o.opname not in ("CACHE", "NOP", "EXTENDED_ARG", "PRECALL")]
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
                             else mro_member(v, ops[j].argval) if issubclass(type(v), type) else None)
                    if (is_plain_module(v) or issubclass(type(v), type)) and not _is_isinstance_arg2(ns, ops, i, j, comprehension_cells(code)):
                        attrs.update(vars(v).keys() if is_plain_module(v) else (k for b in vars(type)["__mro__"].__get__(v) for k in vars(type)["__dict__"].__get__(b)))
                    i = j + 1
                    continue
                i += 1
    return attrs


def _constructors(cls: Any) -> list[types.FunctionType]:
    """The Python functions that a call of ``cls`` hands its arguments to. Python keeps ``__new__`` as a staticmethod."""
    found = [mro_member(cls, "__init__"), mro_member(cls, "__new__")]
    return [fn for fn in (f.__func__ if type(f) is staticmethod else f for f in found) if type(fn) is types.FunctionType]


def collect_callee_aliases(
    classes: Sequence[type], mod_callees: dict[str, set[type]], all_fns: Sequence[types.FunctionType],
    g_bufs: frozenset[str], ro_rope_ids: frozenset[int] = frozenset(), safe_ids: frozenset[int] = frozenset(),
) -> tuple[Any, ...]:
    """Map constructors, function/class aliases, module forwards, methods, properties, globals, and native mutators/storers."""
    from .vae_decode_placement import contextmanager_wrapped

    aliases, fn_ext_aliases, raw_props = dict[int, list[str]](), dict[int, list[tuple[str, int]]](), dict[int, set[str]]()
    ho_attrs, mut_op_attrs = dict[str, set[int]](), dict[str, set[MutSpec]]()
    all_fn_ids, non_inst = {id(f) for f in all_fns}, set(mod_callees) | set(g_bufs)
    class_fn_ids, method_fn_ids, native_mut_attrs, store_attrs = set[int](), set[int](), set[str](), set[str]()
    cand_methods: set[str] = set()
    for cls in classes:
        for name, item in vars(type)["__dict__"].__get__(cls).items():
            if is_native_tensor_mutator(item, ro_rope_ids) or id(item) in ro_rope_ids:
                native_mut_attrs.add(name)
            if is_store_callable(item):
                store_attrs.add(name)
            if (hp := ho_cb_pos(item, safe_ids)) is not None:
                ho_attrs.setdefault(name, set()).add(hp)
            if (ms := non_underscore_mut_spec(item)) is not None:
                mut_op_attrs.setdefault(name, set()).add(ms)
            if type(item) is types.FunctionType:
                cm_fn = contextmanager_wrapped(item)
                raw_fn = cm_fn or item
                class_fn_ids.add(id(raw_fn))
                if not name.startswith("__"):
                    method_fn_ids.add(id(raw_fn))
                    (non_inst if cm_fn is not None else cand_methods).add(name)
                if id(raw_fn) in all_fn_ids and name != raw_fn.__code__.co_name:
                    fn_ext_aliases.setdefault(id(raw_fn), []).append((name, 0))
            elif type(item) is property and type(item.fget) is types.FunctionType:
                raw_props.setdefault(id(item.fget), set()).add(name)
                non_inst.add(name)
                if name != item.fget.__code__.co_name:
                    fn_ext_aliases.setdefault(id(item.fget), []).append((name, 0))
            else:
                if not name.startswith("__"):
                    non_inst.add(name)
                inner, shift = _unwrap_callable_alias(item)
                if type(inner) is types.FunctionType and id(inner) in all_fn_ids and (name != inner.__code__.co_name or shift):
                    fn_ext_aliases.setdefault(id(inner), []).append((name, shift))
                elif issubclass(type(inner), type):
                    for mem in _constructors(inner):
                        if id(mem) in all_fn_ids:
                            aliases.setdefault(id(mem), []).append(name)
        for member in _constructors(cls):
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
        non_inst.update(op.argval for op in instructions_of(fn.__code__) if op.opname == "STORE_ATTR" and type(op.argval) is str)
        for ns in (fn.__globals__, *(vars(m) for m in fn.__globals__.values() if is_plain_module(m))):
            if id(ns) in seen_ns:
                continue
            seen_ns.add(id(ns))
            for k, raw in ns.items():
                v, shift = _unwrap_callable_alias(raw)
                if type(v) is types.FunctionType and id(v) in all_fn_ids and (k != v.__code__.co_name or shift):
                    fn_ext_aliases.setdefault(id(v), []).append((k, shift))
                elif issubclass(type(v), type):
                    for mem in _constructors(v):
                        if id(mem) in all_fn_ids:
                            aliases.setdefault(id(mem), []).append(k)
    prop_getters = {fid: names for fid, names in raw_props.items() if fid not in class_fn_ids and fid not in global_fn_ids}
    dual_props = {fid: names for fid, names in raw_props.items() if fid in class_fn_ids or fid in global_fn_ids}
    bound_methods = {
        name for name in cand_methods - non_inst - free_fn_names
        if all((m := mro_member(cls, name)) is None or (type(m) is types.FunctionType and id(m) in all_fn_ids) for cls in classes)
    }
    inst_methods = cand_methods - non_inst - _passed_owner_attrs(all_fns)
    fn_names, safe_mod_names = {f.__code__.co_name for f in all_fns}, set()
    for mname, mtypes in mod_callees.items():
        if mname in fn_names:
            continue
        fwds = [m for mt in mtypes if type(m := mro_member(mt, "forward")) is types.FunctionType and id(m) in all_fn_ids]
        if len(fwds) == len(mtypes) and fwds:
            safe_mod_names.add(mname)
            for f in fwds:
                aliases.setdefault(id(f), []).append(mname)
    return (aliases, fn_ext_aliases, safe_mod_names, bound_methods, inst_methods, method_fn_ids,
            prop_getters, dual_props, bound_globals, native_mut_attrs, store_attrs,
            {k: frozenset(v) for k, v in ho_attrs.items()}, {k: frozenset(v) for k, v in mut_op_attrs.items()})


_ASYNC_FLAGS = 0x80 | 0x100 | 0x200
_TORCH_DISPATCH_HOOKS = ("__torch_function__", "__torch_dispatch__")


def check_async_and_dispatch(
    all_fns: Sequence[types.FunctionType], all_classes: Sequence[type], nested: Any,
) -> None:
    """Reject coroutine or async-generator code and custom torch dispatch hooks on non-library classes."""
    from .vae_decode_classes import _LIBRARY_CLASSES, is_canonical_outside
    from .vae_decode_code import canonical
    from .vae_decode_instructions import refuse_a_class_made_here

    for fn in all_fns:
        for code in nested(fn.__code__):
            if code.co_flags & _ASYNC_FLAGS:
                raise NoCensus("the decoder uses coroutine or async-generator code")
            if (code.co_name in _TORCH_DISPATCH_HOOKS or any(h in code.co_names for h in _TORCH_DISPATCH_HOOKS)
                    or any(type(c) is str and c in _TORCH_DISPATCH_HOOKS for c in code.co_consts)):
                raise NoCensus("the decoder defines a custom torch dispatch hook")
    for fn in all_fns:
        for code in nested(fn.__code__):
            refuse_a_class_made_here(code)
    for cls in all_classes:
        if is_canonical_outside(cls) or canonical(cls, _LIBRARY_CLASSES):
            continue
        for base in vars(type)["__mro__"].__get__(cls):
            if is_canonical_outside(base) or canonical(base, _LIBRARY_CLASSES):
                continue
            bdict = vars(type)["__dict__"].__get__(base)
            if any(h in bdict for h in _TORCH_DISPATCH_HOOKS):
                raise NoCensus("the decoder defines a custom torch dispatch hook")
