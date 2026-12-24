"""Compare the small nonpersistent buffers omitted by state_dict, on every census."""
from __future__ import annotations

import builtins
import dis
import hashlib
import sys
import types
from collections import deque
from collections.abc import Mapping, Sequence
from typing import Any

from .vae_decode_capacity import collect_callee_aliases, eval_taint_call, param_keys
from .vae_decode_code import NoCensus, _Reader
from .vae_decode_declarations import canonical_safe_callables, is_inplace_attr, is_native_tensor_mutator
from .vae_decode_instructions import step
from .vae_decode_stock import buffer_fits as _fits
from .vae_decode_stock import buffer_index, callable_slot_name, code_has_tensor_write, eval_attr_load
from .vae_decode_taint import (
    _UNK_REF,
    EMPTY_SLOT,
    FALSE_CONST,
    NULL_SLOT,
    TAINT_OPS,
    MutSpec,
    Slot,
    eval_getattr_call,
    merge_stack,
    non_underscore_mut_spec,
    passed_calls_mutator,
    propagate_param_relays,
    resolve_attr,
    resolve_import,
)

# Each buffer fits a bounded transfer, charging repeated registrations and validating first.
_CHUNK, _TOTAL, _COUNT = 64 * 1024, 2 * 1024 * 1024, 256


def _read(tensor: Any, size: int) -> bytes:
    import torch

    raw = tensor.detach().clone(memory_format=torch.contiguous_format).reshape(-1).view(torch.uint8).cpu().numpy().tobytes()
    if len(raw) != size:
        raise NoCensus("a decoder buffer did not yield the expected number of bytes")
    return raw


def proof(entries: list[tuple[int, str, str, Any]]) -> str:
    """Frame each registration and its logical bytes in module traversal order."""
    import torch
    from torch.overrides import _get_current_function_mode_stack
    from torch.utils._python_dispatch import _get_current_dispatch_mode_stack

    if (len(entries) > _COUNT or _get_current_function_mode_stack() or _get_current_dispatch_mode_stack()):
        raise NoCensus("too many decoder buffers or an active tensor override")
    objects, storages, remaining, plan = (
        dict[int, tuple[int, Any]](), dict[int, tuple[int, Any]](), _TOTAL, list[tuple[Any, Any, int]]())
    for index, path, name, value in entries:
        position = (index, path, name)
        if value is None:
            plan.append(((position, None), None, 0))
            continue
        if (type(value) is not torch.Tensor or value.layout is not torch.strided or value.is_nested
                or value.device.type not in ("cpu", "cuda") or value.is_quantized or value.is_conj()
                or value.is_neg() or vars(value)):
            raise NoCensus("an unsupported nonpersistent decoder buffer cannot be compared")
        shape, stride = tuple(value.shape), tuple(value.stride())
        if (len(shape) > 8 or any(type(n) is not int or n > _CHUNK for n in shape)
                or any(type(n) is not int or n < 0 for n in stride)):
            raise NoCensus("a nonpersistent decoder buffer has an unsupported shape or stride")
        offset, width = value.storage_offset(), value.element_size()
        if type(offset) is not int or offset < 0 or type(width) is not int or width <= 0:
            raise NoCensus("a decoder buffer has an unsupported offset or element size")
        size = value.numel() * width
        remaining -= size
        if size > _CHUNK or remaining < 0:
            raise NoCensus("nonpersistent decoder buffers exceed the comparison budget")
        storage = value.untyped_storage()
        if type(storage) is not torch.UntypedStorage or not _fits(shape, stride, offset, width, storage.nbytes()):
            raise NoCensus("a decoder buffer has unsupported storage or view")
        # An expanded view counts as the copy that placing it on the GPU makes of it, on either side.
        stride = tuple(torch.empty_like(value, device="meta").stride())
        metadata = (position, "torch.Tensor", buffer_index(objects, value), buffer_index(storages, storage),
                    str(value.dtype), shape, "strided", stride, offset, size)
        plan.append((metadata, value, size))
    digest = hashlib.sha256()
    for metadata, value, size in plan:
        digest.update(ascii(metadata).encode() + b"\0")
        if size:
            digest.update(_read(value, size))
    return digest.hexdigest()


def _trace_taint(
    code: types.CodeType, ops: list[dis.Instruction], sources: frozenset[str], *,
    initial_locals: frozenset[str] = frozenset(), initial_containers: frozenset[str] = frozenset(),
    container_sources: frozenset[str] = frozenset(), known_py: frozenset[str] = frozenset(),
    param_escapers: frozenset[tuple[str, int | str]] = frozenset(),
    param_c_escapers: frozenset[tuple[str, int | str]] = frozenset(),
    param_storers: frozenset[tuple[str, int | str]] = frozenset(), anon_storers: bool = False,
    bound_methods: frozenset[str] = frozenset(), inst_methods: frozenset[str] = frozenset(),
    bound_globals: frozenset[str] = frozenset(), self_local: str | None = None,
    safe_output_ids: frozenset[int] = frozenset(), ro_rope_ids: frozenset[int] = frozenset(),
    py_under_ids: frozenset[int] = frozenset(), traced_fn_ids: frozenset[int] = frozenset(),
    native_mut_attrs: frozenset[str] = frozenset(), store_attrs: frozenset[str] = frozenset(),
    ho_attrs: Mapping[str, frozenset[int]] | None = None, mut_op_attrs: Mapping[str, frozenset[MutSpec]] | None = None,
    fn_globals: dict[str, Any] | None = None, canonical_builtins: bool = False, fn_args: dict[str, Any] | None = None,
    allow_quant_linear: bool = False,
) -> tuple[bool, set[tuple[str | None, int | str]], bool, bool, bool]:
    """CFG worklist returning ``(mutates, passed_to, returns, stores, returns_c)``."""
    if not ops:
        return False, set(), False, False, False
    refs: dict[int, Any] = {}
    tainted_locals, inplace_locals, container_locals = set(initial_locals), set[str](), set(initial_containers)
    is_code = type(code) is types.CodeType
    if self_local is not None and any(
        (op.opname in ("STORE_FAST", "STORE_FAST_MAYBE_NULL") and op.argval == self_local)
        or (op.opname in ("STORE_FAST_STORE_FAST", "STORE_FAST_LOAD_FAST") and type(op.argval) is tuple
            and self_local in (op.argval if op.opname == "STORE_FAST_STORE_FAST" else (op.argval[0],)))
        for op in ops
    ):
        self_local = None
    n_p = code.co_argcount + code.co_kwonlyargcount + bool(code.co_flags & 0x04) + bool(code.co_flags & 0x08) if is_code else 0
    local_names: dict[str, set[str]] = {p: {"?"} for p in (code.co_varnames[:n_p] if is_code else ()) if p != self_local}
    local_refs: dict[str, set[int]] = {}
    freevars = set(code.co_freevars) if is_code else set()
    for k, v in (fn_args or {}).items():
        refs[id(v)] = v
        local_refs.setdefault(k, set()).add(id(v))
        if (vname := callable_slot_name(v)) is not None:
            local_names.setdefault(k, set()).add(vname)
        if k not in freevars:
            local_refs[k].add(_UNK_REF)

    def _reg(obj: Any) -> frozenset[int]:
        refs[id(obj)] = obj
        return frozenset({id(obj)})

    def _has_mut(rset: frozenset[int] | None) -> bool:
        return rset is not None and any(rid != _UNK_REF and is_native_tensor_mutator(refs[rid], ro_rope_ids) for rid in rset)

    def _load_var(vs: str) -> Slot:
        lnames, rraw = local_names.get(vs), local_refs.get(vs)
        lrefs = None if not rraw or rraw == {_UNK_REF} else frozenset(rraw)
        is_imp = vs in inplace_locals or _has_mut(lrefs) or bool(lnames and lnames & native_mut_attrs)
        has_named = bool(lnames and lnames != {"?"})
        lk = "inplace" if is_imp else "other" if has_named else "self" if vs == self_local else None
        return (vs in tainted_locals, lk, ",".join(sorted(lnames)) if has_named and lnames is not None else None, None, lrefs, vs in container_locals)

    off_to_idx = {op.offset: i for i, op in enumerate(ops)}
    exc_entries = getattr(dis.Bytecode(code), "exception_entries", ()) if type(code) is types.CodeType else ()
    cap = max((code.co_stacksize if type(code) is types.CodeType else 32) + 8, 64)
    max_outer = max((len(code.co_varnames) if type(code) is types.CodeType else 8) * 2 + 8, 24)
    max_steps, b_ns = max(len(ops) * 32, 2048), (vars(builtins) if canonical_builtins else {})
    pure_builtin_ids = frozenset({id(b_ns[k]) for k in TAINT_OPS.pure_calls if k in b_ns})
    pkg = fn_globals.get("__package__") if fn_globals is not None and type(fn_globals.get("__package__")) is str else None
    mutates = returns = stores = returns_c = False
    passed_to, in_state = set[tuple[str | None, int | str]](), dict[int, tuple[tuple[Slot, ...], tuple[str, ...]]]()
    work, in_work = deque[int](), set[int]()

    def _push(target: int, st: list[Slot], kw: tuple[str, ...]) -> None:
        if not (0 <= target < len(ops)):
            return
        nt, prev = tuple(st[-cap:]), in_state.get(target)
        merged = (nt, kw) if prev is None else (merge_stack(prev[0], nt, cap), kw if prev[1] == kw else (prev[1] or kw))
        if merged != prev:
            in_state[target] = merged
            if target not in in_work:
                in_work.add(target)
                work.append(target)

    for _ in range(max_outer):
        before = (len(tainted_locals), len(inplace_locals), len(container_locals),
                  sum(len(v) for v in local_names.values()), sum(len(v) for v in local_refs.values()))
        in_state.clear()
        in_state[0], steps = ((), ()), 0
        work, in_work = deque([0]), {0}

        while work:
            steps += 1
            if steps > max_steps:
                return True, passed_to, True, True, True
            idx = work.popleft()
            in_work.discard(idx)
            op = ops[idx]
            st_in, kw_names = in_state[idx]
            stk = list(st_in)
            for entry in exc_entries:
                if entry.start <= op.offset < entry.end and entry.target in off_to_idx:
                    pad = max(0, entry.depth - len(stk)) + 1 + int(entry.lasti)
                    _push(off_to_idx[entry.target], [*stk[:entry.depth], *([EMPTY_SLOT] * pad)], ())
            nm, av = op.opname, op.argval
            if nm in ("CACHE", "NOP", "EXTENDED_ARG", "RESUME", "PRECALL"):
                _push(idx + 1, stk, kw_names)
                continue
            if nm == "PUSH_NULL":
                stk.append(NULL_SLOT)
            elif nm == "LOAD_CONST":
                kt: int | str | tuple[str | None, ...] | None = (
                    (None,) if av is None else FALSE_CONST if av is False else av if type(av) is int or type(av) is str
                    else tuple(str(x) for x in av) if type(av) is tuple and all(type(x) is str for x in av) else None)
                stk.append((False, None, None, kt, None, False))
            elif nm == "KW_NAMES":
                kval = code.co_consts[op.arg] if op.arg is not None and 0 <= op.arg < len(code.co_consts) else av
                kw_names = tuple(str(x) for x in kval) if type(kval) is tuple else ()
            elif nm in ("LOAD_FAST", "LOAD_FAST_BORROW", "LOAD_FAST_CHECK", "LOAD_FAST_AND_CLEAR",
                        "LOAD_FAST_LOAD_FAST", "LOAD_FAST_BORROW_LOAD_FAST_BORROW",
                        "LOAD_DEREF", "LOAD_CLASSDEREF", "LOAD_FROM_DICT_OR_DEREF"):
                if nm == "LOAD_FROM_DICT_OR_DEREF" and stk:
                    stk.pop()
                stk.extend(_load_var(str(v)) for v in (av if type(av) is tuple else (av,)))
            elif nm in ("STORE_FAST", "STORE_FAST_MAYBE_NULL", "STORE_FAST_STORE_FAST", "STORE_FAST_LOAD_FAST"):
                targets = (av[0],) if nm == "STORE_FAST_LOAD_FAST" and type(av) is tuple else (
                    av if nm == "STORE_FAST_STORE_FAST" and type(av) is tuple else (av,))
                for v in targets:
                    if stk:
                        slot, vs = stk.pop(), str(v)
                        if slot[0]:
                            tainted_locals.add(vs)
                            if slot[5]:
                                container_locals.add(vs)
                        if slot[1] == "inplace":
                            inplace_locals.add(vs)
                        local_names.setdefault(vs, set()).update(slot[2].split(",") if slot[2] is not None else ("?",))
                        local_refs.setdefault(vs, set()).update(slot[4] if slot[4] is not None else (_UNK_REF,))
                if nm == "STORE_FAST_LOAD_FAST" and type(av) is tuple:
                    stk.append(_load_var(str(av[1])))
            elif nm in ("LOAD_GLOBAL", "LOAD_NAME", "LOAD_FROM_DICT_OR_GLOBALS"):
                if nm == "LOAD_FROM_DICT_OR_GLOBALS" and stk:
                    stk.pop()
                rset = (_reg(fn_globals[av]) if fn_globals is not None and av in fn_globals
                        else _reg(b_ns[av]) if av in b_ns else None)
                is_pure_b = (rset is not None and all(rid in pure_builtin_ids for rid in rset)) or (
                    fn_globals is None and av in TAINT_OPS.pure_calls)
                kind = ("inplace" if _has_mut(rset) else "pure" if is_pure_b
                        else "other" if av in bound_globals else "global")
                gslot: Slot = (False, kind, str(av), None, rset, False)
                if nm == "LOAD_GLOBAL" and op.arg is not None and (op.arg & 1):
                    stk.extend((gslot, NULL_SLOT) if sys.version_info >= (3, 13) else (NULL_SLOT, gslot))
                else:
                    stk.append(gslot)
            elif nm == "IMPORT_NAME":
                if stk:
                    stk.pop()
                lvl_s = stk.pop() if stk else EMPTY_SLOT
                stk.append((False, "other", str(av), None, resolve_import(str(av), lvl_s[3] if type(lvl_s[3]) is int else 0, pkg, refs), False))
            elif nm == "IMPORT_FROM":
                aref = resolve_attr((stk[-1] if stk else EMPTY_SLOT)[4], str(av), refs)
                stk.append((False, "inplace" if _has_mut(aref) else "other", str(av), None, aref, False))
            elif nm in ("LOAD_ATTR", "LOAD_METHOD", "LOAD_SUPER_ATTR"):
                is_super = nm == "LOAD_SUPER_ATTR"
                if is_super:
                    del stk[max(0, len(stk) - 3):]
                    rec_slot = EMPTY_SLOT
                else:
                    rec_slot = stk.pop() if stk else EMPTY_SLOT
                rec_t, rec_c = rec_slot[0], rec_slot[5]
                if rec_t and is_inplace_attr(av):
                    mutates = True
                push_self = (nm == "LOAD_METHOD") or (
                    nm == "LOAD_ATTR" and sys.version_info >= (3, 12) and op.arg is not None and bool(op.arg & 1))
                if av == "__call__" and not is_super:
                    stk.append((rec_slot[0], rec_slot[1], rec_slot[2], None, rec_slot[4], rec_slot[5]))
                    if push_self:
                        stk.append(NULL_SLOT)
                else:
                    vrefs = None if is_super else resolve_attr(rec_slot[4], str(av), refs)
                    val_t, ckind, val_c = eval_attr_load(
                        av, rec_slot, push_self, vrefs, _has_mut(vrefs), sources, container_sources,
                        native_mut_attrs, bound_methods, inst_methods, TAINT_OPS)
                    stk.append((val_t, ckind, str(av), None, vrefs, val_c))
                    if push_self:
                        stk.append((rec_t, None, None, None, None, rec_c))
            elif nm in ("STORE_SUBSCR", "DELETE_SUBSCR", "STORE_SLICE", "DELETE_SLICE"):
                del stk[max(0, len(stk) - (2 if nm in ("STORE_SLICE", "DELETE_SLICE") else 1)):]
                if (stk.pop() if stk else EMPTY_SLOT)[0]:
                    mutates = True
                if nm in ("STORE_SUBSCR", "STORE_SLICE") and stk and stk.pop()[0]:
                    stores = True
            elif nm in ("BINARY_SUBSCR", "BINARY_SLICE"):
                del stk[max(0, len(stk) - (2 if nm == "BINARY_SLICE" else 1)):]
                b_slot = stk.pop() if stk else EMPTY_SLOT
                stk.append((b_slot[0], None, None, None, None, b_slot[5]))
            elif nm == "BINARY_OP":
                rhs, lhs = (stk.pop() if stk else EMPTY_SLOT), (stk.pop() if stk else EMPTY_SLOT)
                is_c = (lhs[0] and lhs[5]) or (rhs[0] and rhs[5])
                if str(op.argrepr).endswith("="):
                    mutates, stores = mutates or lhs[0], stores or (rhs[0] and rhs[5])
                    stk.append((lhs[0] or is_c, None, None, None, None, is_c))
                else:
                    stk.append((True, None, None, None, None, True) if is_c else EMPTY_SLOT)
            elif nm.startswith("INPLACE_"):
                rhs, lhs = (stk.pop() if stk else EMPTY_SLOT), (stk.pop() if stk else EMPTY_SLOT)
                is_c = (lhs[0] and lhs[5]) or (rhs[0] and rhs[5])
                mutates, stores = mutates or lhs[0], stores or (rhs[0] and rhs[5])
                stk.append((lhs[0] or is_c, None, None, None, None, is_c))
            elif nm in ("STORE_ATTR", "STORE_GLOBAL", "STORE_DEREF"):
                if nm == "STORE_ATTR" and stk:
                    stk.pop()
                if stk and stk.pop()[0]:
                    stores = True
            elif nm == "YIELD_VALUE":
                rv = stk.pop() if stk else EMPTY_SLOT
                returns, returns_c = returns or rv[0], returns_c or (rv[0] and rv[5])
                stk.append(EMPTY_SLOT)
            elif nm in ("RETURN_VALUE", "RETURN_CONST", "RAISE_VARARGS", "RERAISE"):
                if nm == "RETURN_VALUE" and stk:
                    rv = stk.pop()
                    returns, returns_c = returns or rv[0], returns_c or (rv[0] and rv[5])
                continue
            elif nm in TAINT_OPS.uncond_jumps:
                if type(av) is int and av in off_to_idx:
                    _push(off_to_idx[av], stk, kw_names)
                continue
            elif nm in TAINT_OPS.pop_jumps:
                del stk[max(0, len(stk) - (2 if nm == "JUMP_IF_NOT_EXC_MATCH" else 1)):]
                _push(idx + 1, stk, kw_names)
                if type(av) is int and av in off_to_idx:
                    _push(off_to_idx[av], stk, kw_names)
                continue
            elif nm in TAINT_OPS.or_pop_jumps:
                if type(av) is int and av in off_to_idx:
                    _push(off_to_idx[av], stk, kw_names)
                _push(idx + 1, stk[:-1], kw_names)
                continue
            elif nm == "FOR_ITER":
                it_s = stk[-1] if stk else EMPTY_SLOT
                _push(idx + 1, [*stk, (it_s[0], None, None, None, None, it_s[5])], kw_names)
                if type(av) is int and av in off_to_idx:
                    try:
                        eff_j = dis.stack_effect(op.opcode, op.arg, jump=True) if op.opcode else (1 if sys.version_info >= (3, 12) else -1)
                    except ValueError:
                        eff_j = 1 if sys.version_info >= (3, 12) else -1
                    _push(off_to_idx[av], stk[:max(0, len(stk) + eff_j)] if eff_j < 0 else [*stk, *([EMPTY_SLOT] * eff_j)], kw_names)
                continue
            elif nm == "SEND":
                if len(stk) >= 2 and stk[-2][0]:
                    returns, returns_c = True, returns_c or stk[-2][5]
                _push(idx + 1, stk, kw_names)
                if type(av) is int and av in off_to_idx:
                    _push(off_to_idx[av], stk[:-1], kw_names)
                continue
            elif nm in ("CALL", "CALL_KW"):
                kraw = stk.pop()[3] if nm == "CALL_KW" and stk else kw_names
                kw_names, ordered = (), list(reversed([stk.pop() if stk else EMPTY_SLOT for _ in range(int(op.arg or 0))]))
                top2, top1 = (stk.pop() if stk else EMPTY_SLOT), (stk.pop() if stk else EMPTY_SLOT)
                if (ga := eval_getattr_call(top1, top2, ordered, refs, ro_rope_ids, sources, container_sources,
                                            native_mut_attrs, bound_methods, inst_methods)) is not None:
                    mutates = mutates or ga[0]
                    stk.append(ga[1])
                else:
                    c_mut, c_slots, res_t, res_c, c_sto = eval_taint_call(
                        top1, top2, ordered, tuple(x for x in kraw if type(x) is str) if type(kraw) is tuple else (),
                        sources=sources, known_py=known_py, param_escapers=param_escapers, param_c_escapers=param_c_escapers,
                        param_storers=param_storers, anon_storers=anon_storers, safe_output_ids=safe_output_ids,
                        ro_rope_ids=ro_rope_ids, py_under_ids=py_under_ids, traced_fn_ids=traced_fn_ids,
                        allow_quant_linear=allow_quant_linear, refs=refs, store_attrs=store_attrs, ho_attrs=ho_attrs, mut_op_attrs=mut_op_attrs)
                    mutates, stores = mutates or c_mut, stores or c_sto
                    passed_to.update(c_slots)
                    stk.append((res_t, None, None, None, None, res_c))
            elif nm == "CALL_FUNCTION_EX":
                kw_t = stk.pop()[0] if (op.arg and (op.arg & 1) and stk) else False
                pos_t = stk.pop()[0] if stk else False
                top2, top1 = (stk.pop() if stk else EMPTY_SLOT), (stk.pop() if stk else EMPTY_SLOT)
                fn_slot = top2 if top1[1] == "null" else (top1 if top2[1] == "null" else (top1 if top1[1] is not None else top2))
                any_t = kw_t or pos_t or top1[0] or top2[0]
                if any_t and fn_slot[1] != "pure":
                    mutates = True
                stk.append((any_t, None, None, None, None, any_t))
            else:
                step(nm, op, stk, EMPTY_SLOT)
            _push(idx + 1, stk, kw_names)
        after = (len(tainted_locals), len(inplace_locals), len(container_locals),
                 sum(len(v) for v in local_names.values()), sum(len(v) for v in local_refs.values()))
        if after == before:
            break
    else:
        return True, passed_to, True, True, True
    return mutates, passed_to, returns, stores, returns_c


_INFRA_MODULES = frozenset({"comfy.model_management", "comfy.ops", "comfy.utils", "comfy_aimdo"})


def check_tensor_state(
    all_fns: Sequence[types.FunctionType], inactive: set[types.FunctionType], active_inits: Any, dead_methods: Any,
    g_bufs: frozenset[str], classes: Sequence[type], mod_callees: dict[str, set[type]],
    reviewed_use: Any, has_mutator: Any, nested: Any,
) -> frozenset[str]:
    """Reject in-place mutations or unchecked escapes of registered decoder buffers and parameters."""
    from .vae_decode_reads import is_container_mutator, is_plain_module, walk_values
    from .vae_decode_state import _arguments

    safe_ids, ro_rope_ids, py_under_ids = canonical_safe_callables()
    (fn_aliases, fn_ext_aliases, safe_mod_names, b_methods, i_methods, m_ids, prop_getters,
     dual_props, b_globals, native_mut_attrs, store_attrs, ho_attrs, mut_op_attrs) = collect_callee_aliases(
        classes, mod_callees, all_fns, g_bufs, ro_rope_ids, safe_ids)
    ops_vars = vars(ops_mod) if is_plain_module(ops_mod := sys.modules.get("comfy.ops")) else None
    t_kw: dict[str, Any] = {
        "bound_methods": frozenset(b_methods), "inst_methods": frozenset(i_methods), "bound_globals": frozenset(b_globals),
        "safe_output_ids": safe_ids, "ro_rope_ids": ro_rope_ids, "py_under_ids": py_under_ids,
        "native_mut_attrs": frozenset(native_mut_attrs), "store_attrs": frozenset(store_attrs),
        "ho_attrs": ho_attrs, "mut_op_attrs": mut_op_attrs,
    }
    def native_mut_chk(v: Any) -> bool:
        return is_native_tensor_mutator(v, ro_rope_ids) or id(v) in ro_rope_ids
    cls_has_native_mut = bool(native_mut_attrs) or any(
        walk_values(list(vars(type)["__dict__"].__get__(c).values()), native_mut_chk) for c in classes)
    any_writer, anon_mutators, anon_storers = cls_has_native_mut or bool(mut_op_attrs), cls_has_native_mut, False
    param_mutators, param_escapers, param_c_escapers, param_storers = (set[tuple[str, int | str]]() for _ in range(4))
    param_jobs, live_codes, traced_ids = list[tuple[Any, ...]](), list[tuple[Any, ...]](), set[int]()
    for fn in all_fns:
        fn_mod = str(fn.__globals__.get("__name__", ""))
        if reviewed_use(fn, fn_mod) or fn in dead_methods or (fn in inactive and fn not in active_inits and fn.__code__.co_name == "__init__"):
            continue
        fn_mut, fn_native_mut = has_mutator(fn, is_container_mutator), has_mutator(fn, native_mut_chk)
        is_infra = fn_mod in _INFRA_MODULES or fn_mod.startswith("comfy_aimdo.")
        is_torch_mod = (fn_mod.startswith("torch.") and type(sys.modules.get(fn_mod)) is types.ModuleType
                        and vars(sys.modules[fn_mod]) is fn.__globals__)
        if not is_infra and not is_torch_mod and fn_native_mut:
            any_writer = anon_mutators = True
        elif not is_infra and not is_torch_mod and has_mutator(fn, lambda v: non_underscore_mut_spec(v) is not None):
            any_writer = True
        if is_torch_mod and id(fn) in safe_ids:
            continue
        traced_ids.add(id(fn))
        allow_ql = ops_vars is not None and fn.__globals__ is ops_vars and fn.__code__.co_name in ("_try_quantized_linear_input_act", "linear_input_act")
        cnames, fnames, fargs, cb = fn_aliases.get(id(fn), []), fn_ext_aliases.get(id(fn), []), _arguments(fn), _Reader.canonical_builtins(fn)
        all_c = [(c, list(dis.get_instructions(c))) for c in nested(fn.__code__)]
        ops_by_code = dict(all_c)
        for code, ops in all_c:
            sub_c = [(sc, ops_by_code[sc]) for sc in nested(code) if sc is not code and sc in ops_by_code]
            s_loc = code.co_varnames[0] if (code is fn.__code__ and id(fn) in m_ids and code.co_argcount >= 1) else None
            if not is_infra and not is_torch_mod and (fn_mut or code_has_tensor_write(code, ops)):
                any_writer = True
            param_jobs.append((fn, code, ops, sub_c, s_loc, fargs, cb, allow_ql, fn_mut, is_infra, is_torch_mod, cnames, fnames))
            if not is_torch_mod:
                live_codes.append((fn, code, ops, s_loc, fargs, cb, allow_ql))
    known_py, traced_frozen = frozenset(safe_mod_names), frozenset(traced_ids)
    for _ in range(max(len(param_jobs) + 4, 16)):
        before = (len(param_mutators), len(param_escapers), len(param_c_escapers), len(param_storers), anon_mutators, anon_storers)
        esc_f, cesc_f, sto_f = frozenset(param_escapers), frozenset(param_c_escapers), frozenset(param_storers)
        param_relays: list[tuple[list[tuple[str, int | str]], set[tuple[str | None, int | str]]]] = []
        for fn, code, ops, sub_c, s_loc, fargs, cb, allow_ql, fn_mut, is_infra, is_torch_mod, cnames, fnames in param_jobs:
            kw_end = code.co_argcount + code.co_kwonlyargcount
            n_params = kw_end + bool(code.co_flags & 0x04) + bool(code.co_flags & 0x08)
            for p_idx, p_name in enumerate(code.co_varnames[:n_params]):
                pkeys = param_keys(code, p_idx, p_name, cnames if code is fn.__code__ else [],
                                   is_method=code is fn.__code__ and id(fn) in m_ids, fn_alias_names=fnames if code is fn.__code__ else ())
                runs = [(pkeys, frozenset((p_name,)) if p_idx >= kw_end else frozenset())]
                if p_idx < kw_end:
                    runs.append(([("c:" + k[0], k[1]) for k in pkeys], frozenset((p_name,))))
                for keys, init_c in runs:
                    p_kw = dict(initial_locals=frozenset((p_name,)), initial_containers=init_c, known_py=known_py, param_escapers=esc_f,
                                param_c_escapers=cesc_f, param_storers=sto_f, anon_storers=anon_storers, traced_fn_ids=traced_frozen,
                                fn_globals=fn.__globals__, canonical_builtins=cb, fn_args=fargs, allow_quant_linear=allow_ql, **t_kw)
                    r_mut, r_to, r_ret, r_sto, r_ret_c = _trace_taint(code, ops, frozenset(), self_local=s_loc, **p_kw)
                    for sc, so in sub_c:
                        if p_name in sc.co_freevars:
                            sm, st, sr, ss, src = _trace_taint(sc, so, frozenset(), self_local=None, **p_kw)
                            r_mut, r_ret, r_sto, r_ret_c = r_mut or sm, r_ret or sr, r_sto or ss, r_ret_c or src
                            r_to.update(st)
                    param_escapers.update(keys if r_ret else ())
                    param_c_escapers.update(keys if r_ret_c else ())
                    if r_sto or passed_calls_mutator(r_to, fn.__globals__, param_storers, anon_storers):
                        param_storers.update(keys)
                        anon_storers = anon_storers or (not is_infra and not is_torch_mod)
                    if fn_mut or r_mut or passed_calls_mutator(r_to, fn.__globals__, param_mutators, anon_mutators):
                        param_mutators.update(keys)
                        anon_mutators = anon_mutators or (not is_infra and not is_torch_mod)
                    param_relays.append((keys, r_to)) if r_to else None
        propagate_param_relays(param_relays, param_mutators, param_storers, anon_mutators, anon_storers)
        if (len(param_mutators), len(param_escapers), len(param_c_escapers), len(param_storers), anon_mutators, anon_storers) == before:
            break
    else:
        raise NoCensus("the decoder has an unverified buffer use")
    esc_frozen, cesc_frozen, sto_frozen = frozenset(param_escapers), frozenset(param_c_escapers), frozenset(param_storers)
    sources, c_sources = set(g_bufs) | TAINT_OPS.accessors, set[str]()
    while True:
        src_frozen, csrc_frozen, added = frozenset(sources), frozenset(c_sources), False
        for fn, code, ops, s_loc, fargs, cb, allow_ql in live_codes:
            if not src_frozen.intersection(code.co_names):
                continue
            mutates, passed_to, returns, stores, returns_c = _trace_taint(
                code, ops, src_frozen, container_sources=csrc_frozen, known_py=known_py, param_escapers=esc_frozen,
                param_c_escapers=cesc_frozen, param_storers=sto_frozen, anon_storers=anon_storers, traced_fn_ids=traced_frozen,
                self_local=s_loc, fn_globals=fn.__globals__, canonical_builtins=cb, fn_args=fargs, allow_quant_linear=allow_ql, **t_kw)
            prop_names = prop_getters.get(id(fn)) if code is fn.__code__ else None
            if (mutates or ((stores or passed_calls_mutator(passed_to, fn.__globals__, param_storers, anon_storers)
                             or (returns and prop_names is None)) and any_writer)
                    or passed_calls_mutator(passed_to, fn.__globals__, param_mutators, anon_mutators)):
                raise NoCensus("the decoder has an unverified buffer use")
            ret_props = prop_names if prop_names is not None else (dual_props.get(id(fn)) if code is fn.__code__ else None)
            if returns and ret_props and (not ret_props <= sources or (returns_c and not ret_props <= c_sources)):
                sources.update(ret_props)
                c_sources.update(ret_props if returns_c else ())
                added = True
        if not added:
            break
    return frozenset(sources - TAINT_OPS.accessors)
