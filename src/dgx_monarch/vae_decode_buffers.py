"""Compare the small nonpersistent buffers omitted by state_dict, on every census."""
from __future__ import annotations

import builtins
import dis
import hashlib
import sys
import types
from collections import deque
from collections.abc import Mapping
from typing import Any

from .vae_decode_capacity import eval_taint_call
from .vae_decode_code import NoCensus
from .vae_decode_comprehension import comprehension_cells, is_comprehension
from .vae_decode_declarations import is_inplace_attr, is_native_tensor_mutator
from .vae_decode_host_memory import in_host_memory
from .vae_decode_instructions import MADE_A_CLASS, instructions_of, step
from .vae_decode_operators import TEXT, operator_calls
from .vae_decode_stock import buffer_fits as _fits
from .vae_decode_stock import buffer_index, callable_slot_name, eval_attr_load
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
    resolve_attr,
    resolve_import,
)

# Each buffer fits a bounded transfer, charging repeated registrations and validating first.
_CHUNK, _TOTAL, _COUNT = 64 * 1024, 2 * 1024 * 1024, 256


def _read(tensor: Any, size: int) -> bytes:
    import torch

    held = tensor.detach().clone(memory_format=torch.contiguous_format).reshape(-1).view(torch.uint8)
    raw = in_host_memory(held).numpy().tobytes()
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


# What a handler catches may hold a buffer: an exception carries the values it was made with, the key that was missing,
# the object without the attribute, a generator's last value and the frames it passed. So it is followed as one.
_CAUGHT: Slot = (True, None, None, None, None, True)


def _is_module_class(slot: Slot, refs: dict[int, Any]) -> bool:
    """Whether ``slot`` is a class of modules, as in ``torch.nn.Module.half``."""
    import torch

    held: list[Any] = [refs.get(ref) for ref in slot[4] or ()]
    return any(issubclass(type(cls), type) and issubclass(cls, torch.nn.Module) for cls in held)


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
    allow_quant_linear: bool = False, own_operators: frozenset[str] = frozenset(),
    given_vars: Mapping[str, Slot] | None = None, held: dict[int, Any] | None = None,
) -> tuple[bool, set[tuple[str | None, int | str]], bool, bool, bool]:
    """CFG worklist returning ``(mutates, passed_to, returns, stores, returns_c)``."""
    if not ops:
        return False, set(), False, False, False
    refs: dict[int, Any] = {} if held is None else held
    tainted_locals, inplace_locals, container_locals = set(initial_locals), set[str](), set(initial_containers)
    own_locals = set[str]()  # other names for the module itself
    methods = bound_methods | inst_methods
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

    def _store_var(vs: str, slot: Slot) -> None:
        if slot[0]:
            tainted_locals.add(vs)
            if slot[5]:
                container_locals.add(vs)
        if slot[1] == "inplace":
            inplace_locals.add(vs)
        if slot[1] in ("self", "own"):
            own_locals.add(vs)
        local_names.setdefault(vs, set()).update(slot[2].split(",") if slot[2] is not None else ("?",))
        local_refs.setdefault(vs, set()).update(slot[4] if slot[4] is not None else (_UNK_REF,))

    cells = comprehension_cells(code) if is_code else frozenset[str]()
    for vs, given_slot in (given_vars or {}).items():
        _store_var(vs, given_slot)

    def _load_var(vs: str) -> Slot:
        lnames, rraw = local_names.get(vs), local_refs.get(vs)
        lrefs = None if not rraw or rraw == {_UNK_REF} else frozenset(rraw)
        is_imp = vs in inplace_locals or _has_mut(lrefs) or bool(lnames and lnames & native_mut_attrs)
        has_named = bool(lnames and lnames != {"?"})
        lk = "inplace" if is_imp else "other" if has_named else "self" if vs == self_local else "own" if vs in own_locals else None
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
        before = (len(tainted_locals), len(inplace_locals), len(container_locals), len(own_locals),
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
                    pad = max(0, entry.depth - len(stk)) + int(entry.lasti)
                    _push(off_to_idx[entry.target], [*stk[:entry.depth], *([EMPTY_SLOT] * pad), _CAUGHT], ())
            nm, av = "BINARY_SUBSCR" if op.opname == "BINARY_OP" and op.argrepr == "[]" else op.opname, op.argval
            if nm in ("CACHE", "NOP", "EXTENDED_ARG", "RESUME", "PRECALL"):
                _push(idx + 1, stk, kw_names)
                continue
            given = given_c = False
            if run := operator_calls(nm, op, stk, EMPTY_SLOT, own_operators, refs, methods):
                passed_to.update(run)
                ran = {name.removeprefix("c:") for name, _ in run}
                mutates, stores = mutates or bool(ran & native_mut_attrs), stores or bool(ran & store_attrs or run & param_storers)
                run = {(name, at) for name, at in run if name.removeprefix("c:") not in TEXT}  # those give a new text
                given, given_c = bool(run & param_escapers), bool(run & param_c_escapers)
            if nm == "PUSH_NULL":
                stk.append(NULL_SLOT)
            elif nm in ("LOAD_CONST", "LOAD_SMALL_INT"):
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
            elif nm == "MAKE_FUNCTION" and idx and is_comprehension(body := ops[idx - 1].argval):
                del stk[max(0, len(stk) - (2 if op.arg else 1)):]  # the code, and the cells that it reads
                stk.append((any(_load_var(v)[0] for v in body.co_freevars), None, None, None, _reg(body), False))
            elif nm == "MAKE_FUNCTION" and idx:  # known by its code
                step(nm, op, stk, EMPTY_SLOT)
                stk[-1] = (*stk[-1][:4], _reg(ops[idx - 1].argval), stk[-1][5])
            elif nm == "CALL" and op.arg == 0 and len(stk) >= 2 and len(made := stk[-2][4] or frozenset()) == 1 and is_comprehension(
                    body := refs.get(min(made))):
                iterated = stk.pop()
                stk.pop()
                b_mut, b_to, b_ret, b_sto, b_ret_c = _trace_taint(
                    body, list(instructions_of(body)), sources, container_sources=container_sources, known_py=known_py,
                    param_escapers=param_escapers, param_c_escapers=param_c_escapers, param_storers=param_storers,
                    anon_storers=anon_storers, bound_methods=bound_methods, inst_methods=inst_methods, bound_globals=bound_globals,
                    self_local=self_local if self_local in body.co_freevars else None, safe_output_ids=safe_output_ids,
                    ro_rope_ids=ro_rope_ids, py_under_ids=py_under_ids, traced_fn_ids=traced_fn_ids, native_mut_attrs=native_mut_attrs,
                    store_attrs=store_attrs, ho_attrs=ho_attrs, mut_op_attrs=mut_op_attrs, fn_globals=fn_globals,
                    canonical_builtins=canonical_builtins, allow_quant_linear=allow_quant_linear, own_operators=own_operators,
                    given_vars={".0": iterated, **{v: _load_var(v) for v in body.co_freevars}}, held=refs)
                mutates, stores = mutates or b_mut, stores or b_sto
                passed_to.update(b_to)
                stk.append((b_ret, None, None, None, None, b_ret_c))
            elif nm in ("STORE_FAST", "STORE_FAST_MAYBE_NULL", "STORE_FAST_STORE_FAST", "STORE_FAST_LOAD_FAST") or (
                    nm == "STORE_DEREF" and av in cells):
                targets = (av[0],) if nm == "STORE_FAST_LOAD_FAST" and type(av) is tuple else (
                    av if nm == "STORE_FAST_STORE_FAST" and type(av) is tuple else (av,))
                for v in targets:
                    if stk:
                        _store_var(str(v), stk.pop())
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
                its_own = is_super or rec_slot[1] in ("self", "own") or rec_slot[2] in known_py or (
                    av in TAINT_OPS.converts and _is_module_class(rec_slot, refs))
                if (rec_t and (is_inplace_attr(av) or av in TAINT_OPS.shared)) or av in TAINT_OPS.module_only or (
                        its_own and av in TAINT_OPS.converts):
                    mutates = True
                push_self = (nm == "LOAD_METHOD") or (
                    nm in ("LOAD_ATTR", "LOAD_SUPER_ATTR") and sys.version_info >= (3, 12)
                    and op.arg is not None and bool(op.arg & 1))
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
                key_t = any(key[0] for key in stk[-2 if nm == "BINARY_SLICE" else -1:])
                del stk[max(0, len(stk) - (2 if nm == "BINARY_SLICE" else 1)):]
                b_slot = stk.pop() if stk else EMPTY_SLOT
                kept = key_t and any(issubclass(type(refs.get(rid)), type) for rid in b_slot[4] or ())  # list[x] holds x
                stk.append((b_slot[0] or kept, None, None, None, None, b_slot[5] or kept))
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
                called = {name for slot in (top1, top2) if slot[2] for name in slot[2].split(",")}
                if ("type" in called and op.arg == 3) or "new_class" in called:
                    raise NoCensus(MADE_A_CLASS)
                if ops[idx + 1].opname == "POP_TOP" and not called.isdisjoint(TAINT_OPS.converts):
                    mutates = True  # a tensor would give a new one, so only a module is converted with the result dropped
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
                    of_super = "own" if "super" in (top1[2], top2[2]) else None  # Python 3.11 calls it by name
                    stk.append((res_t, of_super, None, None, None, res_c))
            elif nm == "CALL_FUNCTION_EX":
                # From Python 3.14 the place of the keywords is always there.
                kw_t = stk.pop()[0] if stk and (sys.version_info >= (3, 14) or (op.arg or 0) & 1) else False
                pos_t = stk.pop()[0] if stk else False
                top2, top1 = (stk.pop() if stk else EMPTY_SLOT), (stk.pop() if stk else EMPTY_SLOT)
                fn_slot = top2 if top1[1] == "null" else (top1 if top2[1] == "null" else (top1 if top1[1] is not None else top2))
                any_t = kw_t or pos_t or top1[0] or top2[0]
                if any_t and fn_slot[1] != "pure":
                    mutates = True
                stk.append((any_t, None, None, None, None, any_t))
            else:
                step(nm, op, stk, EMPTY_SLOT)
            if given and stk and not nm.startswith(("STORE_", "DELETE_", "SET_", "LIST_", "DICT_", "MAP_")):  # it gives back what it got
                stk[-1] = (True, None, None, None, None, given_c or stk[-1][5])
            _push(idx + 1, stk, kw_names)
        after = (len(tainted_locals), len(inplace_locals), len(container_locals), len(own_locals),
                 sum(len(v) for v in local_names.values()), sum(len(v) for v in local_refs.values()))
        if after == before:
            break
    else:
        return True, passed_to, True, True, True
    return mutates, passed_to, returns, stores, returns_c
