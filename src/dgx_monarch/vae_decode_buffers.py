"""Compare the small nonpersistent buffers omitted by state_dict, on every census."""

from __future__ import annotations

import dis
import hashlib
import sys
import types
from collections.abc import Sequence
from typing import Any

from .vae_decode_code import NoCensus

# Each buffer fits a single bounded transfer, including expanded and strided
# views. Charge repeated registrations too. Validate the whole plan first.
_CHUNK = 64 * 1024
_TOTAL = 2 * 1024 * 1024
_COUNT = 256


def _index(held: dict[int, tuple[int, Any]], obj: Any) -> int:
    # Keep strong references until all aliases have been assigned. Never
    # send an address, or use it to infer the contents of a tensor.
    return held.setdefault(id(obj), (len(held), obj))[0]


def _fits(shape: tuple[int, ...], stride: tuple[int, ...], offset: int, width: int, size: int) -> bool:
    """Check the last reachable byte with unbounded integer arithmetic before a copy."""
    if not all(shape):
        return True  # No element is read, regardless of offset.
    last = offset + sum((n - 1) * step for n, step in zip(shape, stride, strict=True))
    return (last + 1) * width <= size


def _read(tensor: Any, size: int) -> bytes:
    import torch

    # Clone only the validated logical view, never its whole backing storage.
    # Viewing bytes before the host copy also handles bfloat16 without a cast.
    view = tensor.detach().clone(memory_format=torch.contiguous_format)
    raw = view.reshape(-1).view(torch.uint8).cpu().numpy().tobytes()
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
    objects: dict[int, tuple[int, Any]] = {}
    storages: dict[int, tuple[int, Any]] = {}
    remaining = _TOTAL
    plan: list[tuple[Any, Any, int]] = []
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
        offset = value.storage_offset()
        width = value.element_size()
        if type(offset) is not int or offset < 0 or type(width) is not int or width <= 0:
            raise NoCensus("a decoder buffer has an unsupported offset or element size")
        size = value.numel() * width
        remaining -= size
        if size > _CHUNK or remaining < 0:
            raise NoCensus("nonpersistent decoder buffers exceed the comparison budget")
        storage = value.untyped_storage()
        if type(storage) is not torch.UntypedStorage:
            raise NoCensus("a decoder buffer has unsupported storage")
        if not _fits(shape, stride, offset, width, storage.nbytes()):
            raise NoCensus("a decoder buffer view extends beyond its storage")
        obj = _index(objects, value)
        base = _index(storages, storage)
        metadata = (position, "torch.Tensor", obj, base, str(value.dtype), shape,
                    "strided", stride, offset, size)
        plan.append((metadata, value, size))

    digest = hashlib.sha256()
    for metadata, value, size in plan:
        digest.update(ascii(metadata).encode() + b"\0")
        if size:
            digest.update(_read(value, size))
    return digest.hexdigest()


_TENSOR_ACCESSORS = frozenset({
    "get_buffer", "buffers", "named_buffers", "get_parameter", "parameters", "named_parameters", "state_dict",
})
_TENSOR_META = frozenset({"dtype", "device", "shape", "ndim", "numel", "size", "item", "is_cuda", "is_floating_point"})
_PURE_TENSOR_METHODS = frozenset({
    "view", "reshape", "to", "expand", "squeeze", "unsqueeze", "float", "half", "bfloat16", "double", "int", "long",
    "type_as", "contiguous", "clone", "detach", "chunk", "split", "unbind", "permute", "transpose", "repeat", "flatten",
})
_PURE_CALL_NAMES = frozenset({"next", "iter", "list", "tuple", "dict", "len", "sum", "getattr"})
_RHS_SAFE_INPLACE = frozenset({"add_", "sub_", "mul_", "div_"})


def _is_inplace_attr(name: Any) -> bool:
    return type(name) is str and ((name.endswith("_") and not name.startswith("_"))
                                  or name in ("data", "__setitem__", "__delitem__"))


def _code_has_tensor_write(code: types.CodeType, ops: list[dis.Instruction]) -> bool:
    for op in ops:
        if op.opname in ("LOAD_ATTR", "LOAD_METHOD", "LOAD_SUPER_ATTR") and _is_inplace_attr(op.argval):
            return True
        if (op.opname in ("STORE_SUBSCR", "DELETE_SUBSCR", "STORE_SLICE", "DELETE_SLICE")
                or op.opname.startswith("INPLACE_")
                or (op.opname == "BINARY_OP" and str(op.argrepr).endswith("="))):
            return True
    return any(type(c) is tuple and "out" in c for c in code.co_consts)


def _trace_taint(
    code: types.CodeType, ops: list[dis.Instruction], sources: frozenset[str], *, initial_locals: frozenset[str] = frozenset(),
) -> tuple[bool, set[tuple[str | None, int]], bool]:
    """Return ``(mutates, passed_to, escapes)`` for values from ``sources`` or ``initial_locals``."""
    tainted_locals = set(initial_locals)
    local_names: dict[str, set[str]] = {}
    mutates = escapes = False
    passed_to: set[tuple[str | None, int]] = set()
    for _ in range(4):
        before = (len(tainted_locals), sum(len(v) for v in local_names.values()))
        # Each stack slot holds (tainted, call_kind, call_name): call_kind is 'bound_rhs'|'inplace'|'pure'|'other'|None.
        stk: list[tuple[bool, str | None, str | None]] = []
        kw_names: tuple[Any, ...] = ()
        for op in ops:
            nm, av = op.opname, op.argval
            if nm in ("CACHE", "NOP", "EXTENDED_ARG", "RESUME", "PRECALL", "PUSH_NULL"):
                if nm == "PUSH_NULL":
                    stk.append((False, None, None))
                continue
            if nm == "KW_NAMES":
                kw_names = av if type(av) is tuple else ()
                continue
            if nm in ("LOAD_FAST", "LOAD_FAST_BORROW", "LOAD_FAST_CHECK", "LOAD_FAST_AND_CLEAR"):
                lnames = local_names.get(str(av))
                lk = "other" if lnames else None
                ln = next(iter(lnames)) if lnames and len(lnames) == 1 else (",".join(sorted(lnames)) if lnames else None)
                stk.append((av in tainted_locals, lk, ln))
                continue
            if nm in ("LOAD_FAST_LOAD_FAST", "LOAD_FAST_BORROW_LOAD_FAST_BORROW") and type(av) is tuple:
                for v in av:
                    lnames = local_names.get(str(v))
                    lk = "other" if lnames else None
                    ln = next(iter(lnames)) if lnames and len(lnames) == 1 else (",".join(sorted(lnames)) if lnames else None)
                    stk.append((v in tainted_locals, lk, ln))
                continue
            if nm in ("STORE_FAST", "STORE_FAST_MAYBE_NULL"):
                if stk:
                    slot = stk.pop()
                    if slot[0]:
                        tainted_locals.add(str(av))
                    if slot[2] is not None:
                        local_names.setdefault(str(av), set()).update(slot[2].split(","))
                continue
            if nm == "STORE_FAST_STORE_FAST" and type(av) is tuple:
                for v in av:
                    if stk:
                        slot = stk.pop()
                        if slot[0]:
                            tainted_locals.add(str(v))
                        if slot[2] is not None:
                            local_names.setdefault(str(v), set()).update(slot[2].split(","))
                continue
            if nm == "STORE_FAST_LOAD_FAST" and type(av) is tuple:
                if stk:
                    slot = stk.pop()
                    if slot[0]:
                        tainted_locals.add(str(av[0]))
                    if slot[2] is not None:
                        local_names.setdefault(str(av[0]), set()).update(slot[2].split(","))
                lnames = local_names.get(str(av[1]))
                lk = "other" if lnames else None
                ln = next(iter(lnames)) if lnames and len(lnames) == 1 else (",".join(sorted(lnames)) if lnames else None)
                stk.append((av[1] in tainted_locals, lk, ln))
                continue
            if nm in ("LOAD_GLOBAL", "LOAD_NAME", "LOAD_FROM_DICT_OR_GLOBALS"):
                kind = "pure" if av in _PURE_CALL_NAMES else "other"
                if nm == "LOAD_GLOBAL" and op.arg is not None and (op.arg & 1):
                    stk.append((False, None, None))
                stk.append((False, kind, str(av)))
                continue
            if nm in ("LOAD_ATTR", "LOAD_METHOD", "LOAD_SUPER_ATTR"):
                is_super = nm == "LOAD_SUPER_ATTR"
                rec_slot: tuple[bool, str | None, str | None]
                if is_super:
                    for _ in range(min(3, len(stk))):
                        stk.pop()
                    rec_slot = (False, None, None)
                else:
                    rec_slot = stk.pop() if stk else (False, None, None)
                rec_t = rec_slot[0]
                if rec_t and _is_inplace_attr(av):
                    mutates = True
                if av in sources:
                    val_t, ckind = True, "pure" if av in _TENSOR_ACCESSORS else "other"
                elif rec_t:
                    if av in _TENSOR_META:
                        val_t, ckind = False, "pure"
                    elif av in _PURE_TENSOR_METHODS:
                        val_t, ckind = True, "pure"
                    else:
                        val_t, ckind = True, "other"
                elif av in _RHS_SAFE_INPLACE and rec_slot[1] is None:
                    val_t, ckind = False, "bound_rhs"
                elif _is_inplace_attr(av):
                    val_t, ckind = False, "inplace"
                else:
                    val_t, ckind = False, "other"
                push_self = (nm == "LOAD_METHOD") or (
                    nm == "LOAD_ATTR" and sys.version_info >= (3, 12) and op.arg is not None and bool(op.arg & 1)
                )
                if push_self:
                    stk.append((val_t, ckind, str(av)))
                    stk.append((rec_t, None, None))
                else:
                    stk.append((val_t, ckind, str(av)))
                continue
            if nm in ("STORE_SUBSCR", "DELETE_SUBSCR", "STORE_SLICE", "DELETE_SLICE"):
                if nm in ("STORE_SLICE", "DELETE_SLICE"):
                    for _ in range(min(2, len(stk))):
                        stk.pop()
                elif stk:
                    stk.pop()
                cont_s = stk.pop() if stk else (False, None, None)
                if cont_s[0]:
                    mutates = True
                if nm in ("STORE_SUBSCR", "STORE_SLICE") and stk and stk.pop()[0]:
                    escapes = True
                continue
            if nm in ("BINARY_SUBSCR", "BINARY_SLICE"):
                for _ in range(min(2 if nm == "BINARY_SLICE" else 1, len(stk))):
                    stk.pop()
                cont = stk.pop() if stk else (False, None, None)
                stk.append((cont[0], None, None))
                continue
            if nm == "BINARY_OP":
                rhs = stk.pop() if stk else (False, None, None)
                lhs = stk.pop() if stk else (False, None, None)
                if str(op.argrepr).endswith("=") and lhs[0]:
                    mutates = True
                stk.append((False, None, None))
                _ = rhs
                continue
            if nm.startswith("INPLACE_"):
                if stk:
                    stk.pop()
                lhs = stk.pop() if stk else (False, None, None)
                if lhs[0]:
                    mutates = True
                stk.append((lhs[0], None, None))
                continue
            if nm in ("STORE_ATTR", "STORE_GLOBAL", "STORE_DEREF"):
                if nm == "STORE_ATTR" and stk:
                    stk.pop()
                if stk and stk.pop()[0]:
                    escapes = True
                continue
            if nm == "RETURN_VALUE":
                if stk and stk.pop()[0]:
                    escapes = True
                continue
            if nm in ("CALL", "CALL_KW"):
                n_args = int(op.arg or 0)
                if nm == "CALL_KW":
                    kw_slot = stk.pop() if stk else (False, None, None)
                    _ = kw_slot
                    knames = tuple(c for c in code.co_consts if type(c) is tuple and len(c) <= n_args)
                    has_out = any("out" in k for k in knames)
                else:
                    has_out = "out" in kw_names
                kw_names = ()
                args = [stk.pop() if stk else (False, None, None) for _ in range(n_args)]
                self_or_fn = stk.pop() if stk else (False, None, None)
                fn_or_null = stk.pop() if stk else (False, None, None)
                call_kind = fn_or_null[1] if fn_or_null[1] is not None else self_or_fn[1]
                cname = fn_or_null[2] if fn_or_null[2] is not None else self_or_fn[2]
                fn_t = fn_or_null[0] or self_or_fn[0]
                any_arg_t = any(a[0] for a in args)
                if (has_out and any_arg_t) or (call_kind == "inplace" and (fn_t or any_arg_t)):
                    mutates = True
                elif call_kind == "bound_rhs":
                    if self_or_fn[0] or fn_or_null[0] or (n_args >= 2 and args[-1][0]):
                        mutates = True
                elif call_kind == "pure":
                    pass
                elif fn_t or any_arg_t:
                    is_method_call = fn_or_null[1] is not None
                    cnames: list[str | None] = list(cname.split(",")) if cname is not None else [None]
                    for cn in cnames:
                        if cn is not None and _is_inplace_attr(cn) and (
                            fn_t or any(arg_slot[0] and (cn != "rms_rope_split_half_" or pos_i < 2)
                                        for pos_i, arg_slot in enumerate(reversed(args)))
                        ):
                            mutates = True
                        if fn_t:
                            passed_to.add((cn, 0))
                        for pos_i, arg_slot in enumerate(reversed(args)):
                            if arg_slot[0]:
                                passed_to.add((cn, pos_i + (1 if is_method_call else 0)))
                res_t = False if cname in _TENSOR_META else ((cname in _TENSOR_ACCESSORS) or (call_kind == "pure" and (fn_t or any_arg_t)))
                stk.append((res_t, None, None))
                continue
            if nm == "CALL_FUNCTION_EX":
                has_kw = bool(op.arg and (op.arg & 1))
                kw_t = stk.pop()[0] if (has_kw and stk) else False
                pos_t = stk.pop()[0] if stk else False
                self_t = stk.pop()[0] if stk else False
                fn_t = stk.pop()[0] if stk else False
                if kw_t or pos_t or self_t or fn_t:
                    mutates = True
                stk.append((False, None, None))
                continue
            if nm == "COPY":
                idx = int(op.arg or 1)
                stk.append(stk[-idx] if len(stk) >= idx else (False, None, None))
                continue
            if nm == "SWAP":
                idx = int(op.arg or 2)
                if len(stk) >= idx >= 2:
                    stk[-1], stk[-idx] = stk[-idx], stk[-1]
                continue
            if nm in ("BUILD_TUPLE", "BUILD_LIST", "BUILD_SET", "BUILD_MAP"):
                cnt = int(op.arg or 0) * (2 if nm == "BUILD_MAP" else 1)
                items = [stk.pop() if stk else (False, None, None) for _ in range(cnt)]
                stk.append((any(x[0] for x in items), None, None))
                continue
            if nm == "UNPACK_SEQUENCE":
                src = stk.pop() if stk else (False, None, None)
                stk.extend([(src[0], None, None)] * int(op.arg or 0))
                continue
            if nm == "GET_ITER":
                src = stk.pop() if stk else (False, None, None)
                stk.append((src[0], None, None))
                continue
            if nm == "FOR_ITER":
                src = stk[-1] if stk else (False, None, None)
                stk.append((src[0], None, None))
                continue
            if nm == "POP_TOP":
                if stk:
                    stk.pop()
                continue
            try:
                eff = dis.stack_effect(op.opcode, op.arg)
            except ValueError:
                eff = 0
            if eff < 0:
                del stk[max(0, len(stk) + eff):]
            elif eff > 0:
                stk.extend([(False, None, None)] * eff)
        if (len(tainted_locals), sum(len(v) for v in local_names.values())) == before:
            break
    return mutates, passed_to, escapes


_INFRA_MODULES = frozenset({"comfy.model_management", "comfy.ops", "comfy.utils", "comfy_aimdo"})


def check_tensor_state(
    all_fns: Sequence[types.FunctionType], inactive: set[types.FunctionType], active_inits: Any, dead_methods: Any,
    g_bufs: frozenset[str], reviewed_use: Any, has_mutator: Any, nested: Any,
) -> None:
    """Reject in-place mutations or unchecked escapes of registered decoder buffers and parameter registries."""
    from .vae_decode_reads import is_container_mutator

    sources = g_bufs | _TENSOR_ACCESSORS
    any_writer = False
    anon_mutators = False
    param_mutators: set[tuple[str, int]] = set()
    param_relays: list[tuple[tuple[str, int], set[tuple[str | None, int]]]] = []
    checks: list[tuple[types.FunctionType, types.CodeType, list[dis.Instruction]]] = []
    for fn in all_fns:
        fn_mod = str(fn.__globals__.get("__name__", ""))
        if reviewed_use(fn, fn_mod) or fn in dead_methods:
            continue
        if fn in inactive and fn not in active_inits and fn.__code__.co_name == "__init__":
            continue
        fn_mut = has_mutator(fn, is_container_mutator)
        is_infra = fn_mod in _INFRA_MODULES or fn_mod.startswith("comfy_aimdo.")
        for code in nested(fn.__code__):
            ops = list(dis.get_instructions(code))
            has_write = fn_mut or _code_has_tensor_write(code, ops)
            if has_write:
                any_writer = True
            n_params = code.co_argcount + code.co_kwonlyargcount + bool(code.co_flags & 0x04) + bool(code.co_flags & 0x08)
            for p_idx, p_name in enumerate(code.co_varnames[:n_params]):
                p_mut, p_to, _p_esc = _trace_taint(code, ops, frozenset(), initial_locals=frozenset((p_name,)))
                if fn_mut or p_mut:
                    param_mutators.add((code.co_name, p_idx))
                    if not is_infra:
                        anon_mutators = True
                elif p_to:
                    param_relays.append(((code.co_name, p_idx), p_to))
            if sources.intersection(code.co_names):
                checks.append((fn, code, ops))
    for _ in range(len(param_relays) + 1):
        before = len(param_mutators)
        for key, targets in param_relays:
            if any(t[0] is not None and (t[0], t[1]) in param_mutators for t in targets):
                param_mutators.add(key)
        if len(param_mutators) == before:
            break
    for _fn, code, ops in checks:
        mutates, passed_to, escapes = _trace_taint(code, ops, sources)
        calls_mutator = any((t[0] is not None and (t[0], t[1]) in param_mutators) or (t[0] is None and anon_mutators)
                            for t in passed_to)
        if mutates or (escapes and any_writer) or calls_mutator:
            raise NoCensus("the decoder has an unverified buffer use")
