"""Compare the small nonpersistent buffers omitted by state_dict, on every census."""

from __future__ import annotations

import dis
import functools
import hashlib
import sys
import types
from collections.abc import Sequence
from typing import Any

from .vae_decode_code import NoCensus
from .vae_decode_declarations import collect_callee_aliases, param_keys

# Each buffer fits a single bounded transfer, including expanded and strided
# views. Charge repeated registrations too. Validate the whole plan first.
_CHUNK, _TOTAL, _COUNT = 64 * 1024, 2 * 1024 * 1024, 256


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
_SAFE_NEW_OUTPUTS = frozenset({
    "zeros_like", "ones_like", "empty_like", "full_like", "randn_like", "len", "isinstance", "type", "id", "bool",
    "int", "float", "str", "cat", "stack", "rms_norm", "layer_norm", "group_norm", "linear", "conv1d", "conv2d",
    "conv3d", "embedding", "matmul", "mm", "bmm", "addmm", "addcmul", "fp16_linear", "rms_rope_",
    "rms_rope_split_half", "rms_rope_split_half_", "linear_input_act", "linear_input_act_",
    "_try_quantized_linear_input_act", "_linear_residual", "cast_to_input",
})
_PARTIAL_INPLACE = frozenset({"rms_rope_", "rms_rope_split_half_", "linear_input_act_"})
_PURE_TENSOR_METHODS = frozenset({
    "view", "reshape", "to", "expand", "squeeze", "unsqueeze", "float", "half", "bfloat16", "double", "int", "long",
    "type_as", "contiguous", "clone", "detach", "chunk", "split", "unbind", "permute", "transpose", "repeat", "flatten",
    "narrow", "select", "movedim", "swapaxes", "diagonal", "as_strided", "unfold", "view_as", "expand_as",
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


_Slot = tuple[bool, str | None, str | None, tuple[str, ...] | None]
_EMPTY: _Slot = (False, None, None, None)


def _trace_taint(
    code: types.CodeType, ops: list[dis.Instruction], sources: frozenset[str], *,
    initial_locals: frozenset[str] = frozenset(), known_py: frozenset[str] = frozenset(),
    param_escapers: frozenset[tuple[str, int | str]] = frozenset(),
    bound_methods: frozenset[str] = frozenset(), inst_methods: frozenset[str] = frozenset(),
    bound_globals: frozenset[str] = frozenset(), self_local: str | None = None,
    safe_outputs: frozenset[str] = _SAFE_NEW_OUTPUTS, ro_rope: frozenset[str] = frozenset(),
    py_underscore: frozenset[str] = frozenset(),
) -> tuple[bool, set[tuple[str | None, int | str]], bool, bool]:
    """Return ``(mutates, passed_to, returns, stores)`` for values from ``sources`` or ``initial_locals``."""
    tainted_locals = set(initial_locals)
    local_names: dict[str, set[str]] = {}
    if self_local is not None and any(
        (op.opname in ("STORE_FAST", "STORE_FAST_MAYBE_NULL") and op.argval == self_local)
        or (op.opname in ("STORE_FAST_STORE_FAST", "STORE_FAST_LOAD_FAST") and type(op.argval) is tuple
            and self_local in (op.argval if op.opname == "STORE_FAST_STORE_FAST" else (op.argval[0],)))
        for op in ops
    ):
        self_local = None
    mutates = returns = stores = False
    passed_to: set[tuple[str | None, int | str]] = set()
    for _ in range(4):
        before = (len(tainted_locals), sum(len(v) for v in local_names.values()))
        stk: list[_Slot] = []
        kw_names: tuple[str, ...] = ()
        for op in ops:
            nm, av = op.opname, op.argval
            if nm in ("CACHE", "NOP", "EXTENDED_ARG", "RESUME", "PRECALL", "PUSH_NULL"):
                if nm == "PUSH_NULL":
                    stk.append(_EMPTY)
                continue
            if nm == "LOAD_CONST":
                kt = tuple(str(x) for x in av) if type(av) is tuple and all(type(x) is str for x in av) else None
                stk.append((False, None, None, kt))
                continue
            if nm == "KW_NAMES":
                kval = code.co_consts[op.arg] if op.arg is not None and 0 <= op.arg < len(code.co_consts) else av
                kw_names = tuple(str(x) for x in kval) if type(kval) is tuple else ()
                continue
            if nm in ("LOAD_FAST", "LOAD_FAST_BORROW", "LOAD_FAST_CHECK", "LOAD_FAST_AND_CLEAR",
                      "LOAD_FAST_LOAD_FAST", "LOAD_FAST_BORROW_LOAD_FAST_BORROW"):
                for v in (av if type(av) is tuple else (av,)):
                    lnames = local_names.get(str(v))
                    lk = "other" if lnames else ("self" if v == self_local else None)
                    stk.append((v in tainted_locals, lk, ",".join(sorted(lnames)) if lnames else None, None))
                continue
            if nm in ("STORE_FAST", "STORE_FAST_MAYBE_NULL", "STORE_FAST_STORE_FAST", "STORE_FAST_LOAD_FAST"):
                targets = (av[0],) if nm == "STORE_FAST_LOAD_FAST" and type(av) is tuple else (
                    av if nm == "STORE_FAST_STORE_FAST" and type(av) is tuple else (av,))
                for v in targets:
                    if stk:
                        slot = stk.pop()
                        if slot[0]:
                            tainted_locals.add(str(v))
                        if slot[2] is not None:
                            local_names.setdefault(str(v), set()).update(slot[2].split(","))
                if nm == "STORE_FAST_LOAD_FAST" and type(av) is tuple:
                    lnames = local_names.get(str(av[1]))
                    lk = "other" if lnames else ("self" if av[1] == self_local else None)
                    stk.append((av[1] in tainted_locals, lk, ",".join(sorted(lnames)) if lnames else None, None))
                continue
            if nm in ("LOAD_GLOBAL", "LOAD_NAME", "LOAD_FROM_DICT_OR_GLOBALS"):
                kind = "pure" if av in _PURE_CALL_NAMES else ("other" if av in bound_globals else "global")
                if nm == "LOAD_GLOBAL" and op.arg is not None and (op.arg & 1):
                    stk.append(_EMPTY)
                stk.append((False, kind, str(av), None))
                continue
            if nm in ("LOAD_ATTR", "LOAD_METHOD", "LOAD_SUPER_ATTR"):
                is_super = nm == "LOAD_SUPER_ATTR"
                if is_super:
                    for _ in range(min(3, len(stk))):
                        stk.pop()
                    rec_slot = _EMPTY
                else:
                    rec_slot = stk.pop() if stk else _EMPTY
                rec_t = rec_slot[0]
                if rec_t and _is_inplace_attr(av):
                    mutates = True
                push_self = (nm == "LOAD_METHOD") or (
                    nm == "LOAD_ATTR" and sys.version_info >= (3, 12) and op.arg is not None and bool(op.arg & 1)
                )
                if av in sources:
                    val_t, ckind = True, "pure" if av in _TENSOR_ACCESSORS else "other"
                elif rec_t:
                    val_t = av not in _TENSOR_META
                    ckind = "pure" if av in (_TENSOR_META | _PURE_TENSOR_METHODS) else "other"
                elif av in _RHS_SAFE_INPLACE and rec_slot[1] in (None, "self"):
                    val_t, ckind = False, "bound_rhs"
                elif _is_inplace_attr(av) and av not in _PARTIAL_INPLACE:
                    val_t, ckind = False, "inplace"
                elif push_self and rec_slot[1] == "self" and av in bound_methods:
                    val_t, ckind = False, "self_bound"
                elif push_self and rec_slot[1] in (None, "self") and av in inst_methods:
                    val_t, ckind = False, "inst_bound"
                else:
                    val_t, ckind = False, "other"
                if push_self:
                    stk.append((val_t, ckind, str(av), None))
                    stk.append((rec_t, None, None, None))
                else:
                    stk.append((val_t, ckind, str(av), None))
                continue
            if nm in ("STORE_SUBSCR", "DELETE_SUBSCR", "STORE_SLICE", "DELETE_SLICE"):
                if nm in ("STORE_SLICE", "DELETE_SLICE"):
                    for _ in range(min(2, len(stk))):
                        stk.pop()
                elif stk:
                    stk.pop()
                cont_s = stk.pop() if stk else _EMPTY
                if cont_s[0]:
                    mutates = True
                if nm in ("STORE_SUBSCR", "STORE_SLICE") and stk and stk.pop()[0]:
                    stores = True
                continue
            if nm in ("BINARY_SUBSCR", "BINARY_SLICE"):
                for _ in range(min(2 if nm == "BINARY_SLICE" else 1, len(stk))):
                    stk.pop()
                cont = stk.pop() if stk else _EMPTY
                stk.append((cont[0], None, None, None))
                continue
            if nm == "BINARY_OP":
                if stk:
                    stk.pop()
                lhs = stk.pop() if stk else _EMPTY
                if str(op.argrepr).endswith("=") and lhs[0]:
                    mutates = True
                stk.append(_EMPTY)
                continue
            if nm.startswith("INPLACE_"):
                if stk:
                    stk.pop()
                lhs = stk.pop() if stk else _EMPTY
                if lhs[0]:
                    mutates = True
                stk.append((lhs[0], None, None, None))
                continue
            if nm in ("STORE_ATTR", "STORE_GLOBAL", "STORE_DEREF"):
                if nm == "STORE_ATTR" and stk:
                    stk.pop()
                if stk and stk.pop()[0]:
                    stores = True
                continue
            if nm == "RETURN_VALUE":
                if stk and stk.pop()[0]:
                    returns = True
                continue
            if nm in ("CALL", "CALL_KW"):
                n_args = int(op.arg or 0)
                knames = (stk.pop()[3] or () if stk else ()) if nm == "CALL_KW" else kw_names
                kw_names = ()
                args = [stk.pop() if stk else _EMPTY for _ in range(n_args)]
                self_or_fn = stk.pop() if stk else _EMPTY
                fn_or_null = stk.pop() if stk else _EMPTY
                call_kind = fn_or_null[1] if fn_or_null[1] is not None else self_or_fn[1]
                cname = fn_or_null[2] if fn_or_null[2] is not None else self_or_fn[2]
                fn_t = fn_or_null[0] or self_or_fn[0]
                ordered = list(reversed(args))
                n_kw = min(len(knames), n_args)
                n_pos = n_args - n_kw
                kw_pairs = list(zip(knames[:n_kw], ordered[n_pos:], strict=True))
                any_arg_t = any(a[0] for a in ordered)
                call_slots: list[tuple[str | None, int | str]] = []
                is_self_bound, is_inst_bound = call_kind == "self_bound", call_kind == "inst_bound"
                if any(k == "out" and s[0] for k, s in kw_pairs) or (call_kind == "inplace" and (fn_t or any_arg_t)):
                    mutates = True
                elif call_kind == "bound_rhs":
                    if fn_t or (n_pos >= 2 and ordered[0][0]):
                        mutates = True
                elif call_kind == "pure":
                    pass
                elif fn_t or any_arg_t:
                    is_method_call = fn_or_null[1] is not None
                    cnames: list[str | None] = list(cname.split(",")) if cname is not None else [None]
                    for cn in cnames:
                        if cn is not None and _is_inplace_attr(cn) and cn not in py_underscore:
                            if cn in ro_rope:
                                if fn_t or any(s[0] for s in ordered[:min(2, n_pos)]) or any(s[0] for _, s in kw_pairs):
                                    mutates = True
                            else:
                                mutates = True
                        mkey = "." + cn if (is_inst_bound and cn is not None) else cn
                        if fn_t:
                            call_slots.append(("." + cn if (is_method_call and cn is not None) else cn, 0))
                        for pos_i, arg_slot in enumerate(ordered[:n_pos]):
                            if arg_slot[0]:
                                if not is_self_bound and not is_inst_bound:
                                    call_slots.append((cn, pos_i))
                                if is_self_bound or is_inst_bound or is_method_call or self_or_fn[1] == "other":
                                    call_slots.append((mkey, pos_i + 1))
                                call_slots.append((mkey, "*"))
                        for kname, arg_slot in kw_pairs:
                            if arg_slot[0]:
                                call_slots.append((mkey, kname))
                                call_slots.append((mkey, "**"))
                    passed_to.update(call_slots)
                slot_esc = any(s[0] is not None and (s[0], s[1]) in param_escapers for s in call_slots)
                if cname in _TENSOR_META:
                    res_t = False
                elif (cname in _TENSOR_ACCESSORS) or (fn_t and cname not in safe_outputs):
                    res_t = True
                elif call_kind == "bound_rhs":
                    res_t = fn_t
                elif slot_esc:
                    res_t = True
                elif cname in safe_outputs:
                    res_t = False
                elif any_arg_t and (is_self_bound or (known_py and cname is not None and all(cn in known_py for cn in cname.split(",")))):
                    res_t = False
                else:
                    res_t = any_arg_t
                stk.append((res_t, None, None, None))
                continue
            if nm == "CALL_FUNCTION_EX":
                kw_t = stk.pop()[0] if (op.arg and (op.arg & 1) and stk) else False
                pos_t = stk.pop()[0] if stk else False
                self_slot, fn_slot = stk.pop() if stk else _EMPTY, stk.pop() if stk else _EMPTY
                call_kind = fn_slot[1] if fn_slot[1] is not None else self_slot[1]
                any_t = kw_t or pos_t or self_slot[0] or fn_slot[0]
                if any_t and call_kind != "pure":
                    mutates = True
                stk.append((any_t, None, None, None))
                continue
            if nm == "COPY":
                idx = int(op.arg or 1)
                stk.append(stk[-idx] if len(stk) >= idx else _EMPTY)
            elif nm == "SWAP":
                idx = int(op.arg or 2)
                if len(stk) >= idx >= 2:
                    stk[-1], stk[-idx] = stk[-idx], stk[-1]
            elif nm in ("BUILD_TUPLE", "BUILD_LIST", "BUILD_SET", "BUILD_MAP"):
                items = [(stk.pop() if stk else _EMPTY)[0] for _ in range(int(op.arg or 0) * (2 if nm == "BUILD_MAP" else 1))]
                stk.append((any(items), None, None, None))
            elif nm == "UNPACK_SEQUENCE":
                stk.extend([((stk.pop() if stk else _EMPTY)[0], None, None, None)] * int(op.arg or 0))
            elif nm in ("GET_ITER", "FOR_ITER"):
                src = (stk.pop() if nm == "GET_ITER" else stk[-1]) if stk else _EMPTY
                stk.append((src[0], None, None, None))
            elif nm == "POP_TOP":
                if stk:
                    stk.pop()
            else:
                try:
                    eff = dis.stack_effect(op.opcode, op.arg)
                except ValueError:
                    eff = 0
                if eff < 0:
                    del stk[max(0, len(stk) + eff):]
                elif eff > 0:
                    stk.extend([_EMPTY] * eff)
        if (len(tainted_locals), sum(len(v) for v in local_names.values())) == before:
            break
    return mutates, passed_to, returns, stores


_INFRA_MODULES = frozenset({"comfy.model_management", "comfy.ops", "comfy.utils", "comfy_aimdo"})


def check_tensor_state(
    all_fns: Sequence[types.FunctionType], inactive: set[types.FunctionType], active_inits: Any, dead_methods: Any,
    g_bufs: frozenset[str], classes: Sequence[type], mod_callees: dict[str, set[type]],
    reviewed_use: Any, has_mutator: Any, nested: Any,
) -> frozenset[str]:
    """Reject in-place mutations or unchecked escapes of registered decoder buffers and parameters."""
    from .vae_decode_reads import is_container_mutator

    fn_aliases, fn_ext_aliases, safe_mod_names, b_methods, i_methods, m_ids, prop_getters, b_globals = (
        collect_callee_aliases(classes, mod_callees, all_fns, g_bufs))
    c_call = (types.BuiltinFunctionType, types.BuiltinMethodType, types.MethodDescriptorType,
              types.WrapperDescriptorType, types.ClassMethodDescriptorType)
    shadowed = {k for fn in all_fns for k in _SAFE_NEW_OUTPUTS
                if (v := fn.__globals__.get(k)) is not None and type(v) is not types.FunctionType
                and (type(v) not in c_call or v.__name__ != k)}
    safe_outputs, ro_rope = _SAFE_NEW_OUTPUTS - shadowed, frozenset({"rms_rope_", "rms_rope_split_half_"}) - shadowed
    py_underscore = frozenset({
        fn.__code__.co_name for fn in all_fns
        if fn.__code__.co_name == "linear_input_act_" and fn.__globals__.get("__name__") == "comfy.ops"
    })
    b_frozen, i_frozen, g_frozen = frozenset(b_methods), frozenset(i_methods), frozenset(b_globals)
    t_kw: dict[str, Any] = {"bound_methods": b_frozen, "inst_methods": i_frozen, "bound_globals": g_frozen,
                            "safe_outputs": safe_outputs, "ro_rope": ro_rope, "py_underscore": py_underscore}
    any_writer = anon_mutators = False
    param_mutators: set[tuple[str, int | str]] = set()
    param_escapers: set[tuple[str, int | str]] = set()
    param_relays: list[tuple[list[tuple[str, int | str]], set[tuple[str | None, int | str]]]] = []
    live_codes: list[tuple[types.FunctionType, types.CodeType, list[dis.Instruction], str | None]] = []
    for fn in all_fns:
        fn_mod = str(fn.__globals__.get("__name__", ""))
        if reviewed_use(fn, fn_mod) or fn in dead_methods:
            continue
        if fn in inactive and fn not in active_inits and fn.__code__.co_name == "__init__":
            continue
        fn_mut = has_mutator(fn, is_container_mutator)
        is_infra = fn_mod in _INFRA_MODULES or fn_mod.startswith("comfy_aimdo.")
        is_torch_mod = (fn_mod.startswith("torch.") and type(sys.modules.get(fn_mod)) is types.ModuleType
                        and vars(sys.modules[fn_mod]) is fn.__globals__)
        cnames, fnames = fn_aliases.get(id(fn), []), fn_ext_aliases.get(id(fn), [])
        for code in nested(fn.__code__):
            ops = list(dis.get_instructions(code))
            s_loc = code.co_varnames[0] if (code is fn.__code__ and id(fn) in m_ids and code.co_argcount >= 1) else None
            if not is_infra and not is_torch_mod and (fn_mut or _code_has_tensor_write(code, ops)):
                any_writer = True
            n_params = code.co_argcount + code.co_kwonlyargcount + bool(code.co_flags & 0x04) + bool(code.co_flags & 0x08)
            for p_idx, p_name in enumerate(code.co_varnames[:n_params]):
                p_mut, p_to, p_ret, p_sto = _trace_taint(code, ops, frozenset(), initial_locals=frozenset((p_name,)), self_local=s_loc, **t_kw)
                pkeys = param_keys(
                    code, p_idx, p_name, cnames if code is fn.__code__ else [],
                    is_method=code is fn.__code__ and id(fn) in m_ids,
                    fn_alias_names=fnames if code is fn.__code__ else [],
                )
                if p_ret or p_sto:
                    param_escapers.update(pkeys)
                if fn_mut or p_mut:
                    param_mutators.update(pkeys)
                    if not is_infra and not is_torch_mod:
                        anon_mutators = True
                elif p_to:
                    param_relays.append((pkeys, p_to))
            if not is_torch_mod:
                live_codes.append((fn, code, ops, s_loc))
    for _ in range(len(param_relays) + 1):
        before = (len(param_mutators), len(param_escapers))
        for pkeys, targets in param_relays:
            if any(t[0] is not None and (t[0], t[1]) in param_mutators for t in targets):
                param_mutators.update(pkeys)
            if any(t[0] is not None and (t[0], t[1]) in param_escapers for t in targets):
                param_escapers.update(pkeys)
        if (len(param_mutators), len(param_escapers)) == before:
            break
    known_py, esc_frozen, sources = frozenset(safe_mod_names), frozenset(param_escapers), set(g_bufs) | _TENSOR_ACCESSORS
    while True:
        src_frozen, added = frozenset(sources), False
        for fn, code, ops, s_loc in live_codes:
            if not src_frozen.intersection(code.co_names):
                continue
            mutates, passed_to, returns, stores = _trace_taint(
                code, ops, src_frozen, known_py=known_py, param_escapers=esc_frozen, self_local=s_loc, **t_kw)
            ns = fn.__globals__
            calls_mutator = False
            for target_name, slot_key in passed_to:
                if target_name is None:
                    calls_mutator = anon_mutators
                else:
                    obj = ns.get(target_name)
                    obj = obj.func if type(obj) is functools.partial else obj
                    alt = (obj.__code__.co_name if type(obj) is types.FunctionType
                           else vars(type)["__name__"].__get__(obj) if issubclass(type(obj), type) else None)
                    calls_mutator = (target_name, slot_key) in param_mutators or (alt is not None and (alt, slot_key) in param_mutators)
                if calls_mutator:
                    break
            prop_name = prop_getters.get(id(fn)) if code is fn.__code__ else None
            if prop_name is not None:
                if mutates or (stores and any_writer) or calls_mutator:
                    raise NoCensus("the decoder has an unverified buffer use")
                if returns and prop_name not in sources:
                    sources.add(prop_name)
                    added = True
            elif mutates or ((returns or stores) and any_writer) or calls_mutator:
                raise NoCensus("the decoder has an unverified buffer use")
        if not added:
            break
    return frozenset(sources - _TENSOR_ACCESSORS)
