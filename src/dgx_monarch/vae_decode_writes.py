"""Whether a decoder changes or keeps one of its registered buffers or parameters: every function of it, to a fixed point."""
from __future__ import annotations

import sys
import types
from collections.abc import Sequence
from typing import Any

from .vae_decode_buffers import _trace_taint
from .vae_decode_capacity import collect_callee_aliases, param_keys
from .vae_decode_code import NoCensus, _Reader
from .vae_decode_declarations import canonical_safe_callables, is_native_tensor_mutator
from .vae_decode_instructions import instructions_of
from .vae_decode_operators import METHODS
from .vae_decode_stock import code_has_tensor_write
from .vae_decode_taint import TAINT_OPS, non_underscore_mut_spec, passed_calls_mutator, propagate_param_relays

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
    properties = {name for names in (*prop_getters.values(), *dual_props.values()) for name in names}
    t_kw: dict[str, Any] = {
        "bound_methods": frozenset(b_methods), "inst_methods": frozenset(i_methods), "bound_globals": frozenset(b_globals),
        "safe_output_ids": safe_ids, "ro_rope_ids": ro_rope_ids, "py_under_ids": py_under_ids,
        "native_mut_attrs": frozenset(native_mut_attrs), "store_attrs": frozenset(store_attrs),
        "ho_attrs": ho_attrs, "mut_op_attrs": mut_op_attrs,
        "own_operators": METHODS & {*(c.co_name for fn in all_fns for c in nested(fn.__code__)), *(n for a in fn_ext_aliases.values() for n, _ in a), *native_mut_attrs, *store_attrs} | properties,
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
        all_c = [(c, list(instructions_of(c))) for c in nested(fn.__code__)]
        ops_by_code = dict(all_c)
        for code, ops in all_c:
            sub_c = [(sc, ops_by_code[sc]) for sc in nested(code) if sc is not code and sc in ops_by_code]
            s_loc = code.co_varnames[0] if (code is fn.__code__ and id(fn) in m_ids and code.co_argcount >= 1) else None
            if not is_infra and not is_torch_mod and (fn_mut or code_has_tensor_write(code, ops) or not TAINT_OPS.shared.isdisjoint(code.co_names)):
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
            names = {*code.co_names, *(text for text in code.co_consts if type(text) is str)}  # getattr has it as a text
            if (src_frozen | TAINT_OPS.converts).isdisjoint(names) and not any(op.opname == "PUSH_EXC_INFO" for op in ops):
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
