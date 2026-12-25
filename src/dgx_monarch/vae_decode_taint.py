"""Bytecode slot lattice, higher-order callable positions, and alias resolution for buffer checks."""

from __future__ import annotations

import argparse
import bisect
import functools
import heapq
import importlib.util
import itertools
import operator
import sys
import types
from typing import Any

from .vae_decode_declarations import _UNCOND_MUT_OPS, is_inplace_attr, is_native_tensor_mutator
from .vae_decode_reads import is_plain_module

_UNK_REF = -1
Slot = tuple[bool, str | None, str | None, int | str | tuple[str | None, ...] | None, frozenset[int] | None, bool]
MutSpec = tuple[str, int, tuple[str | None, ...], bool, tuple[int, ...] | None, tuple[str, ...]]
EMPTY_SLOT: Slot = (False, None, None, None, None, False)
NULL_SLOT: Slot = (False, "null", None, None, None, False)
FALSE_CONST: tuple[str | None, ...] = (None, "false")
_NORM_TARGET_KWS = ("running_mean", "running_var")
_COND_MUT_DEFS: tuple[tuple[str, str, Any, MutSpec], ...] = (
    ("torch.nn.functional", "embedding", None, ("max_norm", 3, (None,), True, None, ())),
    ("torch.nn.functional", "embedding_bag", None, ("max_norm", 3, (None,), True, None, ())),
    ("torch.nn.functional", "batch_norm", False, ("training", 5, FALSE_CONST, True, (1, 2), _NORM_TARGET_KWS)),
    ("torch.nn.functional", "instance_norm", False, ("use_input_stats", 5, FALSE_CONST, False, (1, 2), _NORM_TARGET_KWS)),
    ("torch", "batch_norm", False, ("training", 5, FALSE_CONST, False, (3, 4), _NORM_TARGET_KWS)),
    ("torch", "native_batch_norm", False, ("training", 5, FALSE_CONST, False, (3, 4), _NORM_TARGET_KWS)),
    ("torch", "_native_batch_norm_legit", False, ("training", 5, FALSE_CONST, False, (3, 4), _NORM_TARGET_KWS)),
    ("torch", "cudnn_batch_norm", False, ("training", 5, FALSE_CONST, False, (3, 4), _NORM_TARGET_KWS)),
    ("torch", "miopen_batch_norm", False, ("training", 5, FALSE_CONST, False, (3, 4), _NORM_TARGET_KWS)),
    ("torch", "_batch_norm_impl_index", False, ("training", 5, FALSE_CONST, False, (3, 4), _NORM_TARGET_KWS)),
    ("torch", "instance_norm", False, ("use_input_stats", 5, FALSE_CONST, False, (3, 4), _NORM_TARGET_KWS)),
)
_NAME_MUT_SPECS: dict[str, MutSpec] = {
    "embedding": ("max_norm", 3, (None,), True, None, ()),
    "embedding_bag": ("max_norm", 3, (None,), True, None, ()),
    "batch_norm": ("training", 5, FALSE_CONST, False, (1, 2, 3, 4), _NORM_TARGET_KWS),
    "native_batch_norm": ("training", 5, FALSE_CONST, False, (3, 4), _NORM_TARGET_KWS),
    "_native_batch_norm_legit": ("training", 5, FALSE_CONST, False, (3, 4), _NORM_TARGET_KWS),
    "cudnn_batch_norm": ("training", 5, FALSE_CONST, False, (3, 4), _NORM_TARGET_KWS),
    "miopen_batch_norm": ("training", 5, FALSE_CONST, False, (3, 4), _NORM_TARGET_KWS),
    "_batch_norm_impl_index": ("training", 5, FALSE_CONST, False, (3, 4), _NORM_TARGET_KWS),
    "instance_norm": ("use_input_stats", 5, FALSE_CONST, False, (1, 2, 3, 4), _NORM_TARGET_KWS),
}
MUT_TORCH_NAMES = frozenset(_NAME_MUT_SPECS) | _UNCOND_MUT_OPS
MUT_TORCH_KWS = frozenset({"out", "inplace", "max_norm", "training", "use_input_stats"})

_HO_ARG0_NAMES = frozenset({"map", "filter", "starmap", "reduce", "dropwhile", "takewhile", "filterfalse", "call"})
_HO_ARG0_IDS = frozenset(map(id, (
    map, filter, itertools.starmap, functools.reduce,
    itertools.dropwhile, itertools.takewhile, itertools.filterfalse, operator.call,
)))
_HO_ARG1_NAMES = frozenset({"accumulate", "groupby"})
_HO_ARG1_IDS = frozenset(map(id, (itertools.accumulate, itertools.groupby)))
_HO_ARG2_NAMES = frozenset({"nsmallest", "nlargest"})
_HO_ARG2_IDS = frozenset(map(id, (heapq.nsmallest, heapq.nlargest)))
_HO_KW_IDS = frozenset(map(id, (
    sorted, min, max, list.sort, heapq.merge,
    bisect.bisect_left, bisect.bisect_right, bisect.bisect,
    bisect.insort_left, bisect.insort_right, bisect.insort,
)))
_CONTAINER_BUILTIN_IDS = frozenset(
    id(x) for x in (list, tuple, dict, set, frozenset, iter, reversed, enumerate, zip, map, filter, sorted)
)

TAINT_OPS = types.SimpleNamespace(
    accessors=frozenset({"get_buffer", "buffers", "named_buffers", "get_parameter", "parameters", "named_parameters", "state_dict"}),
    meta=frozenset({"dtype", "device", "shape", "ndim", "numel", "size", "item", "is_cuda", "is_floating_point"}),
    # NumPy's view of a tensor shares its memory, and its methods that write have no mark in their names.
    shared=frozenset({"numpy", "__array__", "__array_interface__", "__dlpack__"}),
    # On a module these change its own tensors or settings; a tensor gives a new one.
    converts=frozenset({"to", "type", "float", "double", "half", "bfloat16", "cuda", "cpu", "train", "eval", "to_empty", "share_memory", "apply"}),
    # Only a module has these, so they need no look at whose they are.
    module_only=frozenset({"train", "eval", "to_empty", "share_memory"}),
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
        "symmetric_difference_update", "heappush", "heappushpop", "heapreplace", "heappush_max", "heappushpop_max", "heapreplace_max", "insort", "insort_left", "insort_right", "__iadd__", "__ior__",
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


def mro_member(cls: Any, name: str) -> Any:
    for base in vars(type)["__mro__"].__get__(cls):
        if name in (bdict := vars(type)["__dict__"].__get__(base)):
            return bdict[name]
    return None


def _unwrap_partial_chain(raw: Any) -> tuple[Any, tuple[Any, ...], dict[str, Any]]:
    v, p_args, p_kw = raw, (), dict[str, Any]()
    for _ in range(8):
        if type(v) is staticmethod or type(v) is classmethod:
            v = v.__func__
        elif type(v) is functools.partial:
            p_args, p_kw, v = (*v.args, *p_args), {**v.keywords, **p_kw}, v.func
        elif type(v) is types.MethodWrapperType and v.__name__ == "__call__":
            v = v.__self__
        else:
            break
    return v, p_args, p_kw


def ho_cb_pos(raw: Any, safe_ids: frozenset[int]) -> int | None:
    """Return callback positional index for higher-order callables, -1 if pre-bound unverified, else None."""
    v, p_args, p_kw = _unwrap_partial_chain(raw)
    vid = id(v)
    cb_idx, kw_keys = (
        (0, ("function",)) if vid in _HO_ARG0_IDS
        else (1, ("func", "key")) if vid in _HO_ARG1_IDS
        else (2, ("key",)) if vid in _HO_ARG2_IDS
        else (None, ("key",)) if vid in _HO_KW_IDS
        else (None, ())
    )
    if not kw_keys:
        return None
    def _cb_ok(obj: Any) -> bool:
        return id(obj) in safe_ids and non_underscore_mut_spec(obj) is None
    if any(k in p_kw and not _cb_ok(p_kw[k]) for k in kw_keys):
        return -1
    if cb_idx is not None:
        return (-1 if not _cb_ok(p_args[cb_idx]) else None) if len(p_args) > cb_idx else (cb_idx - len(p_args))
    return None


def _library_mut_def(v: Any) -> tuple[Any, MutSpec] | None:
    """What a library function writes to by its own signature: ``out``, or its input when ``inplace`` is set. Any NumPy
    function may write to what it is given, since an array shares the memory of the tensor it comes from."""
    kind = type(v)
    module = (v.__module__ if kind is types.FunctionType or kind is types.BuiltinFunctionType
              else vars(type)["__module__"].__get__(v if issubclass(kind, type) else kind))
    package = module.partition(".")[0] if type(module) is str else ""
    if package == "numpy":
        return None, ("", -1, (), False, None, ())
    if kind is not types.FunctionType or package not in ("torch", "einops", "comfy_kitchen"):
        return None
    names = v.__code__.co_varnames[:v.__code__.co_argcount]
    if "inplace" in names:
        return False, ("inplace", names.index("inplace"), FALSE_CONST, True, None, ())
    if "out" in names:
        return None, ("out", -1, (), False, (names.index("out"),), ("out",))
    # Its own code names a write, as ``vector_to_parameters`` does.
    return (None, ("", -1, (), False, None, ())) if package == "torch" and any(map(is_inplace_attr, v.__code__.co_names)) else None


def non_underscore_mut_spec(raw: Any) -> MutSpec | None:
    """Return conditional mutation spec for non-underscore library mutators, adjusted for partial chains."""
    v, p_args, p_kw = _unwrap_partial_chain(raw)
    found = [(vars(mod).get(attr), safe_raw, spec) for mod_name, attr, safe_raw, spec in _COND_MUT_DEFS
             if is_plain_module(mod := sys.modules.get(mod_name))]
    if (own := _library_mut_def(v)) is not None:
        found.append((v, *own))
    for target, safe_raw, spec in found:
        if target is not None and v is target:
            flag_kw, flag_pos, safe_val, default_safe, target_pos, target_kws = spec
            n_p = len(p_args)
            if flag_pos < 0:
                adj_pos, adj_def = -1, False
            elif (flag_kw in p_kw and p_kw[flag_kw] is not safe_raw) or (n_p > flag_pos and p_args[flag_pos] is not safe_raw):
                adj_pos, adj_def = -1, False
            elif flag_kw in p_kw or n_p > flag_pos:
                adj_pos, adj_def = (1 << 20), True
            else:
                adj_pos, adj_def = flag_pos - n_p, default_safe
            adj_tpos = None if target_pos is None else tuple(p - n_p for p in target_pos if p >= n_p)
            return (flag_kw, adj_pos, safe_val, adj_def, adj_tpos, target_kws)
    return None


def non_underscore_mut_by_name(name: str) -> MutSpec | None:
    """Return conservative conditional mutation spec by op name when the callee reference is unresolved."""
    return _NAME_MUT_SPECS.get(name)


def non_underscore_call_mutates(
    specs: Any, fn_t: bool, ordered: list[Slot], n_pos: int, kw_pairs: list[tuple[str, Slot]],
) -> bool:
    """True when any conditional non-underscore torch op spec may mutate a tainted tensor argument."""
    any_arg_t = any(a[0] for a in ordered)
    for flag_kw, flag_pos, safe_val, default_safe, target_pos, target_kws in specs:
        target_t = (
            (fn_t or any_arg_t) if target_pos is None
            else (fn_t or any(p < n_pos and ordered[p][0] for p in target_pos)
                  or any(k in target_kws and s[0] for k, s in kw_pairs)))
        if not target_t:
            continue
        if flag_pos < 0:
            return True
        kw_flags = [s for k, s in kw_pairs if k == flag_kw]
        if kw_flags:
            if any(s[3] != safe_val for s in kw_flags):
                return True
        elif flag_pos < n_pos:
            if ordered[flag_pos][3] != safe_val:
                return True
        elif not default_safe:
            return True
    return False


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
        elif issubclass(type(obj), type) and (v := mro_member(obj, attr)) is not None:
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
