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

from .vae_decode_declarations import is_inplace_attr, is_native_tensor_mutator
from .vae_decode_reads import is_plain_module

_UNK_REF = -1
Slot = tuple[bool, str | None, str | None, int | str | tuple[str | None, ...] | None, frozenset[int] | None, bool]
EMPTY_SLOT: Slot = (False, None, None, None, None, False)
NULL_SLOT: Slot = (False, "null", None, None, None, False)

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
        return id(obj) in safe_ids and embed_max_norm_pos(obj) is None
    if any(k in p_kw and not _cb_ok(p_kw[k]) for k in kw_keys):
        return -1
    if cb_idx is not None:
        return (-1 if not _cb_ok(p_args[cb_idx]) else None) if len(p_args) > cb_idx else (cb_idx - len(p_args))
    return None


def embed_max_norm_pos(raw: Any) -> int | None:
    """Return max_norm positional index for torch.nn.functional.embedding aliases, -1 if pre-bound non-None."""
    fmod = sys.modules.get("torch.nn.functional")
    emb = vars(fmod).get("embedding") if is_plain_module(fmod) else None
    if emb is None:
        return None
    v, p_args, p_kw = _unwrap_partial_chain(raw)
    if v is not emb:
        return None
    if p_kw.get("max_norm") is not None or (len(p_args) >= 4 and p_args[3] is not None):
        return -1
    return (1 << 20) if "max_norm" in p_kw or len(p_args) >= 4 else (3 - len(p_args))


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
