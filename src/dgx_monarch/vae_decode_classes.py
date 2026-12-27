"""Class bindings, settings and lookup-order digests for VAE code censuses."""
from __future__ import annotations

import argparse
import builtins
import dis
import hashlib
import importlib.util
import sys
import types
from collections.abc import Sequence
from enum import EnumType
from typing import Any

from .vae_decode_code import _BUILTIN, _METADATA, _PLAIN, NoCensus, _outside, _Reader, canonical, qualified
from .vae_decode_graph import TORCH_STORES, check_module_mutators, check_store_and_tensors
from .vae_decode_instructions import instructions_of
from .vae_decode_reads import IMPORT, _nested, global_reads, is_plain_module, is_type, reviewed_use, top, walk_values
from .vae_decode_state import _EXTERNAL_PACKAGES, _has_interior_target, _jump_targets, _mutable, _selection
from .vae_decode_wrappers import loaded_locals, writes_local
from .vae_decode_writes import check_tensor_state

_STATE_LIBRARY_PACKAGES = _EXTERNAL_PACKAGES | frozenset({"numpy", "psutil", "comfy_aimdo"})


def is_canonical_outside(cls: type) -> bool:
    name = qualified(cls)
    return (name.split(".", 1)[0] in ("builtins", "torch") or name.split(".", 1)[0] in sys.stdlib_module_names) and canonical(cls, frozenset((name,)))


def is_real_state_library(mod: str, source: dict[str, Any]) -> bool:
    return ((top(mod) in _STATE_LIBRARY_PACKAGES or top(mod) in sys.stdlib_module_names)
            and is_plain_module(sys.modules.get(mod)) and vars(sys.modules[mod]) is source)


def stateless_callable_ok(value: Any, cls: type) -> bool:
    """True only for an empty-dict, slotless object whose ``__call__`` never reads ``self``."""
    mro = vars(type)["__mro__"].__get__(cls)
    if type(cls) is not type:
        return False
    dict_desc: Any = None
    for base in (b for b in mro if b is not object):
        bdict = vars(type)["__dict__"].__get__(base)
        if "__slots__" in bdict or any(k in bdict for k in ("__getattribute__", "__setattr__", "__delattr__")):
            return False
        if "__dict__" in bdict:
            desc = bdict["__dict__"]
            if type(desc) is not types.GetSetDescriptorType or getattr(desc, "__objclass__", None) is not base:
                return False
            dict_desc = desc if dict_desc is None else dict_desc
    if dict_desc is None:
        return False
    own, call_fn = dict_desc.__get__(value, cls), vars(type)["__dict__"].__get__(cls).get("__call__")
    if type(own) is not dict or own or type(call_fn) is not types.FunctionType or not call_fn.__code__.co_argcount:
        return False
    self_arg = call_fn.__code__.co_varnames[0]
    if self_arg in call_fn.__code__.co_cellvars or {"locals", "vars"}.intersection(call_fn.__code__.co_names):
        return False
    return not any(writes_local(op, self_arg) or self_arg in loaded_locals(op)
                   for co in _nested(call_fn.__code__) for op in instructions_of(co))

# The interpreter and installed dependency definitions are trusted. This is a bounded list of the library types used
# by the supported video decoders. Require the actual loaded object, including for a name imported under an alias.
_LIBRARY_CLASSES = frozenset({
    "contextlib.nullcontext", "functools.partial", "comfy_kitchen.tensor.base.QuantizedTensor",
    "torch.AcceleratorError", "torch.OutOfMemoryError", "torch.Tensor", "torch._C.Generator",
    "torch.amp.autocast_mode.autocast", "torch.autograd.grad_mode.no_grad", "torch.cuda.streams.Stream",
    "torch.xpu.streams.Stream", "torch.device", "torch.finfo", "torch.iinfo", "torch.nn.modules.activation.SiLU",
    "torch.nn.modules.batchnorm.BatchNorm2d", "torch.nn.modules.container.ModuleList",
    "torch.nn.modules.container.Sequential", "torch.nn.modules.dropout.Dropout", "torch.nn.modules.linear.Identity",
    "torch.nn.modules.module.Module", "torch.nn.modules.normalization.GroupNorm", "torch.nn.modules.padding.ZeroPad2d",
    "torch.nn.modules.upsampling.Upsample", "torch.nn.parameter.Parameter",
})
_BASES = frozenset({
    "builtins.object", "builtins.tuple", "builtins.Exception", "builtins.BaseException", "enum.Enum", "abc.ABC",
    "torch.nn.modules.module.Module", "torch.nn.modules.linear.Linear", "torch.nn.modules.sparse.Embedding",
    "torch.nn.modules.batchnorm.BatchNorm2d", "torch.nn.modules.batchnorm._BatchNorm",
    "torch.nn.modules.batchnorm._NormBase", "torch.nn.modules.normalization.GroupNorm",
    "torch.nn.modules.normalization.LayerNorm", "torch.nn.modules.normalization.RMSNorm",
    "torch.nn.modules.conv.Conv1d", "torch.nn.modules.conv.Conv2d", "torch.nn.modules.conv.Conv3d",
    "torch.nn.modules.conv.ConvTranspose1d", "torch.nn.modules.conv.ConvTranspose2d",
    "torch.nn.modules.conv._ConvNd", "torch.nn.modules.conv._ConvTransposeNd",
})
_TUPLES = frozenset({"comfy.memory_management.TensorGeometry", "comfy.ldm.modules.sub_quadratic_attention.AttnChunk"})
_OPERATIONS = frozenset({"comfy.ops.disable_weight_init"})
_CONTAINER, _STATE = frozenset({"comfy.ldm.modules.attention.AttentionTensorContainer"}), frozenset({"comfy.model_management.CPUState"})


def _class_settings(reader: _Reader, cls: type) -> str:
    """Compare the data on a decoder class, in addition to its code."""
    if id(cls) in reader.settings:
        return reader.settings[id(cls)]
    namespace = vars(type)["__dict__"].__get__(cls)
    fields: list[tuple[str, str]] = []
    for name, item in sorted(namespace.items()):
        kind = type(item)
        if name in _METADATA or any(kind is scalar for scalar in _PLAIN):
            continue  # methods and plain settings are already in of_class
        if kind is types.FunctionType or kind is staticmethod or kind is classmethod or kind is property:
            continue
        if type(cls) is EnumType and canonical(cls, _STATE):
            if kind is cls and name in ("CPU", "GPU", "MPS"):
                fields.append((name, reader._capture(vars(item)["_value_"])))
            elif name not in ("_member_map_", "_member_names_", "_member_type_", "_new_member_",
                              "_unhashable_values_", "_value2member_map_", "_hashable_values_",
                              "_unhashable_values_map_"):
                raise NoCensus("unexpected device state")
            continue
        if (name == "tensor" and kind is types.MemberDescriptorType and item.__objclass__ is cls
                and item.__name__ == name and canonical(cls, _CONTAINER)):
            fields.append((name, "slot"))
            continue
        if canonical(cls, _TUPLES) and kind is vars(sys.modules["_collections"]).get("_tuplegetter"):
            # A named tuple field is a fixed index into the tuple.
            fields.append((name, reader._capture(item.__reduce__()[1][0])))
            continue
        if (kind is type and canonical(cls, _OPERATIONS)
                and qualified(item) == qualified(cls) + "." + name):
            # A layer class ComfyUI defines here. Its code and settings are compared like any other class.
            reader.defaults.append(item)
            continue
        fields.append((name, reader._capture(item)))
    result = hashlib.sha256(repr(fields).encode()).hexdigest()
    reader.settings[id(cls)] = result
    return result


def _record_class(reader: _Reader, out: dict[str, str], owner: type, *, settings: bool = True) -> None:
    """Instance, class-cell and global lookups share the same class state."""
    label = qualified(owner)
    out["class " + label] = reader.of_class(owner)
    if settings:
        proof = _class_settings(reader, owner)
        if out.setdefault("settings " + label, proof) != proof:
            raise NoCensus(f"the decoder reads conflicting settings for {label}")


def _record_order(reader: _Reader, out: dict[str, str], cls: type) -> tuple[type, ...]:
    """Check the lookup order once per live class and compare it across matching labels."""
    if id(cls) in reader.orders:
        return reader.orders[id(cls)]
    owners: tuple[type, ...] = vars(type)["__mro__"].__get__(cls)
    if not owners or owners[0] is not cls:
        raise NoCensus("the decoder has an unreadable class order")
    if len(owners) > 4096 or len(reader.orders) >= 4096:
        raise NoCensus("too many decoder classes to compare")
    labels: list[str] = []
    for owner in owners:
        label = qualified(owner)
        if label in _BASES or label in _LIBRARY_CLASSES or _outside(owner):
            if not canonical(owner, frozenset((label,))):
                raise NoCensus(f"the decoder inherits from an unverified class {label}")
        labels.append(label)
    if len(set(labels)) != len(labels):
        raise NoCensus("the decoder has ambiguous base class names")
    bases = hashlib.sha256(repr(labels).encode()).hexdigest()
    key = labels[0]
    if out.setdefault("bases " + key, bases) != bases:
        raise NoCensus(f"the decoder reads conflicting bases for {key}")
    reader.orders[id(cls)] = owners
    return owners


def _class_binding(reader: _Reader, out: dict[str, str], cls: type, scope: frozenset[str],
                   caller: Any = None, direct: bool = False) -> str:
    key = qualified(cls)
    if canonical(cls, _LIBRARY_CLASSES):
        return "class:" + key
    if key.split(".", 1)[0] not in scope or (type(cls) is not type and not (type(cls) is EnumType and canonical(cls, _STATE))):
        raise NoCensus(f"the decoder reads an unverified class {key}")
    order = _record_order(reader, out, cls)
    reader.bound_classes.update((caller, id(o), direct) for o in order)
    for owner in order:
        label = qualified(owner)
        if canonical(owner, _BASES):
            continue
        if label.split(".", 1)[0] not in scope or _outside(owner):
            raise NoCensus(f"the decoder inherits from an unverified class {label}")
        _record_class(reader, out, owner)
    return "class:" + key


_LEN = builtins.len


def _pure_empty_list_read(
    fn: types.FunctionType, code: types.CodeType, ops: list[dis.Instruction], idx: int, value: Any,
) -> bool:
    """Permit non-escaping read-only uses of an empty class-level list (len, iter, bool)."""
    if type(value) is not list or len(value) != 0:
        return False
    op = ops[idx]
    if op.opname != "LOAD_ATTR" or (sys.version_info >= (3, 12) and (op.arg is None or bool(op.arg & 1))):
        return False
    if idx + 1 >= len(ops):
        return False
    entries = _jump_targets(code)
    if entries is None:
        return False
    nxt = ops[idx + 1]
    if nxt.opname in ("GET_ITER", "TO_BOOL", "POP_JUMP_IF_TRUE", "POP_JUMP_IF_FALSE", "POP_JUMP_FORWARD_IF_TRUE",
                      "POP_JUMP_FORWARD_IF_FALSE", "POP_JUMP_BACKWARD_IF_TRUE", "POP_JUMP_BACKWARD_IF_FALSE"):
        return not _has_interior_target(entries, op.offset, nxt.offset)
    if idx < 2:
        return False
    namespace = fn.__globals__
    if (type(namespace) is not dict or "len" in namespace or fn.__builtins__ is not vars(builtins)
            or builtins.len is not _LEN or type(_LEN) is not types.BuiltinFunctionType
            or _LEN.__self__ is not builtins or _LEN.__name__ != "len"):
        return False
    load_len, recv = ops[idx - 2], ops[idx - 1]
    if (load_len.opname != "LOAD_GLOBAL" or load_len.argval != "len"
            or load_len.arg is None or not (load_len.arg & 1)
            or recv.opname not in ("LOAD_FAST", "LOAD_FAST_BORROW")):
        return False
    call_pos = idx + 1
    if call_pos < len(ops) and ops[call_pos].opname == "PRECALL" and ops[call_pos].arg == 1:
        call_pos += 1
    if call_pos >= len(ops):
        return False
    call = ops[call_pos]
    return call.opname == "CALL" and call.arg == 1 and not _has_interior_target(entries, load_len.offset, call.offset)


_TORCH_MODULE = frozenset({"torch.nn.modules.module.Module"})


def _is_torch_module_call(
    fn: types.FunctionType, code: types.CodeType, ops: list[dis.Instruction], call_idx: int,
) -> bool:
    """True when ``ops[call_idx]`` is a zero-arg call to canonical ``torch.nn.Module``."""
    call = ops[call_idx]
    if call.opname != "CALL" or call.arg != 0:
        return False
    pos = call_idx - 1
    if pos >= 0 and ops[pos].opname in ("PRECALL", "PUSH_NULL"):
        pos -= 1
    attrs: list[str] = []
    while pos >= 0 and (ops[pos].opname == "LOAD_ATTR" or (not attrs and ops[pos].opname == "LOAD_METHOD")):
        attrs.append(str(ops[pos].argval))
        pos -= 1
    if pos < 0 or ops[pos].opname != "LOAD_GLOBAL":
        return False
    entries = _jump_targets(code)
    if entries is None or call.offset in entries or _has_interior_target(entries, ops[pos].offset, call.offset):
        return False
    value = fn.__globals__.get(str(ops[pos].argval))
    for attr in reversed(attrs):
        if not is_plain_module(value) or attr not in vars(value):
            return False
        value = vars(value)[attr]
    return issubclass(type(value), type) and isinstance(value, type) and canonical(value, _TORCH_MODULE)


def _lookup_class_attr(cls: type, attr: str) -> Any:
    for owner in vars(type)["__mro__"].__get__(cls):
        ns = vars(type)["__dict__"].__get__(owner)
        if attr in ns:
            return ns[attr]
    return None


def _collect_fn_values(fn: types.FunctionType) -> list[Any] | None:
    """Collect globals, closure cells, defaults, and function attributes referenced by ``fn``."""
    values: list[Any] = [*(fn.__defaults__ or ()), *((fn.__kwdefaults__ or {}).values()), *vars(fn).values()]
    for cell in fn.__closure__ or ():
        try:
            values.append(cell.cell_contents)
        except ValueError:
            pass
    ns = fn.__globals__
    for read in global_reads(fn.__code__):
        if read[0] == IMPORT:
            _mark, level, mod_name, attr_name = read
            try:
                resolved = importlib.util.resolve_name("." * level + mod_name, ns.get("__package__")) if level else mod_name
            except (ImportError, ValueError):
                return None
            mod_obj = sys.modules.get(resolved)
            if is_plain_module(mod_obj) and attr_name in vars(mod_obj):
                values.append(vars(mod_obj)[attr_name])
        elif read[0] in ns:
            val = ns[read[0]]
            values.append(val)
            for attr in read[1:]:
                if is_plain_module(val) or type(val) is argparse.Namespace or type(val) is types.SimpleNamespace:
                    val = vars(val).get(attr)
                elif issubclass(type(val), type):
                    val = _lookup_class_attr(val, attr)
                else:
                    val = None
                values.append(val)
        elif not _Reader.canonical_builtins(fn):
            return None
        elif read[0] in fn.__builtins__ and (read[0] not in ("getattr", "delattr") or fn.__builtins__[read[0]] is not getattr(builtins, read[0])):
            values.append(fn.__builtins__[read[0]])
    return values


def _has_mutator(fn: types.FunctionType, check: Any) -> bool:
    return (values := _collect_fn_values(fn)) is None or walk_values(values, check)
_READONLY_BUILTINS = frozenset({"abs", "all", "any", "hash", "isinstance", "issubclass", "iter", "len", "max", "min", "next", "repr", "sorted", "sum"})


def _containers_readonly(
    all_fns: Sequence[types.FunctionType], inactive: set[types.FunctionType],
    has_external: bool, class_vals: Sequence[Any] = (), classes: Sequence[type] = (), active_inits: Any = frozenset(),
) -> bool:
    """True when no inspected decoder function or class attribute can mutate a shared container."""
    from .vae_decode_reads import _MUTATING_METHODS, _MUTATING_OPERATORS, is_container_mutator

    allowed_ids = {id(f) for f in all_fns} | {id(t) for t in (
        bool, int, float, str, tuple, list, dict, set, frozenset, slice, range, enumerate, zip, map, filter,
        reversed, object, type, super, *classes)}
    bad_names = _MUTATING_METHODS | _MUTATING_OPERATORS | {"getattr", "setattr", "delattr", "vars", "globals", "__dict__"}

    def _unsafe_callee(val: Any) -> bool:
        if is_container_mutator(val) or is_plain_module(val) or any(b is types.ModuleType for b in vars(type)["__mro__"].__get__(type(val))):
            return True
        if (not callable(val) or id(val) in allowed_ids
                or (type(val) is types.MethodDescriptorType and id(getattr(val, "__objclass__", None)) in allowed_ids)
                or (type(val) is types.BuiltinFunctionType and id(val.__self__) in allowed_ids and val.__name__ == "__new__")):
            return False
        return not (type(val) is types.BuiltinFunctionType and val.__self__ is builtins and val.__name__ in _READONLY_BUILTINS)

    if has_external or walk_values(class_vals, _unsafe_callee):
        return False
    for fn in all_fns:
        inactive_ctor = fn in inactive and fn not in active_inits and fn.__code__.co_name == "__init__"
        if _has_mutator(fn, _unsafe_callee):
            return False
        for code in _nested(fn.__code__):
            if bad_names.intersection(code.co_names):
                return False
            for op in instructions_of(code):
                if (op.opname in ("IMPORT_NAME", "IMPORT_FROM", "STORE_SUBSCR", "DELETE_SUBSCR",
                                  "STORE_SLICE", "DELETE_SLICE", "STORE_GLOBAL", "DELETE_GLOBAL", "DELETE_ATTR")
                        or (op.opname == "STORE_ATTR" and not (inactive_ctor and code is fn.__code__))
                        or op.opname.startswith(("INPLACE_", "MATCH_"))
                        or (op.opname == "BINARY_OP" and str(op.argrepr).endswith("="))):
                    return False
    return True


def _top_fast_local(ins: dis.Instruction) -> str | None:
    loaded = () if ins.opname in ("LOAD_DEREF", "LOAD_CLASSDEREF", "LOAD_FROM_DICT_OR_DEREF") else loaded_locals(ins)
    return loaded[-1] if loaded else None


def _store_dominates(
    code: types.CodeType, ops: list[dis.Instruction], entries: list[int], s: int, u: int, attr: str = "",
) -> bool:
    if s >= u or (attr and any(ins.opname == "DELETE_ATTR" and ins.argval == attr for ins in ops)):
        return False
    handlers = getattr(dis.Bytecode(code), "exception_entries", None)
    if (handlers is not None and not any(e.start <= ops[s].offset for e in handlers)
            and not any("JUMP" in ins.opname or ins.offset in entries for ins in ops[:s + 1])):
        return True
    return not any(ins.offset in entries for ins in ops[s + 1:u + 1])


def _self_attr_store(code: types.CodeType, ops: list[dis.Instruction], idx: int, self_name: str) -> bool:
    """True when ``ops[idx]`` stores or deletes an attribute directly on an un-rebound ``self_name``."""
    op, entries = ops[idx], _jump_targets(code)
    if (idx < 1 or entries is None or op.offset in entries or self_name in code.co_cellvars
            or any(writes_local(ins, self_name) for ins in ops)):
        return False
    prev = ops[idx - 1]
    if _top_fast_local(prev) == self_name:
        return True
    if op.opname == "STORE_ATTR" and prev.opname == "SWAP" and prev.arg == 2:
        for back in range(idx - 2, 0, -1):
            if ops[back].opname in ("STORE_ATTR", "STORE_FAST", "STORE_GLOBAL"):
                break
            if (ops[back].opname == "COPY" and ops[back].arg == 1 and _top_fast_local(ops[back - 1]) == self_name
                    and ops[back + 1].opname == "LOAD_ATTR" and ops[back + 1].argval == op.argval
                    and not _has_interior_target(entries, ops[back - 1].offset, op.offset)):
                return True
    return False


def _ctor_local_instance_store(
    fn: types.FunctionType, code: types.CodeType, ops: list[dis.Instruction], idx: int,
    self_name: str, class_attrs: set[str], all_members: set[str] = frozenset(),  # type: ignore[assignment]
) -> bool:
    """Allow constructor attribute stores only on un-rebound self or dominated fresh torch.nn.Module children."""
    op = ops[idx]
    if code is not fn.__code__ or idx < 1 or self_name in code.co_cellvars:
        return False
    if _self_attr_store(code, ops, idx, self_name):
        return True
    entries, prev = _jump_targets(code), ops[idx - 1]
    if (entries is None or op.offset in entries or any(writes_local(ins, self_name) for ins in ops)
            or op.opname == "DELETE_ATTR" or op.argval in class_attrs or "__class__" in code.co_names or "type" in code.co_names):
        return False
    top_var = _top_fast_local(prev)
    if top_var is not None and top_var != self_name:
        n_params = code.co_argcount + code.co_kwonlyargcount + bool(code.co_flags & 0x04) + bool(code.co_flags & 0x08)
        if top_var in code.co_varnames[:n_params] or top_var in code.co_cellvars:
            return False
        var_stores = [i for i, ins in enumerate(ops) if writes_local(ins, top_var)]
        return bool(var_stores) and all(
            ops[i].opname == "STORE_FAST" and ops[i].offset not in entries and i >= 1
            and _is_torch_module_call(fn, code, ops, i - 1) for i in var_stores)
    if (idx >= 2 and prev.opname == "LOAD_ATTR" and prev.offset not in entries
            and prev.argval not in all_members and _top_fast_local(ops[idx - 2]) == self_name):
        child_stores = [i for i, ins in enumerate(ops) if ins.opname == "STORE_ATTR" and ins.argval == prev.argval]
        return (bool(child_stores) and any(_store_dominates(code, ops, entries, i, idx, str(prev.argval)) for i in child_stores)
                and all(i >= 2 and ops[i].offset not in entries and ops[i - 1].offset not in entries
                        and _top_fast_local(ops[i - 1]) == self_name and _is_torch_module_call(fn, code, ops, i - 2)
                        for i in child_stores))
    return False


def check_class_state(
    all_fns: Sequence[types.FunctionType], inactive: set[types.FunctionType], classes: Sequence[type],
    lookup_strings: Any, *, has_external: bool = False, attention_only: bool = False,
    direct_fns: set[int] | None = None, extra_vals: Sequence[Any] = (), settings: Any = None,
) -> None:
    """Reject mutations of class-held mutable containers, shared class attributes, or global objects."""
    from .vae_decode_reads import is_dynamic_attr_mutator
    from .vae_decode_wrappers import DYNAMIC_MUTATOR_NAMES, extract_class_values, has_dynamic_getattr, unsafe_init_ref

    class_mutables: dict[str, list[Any]] = {}
    active_inits, dead_methods, g_bufs = (settings.active_inits, settings.dead_methods, settings.buffers) if settings is not None else (frozenset(), frozenset(), frozenset())
    class_vals: list[Any] = [v for item in extra_vals for v in extract_class_values(item) if not is_type(v, (types.FunctionType, type))]
    class_attrs, all_members, exc_ctors, direct = set(), set(), set(), direct_fns or set()
    no_init_call = not any(unsafe_init_ref(fn, code, lookup_strings) for fn in all_fns for code in _nested(fn.__code__))
    for owner in classes:
        for name, item in vars(type)["__dict__"].__get__(owner).items():
            if (no_init_call and name == "__init__" and type(item) is types.FunctionType
                    and issubclass(owner, BaseException) and id(item) not in direct):
                exc_ctors.add(item)
            if name in _METADATA:
                continue
            all_members.add(name)
            if not (type(item) is types.WrapperDescriptorType and item.__objclass__ is owner and item.__name__ == name):
                class_vals.extend(v for v in extract_class_values(item) if not is_type(v, (types.FunctionType, type)))
            if is_type(item, (*_BUILTIN, types.FunctionType, staticmethod, classmethod, property, type)):
                continue
            class_attrs.add(name)
            if _mutable(item):
                class_mutables.setdefault(name, []).append(item)
    if walk_values(class_vals, lambda v: is_dynamic_attr_mutator(v) or v is builtins.getattr):
        raise NoCensus("the decoder may mutate attributes dynamically")
    if not attention_only:
        mod_callees = settings.mod_callees if settings is not None else {}
        g_bufs = check_tensor_state(all_fns, inactive | exc_ctors, active_inits, dead_methods, g_bufs, classes, mod_callees, reviewed_use, _has_mutator, _nested)
    readonly: bool | None = None
    for fn in all_fns:
        is_ctor = (fn in inactive or fn in exc_ctors) and fn.__code__.co_name == "__init__"
        fn_mod = str(fn.__globals__.get("__name__", ""))
        self_name, is_reviewed = (fn.__code__.co_varnames[0] if fn.__code__.co_argcount else None), reviewed_use(fn, fn_mod)
        if (fn_key := (fn_mod, fn.__code__.co_qualname)) == ("comfy.ldm.util", "get_obj_from_str"):
            from .vae_decode_wrappers import is_inactive_stock_loader
            is_reviewed = is_reviewed and is_inactive_stock_loader(fn, all_fns, inactive, classes, class_vals, lookup_strings, attention_only, reviewed_use=reviewed_use, has_mutator=_has_mutator, walk_values=walk_values, nested=_nested)
        elif fn_key == ("comfy.model_management", "cleanup_cast_module"):
            from .vae_decode_wrappers import is_reviewed_only_helper
            is_reviewed = is_reviewed and is_reviewed_only_helper(fn, all_fns, classes, class_vals, lookup_strings, attention_only, reviewed_use=reviewed_use, has_mutator=_has_mutator, walk_values=walk_values, nested=_nested)
        if (_has_mutator(fn, is_dynamic_attr_mutator) or _has_mutator(fn, lambda v: v is builtins.getattr)) and not is_reviewed:
            raise NoCensus("the decoder may mutate attributes dynamically")
        for code in _nested(fn.__code__):
            ops, watched = list(instructions_of(code)), set(class_mutables) | (set() if (attention_only or is_reviewed) else set(TORCH_STORES) | set(g_bufs))
            if watched and any(k in code.co_names for k in ("getattr", "setattr", "vars", "__dict__")) and lookup_strings(fn, code).intersection(watched):
                raise NoCensus("the decoder inspects mutable class state dynamically")
            if not attention_only and not is_reviewed:
                check_module_mutators(fn, code, ops, is_ctor, self_name, lookup_strings, _top_fast_local, writes_local)
            if not is_ctor and class_attrs and "delattr" in code.co_names and lookup_strings(fn, code).intersection(class_attrs):
                raise NoCensus("the decoder may mutate class state dynamically")
            if "getattr" in code.co_names and not is_reviewed and (lookup_strings(fn, code).intersection(DYNAMIC_MUTATOR_NAMES) or has_dynamic_getattr(code, ops)):
                raise NoCensus("the decoder may mutate attributes dynamically")
            if not is_reviewed and ({"setattr", "__setattr__", "__delattr__", "__getattribute__", "__getattr__", "__globals__", "__builtins__",
                  "globals", "locals", "exec", "__import__", "vars", "__dict__", "__annotations__", "__annotate__", "__doc__", "__slots__",
                  "__defaults__", "__kwdefaults__", "__code__", "__closure__", "__type_params__", "__self__", "__func__",
                  "__firstlineno__", "__static_attributes__", "keywords", "__reduce__", "__reduce_ex__", "__getstate__", "__setstate__", "fget", "__get__"}.intersection(code.co_names)
                 or any((op.opname in ("LOAD_GLOBAL", "LOAD_NAME", "LOAD_FROM_DICT_OR_GLOBALS") and op.argval in ("eval", "compile")) or op.opname.startswith("MATCH_") for op in ops)
                 or ((is_ctor or attention_only) and "delattr" in code.co_names)):
                raise NoCensus("the decoder may mutate attributes dynamically")
            for idx, op in enumerate(ops):
                if op.opname in ("LOAD_ATTR", "LOAD_METHOD", "LOAD_SUPER_ATTR"):
                    if not attention_only and check_store_and_tensors(ops, idx, op, is_reviewed):
                        continue
                    for val in class_mutables.get(op.argval, ()):
                        if _pure_empty_list_read(fn, code, ops, idx, val):
                            continue
                        try:
                            _selection(val, ops, idx + 1, alternatives=True)
                        except NoCensus:
                            if is_ctor:
                                raise
                            if readonly is None:
                                readonly = _containers_readonly(all_fns, inactive, has_external, class_vals, classes, active_inits)
                            if not readonly:
                                raise
                elif op.opname in ("STORE_ATTR", "DELETE_ATTR"):
                    if is_ctor:
                        if (self_name is None or not _ctor_local_instance_store(fn, code, ops, idx, self_name, class_attrs, all_members)) and not reviewed_use(fn, fn_mod):
                            raise NoCensus("a decoder constructor may mutate shared state")
                    elif op.argval in class_attrs or not reviewed_use(fn, fn_mod):
                        raise NoCensus(f"the decoder may mutate shared attribute {op.argval}")
