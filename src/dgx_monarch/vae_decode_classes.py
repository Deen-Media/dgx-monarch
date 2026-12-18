"""Class bindings, settings and lookup-order digests for VAE code censuses."""
from __future__ import annotations

import builtins
import dis
import hashlib
import importlib.util
import sys
import types
from collections.abc import Callable, Sequence
from enum import EnumType
from typing import Any

from .vae_decode_code import _BUILTIN, _METADATA, _PLAIN, NoCensus, _outside, _Reader, canonical, qualified
from .vae_decode_reads import IMPORT, _nested, global_reads, reviewed_use, top
from .vae_decode_state import _EXTERNAL_PACKAGES, _has_interior_target, _jump_targets, _mutable, _selection

_STATE_LIBRARY_PACKAGES = _EXTERNAL_PACKAGES | frozenset({"numpy", "psutil", "comfy_aimdo"})


def is_canonical_outside(cls: type) -> bool:
    name = qualified(cls)
    pkg = name.split(".", 1)[0]
    return (pkg in ("builtins", "torch") or pkg in sys.stdlib_module_names) and canonical(cls, frozenset((name,)))


def is_real_state_library(mod: str, source: dict[str, Any]) -> bool:
    pkg = top(mod)
    return ((pkg in _STATE_LIBRARY_PACKAGES or pkg in sys.stdlib_module_names)
            and isinstance(sys.modules.get(mod), types.ModuleType) and vars(sys.modules[mod]) is source)


def stateless_callable_ok(value: Any, cls: type) -> bool:
    """True only for an empty-dict, slotless object whose ``__call__`` never reads ``self``."""
    mro = vars(type)["__mro__"].__get__(cls)
    if (type(cls) is not type
            or any("__slots__" in vars(type)["__dict__"].__get__(b) for b in mro if b is not object)
            or any(k in vars(type)["__dict__"].__get__(b) for b in mro if b is not object
                   for k in ("__getattribute__", "__setattr__", "__delattr__"))):
        return False
    own = object.__getattribute__(value, "__dict__")
    call_fn = vars(type)["__dict__"].__get__(cls).get("__call__")
    if type(own) is not dict or own or type(call_fn) is not types.FunctionType or not call_fn.__code__.co_argcount:
        return False
    self_arg = call_fn.__code__.co_varnames[0]
    if self_arg in call_fn.__code__.co_cellvars or {"locals", "vars"}.intersection(call_fn.__code__.co_names):
        return False
    return not any(
        op.opname in ("LOAD_FAST", "LOAD_FAST_BORROW", "LOAD_DEREF", "STORE_FAST", "DELETE_FAST")
        and op.argval == self_arg
        for co in _nested(call_fn.__code__) for op in dis.get_instructions(co))

# The interpreter and installed dependency definitions are trusted. This is a
# bounded list of the library types used by the supported video decoders.
# Require the actual loaded object, including for a name imported under an alias.
_LIBRARY_CLASSES = frozenset({
    "contextlib.nullcontext", "functools.partial", "comfy_kitchen.tensor.base.QuantizedTensor",
    "torch.AcceleratorError", "torch.OutOfMemoryError", "torch.Tensor", "torch._C.Generator",
    "torch.amp.autocast_mode.autocast", "torch.autograd.grad_mode.no_grad",
    "torch.cuda.streams.Stream", "torch.xpu.streams.Stream", "torch.device", "torch.finfo", "torch.iinfo",
    "torch.nn.modules.activation.SiLU", "torch.nn.modules.batchnorm.BatchNorm2d",
    "torch.nn.modules.container.ModuleList", "torch.nn.modules.container.Sequential",
    "torch.nn.modules.dropout.Dropout", "torch.nn.modules.linear.Identity", "torch.nn.modules.module.Module",
    "torch.nn.modules.normalization.GroupNorm", "torch.nn.modules.padding.ZeroPad2d",
    "torch.nn.modules.upsampling.Upsample", "torch.nn.parameter.Parameter",
})
# The same identity check applies to inherited behavior, including the
# intermediate torch classes behind the supported Comfy layer constructors.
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
_LAYERS = frozenset({"Linear", "Conv1d", "Conv2d", "Conv3d", "GroupNorm", "BatchNorm2d", "LayerNorm", "RMSNorm",
                     "ConvTranspose1d", "ConvTranspose2d", "Embedding"})
_CONTAINER = frozenset({"comfy.ldm.modules.attention.AttentionTensorContainer"})
_STATE = frozenset({"comfy.model_management.CPUState"})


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
        if (kind is type and name in _LAYERS and canonical(cls, _OPERATIONS)
                and qualified(item) == qualified(cls) + "." + name):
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


def _class_binding(reader: _Reader, out: dict[str, str], cls: type, scope: frozenset[str]) -> str:
    key = qualified(cls)
    if canonical(cls, _LIBRARY_CLASSES):
        return "class:" + key
    if key.split(".", 1)[0] not in scope or (type(cls) is not type and not (type(cls) is EnumType and canonical(cls, _STATE))):
        raise NoCensus(f"the decoder reads an unverified class {key}")
    for owner in _record_order(reader, out, cls):
        label = qualified(owner)
        if canonical(owner, _BASES):
            continue
        if label.split(".", 1)[0] not in scope or _outside(owner):
            raise NoCensus(f"the decoder inherits from an unverified class {label}")
        _record_class(reader, out, owner)
    return "class:" + key


_LEN = builtins.len
_MUTATING_METHODS = frozenset({
    "append", "extend", "insert", "pop", "popitem", "remove", "clear", "reverse", "sort", "update",
    "setdefault", "add", "discard", "difference_update", "intersection_update",
    "symmetric_difference_update", "__setitem__", "__delitem__", "__iadd__", "__imul__", "__ior__",
    "__iand__", "__isub__", "__ixor__",
})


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
    if nxt.opname in ("GET_ITER", "TO_BOOL", "POP_JUMP_IF_TRUE", "POP_JUMP_IF_FALSE"):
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
    if pos >= 0 and ops[pos].opname == "PRECALL":
        pos -= 1
    attrs: list[str] = []
    while pos >= 0 and ops[pos].opname == "LOAD_ATTR":
        attrs.append(str(ops[pos].argval))
        pos -= 1
    if pos < 0 or ops[pos].opname != "LOAD_GLOBAL":
        return False
    entries = _jump_targets(code)
    if entries is None or _has_interior_target(entries, ops[pos].offset, call.offset):
        return False
    value = fn.__globals__.get(str(ops[pos].argval))
    for attr in reversed(attrs):
        if not isinstance(value, types.ModuleType) or attr not in vars(value):
            return False
        value = vars(value)[attr]
    return isinstance(value, type) and canonical(value, _TORCH_MODULE)


def _writes_local(ins: dis.Instruction, name: str) -> bool:
    if not ins.opname.startswith(("STORE_FAST", "DELETE_FAST")):
        return False
    return name in ins.argval if isinstance(ins.argval, tuple) else ins.argval == name


def _global_attr_target(ops: list[dis.Instruction], idx: int) -> bool:
    """True when ``STORE_ATTR``/``DELETE_ATTR`` at ``idx`` mutates a global or closure object."""
    if idx < 1:
        return False
    prev = ops[idx - 1]
    if prev.opname in ("LOAD_GLOBAL", "LOAD_DEREF", "LOAD_CLASSDEREF"):
        return True
    if prev.opname == "LOAD_ATTR":
        pos = idx - 1
        while pos >= 0 and ops[pos].opname == "LOAD_ATTR":
            pos -= 1
        return pos >= 0 and ops[pos].opname in ("LOAD_GLOBAL", "LOAD_DEREF", "LOAD_CLASSDEREF")
    if prev.opname == "SWAP" and prev.arg == 2:
        for back in range(idx - 2, 0, -1):
            if ops[back].opname in ("STORE_ATTR", "STORE_FAST", "STORE_GLOBAL"):
                break
            if ops[back].opname == "COPY" and ops[back].arg == 1:
                return _global_attr_target(ops, back)
    return False


def check_module_uses(
    all_fns: Sequence[types.FunctionType],
    scope: frozenset[str],
    is_library: Callable[[str, dict[str, Any]], bool],
    library_packages: frozenset[str],
) -> None:
    """Refuse unresolved non-library bare module references and local imports."""
    allowed_pkgs = scope | library_packages | sys.stdlib_module_names
    for fn in all_fns:
        ns = fn.__globals__
        for read in global_reads(fn.__code__):
            if read[0] == IMPORT:
                _mark, level, mod_name, attr_name = read
                try:
                    resolved = (importlib.util.resolve_name("." * level + mod_name, ns.get("__package__"))
                                if level else mod_name)
                except (ImportError, ValueError):
                    raise NoCensus("the decoder imports an unverified module") from None
                mod_obj = sys.modules.get(resolved)
                val = vars(mod_obj).get(attr_name) if isinstance(mod_obj, types.ModuleType) else None
                if isinstance(val, types.ModuleType):
                    sub = str(getattr(val, "__name__", ""))
                    if top(sub) not in scope and not is_library(sub, vars(val)):
                        raise NoCensus(f"the decoder references an unverified module {sub}")
                continue
            if read[0] not in ns:
                continue
            val = ns[read[0]]
            for attr in read[1:]:
                if isinstance(val, types.ModuleType) and attr in vars(val):
                    val = vars(val)[attr]
                else:
                    val = None
                    break
            if isinstance(val, types.ModuleType):
                mod = str(getattr(val, "__name__", ""))
                if top(mod) not in scope and not is_library(mod, vars(val)):
                    raise NoCensus(f"the decoder references an unverified module {mod}")
        for code in _nested(fn.__code__):
            ops = list(dis.get_instructions(code))
            consts: list[Any] = []
            for op in ops:
                if op.opname == "LOAD_CONST":
                    consts = [*consts, op.argval][-2:]
                    continue
                if op.opname == "IMPORT_NAME":
                    level = consts[0] if len(consts) == 2 and type(consts[0]) is int else 0
                    fromlist = consts[1] if len(consts) == 2 else None
                    try:
                        resolved = (importlib.util.resolve_name("." * level + str(op.argval), ns.get("__package__"))
                                    if level else str(op.argval))
                    except (ImportError, ValueError):
                        raise NoCensus("the decoder imports an unverified module") from None
                    if not fromlist and top(resolved) not in allowed_pkgs:
                        raise NoCensus(f"the decoder imports an unverified module {resolved}")
                consts = []


def _containers_readonly(
    all_fns: Sequence[types.FunctionType], inactive: set[types.FunctionType], has_external: bool,
) -> bool:
    """True when no inspected decoder function can mutate or pass a container to external code."""
    if has_external:
        return False
    for fn in all_fns:
        is_ctor = fn in inactive and fn.__code__.co_name == "__init__"
        for code in _nested(fn.__code__):
            if _MUTATING_METHODS.intersection(code.co_names) or {
                "getattr", "setattr", "delattr", "vars", "__dict__",
            }.intersection(code.co_names):
                return False
            for op in dis.get_instructions(code):
                if (op.opname in ("STORE_SUBSCR", "DELETE_SUBSCR", "STORE_GLOBAL", "DELETE_GLOBAL")
                        or op.opname.startswith("INPLACE_")
                        or (op.opname == "BINARY_OP" and str(op.argrepr).endswith("="))):
                    return False
                if not is_ctor and op.opname in ("STORE_ATTR", "DELETE_ATTR"):
                    return False
    return True


def _ctor_local_instance_store(
    fn: types.FunctionType, code: types.CodeType, ops: list[dis.Instruction], idx: int,
    self_name: str, class_attrs: set[str],
) -> bool:
    """Allow constructor attribute stores only on un-rebound self or freshly constructed torch.nn.Module children."""
    op = ops[idx]
    if code is not fn.__code__ or idx < 1 or self_name in code.co_cellvars:
        return False
    if any(_writes_local(ins, self_name) for ins in ops):
        return False
    prev = ops[idx - 1]
    if prev.opname in ("LOAD_FAST", "LOAD_FAST_BORROW") and prev.argval == self_name:
        return True
    if op.opname == "STORE_ATTR" and prev.opname == "SWAP" and prev.arg == 2:
        entries = _jump_targets(code)
        if entries is None:
            return False
        for back in range(idx - 2, 0, -1):
            if ops[back].opname in ("STORE_ATTR", "STORE_FAST", "STORE_GLOBAL"):
                break
            if (ops[back].opname == "COPY" and ops[back].arg == 1
                    and ops[back - 1].opname in ("LOAD_FAST", "LOAD_FAST_BORROW")
                    and ops[back - 1].argval == self_name
                    and ops[back + 1].opname == "LOAD_ATTR" and ops[back + 1].argval == op.argval
                    and not _has_interior_target(entries, ops[back - 1].offset, op.offset)):
                return True
    if op.opname == "DELETE_ATTR" or op.argval in class_attrs or "__class__" in code.co_names or "type" in code.co_names:
        return False
    if prev.opname in ("LOAD_FAST", "LOAD_FAST_BORROW") and prev.argval != self_name:
        var = str(prev.argval)
        n_params = (code.co_argcount + code.co_kwonlyargcount
                    + bool(code.co_flags & 0x04) + bool(code.co_flags & 0x08))
        if var in code.co_varnames[:n_params] or var in code.co_cellvars:
            return False
        var_stores = [i for i, ins in enumerate(ops) if _writes_local(ins, var)]
        return bool(var_stores) and all(
            ops[i].opname == "STORE_FAST" and i >= 1 and _is_torch_module_call(fn, code, ops, i - 1)
            for i in var_stores)
    if (idx >= 2 and prev.opname == "LOAD_ATTR"
            and ops[idx - 2].opname in ("LOAD_FAST", "LOAD_FAST_BORROW")
            and ops[idx - 2].argval == self_name):
        child_stores = [i for i, ins in enumerate(ops) if ins.opname == "STORE_ATTR" and ins.argval == prev.argval]
        return bool(child_stores) and all(
            i >= 2 and ops[i - 1].opname in ("LOAD_FAST", "LOAD_FAST_BORROW") and ops[i - 1].argval == self_name
            and _is_torch_module_call(fn, code, ops, i - 2)
            for i in child_stores)
    return False


def check_class_state(
    all_fns: Sequence[types.FunctionType],
    inactive: set[types.FunctionType],
    classes: Sequence[type],
    lookup_strings: Any,
    *,
    has_external: bool = False,
) -> None:
    """Reject mutations of class-held mutable containers, shared class attributes, or global objects."""
    class_mutables: dict[str, list[Any]] = {}
    class_attrs: set[str] = set()
    for owner in classes:
        for name, item in vars(type)["__dict__"].__get__(owner).items():
            if (name in _METADATA
                    or type(item) in (types.FunctionType, staticmethod, classmethod, property, type)
                    or isinstance(item, _BUILTIN)):
                continue
            class_attrs.add(name)
            if _mutable(item):
                class_mutables.setdefault(name, []).append(item)
    readonly: bool | None = None
    for fn in all_fns:
        is_ctor = fn in inactive and fn.__code__.co_name == "__init__"
        self_name = fn.__code__.co_varnames[0] if is_ctor and fn.__code__.co_argcount else None
        for code in _nested(fn.__code__):
            if class_mutables and any(k in code.co_names for k in ("getattr", "setattr", "vars", "__dict__")):
                if lookup_strings(fn, code).intersection(class_mutables):
                    raise NoCensus("the decoder inspects mutable class state dynamically")
            if not is_ctor and class_attrs and any(k in code.co_names for k in ("setattr", "delattr", "vars", "__dict__")):
                if lookup_strings(fn, code).intersection(class_attrs):
                    raise NoCensus("the decoder may mutate class state dynamically")
            if is_ctor and any(k in code.co_names for k in ("setattr", "delattr")):
                if not reviewed_use(fn, str(fn.__globals__.get("__name__", ""))):
                    raise NoCensus("a decoder constructor may mutate shared state")
            ops = list(dis.get_instructions(code))
            for idx, op in enumerate(ops):
                if op.opname in ("LOAD_ATTR", "LOAD_METHOD") and op.argval in class_mutables:
                    for val in class_mutables[op.argval]:
                        if _pure_empty_list_read(fn, code, ops, idx, val):
                            continue
                        try:
                            _selection(val, ops, idx + 1, alternatives=True)
                        except NoCensus:
                            if is_ctor:
                                raise
                            if readonly is None:
                                readonly = _containers_readonly(all_fns, inactive, has_external)
                            if not readonly:
                                raise
                if op.opname not in ("STORE_ATTR", "DELETE_ATTR"):
                    continue
                if is_ctor:
                    if self_name is None or not _ctor_local_instance_store(
                            fn, code, ops, idx, self_name, class_attrs):
                        if not reviewed_use(fn, str(fn.__globals__.get("__name__", ""))):
                            raise NoCensus("a decoder constructor may mutate shared state")
                elif op.argval in class_attrs or _global_attr_target(ops, idx):
                    if not ((op.argval == "LARGEST_AIMDO_CASTED_WEIGHT"
                             and code.co_qualname == "cast_modules_with_vbar.<locals>.ensure_offload_stream"
                             and reviewed_use(fn, "comfy.ops"))
                            or (op.argval == "TOTAL_PINNED_MEMORY"
                                and code.co_qualname in ("pin_memory", "get_pin")
                                and reviewed_use(fn, "comfy.pinned_memory"))):
                        raise NoCensus(f"the decoder may mutate shared attribute {op.argval}")
