"""Class bindings, settings and lookup-order digests for VAE code censuses."""
from __future__ import annotations

import builtins
import dis
import hashlib
import sys
import types
from collections.abc import Sequence
from enum import EnumType
from typing import Any

from .vae_decode_code import _BUILTIN, _METADATA, _PLAIN, NoCensus, _outside, _Reader, canonical, qualified
from .vae_decode_reads import _nested, reviewed_use
from .vae_decode_state import _has_interior_target, _jump_targets, _mutable, _selection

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


def _containers_readonly(all_fns: Sequence[types.FunctionType], has_external: bool) -> bool:
    """True when no inspected decoder function can mutate or pass a container to external code."""
    if has_external:
        return False
    for fn in all_fns:
        for code in _nested(fn.__code__):
            if _MUTATING_METHODS.intersection(code.co_names) or {
                "getattr", "setattr", "delattr", "vars", "__dict__",
            }.intersection(code.co_names):
                return False
            if any(op.opname in ("STORE_SUBSCR", "DELETE_SUBSCR") for op in dis.get_instructions(code)):
                return False
    return True


def _ctor_local_instance_store(
    fn: types.FunctionType, code: types.CodeType, ops: list[dis.Instruction], idx: int,
    self_name: str, class_attrs: set[str],
) -> bool:
    """Allow constructor attribute stores only on self, self.<child>, or freshly built/iterated locals."""
    op = ops[idx]
    if code is not fn.__code__ or idx < 1:
        return False
    prev = ops[idx - 1]
    if prev.opname in ("LOAD_FAST", "LOAD_FAST_BORROW") and prev.argval == self_name:
        return True
    if op.opname == "STORE_ATTR" and prev.opname == "SWAP" and prev.arg == 2:
        for back in range(idx - 2, 0, -1):
            if ops[back].opname in ("STORE_ATTR", "STORE_FAST", "STORE_GLOBAL"):
                break
            if (ops[back].opname == "COPY" and ops[back].arg == 1
                    and ops[back - 1].opname in ("LOAD_FAST", "LOAD_FAST_BORROW")
                    and ops[back - 1].argval == self_name
                    and ops[back + 1].opname == "LOAD_ATTR" and ops[back + 1].argval == op.argval):
                return True
    if op.opname == "DELETE_ATTR" or "__class__" in code.co_names or "type" in code.co_names:
        return False
    if (idx >= 2 and op.argval not in class_attrs and prev.opname == "LOAD_ATTR"
            and ops[idx - 2].opname in ("LOAD_FAST", "LOAD_FAST_BORROW")
            and ops[idx - 2].argval == self_name):
        return True
    if prev.opname not in ("LOAD_FAST", "LOAD_FAST_BORROW"):
        return False
    if prev.argval in set(code.co_varnames[:code.co_argcount + code.co_kwonlyargcount]):
        return False
    stores = [i for i, ins in enumerate(ops) if ins.opname == "STORE_FAST" and ins.argval == prev.argval]
    if not stores:
        return False
    if all(i >= 4 and ops[i - 1].opname == "FOR_ITER" and ops[i - 2].opname == "GET_ITER"
           and ops[i - 3].opname == "LOAD_ATTR"
           and ops[i - 4].opname in ("LOAD_FAST", "LOAD_FAST_BORROW") and ops[i - 4].argval == self_name
           for i in stores):
        return True
    return op.argval not in class_attrs and all(i > 0 and ops[i - 1].opname in ("CALL", "FOR_ITER") for i in stores)


def check_class_state(
    all_fns: Sequence[types.FunctionType],
    inactive: set[types.FunctionType],
    classes: Sequence[type],
    lookup_strings: Any,
    *,
    has_external: bool = False,
) -> None:
    """Reject mutations of class-held mutable containers or shared class attributes."""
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
                                readonly = _containers_readonly(all_fns, has_external)
                            if not readonly:
                                raise
                if op.opname not in ("STORE_ATTR", "DELETE_ATTR"):
                    continue
                if is_ctor:
                    if self_name is None or not _ctor_local_instance_store(
                            fn, code, ops, idx, self_name, class_attrs):
                        if not reviewed_use(fn, str(fn.__globals__.get("__name__", ""))):
                            raise NoCensus("a decoder constructor may mutate shared state")
                elif op.argval in class_attrs:
                    raise NoCensus(f"the decoder may mutate class attribute {op.argval}")
