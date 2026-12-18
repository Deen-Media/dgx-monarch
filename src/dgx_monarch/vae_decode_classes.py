"""Class bindings, settings and lookup-order digests for VAE code censuses."""
from __future__ import annotations

import hashlib
import sys
import types
from enum import EnumType

from .vae_decode_code import _METADATA, _PLAIN, NoCensus, _outside, _Reader, canonical, qualified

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
