"""What ComfyUI's model loaders keep on a VAE, and when a split decode may go on beside them.

The classic loader (``ModelPatcher``) puts every weight on the device before
the decode, and a Worker builds its VAE that way. The dynamic loader
(``ModelPatcherDynamic``, ComfyUI's default on CUDA) keeps the file's weights
in host memory and hands each layer its weight as the layer runs. Both then
call the same torch operation, so the two decodes agree if the weight handed
over has the same bytes, dtype and layout. ``check_patcher`` and
``check_transfers`` accept the dynamic loader's own records and nothing else,
and ``handed`` gives the weight digest (``vae_decode_env``) the tensors the
layers are handed, through ComfyUI's own cast. Leaf module: the standard
library and sibling ``vae_decode_*`` leaves only.
"""
from __future__ import annotations

import sys
import types
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

from .vae_decode_code import NoCensus, qualified
from .vae_decode_instance import _MISSING, _lookup, attributes, held

_ON_MODEL = frozenset({"dynamic_vbars", "dynamic_pins", "dynamic_patchers", "comfy_writable"})
_ON_LAYER = frozenset({"_v", "_v_signature", "_v_weight", "_v_bias", "_v_relayout", "_v_block",
                       "_pin_state", "_pins", "_pin_subset"})
_DYNAMIC = "comfy.model_patcher.ModelPatcherDynamic"

# What the census leaves out. Placement flags, counters and the dynamic loader's records vary with
# local residency even when all the decoder settings agree. Transforms are checked separately.
LOADER_STATE = _ON_MODEL | _ON_LAYER | {
    "weight_function", "bias_function", "comfy_need_lazy_init_bias", "comfy_cast_weights", "prev_comfy_cast_weights",
    "comfy_patched_weights", "comfy_force_cast_weights", "weight_lowvram_function",
    "bias_lowvram_function", "seed_key", "_prefetch", "current_patcher",
    # A patch identifier and the placement and byte counters that ComfyUI updates on load and offload.
    "current_weight_patches_uuid", "model_loaded_weight_memory", "model_lowvram", "model_offload_buffer_memory",
}


@dataclass(frozen=True)
class Dynamic:
    """The live dynamic loader of one model: its device, its address range there and its record of host copies."""

    model: Any
    device: Any
    vbar: Any
    pins: Any


def _field(obj: Any, key: str) -> Any:
    data = attributes(obj)
    if key not in data or _lookup(type(obj), key) is not _MISSING:
        raise NoCensus(f"the decoder has an unverified placement field {key}")
    return data[key]


def check_links(vae: Any, model: Any) -> Any:
    """Require all four live links. Never follow a property or a fallback lookup."""
    patcher = _field(vae, "patcher")
    if (_field(vae, "first_stage_model") is not model or _field(model, "current_patcher") is not patcher
            or _field(patcher, "model") is not model):
        raise NoCensus("the current VAE placement does not point back to the same model and patcher")
    return patcher


def dynamic_loader(patcher: Any) -> Dynamic | None:
    """The model's dynamic loader when ``patcher`` is exactly ComfyUI's, or None for any other patcher."""
    module = sys.modules.get("comfy.model_patcher")
    cls = vars(module).get("ModelPatcherDynamic") if type(module) is types.ModuleType else None
    if type(cls) is not type or type(patcher) is not cls or qualified(cls) != _DYNAMIC:
        return None
    model, device = _field(patcher, "model"), _field(patcher, "load_device")
    vbars, pins, patchers = (_field(model, key) for key in ("dynamic_vbars", "dynamic_pins", "dynamic_patchers"))
    if (type(vbars) is not dict or type(pins) is not dict or type(patchers) is not set or id(patcher) not in patchers
            or type(pins.get(device)) is not dict or any(key != device for key in vbars)):
        raise NoCensus("the dynamic loader's records are not those of this VAE")
    if _field(model, "comfy_writable") is not False or pins[device].get("writable") is not False:
        raise NoCensus("the dynamic loader may write to this VAE's weights")
    return Dynamic(model, device, vbars.get(device), pins[device])


def check_patcher(patcher: Any, loader: Dynamic | None = None) -> None:
    """Refuse a patcher with anything to apply. The dynamic loader backs up each weight and buffer it moved."""
    for key in ("callbacks", "wrappers", "injections", "object_patches", "weight_wrapper_patches",
                "hook_patches", "cached_hook_patches", "patches", "hook_backup", "backup", "backup_buffers",
                "object_patches_backup"):
        value = _field(patcher, key)
        if type(value) is not dict or (value and (loader is None or key not in ("backup", "backup_buffers"))):
            raise NoCensus(f"the current patcher holds unverified {key}")
    if (any(_field(patcher, key) is not None for key in ("current_hooks", "forced_hooks", "hook_patches_backup"))
            or _field(patcher, "is_injected") is not False or _field(patcher, "force_cast_weights") is not False):
        raise NoCensus("the current patcher may inject a hook or override a cast")


def _is_record(loader: Dynamic, node: Any, key: str, value: Any) -> bool:
    """Whether ``value`` is what the dynamic loader itself keeps at ``key``, with no transfer in flight."""
    if key in _ON_MODEL:
        return node is loader.model  # dynamic_loader has read these
    if key == "_v":
        return (type(value) is tuple and len(value) == 3 and loader.vbar is not None and value[0] is loader.vbar
                and type(value[1]) is int and type(value[2]) is int)
    if key == "_pin_state":
        return value is loader.pins
    if key == "_pins":
        return type(value) is dict
    if key == "_pin_subset":
        return value is None or type(value) is str
    if key == "_v_relayout":
        return value is False
    return key != "_prefetch"  # the copy on the device and its signature: ``handed`` reads the bytes


def check_transfers(node: Any, loader: Dynamic | None = None) -> None:
    """Refuse a layer whose weight could be in flight, moved lazily by an unknown loader, or changed on the way."""
    own = held(node)
    for key in (*sorted(_ON_LAYER | _ON_MODEL), "_prefetch"):
        if _lookup(type(node), key) is not _MISSING or (
                key in own and (loader is None or not _is_record(loader, node, key, own[key]))):
            raise NoCensus("the decoder may have an outstanding or lazy weight transfer")
    for key in ("weight_lowvram_function", "bias_lowvram_function", "_compiled_call_impl"):
        value = _lookup(type(node), key)
        if own.get(key) is not None or (value is not _MISSING and value is not None):
            raise NoCensus(f"the decoder has an unverified {key}")
    for key in ("comfy_cast_weights", "comfy_force_cast_weights", "comfy_need_lazy_init_bias"):
        value, at = _lookup(type(node), key), own.get(key, False)
        lazy = loader is not None and key == "comfy_cast_weights" and at is True
        if key == "comfy_need_lazy_init_bias" and at is True and own.get("bias") is not None:
            continue  # the file, or ComfyUI's zeros for a bias it lacks, filled the layer when it was loaded
        if (at is not False and not lazy) or (value is not _MISSING and value is not False):
            raise NoCensus(f"the decoder may require an unverified {key}")


@dataclass(frozen=True)
class Handed:
    """One weight or bias that a layer is handed by ComfyUI's cast when it runs."""

    layer: Any
    name: str
    device: Any
    dtype: Any


def handed(vae: Any) -> dict[str, Handed]:
    """The state entries the dynamic loader hands over layer by layer, by name. Empty for the classic loader.

    ``NoCensus`` when the loader has not prepared the model for this decode,
    or keeps an entry in a dtype other than the VAE's, in which a Worker
    builds its copy. A ``Linear`` that ComfyUI built without weights keeps the
    file's own and records no dtype. ComfyUI casts it to the dtype of its input
    at each call, which is the VAE's in every decoder that splits
    (tests/test_vae_decode_two_processes.py).
    """
    patcher = getattr(vae, "patcher", None)
    loader = dynamic_loader(patcher) if patcher is not None else None
    if loader is None:
        return {}
    tensors = sys.modules["torch"].Tensor
    model = check_links(vae, loader.model).model
    if attributes(model).get("current_weight_patches_uuid") != _field(patcher, "patches_uuid"):
        raise NoCensus("the dynamic loader has not prepared this VAE")
    compute = _field(vae, "vae_dtype")
    out: dict[str, Handed] = {}
    for path, layer in model.named_modules():
        own = held(layer)
        lazy = own.get("comfy_cast_weights") is True
        for name in (*own.get("_parameters", ()), *own.get("_buffers", ())):
            tensor = own[name]
            if not isinstance(tensor, tensors) or not tensor.is_floating_point():
                continue
            waits = lazy and name in ("weight", "bias")
            dtype = own.get(f"{name}_comfy_model_dtype", tensor.dtype) or compute if waits else tensor.dtype
            key = f"{path}.{name}" if path else name
            if dtype != compute:
                raise NoCensus(f"the dynamic loader keeps {key} as {dtype} and a Worker as {compute}")
            if waits:
                out[key] = Handed(layer, name, loader.device, dtype)
    return out


def in_file_order(vae: Any, key: str, weight: Any) -> Any:
    """``weight``, or ``NoCensus`` when it lies in memory in another order than the file has it.

    Both sides compute with the file's order, and a convolution over another
    one can differ in the last bit. The strides say so where ``is_contiguous``
    does not: for a 1x1 convolution both orders put the values in the same
    places, and torch still picks the kernel by the strides. MiniMax H3's
    encoder is left out: ComfyUI rearranges its weights in place at an encode,
    and no decode runs it. A later ComfyUI cannot change that unnoticed. Every
    function that gets a unit's latent or pixels is held to a reviewed version
    (vae_decode_declarations.py, vae_decode_placement.py, vae_decode_capacity.py).
    """
    if weight.stride() != sys.modules["torch"].empty(weight.shape, device="meta").stride() and not (
            key.startswith("encoder.") and type(vae.first_stage_model).__module__ == "comfy.ldm.minimax.vae"):
        raise NoCensus(f"{key} lies in memory in another order than the file has it, which can change what it computes")
    return weight


@contextmanager
def as_handed(entry: Handed) -> Iterator[Any]:
    """The tensor ComfyUI's own cast gives the layer for ``entry``, held on the device while the block runs."""
    ops = sys.modules["comfy.ops"]
    with ops.CastBiasWeightContext(entry.layer, dtype=entry.dtype, bias_dtype=entry.dtype, device=entry.device,
                                   offloadable=True) as (weight, bias):
        yield weight if entry.name == "weight" else bias
