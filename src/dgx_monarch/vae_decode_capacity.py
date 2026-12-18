"""Verified consumers of host-local memory information in the decoder graph."""

from __future__ import annotations

import sys
import types
from typing import Any

from .vae_decode_code import NoCensus, _Reader, unwrapped
from .vae_decode_reads import reviewed_use

_MEMORY = "comfy.system_memory"
_MANAGEMENT = "comfy.model_management"
_ATTENTION = "comfy.ldm.modules.attention"

# Stop only when the reviewed code uses capacity to size chunks, attention
# work or pin buffers. A read by any other function is not this exception.
_CONSUMERS = {
    (_MEMORY, "_own_cgroup_dirs"): {(_MEMORY, "_cgroup_directories")},
    (_MEMORY, "_cgroup_directories"): {(_MEMORY, "_limited")},
    (_MEMORY, "_limited"): {(_MEMORY, "virtual_memory_available"), (_MEMORY, "virtual_memory_total")},
    (_MEMORY, "virtual_memory_available"): {(_MANAGEMENT, "get_free_memory"), (_MANAGEMENT, "ensure_pin_budget")},
    (_MEMORY, "virtual_memory_total"): {(_MANAGEMENT, "get_total_memory")},
    (_MANAGEMENT, "get_free_memory"): {
        (_ATTENTION, "attention_sub_quad"), (_ATTENTION, "attention_split"),
        ("comfy.ldm.modules.diffusionmodules.model", "slice_attention"),
        ("comfy.ldm.minimax.vae", "MiniMaxH3VideoVAE._decode_tile_row"),
    },
    (_MANAGEMENT, "get_total_memory"): {
        ("comfy.ldm.lightricks.vae.causal_video_autoencoder", "get_max_chunk_size"),
        ("comfy.sd", "VAE.decode"),
    },
    (_MANAGEMENT, "ensure_pin_budget"): {
        (_MANAGEMENT, "HostWriter.__init__"), ("comfy.pinned_memory", "pin_memory"),
    },
    (_MANAGEMENT, "models_for_pin_eviction"): {(_MANAGEMENT, "free_model_pins")},
}


def _sensitive(fn: types.FunctionType) -> tuple[str, str] | None:
    module = fn.__globals__.get("__name__")
    if type(module) is not str:
        return None
    key = module, fn.__code__.co_qualname
    if key not in _CONSUMERS:
        return None
    source = sys.modules.get(module)
    if (type(source) is types.ModuleType and fn.__globals__ is vars(source)
            and unwrapped(vars(source).get(key[1])) is fn and type(vars(source).get("__file__")) is str):
        return key
    return None


def consumer(reader: _Reader, caller: types.FunctionType, value: Any, name: str) -> None:
    """Grant one edge only for a direct reference from the reviewed declaration."""
    if type(value) is not types.FunctionType:
        return
    fn = unwrapped(value)
    if type(fn) is not types.FunctionType:
        return
    key = _sensitive(fn)
    if key is None:
        return
    module = caller.__globals__.get("__name__")
    if (type(module) is not str or (module, caller.__code__.co_qualname) not in _CONSUMERS[key]
            or key[1] != name or not reviewed_use(caller, module)):
        raise NoCensus(f"the decoder has an unverified use of {key[1]} in {caller.__code__.co_qualname}")
    reader.approved[id(fn)] = reader.approved.get(id(fn), 0) + 1


def check_capacity(reader: _Reader) -> None:
    """A second alias, table, argument or closure cannot borrow a caller's approval."""
    for fn in reader.references:
        key = _sensitive(fn)
        if key is not None:
            remaining = reader.approved.get(id(fn), 0)
            if not remaining:
                raise NoCensus(f"the decoder holds an unverified reference to {key[1]}")
            reader.approved[id(fn)] = remaining - 1
