"""What each process sets for its own memory and transfers, and a decode's pixels do not depend on.

ComfyUI's start turns DynamicVRAM and the asynchronous allocator on in the
driver only. For the length of a prompt, its executor says how much host
memory to keep free and which cached node outputs to drop for it. Earlier
nodes leave streams, cast buffers and pinned memory, and on unified memory a
Worker runs without streams. Two start options say how much memory to pin and
how to copy. These values steer how layers are built, where their weights wait
and which stream copies them, never what a layer computes.
``process_state`` leaves them out of the comparison for the reviewed ComfyUI
functions that read them and for no other reader. Leaf module: the standard
library and sibling ``vae_decode_*`` leaves only.
"""
from __future__ import annotations

import builtins
import functools
import sys
import types
from importlib.machinery import ModuleSpec
from pathlib import Path
from typing import Any

from .vae_decode_instance import _bases, _members
from .vae_decode_instructions import instructions_of
from .vae_decode_reads import _nested, _same_constant, is_type, loaded_root, reviewed_use

_CACHE = "comfy_execution.caching"
_MM = "comfy.model_management"
_STREAM_READERS = {(_MM, "get_offload_stream"), (_MM, "sync_all_offload_streams")}
# Each value by the module that holds it: the types ComfyUI gives it, and its reviewed readers. A pending
# cast (PENDING_VBAR_CASTS) is a transfer in flight, not bookkeeping, so it is still compared.
_VALUES: dict[tuple[str, str], tuple[tuple[type, ...], set[tuple[str, str]]]] = {
    ("comfy.memory_management", "aimdo_enabled"): ((bool,), {
        ("comfy.ops", "disable_weight_init.Linear.__init__"),
        ("comfy.ops", "disable_weight_init.Linear._load_from_state_dict"),
        ("comfy.ops", "disable_weight_init.Embedding.__init__"),
        ("comfy.ops", "disable_weight_init.Embedding._load_from_state_dict")}),
    ("comfy.memory_management", "RAM_CACHE_HEADROOM"): (
        (int,), {("comfy.pinned_memory", "pin_memory"), (_MM, "ensure_pin_budget")}),
    ("comfy.memory_management", "extra_ram_release_callback"): (
        (type(None), types.MethodType), {("comfy.memory_management", "extra_ram_release")}),
    ("comfy.ops", "args.cuda_malloc"): ((bool,), {("comfy.ops", "cast_bias_weight")}),
    ("comfy.ops", "args.high_ram"): ((bool,), {("comfy.ops", "cast_modules_with_vbar")}),
    (_MM, "args.high_ram"): ((bool,), {(_MM, "ensure_pin_budget"), (_MM, "pinned_hostbuf_size")}),
    (_MM, "args.force_non_blocking"): ((bool,), {(_MM, "device_supports_non_blocking")}),
    (_MM, "DISABLE_PINNED_MEMORY"): (
        (bool,), {("comfy.pinned_memory", "get_pin"), ("comfy.pinned_memory", "pin_memory")}),
    (_MM, "MAX_PINNED_MEMORY"): ((int, float), {(_MM, "ensure_pin_registerable"), (_MM, "free_registrations")}),
    (_MM, "TOTAL_PINNED_MEMORY"): ((int,), {(_MM, "ensure_pin_registerable")}),
    (_MM, "DIRTY_MMAPS"): ((set,), {(_MM, "mark_mmap_dirty")}),
    (_MM, "NUM_STREAMS"): ((int,), _STREAM_READERS),
    (_MM, "STREAMS"): ((dict,), _STREAM_READERS),
    (_MM, "stream_counters"): ((dict,), _STREAM_READERS),
    (_MM, "STREAM_CAST_BUFFERS"): ((dict,), {(_MM, "get_cast_buffer")}),
    (_MM, "STREAM_AIMDO_CAST_BUFFERS"): ((dict,), {(_MM, "get_aimdo_cast_buffer")}),
    (_MM, "LARGEST_CASTED_WEIGHT"): ((tuple,), {(_MM, "get_cast_buffer")}),
    (_MM, "LARGEST_AIMDO_CASTED_WEIGHT"): ((tuple,), {("comfy.ops", "cast_modules_with_vbar")}),
}


def process_state(fn: types.FunctionType, module: str, name: str, value: Any, source: dict[str, Any]) -> bool:
    """Whether ``fn`` is a reviewed reader of this one value, and the value is of a kind that ComfyUI itself sets."""
    entry, holder = _VALUES.get((module, name)), sys.modules.get(module)
    if (entry is None or type(holder) is not types.ModuleType or vars(holder) is not source
            or not is_type(value, entry[0]) or type(fn.__module__) is not str
            or (fn.__module__, fn.__code__.co_qualname) not in entry[1] or not reviewed_use(fn, fn.__module__)):
        return False
    return type(value) is not types.MethodType or _own_release(value)


def _own_release(callback: Any) -> bool:
    """Whether this is ``ram_release`` of ComfyUI's output cache, with it and all it calls as ComfyUI's files say."""
    module = sys.modules.get(_CACHE)
    cache = vars(module).get("RAMPressureCache") if type(module) is types.ModuleType else None
    if (type(callback) is not types.MethodType or type(cache) is not type or type(callback.__self__) is not cache
            or callback.__func__ is not _members(cache).get("ram_release")):
        return False
    root = loaded_root()
    pending, seen = [(callback.__func__, "RAMPressureCache.ram_release")], set[tuple[int, str]]()
    while pending:
        fn, name = pending.pop()
        if (id(fn), name) in seen:
            continue
        seen.add((id(fn), name))
        if root is None or len(seen) > 64 or not _as_in_file(fn, name, Path(root)):
            return False
        for step in (step for code in _nested(fn.__code__) for step in instructions_of(code)):
            held: list[tuple[Any, str]] = []
            if step.opname == "LOAD_GLOBAL":
                held = [(fn.__globals__.get(step.argval), step.argval)]
            elif step.opname in ("LOAD_ATTR", "LOAD_METHOD"):
                held = [(_members(owner).get(step.argval), f"{owner.__qualname__}.{step.argval}")
                        for owner in _bases(cache) if owner is not object]
            pending += [(value, name) for value, name in held if type(value) is types.FunctionType]
    return True


def _as_in_file(fn: types.FunctionType, qualname: str, root: Path) -> bool:
    """Whether a live function is the one that its module in the ComfyUI folder ``root`` defines by this name."""
    name = fn.__module__
    module = sys.modules.get(name) if type(name) is str else None
    if (type(module) is not types.ModuleType or vars(module) is not fn.__globals__ or fn.__closure__ is not None
            or fn.__builtins__ is not vars(builtins) or fn.__code__.co_qualname != qualname):
        return False
    filename, spec = vars(module).get("__file__"), vars(module).get("__spec__")
    if (type(filename) is not str or fn.__code__.co_filename != filename or type(spec) is not ModuleSpec
            or spec.origin != filename):
        return False
    path = root.joinpath(*name.split(".")).with_suffix(".py")
    try:
        if Path(filename).resolve(strict=True) != path.resolve(strict=True):
            return False
        info = path.stat()
        codes = _defined(path, (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns))
    except (OSError, ValueError, SyntaxError):
        return False
    return any(_same_constant(fn.__code__, code) for code in codes.get(qualname, ()))


@functools.lru_cache(maxsize=16)
def _defined(path: Path, stamp: tuple[int, ...]) -> dict[str, list[types.CodeType]]:
    """Every function body in a source file by qualified name. The file is compiled and never run."""
    found: dict[str, list[types.CodeType]] = {}
    for code in _nested(compile(path.read_bytes(), str(path), "exec", dont_inherit=True)):
        found.setdefault(code.co_qualname, []).append(code)
    return found
