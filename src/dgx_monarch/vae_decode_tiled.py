"""Lexical preconditions for a tiled Wan call, independent of dispatch.

Capture bare definitions before installation, check the installed pair,
and recheck every live binding at handoff. This does not establish the
actual calling frame, instance graph, placement or numerical equivalence.
"""
from __future__ import annotations

import argparse
import builtins
import contextlib
import inspect
import itertools
import stat
import sys
from importlib.machinery import ModuleSpec
from pathlib import Path
from types import CodeType, FunctionType, GetSetDescriptorType, MethodType
from typing import Any

from . import vae_decode_route as route
from .vae_decode_code import NoCensus, qualified
from .vae_decode_reads import _reviewed, _same_constant
from .vae_decode_stock import _module
from .vae_decode_wrappers import DecodeWrapper, created_tiled, remember_tiled

_ROUTE = route._DECODE_WRAPPER
_FACTORY = route._tiled_wrapper
_FACTORY_CODE = _FACTORY.__code__
_SPLIT_ARGUMENTS = route._SPLIT_ARGUMENTS
_STOCK_FUNCTIONS = route._STOCK_FUNCTIONS
_ENTRY = "VAE.decode_tiled"
_METHOD = "VAE.decode_tiled_3d"
_TILE = "tiled_scale_multidim"
_CALLBACK = _METHOD + ".<locals>.<lambda>"


def _require(ok: bool) -> None:
    if not ok:
        raise NoCensus("the active tiled decode bindings differ from the reviewed stock path")


def _function(fn: Any, namespace: dict[str, Any], module: str, role: str, defaults: Any = None) -> None:
    _require(type(fn) is FunctionType and fn.__globals__ is namespace and fn.__builtins__ is vars(builtins)
             and type(fn.__module__) is str and fn.__module__ == module
             and type(fn.__qualname__) is str and fn.__qualname__ == role
             and type(fn.__name__) is str and fn.__name__ == role.split(".")[-1]
             and fn.__kwdefaults__ is None and _same_constant(fn.__defaults__, defaults)
             and type(vars(fn)) is dict and len(vars(fn)) <= 16
             and all(type(k) is str for k in vars(fn)) and "__signature__" not in vars(fn)
             and "__text_signature__" not in vars(fn))


def _stock(fn: Any, module: str, role: str, defaults: tuple[Any, ...]) -> None:
    namespace = vars(_module(module))
    _function(fn, namespace, module, role, defaults)
    body = fn.__code__
    filename = namespace.get("__file__")
    spec = namespace.get("__spec__")
    _require(fn.__closure__ is None and "__wrapped__" not in vars(fn) and body.co_qualname == role
             and type(filename) is str and body.co_filename == filename and type(spec) is ModuleSpec
             and type(spec.origin) is str and spec.origin == filename
             and type(spec.name) is str and spec.name == module and 1 <= body.co_firstlineno <= 16384)
    if not isinstance(filename, str):
        raise NoCensus("the active tiled decode bindings differ from the reviewed stock path")
    path = Path(filename)
    _require(path.is_absolute() and path.parts[-2:] == ("comfy", module.split(".")[-1] + ".py"))
    try:
        info = path.stat()
        _require(stat.S_ISREG(info.st_mode) and info.st_size <= 1 << 20)
        stamp = (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)
        expected = _reviewed(path, role, body.co_firstlineno, 0, stamp, module + "." + role)
    except (OSError, SyntaxError, ValueError) as exc:
        raise NoCensus("the stock tiled declaration is unavailable") from exc
    _require(_same_constant(body, expected))


def _cells(fn: FunctionType, names: tuple[str, ...]) -> tuple[Any, ...]:
    _require(fn.__code__.co_freevars == names)
    try:
        return tuple(cell.cell_contents for cell in fn.__closure__ or ())
    except ValueError as exc:
        raise NoCensus("a tiled closure is incomplete") from exc


def _instance(obj: Any, owner: type, base: type = object) -> dict[str, Any]:
    _require(type(obj) is owner and len(owner.__bases__) == 1 and owner.__bases__[0] is base)
    source = owner if base is object else base
    descriptor: Any = vars(source).get("__dict__")
    _require(type(descriptor) is GetSetDescriptorType and descriptor.__objclass__ is source)
    data = descriptor.__get__(obj)
    _require(type(data) is dict and all(type(key) is str for key in data))
    return data


def _inference(fn: FunctionType) -> tuple[Any, ...]:
    """Torch wraps the utility with context_decorator(inference_mode().clone, func)."""
    context = vars(_module("torch.utils._contextlib"))
    _function(fn, context, "comfy.utils", _TILE)
    factory, original = _cells(fn, ("ctx_factory", "func"))
    _require(type(factory) is MethodType and vars(fn).get("__wrapped__") is original)
    owner: Any = vars(_module("torch.autograd.grad_mode")).get("inference_mode")
    _require(type(owner) is type and vars(_module("torch")).get("inference_mode") is owner
             and factory.__func__ is vars(owner).get("clone"))
    base: Any = context.get("_DecoratorContextManager")
    _require(type(base) is type and "__dict__" not in vars(owner)
             and not any(vars(cls).keys() & {"mode", "__getattribute__", "__getattr__"} for cls in (owner, base)))
    state = _instance(factory.__self__, owner, base)
    _require(len(state) == 1 and state.get("mode") is True)
    decorator: Any = context.get("context_decorator")
    _require(type(decorator) is FunctionType and decorator.__globals__ is context)
    # Recent Torch versions relabel the frame. No other code change is allowed.
    known = [c for c in decorator.__code__.co_consts if type(c) is CodeType and c.co_name == "decorate_context"]
    _require(len(known) == 1)
    code = known[0]
    if fn.__code__ is not code:
        _require(_same_constant(fn.__code__, code.replace(co_name="inference_mode", co_qualname="inference_mode")))
    _stock(original, "comfy.utils", _TILE, ((64, 64), 8, 4, 3, "cpu", False, None, None))
    return factory, original, original.__code__, fn.__code__


# This comparison detects replacement since capture. It cannot authenticate
# a modified interpreter, Torch build or initial installation. No dependency
# is called. A fresh read is required even when both public wrappers match.
_MODE_METHODS = ("clone", "__new__", "__init__", "__enter__", "__exit__")
_VAE_METHODS = ("vae_output_dtype", "spacial_compression_decode", "seamless_pad", "seamless_crop")
_MANAGEMENT = ("load_models_gpu", "cuda_device_context", "cuda_device_context.inner", "intermediate_dtype")
_TORCH_FUNCTIONS = ("torch._jit_internal.is_scripting", "torch.cuda.current_device", "torch.cuda.set_device")
_FUNCTIONS = _TORCH_FUNCTIONS + tuple("inference_mode." + name for name in _MODE_METHODS) + tuple(
    "VAE." + name for name in _VAE_METHODS) + tuple("management." + name for name in _MANAGEMENT)
_DIRECT = {
    "utility.body", "utility.code", "utility.inference_code", "ctx_factory", "itertools.product",
    "torch.inference_mode", "torch.empty", "torch.zeros", "torch.ones",
    "torch.float16", "torch.float32", "torch.arange", "torch.device", "torch._C._InferenceMode",
    "args", "args.fp16_intermediates", "sd.SEAMLESS_PAD", "contextlib._GeneratorContextManager",
}
_PARTS = ("", ".code", ".globals", ".defaults")
_KEYS = frozenset(_DIRECT).union(key + suffix for key in _FUNCTIONS for suffix in _PARTS)


def _check_dependencies(before: dict[str, Any], current: dict[str, Any]) -> None:
    # Check both shapes independently before lookup or set comparison.
    # An arbitrary key can implement its own equality, hashing or formatting.
    for snapshot in (before, current):
        _require(type(snapshot) is dict and len(snapshot) == len(_KEYS)
                 and all(type(k) is str and k in _KEYS for k in snapshot))
    _require(all(before[key] is current[key] for key in _KEYS))


def _record(result: dict[str, Any], key: str, fn: Any, namespace: dict[str, Any],
            role: str, defaults: Any = None, *, decorated: bool = False, owner: type | None = None) -> None:
    if not decorated:
        _function(fn, namespace, namespace["__name__"], role, defaults)
        _require(fn.__code__.co_qualname == role and "__wrapped__" not in vars(fn))
        if fn.__closure__ is not None:
            _require(owner is not None and _cells(fn, ("__class__",))[0] is owner)
    result[key] = fn
    result[key + ".code"] = fn.__code__
    result[key + ".globals"] = fn.__globals__
    result[key + ".defaults"] = fn.__defaults__


def _management_dependencies(result: dict[str, Any], torch: dict[str, Any]) -> None:
    management = vars(_module("comfy.model_management"))
    args = management.get("args")
    _require(type(args) is argparse.Namespace and vars(_module("comfy.cli_args")).get("args") is args
             and management.get("torch") is sys.modules["torch"])
    state = vars(args)
    _require(type(state) is dict and all(type(k) is str for k in state)
             and type(state.get("fp16_intermediates")) is bool)
    result["args"] = args
    result["args.fp16_intermediates"] = state["fp16_intermediates"]
    for name in ("float16", "float32", "device"):
        result["torch." + name] = torch.get(name)

    # @contextmanager holds the generator in a closure. Its public label
    # and __wrapped__ alone cannot prove which generator would be entered.
    name = "cuda_device_context"
    wrapper: Any = management.get(name)
    if not isinstance(wrapper, FunctionType):
        raise NoCensus("the active tiled decode bindings differ from the reviewed stock path")
    _function(wrapper, vars(contextlib), "comfy.model_management", name)
    decorator = vars(contextlib).get("contextmanager")
    if not isinstance(decorator, FunctionType):
        raise NoCensus("the active tiled decode bindings differ from the reviewed stock path")
    cm: object = management.get("contextmanager")
    _require(type(decorator) is FunctionType and cm is decorator
             and any(code is wrapper.__code__ for code in decorator.__code__.co_consts))
    inner, = _cells(wrapper, ("func",))
    _require(vars(wrapper).get("__wrapped__") is inner)
    result["contextlib._GeneratorContextManager"] = vars(contextlib).get("_GeneratorContextManager")
    _record(result, "management.cuda_device_context", wrapper, vars(contextlib), name, decorated=True)
    _record(result, "management.cuda_device_context.inner", inner, management, name)
    _record(result, "management.intermediate_dtype", management.get("intermediate_dtype"), management,
            "intermediate_dtype")
    _record(result, "management.load_models_gpu", management.get("load_models_gpu"), management,
            "load_models_gpu", (0, False, None, False))


def _dependency_bindings(utility: Any = None) -> dict[str, Any]:
    if utility is None:
        utility = vars(_module("comfy.utils")).get(_TILE)
    factory, original, original_code, wrapper_code = _inference(utility)
    torch = vars(_module("torch"))
    mode = type(factory.__self__)
    grad = vars(_module("torch.autograd.grad_mode"))
    sd = vars(_module("comfy.sd"))
    owner: Any = sd.get("VAE")
    _require(type(owner) is type and grad.get("torch") is sys.modules["torch"]
             and sd.get("torch") is sys.modules["torch"])
    result: dict[str, Any] = {
        "ctx_factory": factory, "torch.inference_mode": mode, "itertools.product": vars(itertools).get("product"),
        "utility.body": original, "utility.code": original_code, "utility.inference_code": wrapper_code,
    }
    for name in ("empty", "zeros", "ones", "arange"):
        result["torch." + name] = torch.get(name)
    result["torch._C._InferenceMode"] = vars(_module("torch._C")).get("_InferenceMode")
    for key in _TORCH_FUNCTIONS:
        module, _, name = key.rpartition(".")
        namespace = vars(_module(module))
        if module == "torch.cuda":
            _require(namespace.get("torch") is sys.modules["torch"])
        _record(result, key, namespace.get(name), namespace, name)
    for name in _MODE_METHODS:
        fn: Any = vars(mode).get(name)
        if name == "__new__":
            _require(type(fn) is staticmethod)
            fn = fn.__func__
        defaults = (True,) if name in ("__init__", "__new__") else None
        _record(result, "inference_mode." + name, fn, grad, "inference_mode." + name, defaults, owner=mode)
    _management_dependencies(result, torch)
    _require(all(result[key] is not None for key in _DIRECT if key != "sd.SEAMLESS_PAD"))
    result["sd.SEAMLESS_PAD"] = sd.get("SEAMLESS_PAD")
    for name in _VAE_METHODS:
        key = "VAE." + name
        if name in ("seamless_pad", "seamless_crop") and name not in vars(owner):
            for suffix in _PARTS:
                result[key + suffix] = None
        else:
            _record(result, key, vars(owner).get(name), sd, key)
    return result


def _route_helpers() -> None:
    # The entry factory and helpers are captured by the route at import.
    proof = _ROUTE
    namespace = vars(route)
    _require(type(proof) is DecodeWrapper and namespace.get("_DECODE_WRAPPER") is proof
             and namespace.get("remember_tiled") is remember_tiled
             and namespace.get("_tiled_wrapper") is _FACTORY and _FACTORY.__code__ is _FACTORY_CODE
             and namespace.get("_SPLIT_ARGUMENTS") is _SPLIT_ARGUMENTS
             and namespace.get("_STOCK_FUNCTIONS") is _STOCK_FUNCTIONS
             and not namespace.keys() & {"getattr", "dict", "set", "type", "TypeError", "Exception"})
    for name, fn, body in proof.functions:
        _require(namespace.get(name) is fn and fn.__code__ is body and fn.__globals__ is namespace
                 and fn.__defaults__ is None and fn.__kwdefaults__ is None)
    _require(all(namespace.get(k) is v for k, v in proof.aliases.items()))


def _wrapper(fn: Any, original: FunctionType, entry: bool) -> inspect.Signature:
    role = _ENTRY if entry else _TILE
    _function(fn, vars(route), "comfy.sd" if entry else "comfy.utils", role)
    factory = route._entry_wrapper if entry else route._tiled_wrapper
    _require(type(factory) is FunctionType and any(c is fn.__code__ for c in factory.__code__.co_consts)
             and vars(fn).get("__wrapped__") is original and vars(fn).get("_dgxm_vae_decode_route") is True)
    if entry:
        label, actual, signature = _cells(fn, ("entry", "original", "signature"))
        _require(type(label) is str and label == "decode_tiled")
    else:
        actual, signature = _cells(fn, ("original", "signature"))
    source = original if entry else vars(original).get("__wrapped__")
    _require(actual is original and type(source) is FunctionType and type(signature) is inspect.Signature
             and created_tiled(fn, original, signature, source))
    return signature


class TiledBinding:
    """One bare stock chain and one installation. No model instances are retained."""

    def __init__(self) -> None:
        owner: Any = vars(_module("comfy.sd")).get("VAE")
        if not isinstance(owner, type):
            raise NoCensus("the active tiled decode bindings differ from the reviewed stock path")
        _require(type(owner) is type and qualified(owner) == "comfy.sd.VAE")
        self.owner: type = owner
        self.entry: Any = vars(owner).get("decode_tiled")
        self.method: Any = vars(owner).get("decode_tiled_3d")
        self.utility: Any = vars(_module("comfy.utils")).get(_TILE)
        self.originals = self._bare()
        self.dependencies = _dependency_bindings(self.utility)
        self.installed: tuple[Any, ...] | None = None

    def _bare(self) -> tuple[Any, ...]:
        _route_helpers()
        sd, utils = vars(_module("comfy.sd")), vars(_module("comfy.utils"))
        owner = self.owner
        _require(sd.get("VAE") is owner and len(owner.__bases__) == 1 and owner.__bases__[0] is object
                 and qualified(owner) == "comfy.sd.VAE"
                 and not vars(owner).keys() & {"__getattr__", "__getattribute__"}
                 and vars(owner).get("decode_tiled_3d") is self.method
                 and sd.get("model_management") is _module("comfy.model_management")
                 and sd.get("comfy") is _module("comfy") and "max" not in sd
                 and utils.get("itertools") is itertools and utils.get("torch") is _module("torch")
                 and not utils.keys() & {"max", "min", "isinstance", "len", "tuple", "list", "callable",
                                        "range", "round", "all"})
        _stock(self.entry, "comfy.sd", _ENTRY, (None,) * 5)
        _stock(self.method, "comfy.sd", _METHOD, (999, 32, 32, (1, 8, 8)))
        for name in ("seamless_pad", "seamless_crop"):
            _require((name in self.entry.__code__.co_names) == (name in vars(owner)))
        if "seamless_pad" in vars(owner):
            _require(type(sd.get("SEAMLESS_PAD")) is int and not sd.keys() & {"zip", "any"})
        return self.entry.__code__, self.method.__code__

    def _live(self, entry: Any, tiled: Any) -> tuple[Any, ...]:
        _require(all(a is b for a, b in zip(self.originals, self._bare(), strict=True)))
        _check_dependencies(self.dependencies, _dependency_bindings(self.utility))
        _require(vars(self.owner).get("decode_tiled") is entry and vars(_module("comfy.utils")).get(_TILE) is tiled)
        return entry, tiled, _wrapper(entry, self.entry, True), _wrapper(tiled, self.utility, False)

    def bind(self, entry: Any, tiled: Any) -> None:
        _require(self.installed is None)
        self.installed = self._live(entry, tiled)

    def check(self, vae: Any, callback: Any) -> None:
        saved = self.installed
        _require(saved is not None and all(a is b for a, b in zip(saved, self._live(*saved[:2]), strict=True)))
        data = _instance(vae, self.owner)
        _require(not data.keys() & {"decode_tiled", "decode_tiled_3d", *_VAE_METHODS})
        _function(callback, self.method.__globals__, "comfy.sd", _CALLBACK)
        _require(callback.__code__.co_qualname == _CALLBACK
                 and any(code is callback.__code__ for code in self.method.__code__.co_consts)
                 and _cells(callback, ("self",))[0] is vae)


def capture_tiled(previous: Any, entry: Any, tiled: Any, key: str) -> Any:
    """Reuse a live binding for matching wrappers, or capture bare stock before wrapping."""
    if (getattr(entry, key, False) and getattr(tiled, key, False)
            and type(previous) is TiledBinding and previous.installed is not None
            and previous.installed[0] is entry and previous.installed[1] is tiled):
        return previous
    if getattr(entry, key, False) or getattr(tiled, key, False):
        return None
    try:
        return TiledBinding()
    except NoCensus:
        return None


def finalize_tiled(binding: Any, entry: Any, tiled: Any) -> Any:
    """Bind newly installed wrappers to a bare stock capture, or return None on mismatch."""
    if type(binding) is not TiledBinding:
        return None
    if binding.installed is not None:
        return binding
    try:
        binding.bind(entry, tiled)
    except NoCensus:
        return None
    return binding
