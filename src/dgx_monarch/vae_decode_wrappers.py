"""Check the public VAE.decode entry and record tiled wrapper creation.

Only the route and memory relief wrappers can sit in front of this one
stock method. A Worker may have neither. Their order is fixed when both
are installed. No other instance, method or class inherits this proof.
"""

from __future__ import annotations

import builtins
import inspect
import sys
import weakref
from dataclasses import dataclass
from types import FunctionType, MappingProxyType, ModuleType
from typing import Any

# Only the wrapper owns its record. Even an annotation which later points
# back at the wrapper cannot keep it or its defining import in this index.
_CREATED: weakref.WeakKeyDictionary[Any, Any] = weakref.WeakKeyDictionary()
_RECORD = "_dgxm_tiled_creation"


@dataclass(frozen=True, eq=False, slots=True, weakref_slot=True)
class _Creation:
    original: weakref.ReferenceType[FunctionType]
    source: weakref.ReferenceType[FunctionType]
    original_code: Any
    source_code: Any
    code: Any
    signature: inspect.Signature
    mapping: Any
    parameters: tuple[inspect.Parameter, ...]


def _plain_signature_source(fn: Any, module: str, name: str) -> bool:
    if (type(fn) is not FunctionType or type(fn.__module__) is not str or fn.__module__ != module
            or type(fn.__qualname__) is not str or fn.__qualname__ != name):
        return False
    fields = vars(fn)
    return (type(fields) is dict and len(fields) <= 8 and all(type(key) is str for key in fields)
            and not fields.keys() & {"__signature__", "__text_signature__", _RECORD})


def remember_tiled(wrapper: Any, original: Any, signature: Any, *, entry: bool) -> None:
    """Record the signature the real factory just created, before it returns.

    Leave custom wrappers alone. Only inspect a fresh standard-library
    signature of a direct function or the single known decorator layer.
    Declaration and owner verification remain mandatory at bind and use.
    """
    # The first attempt consumes the slot, even for an unsupported signature.
    # A dead record or a deleted attribute cannot reopen a live wrapper's slot.
    reservation = object()
    if type(wrapper) is not FunctionType or _CREATED.setdefault(wrapper, reservation) is not reservation:
        return
    module, name = ("comfy.sd", "VAE.decode_tiled") if entry else ("comfy.utils", "tiled_scale_multidim")
    if type(signature) is not inspect.Signature or not _plain_signature_source(original, module, name):
        return
    source = original if entry else vars(original).get("__wrapped__")
    if not _plain_signature_source(source, module, name) or "__wrapped__" in vars(source):
        return
    mapping = signature.parameters
    if type(mapping) is not MappingProxyType or len(mapping) != (7 if entry else 10):
        return
    saved = _Creation(weakref.ref(original), weakref.ref(source), original.__code__, source.__code__,
                      wrapper.__code__, signature, mapping, tuple(mapping.values()))
    vars(wrapper)[_RECORD] = saved
    _CREATED[wrapper] = weakref.ref(saved)


def created_tiled(wrapper: FunctionType, original: FunctionType, signature: Any, source: FunctionType) -> bool:
    """Require the same objects and the approved bare declaration's exact arguments."""
    reference = _CREATED.get(wrapper)
    saved = reference() if type(reference) is weakref.ReferenceType else None
    if not isinstance(saved, _Creation) or type(saved) is not _Creation:
        return False
    record: object = vars(wrapper).get(_RECORD)
    if (record is not saved
            or type(saved.original) is not weakref.ReferenceType or type(saved.source) is not weakref.ReferenceType
            or saved.original() is not original or saved.source() is not source or saved.code is not wrapper.__code__
            or saved.original_code is not original.__code__ or saved.source_code is not source.__code__
            or saved.signature is not signature or type(signature) is not inspect.Signature
            or signature.return_annotation is not inspect.Signature.empty
            or signature.parameters is not saved.mapping):
        return False
    return _same_parameters(saved)


def _same_parameters(saved: _Creation) -> bool:
    source = saved.source()
    if source is None:
        return False
    code = source.__code__
    names = code.co_varnames[:code.co_argcount]
    defaults = source.__defaults__ or ()
    required = len(names) - len(defaults)
    if len(saved.mapping) != len(names) or len(saved.parameters) != len(names):
        return False
    for i, (key, param) in enumerate(saved.mapping.items()):
        if (type(key) is not str or key != names[i] or type(param) is not inspect.Parameter
                or param is not saved.parameters[i] or type(param.name) is not str or param.name != key
                or param.kind is not inspect.Parameter.POSITIONAL_OR_KEYWORD
                or param.annotation is not inspect.Parameter.empty
                or param.default is not (inspect.Parameter.empty if i < required else defaults[i - required])):
            return False
    return True


class DecodeWrapper:
    """Keep creation identities without retaining an old VAE or a previous import."""

    def __init__(self, factory: Any, marker: str, *helpers: Any) -> None:
        self.namespace = factory.__globals__
        self.module = factory.__module__
        self.marker = marker
        self.functions: list[tuple[str, FunctionType, Any]] = [
            (fn.__name__, fn, fn.__code__) for fn in (factory, *helpers)
        ]
        self.aliases = {name: self.namespace[name] for name in ("_ACTIVE", "_LATENT_NAMES", "_NAMED", "sys", "log")
                        if name in self.namespace}
        self.created: weakref.WeakKeyDictionary[Any, Any] = weakref.WeakKeyDictionary()

    def remember(self, wrapper: Any, original: Any) -> None:
        sd = sys.modules.get("comfy.sd")
        owner = vars(sd).get("VAE") if type(sd) is ModuleType else None
        if type(owner) is not type or type(original) is not FunctionType:
            return
        if vars(type)["__dict__"].__get__(owner).get("decode") is original:
            cells = tuple(None if c.cell_contents is original else c.cell_contents for c in wrapper.__closure__)
            self.created[wrapper] = (weakref.ref(owner), weakref.ref(original), wrapper.__code__, cells,
                                     original.__defaults__)

    def inner(self, wrapper: FunctionType, owner: type) -> FunctionType | None:
        saved = self.created.get(wrapper)
        if saved is None or saved[0]() is not owner:
            return None
        original = saved[1]()
        namespace = self.namespace
        module = sys.modules.get(self.module)
        if (type(original) is not FunctionType or type(module) is not ModuleType or vars(module) is not namespace
                or original.__defaults__ is not saved[4] or any(type(key) is not str for key in vars(wrapper))
                or any(namespace.get(name) is not value for name, value in self.aliases.items())
                or wrapper.__globals__ is not namespace or wrapper.__builtins__ is not vars(builtins)
                or wrapper.__code__ is not saved[2] or vars(wrapper).get("__wrapped__") is not original
                or not any(saved[2] is c for c in self.functions[0][2].co_consts)
                or vars(wrapper).get(self.marker) is not True or wrapper.__defaults__ is not None
                or wrapper.__kwdefaults__ is not None or type(wrapper.__module__) is not str
                or wrapper.__module__ != "comfy.sd" or type(wrapper.__qualname__) is not str
                or wrapper.__qualname__ != "VAE.decode"):
            return None
        for name, helper, body in self.functions:
            if (namespace.get(name) is not helper or helper.__code__ is not body or helper.__globals__ is not namespace
                    or helper.__defaults__ is not None or helper.__kwdefaults__ is not None):
                return None
        try:
            cells = tuple(cell.cell_contents for cell in wrapper.__closure__ or ())
        except ValueError:
            return None
        if any(value is not (original if old is None else old) for value, old in zip(cells, saved[3], strict=True)):
            return None
        bindings = dict(zip(wrapper.__code__.co_freevars, cells, strict=True))
        if bindings.get("original") is not original:
            return None
        if "entry" in bindings and (type(bindings["entry"]) is not str or bindings["entry"] != "decode"):
            return None
        return original


def decode_target(fn: FunctionType, owner: Any, entry: Any) -> FunctionType | None:
    """Check the actual call targets again, including the original mutable default."""
    options = fn.__defaults__
    if (type(owner) is not type or type(entry) is not FunctionType or type(options) is not tuple
            or len(options) != 1 or type(options[0]) is not dict or options[0] or fn.__kwdefaults__ is not None):
        return None
    module_name = vars(type)["__module__"].__get__(owner)
    class_name = vars(type)["__qualname__"].__get__(owner)
    bases = vars(type)["__bases__"].__get__(owner)
    if (type(module_name) is not str or module_name != "comfy.sd" or type(class_name) is not str
            or class_name != "VAE" or len(bases) != 1 or bases[0] is not object):
        return None
    namespace = fn.__globals__
    package = sys.modules.get("comfy")
    management = sys.modules.get("comfy.model_management")
    if (type(package) is not ModuleType or type(management) is not ModuleType
            or vars(package).get("sd") is not sys.modules.get("comfy.sd")
            or vars(package).get("model_management") is not management
            or namespace.get("model_management") is not management or namespace.get("comfy") is not package
            or type(namespace.get("torch")) is not ModuleType or namespace["torch"] is not sys.modules.get("torch")
            or "getattr" in namespace or type(fn.__module__) is not str or fn.__module__ != "comfy.sd"
            or type(fn.__qualname__) is not str or fn.__qualname__ != "VAE.decode"):
        return None
    for name in ("vae_decode_route", "vae_decode_relief"):
        if entry is fn:
            return entry
        module = sys.modules.get(f"{__package__}.{name}")
        proof = vars(module).get("_DECODE_WRAPPER") if type(module) is ModuleType else None
        if type(proof) is DecodeWrapper and proof.module == f"{__package__}.{name}":
            target = proof.inner(entry, owner)
            if target is not None:
                entry = target
    return entry if entry is fn else None
