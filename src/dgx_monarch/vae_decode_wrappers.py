"""Check the public VAE.decode entry and record tiled wrapper creation.

Only the route and memory relief wrappers can sit in front of this one
stock method. A Worker may have neither. Their order is fixed when both
are installed. No other instance, method or class inherits this proof.
"""

from __future__ import annotations

import builtins
import dis
import inspect
import sys
import types
import weakref
from bisect import bisect_right
from dataclasses import dataclass
from types import FunctionType, MappingProxyType, ModuleType
from typing import Any, cast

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


_SUPER = builtins.super
DYNAMIC_MUTATOR_NAMES = frozenset({
    "setattr", "delattr", "__setattr__", "__delattr__", "__getattribute__", "__dict__",
    "__globals__", "__builtins__", "vars", "globals", "__init__", "eval", "exec", "compile", "__import__",
})


def _code_jump_targets(code: types.CodeType) -> list[int] | None:
    handlers = getattr(dis.Bytecode(code), "exception_entries", None)
    if handlers is None:
        return None
    targets = set(dis.findlabels(cast(Any, code.co_code)))
    targets.update(entry.target for entry in handlers)
    return sorted(targets)


def _has_jump_inside(targets: list[int], start: int, end: int) -> bool:
    pos = bisect_right(targets, start)
    return pos < len(targets) and targets[pos] <= end


def writes_local(ins: dis.Instruction, name: str) -> bool:
    if not ins.opname.startswith(("STORE_FAST", "DELETE_FAST")):
        return False
    return name in ins.argval if isinstance(ins.argval, tuple) else ins.argval == name


def has_dynamic_getattr(code: types.CodeType, ops: list[dis.Instruction]) -> bool:
    """True when ``code`` aliases ``getattr`` or calls it with a non-literal or mutating name."""
    entries = _code_jump_targets(code)
    if entries is None:
        return True
    for idx, op in enumerate(ops):
        if op.opname != "LOAD_GLOBAL" or op.argval != "getattr":
            continue
        if sys.version_info >= (3, 11) and (op.arg is None or not (op.arg & 1)):
            return True
        depth = 0
        attr_idx: int | None = None
        for j in range(idx + 1, len(ops)):
            cur = ops[j]
            if cur.offset in entries:
                return True
            if cur.opname == "PRECALL":
                continue
            if cur.opname == "CALL" and depth == cur.arg and cur.arg in (2, 3):
                if attr_idx is None:
                    return True
                attr_op = ops[attr_idx]
                if (attr_op.opname != "LOAD_CONST" or type(attr_op.argval) is not str
                        or attr_op.argval in DYNAMIC_MUTATOR_NAMES):
                    return True
                break
            if ("JUMP" in cur.opname or cur.opname.startswith(("SWAP", "COPY", "ROT_"))
                    or cur.opname in ("RETURN_VALUE", "RAISE_VARARGS", "CALL_FUNCTION_EX", "CALL_KW")):
                return True
            depth += dis.stack_effect(cur.opcode, cur.arg, jump=False)
            if depth <= 0:
                return True
            if depth == 2:
                attr_idx = j
        else:
            return True
    return False


def _resolves_to_torch_module(
    fn: types.FunctionType, ops: list[dis.Instruction], idx: int, entries: list[int],
) -> bool:
    """True when the expression directly before ``ops[idx]`` resolves strictly to ``torch.nn.Module``."""
    torch_nn = sys.modules.get("torch.nn")
    module_cls = vars(torch_nn).get("Module") if type(torch_nn) is ModuleType else None
    if type(module_cls) is not type or idx < 1:
        return False
    attrs: list[str] = []
    pos = idx - 1
    while pos >= 0 and ops[pos].opname == "LOAD_ATTR":
        attrs.append(str(ops[pos].argval))
        pos -= 1
    if pos < 0 or ops[pos].opname != "LOAD_GLOBAL" or _has_jump_inside(entries, ops[pos].offset, ops[idx].offset):
        return False
    val: Any = fn.__globals__.get(str(ops[pos].argval))
    for name in reversed(attrs):
        if type(val) is not ModuleType:
            return False
        val = vars(val).get(name)
    return val is module_cls


def _is_super_init_load(fn: types.FunctionType, code: types.CodeType, ops: list[dis.Instruction], idx: int, self_name: str) -> bool:
    """True only when ``ops[idx]`` loads ``__init__`` directly on unshadowed ``super()`` or ``torch.nn.Module.__init__(self)``."""
    op = ops[idx]
    ns = fn.__globals__
    if type(ns) is not dict or "super" in ns or fn.__builtins__ is not vars(builtins) or builtins.super is not _SUPER:
        return False
    entries = _code_jump_targets(code)
    if entries is None:
        return False
    if op.opname == "LOAD_SUPER_ATTR":
        return (idx >= 3
                and ops[idx - 3].opname == "LOAD_GLOBAL" and ops[idx - 3].argval == "super"
                and ops[idx - 2].opname in ("LOAD_DEREF", "LOAD_GLOBAL")
                and ops[idx - 1].opname in ("LOAD_FAST", "LOAD_FAST_BORROW") and ops[idx - 1].argval == self_name
                and not _has_jump_inside(entries, ops[idx - 3].offset, op.offset))
    if op.opname not in ("LOAD_ATTR", "LOAD_METHOD"):
        return False
    # Allow direct one-argument `torch.nn.Module.__init__(self)` on un-rebound `self`.
    if (idx + 2 < len(ops) and ops[idx + 1].opname in ("LOAD_FAST", "LOAD_FAST_BORROW")
            and ops[idx + 1].argval == self_name and _resolves_to_torch_module(fn, ops, idx, entries)):
        call_pos = idx + 2
        if call_pos < len(ops) and ops[call_pos].opname == "PRECALL":
            call_pos += 1
        if (call_pos < len(ops) and ops[call_pos].opname == "CALL" and ops[call_pos].arg == 1
                and not _has_jump_inside(entries, op.offset, ops[call_pos].offset)):
            return True
    if idx < 2:
        return False
    call = ops[idx - 1]
    if call.opname != "CALL" or call.arg not in (0, 2):
        return False
    pos = idx - 2
    if pos >= 0 and ops[pos].opname == "PRECALL":
        pos -= 1
    if call.arg == 0:
        return (pos >= 0 and ops[pos].opname == "LOAD_GLOBAL" and ops[pos].argval == "super"
                and not _has_jump_inside(entries, ops[pos].offset, op.offset))
    if pos < 2 or ops[pos].opname not in ("LOAD_FAST", "LOAD_FAST_BORROW") or ops[pos].argval != self_name:
        return False
    load_super = pos - 2
    return (load_super >= 0 and ops[load_super].opname == "LOAD_GLOBAL" and ops[load_super].argval == "super"
            and not _has_jump_inside(entries, ops[load_super].offset, op.offset))


_INACTIVE_LOADER_NAMES = frozenset({
    "get_obj_from_str", "instantiate_from_config", "instantiate_optimizer_from_config",
})
_INACTIVE_LOADER_BRIDGES = frozenset({
    ("comfy.ldm.util", "instantiate_from_config"),
    ("comfy.ldm.models.autoencoder", "AbstractAutoencoder.instantiate_optimizer_from_config"),
})


def is_inactive_stock_loader(
    fn: types.FunctionType, all_fns: Any, inactive: set[types.FunctionType], class_vals: Any,
    lookup_strings: Any, attention_only: bool, *, reviewed_use: Any, has_mutator: Any, walk_values: Any, nested: Any,
) -> bool:
    """Permit stock ``get_obj_from_str`` only when unreachable from active decode or attention callbacks."""
    if attention_only:
        return False
    loader_objs = [fn]
    for other in all_fns:
        omod = str(other.__globals__.get("__name__", ""))
        if (omod, other.__code__.co_qualname) in _INACTIVE_LOADER_BRIDGES and reviewed_use(other, omod):
            loader_objs.append(other)
    if walk_values(class_vals, lambda v: any(v is target for target in loader_objs)):
        return False
    for caller in all_fns:
        if caller is fn or caller in inactive:
            continue
        cmod = str(caller.__globals__.get("__name__", ""))
        if (cmod, caller.__code__.co_qualname) in _INACTIVE_LOADER_BRIDGES and reviewed_use(caller, cmod):
            continue
        if has_mutator(caller, lambda v: any(v is target for target in loader_objs)):
            return False
        for co in nested(caller.__code__):
            if _INACTIVE_LOADER_NAMES.intersection(co.co_names) or _INACTIVE_LOADER_NAMES.intersection(lookup_strings(caller, co)):
                return False
    return True


def is_reviewed_only_helper(
    fn: types.FunctionType, all_fns: Any, class_vals: Any, lookup_strings: Any, attention_only: bool, *,
    reviewed_use: Any, has_mutator: Any, walk_values: Any, nested: Any,
) -> bool:
    """Permit a reviewed stock cleanup helper only when referenced solely by reviewed stock code."""
    if attention_only or walk_values(class_vals, lambda v: v is fn):
        return False
    name = fn.__code__.co_name
    for caller in all_fns:
        if caller is fn:
            continue
        cmod = str(caller.__globals__.get("__name__", ""))
        if reviewed_use(caller, cmod):
            continue
        if has_mutator(caller, lambda v: v is fn):
            return False
        for co in nested(caller.__code__):
            if name in co.co_names or name in lookup_strings(caller, co):
                return False
    return True


def unsafe_init_ref(fn: types.FunctionType, code: types.CodeType, lookup_strings: Any) -> bool:
    """True when ``code`` references ``__init__`` outside a verified ``super().__init__`` call."""
    if "getattr" in code.co_names and "__init__" in lookup_strings(fn, code):
        return True
    if "__init__" not in code.co_names:
        return False
    if code is not fn.__code__ or fn.__code__.co_name != "__init__" or not code.co_argcount:
        return True
    self_name = code.co_varnames[0]
    ops = list(dis.get_instructions(code))
    if self_name in code.co_cellvars or any(writes_local(ins, self_name) for ins in ops):
        return True
    return any(
        op.argval == "__init__" and not _is_super_init_load(fn, code, ops, idx, self_name)
        for idx, op in enumerate(ops))
