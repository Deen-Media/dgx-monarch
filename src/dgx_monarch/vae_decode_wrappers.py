"""Check the public VAE.decode entry and record tiled wrapper creation.

Only the route and memory relief wrappers can sit in front of this one stock method. A Worker may have neither.
Their order is fixed when both are installed. No other instance, method or class inherits this proof.
"""
from __future__ import annotations

import builtins
import dis
import functools
import inspect
import sys
import types
import weakref
from bisect import bisect_right
from dataclasses import dataclass
from types import FunctionType, MappingProxyType, ModuleType
from typing import Any, cast

from .vae_decode_instructions import instructions_of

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
    vars(wrapper)[_RECORD], _CREATED[wrapper] = saved, weakref.ref(saved)


def created_tiled(wrapper: FunctionType, original: FunctionType, signature: Any, source: FunctionType) -> bool:
    """Require the same objects and the approved bare declaration's exact arguments."""
    reference = _CREATED.get(wrapper)
    saved = reference() if type(reference) is weakref.ReferenceType else None
    if not isinstance(saved, _Creation) or type(saved) is not _Creation:
        return False
    record: object = vars(wrapper).get(_RECORD)
    return (record is saved and type(saved.original) is weakref.ReferenceType
            and type(saved.source) is weakref.ReferenceType and saved.original() is original
            and saved.source() is source and saved.code is wrapper.__code__
            and saved.original_code is original.__code__ and saved.source_code is source.__code__
            and saved.signature is signature and type(signature) is inspect.Signature
            and signature.return_annotation is inspect.Signature.empty
            and signature.parameters is saved.mapping and _same_parameters(saved))


def _same_parameters(saved: _Creation) -> bool:
    source = saved.source()
    if source is None:
        return False
    code = source.__code__
    names, defaults = code.co_varnames[:code.co_argcount], source.__defaults__ or ()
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
        self.namespace, self.module, self.marker = factory.__globals__, factory.__module__, marker
        self.functions: list[tuple[str, FunctionType, Any]] = [(fn.__name__, fn, fn.__code__) for fn in (factory, *helpers)]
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
    "setattr", "delattr", "__setattr__", "__delattr__", "__getattribute__", "__dict__", "__annotations__", "__annotate__", "__doc__",
    "__defaults__", "__kwdefaults__", "__code__", "__closure__", "__type_params__", "__globals__", "__builtins__",
    "__self__", "__func__", "keywords", "__reduce__", "__reduce_ex__", "__getstate__", "__setstate__", "vars",
    "globals", "locals", "__init__", "eval", "exec", "compile", "__import__", "sys", "_sys", "_getframe", "__slots__",
    "currentframe", "_current_frames", "get_objects", "get_referrers", "get_referents", "__firstlineno__", "__static_attributes__"})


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
    op = ins.opname
    if not op.startswith(("STORE_FAST", "DELETE_FAST")) and op != "LOAD_FAST_AND_CLEAR":
        return False
    if op == "STORE_FAST_LOAD_FAST" and isinstance(ins.argval, tuple):
        return bool(ins.argval) and ins.argval[0] == name
    return name in ins.argval if isinstance(ins.argval, tuple) else ins.argval == name


def loaded_locals(ins: dis.Instruction) -> tuple[str, ...]:
    op = ins.opname
    if op in ("LOAD_FAST", "LOAD_FAST_BORROW", "LOAD_FAST_CHECK", "LOAD_FAST_AND_CLEAR", "LOAD_DEREF", "LOAD_CLASSDEREF", "LOAD_FROM_DICT_OR_DEREF"):
        return (str(ins.argval),)
    if op in ("LOAD_FAST_LOAD_FAST", "LOAD_FAST_BORROW_LOAD_FAST_BORROW") and isinstance(ins.argval, tuple):
        return tuple(str(v) for v in ins.argval)
    return (str(ins.argval[1]),) if op == "STORE_FAST_LOAD_FAST" and isinstance(ins.argval, tuple) and len(ins.argval) == 2 else ()


_PURE_PUSH_OPS = frozenset({
    "LOAD_FAST", "LOAD_FAST_BORROW", "LOAD_FAST_CHECK", "LOAD_FAST_LOAD_FAST", "LOAD_CONST",
    "LOAD_FAST_BORROW_LOAD_FAST_BORROW", "LOAD_GLOBAL", "LOAD_DEREF", "LOAD_NAME", "LOAD_SMALL_INT", "KW_NAMES", "PRECALL", "PUSH_NULL", "NOP", "RESUME",
})
_EMPTY_BUILD_OPS = frozenset({"BUILD_LIST", "BUILD_TUPLE", "BUILD_MAP", "BUILD_SET"})


def extract_class_values(item: Any) -> list[Any]:
    """Unwrap standard class descriptors and partials so class-held mutators stay visible."""
    if type(item) is staticmethod or type(item) is classmethod:
        return extract_class_values(item.__func__)
    if type(item) is property:
        return [v for acc in (item.fget, item.fset, item.fdel) if acc is not None for v in extract_class_values(acc)]
    if type(item) is functools.cached_property:
        return extract_class_values(item.func)
    if type(item) is functools.partial:
        return [item, *extract_class_values(item.func), *item.args, *(item.keywords or {}).values(), *vars(item).values()]
    return [item]


def is_direct_bound_call(ops: list[dis.Instruction], idx: int, entries: list[int], *, method_load: bool, allow_call: bool = False) -> bool:
    """True only when ``ops[idx]`` is directly invoked without extraction, aliasing, or attribute lookup."""
    depth, pushed_null = 0, False
    for cur in ops[idx + 1:]:
        if (cur.offset in entries or "JUMP" in cur.opname or cur.opname.startswith(("SWAP", "COPY", "ROT_"))
                or cur.opname in ("RETURN_VALUE", "RAISE_VARARGS")):
            return False
        if cur.opname in ("PRECALL", "KW_NAMES", "NOP"):
            continue
        if not method_load and depth == 0 and not pushed_null and cur.opname == "PUSH_NULL":
            pushed_null = True
            continue
        if ((cur.opname == "CALL" and (method_load or allow_call) and depth == cur.arg)
                or (cur.opname == "CALL_KW" and (method_load or allow_call) and depth == (cur.arg or 0) + 1)
                or (cur.opname == "CALL_FUNCTION_EX" and not method_load and depth == (2 if (cur.arg or 0) & 1 or sys.version_info >= (3, 14) else 1))):
            return True
        if depth == 0 and cur.opname not in _PURE_PUSH_OPS and not (cur.opname in _EMPTY_BUILD_OPS and cur.arg == 0):
            return False
        depth += dis.stack_effect(cur.opcode, cur.arg, jump=False)
        if depth <= 0:
            return False
    return False


def has_dynamic_getattr(code: types.CodeType, ops: list[dis.Instruction]) -> bool:
    """True when ``code`` aliases ``getattr``, reads it as an attribute, or passes a non-literal/mutating name."""
    entries = _code_jump_targets(code)
    if entries is None:
        return True
    for idx, op in enumerate(ops):
        if op.argval != "getattr":
            continue
        if op.opname in ("LOAD_ATTR", "LOAD_METHOD", "LOAD_SUPER_ATTR"):
            return True
        if op.opname != "LOAD_GLOBAL":
            continue
        if sys.version_info >= (3, 11) and (op.arg is None or not (op.arg & 1)):
            return True
        depth, attr_idx = 0, None
        for j in range(idx + 1, len(ops)):
            cur = ops[j]
            if cur.opname == "PRECALL":
                continue
            if cur.offset in entries:
                return True
            if cur.opname == "CALL" and depth == cur.arg and cur.arg in (2, 3):
                if (attr_idx is None or ops[attr_idx].opname != "LOAD_CONST"
                        or type(ops[attr_idx].argval) is not str or ops[attr_idx].argval in DYNAMIC_MUTATOR_NAMES):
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
                and not _has_jump_inside(entries, ops[idx - 3].offset, op.offset)
                and is_direct_bound_call(ops, idx, entries, method_load=bool((op.arg or 0) & 1)))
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
    if idx < 2 or ops[idx - 1].opname != "CALL" or ops[idx - 1].arg not in (0, 2):
        return False
    pos = idx - 2 - int(idx >= 2 and ops[idx - 2].opname == "PRECALL")
    method_load = op.opname == "LOAD_METHOD" or (sys.version_info >= (3, 12) and bool((op.arg or 0) & 1))
    if ops[idx - 1].arg == 2:
        if pos < 2 or ops[pos].opname not in ("LOAD_FAST", "LOAD_FAST_BORROW") or ops[pos].argval != self_name:
            return False
        pos -= 2
    return (pos >= 0 and ops[pos].opname == "LOAD_GLOBAL" and ops[pos].argval == "super"
            and not _has_jump_inside(entries, ops[pos].offset, op.offset)
            and is_direct_bound_call(ops, idx, entries, method_load=method_load))


_INACTIVE_LOADER_NAMES = frozenset({"get_obj_from_str", "instantiate_from_config", "instantiate_optimizer_from_config"})
_INACTIVE_LOADER_BRIDGES = frozenset({
    ("comfy.ldm.util", "instantiate_from_config"),
    ("comfy.ldm.models.autoencoder", "AbstractAutoencoder.instantiate_optimizer_from_config"),
})
_INACTIVE_LOADER_CTORS = frozenset({("comfy.ldm.models.autoencoder", "AutoencodingEngine.__init__")})


def _only_super_class_cell(caller: types.FunctionType, targets: list[type], walk_values: Any, nested: Any) -> bool:
    """True when ``caller`` holds a target class solely in its ``__class__`` cell for ``super()``."""
    co = caller.__code__
    if not caller.__closure__ or "__class__" not in co.co_freevars or "super" in caller.__globals__:
        return False
    if any(sub is not co and "__class__" in sub.co_freevars for sub in nested(co)):
        return False
    ops = list(instructions_of(co))
    for i, op in enumerate(ops):
        if op.opname == "LOAD_DEREF" and op.argval == "__class__":
            if not (i >= 1 and ops[i - 1].opname == "LOAD_GLOBAL" and ops[i - 1].argval == "super"
                    and i + 2 < len(ops) and ops[i + 2].opname == "LOAD_SUPER_ATTR"
                    and ops[i + 1].opname in ("LOAD_FAST", "LOAD_FAST_BORROW")):
                return False
    roots = [
        *(cell.cell_contents for name, cell in zip(co.co_freevars, caller.__closure__, strict=True) if name != "__class__"),
        *(caller.__defaults__ or ()), *((caller.__kwdefaults__ or {}).values()),
        *(caller.__globals__.get(n) for sub in nested(co) for n in sub.co_names if n in caller.__globals__),
    ]
    return not walk_values(roots, lambda v: any(v is t for t in targets))


_CLASS_META = frozenset({"__module__", "__doc__", "__qualname__", "__annotations__", "__dict__", "__weakref__"})


def _class_holds_target(
    classes: Any, targets: tuple[Any, ...], walk_values: Any, *, allowed_slots: frozenset[tuple[str, str]] = frozenset(),
) -> bool:
    """True when any class member or unwrapped descriptor holds any object in ``targets``."""
    for owner in classes:
        owner_key = f"{vars(type)['__module__'].__get__(owner)}.{vars(type)['__qualname__'].__get__(owner)}"
        for name, item in vars(type)["__dict__"].__get__(owner).items():
            if name in _CLASS_META or (owner_key, name) in allowed_slots:
                continue
            if walk_values(extract_class_values(item), lambda v: any(v is target for target in targets)):
                return True
    return False


def is_inactive_stock_loader(
    fn: types.FunctionType, all_fns: Any, inactive: set[types.FunctionType], classes: Any, class_vals: Any,
    lookup_strings: Any, attention_only: bool, *, reviewed_use: Any, has_mutator: Any, walk_values: Any, nested: Any,
) -> bool:
    """Permit stock ``get_obj_from_str`` only via proven inactive reviewed stock callers."""
    if attention_only:
        return False
    loader_objs: list[Any] = [fn, *(o for o in all_fns if (m := str(o.__globals__.get("__name__", "")))
                                    and (m, o.__code__.co_qualname) in _INACTIVE_LOADER_BRIDGES and reviewed_use(o, m))]
    ctor_classes = [cls for cls in classes if any(
        f"{vars(type)['__module__'].__get__(b)}.{vars(type)['__qualname__'].__get__(b)}"
        == "comfy.ldm.models.autoencoder.AutoencodingEngine" for b in vars(type)["__mro__"].__get__(cls))]
    ctor_names = {vars(type)["__name__"].__get__(cls) for cls in ctor_classes}
    targets = (*loader_objs, *ctor_classes)
    allowed_slots = frozenset({("comfy.ldm.models.autoencoder.AbstractAutoencoder", "instantiate_optimizer_from_config")})
    if (walk_values(class_vals, lambda v: any(v is target for target in targets))
            or _class_holds_target(classes, targets, walk_values, allowed_slots=allowed_slots)):
        return False
    for caller in all_fns:
        if caller is fn:
            continue
        cmod = str(caller.__globals__.get("__name__", ""))
        ckey = (cmod, caller.__code__.co_qualname)
        if (ckey in _INACTIVE_LOADER_BRIDGES or (ckey in _INACTIVE_LOADER_CTORS and caller in inactive)) and reviewed_use(caller, cmod):
            continue
        if has_mutator(caller, lambda v: any(v is target for target in loader_objs)):
            return False
        if (has_mutator(caller, lambda v: any(v is target for target in ctor_classes))
                and not _only_super_class_cell(caller, ctor_classes, walk_values, nested)):
            return False
        if any(_INACTIVE_LOADER_NAMES.intersection(co.co_names) or _INACTIVE_LOADER_NAMES.intersection(lookup_strings(caller, co))
               or ctor_names.intersection(co.co_names) for co in nested(caller.__code__)):
            return False
    return True


def is_reviewed_only_helper(
    fn: types.FunctionType, all_fns: Any, classes: Any, class_vals: Any, lookup_strings: Any, attention_only: bool, *,
    reviewed_use: Any, has_mutator: Any, walk_values: Any, nested: Any,
) -> bool:
    """Permit a reviewed stock cleanup helper only when referenced solely by reviewed stock code."""
    if attention_only or walk_values(class_vals, lambda v: v is fn) or _class_holds_target(classes, (fn,), walk_values):
        return False
    name = fn.__code__.co_name
    for caller in all_fns:
        if caller is fn or reviewed_use(caller, str(caller.__globals__.get("__name__", ""))):
            continue
        if has_mutator(caller, lambda v: v is fn) or any(
                name in co.co_names or name in lookup_strings(caller, co) for co in nested(caller.__code__)):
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
    self_name, ops = code.co_varnames[0], list(instructions_of(code))
    if self_name in code.co_cellvars or any(writes_local(ins, self_name) for ins in ops):
        return True
    return any(op.argval == "__init__" and not _is_super_init_load(fn, code, ops, idx, self_name)
               for idx, op in enumerate(ops))
