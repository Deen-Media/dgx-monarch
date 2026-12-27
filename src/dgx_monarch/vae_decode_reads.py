"""The names a function's code reads and their bindings, for the VAE code census.

``global_reads`` inspects bytecode for global loads with attribute chains and
local imports; ``bound`` resolves one read without invoking descriptors or
``__getattr__``. Leaf module: standard library only.
"""
from __future__ import annotations
import __future__

import argparse
import builtins
import functools
import hashlib
import importlib.util
import stat
import struct
import sys
import types
from collections.abc import Callable, Iterator, Sequence
from importlib.machinery import ModuleSpec
from pathlib import Path
from typing import Any, TypeGuard

from .vae_decode_declarations import DECLARATIONS as _DECLARATIONS
from .vae_decode_declarations import TILED as _TILED
from .vae_decode_instructions import instructions_of

IMPORT = "<import>"
_ATTRIBUTE_LOADS = frozenset({"LOAD_ATTR", "LOAD_METHOD"})
_PASSED_OVER = frozenset({"EXTENDED_ARG", "CACHE", "NOP"})


def _nested(code: types.CodeType) -> Iterator[types.CodeType]:
    stack = [code]
    while stack:
        current = stack.pop()
        yield current
        stack.extend(constant for constant in current.co_consts if isinstance(constant, types.CodeType))


def check_placement(fn: types.FunctionType, omitted: set[str]) -> None:
    """Reject direct reads and literal lookups of omitted loader state by unverified code."""
    from .vae_decode_code import NoCensus

    for code in _nested(fn.__code__):
        names = omitted.intersection(code.co_names)
        if any(name in code.co_names for name in ("getattr", "vars", "__dict__", "__getattribute__")):
            raise NoCensus("the decoder may inspect unchecked placement state dynamically")
        names.update(item for item in code.co_consts if type(item) is str and item in omitted)
        if names:
            raise NoCensus(f"the decoder reads unchecked placement state {min(names)}")


@functools.lru_cache(maxsize=8192)
def global_reads(code: types.CodeType) -> frozenset[tuple[Any, ...]]:
    """The global names ``code`` and the code nested in it read, each with the attribute names read
    straight off it: ``comfy.model_management.cast_to(x)`` reads ``("comfy", "model_management",
    "cast_to")``, and ``from x import y`` inside a function reads ``("<import>", level, "x", "y")``.

    Kept per code object, which cannot change once made; equal code objects read the same names.
    """
    reads: set[tuple[Any, ...]] = set()
    for current in _nested(code):
        chain: list[str] | None = None
        constants: list[Any] = []
        module: tuple[int, str] | None = None
        for instruction in instructions_of(current):
            name = instruction.opname
            if name in _PASSED_OVER:
                continue
            if name in ("LOAD_GLOBAL", "LOAD_NAME", "LOAD_FROM_DICT_OR_GLOBALS"):
                if chain:
                    reads.add(tuple(chain))
                chain = [str(instruction.argval)]
                continue
            if name in _ATTRIBUTE_LOADS and chain is not None:
                chain.append(str(instruction.argval))
                continue
            if chain:
                reads.add(tuple(chain))
            chain = None
            if name in ("LOAD_CONST", "LOAD_SMALL_INT"):
                constants = [*constants, instruction.argval][-2:]
                continue
            if name == "IMPORT_NAME":
                level = constants[0] if len(constants) == 2 and type(constants[0]) is int else 0
                module = (level, str(instruction.argval))
            elif name == "IMPORT_FROM" and module is not None:
                reads.add((IMPORT, *module, str(instruction.argval)))
            constants = []
        if chain:
            reads.add(tuple(chain))
    return frozenset(reads)


def top(module: str) -> str:
    """The top package of a module's name."""
    return module.split(".", 1)[0]


def is_plain_module(val: Any) -> TypeGuard[types.ModuleType]:
    """True for a module whose class hierarchy adds no custom __dict__ or attribute descriptors."""
    cls = type(val)
    return cls is types.ModuleType or (
        type(cls) is type and issubclass(cls, types.ModuleType)
        and not any(any(k in vars(type)["__dict__"].__get__(b) for k in ("__dict__", "__getattribute__", "__getattr__", "__class__"))
                    for b in vars(type)["__mro__"].__get__(cls) if b is not types.ModuleType and b is not object))


def bound(
    namespace: dict[str, Any], read: tuple[Any, ...], scope: frozenset[str] | None,
) -> tuple[str, str, Any, dict[str, Any]] | None:
    """Return the module, name, value and exact namespace holding the binding.

    None for a builtin, a name nothing binds, a module, and anything reached
    through a module whose top package is not in ``scope``.
    """
    if read[0] == IMPORT:
        _mark, level, name, *names = read
        try:
            name = importlib.util.resolve_name("." * level + name, namespace.get("__package__")) if level else name
        except (ImportError, ValueError):
            return None
        value, place = sys.modules.get(name), (name, "")
    else:
        if read[0] not in namespace:
            return None
        names = list(read[1:])
        value, place = namespace[read[0]], (str(namespace.get("__name__", "")), read[0])
    for name in names:
        if type(value) is argparse.Namespace:
            # ComfyUI's options contain paths and unrelated flags. Read only the
            # exact attribute named by the helper, without invoking a descriptor.
            if name not in vars(value):
                return None
            value, place = vars(value)[name], (place[0], f"{place[1]}.{name}")
            continue
        if not is_plain_module(value):
            break
        held_here = vars(value)  # never a module's own __getattr__, which may import
        module = str(held_here.get("__name__", ""))
        if (scope is not None and top(module) not in scope) or name not in held_here:
            return None
        namespace = held_here
        value, place = held_here[name], (module, name)
    if is_plain_module(value) or not place[1]:
        return None
    return place[0], place[1], value, namespace


@functools.lru_cache(maxsize=1024)  # with less room than a decoder needs, every check would compile them all again
def _reviewed(path: Path, name: str, line: int, flags: int, stamp: tuple[int, ...],
              declaration: str = "") -> types.CodeType | None:
    # A kept result may depend on the arguments and the file alone, and ``stamp`` is read from the file at every visit.
    # The live function, its namespace and its current bytecode are compared at every visit.
    with path.open("rb") as stream:
        raw = stream.read((1 << 20) + 1)
    if len(raw) > 1 << 20:
        return None
    parts = raw.split(b"\n", line - 1)
    if len(parts) != line:
        return None
    owner, _, method = name.rpartition(".")
    indent = b"    " * name.count(".")
    limit = 180 if declaration == "comfy.ops.cast_modules_with_vbar" else 128
    lines = parts[-1].split(b"\n", limit + 2)
    if declaration == "comfy.utils.tiled_scale_multidim":
        if lines[0] != b"@torch.inference_mode()":
            return None
        lines = lines[1:]
    if name in ("attention_sub_quad", "attention_split") and lines[0] == b"@wrap_attn":
        lines = lines[1:]
    if (name in ("disable_weight_init._lazy_load_from_state_dict", "disable_weight_init._zero_init_parameter")
            and lines[0] == indent + b"@staticmethod"):
        lines = lines[1:]
    if not lines[0].startswith(indent + b"def " + method.encode() + b"("):
        return None
    end = 1
    while end < len(lines) and (not lines[end] or lines[end].startswith((indent + b" ", indent + b")"))):
        end += 1
    if end > limit:
        return None
    plain = b"\n".join(row[len(indent):] for row in lines[:end]).rstrip(b"\n") + b"\n"
    accepted = _TILED if declaration in _TILED else _DECLARATIONS
    if len(plain) > 8192 or hashlib.sha256(plain).hexdigest() not in accepted[declaration or name]:
        return None
    # Only the matched bytes are compiled. Recreate a method's lexical scope
    # without executing its decorators, base class declarations or defaults.
    source = plain
    for cls in reversed(owner.split(".") if owner else []):
        source = b"class " + cls.encode() + b":\n" + b"\n".join(b"    " + row for row in source.split(b"\n"))
    # CPython compiles calls on imported modules with different argument
    # bits for LOAD_GLOBAL and LOAD_ATTR. Supply their lexical declarations
    # only. No code object produced here is executed.
    lexical = (b"import torch, math, logging, sys, os, platform, psutil, comfy, comfy_aimdo, comfy_kitchen, "
               b"torch.nn.functional as F, model_management, numpy as np\n")
    if declaration == "comfy.ops.uncast_bias_weight":
        # The inline release calls os.wait_stream on its local stream. An invented import of os changes CPython's
        # method call encoding, so use the actual imports for this role on the running interpreter.
        lexical = b"import torch, comfy.model_management, comfy_aimdo.model_vbar\n"
    if declaration == "comfy.utils.tiled_scale_multidim":
        lexical = b"import torch, itertools\n"
    if declaration in ("comfy.sd.VAE.decode_tiled", "comfy.sd.VAE.decode_tiled_3d"):
        lexical = b"import comfy.utils; from comfy import model_management\n"
    if path.parent.name == "vae" and path.parent.parent.name == "lightricks":
        lexical = b"import threading, " + lexical.removeprefix(b"import ")
    if declaration == "comfy.ldm.minimax.vae.EncoderFCN3D.__init__":
        lexical = b"import torch, torch.nn as nn\n"
    if declaration == "comfy.memory_management.read_tensor_file_slice_into":
        lexical = b"import ctypes, dataclasses, torch, comfy_aimdo\n"
    if declaration in ("comfy.memory_management.interpret_gathered_like", "comfy.memory_management.cat_gathered"):
        lexical = b"import torch, comfy_kitchen as ck; from comfy_kitchen.tensor import QuantizedTensor\n"
    if declaration == "comfy.ldm.util.get_obj_from_str":
        lexical = b"import importlib\n"
    prefix = b"\n" * (line - name.count(".") - 2)
    unit = compile(lexical + prefix + source, str(path), "exec", flags=flags, dont_inherit=True)
    for _ in name.split("."):
        unit, = (part for part in unit.co_consts if type(part) is types.CodeType and part.co_name != "__annotate__")
    return unit


def _same_constant(actual: Any, expected: Any) -> bool:
    # Only descend as far as the reviewed tree. Never ask a foreign constant to serialize, compare or format itself.
    if type(actual) is not type(expected):
        return False
    if type(expected) is types.CodeType:
        return all(_same_constant(getattr(actual, key), getattr(expected, key)) for key in (
            "co_name", "co_qualname", "co_flags", "co_argcount", "co_posonlyargcount", "co_kwonlyargcount",
            "co_stacksize", "co_nlocals", "co_names", "co_varnames", "co_freevars", "co_cellvars",
            "co_code", "co_consts", "co_exceptiontable"))
    if type(expected) is tuple:
        return len(actual) == len(expected) and all(_same_constant(a, b) for a, b in zip(actual, expected, strict=True))
    if type(expected) is slice:  # from Python 3.14 a slice of constants is a constant of the code
        return all(_same_constant(getattr(actual, k), getattr(expected, k)) for k in ("start", "stop", "step"))
    if expected is Ellipsis:
        return actual is Ellipsis
    if type(expected) is float:
        return struct.pack(">d", actual) == struct.pack(">d", expected)
    return is_type(expected, (type(None), int, bool, str, bytes)) and bool(actual == expected)


def is_type(val: Any, allowed: tuple[type, ...]) -> bool:
    t = type(val)
    return any(t is c for c in allowed)


def stock_consumer(fn: types.FunctionType, module: str, field: str, value: Any) -> bool:
    """Prove the owner and actual code of an otherwise eligible accounting read.

    Other globals still participate in the census. The loaded interpreter,
    standard library, loader and dependency modules are trusted.
    """
    code = fn.__code__
    name = code.co_qualname
    package = sys.modules.get("comfy")
    installed = sys.modules.get(module)
    leaf = module.rpartition(".")[2]
    if (type(package) is not types.ModuleType or type(installed) is not types.ModuleType
            or fn.__builtins__ is not vars(builtins) or vars(package).get(leaf) is not installed or fn.__globals__ is not vars(installed)
            or type(fn.__module__) is not str or fn.__module__ != module or fn.__closure__ is not None
            or name not in _DECLARATIONS or fn.__name__ != name or fn.__qualname__ != name):
        return False
    namespace = vars(installed)
    filename = namespace.get("__file__")
    spec = namespace.get("__spec__")
    if (namespace.get(name) is not fn or field not in namespace or field not in code.co_names or namespace.get(field) is not value
            or type(filename) is not str or filename != code.co_filename or type(spec) is not ModuleSpec
            or type(spec.origin) is not str or spec.origin != filename or type(spec.name) is not str or spec.name != module
            or fn.__kwdefaults__ is not None):
        return False
    defaults = {"models_for_pin_eviction": (None,), "interrupt_current_processing": (True,)}
    if not _same_constant(fn.__defaults__, defaults.get(name)):
        return False
    path = Path(filename)
    line = code.co_firstlineno
    try:
        if (not path.is_absolute() or path.parts[-2:] != ("comfy", leaf + ".py")
                or not 1 <= line <= 16384):
            return False
        flags = __future__.annotations.compiler_flag if module == "comfy.model_management" else 0
        info = path.stat()
        if not stat.S_ISREG(info.st_mode) or info.st_size > 1 << 20:
            return False
        stamp = (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)
        return _same_constant(code, _reviewed(path, name, line, flags, stamp))
    except (OSError, ValueError, SyntaxError):
        return False


def reviewed_use(fn: types.FunctionType, module: str) -> bool:
    """Check the installed consumer without evaluating source or calling descriptors."""
    source = sys.modules.get(module)
    if type(source) is not types.ModuleType or vars(source) is not fn.__globals__:
        return False
    namespace = vars(source)
    filename = namespace.get("__file__")
    spec = namespace.get("__spec__")
    code = fn.__code__
    name = code.co_qualname
    role = module + "." + name
    declaration = role if role in _DECLARATIONS else name
    if (type(filename) is not str or type(spec) is not ModuleSpec
            or type(spec.name) is not str or spec.name != module
            or type(spec.origin) is not str or spec.origin != filename
            or code.co_filename != filename or fn.__builtins__ is not vars(builtins)
            or declaration not in _DECLARATIONS):
        return False
    entry: Any = source
    owner = None
    for segment in name.split("."):
        if type(entry) is types.ModuleType:
            entry = vars(entry).get(segment)
        elif type(entry) is type:
            owner = entry
            entry = vars(type)["__dict__"].__get__(entry).get(segment)
        else:
            return False
    if fn.__closure__ is not None:
        if (role not in (
                "comfy.ops.disable_weight_init.Linear.__init__", "comfy.ops.disable_weight_init.Linear._load_from_state_dict",
                "comfy.ops.disable_weight_init.Embedding.__init__",
                "comfy.ops.disable_weight_init.Embedding._load_from_state_dict",
                "comfy.ops.disable_weight_init.Conv2d.forward", "comfy.ops.disable_weight_init.Conv3d.forward",
                "comfy.ops.disable_weight_init.Conv3d._conv_forward",
                "comfy.ldm.wan.vae.CausalConv3d.forward", "comfy.ldm.minimax.vae.CausalConv3d.forward",
                "comfy.ldm.lightricks.vae.na_diffusion_decoder.CausalDiffusionVAE.__init__",
                "comfy.ldm.minimax.vae.MiniMaxH3VideoVAE.__init__", "comfy.ldm.minimax.vae.EncoderFCN3D.__init__",
                "comfy.ldm.models.autoencoder.AutoencodingEngine.__init__")
                or code.co_freevars != ("__class__",) or fn.__closure__[0].cell_contents is not owner):
            return False
    if role == "comfy.sd.VAE.decode":
        from .vae_decode_wrappers import decode_target

        entry = decode_target(fn, owner, entry)
    elif role == "comfy.model_management.get_free_memory":
        from .vae_decode_code import unwrapped

        entry = unwrapped(entry)
    if (name in ("disable_weight_init._lazy_load_from_state_dict", "disable_weight_init._zero_init_parameter")
            and type(entry) is staticmethod):
        entry = entry.__func__
    if name in ("attention_split", "attention_sub_quad"):
        if type(entry) is not types.FunctionType or vars(entry).get("__wrapped__") is not fn:
            return False
    elif entry is not fn:
        return False
    path = Path(filename)
    suffix = (*tuple(module.split("."))[:-1], module.split(".")[-1] + ".py")
    line = code.co_firstlineno
    try:
        if not path.is_absolute() or path.parts[-len(suffix):] != suffix or not 1 <= line <= 16384:
            return False
        info = path.stat()
        if not stat.S_ISREG(info.st_mode) or info.st_size > 1 << 20:
            return False
        stamp = (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)
        flags = __future__.annotations.compiler_flag if module == "comfy.model_management" else 0
        return _same_constant(code, _reviewed(path, name, line, flags, stamp, declaration))
    except (OSError, ValueError, SyntaxError):
        return False


def loaded_root() -> str | None:
    """Find a single source tree behind the package and its loaded decoder dependencies."""
    package = sys.modules.get("comfy")
    if type(package) is not types.ModuleType:
        return None
    roots: set[Path] = set()
    for suffix, filename in (("", "__init__.py"), (".model_management", "model_management.py"), (".sd", "sd.py")):
        module = sys.modules.get("comfy" + suffix)
        if module is None and suffix:
            continue
        if type(module) is not types.ModuleType or (suffix and vars(package).get(suffix[1:]) is not module):
            return None
        location = vars(module).get("__file__")
        spec = vars(module).get("__spec__")
        origin = spec.origin if type(spec) is ModuleSpec else None
        if location is None and not suffix and origin is None:
            continue  # Namespace packages have no __init__.py.
        if type(location) is not str or not Path(location).is_absolute():
            return None
        if spec is not None and (type(origin) is not str or origin != location):
            return None
        path = Path(location).resolve(strict=True)
        if not path.is_file() or path.parts[-2:] != ("comfy", filename):
            return None
        roots.add(path.parent)
    if len(roots) != 1:
        return None
    root, = roots
    for entry in vars(package).get("__path__", ()):
        if type(entry) is not str or not Path(entry).is_absolute() or Path(entry).resolve(strict=True) != root:
            return None
    # A re-import can leave a concrete child from another checkout behind.
    # Such a child can veto the root but cannot establish it on its own.
    for name, child in sys.modules.copy().items():
        if not name.startswith("comfy.") or type(child) is not types.ModuleType:
            continue
        location = vars(child).get("__file__")
        spec = vars(child).get("__spec__")
        origin = spec.origin if type(spec) is ModuleSpec else None
        for path_text in (location, origin):
            if path_text is None:
                continue
            if type(path_text) is not str or not Path(path_text).is_absolute():
                return None
            if not Path(path_text).resolve(strict=True).is_relative_to(root):
                return None
    return str(root.parent)


def checked_revision(directories: tuple[str, str] | None) -> str:
    """Read a full Git object ID before deriving a short wire label for the imported tree."""
    if directories is None:
        return "unknown"
    private, common = (Path(name) for name in directories)

    def read(path: Path) -> str:
        if not path.is_file():
            return ""
        with path.open("rb") as stream:
            return stream.read(1025).decode("ascii").removesuffix("\n")

    oid = read(private / "HEAD")
    if oid.startswith("ref: "):
        ref = oid[5:]
        if (not ref.startswith("refs/heads/") or len(ref) > 512 or "\\" in ref or ".." in ref
                or any(not part or part.startswith(".") or part.endswith(".lock") for part in ref.split("/"))
                or any(ch.isspace() or ch in "~^:?*[" for ch in ref)):
            return "unknown"
        for root in (private, common):
            if (root / ref).exists():
                oid = read(root / ref)
                break
        else:
            packed = common / "packed-refs"
            if not packed.is_file() or packed.stat().st_size > 8 << 20:
                return "unknown"
            hits = []
            with packed.open("rb") as stream:
                for line in stream:
                    candidate, _, key = line.removesuffix(b"\n").partition(b" ")
                    if key == ref.encode("ascii"):
                        hits.append(candidate.decode("ascii"))
                        if len(hits) > 1:
                            return "unknown"
            oid = hits[0] if hits else ""
    if len(oid) not in (40, 64) or not all(ch in "0123456789abcdef" for ch in oid) or not int(oid[:12], 16):
        return "unknown"
    return oid[:12]


_MUTATING_METHODS = frozenset({
    "append", "extend", "insert", "pop", "popitem", "remove", "clear", "reverse", "sort", "update", "setdefault",
    "add", "discard", "difference_update", "intersection_update", "symmetric_difference_update", "__setitem__",
    "__delitem__", "__iadd__", "__imul__", "__ior__", "__iand__", "__isub__", "__ixor__"})
_MUTATING_OPERATORS = frozenset({
    "iadd", "isub", "imul", "imatmul", "itruediv", "ifloordiv", "imod", "ipow", "ilshift", "irshift", "iand", "ixor",
    "ior", "iconcat", "setitem", "delitem"})
_MUTABLE_TYPES = (list, dict, set, bytearray)
_ATTR_MUTATOR_BUILTINS = (builtins.setattr, builtins.delattr, builtins.vars, builtins.globals, builtins.locals,
                          builtins.eval, builtins.exec, builtins.compile, builtins.__import__)
_DESCRIPTOR_TYPES = (types.MethodDescriptorType, types.WrapperDescriptorType, types.BuiltinMethodType)


def walk_values(roots: Sequence[Any], check: Callable[[Any], bool], *, max_items: int = 1024, max_depth: int = 8) -> bool:
    """Walk values and nested containers, returning True on a match or budget/depth overflow."""
    stack, seen, budget = [(item, 0) for item in roots], set(), max_items
    while stack:
        val, depth = stack.pop()
        budget -= 1
        if budget < 0 or depth > max_depth or check(val):
            return True
        if id(val) in seen:
            continue
        items: Any = (val if is_type(val, (tuple, list, set, frozenset))
                      else (item for pair in val.items() for item in pair) if type(val) is dict
                      else (val.func, val.args, val.keywords, vars(val)) if type(val) is functools.partial
                      else (val.start, val.stop, val.step) if type(val) is slice else None)
        if items is not None:
            seen.add(id(val))
            stack.extend((item, depth + 1) for item in items)
    return False


def is_dynamic_attr_mutator(val: Any) -> bool:
    return (any(val is target for target in _ATTR_MUTATOR_BUILTINS)
            or (is_type(val, _DESCRIPTOR_TYPES)
                and getattr(val, "__name__", None) in ("__setattr__", "__delattr__", "__getattribute__")))


def is_container_mutator(val: Any) -> bool:
    return (is_dynamic_attr_mutator(val) or val is builtins.getattr
            or (is_plain_module(val) and vars(val).get("__name__", "") in ("operator", "_operator"))
            or ((type(val) is types.BuiltinFunctionType or type(val) is types.FunctionType)
                and getattr(val, "__module__", None) in ("operator", "_operator")
                and getattr(val, "__name__", None) in _MUTATING_OPERATORS)
            or ((type(val) is types.MethodDescriptorType or type(val) is types.WrapperDescriptorType)
                and any(getattr(val, "__objclass__", None) is cls for cls in _MUTABLE_TYPES)
                and getattr(val, "__name__", None) in _MUTATING_METHODS))
