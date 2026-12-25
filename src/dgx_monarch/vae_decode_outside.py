"""Keep a decode on the driver when it could run a function from outside ComfyUI and torch.

A custom node can put a function of its own over one a decoder calls. Its code
and its module's settings could be compared, but it can also read a file, the
environment, a clock or a table another node fills, and no list of those is
complete. Two hosts whose copies answer differently would put two decoders
into one image, so such a function is never compared: it ends the split. The
same holds for the attention function a custom node put under a decoder.
Leaf module: the standard library and sibling ``vae_decode_*`` leaves only.
"""
from __future__ import annotations

import functools
import gc
import sys
import types
from collections.abc import Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from typing import Any

from .vae_decode_code import _BUILTIN, NoCensus, _outside, _outside_module, qualified, unwrapped
from .vae_decode_reads import _nested, bound, global_reads, is_plain_module, top
from .vae_decode_state import _EXTERNAL_PACKAGES, is_real_external_module


def home(modules: Iterable[Any]) -> frozenset[str]:
    """The decoder's own package: that of the first of its classes that is not torch's."""
    names = (qualified(type(module)) for module in modules)
    return frozenset(top(name) for name in [next((name for name in names if not _outside_module(name)), "")] if name)


def _builds_named_tuple(fn: types.FunctionType) -> bool:
    """The ``__new__`` Python writes for a named tuple, in a namespace that holds ``tuple.__new__`` alone."""
    space = fn.__globals__
    return (len(space) == 3 and space.get("_tuple_new") is tuple.__new__ and space.get("__builtins__") == {}
            and fn.__code__.co_names == ("_tuple_new",) and fn.__closure__ is None)


def refuse(outside: Sequence[types.FunctionType]) -> None:
    """Name the first of the outside functions the census reached, if any."""
    for fn in outside:
        if _builds_named_tuple(fn):
            continue
        raise NoCensus(f"the decoder can run {fn.__globals__.get('__name__')}.{fn.__code__.co_qualname}, "
                       "a function from outside ComfyUI and torch")


@contextmanager
def naming(fn: types.FunctionType) -> Iterator[None]:
    """Name ``fn``, an outside function, in the reason that any check of it gives."""
    try:
        yield
    except NoCensus as exc:
        raise NoCensus(f"{exc}, in {fn.__globals__.get('__name__')}.{fn.__code__.co_qualname}, "
                       "a function from outside ComfyUI and torch") from exc


@contextmanager
def naming_methods(orders: Iterable[Sequence[type]]) -> Iterator[None]:
    """Let a refusal name the function a custom node put on one of the decoder's own classes, if there is one.

    A check can stop at what such a function hides, such as the cleanup in
    the stock one, before the census has reached the function itself.
    """
    try:
        yield
    except NoCensus as exc:
        if "a function from outside ComfyUI and torch" not in str(exc):
            owners = {id(o): o for order in orders for o in order if not _outside(o)}.values()
            parts = [part for owner in owners for _, part in _members(owner) if type(part) is types.FunctionType]
            found = [(part, *is_real_external_module(part.__globals__)) for part in parts]
            refuse([part for part, package, library in found if not library and package not in ("comfy", top(__name__))])
        raise


@functools.lru_cache(maxsize=64)
def _own_names(module: str, name: str) -> frozenset[str] | None:
    """The names torch's own class statement sets, read from its compiled file, or None if unreadable."""
    try:
        code = vars(sys.modules[module])["__spec__"].loader.get_code(module)
        body, = (c for c in code.co_consts if type(c) is types.CodeType and c.co_name == name)
    except Exception:
        return None
    return frozenset(body.co_names)


@functools.lru_cache(maxsize=512)
def _file_code(module: str) -> frozenset[types.CodeType]:
    """All code in a library module's compiled file. Empty if unreadable, so nothing passes for its own."""
    try:
        return frozenset(_nested(vars(sys.modules[module])["__spec__"].loader.get_code(module)))
    except Exception:
        return frozenset()


def check_comfys_own(fn: types.FunctionType) -> None:
    """Refuse a function that calls itself ComfyUI's and is not in the file of its module in ComfyUI's folder.

    Any code can name its module ``comfy.something`` or run in the namespace
    of one of ComfyUI's modules, and may then read what no comparison sees.
    """
    name, root = fn.__globals__.get("__name__"), next(iter(sys.modules["comfy"].__path__), "")
    module = sys.modules.get(name) if type(name) is str else None
    if is_plain_module(module) and vars(module) is fn.__globals__:
        origin = getattr(vars(module).get("__spec__"), "origin", None)
        if type(origin) is str and root and origin.startswith(root.rstrip("/") + "/") and fn.__code__ in _file_code(name):
            return
    raise NoCensus(f"the decoder can run {name}.{fn.__code__.co_qualname}, which is not in ComfyUI's own file of that module")


def cached(wrapper: Any) -> types.FunctionType:
    """The function an ``lru_cache`` wrapper calls. ``__wrapped__`` is only a label that anybody can set.

    The function follows the results the cache keeps, so it is the last one the wrapper refers to.
    """
    label = vars(wrapper).get("__wrapped__")
    calls = [ref for ref in gc.get_referents(wrapper) if type(ref) is types.FunctionType]
    if type(label) is not types.FunctionType or not calls or calls[-1] is not label:
        raise NoCensus("a cached decoder function calls another function than the one it names")
    return label


def _trusted(module: Any) -> bool:
    return type(module) is str and (top(module) in _EXTERNAL_PACKAGES or top(module) in sys.stdlib_module_names)


def _library_own(value: Any, inside: tuple[Any, ...] = ()) -> bool:
    """Whether a library name still holds plain data, a class or a function of that library.

    A function must be in its module's own file, and so must every function it
    holds: ``torch.no_grad()`` returns torch's code around a custom one.
    """
    value = unwrapped(value)
    kind = type(value)
    if kind is types.MethodType:
        value, kind = value.__func__, type(value.__func__)
    if kind is functools._lru_cache_wrapper:  # its __wrapped__ is only a label; the function it calls is a direct reference
        return all(_library_own(ref, (*inside, value)) for ref in gc.get_referents(value) if type(ref) is types.FunctionType)
    if kind is types.FunctionType:
        if any(value is outer for outer in inside):
            return True
        space = value.__globals__
        if len(inside) > 8 or not is_real_external_module(space)[1] or value.__code__ not in _file_code(space["__name__"]):
            return False
        for cell in value.__closure__ or ():
            try:
                if not _library_own(cell.cell_contents, (*inside, value)):
                    return False
            except ValueError:
                continue
        return True
    if any(kind is builtin for builtin in _BUILTIN):
        owner: Any = getattr(value, "__self__", None) or getattr(value, "__objclass__", None)
        if is_plain_module(owner):
            return _trusted(vars(owner).get("__name__"))
        return _trusted(qualified(owner) if issubclass(type(owner), type) else getattr(value, "__module__", None))
    if qualified(kind) == "nanobind.nb_func" and type(vars(kind).get("__call__")) is types.WrapperDescriptorType:
        return _trusted(getattr(value, "__module__", None))  # comfy-kitchen's compiled functions are of this kind
    if issubclass(kind, type):
        return _trusted(qualified(value))
    return is_plain_module(value) or not (callable(value) or hasattr(kind, "__get__"))


def runs_uncompiled(mark: Any, fn: Any) -> bool:
    """Whether ``mark`` is what torch keeps on ``fn`` after its first call: torch's own code that runs ``fn`` uncompiled.

    ``torch._disable_dynamo`` makes it once, stores it as ``__dynamo_disable`` and calls it from then on. Only the
    process that called ``fn`` has it, so a mark of this kind is no difference between two hosts.
    """
    source = sys.modules.get("torch._dynamo.eval_frame")
    if (not is_plain_module(source) or type(mark) is not types.FunctionType or mark.__globals__ is not vars(source)
            or mark.__code__ not in _file_code("torch._dynamo.eval_frame")
            or mark.__code__.co_qualname != "DisableContext.__call__.<locals>._fn" or mark.__defaults__ or mark.__kwdefaults__):
        return False
    held = {name: gc.get_referents(cell) for name, cell in zip(mark.__code__.co_freevars, mark.__closure__ or (), strict=True)}
    if held.keys() != {"fn", "self"} or any(len(values) != 1 for values in held.values()):
        return False
    (calls,), (context,) = held["fn"], held["self"]
    return calls is fn and type(context) is vars(source).get("DisableContext") and vars(context).get("callback", fn) is None


def _parts(member: Any) -> tuple[Any, ...]:
    if type(member) is staticmethod or type(member) is classmethod:
        return (member.__func__,)
    return (member.fget, member.fset, member.fdel) if type(member) is property else (member,)


def _members(owner: type) -> Iterator[tuple[str, Any]]:
    for name, member in vars(type)["__dict__"].__get__(owner).items():
        if name in ("__annotate_func__", "__annotations_cache__"):  # Python 3.14 has the annotations in a function; no call runs it
            continue
        yield from ((name, part) for part in map(unwrapped, _parts(member)))


def _only_added(owner: type, name: str, used: frozenset[Any]) -> bool:
    """A helper a library hung on a torch class: torch has no such name, and no decoder code uses it.

    A name that a base class defines is torch's too. Most methods of a tensor
    come from its compiled base, where a Python function set on
    ``torch.Tensor`` hides them.
    """
    if any(name in vars(type)["__dict__"].__get__(base) for base in vars(type)["__mro__"].__get__(owner)[1:]):
        return False
    own = _own_names("torch._tensor" if qualified(owner) == "torch.Tensor" else owner.__module__, owner.__name__)
    return own is not None and name not in own and not name.startswith("__") and name not in used


def _einops_backends() -> list[type]:
    """The classes behind einops' functions, which reach them through an object and not by name."""
    module = sys.modules.get("einops._backends")
    if module is None:
        return []
    tensor = sys.modules["torch"].Tensor
    module.get_backend(sys.modules["torch"].empty(0))  # the decoder's first call would pick one and keep it
    for kind, backend in list(module._type2backend.items()):
        if issubclass(kind, tensor) and (type(backend) is not module.TorchBackend
                                         or not all(map(_library_own, vars(backend).values()))):
            raise NoCensus("einops handles torch tensors with an object that is not its own")
    return [module.TorchBackend, module.AbstractBackend]


def _kitchen_backends() -> list[dict[str, Any]]:
    """The names in each of comfy-kitchen's enabled backends. A function of the package picks one of them at each call.

    One that is switched off answers no call. On a CUDA host ComfyUI switches triton off, whose functions are not plain ones.
    """
    module = sys.modules.get("comfy_kitchen.registry")
    if module is None:
        return []
    return [vars(backend) for name, backend in module.registry._backends.items()
            if module.registry.is_available(name) and is_plain_module(backend)]


def check_overrides(weights: Iterable[Mapping[str, Any]]) -> None:
    """Refuse whatever answers torch's calls in its place: an active mode, autocast, or a weight of its own class."""
    torch = sys.modules["torch"]
    if (sys.modules["torch.overrides"]._get_current_function_mode_stack()
            or sys.modules["torch.utils._python_dispatch"]._get_current_dispatch_mode_stack()):
        raise NoCensus("a torch function or dispatch mode is active and may change what torch computes")
    if any(torch.is_autocast_enabled(device) for device in ("cpu", "cuda")):
        raise NoCensus("torch.autocast is active and may change the dtype torch computes in")
    if torch.backends.cudnn.benchmark:
        raise NoCensus("torch.backends.cudnn.benchmark is on, as ComfyUI's --fast autotune sets it, "
                       "and each host then picks its kernels by its own timing")
    if getattr(torch._C, "_cuda_tunableop_is_enabled", bool)():  # a torch without CUDA has no such switch
        raise NoCensus("torch.cuda.tunable is on, and each host then picks its matrix kernels by its own timing")
    for held in weights:
        for name, weight in held.items():
            if weight is not None and type(weight) is not torch.nn.Parameter and type(weight) is not torch.Tensor:
                raise NoCensus(f"the decoder's {name} is a {qualified(type(weight))}, which may change what torch computes")


def check_library(orders: Iterable[Sequence[type]], followed: Sequence[types.FunctionType],
                  called: Sequence[types.FunctionType]) -> None:
    """Refuse a torch class or a library name that no longer holds the library's own code.

    The census trusts the installed libraries and records no entry for the
    torch classes in ``orders``, the lookup orders of the decoder's classes,
    nor for what the libraries' own functions call. Both are checked here,
    and so are ``torch.Tensor`` and what einops and comfy-kitchen pick at each
    call. The base of ``torch.Tensor`` is a compiled class whose members Python
    cannot replace.
    """
    owners = list({id(o): o for order in (*orders, (sys.modules["torch"].Tensor,)) for o in order if _outside(o)}.values())
    owners += _einops_backends()
    methods = [part for owner in owners for name, part in _members(owner)
               if name != "reset_parameters" and type(part) is types.FunctionType and _library_own(part)]
    used = frozenset(name for fn in (*followed, *methods) for code in _nested(fn.__code__)
                     for name in (*code.co_names, *(c for c in code.co_consts if type(c) is str)))
    for owner in owners:
        for name, part in _members(owner):
            # torch runs reset_parameters only while it builds a layer, and the weights are compared by value.
            if name == "reset_parameters" or _library_own(part) or _only_added(owner, name, used):
                continue
            if type(part) is types.FunctionType and not is_real_external_module(part.__globals__)[1]:
                refuse([part])
            whose = "torch" if top(qualified(owner)) == "torch" else "the library"
            raise NoCensus(f"{qualified(owner)}.{name} is not {whose}'s own method")
    pending, seen = [*followed, *methods, *called], set[int]()
    while pending:
        fn = pending.pop()
        if id(fn) in seen:
            continue
        seen.add(id(fn))
        if len(seen) > 8192:
            raise NoCensus("the decoder's libraries call too many functions to check")
        for read in global_reads(fn.__code__):
            found = bound(fn.__globals__, read, _EXTERNAL_PACKAGES | {"comfy"})  # MiniMax H3 names comfy.quant_ops.ck
            if found is None or top(found[0]) not in _EXTERNAL_PACKAGES:
                continue
            versions = [names[found[1]] for names in _kitchen_backends() if found[1] in names] if found[0] == "comfy_kitchen" else []
            for value in (found[2], *versions):
                if not _library_own(value):
                    if type(value) is types.FunctionType and not is_real_external_module(value.__globals__)[1]:
                        refuse([value])
                    raise NoCensus(f"{found[0]}.{found[1]} is not the library's own function")
                if type(value) is types.FunctionType and (
                        versions or found[0].startswith(("torch.nn.", "einops.", "comfy_kitchen."))):
                    pending.append(value)
