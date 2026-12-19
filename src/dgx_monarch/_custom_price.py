"""Static stock sampler checks for the optional H3 price reduction."""
from __future__ import annotations

import sys
from inspect import getattr_static
from types import CodeType, FunctionType, GetSetDescriptorType, MethodType, ModuleType, SimpleNamespace
from typing import Any
from weakref import ReferenceType, WeakKeyDictionary, ref

import torch

# Trust the registered stock class at first observation. This detects later
# method changes, not arbitrary patches made before the driver saw the class.
_methods: WeakKeyDictionary[type, tuple[ReferenceType[FunctionType], CodeType]] = WeakKeyDictionary()
# Each registered operation has its own first observation. Keep neither the
# wrapper nor its target alive, and never cache options or default values.
_operations: WeakKeyDictionary[
    FunctionType, tuple[ReferenceType[CodeType], ReferenceType[FunctionType], ReferenceType[CodeType]]
] = WeakKeyDictionary()


def registered(namespace: Any, name: str) -> object:
    """Only use plain registry entries, never lazy attributes or descriptors."""
    if type(namespace) is ModuleType or type(namespace) is SimpleNamespace:
        return vars(namespace).get(name)
    return None


def stock_inputs(sampler: Any) -> tuple[Any, Any, Any] | None:
    """Read plain stock fields without binding a replacement descriptor."""
    cls = type(sampler)
    if (type(cls) is not type or cls is not registered(sys.modules.get("comfy.samplers"), "KSAMPLER")
            or getattr_static(cls, "__getattribute__") is not object.__getattribute__
            or type(getattr_static(cls, "__dict__", None)) is not GetSetDescriptorType):
        return None
    method = vars(cls).get("sample")
    if type(method) is not FunctionType:
        return None
    original, code = _methods.setdefault(cls, (ref(method), method.__code__))
    if method is not original() or method.__code__ is not code:
        return None
    fields = vars(sampler)
    if type(fields) is not dict or any(type(k) is not str for k in fields) or "sample" in fields:
        return None
    registry = registered(sys.modules.get("comfy.k_diffusion"), "sampling")
    return (registry, getattr_static(sampler, "sampler_function", None),
            getattr_static(sampler, "extra_options", None))


def _no_grad_code(code: CodeType, template: object) -> bool:
    """Torch can rename the decorate_context frame to the context class."""
    if type(template) is not CodeType or template.co_name != "decorate_context":
        return False
    if code is template:
        return True
    # _set_stack_frame_name replaces only the two names. Check all other
    # fields, including the exception table and the identities of constants.
    if code.co_name != "no_grad" or code.co_qualname != "no_grad":
        return False
    if len(code.co_consts) != len(template.co_consts) or any(
        a is not b for a, b in zip(code.co_consts, template.co_consts, strict=True)
    ):
        return False
    fields = (
        "co_code", "co_exceptiontable", "co_flags", "co_stacksize", "co_nlocals",
        "co_argcount", "co_posonlyargcount", "co_kwonlyargcount", "co_names",
        "co_varnames", "co_freevars", "co_cellvars", "co_filename", "co_firstlineno", "co_linetable",
    )
    return all(getattr(code, key) == getattr(template, key) for key in fields)


def _operation_body(function: FunctionType) -> FunctionType | None:
    """Accept a plain implementation or the actual torch.no_grad closure."""
    if function.__closure__ is None:
        return function
    decorator = registered(sys.modules.get("torch.utils._contextlib"), "context_decorator")
    if (type(decorator) is not FunctionType or function.__globals__ is not decorator.__globals__
            or not any(_no_grad_code(function.__code__, const) for const in decorator.__code__.co_consts)):
        return None
    cells = dict(zip(function.__code__.co_freevars, function.__closure__, strict=True))
    try:
        factory = cells["ctx_factory"].cell_contents
        body = cells["func"].cell_contents
    except (KeyError, ValueError):
        return None
    attributes = vars(function)
    if type(attributes) is not dict or any(type(k) is not str for k in attributes):
        return None
    if (type(factory) is MethodType and type(factory.__self__) is torch.no_grad
            and factory.__func__ is getattr_static(torch.no_grad, "clone", None)
            and isinstance(body, FunctionType) and type(body) is FunctionType
            and body.__closure__ is None and body is attributes.get("__wrapped__")):
        return body
    return None


def effective_cfg_pp(function: FunctionType, options: dict) -> object:
    """Read the current default only when the caller supplies no override."""
    outer = function.__code__
    body = _operation_body(function)
    if body is None:
        return None
    code = body.__code__
    positional = code.co_argcount
    names = code.co_varnames[:positional + code.co_kwonlyargcount]
    if "cfg_pp" not in names:
        return None
    index = names.index("cfg_pp")
    if index < positional and index < max(3, code.co_posonlyargcount):
        return None  # Stock passes the model, noise and sigmas positionally.
    if function.__code__ is not outer or body.__code__ is not code:
        return None
    first, target, implementation = _operations.setdefault(function, (ref(outer), ref(body), ref(code)))
    if first() is not outer or target() is not body or implementation() is not code:
        return None
    if "cfg_pp" in options:
        return options["cfg_pp"]
    if index >= positional:
        keywords = body.__kwdefaults__
        if type(keywords) is dict and all(type(k) is str for k in keywords):
            return keywords.get("cfg_pp")
        return None
    defaults = body.__defaults__
    if type(defaults) is not tuple or len(defaults) > positional or index < positional - len(defaults):
        return None
    return defaults[index - positional]
