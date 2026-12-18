"""Reject a decoder callback whose answer can depend on the number of earlier calls."""

from __future__ import annotations

import dis
import functools
import types
from typing import Any

from .vae_decode_code import NoCensus, canonical
from .vae_decode_reads import _nested, reviewed_use


def _mutable(value: Any) -> bool:
    if type(value) is tuple:
        return any(_mutable(item) for item in value)
    return type(value) is list or type(value) is dict or type(value) is set


def _selection(value: Any, instructions: list[dis.Instruction], pos: int, *, alternatives: bool = False) -> None:
    """A mutable reference may only feed literal indexing to an immutable value."""
    while _mutable(value):
        if pos + 1 >= len(instructions):
            break
        if type(value) is set:
            break
        key, op = instructions[pos:pos + 2]
        if key.opname != "LOAD_CONST" or op.opname not in ("BINARY_SUBSCR", "BINARY_OP"):
            break
        if op.opname == "BINARY_OP" and op.argrepr != "[]":
            break
        if type(value) is dict:
            # No lookup could be trusted until every key is known inert.
            if any(type(k) is not str and type(k) is not int for k in value):
                break
            if type(key.argval) is not str and type(key.argval) is not int:
                break
        elif type(key.argval) is not int:
            if alternatives and type(key.argval) is str:
                return  # A list or tuple cannot supply a field from the mapping branch.
            break
        try:
            value = value[key.argval]
        except (LookupError, OverflowError):
            if alternatives:
                return  # This constant key cannot yield a reference on this instance.
            break
        pos += 2
    if _mutable(value):
        raise NoCensus("the decoder may change or share an input across calls")


def _arguments(fn: types.FunctionType) -> dict[str, Any]:
    code = fn.__code__
    values = fn.__defaults__ or ()
    end = code.co_argcount
    names = code.co_varnames[end - len(values):end]
    out = dict(zip(names, values, strict=True))
    out.update(fn.__kwdefaults__ or {})
    for name, cell in zip(code.co_freevars, fn.__closure__ or (), strict=True):
        try:
            out[name] = cell.cell_contents
        except ValueError:
            continue
    return out


def receiver(fn: types.FunctionType, state: dict[str, Any], owner: type) -> None:
    """Follow ordinary delegated methods with the original receiver state."""
    namespace = vars(owner)
    pending = [fn]
    seen = set()
    while pending:
        method = pending.pop()
        if method in seen:
            continue
        seen.add(method)
        if not method.__code__.co_argcount:
            raise NoCensus("the decoder's bound method has no visible receiver")
        name = method.__code__.co_varnames[0]
        for code in _nested(method.__code__):
            ops = list(dis.get_instructions(code))
            for i, op in enumerate(ops):
                if op.opname not in ("LOAD_FAST", "LOAD_DEREF", "LOAD_FAST_BORROW") or op.argval != name:
                    continue
                access = ops[i + 1]
                if access.opname not in ("LOAD_ATTR", "LOAD_METHOD"):
                    raise NoCensus("the decoder may change or pass on a bound receiver")
                if access.argval in state:
                    _selection(state[access.argval], ops, i + 2)
                else:
                    sibling = namespace.get(access.argval)
                    if type(sibling) is not types.FunctionType or access.argval.startswith("__"):
                        raise NoCensus("the decoder inspects a method receiver dynamically")
                    pending.append(sibling)


def global_writes(fn: types.FunctionType) -> set[str]:
    return {op.argval for code in _nested(fn.__code__) for op in dis.get_instructions(code)
            if op.opname in ("STORE_GLOBAL", "DELETE_GLOBAL")}


def _reviewed_default(fn: types.FunctionType, name: str) -> bool:
    module = fn.__globals__.get("__name__")
    if type(module) is not str:
        return False
    # The installed decode chain supplies its own cache index to its layers.
    # The attention layer has the same parameter but never reads it.
    if module in ("comfy.ldm.wan.vae", "comfy.ldm.wan.vae2_2") and name == "feat_idx":
        return reviewed_use(fn, module)
    # The caller's empty options are read by the outer VAE, before the
    # independent per-unit decoder calls.
    if module == "comfy.sd" and name == "vae_options" and fn.__code__.co_qualname == "VAE.decode":
        return reviewed_use(fn, module)
    # The distribution helper uses the default as the reduction axes only.
    if module == "comfy.ldm.modules.distributions.distributions" and name == "dims":
        return reviewed_use(fn, module)
    return False


# These defaults configure modules at construction. The already constructed
# instances have their own, independently compared settings.
_CONSTRUCTORS = {
    "comfy.ldm.wan.vae": ("WanVAE", "Encoder3d", "Decoder3d"),
    "comfy.ldm.wan.vae2_2": ("WanVAE", "Encoder3d", "Decoder3d"),
    "comfy.ldm.lightricks.vae.causal_video_autoencoder": ("Encoder", "Decoder"),
}


def _configuration(fn: types.FunctionType, owner: type | None, name: str) -> bool:
    module = fn.__globals__.get("__name__")
    if owner is None or type(module) is not str or module not in _CONSTRUCTORS:
        return False
    return (name in ("blocks", "attn_scales", "dim_mult", "temperal_downsample", "temperal_upsample")
            and fn.__code__.co_name == "__init__" and vars(type)["__dict__"].__get__(owner).get("__init__") is fn
            and canonical(owner, frozenset(module + "." + cls for cls in _CONSTRUCTORS[module])))


def captures(fn: types.FunctionType, *, entry: bool, owner: type | None) -> None:
    """Only inspect captured values after the reader has bounded and checked their types."""
    args = _arguments(fn)
    mutable = {name: item for name, item in args.items() if _mutable(item)}
    if not mutable and not fn.__code__.co_freevars:
        return
    for code in _nested(fn.__code__):
        if code is not fn.__code__ and not set(code.co_freevars).intersection(args):
            continue
        ops = list(dis.get_instructions(code))
        for pos, op in enumerate(ops):
            if op.opname in ("STORE_DEREF", "DELETE_DEREF") and op.argval in code.co_freevars:
                raise NoCensus("the decoder rebinds a captured value")
            if op.opname not in ("LOAD_DEREF", "LOAD_FAST", "LOAD_FAST_BORROW"):
                continue
            if op.argval not in mutable:
                continue
            if code is fn.__code__ and op.argval not in code.co_freevars:
                if _configuration(fn, owner, op.argval) or _reviewed_default(fn, op.argval):
                    continue
            value = mutable[op.argval]
            # A top-level value proof can return a literal tuple of inputs.
            # A nested helper can instead expose it to a mutating caller.
            if (entry and code is fn.__code__ and not code.co_argcount and type(value) is tuple
                    and pos + 2 == len(ops) and ops[-1].opname == "RETURN_VALUE"):
                continue
            try:
                _selection(value, ops, pos + 1)
            except NoCensus as exc:
                raise NoCensus(f"{code.co_qualname}.{op.argval}: {exc}") from exc


def partial(value: functools.partial[Any]) -> None:
    if _mutable(value.args) or any(_mutable(item) for item in value.keywords.values()):
        raise NoCensus("a partial decoder callback passes on mutable state")


def table_use(fn: types.FunctionType, read: tuple[Any, ...], value: Any) -> None:
    """Global mutable tables may only supply statically selected immutable entries."""
    if not _mutable(value):
        return
    matched = False
    for code in _nested(fn.__code__):
        ops = list(dis.get_instructions(code))
        for pos, op in enumerate(ops):
            if op.opname != "LOAD_GLOBAL" or op.argval != read[0]:
                continue
            start = pos + 1
            for name in read[1:]:
                next_op = ops[start]
                if next_op.opname not in ("LOAD_ATTR", "LOAD_METHOD") or next_op.argval != name:
                    break
                start += 1
            else:
                matched = True
                _selection(value, ops, start)
    if not matched:
        raise NoCensus("the decoder reads mutable state through an unverified table lookup")


def unresolved_module(namespace: dict[str, Any], read: tuple[Any, ...]) -> None:
    """A local alias to the whole memory module can hide the consumer from global_reads."""
    if read[0] == "<import>" and (read[2] in ("comfy.system_memory", "comfy.model_management")
                                  or read[-1] in ("system_memory", "model_management")):
        raise NoCensus("the decoder imports an unverified memory helper")
    value = namespace.get(read[0])
    if type(value) is types.ModuleType and vars(value).get("__name__") in (
        "comfy.system_memory", "comfy.model_management",
    ):
        raise NoCensus("the decoder has an indirect memory helper reference")
