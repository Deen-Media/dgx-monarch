"""Live stock declarations used by a Worker decode unit.

The caller also has to verify the instance graph, placement, numerical
environment and selected attention function. This check covers definitions
and imported aliases only. It never runs a decoder or constructs a layer.
"""
from __future__ import annotations

import contextvars
import dis
import functools
import sys
from collections import deque
from types import BuiltinFunctionType, BuiltinMethodType, FunctionType, MethodType, MethodWrapperType, ModuleType
from typing import Any

from .vae_decode_code import NoCensus, qualified
from .vae_decode_declarations import WAN, is_inplace_attr
from .vae_decode_graph import Graph
from .vae_decode_loader import check_links, check_patcher, check_transfers, dynamic_loader
from .vae_decode_placement import reviewed_placement_consumer
from .vae_decode_reads import _same_constant, reviewed_use
from .vae_decode_taint import MUT_TORCH_KWS, MUT_TORCH_NAMES

_WAN = "comfy.ldm.wan.vae"
_DIFFUSION = "comfy.ldm.modules.diffusionmodules.model"


def _module(name: str) -> ModuleType:
    """Resolve an already imported module and require the same live parent binding."""
    module = sys.modules.get(name)
    if (type(module) is not ModuleType or type(vars(module).get("__name__")) is not str
            or vars(module)["__name__"] != name):
        raise NoCensus(f"the decoder has no verified module for {name}")
    parent, _, child = name.rpartition(".")
    if parent and vars(_module(parent)).get(child) is not module:
        raise NoCensus(f"the decoder has conflicting module bindings for {name}")
    return module


def _definition(module: str, role: str) -> FunctionType:
    namespace = vars(_module(module))
    *owners, name = role.split(".")
    path = module
    for owner in owners:
        path += "." + owner
        cls = namespace.get(owner)
        if type(cls) is not type or qualified(cls) != path:
            raise NoCensus(f"the decoder has an unreviewed owner for {module}.{role}")
        namespace = vars(type)["__dict__"].__get__(cls)
    fn = namespace.get(name)
    if (type(fn) is not FunctionType or fn.__code__.co_qualname != role
            or fn.__kwdefaults__ is not None or not reviewed_use(fn, module)):
        raise NoCensus(f"the decoder has an unreviewed definition for {module}.{role}")
    return fn


def _wan_defaults(role: str, values: tuple[Any, ...] | None) -> bool:
    # WanVAE.decode allocates a new index and feature map for its own call.
    # The block defaults are unused whenever a feature map is supplied.
    if role == "CausalConv3d.forward":
        return type(values) is tuple and len(values) == 3 and all(v is None for v in values)
    if role not in ("Decoder3d.forward", "AttentionBlock.forward", "Resample.forward", "ResidualBlock.forward"):
        return values is None
    if type(values) is not tuple or len(values) != (2 if role == "Decoder3d.forward" else 3):
        return False
    index = values[1]
    return (values[0] is None and type(index) is list and len(index) == 1 and type(index[0]) is int
            and index[0] == 0 and (len(values) == 2 or values[2] is False))


def review_wan_declarations() -> None:
    """Check Wan 2.1's own decode chain and imported concatenation helper on each use."""
    namespace = vars(_module(_WAN))
    diffusion = vars(_module(_DIFFUSION))
    if (type(namespace.get("CACHE_T")) is not int or namespace["CACHE_T"] != 2
            or any(key in namespace for key in ("super", "max", "list", "isinstance", "len", "range"))
            or "len" in diffusion):
        raise NoCensus("the decoder uses unreviewed Wan globals")
    for role in WAN:
        fn = _definition(_WAN, role)
        if not _wan_defaults(role, fn.__defaults__):
            raise NoCensus(f"the decoder has unreviewed defaults for {_WAN}.{role}")
    helper = _definition(_DIFFUSION, "torch_cat_if_needed")
    if namespace.get("torch_cat_if_needed") is not helper or helper.__defaults__ is not None:
        raise NoCensus(f"the decoder has an unreviewed global {_WAN}.torch_cat_if_needed")
    # No import or dynamic attribute lookup. The dependency versions and
    # direct Python function definitions are compared separately.
    torch = _module("torch")
    rearrange = vars(_module("einops.einops")).get("rearrange")
    if (namespace.get("torch") is not torch or diffusion.get("torch") is not torch
            or namespace.get("F") is not _module("torch.nn.functional")
            or type(rearrange) is not FunctionType or namespace.get("rearrange") is not rearrange
            or vars(_module("einops")).get("rearrange") is not rearrange):
        raise NoCensus("the decoder uses an unreviewed Wan helper alias")


def _checked(module: str, name: str, *defaults: Any) -> FunctionType:
    fn = _definition(module, name)
    if not _same_constant(fn.__defaults__, defaults or None):
        raise NoCensus(f"the decoder uses unreviewed defaults for {module}.{name}")
    return fn


def review_cast_declarations() -> None:
    """Verify the synchronous cast operations. Placement must separately exclude offload."""
    ops = vars(_module("comfy.ops"))
    management = vars(_module("comfy.model_management"))
    args = vars(_module("comfy.cli_args")).get("args")
    quantized = vars(_module("comfy.quant_ops")).get("QuantizedTensor")
    if (args is None or ops.get("args") is not args or management.get("args") is not args
            or quantized is None or ops.get("QuantizedTensor") is not quantized
            or ops.get("comfy") is not _module("comfy") or ops.get("torch") is not _module("torch")
            or management.get("torch") is not _module("torch")
            or vars(_module("comfy.sd")).get("model_management") is not _module("comfy.model_management")
            or type(ops.get("NVIDIA_MEMORY_CONV_BUG_WORKAROUND")) is not bool
            or any(key in ops or key in management for key in (
                "super", "len", "isinstance", "getattr", "hasattr", "delattr"))):
        raise NoCensus("the decoder uses an unreviewed cast binding")

    # Even when the layer's cast flag is false, autopad selects the cast
    # context. Both branches ultimately call the layer's _conv_forward.
    for role in ("run_every_op", "disable_weight_init.Conv2d.forward",
                 "disable_weight_init.Conv2d.forward_comfy_cast_weights", "disable_weight_init.Conv3d.forward",
                 "CastBiasWeightContext.__init__", "CastBiasWeightContext.__enter__", "CastBiasWeightContext.__exit__"):
        _checked("comfy.ops", role)
    _checked("comfy.ops", "disable_weight_init.Conv3d.forward_comfy_cast_weights", None)
    _checked("comfy.ops", "disable_weight_init.Conv3d._conv_forward", None)
    _checked("comfy.ops", "cast_bias_weight", None, None, None, None, False, None, False)
    _review_release(ops, management)
    for role in ("sync_stream", "device_supports_non_blocking", "is_intel_xpu", "is_device_mps",
                 "is_device_type", "throw_exception_if_processing_interrupted", "intermediate_dtype"):
        _checked("comfy.model_management", role)
    _checked("comfy.model_management", "cast_to", None, None, False, False, None, None)
    _checked("comfy.sd", "VAE.vae_output_dtype")


def _review_release(ops: dict[str, Any], management: dict[str, Any]) -> None:
    """Bind the inline or delegated release without using any of the bindings.

    For synchronous resident tensors the stream is None and the second
    tuple item is a tensor. Both definitions return before unpin or wait.
    The caller must prove those conditions independently for every layer.
    """
    release = _checked("comfy.ops", "uncast_bias_weight")
    if "uncast_weights" in release.__code__.co_names:
        _checked("comfy.model_management", "uncast_weights")
        pending = management.get("PENDING_VBAR_CASTS")
        if type(pending) is not dict or pending:
            raise NoCensus("the decoder has unverified pending VBAR transfers")
    elif "PENDING_VBAR_CASTS" in management or "uncast_weights" in management:
        raise NoCensus("the inline decoder release has conflicting offload state")
    aimdo = _module("comfy_aimdo")
    if ops.get("comfy_aimdo") is not aimdo or management.get("comfy_aimdo") is not aimdo:
        raise NoCensus("the decoder has an unreviewed VBAR binding")
    _checked("comfy_aimdo.model_vbar", "vbar_unpin")
    for role in ("current_stream", "get_offload_stream", "is_device_cpu", "is_device_cuda",
                 "is_device_xpu", "is_device_npu"):
        _checked("comfy.model_management", role)


_MULTIDIM_DECODE_OWNERS = {
    "comfy.ldm.wan.vae.WanVAE": "comfy.ldm.wan.vae.WanVAE",
    "comfy.ldm.wan.vae2_2.WanVAE": "comfy.ldm.wan.vae2_2.WanVAE",
    "comfy.ldm.lightricks.vae.causal_video_autoencoder.VideoVAE": "comfy.ldm.lightricks.vae.causal_video_autoencoder.VideoVAE",
    "comfy.ldm.lightricks.vae.na_diffusion_decoder.CausalDiffusionVAE": "comfy.ldm.lightricks.vae.na_diffusion_decoder.CausalDiffusionVAE",
    "comfy.ldm.models.autoencoder.AutoencoderKL": "comfy.ldm.models.autoencoder.AutoencodingEngineLegacy",
    "comfy.ldm.models.autoencoder.AutoencodingEngine": "comfy.ldm.models.autoencoder.AutoencodingEngine",
}
_MULTIDIM_CLASSES = frozenset(_MULTIDIM_DECODE_OWNERS)
_H3_CLASS = "comfy.ldm.minimax.vae.MiniMaxH3VideoVAE"
_HUNYUAN15_DECODER = "comfy.ldm.hunyuan_video.vae_refiner.Decoder"


def _stock_class(obj: Any, allowed: frozenset[str], label: str) -> str:
    cls = type(obj)
    name = qualified(cls)
    if name not in allowed:
        raise NoCensus(f"the {label} uses an unreviewed class {name}")
    mod_name, _, attr = name.rpartition(".")
    if vars(_module(mod_name)).get(attr) is not cls:
        raise NoCensus(f"the {label} uses an unreviewed binding for {name}")
    return name


def _stock_vae(vae: Any, label: str) -> tuple[type, Any]:
    owner = vars(_module("comfy.sd")).get("VAE")
    if type(owner) is not type or type(vae) is not owner:
        raise NoCensus(f"the {label} VAE is unreviewed")
    fsm = vars(vae).get("first_stage_model")
    if fsm is None:
        raise NoCensus(f"the {label} VAE has an unreviewed missing decoder model")
    return owner, fsm


def _resolve_decode(cls: type, expected_owner: str, label: str) -> FunctionType:
    for owner in vars(type)["__mro__"].__get__(cls):
        members = vars(type)["__dict__"].__get__(owner)
        if "decode" not in members:
            continue
        owner_name = qualified(owner)
        if owner_name != expected_owner:
            raise NoCensus(f"the {label} decoder uses an unreviewed decode owner {owner_name}")
        mod_name, _, attr = owner_name.rpartition(".")
        mod = vars(_module(mod_name))
        if mod.get(attr) is not owner:
            raise NoCensus(f"the {label} decoder uses an unreviewed binding for {owner_name}")
        fn = members["decode"]
        if (type(fn) is not FunctionType or fn.__globals__ is not mod
                or fn.__module__ != mod_name or fn.__code__.co_qualname != f"{attr}.decode"
                or "__wrapped__" in vars(fn) or not reviewed_placement_consumer(fn)):
            raise NoCensus(f"the {label} decoder uses an unreviewed decode method")
        return fn
    raise NoCensus(f"the {label} decoder uses an unreviewed missing decode method")


def _active_route_for(vae: Any) -> tuple[Any, dict[str, Any], type] | None:
    route = sys.modules.get(f"{__package__}.vae_decode_route")
    if type(route) is not ModuleType:
        return None
    ns = vars(route)
    active_var = ns.get("_ACTIVE")
    route_cls = ns.get("_Route")
    if type(active_var) is not contextvars.ContextVar or type(route_cls) is not type:
        return None
    active = active_var.get()
    if type(active) is not route_cls or vars(active).get("vae") is not vae:
        return None
    return active, ns, route_cls


def _own_h3_shadow(hook: Any, vae: Any, fsm: Any) -> bool:
    found = _active_route_for(vae)
    if found is None:
        return False
    active, ns, route_cls = found
    split_fn = vars(route_cls).get("split_h3")
    if type(split_fn) is not FunctionType or split_fn.__globals__ is not ns:
        return False
    if vars(active).get("_h3_hook") is not hook or type(hook) is not functools.partial:
        return False
    fn = hook.func
    return (type(fn) is MethodType and fn.__self__ is active and fn.__func__ is split_fn
            and type(hook.args) is tuple and len(hook.args) == 1 and hook.args[0] is fsm
            and type(hook.keywords) is dict and not hook.keywords)


def _revalidate_live_evidence(vae: Any, active: Any, kind: str, fsm: Any) -> None:
    from .vae_decode_census import census, digest
    from .vae_decode_env import require_unchanged

    expected_census = vars(active).get("census")
    expected_env = vars(active).get("env")
    if type(expected_census) is not dict or type(expected_env) is not dict:
        raise NoCensus("the driver decoder evidence is unreadable")
    h3_hook = vars(active).get("_h3_hook") if kind == "h3_chunk" else None
    if h3_hook is not None and not _own_h3_shadow(h3_hook, vae, fsm):
        raise NoCensus("the driver MiniMax H3 shadow is unreviewed")
    live_census = census(vae, ignore_h3_shadow=h3_hook)
    if digest(live_census) != digest(expected_census) or live_census != expected_census:
        raise NoCensus("the driver decoder code or settings changed before dispatch")
    require_unchanged(vae, expected_env)


def _review_transfers(vae: Any, fsm: Any, *, lazy: bool) -> None:
    """``lazy`` accepts ComfyUI's dynamic loader, whose weights the driver's digest reads as the layers get them."""
    patcher = check_links(vae, fsm)
    loader = dynamic_loader(patcher) if lazy else None
    check_patcher(patcher, loader)
    for _, node in Graph(fsm).nodes:
        check_transfers(node, loader)


def _h3_defaults(attr: str, values: tuple[Any, ...] | None) -> bool:
    if attr == "decode_temporal":
        return type(values) is tuple and len(values) == 1 and values[0] is None
    if attr == "_adaptive_decode":
        return (type(values) is tuple and len(values) == 1
                and type(values[0]) is slice and values[0] == slice(None))
    return values is None


def _review_decoder(fsm: Any, kind: Any, label: str, vae: Any = None) -> None:
    if kind == "multidim":
        name = _stock_class(fsm, _MULTIDIM_CLASSES, label)
        if name == "comfy.ldm.wan.vae.WanVAE":
            review_wan_declarations()
            review_cast_declarations()
        elif name == "comfy.ldm.models.autoencoder.AutoencodingEngine":
            _stock_class(getattr(fsm, "decoder", None), frozenset({_HUNYUAN15_DECODER}), label)
        if "decode" in vars(fsm):
            raise NoCensus(f"the {label} decoder uses an unreviewed decode method")
        _resolve_decode(type(fsm), _MULTIDIM_DECODE_OWNERS[name], label)
        return
    if kind == "h3_chunk":
        _stock_class(fsm, frozenset({_H3_CLASS}), label)
        own = vars(fsm)
        for attr in ("decode_temporal", "_adaptive_decode", "_decode_pixels"):
            fn = _definition("comfy.ldm.minimax.vae", f"MiniMaxH3VideoVAE.{attr}")
            if ("__wrapped__" in vars(fn) or not _h3_defaults(attr, fn.__defaults__) or (attr in own and not (
                    label == "driver" and attr == "decode_temporal" and _own_h3_shadow(own[attr], vae, fsm)))):
                raise NoCensus(f"the {label} MiniMax H3 decoder uses an unreviewed {attr}")
        for attr in ("tiled_decode", "_decode_tile_row", "blend", "_finalize_pixels"):  # the rest that gets the latent or pixels
            if attr in own or not reviewed_placement_consumer(vars(type(fsm)).get(attr)):
                raise NoCensus(f"the {label} MiniMax H3 decoder uses an unreviewed {attr}")
        return
    raise NoCensus(f"the {label} decode kind {kind!r} is unreviewed")


def _tiled_binding() -> Any:
    route = sys.modules.get(f"{__package__}.vae_decode_route")
    tiled = sys.modules.get(f"{__package__}.vae_decode_tiled")
    if type(route) is not ModuleType or type(tiled) is not ModuleType:
        raise NoCensus("the driver tiled binding is unreviewed")
    cls = vars(tiled).get("TiledBinding")
    binding = vars(route).get("_TILED_BINDING")
    if type(cls) is not type or type(binding) is not cls:
        raise NoCensus("the driver tiled binding is unreviewed")
    return binding


def review_driver(vae: Any, kind: str, original: Any, function: Any, *, route: Any = None) -> None:
    """Require a reviewed stock driver VAE, loop and per-unit operation before dispatching."""
    try:
        _, fsm = _stock_vae(vae, "driver")
        _review_decoder(fsm, kind, "driver", vae=vae)
        _review_transfers(vae, fsm, lazy=True)
        if kind == "multidim":
            binding = _tiled_binding()
            if original is not binding.utility:
                raise NoCensus("the driver tiled loop is unreviewed")
            binding.check(vae, function)
        else:
            if (original is not vars(type(fsm)).get("decode_temporal")
                    or function is not vars(type(fsm)).get("_adaptive_decode")):
                raise NoCensus("the driver MiniMax H3 hooks are unreviewed")
        found = _active_route_for(vae)
        if route is not None:
            if found is None or found[0] is not route:
                raise NoCensus("the driver decode route is unreviewed")
            _revalidate_live_evidence(vae, route, kind, fsm)
        elif found is not None:
            _revalidate_live_evidence(vae, found[0], kind, fsm)
    except NoCensus as exc:
        if "unreviewed" in str(exc):
            raise
        raise NoCensus(f"unreviewed driver decode: {exc}") from exc
    except Exception as exc:
        raise NoCensus(f"unreviewed driver decode: {exc}") from exc


def review_worker(worker: Any, vae: Any, spec: Any) -> None:
    """Require a reviewed stock Worker VAE before decoding a unit."""
    try:
        _, fsm = _stock_vae(vae, "worker")
        _review_decoder(fsm, getattr(spec, "kind", None), "worker")
        _review_transfers(vae, fsm, lazy=False)
    except NoCensus as exc:
        if "unreviewed" in str(exc):
            raise
        raise NoCensus(f"unreviewed worker decode: {exc}") from exc


def step_stack_op(nm: str, op: dis.Instruction, stk: list[Any], empty: Any) -> None:
    """Apply a non-branching stack manipulation or fallback stack effect to ``stk``."""
    if nm == "COPY":
        pos_c = int(op.arg or 1)
        stk.append(stk[-pos_c] if len(stk) >= pos_c else empty)
    elif nm == "SWAP":
        pos_s = int(op.arg or 2)
        if len(stk) >= pos_s >= 2:
            stk[-1], stk[-pos_s] = stk[-pos_s], stk[-1]
    elif nm in ("BUILD_TUPLE", "BUILD_LIST", "BUILD_SET", "BUILD_MAP", "BUILD_CONST_KEY_MAP"):
        n_pop = int(op.arg or 0) * (2 if nm == "BUILD_MAP" else 1) + (1 if nm == "BUILD_CONST_KEY_MAP" else 0)
        items = [(stk.pop() if stk else empty)[0] for _ in range(n_pop)]
        has_t = any(items)
        stk.append((has_t, None, None, None, None, has_t))
    elif nm in ("LIST_EXTEND", "SET_UPDATE", "DICT_UPDATE", "DICT_MERGE", "LIST_APPEND", "SET_ADD", "MAP_ADD"):
        vals = [(stk.pop() if stk else empty)[0] for _ in range(2 if nm == "MAP_ADD" else 1)]
        pos_u = int(op.arg or 1)
        if any(vals) and len(stk) >= pos_u:
            stk[-pos_u] = (True, None, None, None, None, True)
    elif nm == "UNPACK_SEQUENCE":
        src = stk.pop() if stk else empty
        stk.extend([(src[0], None, None, None, None, src[5])] * int(op.arg or 0))
    elif nm == "UNPACK_EX":
        src = stk.pop() if stk else empty
        arg = int(op.arg or 0)
        item = (src[0], None, None, None, None, src[5])
        star = (src[0], None, None, None, None, src[0])
        stk.extend([item] * (arg >> 8) + [star] + [item] * (arg & 0xFF))
    elif nm in ("GET_ITER", "GET_YIELD_FROM_ITER"):
        src = stk.pop() if stk else empty
        stk.append((src[0], None, None, None, None, src[5]))
    elif nm in ("TO_BOOL", "UNARY_NOT"):
        if stk:
            stk.pop()
        stk.append(empty)
    elif nm == "POP_TOP":
        if stk:
            stk.pop()
    else:
        try:
            eff = dis.stack_effect(op.opcode, op.arg) if op.opcode else 0
        except ValueError:
            eff = 0
        if eff < 0:
            del stk[max(0, len(stk) + eff):]
        elif eff > 0:
            stk.extend([empty] * eff)


def buffer_index(held: dict[int, tuple[int, Any]], obj: Any) -> int:
    # Keep strong references until all aliases have been assigned. Never
    # send an address, or use it to infer the contents of a tensor.
    return held.setdefault(id(obj), (len(held), obj))[0]


def buffer_fits(shape: tuple[int, ...], stride: tuple[int, ...], offset: int, width: int, size: int) -> bool:
    """Check the last reachable byte with unbounded integer arithmetic before a copy."""
    return (not all(shape)) or (offset + sum((n - 1) * step for n, step in zip(shape, stride, strict=True)) + 1) * width <= size


_STORE_METHOD_IDS = frozenset(id(x) for x in (
    list.append, list.extend, list.insert, set.add, set.update, set.symmetric_difference_update,
    dict.update, dict.setdefault, deque.append, deque.appendleft, deque.extend, deque.extendleft, deque.insert,
))
_STORE_METHOD_NAMES = frozenset({
    "add", "append", "appendleft", "extend", "extendleft", "insert", "update", "setdefault",
    "symmetric_difference_update", "heappush", "heappushpop", "heapreplace", "insort", "insort_left", "insort_right",
    "__iadd__", "__ior__",
})


def is_store_callable(val: Any) -> bool:
    """True for container store descriptors, stdlib container inserters, or wrapped/bound aliases."""
    v = val
    for _ in range(8):
        if type(v) is staticmethod or type(v) is classmethod:
            v = v.__func__
        elif type(v) is functools.partial:
            v = v.func
        elif type(v) is MethodType:
            v = v.__func__
        elif type(v) is MethodWrapperType and v.__name__ == "__call__":
            v = v.__self__
        else:
            break
    if id(v) in _STORE_METHOD_IDS:
        return True
    return (v.__name__ in _STORE_METHOD_NAMES if type(v) is BuiltinMethodType
            else type(v) is BuiltinFunctionType and v.__module__ in ("_heapq", "heapq", "_bisect", "bisect") and v.__name__ in _STORE_METHOD_NAMES)


def callable_slot_name(val: Any) -> str | None:
    """Return the callable name for a captured function, bound method, or class without invoking descriptors."""
    if type(val) is FunctionType:
        return val.__code__.co_name
    if type(val) is MethodType and type(val.__func__) is FunctionType:
        return val.__func__.__code__.co_name
    return vars(type)["__name__"].__get__(val) if issubclass(type(val), type) else None


def code_has_tensor_write(code: Any, ops: list[dis.Instruction]) -> bool:
    """True when bytecode can perform an in-place tensor/container write."""
    for op in ops:
        if ((op.opname in ("LOAD_ATTR", "LOAD_METHOD", "LOAD_SUPER_ATTR") and (is_inplace_attr(op.argval) or op.argval in MUT_TORCH_NAMES))
                or (op.opname in ("LOAD_GLOBAL", "LOAD_NAME", "LOAD_FROM_DICT_OR_GLOBALS") and op.argval in MUT_TORCH_NAMES)):
            return True
        if (op.opname in ("STORE_SUBSCR", "DELETE_SUBSCR", "STORE_SLICE", "DELETE_SLICE")
                or op.opname.startswith("INPLACE_") or (op.opname == "BINARY_OP" and str(op.argrepr).endswith("="))):
            return True
    return any((type(c) is tuple and any(type(x) is str and x in MUT_TORCH_KWS for x in c))
               or (type(c) is str and (is_inplace_attr(c) or c in MUT_TORCH_NAMES)) for c in code.co_consts)


def eval_attr_load(
    av: Any, rec_slot: Any, push_self: bool, vrefs: frozenset[int] | None, has_mut: bool,
    sources: frozenset[str], container_sources: frozenset[str], native_mut_attrs: frozenset[str],
    bound_methods: frozenset[str], inst_methods: frozenset[str], taint_ops: Any,
) -> tuple[bool, str, bool]:
    """Classify a LOAD_ATTR / LOAD_METHOD result into ``(val_t, ckind, val_c)``."""
    rec_t, rec_c = rec_slot[0], rec_slot[5]
    if av in sources:
        return True, "pure" if av in taint_ops.accessors else "other", av in container_sources
    if has_mut or av in native_mut_attrs or rec_slot[1] == "inplace":
        return rec_t, "inplace", rec_c
    if rec_t:
        val_t = av not in taint_ops.meta
        return val_t, "pure" if av in (taint_ops.meta | taint_ops.pure_methods) else "other", rec_c and val_t
    if av in taint_ops.rhs_safe and rec_slot[1] in (None, "self"):
        return False, "bound_rhs", False
    if is_inplace_attr(av) and av not in taint_ops.partial_inplace:
        return False, "inplace", False
    if push_self and rec_slot[1] == "self" and av in bound_methods:
        return False, "self_bound", False
    if push_self and rec_slot[1] in (None, "self") and av in inst_methods:
        return False, "inst_bound", False
    return False, "other", False
