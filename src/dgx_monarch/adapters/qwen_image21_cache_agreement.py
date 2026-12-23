"""One state of ComfyUI's Qwen Image 2.1 prefix cache on every rank of a model call.

A prefix fill calls each block twice and a reuse once. Ranks that share
exchanges inside the forward (attention rows, an NVFP4 activation scale,
sharded weights) therefore have to fill, reuse or go without the cache
together, or they wait for exchanges that never meet. A rank whose forward
raises alone leaves its peers in the next exchange the same way.

ComfyUI has two such caches. The writable one comes in as ``prefix_cache``, for
the cache device auto under dynamic VRAM, and ``agree_on_writable_cache``
settles it before the forward. The older one is picked inside the forward by
``select_prefix_cache``: for the devices cpu and gpu, and for auto under a
static patcher (``comfy_managed`` off). The adapter binds ``select_alike`` in
its place on every Worker.

The older cache keeps one slot for each prompt it met, admits a slot by the
memory of its own box, and cannot find a slot again once another stands before
it: ComfyUI on one GPU then stops the render with a torch error. A prompt
scheduled over timestep ranges meets that at the change itself where ComfyUI
looks up, after the changed prompt and in the same step, another one it already
holds, and one step later otherwise.
"""
from __future__ import annotations

import contextlib
from collections.abc import Callable, Iterator, Mapping
from contextvars import ContextVar
from typing import Any, NoReturn

import torch

from ..error_utils import is_device_memory_shortage
from ..refusal import RefusalClass, refusal, untagged
from .base import UnsupportedModelError, cfg_world
from .qwen_image21_prefix import _patcher_is_dynamic

PREFIX_CACHE_STOP = refusal(
    RefusalClass.PHYSICS,
    "qwen_image21: ComfyUI's Qwen Image 2.1 prefix cache cannot find a prompt again once it "
    "holds an earlier one, as with a prompt scheduled over timestep ranges, and this render "
    "reached that step. ComfyUI on one GPU stops there too. Use one prompt for the whole "
    "render, or set the Qwen Image 2.1 Cache (DGX Monarch) node's device to 'off'.",
    troubleshooting=134,
)

# What one rank's selection found, lowest first: the ranks take the lowest of theirs.
# A rank without room comes before a stopped one, since without a cache no rank needs
# the slot that was not found. As two bits they are (has a cache, is filled).
NO_CACHE, STOPPED, UNFILLED, FILLED = range(4)

# The prefix key of the whole call ComfyUI made, while a cfg rank runs its part of it.
_whole_call_key: ContextVar[torch.Tensor | None] = ContextVar("dgxm_qwen21_call_key", default=None)


def older_cache_is_on(model: Any, transformer_options: Any) -> bool:
    """Whether the forward picks its cache in ``select_prefix_cache``: read from the
    policy and the patcher class, which every rank shares."""
    policy = (transformer_options.get("qwen_image21_cache")
              if isinstance(transformer_options, Mapping) else None)
    device = policy.get("device") if isinstance(policy, Mapping) else None
    return device in ("cpu", "gpu") or (device == "auto" and not _patcher_is_dynamic(model))


@contextlib.contextmanager
def whole_call(executor: Any, arguments: Mapping[str, Any],
               transformer_options: Any) -> Iterator[None]:
    """Key the older cache by the whole batched call while a cfg rank runs its part.

    ComfyUI on one GPU keeps one slot for the batch, so a change on either side
    fills a new one. With its own rows alone a rank would reuse, or fail to find,
    a slot where its peer fills, and its slot could hold the activation scale of
    another pair. ``arguments`` are the call's, before they are cut.
    """
    if not older_cache_is_on(getattr(executor, "class_obj", None), transformer_options):
        yield
        return
    token = _whole_call_key.set(_prefix_key(arguments))
    try:
        yield
    finally:
        _whole_call_key.reset(token)


def _prefix_key(arguments: Mapping[str, Any]) -> torch.Tensor:
    from comfy.ldm.qwen_image21.model import prefix_cache_key

    return prefix_cache_key(arguments["x"], arguments["context"],
                            list(arguments.get("ref_latents") or []),
                            list(arguments.get("image_slots") or []))


def select_alike(model: Any, key: torch.Tensor, cache_bytes: int, device: torch.device,
                 options: Mapping[str, Any]) -> tuple[Any, bool]:
    """Stock's ``select_prefix_cache``, with one answer for the ranks of the call.

    One rank without room: all go without. One slot unfilled: all fill, which
    replaces the entries of a filled one. One rank that stock's bookkeeping
    stops: all stop here. The sharded forward settles the sequence-parallel
    ranks after it (``agree_prefix_cache``).
    """
    stock = type(model).select_prefix_cache
    if options.get("device") == "off":
        return stock(model, key, cache_bytes, device, options)
    whole = _whole_call_key.get()
    if whole is not None:
        key = torch.cat((key.flatten(), whole.flatten())).unsqueeze(0)
    cache, state, cause = None, NO_CACHE, None
    try:
        cache, filled = stock(model, key, cache_bytes, device, options)
        if cache is not None:
            state = FILLED if filled else UNFILLED
    except RuntimeError as exc:
        # Only a cache of two slots or more loses one; anything else is another fault.
        if is_device_memory_shortage(exc) or len(getattr(model.prefix_cache, "slots", ())) < 2:
            raise
        state, cause = STOPPED, exc
    state = _lowest(state, model, device)
    if state == STOPPED:
        stop(cause)
    return (None, False) if state == NO_CACHE else (cache, state == FILLED)


def _lowest(state: int, model: Any, device: torch.device) -> int:
    """The lowest state over the ranks that share this model call.

    Under fsdp that is the world: every rank gathers each block's weights in
    every call, data-parallel ranks too. Otherwise it is the cfg group, where
    the call is one ComfyUI batched. A cfg rank that runs its own conditioning
    shares nothing inside the call, and the ranks can make different numbers of
    calls (``run_own_calls``).
    """
    from .cfg_dispatch import dispatch_in_progress
    from .cfg_parallel import _all_gather_cfg

    states = torch.tensor([state], device=device)
    if _weights_are_sharded(model):
        import torch.distributed as dist

        dist.all_reduce(states, op=dist.ReduceOp.MIN)
    elif cfg_world() > 1 and not dispatch_in_progress():
        states = _all_gather_cfg(states)
    return int(states.min())


def _weights_are_sharded(model: Any) -> bool:
    from torch.distributed.fsdp import FSDPModule

    return isinstance(model, FSDPModule)


def _dp_world() -> int:
    from xfuser.core.distributed import get_data_parallel_world_size

    return get_data_parallel_world_size()


def stop(cause: BaseException | None = None) -> NoReturn:
    """Raise the refusal, or its words alone beside data parallelism.

    A class tells the driver that every rank is done with the render. Another
    data-parallel group can still be sampling, because it had no room for the
    cache, so there the driver has to treat the stop as any other error.
    """
    if _dp_world() > 1:
        raise RuntimeError(untagged(PREFIX_CACHE_STOP)) from cause
    raise UnsupportedModelError(PREFIX_CACHE_STOP) from cause


def is_stop(exc: BaseException) -> bool:
    """Whether ``exc`` is what ``stop`` raised, on this rank or inside a call of its own."""
    return untagged(PREFIX_CACHE_STOP) in str(exc)


def run_own_calls(run: Callable[[], Any], arguments: Mapping[str, Any], sharded_weights: bool) -> Any:
    """Run a cfg rank's own conditionings, and stop with the cfg peers when one is stopped.

    On the per-condition dispatch the next exchange over the cfg group is the
    gather of the predictions, and a stopped rank would leave its peer there.
    One flag a rank goes ahead of it, only where the older cache is on. Under
    fsdp the ranks already agree inside each call. ``arguments`` are those of
    ComfyUI's ``calc_cond_batch``.
    """
    model = getattr(arguments["model"], "diffusion_model", None)
    options = (arguments.get("model_options") or {}).get("transformer_options")
    if sharded_weights or not older_cache_is_on(model, options):
        return run()
    from .cfg_parallel import _all_gather_cfg

    local, stopped = None, None
    try:
        local = run()
    except RuntimeError as exc:
        if not is_stop(exc):
            raise
        stopped = exc
    stops = _all_gather_cfg(torch.tensor([stopped is not None], device=arguments["x_in"].device))
    if bool(stops.any()):
        stop(stopped)
    return local


def writable_cache_sets_the_reductions(model: Any, transformer_options: Any) -> bool:
    """Whether a rank's writable prefix cache can decide how many all-reduces its
    forward runs: the cache device is auto, the only one ComfyUI admits that
    cache for, and Linears of the model share an activation scale over the cfg
    ranks (NVFP4 without a static input scale, quant_activation_scale.py)."""
    from .quant_activation_scale import coverage_of

    policy = (transformer_options or {}).get("qwen_image21_cache") or {}
    coverage = coverage_of(model)
    return (policy.get("device", "auto") == "auto" and coverage is not None
            and coverage.wrapped > 0 and "cfg" in coverage.reducers)


def agree_on_writable_cache(arguments: dict, world: int) -> None:
    """Have every cfg rank reuse, fill or go without its writable prefix cache alike.

    Ranks that differ would issue different numbers of all-reduces and wait
    until the stall budget. They differ when one box admits no cache (ComfyUI
    checks local memory), and when one side of a scheduled prompt changes, since
    a rank reads its own slots alone. ComfyUI on one GPU refills every slot of a
    call when one is unfilled and recomputes the prefix when it holds no cache;
    the ranks do the same, for one small all-gather a call.
    """
    from .cfg_parallel import _all_gather_cfg

    x = arguments["x"]
    slots = (arguments.get("prefix_cache") or {}).get(x.device) or []
    filled = False
    if slots:
        rows = _prefix_key(arguments).split([slot.cache_shape[0] for slot in slots])
        filled = all(slot.key is not None and torch.equal(slot.key, own)
                     for slot, own in zip(slots, rows, strict=True))
    states = _all_gather_cfg(torch.tensor([bool(slots), filled], device=x.device))
    every_held, every_filled = states.reshape(world, 2).all(dim=0).tolist()
    if not every_held:
        arguments["prefix_cache"] = None
    elif not every_filled:
        for slot in slots:
            slot.key = None
