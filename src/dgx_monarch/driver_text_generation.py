"""Text generation in the driver works where ComfyUI builds no queue for the text model's cache.

From 0.48.0 on, ComfyUI keeps the key and value cache of a text model that
writes (Generate Text with Qwen3.5, for one) in weights that it can move out
of GPU memory and back. Such a weight may be opened only after ComfyUI has
made it ready: ``comfy.ops.WritableWeight.access`` otherwise raises
"Writable weights require prefetch". ComfyUI makes it ready in the queue that
loads the next layer ahead of time. With ``--disable-async-offload``, which
this project's launcher passes (docs/STUDIO.md), and with ``--deterministic``
it builds no such queue (``comfy.model_prefetch.make_prefetch_queue``), so the
first layer raised and no text was written.

Here ``comfy.text_encoders.llama.FixedKV.cast``, which opens one layer's
cache, first makes the cache's weights ready with ComfyUI's own
``pin_modules`` and releases them with ``cleanup_prefetched_modules`` when the
layer is done. ComfyUI does the same for the cache of Qwen-Image 2.1
(``PrefixCache.layer`` in ``comfy/ldm/qwen_image21/model.py``). Without a
stream for asynchronous copies, both make their copies in step.

It acts on a weight only where ComfyUI would raise: one that ComfyUI moves,
and that no queue has made ready. Every other call goes to ComfyUI's method as it came,
so a queue that works today is not touched, and neither are the text model's
own layers. A ComfyUI before 0.48.0 has no such cache and nothing is wrapped.

An error of ComfyUI (out of memory, a cancelled prompt) is passed on, and the
weights are released first. There is no switch: without the correction these
calls can only fail.
"""
from __future__ import annotations

import contextlib
import functools
import sys
from collections.abc import Callable, Iterator
from typing import Any

from .log import get_logger

log = get_logger(__name__)

# What ``install_driver`` returns.
INSTALLED = "installed"
NOT_NEEDED = "not_needed"
NO_COMFY = "no_comfy"
UNKNOWN = "unknown"

_KEY = "_dgxm_text_generation"


def _not_ready(cache: Any) -> list[Any]:
    """The weights of one layer's cache that ComfyUI moves and no queue has made ready.

    ``_v`` is the test of ComfyUI's own queue for a weight it moves; the other two are what
    ``WritableWeight.access`` looks at before it raises.
    """
    storage = getattr(cache, "storage", None)
    if storage is None:
        return []
    return [weight for weight in storage.modules()
            if hasattr(weight, "_v") and getattr(weight, "comfy_cast_weights", False)
            and not hasattr(weight, "_prefetch")]


def made_ready(original: Callable[..., Any], prefetch: Any) -> Callable[..., Any]:
    """``original`` (``FixedKV.cast``) with the cache's weights made ready first where nothing else did."""
    # Whether the log line is out; it lives as long as the wrapped method, so once a process.
    said: list[bool] = []

    @contextlib.contextmanager
    def ready(cache: Any, weights: list[Any], device: Any, args: tuple[Any, ...],
              kwargs: dict[str, Any]) -> Iterator[Any]:
        try:
            # ComfyUI marks each weight as it goes, so a failure half way is released below too.
            prefetch.pin_modules(weights, device)
            with original(cache, device, *args, **kwargs) as value:
                yield value
        finally:
            prefetch.cleanup_prefetched_modules(None, weights)

    @functools.wraps(original)
    def cast(self: Any, device: Any, *args: Any, **kwargs: Any) -> Any:
        weights = _not_ready(self)
        if not weights:
            return original(self, device, *args, **kwargs)
        if not said:
            said.append(True)
            log.info("text generation: ComfyUI builds no queue for the text model's cache, so this pack "
                     "makes it ready layer by layer")
        return ready(self, weights, device, args, kwargs)

    setattr(cast, _KEY, True)
    return cast


def install_driver() -> str:
    """The ComfyUI process's hook, at node import. Never raises.

    Returns ``installed``, ``not_needed`` (a ComfyUI whose text cache does not move),
    ``no_comfy`` (its text models are not loaded in this process) or ``unknown`` (the cache is
    there and ComfyUI's two calls are not; one WARNING says so). It imports nothing of ComfyUI.
    """
    try:
        llama = sys.modules.get("comfy.text_encoders.llama")
        if llama is None:
            return NO_COMFY
        cache = getattr(llama, "FixedKV", None)
        original = getattr(cache, "cast", None)
        if cache is None or original is None:
            return NOT_NEEDED
        if getattr(original, _KEY, False):
            return INSTALLED
        prefetch = sys.modules.get("comfy.model_prefetch")
        if not all(callable(getattr(prefetch, name, None))
                   for name in ("pin_modules", "cleanup_prefetched_modules")):
            log.warning("text generation: ComfyUI's comfy.model_prefetch has no pin_modules or "
                        "cleanup_prefetched_modules, so Generate Text can fail with \"Writable weights "
                        "require prefetch\" when ComfyUI runs with --disable-async-offload or "
                        "--deterministic")
            return UNKNOWN
        cache.cast = made_ready(original, prefetch)
        return INSTALLED
    except Exception as exc:
        log.warning("text generation: ComfyUI's text cache could not be read (%s: %s); its own code "
                    "answers in this process", type(exc).__name__, exc)
        return UNKNOWN


__all__ = ["INSTALLED", "NOT_NEEDED", "NO_COMFY", "UNKNOWN", "install_driver", "made_ready"]
