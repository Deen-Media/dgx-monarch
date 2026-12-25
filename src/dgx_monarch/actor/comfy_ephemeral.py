"""Do ComfyUI's end-of-node clean-up after a Worker's sample.

ComfyUI after 0.47 loads a writable model's state for one sampling run
(Qwen Image 2.1's prefix K/V cache under dynamic VRAM, cache device ``auto``)
and registers it with ``register_ephemeral_model``; its executor calls
``cleanup_ephemeral_models`` when each node ends. A Worker samples outside
that executor, so ``run_sample`` wraps its sampler call in
``ephemeral_models_released``. Without it every such render would keep its
state, and the cache model loaded for it, alive.

Under comfy-managed residency the executor does more after each node: it
closes the allocation graph a model forward recorded, drops the prefetch
queues, returns the cast buffers and lets go of the pins the node held. The
graph lives in a table keyed by thread and a Worker samples on one thread for
its whole life, so without this step a graph stays until the process ends,
with any memory it holds, and one that a refusal left open goes on recording.
"""
from __future__ import annotations

import contextlib
import sys
from collections.abc import Iterator

from ..error_utils import failure_summary, raise_with_distinct_cause, reconcile_error
from ..restart_words import RESTART

RELEASE_FAILED_AFTER_SAMPLE = (
    "The sample finished, but its result was dropped because ComfyUI's release of "
    "its one-run model state failed: {error}. This Worker "
    f"may still hold that state and the memory behind it; to clear it, {RESTART}. "
    "ComfyUI fails the node the same way.")


def _release_managed_memory() -> None:
    """The executor's steps after a node under DynamicVRAM, in its order (``execution.py``).

    Only comfy-managed residency sets ``aimdo_enabled`` in a Worker, and only
    after it brought up every module named here. ``reset_cast_buffers`` marks
    each model's pins inactive itself on ComfyUI 0.45; later the executor does
    it, and a model left active is one that ComfyUI never unloads for another.
    The canary's managed node clean-up seam pins the sequence.
    """
    if not getattr(sys.modules.get("comfy.memory_management"), "aimdo_enabled", False):
        return
    import comfy.model_management as mm
    import comfy.model_prefetch
    import comfy_aimdo.model_vbar

    comfy.model_prefetch.cleanup_prefetch_queues()
    mm.reset_cast_buffers()
    for model in mm.loaded_models():
        if model is not None and model.is_dynamic():
            model.model.dynamic_pins[model.load_device]["active"] = False
    comfy_aimdo.model_vbar.vbars_reset_watermark_limits()


def release_ephemeral_models() -> None:
    """Call stock's clean-up where the loaded model management has it.

    The managed steps run first, as in the executor; the states are released
    also when one of those fails.

    The clean-up releases only the states on stock's list: each drops its hold
    on its own patcher, and nothing is loaded, unloaded or moved (the comfy
    canary's ephemeral model release seam pins this). Stock registers through
    its loaded ``comfy.model_management``, so this reads that module where it
    is loaded and imports nothing: a process that never loaded it, or a
    ComfyUI without the function (0.47 and earlier), has registered nothing,
    and there is nothing to release.
    """
    try:
        _release_managed_memory()
    finally:
        release = getattr(sys.modules.get("comfy.model_management"), "cleanup_ephemeral_models", None)
        if release is not None:
            release()


@contextlib.contextmanager
def ephemeral_models_released() -> Iterator[None]:
    """Release the sample's ephemeral model states when it ends, even when it raises.

    A failed release never replaces the sample's own error: a refusal keeps
    its tag and a cancel stays a cancel, with the release's error noted on it.
    After a sample that succeeded, a failed release fails the render, as it
    fails the node in ComfyUI: the state it could not release may still hold
    memory, and only a restart is sure to free it. The error says so, with the
    release's own error as its cause; a cancel during the release stays a cancel.
    """
    primary: BaseException | None = None
    try:
        yield
    except BaseException as caught:
        primary = caught
        raise
    finally:
        try:
            release_ephemeral_models()
        except BaseException as release_error:
            if primary is None:
                try:
                    release_error._dgxm_unsafe_cancel_cleanup = True  # type: ignore[attr-defined]
                except Exception:
                    pass
                if not isinstance(release_error, Exception):
                    raise
                raise RuntimeError(RELEASE_FAILED_AFTER_SAMPLE.format(
                    error=failure_summary(release_error))) from release_error
            strongest, cause = reconcile_error(
                primary, release_error, "ephemeral model release also failed")
            try:
                strongest._dgxm_unsafe_cancel_cleanup = True  # type: ignore[attr-defined]
            except Exception:
                pass
            if strongest is not primary:
                raise_with_distinct_cause(strongest, cause)
