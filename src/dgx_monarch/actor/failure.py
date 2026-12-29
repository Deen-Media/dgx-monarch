"""Failure-path cleanup for actor endpoints.

Any state mutation that can fail cleans up after itself (docs/DESIGN.md
section 5.2). A sampler endpoint that dies mid-denoise would otherwise leave
the actor holding LoRA-patched weights plus a full allocator cache, and
nothing reclaims that memory until a later render succeeds, so the reclaim
runs on the exception path.
"""
from __future__ import annotations

import functools
import gc

from ..error_utils import is_device_memory_shortage
from ..log import get_logger
from ..refusal import RANK_ATTRIBUTE, read_rank
from ..refusal import mark_rank as _marked
from ..transfer_utils import (
    failure_summary,
    raise_with_distinct_cause,
    reconcile_error,
)
from . import slab_lifetime

log = get_logger(__name__)


class CudaContextPoisonedError(RuntimeError):
    """This worker's CUDA context died on a sticky device fault.

    It must stay untagged (no refusal class): the decision is host-local, so
    a mixed fleet can leave the healthy rank inside a collective, and the
    lease doctrine's rank-symmetry rule says such arms abandon rather than
    retire consumed. One Recycle respawns clean workers.
    """


_POISON_TEXT = (
    "this worker's CUDA context is poisoned: an earlier render died on a "
    "sticky device fault (a misaligned address or illegal access class "
    "error), and every later kernel in this process would fail or return corrupt "
    "results. Nothing was run. Recycle the mesh to respawn the workers "
    "(docs/TROUBLESHOOTING.md #86)."
)


def _cuda_context_dead() -> bool:
    """Probe whether this process's CUDA context still accepts work.

    Sticky faults poison the context permanently; benign failures (typed
    refusals, OOM) leave it serviceable, so the probe stays False for them. The
    probe allocates right after a failure, when the box may still be short of
    memory, so a shortage met by the probe itself, whether the allocator or CUDA
    reports it, is not a sticky fault either.
    """
    try:
        import torch

        if not torch.cuda.is_available():
            return False
        torch.empty(1, device="cuda")
        torch.cuda.synchronize()
        return False
    except Exception as exc:
        return not is_device_memory_shortage(exc)


def _note_poison_if_context_dead(worker) -> None:
    try:
        if getattr(worker, "_cuda_context_poisoned", False):
            return
        if _cuda_context_dead():
            worker._cuda_context_poisoned = True
            log.error(
                "CUDA context poisoned by a sticky device fault; this worker "
                "refuses further GPU endpoints until the mesh is recycled "
                "(docs/TROUBLESHOOTING.md #86)")
    except BaseException:
        pass


def _store_is_blocked(worker) -> bool:
    """Whether the model store refuses the next load until an unload is retried or the mesh is recycled."""
    store = getattr(worker, "store", None)
    return bool(getattr(store, "_drop_failed", None)) or slab_lifetime.cleanup_pending()


def mark_rank(worker, exc: BaseException) -> None:
    """Say which rank raised ``exc`` when this Worker is one of several ranks.

    Monarch's wrapper carries no rank, so at a collective call the driver
    could not tell which box refused (``worker_box.py`` names it from this
    mark). A Fleet actor is world 1, and the driver knows the actor it sent
    the job to, so it marks nothing. An exception whose args are exactly the
    one message it prints is marked in that message. Any other one (an OSError
    with its errno, a KeyError) keeps its args, so that it unpickles, and
    carries the rank as an attribute. Operational cancellation (a bare
    BaseException) and a refusal that speaks for the whole fleet
    (``fleet_wide``) are left as they are.
    """
    try:
        world, rank = getattr(worker, "world", None), getattr(worker, "rank", None)
        if type(world) is not int or world < 2 or type(rank) is not int:
            return
        if not isinstance(exc, Exception) or getattr(type(exc), "fleet_wide", False):
            return
        args = exc.args
        if len(args) != 1 or not isinstance(args[0], str) or str(exc) != args[0]:
            setattr(exc, RANK_ATTRIBUTE, rank)
            return
        if read_rank(args[0])[1] is None:
            exc.args = (_marked(args[0], rank),)
    except Exception:  # A mark is wording; it must never replace the failure.
        pass


def cleanup_on_failure(func):
    """Decorator for GPUWorker sampler/loader endpoints.

    On failure: clean up the active patchers, drop the locals of the calls that
    failed (their traceback holds the tensors of the step), run gc and empty the
    allocator cache last, so that their memory goes back to the box. Ordinary cleanup errors stay secondary; operational cancellation
    wins with exact identity so the driver can stop promptly. The error that
    leaves carries this rank's mark (``mark_rank``).
    """

    @functools.wraps(func)
    def wrapper(self, *args, **kwargs):
        if getattr(self, "_cuda_context_poisoned", False):
            poisoned = CudaContextPoisonedError(_POISON_TEXT)
            mark_rank(self, poisoned)
            raise poisoned
        try:
            return func(self, *args, **kwargs)
        except BaseException as primary:
            if getattr(self, "_setup_key", ()) is None:
                # Not set up: nothing is loaded to clean up, and any CUDA touch here
                # would bind the default device before setup applies CUDA_VISIBLE_DEVICES.
                mark_rank(self, primary)
                raise
            failure: BaseException = primary
            failure_cause: BaseException | None = None
            cleanup_failed = False
            step = "garbage collection"
            flush = None
            try:
                import comfy.model_management as mm

                store = getattr(self, "store", None)
                if store is not None:
                    store.cleanup_active()
                flush = mm.soft_empty_cache
            except BaseException as cleanup_exc:
                cleanup_failed = True
                failure, failure_cause = reconcile_error(
                    failure,
                    cleanup_exc,
                    "post-failure cleanup also failed",
                )
                try:
                    log.warning(
                        "post-failure cleanup itself failed: %s",
                        failure_summary(cleanup_exc),
                    )
                except BaseException:
                    pass
            try:
                slab_lifetime.clear_exception_frames(primary)
                gc.collect()
                step = "cache flush"
                if flush is not None:
                    flush()
            except BaseException as gc_exc:
                cleanup_failed = True
                failure, failure_cause = reconcile_error(
                    failure,
                    gc_exc,
                    f"post-failure {step} also failed",
                )
            # A sticky device fault outlives this exception: probe the
            # context once per failure so the next endpoint refuses typed
            # instead of computing on a dead context or blocking its peer.
            _note_poison_if_context_dead(self)
            # A cancel that leaves the store blocked is not a clean one either: the
            # next render on this fleet would fail, so the driver must retire it.
            if (cleanup_failed or getattr(self, "_cuda_context_poisoned", False)
                    or _store_is_blocked(self)):
                try:
                    failure._dgxm_unsafe_cancel_cleanup = True  # type: ignore[attr-defined]
                except Exception:
                    pass
            mark_rank(self, failure)
            if failure is primary and failure_cause is None:
                raise
            raise_with_distinct_cause(failure, failure_cause)

    return wrapper
