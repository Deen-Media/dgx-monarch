"""A render that meets the driver's cleanup of a lost fleet waits for it, then goes on.

The supervision reconcile stops a fleet that lost a Worker on a thread of its
own (mesh_helpers._launch_reconcile_thread), whether a render's failed call,
a status poll or the fault hook started it (fault_cleanup). A render that met
it used to be refused at once ("the driver is still stopping the previous
Worker fleet ... try again when it ends"), so each prompt queued behind a lost
Worker failed until the stop ended. Now ``mesh.get_mesh`` (through
``mesh_creation.try_release_all``) and ``mesh.ensure_live`` (through
``mesh_liveness.release_after_cleanup``) first wait for a running cleanup of
any fleet this driver holds, and then decide as after any ended stop: a
confirmed stop is replaced, a stop that timed out after a death is released on
the liveness proof, and anything else refuses with the words it always had.

The wait is bounded by the cleanup's own limit (``reconcile_running.cleanup_running``
reads false past ``reconcile_join_s`` from its start, and a KSampler Pipeline's
cleanup after a refused quote, which comes before the stop, past that and
``ABORT_STEP_S`` a render), ends at once when the
driver begins to exit, ends within one slice of ComfyUI's Cancel with ComfyUI's
own interrupt, takes no lock, and runs only on a thread whose caller waits (a
status poll does not: ``reconcile_running.caller_does_not_wait``).
"""
from __future__ import annotations

import time
from typing import Any

from . import driver_exit, reconcile_running
from .log import get_logger

log = get_logger("dgx_monarch.mesh")

# How often a waiting render looks again at the exit flag and the cleanup's bound.
SLICE_S = 0.25


def join_running(handle: Any) -> bool:
    """Wait for ``handle``'s running cleanup to end, within its bound; True when it waited.

    A KSampler Pipeline's cleanup after a refused quote comes first: its
    renders' leases hold the stop back until it abandons them, and it is on
    the handle from before its prompt raised (nodes.pipeline_abort). Then the
    stop, and then that cleanup's close of its session, after the stop's
    outcome, which this waits out without a line. Each is waited for, a slice
    at a time, while it runs and within its bound; the thread is read again
    for each slice, since the stop's is published only once the pipeline's
    cleanup let its leases go. A cleanup of this fleet never waits here
    (reconcile_running.on_cleanup_thread).
    """
    if (handle is None or not reconcile_running.caller_waits()
            or reconcile_running.on_cleanup_thread(handle)):
        return False
    waited = said = False
    while (not driver_exit.exiting() and (reconcile_running.cleanup_running(handle)
                                          or reconcile_running.abort_running(handle))):
        thread = reconcile_running.running_thread(handle)
        if not said and reconcile_running.cleanup_running(handle):
            log.info("this render waits for the driver's stop of the previous Worker fleet, "
                     "which ends within about %.0f s, then goes on",
                     reconcile_running.cleanup_limit_s(handle))
            said = True
        waited = True
        _end_on_cancel()
        if thread is not None and thread.ident is not None:
            thread.join(SLICE_S)
        else:  # handed over, its thread not started yet
            time.sleep(SLICE_S)
    return waited


def _end_on_cancel() -> None:
    """Raise ComfyUI's own interrupt once the user pressed Cancel; the stop goes on by itself."""
    import sys

    model_management = sys.modules.get("comfy.model_management")
    interrupted = getattr(model_management, "processing_interrupted", None)
    try:
        pressed = bool(interrupted()) if callable(interrupted) else False
    except Exception:
        return
    if pressed:
        model_management.throw_exception_if_processing_interrupted()  # type: ignore[union-attr]


def join_all(runtime: Any) -> None:
    """``join_running`` for every cached and stranded handle in ``runtime`` (mesh's globals)."""
    for registry in ("_MESHES", "_MESH_PENDING"):
        for handle in list(runtime[registry].values()):
            join_running(handle)
