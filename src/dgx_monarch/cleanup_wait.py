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
reads false past ``reconcile_join_s`` from its start), ends at once when the
driver begins to exit, ends within one slice of ComfyUI's Cancel with ComfyUI's
own interrupt, takes no lock, and runs only on a thread whose caller waits (a
status poll does not: ``reconcile_running.caller_does_not_wait``).
"""
from __future__ import annotations

import threading
from typing import Any

from . import driver_exit, reconcile_running
from .log import get_logger

log = get_logger("dgx_monarch.mesh")

# How often a waiting render looks again at the exit flag and the cleanup's bound.
SLICE_S = 0.25


def join_running(handle: Any) -> bool:
    """Wait for ``handle``'s running cleanup to end, within its bound; True when it waited."""
    if handle is None or not reconcile_running.caller_waits():
        return False
    thread = getattr(handle, "_supervision_reconcile_thread", None)
    if thread is None or thread is threading.current_thread():
        return False
    waited = False
    while reconcile_running.cleanup_running(handle) and not driver_exit.exiting():
        if not waited:
            log.info("this render waits for the driver's stop of the previous Worker fleet, "
                     "which ends within about %.0f s, then goes on",
                     reconcile_running.reconcile_stop_limit_s())
            waited = True
        _end_on_cancel()
        thread.join(SLICE_S)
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
