"""A KSampler Pipeline's abort after a refused quote, on a thread of its own.

A capacity quote refused on a push after the first finds the earlier seeds
still in flight. The refusal marks the fleet lost, and those seeds' sample
leases defer its stop (mesh_helpers.publish_supervision_failure_state). Run
on the prompt thread, the pipeline's abort waited for the seeds (up to
DGXM_PIPELINE_ABORT_TIMEOUT) and then for the stop that the last abandoned
lease started, so the refusal came long after the quote's deadline
(docs/DESIGN.md 5.1). Here the prompt thread, once its submission's own
handoff is cleaned up, hands those renders and the pipeline's session to a
thread of its own and raises the refusal at once. That thread abandons every
render without reading its result: the fleet is lost and the results would
be discarded. The last lease to retire starts the stop, which the thread
joins holding no lock (mesh_helpers._launch_reconcile_thread); then it
closes the session.

The record goes on the fleet's handle (reconcile_running.PipelineAbort) before
the prompt thread lets go of anything, so from that moment the next render
waits at its door for this cleanup and then the stop (cleanup_wait), whichever
prompt it belongs to, and the Reset, status, the doctor and Studio say a stop
is running (reconcile_running.cleanup_running). A cleanup that fails, ends
without an outcome or outlives its bound is never read as done: the doors
refuse with what happened until its leases, its thread and its session have
all let the fleet go (reconcile_running.unfinished_abort).

Only after a refused quote, with renders in flight, all open and on one fleet
whose failure is published and waits only on leases (its deferred failure).
Every other error, a refused first push and depth 1 keep the abort on the
prompt thread, and so does a cleanup thread that cannot start.
"""
from __future__ import annotations

import threading
from collections import deque
from typing import Any

from .. import driver_exit, mesh_session, reconcile_running
from ..error_utils import failure_summary
from ..log import get_logger
from ..transfer_utils import prefer_error, safe_call

log = get_logger(__name__)

THREAD_NAME = "dgxm-pipeline-abort"


def hand_off(pipeline: Any, primary: BaseException) -> bool:
    """Give ``pipeline``'s renders in flight and its session to a cleanup thread; whether one took them."""
    from ..capacity_agreement import FleetQuoteUnavailableError
    from .pending import PendingRender

    inflight = pipeline._inflight
    if not isinstance(primary, FleetQuoteUnavailableError) or not inflight:
        return False
    handle = getattr(inflight[0], "_handle", None)
    # A deferred failure is published (the fleet marked defunct first, under its lock) and waits only on leases.
    if (handle is None or getattr(handle, "deferred_supervision_error", None) is None
            or any(not isinstance(pending, PendingRender) or pending._handle is not handle
                   or pending._state != "open" for pending in inflight)):
        return False
    session = pipeline._session
    record = reconcile_running.PipelineAbort(renders=len(inflight), owner_state=mesh_session._handle_state(handle),
                                             owner=getattr(session, "_owner", None))
    thread = threading.Thread(target=_cleanup, args=(handle, inflight, session, record),
                              name=THREAD_NAME, daemon=True)
    record.thread = thread
    pipeline._abort_handed = True  # from here the pipeline's own abort does nothing
    try:
        reconcile_running.publish_abort(handle, record)  # every door reads it from here on
        thread.start()
    except Exception as exc:
        if thread.ident is None:
            safe_call(log.warning, "the KSampler Pipeline's cleanup thread did not start (%r); the cleanup "
                      "runs on the prompt thread, and the refusal comes once it ends", exc)
    finally:
        if thread.ident is None:  # never started: withdrawn, and the prompt thread cleans up as before
            reconcile_running.withdraw_abort(handle, record)
            pipeline._abort_handed = False
        else:
            pipeline._inflight = deque()  # the thread owns them; the pipeline keeps none
    return thread.ident is not None


@driver_exit.skipped_at_exit
def _cleanup(handle: Any, inflight: deque, session: Any, record: reconcile_running.PipelineAbort) -> None:
    """The cleanup thread: abandon every render, which lets the stop run, then close the session."""
    from . import pipeline

    with driver_exit.quiet_at_exit():
        safe_call(log.info, "a refused quote ended this KSampler Pipeline with %d render(s) in flight; "
                  "a thread of their own abandons them without their results, which lets the fleet's "
                  "stop run, and the next render waits for both", record.renders)
        error: BaseException | None = None
        for _attempt in range(2):
            try:
                pipeline._abandon_all_inflight(inflight)
                pipeline._close_pipeline_session(session, None)
            except BaseException as exc:
                error = prefer_error(error, exc, "pipeline cleanup retry failed")
            else:
                error = None
                break
        if error is None:
            record.outcome = "done"
            safe_call(log.info, "the KSampler Pipeline's cleanup after the refused quote ended: %d render(s) "
                      "abandoned and its session closed", record.renders)
            return
        record.outcome = failure_summary(error)
        safe_call(log.error, "the KSampler Pipeline's cleanup after the refused quote failed: %r; %s sample "
                  "lease(s) still live on the fleet", error, _live_leases(handle))


def _live_leases(handle: Any) -> str:
    try:
        return str(sum(int(count) for count in dict(getattr(handle, "sample_leases", None) or {}).values()))
    except Exception:
        return "an unknown number of"
