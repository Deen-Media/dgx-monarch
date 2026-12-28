"""Per-step progress streamed from the result leader actors to the ComfyUI
progress bar of a cluster render (DESIGN.md §5.8).
"""
from __future__ import annotations

import sys
import threading
import time
from typing import Any, cast

from . import rank_failure
from .error_utils import prefer_error, raise_with_distinct_cause, reconcile_error
from .log import get_logger

log = get_logger(__name__)

# The owner's close, a key no leader sends: a leader's done is its own group's.
_CLOSE = "dgxm_progress_close"


def _thread_started(thread: threading.Thread) -> bool:
    """Whether this thread got far enough through start() to join.

    ident alone misses a start() that an exception interrupted after the OS
    thread existed. CPython's private _started event covers that case.
    typeshed does not declare _started, so the read goes through a cast.
    """
    return thread.ident is not None or cast(Any, thread)._started.is_set()


def _give_back_interrupt(exc: BaseException) -> bool:
    """Set ComfyUI's interrupt flag again if ``exc`` is the interrupt it became.

    ComfyUI keeps one flag for a Cancel, and its progress bar hook clears the
    flag as it raises. On the pump thread that exception stops nothing, so
    without the flag the cancel monitor and the render's own check never learn
    of the Cancel.
    """
    mm: Any = sys.modules.get("comfy.model_management")
    interrupt = getattr(mm, "InterruptProcessingException", None)
    if interrupt is None or not isinstance(exc, interrupt):
        return False
    mm.interrupt_current_processing(True)
    return True


class ProgressReceiver:
    """Driver side: open a Monarch channel whose port the caller passes to the
    sample call as progress_port, and pump step messages into a comfy ProgressBar
    on a background thread.

    Each result leader (one per data-parallel group, actor/sampling.py
    is_result_leader) sends {"step": int, "total": int} per denoise step, then
    {"done": True}. A leader given a one-element custom sigma schedule returns
    before sampling and sends neither. One leader's done says nothing about
    the other groups, which run on without a barrier, so the pump drains until
    the owner closes the receiver and every message keeps the stall guard's
    stamp fresh. ``leaders`` lets an owner that knows its leader count stop
    the pump at the last done: Fleet passes 1, because a world-one job has one.

    Any rank of a fleet that fails inside the render sends one report on the
    same port (rank_failure.py). It is no step: the pump keeps it for the
    driver's wait (``failures``) and shows it to no bar, hook or telemetry.
    """

    def __init__(self, total_steps: int, on_step=None, on_cancel=None, *,
                 track_render: bool = False, step_token: object | None = None,
                 leaders: int | None = None):
        # Channel.open waits for __enter__ so a caller can publish this receiver
        # into its cleanup guard before the first channel or thread side effect.
        self.port = None
        self._receiver: Any = None
        self._total = total_steps
        self._leaders = leaders
        # Fleet submits outside render_submit/PendingRender, so it opts in
        # to receiver-owned telemetry lifetime. Other callers keep theirs.
        if track_render and step_token is not None:
            raise ValueError("a progress receiver owns its telemetry token or borrows one, not both")
        self._telemetry_token = object() if track_render else None
        # Set by such an owner once it has read the render's result. Any other close
        # is a stopped render, which the tracker must not record as the last finished one.
        self.rendered = False
        # A borrowed token (the normal render guard's) attributes steps only:
        # its owner starts and retires it, and telemetry ignores a step that
        # arrives after retirement instead of reviving an ownerless render.
        self._step_token = self._telemetry_token if track_render else step_token
        # Optional aggregate hook: when set, each step message goes to
        # on_step(msg) instead of a per-render ProgressBar, so the pipeline and
        # fleet nodes can fold several concurrent renders into one bar.
        self._on_step = on_step
        self._on_cancel = on_cancel
        self._thread: threading.Thread | None = None
        self._cancel_thread: threading.Thread | None = None
        self._closed = threading.Event()
        self._port_signaled = False
        self._signal_lock = threading.Lock()
        # Monotonic stamp of the last leader message. The driver's sample wait
        # reads it through activity() to tell a slow step from a dead fleet
        # (mesh_lease.collect_with_liveness, docs/TROUBLESHOOTING.md #86).
        self._last_activity = time.monotonic()
        self._failures: list[rank_failure.Report] = []

    def activity(self) -> float:
        """Monotonic time of the last progress message (or of construction)."""
        return self._last_activity

    def failures(self) -> tuple[rank_failure.Report, ...]:
        """The failures the ranks of this render reported, in the order they came."""
        return tuple(self._failures)

    def __enter__(self):
        try:  # first-render notice tap: never allowed to break the bar
            from .first_render import note_proof_render

            note_proof_render()
        except Exception:
            pass
        if self._telemetry_token is not None:
            from .telemetry import render_progress

            render_progress.start(self._total, token=self._telemetry_token)
        from monarch.actor import Channel

        self.port, self._receiver = Channel.open()
        pbar = None
        if self._on_step is None:
            try:
                from comfy.utils import ProgressBar

                pbar = ProgressBar(self._total)
            except Exception:
                pbar = None

        def pump():
            done = 0
            step_error_logged = interrupted = False
            future = None
            while True:
                try:
                    if future is None:
                        future = self._receiver.recv()
                    msg = future.get(timeout=3600)
                except TimeoutError:
                    # Silence does not end the stream: a pipelined render sends
                    # nothing until the renders before it are done. The receive
                    # still runs, so wait on it again: a second recv() could
                    # lose the message this one takes. The pause bounds a
                    # receive that itself fails with a timeout.
                    if self._closed.wait(1.0):
                        return
                    continue
                except Exception as exc:
                    log.warning("progress stream ended abnormally: %r", exc)
                    return
                future = None
                if isinstance(msg, dict) and msg.get(_CLOSE):
                    return
                if isinstance(msg, dict) and rank_failure.KEY in msg:
                    report = rank_failure.read(msg)
                    if report is not None:
                        self._failures.append(report)
                    continue
                self._last_activity = time.monotonic()
                if not isinstance(msg, dict):
                    continue
                if msg.get("done"):
                    done += 1
                    if self._leaders is not None and done >= self._leaders:
                        return
                    continue
                try:  # telemetry tap (dgxm top): never allowed to break the bar
                    from .telemetry import render_progress

                    render_progress.step(
                        msg.get("step", 0), msg.get("total", self._total),
                        token=self._step_token)
                except Exception:
                    pass
                if interrupted:  # another bar update would take the flag again
                    continue
                try:
                    if self._on_step is not None:
                        self._on_step(msg)
                    elif pbar is not None:
                        pbar.update_absolute(msg.get("step", 0), msg.get("total", self._total))
                except BaseException as exc:
                    if _give_back_interrupt(exc):
                        interrupted = True
                    elif not isinstance(exc, Exception):
                        raise
                    elif not step_error_logged:
                        step_error_logged = True
                        log.warning("progress step callback failed; continuing stream: %r", exc)

        self._thread = threading.Thread(target=pump, name="dgxm-progress", daemon=True)
        self._thread.start()
        if self._on_cancel is not None:
            def monitor_cancel():
                try:
                    import comfy.model_management as mm
                except Exception as exc:
                    log.warning("render cancel monitor stopped; comfy.model_management did not import: %r", exc)
                    return
                while not self._closed.wait(0.1):
                    try:
                        if mm.processing_interrupted():
                            self._on_cancel()
                            return
                    except Exception as exc:
                        log.warning("render cancel monitor stopped; a cancel may not reach the workers: %r", exc)
                        return

            self._cancel_thread = threading.Thread(
                target=monitor_cancel, name="dgxm-cancel", daemon=True)
            self._cancel_thread.start()
        return self

    def signal_close(self) -> None:
        """Signal the pump and cancel monitor threads to stop without waiting on joins."""
        self._closed.set()
        with self._signal_lock:
            if self._port_signaled or self.port is None:
                return
            port = self.port
        try:
            port.send({_CLOSE: True})
        except Exception:
            return
        with self._signal_lock:
            self._port_signaled = True

    def close(self, *, join_deadline: Any = None,
              primary: BaseException | None = None) -> None:
        """Stop threads under one shared join deadline and retire owned telemetry."""
        cleanup_error: BaseException | None = None
        try:
            self.signal_close()
            if join_deadline is None:
                deadline = time.monotonic() + 2.0
            elif callable(join_deadline):
                deadline = float(join_deadline())
            else:
                deadline = float(join_deadline)
            for thread in (self._thread, self._cancel_thread):
                if thread is not None and _thread_started(thread):
                    thread.join(timeout=max(0.0, deadline - time.monotonic()))
        except BaseException as close_error:
            cleanup_error = close_error
        if self._telemetry_token is not None:
            try:
                from .telemetry import render_progress

                if not self.rendered:
                    render_progress.stopped(self._telemetry_token)
                render_progress.finish(self._telemetry_token)
            except BaseException as telemetry_error:
                cleanup_error = prefer_error(
                    cleanup_error, telemetry_error, "progress telemetry retirement failed")
        if cleanup_error is not None:
            strongest, cause = reconcile_error(
                primary, cleanup_error, "progress receiver cleanup failed")
            raise_with_distinct_cause(strongest, cause)

    def __exit__(self, exc_type, exc, tb):
        # Only the owner's close ends a pump that counts no leaders, and a
        # leader that dies, hangs, fails or returns before sampling (a zero-step
        # custom schedule) never sends its done. The driver holds the port too,
        # so send the close here. Without it a closed receiver's thread stays
        # until its 3600 s receive times out. Never block teardown.
        self.close(primary=exc)
        return False
