"""Cancellation-safe cleanup helpers for Fleet-owned resources."""
from __future__ import annotations

import queue
import threading
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any

from .. import cancel_landing, mesh_setup, worker_box
from ..transfer_utils import prefer_error, raise_with_distinct_cause, reconcile_error
from . import consent_waiver
from .render_session import RenderSession

_ABORT_DRAIN_TIMEOUT_S = 15.0
_ABORT_POLL_S = 0.05


def _close_session_preserving_primary(
    session: RenderSession, primary: BaseException | None
) -> None:
    """Close Fleet ownership; cancellation outranks an ordinary render failure."""
    cleanup_error: BaseException | None = None
    for _attempt in range(2):
        try:
            session.close()
        except BaseException as cleanup_exc:
            cleanup_error = prefer_error(
                cleanup_error, cleanup_exc, "fleet session close retry failed")
        else:
            break
    if cleanup_error is None:
        return
    if primary is None:
        raise cleanup_error
    winner, cause = reconcile_error(
        primary, cleanup_error, "fleet session close failed")
    if winner is not primary:
        raise_with_distinct_cause(winner, cause)


def _raise_if_cancelled(seen: threading.Event, error: BaseException) -> None:
    """Raise ComfyUI's own interrupt for an ordinary error of a cancelled wave.

    ComfyUI reports any other exception as a failed node. ``seen`` is the
    wave's cancel event. It counts beside ComfyUI's flag because the progress
    bar hook clears the flag as it raises.
    """
    if not isinstance(error, Exception):
        return
    try:
        import comfy.model_management as mm
    except ImportError:
        return
    if not seen.is_set() and not mm.processing_interrupted():
        return
    mm.interrupt_current_processing(False)
    raise mm.InterruptProcessingException() from error


@dataclass
class _FleetPending:
    job_index: int
    future: object
    progress: object
    render_id: str | None = None
    # The rank the driver submitted this job to; telemetry_fleet.box_label
    # derives the job's box from it. A record rebuilt from a tuple carries
    # none, and the label falls back to the host.
    rank: int | None = None
    collection_started: bool = False
    collected: bool = False
    consumed: bool = False
    # A typed refusal is terminal without a latent, so its lease is consumed.
    refused: bool = False
    retired: bool = False
    audit_retired: bool = False
    progress_closed: bool = False
    cancel_requested: bool = False
    timed_out: bool = False
    # One shared claim for all local jobs in this wave.
    residency: Any = None
    _execution_scope: Any = None
    _execution_output_validated: bool = False
    _execution_completed: bool = False


def _cancel_fleet_pending(
    handle: Any,
    pending: Iterable[Any],
    *,
    extra_render_id: str | None = None,
    extra_future: Any = None,
) -> BaseException | None:
    """Broadcast cancellation once for each reachable, unfinished Fleet job."""
    first_error: BaseException | None = None
    seen: set[str] = set()
    targets: list[tuple[Any | None, str]] = []
    for item in pending:
        try:
            if item.collected or item.cancel_requested:
                continue
            render_id = item.render_id
            if render_id is not None:
                targets.append((item, str(render_id)))
        except BaseException as exc:
            first_error = prefer_error(
                first_error, exc, "fleet cancellation target inspection failed")
    if extra_render_id is not None:
        targets.append((None, str(extra_render_id)))

    for item, render_id in targets:
        if not render_id or render_id in seen:
            continue
        seen.add(render_id)
        try:
            if item is not None:
                # One request, sent without waiting, is all this side does.
                item.cancel_requested = True
            owner = extra_future if item is None else None
            if isinstance(item, _FleetPending):
                owner = item.future
            cancel_landing.cancel(handle, render_id, owner)
        except BaseException as exc:
            first_error = prefer_error(
                first_error, exc, "additional fleet cancellation failed")
    return first_error


def _suppressed_result_settled(result: Any) -> bool:
    """Return True only for an inline message descriptor with no worker RDMA backing."""
    if not isinstance(result, dict):
        return False
    latent = result.get("latent")
    if not isinstance(latent, dict):
        return False
    return (
        latent.get("kind") == "message"
        and "tensor" in latent
        and latent["tensor"] is not None
        and "owner_token" not in latent
        and "parts" not in latent
        and "setup_generation" not in latent
    )


def _drain_fleet_collections(
    handle: Any,
    pending: list[Any],
    timeout_s: float,
    prepare: Callable[[Any, Any], Any],
    publish: Callable[[Any, Any], None],
    classify: Callable[[Any, BaseException], None],
    settle: Callable[[Any], None],
    *,
    abort_event: threading.Event | None = None,
    aborted: bool = False,
    abort_timeout_s: float | None = None,
) -> Iterable[tuple[Any | None, BaseException, str]]:
    """Prepare by completion order, then publish and settle in prompt order."""
    completions: queue.Queue[tuple[int, Any, BaseException | None]] = queue.Queue()
    candidates: list[Any] = []
    collectors: dict[int, tuple[Any, threading.Thread, threading.Event]] = {}
    outcomes: dict[int, tuple[Any, BaseException | None]] = {}
    timed_out_keys: set[int] = set()
    suppressed_keys: set[int] = set()
    prior_failures: dict[int, list[tuple[BaseException, str]]] = {}
    post_failures: dict[int, list[tuple[BaseException, str]]] = {}
    global_failures: list[tuple[Any | None, BaseException, str]] = []
    abort_budget = _ABORT_DRAIN_TIMEOUT_S if abort_timeout_s is None else max(0.0, float(abort_timeout_s))
    abort_requested = False
    monitor_cancelled = False
    suppress_publish = bool(aborted)
    abort_deadline: float | None = None

    def arm_abort() -> None:
        nonlocal abort_requested, abort_deadline
        abort_requested = True
        if abort_deadline is None:
            abort_deadline = time.monotonic() + abort_budget

    def note_monitor_cancel() -> None:
        nonlocal monitor_cancelled, suppress_publish
        if abort_event is not None and abort_event.is_set():
            monitor_cancelled = True
            suppress_publish = True
            if not abort_requested:
                arm_abort()
                cancel_error = cancel_live()
                if cancel_error is not None:
                    global_failures.append((None, cancel_error, "fleet peer cancellation failed"))

    def expire_remaining() -> None:
        for stale_key in list(remaining) + list(preparing):
            timed_out_keys.add(stale_key)
            stale_item, _thread, _completed = collectors[stale_key]
            stale_item.timed_out = True
            outcomes[stale_key] = (None, TimeoutError("fleet abort drain timed out"))
        remaining.clear()
        preparing.clear()

    def cancel_live(extra: Iterable[Any] = ()) -> BaseException | None:
        live = list(extra)
        live.extend(
            peer
            for peer, _thread, completed in collectors.values()
            if id(peer) in remaining and not completed.is_set()
        )
        return _cancel_fleet_pending(handle, live) if live else None

    def collect(key: int, item: Any, completed: threading.Event) -> None:
        result: Any = None
        error: BaseException | None = None
        try:
            result = handle.collect_one(item.future, timeout_s=timeout_s)
        except BaseException as exc:
            worker_box.name(exc, handle, getattr(item, "rank", None))
            error = exc
        completed.set()
        completions.put((key, result, error))

    def run_prepare(key: int, item: Any, result: Any) -> None:
        prepared: Any = None
        error: BaseException | None = None
        try:
            prepared = prepare(item, result)
        except BaseException as exc:
            error = exc
        completions.put((key, prepared, error))

    def start_prepare(key: int, item: Any, result: Any) -> BaseException | None:
        nonlocal suppress_publish
        thread: threading.Thread | None = None
        try:
            preparing.add(key)
            thread = threading.Thread(
                target=run_prepare,
                args=(key, item, result),
                name=f"dgxm-fleet-prepare-{item.job_index}",
                daemon=True,
            )
            thread.start()
        except BaseException as exc:
            started = thread is not None and thread.ident is not None
            if not started:
                preparing.discard(key)
                return exc
            global_failures.append((item, exc, "fleet prepare start was interrupted"))
            suppress_publish = True
            was_aborted = abort_requested
            arm_abort()
            if not was_aborted:
                cancel_error = cancel_live()
                if cancel_error is not None:
                    global_failures.append(
                        (None, cancel_error, "fleet peer cancellation failed"))
        return None

    for item in pending:
        if item.collection_started:
            continue
        candidates.append(item)
        thread: threading.Thread | None = None
        try:
            item.collection_started = True
            key = id(item)
            completed = threading.Event()
            thread = threading.Thread(
                target=collect,
                args=(key, item, completed),
                name=f"dgxm-fleet-drain-{item.job_index}",
                daemon=True,
            )
            collectors[key] = (item, thread, completed)
            thread.start()
        except BaseException as exc:
            started = thread is not None and thread.ident is not None
            if not started:
                collectors.pop(id(item), None)
            prior_failures.setdefault(id(item), []).append(
                (exc, "fleet collector start failed"))

    remaining = set(collectors)
    preparing: set[int] = set()
    if abort_event is not None and abort_event.is_set():
        monitor_cancelled = True
        suppress_publish = True
    abort_requested = bool(prior_failures) or bool(aborted) or monitor_cancelled
    if abort_requested:
        arm_abort()
        cancel_error = _cancel_fleet_pending(handle, candidates)
        if cancel_error is not None:
            if prior_failures:
                first_key = next(iter(prior_failures))
                post_failures.setdefault(first_key, []).append(
                    (cancel_error, "fleet peer cancellation failed"))
            else:
                global_failures.append((None, cancel_error, "fleet peer cancellation failed"))

    while remaining or preparing:
        note_monitor_cancel()
        if abort_deadline is not None:
            left = abort_deadline - time.monotonic()
            if left <= 0.0:
                expire_remaining()
                break
            wait_s: float | None = min(left, _ABORT_POLL_S)
        elif abort_event is not None:
            wait_s = _ABORT_POLL_S
        else:
            wait_s = None
        try:
            key, result, task_error = completions.get(timeout=wait_s)
        except queue.Empty:
            continue
        except BaseException as exc:
            global_failures.append(
                (None, exc, "fleet completion wait was interrupted"))
            suppress_publish = True
            was_aborted = abort_requested
            arm_abort()
            if not was_aborted:
                cancel_error = cancel_live()
                if cancel_error is not None:
                    global_failures.append(
                        (None, cancel_error, "fleet peer cancellation failed"))
            continue
        note_monitor_cancel()
        if abort_deadline is not None and time.monotonic() >= abort_deadline:
            expire_remaining()
            break
        if key in remaining:
            remaining.remove(key)
            item, _thread, _completed = collectors[key]
            if task_error is None:
                if suppress_publish:
                    item.consumed = _suppressed_result_settled(result)
                    suppressed_keys.add(key)
                    outcomes[key] = (None, None)
                    continue
                start_error = start_prepare(key, item, result)
                if start_error is None:
                    continue
                task_error = start_error
                outcomes[key] = (None, task_error)
            else:
                outcomes[key] = (result, task_error)
        elif key in preparing:
            preparing.remove(key)
            item, _thread, _completed = collectors[key]
            outcomes[key] = (result, task_error)
        else:
            continue
        if task_error is not None and not abort_requested:
            arm_abort()
            task_was_ambiguous = (
                isinstance(task_error, TimeoutError)
                or not isinstance(task_error, Exception)
            )
            cancel_error = cancel_live([item] if task_was_ambiguous else ())
            if cancel_error is not None:
                post_failures.setdefault(key, []).append(
                    (cancel_error, "fleet peer cancellation failed"))

    note_monitor_cancel()
    emitted_failure = False
    timeout_failures: list[tuple[Any, BaseException, str]] = []
    for entry in global_failures:
        emitted_failure = True
        yield entry
    for item in candidates:
        key = id(item)
        for stored_error, label in prior_failures.get(key, ()):
            emitted_failure = True
            yield item, stored_error, label
        if key in outcomes:
            result, task_error = outcomes[key]
            note_monitor_cancel()
            if task_error is None and not suppress_publish and key not in suppressed_keys:
                try:
                    publish(item, result)
                except BaseException as exc:
                    task_error = exc
            if task_error is not None:
                try:
                    classify(item, task_error)
                except BaseException as exc:
                    emitted_failure = True
                    yield item, exc, "fleet failure classification failed"
                if key in timed_out_keys:
                    timeout_failures.append((item, task_error, "fleet abort drain timed out"))
                else:
                    emitted_failure = True
                    yield item, task_error, "additional fleet job failure"
            try:
                item.collected = True
            except BaseException as exc:
                emitted_failure = True
                yield item, exc, "fleet collection completion publication failed"
        for stored_error, label in post_failures.get(key, ()):
            emitted_failure = True
            yield item, stored_error, label
        try:
            settle(item)
        except BaseException as exc:
            emitted_failure = True
            yield item, exc, "fleet per-job settlement failed"
    for entry in timeout_failures:
        emitted_failure = True
        yield entry
    if monitor_cancelled and not emitted_failure:
        from ..actor.sampling import RenderCancelledError

        yield None, RenderCancelledError("fleet render cancelled by the ComfyUI driver"), "fleet render cancelled"


def _retire_fleet_audit(render_id: str | None) -> BaseException | None:
    """Retry idempotent audit retirement and retain caller cancellation."""
    first_error: BaseException | None = None
    for _attempt in range(2):
        try:
            consent_waiver.retire_audit(render_id)
        except BaseException as exc:
            first_error = prefer_error(
                first_error, exc, "fleet render audit retirement retry failed"
            )
        else:
            return (
                first_error
                if first_error is not None
                and not isinstance(first_error, Exception)
                else None
            )
    return first_error


def _retire_fleet_future(future, *, consumed: bool) -> BaseException | None:
    """Release or abandon the lease through mesh_setup, falling back to the future itself."""
    callback = mesh_setup.release_sample if consumed else mesh_setup.abandon_sample
    first_error: BaseException | None = None
    for _attempt in range(2):
        try:
            callback(future)
        except BaseException as exc:
            first_error = prefer_error(
                first_error, exc, "fleet lease wrapper retry failed"
            )
        else:
            return (
                first_error
                if first_error is not None
                and not isinstance(first_error, Exception)
                else None
            )
    if isinstance(future, mesh_setup.SetupBoundFuture):
        direct = future.release if consumed else future.abandon
        for _attempt in range(2):
            try:
                direct()
            except BaseException as exc:
                first_error = prefer_error(
                    first_error, exc, "fleet direct lease retry failed"
                )
            else:
                return (
                    first_error
                    if first_error is not None
                    and not isinstance(first_error, Exception)
                    else None
                )
    return first_error


def _close_fleet_progress(progress) -> BaseException | None:
    """Close a receiver, retrying once, so an interrupt on the call cannot leak it."""
    first_error: BaseException | None = None
    for _attempt in range(2):
        try:
            progress.__exit__(None, None, None)
        except BaseException as exc:
            first_error = prefer_error(
                first_error, exc, "fleet progress close retry failed"
            )
        else:
            return (
                first_error
                if first_error is not None
                and not isinstance(first_error, Exception)
                else None
            )
    return first_error
