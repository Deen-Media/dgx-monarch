"""Typed policy and lifecycle transaction for resetting the Attached mesh."""
from __future__ import annotations

import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from enum import StrEnum
from typing import Any, cast

from . import (
    cancel_landing,
    driver_exit,
    mesh_factory,
    mesh_helpers,
    mesh_liveness,
    mesh_safety,
    mesh_setup,
    mesh_stop,
    mesh_teardown,
    reconcile_running,
    residency_doors,
    restart_evidence,
)
from .log import get_logger

log = get_logger(__name__)

# The Reset's waits for the lifecycle lock and for the NCCL group teardown of a live fleet.
LOCK_WAIT_S = 10.0
GROUP_TEARDOWN_S = 60.0


def deadline_s(handle: Any) -> float:
    """The wait for a whole reset on an event loop's thread: every wait it makes in a row.

    First the ids of the Worker loops, host after host, the proof that a stopped
    fleet is gone, and a cancel on its way; then the lock and the three stops, and
    the ids once more after a proc stop that ran out of time. That stop counts at
    the most it can take. Never longer than a teardown keeps
    its authority, so with many hosts on slow links the last wait can be cut.
    """
    from .restart_reattach import PRECHECK_PROBE_S

    hosts = getattr(getattr(handle, "config", None), "hosts", None) or ()
    before = 2 * PRECHECK_PROBE_S * len(hosts) + mesh_liveness.PROBE_FLEET_BUDGET_S + cancel_landing.LANDING_S
    stops = GROUP_TEARDOWN_S + mesh_stop.ACTOR_STOP_S + mesh_stop.PROC_STOP_DEFAULT_S
    return min(before + LOCK_WAIT_S + stops, mesh_safety.TOKEN_AUTHORITY_S)


def _restart_group_bound_s() -> float:
    """The same wait once every Worker loop restarted: the render heal's (restart_reattach)."""
    from .restart_reattach import STOP_BOUND_S

    return STOP_BOUND_S


class RecycleStatus(StrEnum):
    """Stable API result classes for an operator-requested Attached-mesh reset."""

    RECYCLED = "recycled"
    ACTIVE_WORK = "active_work"
    LIFECYCLE_BUSY = "lifecycle_busy"
    PRIOR_TEARDOWN_UNKNOWN = "prior_teardown_unknown"
    PROC_STOP_TIMED_OUT = "proc_stop_timed_out"
    PROC_STOP_FAILED = "proc_stop_failed"
    OVERALL_TIMED_OUT = "overall_timed_out"


@dataclass(frozen=True)
class RecycleOutcome:
    """Structured recycle result for HTTP, node and CLI callers."""

    status: RecycleStatus
    detail: str
    retryable: bool = False
    already_recycled: bool = False

    @property
    def ok(self) -> bool:
        return self.status is RecycleStatus.RECYCLED

    def __bool__(self) -> bool:
        return self.ok

    def as_dict(self) -> dict[str, object]:
        return {
            "ok": self.ok,
            "status": self.status.value,
            "retryable": self.retryable,
            "detail": self.detail,
        }


def recycle_detailed(
    handle: Any,
    retire_completed: Callable[[], None],
    evict_completed: Callable[[], None],
) -> RecycleOutcome:
    """Run the recycle transaction, bounded (``deadline_s``) only on an event-loop thread.

    With no running loop (the HTTP route's executor, cli/cluster_smoke) it runs inline.
    A reset that starts once the driver is exiting sends nothing (driver_exit).
    """
    driver_exit.refuse_new_call()
    limit = deadline_s(handle)
    try:
        outcome = cast(
            RecycleOutcome,
            mesh_helpers.run_blocking_off_loop(
                lambda: recycle_detailed_impl(
                    handle, retire_completed, evict_completed),
                limit,
                "dgxm-recycle",
            ),
        )
        if outcome.ok:  # its models went with its processes; another attached fleet keeps its own
            residency_doors.announce(residency_doors.UNLOADED, handle)
        return outcome
    except TimeoutError:
        log.error("recycle did not finish within %g s; the proc stop may have hung, "
                  "and the retained pool may still be alive", limit)
        return RecycleOutcome(
            RecycleStatus.OVERALL_TIMED_OUT,
            f"recycle did not finish within {limit:g} s; process state is unknown "
            "and the retained pool may still be alive",
        )


_RECYCLE_DEADLINE = threading.local()


@contextmanager
def recycle_deadline(deadline: float | None) -> Iterator[None]:
    """Bound pre-teardown waits and refuse starting teardown after ``deadline``."""
    previous = getattr(_RECYCLE_DEADLINE, "value", None)
    _RECYCLE_DEADLINE.value = deadline
    try:
        yield
    finally:
        _RECYCLE_DEADLINE.value = previous


def current_recycle_deadline() -> float | None:
    """Monotonic recycle start deadline on this thread, or None."""
    return getattr(_RECYCLE_DEADLINE, "value", None)


def _deadline_expired(deadline: float | None) -> bool:
    return deadline is not None and time.monotonic() >= deadline


def _timed_out_before_teardown() -> RecycleOutcome:
    return _blocked(
        RecycleStatus.LIFECYCLE_BUSY,
        "clear request ran out of time before teardown started; nothing was stopped",
    )


def _blocked(status: RecycleStatus, detail: str, cause: object = None, *,
             retryable: bool = False, waiting: bool = False) -> RecycleOutcome:
    """A Reset that stopped nothing, logged in the words its reply carries, then what blocked it."""
    (log.warning if waiting else log.error)("%s%s", detail, f" ({cause})" if cause else "")
    return RecycleOutcome(status, detail, retryable=retryable)


def _restart_reading(handle: Any) -> Any:
    """Every Worker loop's id against the id this driver dialed, for a live fleet only, or None.

    Read before any lock (restart_evidence): a Reset holds the deliberate-teardown
    token from its first step, so no supervision event records the death a
    restart left, and only this reading can.
    """
    try:
        if mesh_safety.coherent_lifecycle_verdict(handle, RuntimeError) != "live":
            return None
    except (AttributeError, RuntimeError):
        return None
    return restart_evidence.read(handle)


def _timed_out(handle: Any, retire_completed: Callable[[], None]) -> RecycleOutcome:
    """After the lock: a stop that timed out after a death, or whose loops have all moved
    since (restart_evidence.retag), is released on the proof; any other is named."""
    if mesh_liveness.try_release(handle):
        retire_completed()
        return RecycleOutcome(
            RecycleStatus.RECYCLED,
            "Attached mesh reset; the stop timed out, and every host shows the old "
            "actor processes gone")
    return RecycleOutcome(
        RecycleStatus.PROC_STOP_TIMED_OUT,
        "ProcMesh stop timed out; process state is unknown and the retained pool may "
        f"still be alive. {mesh_teardown.block_cause_sentence(handle)}"
        f"{mesh_teardown.last_check_text(handle)}")


def recycle_detailed_impl(
    handle: Any,
    retire_completed: Callable[[], None],
    evict_completed: Callable[[], None],
    lock_timeout_s: float = LOCK_WAIT_S,
) -> RecycleOutcome:
    """Stop a fleet once, preserving unknown ownership and busy work."""

    # Do not use shutdown(): it raises on a failed stop instead of returning a
    # RecycleOutcome, and never retires an already-reset handle. shutdown() and
    # this function both stop local procs and leave the hosts untouched while
    # the arena and NCCL port are released.
    from .mesh_session import (
        ConcurrentRenderSessionError,
        require_mutation_authority,
    )

    # A KSampler Pipeline's cleanup after a refused quote holds no lock through
    # most of its steps, so the checks below would each name one of them; until
    # the stop's outcome it is the start of that stop (reconcile_running.PipelineAbort).
    if reconcile_running.abort_stopping(handle):
        return _blocked(RecycleStatus.LIFECYCLE_BUSY,
                        f"recycle is blocked: {mesh_teardown.cleanup_running_sentence(handle)}",
                        "a KSampler Pipeline's cleanup after a refused quote", retryable=True, waiting=True)
    if held := reconcile_running.unfinished_abort(handle):
        return _blocked(RecycleStatus.ACTIVE_WORK, f"recycle is blocked: {held}")
    # Before the lifecycle lock (mesh_liveness.try_release says why). On a
    # release the already-reset branch below answers RECYCLED and retires the
    # handle, so a reset gets the same repair a render gets.
    deadline = current_recycle_deadline()
    if _deadline_expired(deadline):
        return _timed_out_before_teardown()
    mesh_liveness.try_release(handle)
    if _deadline_expired(deadline):
        return _timed_out_before_teardown()
    moves = _restart_reading(handle)  # also before the lock: it asks every host
    if _deadline_expired(deadline):
        return _timed_out_before_teardown()
    cancel_landing.wait_for_landing(handle)  # an interrupt on its way: wait for it, holding no lock
    if _deadline_expired(deadline):
        return _timed_out_before_teardown()

    stopped, stop_attempted = False, False  # stopped is set only after .get()
    stop_outcome: RecycleOutcome | None = None
    effective_lock_timeout = lock_timeout_s
    if deadline is not None:
        remaining = deadline - time.monotonic()
        if remaining <= 0.0:
            return _timed_out_before_teardown()
        effective_lock_timeout = min(lock_timeout_s, remaining)
    lock_scope = mesh_setup.lifecycle_lock(handle, "recycle", effective_lock_timeout)
    entered = False
    try:
        lock_scope.__enter__()
        entered = True
        driver_exit.refuse_new_call()  # a reset that waited for the lock: no teardown, no stop
        mesh_setup.require_no_sample_leases(
            handle, "reset the Attached mesh", allow_abandoned=True)
        require_mutation_authority(handle, "reset the Attached mesh")
        if getattr(handle, "teardown_complete", False):
            # Already stopped (a panel retry after an interrupted end(), or a
            # liveness release): never stop dead procs again; retire the handle.
            retire_completed()
            return RecycleOutcome(
                RecycleStatus.RECYCLED,
                "Attached mesh was already reset; actor processes are stopped",
                already_recycled=True,
            )
        if _deadline_expired(deadline):
            return _timed_out_before_teardown()
        blocked = getattr(handle, "replacement_blocked", None)
        try:
            retrying_blocked = mesh_teardown.prepare_stop_attempt(handle, "recycle")
        except mesh_safety.PriorTeardownUnknownError as exc:
            if mesh_teardown.cleanup_running(handle):
                return _blocked(RecycleStatus.PRIOR_TEARDOWN_UNKNOWN,
                                f"recycle is blocked: {mesh_teardown.cleanup_running_sentence(handle)}",
                                exc, waiting=True)
            return _blocked(RecycleStatus.PRIOR_TEARDOWN_UNKNOWN,
                            f"{exc}. {mesh_teardown.block_cause_sentence(handle)}")
        if handle.defunct and not retrying_blocked:
            # Defunct without confirmed teardown cannot safely be re-stopped.
            return _blocked(
                RecycleStatus.PRIOR_TEARDOWN_UNKNOWN,
                "recycle is blocked because this defunct fleet has no confirmed "
                f"teardown outcome. {mesh_teardown.block_cause_sentence(handle)}",
            )
        # Every loop on a new id: the actors died with their loops. Record it,
        # so the stop ends on the liveness proof, and give the group teardown,
        # which no actor can answer, the restart heal's short bound.
        restart_evidence.record_death(handle, moves)
        group_s = (_restart_group_bound_s() if restart_evidence.every_loop_moved(moves)
                   else GROUP_TEARDOWN_S)
        if _deadline_expired(deadline):
            return _timed_out_before_teardown()

        # begin() stays inside the try so every published token reaches end().
        try:
            mesh_safety.begin_deliberate_teardown(id(handle))
            if retrying_blocked:
                log.info(
                    "retrying explicit ProcMesh cleanup after prior failure: %s",
                    blocked,
                )
            if handle.setup_key is not None:
                # Keep the handle DIRTY until the ProcMesh stop is confirmed.
                handle.setup_cleanup_state = mesh_setup.cleanup_in_progress(
                    getattr(handle, "setup_generation", 0),
                    "recycle group teardown", group_s)
                handle.setup_key = None
                # The stop below frees every weight, so the workers skip their
                # model unload: comfy copies a loaded model to host RAM before
                # dropping it, needlessly delaying process exit.
                try:
                    handle.workers.teardown_group.call(release_models=False).get(timeout=group_s)
                except Exception as exc:
                    log.warning("NCCL teardown on recycle did not complete; stopping the procs anyway: %r", exc)
                except BaseException as exc:
                    handle.setup_cleanup_state = mesh_setup.cleanup_failure(
                        getattr(handle, "setup_generation", 0),
                        "recycle group teardown", group_s, exc)
                    raise
            try:
                stop_attempted = True
                mesh_teardown.enter_stop_boundary(handle, retrying_blocked)
                mesh_teardown.stop_with_reason(
                    handle, "dgx-monarch recycle", mesh_teardown.proc_stop_bound_s())
                stopped = True
            except TimeoutError as exc:
                log.error("proc stop on recycle timed out: %r", exc)
                mesh_teardown.publish_stop_failure(
                    handle, mesh_factory.safe_failure_evidence(exc), exc)
                stop_outcome = RecycleOutcome(
                    RecycleStatus.PROC_STOP_TIMED_OUT,
                    "ProcMesh stop timed out; process state is unknown and the "
                    "retained pool may still be alive",
                )
            except Exception as exc:
                # A failed acknowledgement leaves process ownership unknown.
                log.error("proc stop on recycle failed: %r", exc)
                mesh_teardown.publish_stop_failure(
                    handle, mesh_factory.safe_failure_evidence(exc), exc)
                stop_outcome = RecycleOutcome(
                    RecycleStatus.PROC_STOP_FAILED,
                    "ProcMesh stop failed without a confirmed outcome; process "
                    "state is unknown and the retained pool may still be alive",
                )
        finally:
            # Publish under handle.lock before clearing the token; never certify
            # an interrupted handoff.
            mesh_teardown.publish_stop_outcome(
                handle, stopped, stop_attempted,
                "recycle interrupted during the proc stop; process state unknown")
            mesh_safety.end_deliberate_teardown(
                id(handle), stop_confirmed=stopped)
        handle.defunct = True
    except ConcurrentRenderSessionError as exc:
        return _blocked(
            RecycleStatus.ACTIVE_WORK,
            "recycle is blocked while a render session owns the mesh; wait "
            "for it to finish or cancel cleanly, then retry",
            exc, retryable=True,
        )
    except mesh_setup.SampleResultBusyError as exc:
        return _blocked(
            RecycleStatus.ACTIVE_WORK,
            cancel_landing.still_landing_text(handle) or
            "recycle is blocked by active sample/result ownership; wait for "
            "the render or result read to settle, or cancel cleanly, then retry",
            exc, retryable=True,
        )
    except mesh_setup.LifecycleBusyError as exc:
        if mesh_teardown.cleanup_running(handle):  # the reconcile holds the lock across its stop
            return _blocked(RecycleStatus.LIFECYCLE_BUSY,
                            f"recycle is blocked: {mesh_teardown.cleanup_running_sentence(handle)}",
                            exc, retryable=True, waiting=True)
        return _blocked(
            RecycleStatus.LIFECYCLE_BUSY,
            "recycle is blocked by another mesh lifecycle transition; wait "
            "for that transition to settle, then retry",
            exc, retryable=True,
        )
    finally:
        owned = getattr(handle.lock, "_is_owned", lambda: False)
        if entered or owned():
            lock_scope.__exit__(None, None, None)

    if stopped:
        evict_completed()
        log.info("mesh recycled: actor processes stopped; retained pool returned to the OS")
        return RecycleOutcome(
            RecycleStatus.RECYCLED,
            "Attached mesh reset; actor processes stopped; retained pool returned to the OS",
        )
    if stop_outcome is None:
        raise RuntimeError("recycle ended without a ProcMesh stop outcome")
    if stop_outcome.status is RecycleStatus.PROC_STOP_TIMED_OUT:
        return _timed_out(handle, retire_completed)
    return stop_outcome
