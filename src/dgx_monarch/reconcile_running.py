"""What a refusal says while the supervision reconcile is still stopping a dead fleet.

After a supervision failure (a lost Worker), a stall eviction, or a deliberate
eviction resumed at lease retirement, the driver's reconcile stops the old
fleet on a thread of its own (mesh_helpers._launch_reconcile_thread), holding
the handle's lock across its proc stop. A render queued in that window waits for
the stop, up to its limit (``cleanup_wait``), and a Reset is refused: neither it
nor a ComfyUI restart can help before the stop ends. mesh_teardown's refusals and the Reset's use these words then; the
verdicts and the locks are the stop code's own. A render whose capacity quote
was refused never waits for that stop; the rules for it live here too, the
hand-off of its cleanup to the stop's thread among them, and the record of a
KSampler Pipeline's cleanup after such a refusal, which runs on a thread of
its own and before that stop, and counts as part of it (PipelineAbort). Kept
out of mesh_teardown for its line limit; mesh_teardown re-exports them.
"""
from __future__ import annotations

import threading
import time
import weakref
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any

from .log import get_logger
from .mesh_stop import ACTOR_STOP_S, RECONCILE_GROUP_S, proc_stop_bound_s, reconcile_join_s, shutdown_phases

RECONCILE_STARTED = "_supervision_reconcile_started"
log = get_logger("dgx_monarch.mesh")


def lost_fleet_stop_s() -> float:
    """The lost-Worker WARNING's figure: how long the stop of a fleet with a dead Worker takes at most.

    The reconcile's shutdown runs the group teardown, the actor stop, then the
    proc stop. The WARNING is logged only when the error carries the
    lost-Worker words (worker_box.warn_lost_once), and then the group teardown
    call fails at once on the dead actor (on loopback in the same second the
    render's call failed), so its phase is not counted: the figure is the actor
    stop's cap plus the proc stop's own limit, both read from the stop code,
    about 60 s at the driver's 15 s state limit (105 s at Monarch's 1 min).
    A stalled Worker can still be alive,
    and its group teardown can then wait its whole phase: the refusals' shared
    figure (reconcile_stop_limit_s) counts it.
    """
    return ACTOR_STOP_S + proc_stop_bound_s()


def reconcile_stop_limit_s() -> float:
    """The refusals' figure: the most the reconcile's shutdown phases take, whatever started it.

    The phases the reconcile gives MeshHandle.shutdown (mesh_teardown.reconcile_stop
    passes RECONCILE_GROUP_S and the proc stop's bound): the group teardown's
    wait, the actor stop's cap and the proc stop's bound, read from
    mesh_stop.shutdown_phases, about 90 s at the driver's 15 s state limit
    (135 s at Monarch's 1 min). The group
    phase counts here, since a stall eviction's Worker can still be alive and
    hold its GPU lock, which its group teardown waits for (on one machine a
    stalled Worker's cleanup took 40 s, 30 of them in that wait). Before the
    phases the shutdown waits up to 10 s for the handle's lifecycle lock, only
    while another transition of this handle holds it; when that wait runs out
    the reconcile waits for that transition to end and, if it published
    nothing, runs the shutdown once more (mesh_teardown.reconcile_stop). The
    figure leaves those waits out. The shutdown's margin holds the first, and
    so do reconcile_join_s, the render's wait and cleanup_running's limit.
    """
    group, stop = shutdown_phases(RECONCILE_GROUP_S, proc_stop_bound_s())
    return group + min(ACTOR_STOP_S, stop) + stop


_CALLER = threading.local()


@contextmanager
def caller_does_not_wait() -> Iterator[None]:
    """Run a read-only caller whose call may set off the cleanup without waiting for its stop.

    A render waits for the stop its own call set off, so its error comes once
    the fleet is stopped. A status poll is a read: waiting there held the
    telemetry route for the whole stop, and every `dgxm status` and `dgxm
    doctor` read the busy driver as unreadable.
    """
    previous = getattr(_CALLER, "no_wait", False)
    _CALLER.no_wait = True
    try:
        yield
    finally:
        _CALLER.no_wait = previous


def caller_waits() -> bool:
    """Whether this thread's caller waits for a cleanup its call set off."""
    return not getattr(_CALLER, "no_wait", False)


@contextmanager
def unless_quote_refused(exc: BaseException) -> Iterator[None]:
    """A refused capacity quote never waits for the stop its failure sets off.

    Decided by the error's type, never its words: the quote's refusal names each
    silent rank's error type, a SupervisionError among them, so the render's
    failure hook evicts that fleet. The quote's deadline is the wait it states
    (docs/DESIGN.md), so that stop runs detached, as it does for a caller that
    holds the lifecycle lock, and the next render meets it at its door
    (cleanup_wait). On the pair the refusal came 58.7 s into a render whose
    quote had decided at 12.6 s. When that fleet is already stopping, the hook
    leaves it to that stop (stop_owns_quote_refusal). Any other error waits, as
    before.
    """
    from .capacity_agreement import FleetQuoteUnavailableError

    if not isinstance(exc, FleetQuoteUnavailableError):
        yield
        return
    previous = getattr(_CALLER, "quote_refused", False)
    _CALLER.quote_refused = True
    try:
        with caller_does_not_wait():
            yield
    finally:
        _CALLER.quote_refused = previous


def stop_owns_quote_refusal(handle: Any) -> bool:
    """Whether a refused quote's failure hook leaves this fleet to the stop already running.

    The quote evicts a fleet with a lost Worker first (capacity_agreement.collect
    publishes the failure its price met, without waiting for the stop), so on
    the pair the stop was running, with the Worker's own error, when the refusal
    reached the render's failure hook. The stop takes the fleet's lock before it
    marks its teardown, and a hook that came in that gap waited on the lock for
    the whole stop (46 s). So inside
    unless_quote_refused, and only there, the hook publishes nothing while that
    stop runs: the eviction that started it published the failure once, and the
    stop publishes its outcome. The stop is this fleet's: the eviction stores
    its thread on the fleet's own handle (mesh_helpers._launch_reconcile_thread),
    the hook asks the handle its render dispatched on, a new fleet is a new
    handle with none, and no render dispatches on a handle marked defunct. With
    no stop running, or for any other error, the hook publishes as before.
    """
    thread = getattr(handle, "_supervision_reconcile_thread", None)
    try:
        running = bool(getattr(_CALLER, "quote_refused", False) and thread is not None and thread.is_alive())
    except Exception:
        return False
    if running:
        log.info("the refused quote's fleet is already stopping; that stop publishes its outcome, "
                 "and the refusal goes back now")
    return running


# Each reconcile thread's list of releases a refused render left to it; None once
# it took them. Process lifetime: an entry goes with its thread.
_HANDED: weakref.WeakKeyDictionary[threading.Thread, list[Callable[[], None]] | None] = (
    weakref.WeakKeyDictionary())
_HANDOFF = threading.Lock()  # held to read, add or take an entry, never across a release


def hand_to_stop(handle: Any, exc: BaseException | None, release: Callable[[], None]) -> bool:
    """Leave a refused quote's owner release to its fleet's running stop; whether that stop took it.

    The render's cleanup abandons its prepared sample and closes its render
    session, and both take the fleet's lock, which the stop holds for its whole
    teardown: with the stop held 32 s the refusal came back 32 s late, past the
    quote's 30 s deadline. So for a refused quote, while the stop of the
    fleet the render dispatched on runs (started by the quote itself or by
    the render's failure hook), the stop's thread takes the release and runs it
    once, after its shutdown has let the lock go (release_handed), as the render
    would have. A stop that has ended or already took its releases takes none,
    and the render releases inline, as it does for every other error. A
    reconcile thread that interpreter exit skips (driver_exit.skipped_at_exit)
    runs nothing, and what was left to it goes with the process.
    """
    from .capacity_agreement import FleetQuoteUnavailableError

    if not isinstance(exc, FleetQuoteUnavailableError):
        return False
    stop = getattr(handle, "_supervision_reconcile_thread", None)
    with _HANDOFF:
        if not isinstance(stop, threading.Thread) or not stop.is_alive():
            return False
        handed = _HANDED.setdefault(stop, [])
        if handed is None:
            return False
        handed.append(release)
    return True


def release_handed() -> None:
    """Run, once, every release left to this reconcile thread, and take no more after.

    The thread's end runs this whatever the stop's outcome. The render has
    already returned its refusal, so a release that fails is logged here and the
    next one still runs. When any was left, one line then counts those run and
    those failed, so the log shows that the stop ran them.
    """
    with _HANDOFF:
        handed = _HANDED.get(threading.current_thread()) or []
        _HANDED[threading.current_thread()] = None
    failed = 0
    for release in handed:
        try:
            release()
        except BaseException as exc:
            failed += 1
            log.error("an owner release a refused render left to the fleet's stop failed: %r", exc)
    if handed:
        log.info("the fleet's stop, after letting go of the fleet's lock, ran %d owner release(s) "
                 "a refused render left to it; %d failed", len(handed), failed)


def note_started(handle: Any) -> None:
    """Stamp the reconcile's start on its handle (the thread's first act); never raises."""
    try:
        setattr(handle, RECONCILE_STARTED, time.monotonic())
    except Exception:
        pass


ABORTS = "_pipeline_aborts"  # the handle's PipelineAbort records, from before each prompt thread lets go
_ABORTS_LOCK = threading.Lock()  # a leaf: held only to replace that tuple
# A limit for each render a pipeline's cleanup abandons, not a measurement: its leases and its session go back,
# and the progress receivers of all renders together are joined within one 2 s deadline (nodes/pipeline.py).
ABORT_STEP_S = 5.0


@dataclass(eq=False)
class PipelineAbort:
    """A KSampler Pipeline's cleanup after a refused quote, on a thread of its own (nodes.pipeline_abort).

    It abandons the renders in flight, whose last lease starts the fleet's
    stop, waits for that stop and closes the pipeline's session. ``outcome``
    is "done" once all of that ended, the error's summary when it failed, and
    None while it runs, when it outlived its bound, or when its thread ended
    without a word: only "done" says the cleanup is done. ``owner_state`` and
    ``owner`` are the fleet's render-session owner and this session's token,
    so a reader can see whether the session still holds the fleet.
    """

    renders: int
    thread: threading.Thread | None = None
    started: float = field(default_factory=time.monotonic)
    outcome: str | None = None
    owner_state: Any = None
    owner: Any = None


def pipeline_aborts(handle: Any) -> tuple[PipelineAbort, ...]:
    records = getattr(handle, ABORTS, None)
    return records if isinstance(records, tuple) else ()


def publish_abort(handle: Any, record: PipelineAbort) -> None:
    """Add ``record`` to the handle's, keeping every one not yet done: two never overwrite each other."""
    with _ABORTS_LOCK:
        kept = tuple(other for other in pipeline_aborts(handle) if other.outcome != "done")
        setattr(handle, ABORTS, (*kept, record))


def withdraw_abort(handle: Any, record: PipelineAbort) -> None:
    """Take back the record of a cleanup whose thread never started."""
    with _ABORTS_LOCK:
        setattr(handle, ABORTS, tuple(other for other in pipeline_aborts(handle) if other is not record))


def _abort_ended(record: PipelineAbort) -> bool:
    thread = record.thread
    return thread is not None and thread.ident is not None and not thread.is_alive()


def _abort_bound_s(record: PipelineAbort) -> float:
    return reconcile_join_s() + ABORT_STEP_S * record.renders


def _abort_runs(record: PipelineAbort) -> bool:
    try:
        return bool(record.outcome is None and not _abort_ended(record)
                    and time.monotonic() - record.started <= _abort_bound_s(record))
    except Exception:
        return False


def abort_running(handle: Any) -> bool:
    """Whether a pipeline's cleanup still runs on this fleet: no outcome, its thread not ended, within its bound.

    The bound is the stop's join (reconcile_join_s) and ABORT_STEP_S for each
    render. Published before its thread starts, so it reads as running from
    the hand-over on.
    """
    return any(_abort_runs(record) for record in pipeline_aborts(handle))


def on_cleanup_thread(handle: Any) -> bool:
    """Whether this thread is one of this fleet's cleanups: its stop's, or a pipeline's cleanup.

    Neither waits at a door for the other: the pipeline's cleanup joins the
    stop, so each would wait for the other until its bound.
    """
    current = threading.current_thread()
    return (getattr(handle, "_supervision_reconcile_thread", None) is current
            or any(record.thread is current for record in pipeline_aborts(handle)))


def abort_stopping(handle: Any) -> bool:
    """Whether a pipeline's cleanup runs while the fleet's stop has no outcome yet.

    Until then it is the start of that stop: its renders' leases hold the stop
    back, and the stop runs once it abandoned them. After the stop's outcome
    only its session's close is left, and every reading of the fleet's state
    reads the outcome, as after any stop; the door still waits it out.
    """
    return (abort_running(handle) and not getattr(handle, "teardown_complete", False)
            and not getattr(handle, "replacement_blocked", None))


def _stop_running(handle: Any) -> bool:
    thread = getattr(handle, "_supervision_reconcile_thread", None)
    started = getattr(handle, RECONCILE_STARTED, None)
    try:
        return bool(thread is not None and thread.is_alive() and isinstance(started, float)
                    and time.monotonic() - started <= reconcile_join_s())
    except Exception:
        return False


def cleanup_running(handle: Any) -> bool:
    """Whether the driver is still stopping this handle's fleet; read without a lock.

    True while a KSampler Pipeline's cleanup after a refused quote runs on it
    and the stop has no outcome yet (abort_stopping): its renders' leases hold
    the stop back until it abandons them. True also while the reconcile's
    thread is alive and within reconcile_join_s of its start. A cleanup or
    reconcile alive past its bound is stuck, and the refusals' own words,
    which say so, stand.
    """
    return abort_stopping(handle) or _stop_running(handle)


def running_thread(handle: Any) -> threading.Thread | None:
    """The thread a render at its door waits on now: a pipeline's cleanup while one runs, then the stop.

    Read again for each wait: the stop's thread is published only once a
    pipeline's cleanup let its leases go.
    """
    for record in pipeline_aborts(handle):
        if _abort_runs(record):
            return record.thread
    if _stop_running(handle):
        return getattr(handle, "_supervision_reconcile_thread", None)
    return None


def cleanup_limit_s(handle: Any = None) -> float:
    """The refusals' figure: the stop's own, plus ABORT_STEP_S a render while pipeline cleanups run first."""
    renders = (sum(record.renders for record in pipeline_aborts(handle) if _abort_runs(record))
               if abort_stopping(handle) else 0)
    return reconcile_stop_limit_s() + ABORT_STEP_S * renders


def cleanup_running_sentence(handle: Any = None) -> str:
    """The words while that stop runs. They name no cause: all three causes above start it.

    So the figure is the one that holds for all three, reconcile_stop_limit_s,
    the group teardown's wait included, and while a pipeline's cleanup still
    abandons its renders before that stop, its own steps too (cleanup_limit_s);
    a lost Worker's own WARNING keeps its shorter figure (lost_fleet_stop_s).
    """
    return ("the driver is still stopping the previous Worker fleet; that stop ends within about "
            f"{cleanup_limit_s(handle):.0f} s; try again when it ends")


UNFINISHED_ABORT_REMEDY = "restart ComfyUI only after confirming the old Workers are gone"


def unfinished_abort(handle: Any) -> str:
    """The doors' and the Reset's refusal while such a cleanup holds this fleet, or "": why, then the remedy."""
    why = unfinished_abort_reason(handle)
    return f"{why}; {UNFINISHED_ABORT_REMEDY}" if why else ""


def unfinished_abort_reason(handle: Any) -> str:
    """Why a pipeline's cleanup that is not done keeps this fleet from use or replacement, or "".

    Only "done" says such a cleanup let the fleet go. One that failed, ended
    without a word or outlived its bound holds it while any sample lease
    lives, since the stop waits for them; then, while the stop has no
    outcome, the stop's own words speak; after it, until the cleanup's thread
    has ended and its render session no longer holds the fleet. The doors
    refuse with it (unfinished_abort) and mesh_health reports it: one reading.
    """
    for record in pipeline_aborts(handle):
        if record.outcome == "done" or _abort_runs(record):
            continue
        try:
            leases = str(sum(int(count) for count in dict(getattr(handle, "sample_leases", None) or {}).values()))
            ended = _abort_ended(record)
            let_go = record.owner_state is None or getattr(record.owner_state, "owner", None) is not record.owner
            stopped = bool(getattr(handle, "teardown_complete", False) or getattr(handle, "replacement_blocked", None))
        except Exception:  # unreadable: never read as let go
            leases, ended, let_go, stopped = "an unknown number of", True, False, True
        how = (f"failed ({record.outcome})" if record.outcome is not None else "ended without an outcome"
               if ended else f"has not ended within about {_abort_bound_s(record):.0f} s")
        if leases != "0":
            return (f"a KSampler Pipeline's cleanup after a refused quote {how}, and {leases} sample lease(s) "
                    "still hold this fleet, so its stop waits for them and replacement is unsafe")
        if not stopped or (ended and let_go):
            continue
        return (f"a KSampler Pipeline's cleanup after a refused quote {how}, and the driver cannot confirm that "
                "the cleanup let go of this fleet, so replacement is unsafe")
    return ""


READ_DRAIN_S = 10.0  # how long a cleanup waits for a finished read's job root to retire


def reads_drained(handle: Any) -> bool:
    """Whether this fleet's RDMA read roots retired within READ_DRAIN_S, with no live sample lease.

    A read that outlived its render resumes the cleanup from its own token
    retirement, a moment before its job root retires (rdma_read_job), and does
    not wait for it; the cleanup's first stop meets the root and refuses, so it
    waits the root out and stops the fleet itself (mesh_teardown.reconcile_stop).
    A root that stays (a token never published) or a live lease still refuses.
    """
    from . import driver_exit
    from .rdma_read_job import pending_job_count_for_handle

    deadline = time.monotonic() + READ_DRAIN_S
    while not sum(int(count) for count in dict(getattr(handle, "sample_leases", None) or {}).values()):
        if not pending_job_count_for_handle(handle):
            return True
        if time.monotonic() >= deadline or driver_exit.exiting():
            return False
        time.sleep(0.05)
    return False


def unresolved_refusal(handle: Any) -> str:
    """get_mesh's refusal of a predecessor whose teardown has no known outcome yet."""
    if cleanup_running(handle):
        return f"the previous fleet cannot be replaced yet: {cleanup_running_sentence(handle)}"
    if held := unfinished_abort(handle):
        return f"the previous fleet cannot be replaced: {held}"
    return ("the previous fleet's group or process teardown is unconfirmed "
            "(dirty, in flight, or its outcome was lost); replacement is unsafe. "
            "Reset the Attached mesh; if that reset cannot confirm the stop, restart "
            "ComfyUI only after confirming the old workers are gone")
