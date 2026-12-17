"""Reset can wait for cancelled renders while their sample leases are live.

Cancellation is addressed to a render ID. The driver also needs the exact
admission of that request: a later sample can have the same setup and ID.
A successful send records driver intent, not a Worker acknowledgement or
proof of completion. Reset always rechecks active work under the mesh lock.
"""
from __future__ import annotations

import time
import weakref
from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

from . import refusal
from .error_utils import raise_with_distinct_cause, safe_note

LANDING_S = 15.0
NAMED_S = 120.0
_POLL_S = 0.1


@dataclass
class _Attempt:
    started: float
    sent: bool = False


@dataclass(eq=False)
class _Admission:
    render_id: str
    generation: int | None = None
    attempt: _Attempt | None = None
    retired: bool = False
    prepared: weakref.ReferenceType[Any] | None = None
    admitted: tuple[str, int] | None = None


def cancel(handle: Any, render_id: str, owner: Any) -> None:
    """Keep a callback's local identity without changing the Worker request."""
    from . import mesh, mesh_rpc

    dispatch = handle.cancel_sample
    if getattr(dispatch, "__func__", None) is mesh.MeshHandle._cancel_by_id:
        mesh_rpc.cancel_sample(handle, render_id, 10.0, False, mesh.log, owner=owner)
    else:
        dispatch(render_id, wait=False)


class Monitor:
    """A progress callback can fire even before its sample is registered."""

    def __init__(self, handle: Any, render_id: str):
        self.handle = handle
        self._cancel_request = _Admission(render_id)
        self._origin = (handle, render_id, self._cancel_request)

    def bind(self, lease: Any) -> None:
        from .mesh_lease import SetupBoundFuture

        handle, _, stamp = self._origin
        if isinstance(lease, SetupBoundFuture) and lease.handle is handle:
            # The submitter binds before dispatch, but progress can cancel
            # between stores. Until prepared is visible the early callback
            # uses this same stamp. Afterwards it checks the lease as well.
            prepared = weakref.ref(lease) if stamp.prepared is None else None
            lease._cancel_request = stamp
            # Expose a rebind to dispatch without moving the original proof.
            if prepared is not None:
                stamp.prepared = prepared

    def __call__(self) -> None:
        cancel(self.handle, self._cancel_request.render_id, self)


def admit_locked(lease: Any, render_id: Any) -> None:
    """Publish only a registered admission. The table never owns a future."""
    if not lease._registered or lease._terminal_state() is not None or lease._cancel_admission is not None:
        raise RuntimeError("sample lease cannot accept a cancellation admission")
    handle, generation = lease._registration
    if handle is not lease.handle or generation != lease.generation:
        raise RuntimeError("sample lease changed its registered mesh")
    if type(render_id) is not str or not render_id:
        return
    live = getattr(handle, "_cancel_admissions", None)
    request = getattr(lease, "_cancel_request", None)
    if (request is None or request.render_id != render_id or request.generation is not None
            or request.admitted is not None
            or request.retired or (live is not None and request in live)
            or (request.prepared is not None and request.prepared() is not lease)):
        request = lease._cancel_request = _Admission(render_id)
    # A Monitor may later rebind the callback. Retirement owns only this
    # exact object, even if a sibling now uses the very same render ID.
    lease._cancel_admission = request
    request.admitted = (render_id, generation)
    request.generation = generation
    if live is None:
        live = handle._cancel_admissions = set()
    try:
        live.add(request)
        require_live_locked(lease, render_id, generation)
    except BaseException as primary:
        # Reentrant retirement could have removed the entry before add
        # actually stored it. A deferred reader still owns its admission.
        plan = lease._retirement_plan
        if not lease._registered or (plan is not None and plan.retired):
            try:
                _discard(live, request)
            except BaseException as cleanup:
                safe_note(primary, "late cancellation insertion cleanup failed", cleanup)
        raise


def require_live_locked(lease: Any, render_id: Any, generation: int) -> None:
    """Check the actual outgoing identity and the original lease generation."""
    from .mesh_safety import ArtifactBindingError

    stamp = lease._cancel_admission
    handle, registered = lease._registration
    if handle is not lease.handle or registered != generation:
        raise ArtifactBindingError(refusal.refusal(refusal.RefusalClass.PHYSICS, "sample changed its registered mesh." + refusal.BINDING_ALTERNATIVE))
    if type(render_id) is str and render_id and (
        stamp is None or stamp is not lease._cancel_request or stamp.retired
        or type(stamp.render_id) is not str or stamp.render_id != render_id
        or type(stamp.generation) is not int or stamp.generation != generation
        or stamp not in getattr(handle, "_cancel_admissions", ())
    ):
        raise ArtifactBindingError(refusal.refusal(refusal.RefusalClass.PHYSICS, "sample cancellation admission changed." + refusal.BINDING_ALTERNATIVE))
    if (type(lease.generation) is not int or lease.generation != generation
            or not lease._registered or lease._terminal_state() is not None):
        raise ArtifactBindingError(refusal.refusal(refusal.RefusalClass.PHYSICS, "sample lease is no longer active." + refusal.BINDING_ALTERNATIVE))


def retire_locked(lease: Any) -> None:
    request = lease._cancel_admission
    if request is None:
        return
    live = getattr(lease._registration[0], "_cancel_admissions", None)
    if live is not None:
        _discard(live, request)


def _discard(live: set, request: _Admission) -> None:
    if request in live:
        try:
            live.discard(request)
        except BaseException as exc:
            # An interrupted discard can be retried without affecting any
            # other lease. Losing advisory bookkeeping cannot block close.
            try:
                if request in live:
                    live.discard(request)
            except BaseException as retry:
                safe_note(exc, "cancellation discard retry failed", retry)
                raise_with_distinct_cause(exc, retry)
            if not isinstance(exc, Exception):
                raise


@contextmanager
def _try_lock(handle: Any):
    lock = handle.lock
    depth = getattr(lock, "_recursion_count", getattr(lock, "_is_owned", lambda: 0))
    before = depth()
    acquired = None
    try:
        acquired = lock.acquire(blocking=False)
        yield acquired
    finally:
        if acquired or (acquired is None and depth() > before):
            try:
                lock.release()
            except BaseException:
                if depth() > before:
                    lock.release()
                raise


def _owned_request(handle: Any, render_id: str, owner: Any, matches: list[_Admission]) -> _Admission | None:
    """Only the original progress monitor can precede a table entry."""
    from .mesh_lease import SetupBoundFuture

    stamp: _Admission | None
    if isinstance(owner, Monitor):
        original, name, stamp = owner._origin
        if (original is not handle or owner.handle is not handle or name != render_id
                or stamp is not owner._cancel_request or stamp.render_id != render_id or stamp.retired):
            return None
        if stamp.prepared is None:
            return stamp if stamp.admitted is None and stamp.generation is None and not matches else None
        lease = stamp.prepared()
    elif isinstance(owner, SetupBoundFuture):
        lease = owner
        stamp = lease._cancel_admission
    else:
        return None

    if stamp is None or stamp.retired or type(handle.setup_generation) is not int:
        return None
    if lease is not None:
        if (lease.handle is not handle or stamp is not lease._cancel_request
                or (stamp.prepared is not None and stamp.prepared() is not lease)
                or lease._terminal_state() is not None or type(lease.generation) is not int
                or lease.generation != handle.setup_generation):
            return None
        if (isinstance(owner, Monitor) and stamp.admitted is None
                and stamp.generation is None and lease._cancel_admission is None and not matches):
            return stamp
        if stamp is not lease._cancel_admission or not lease._registered or lease._registration is None:
            return None
        registered, generation = lease._registration
        if registered is not handle or generation != lease.generation:
            return None
    # A Monitor may outlive the Python lease. Its exact admission and count
    # still belong to the mesh until retirement, even without a strong owner.
    if (len(matches) != 1 or matches[0] is not stamp or type(stamp.generation) is not int
            or stamp.admitted != (render_id, stamp.generation) or stamp.generation != handle.setup_generation):
        return None
    count = handle.sample_leases.get(stamp.generation, 0)
    return stamp if type(count) is int and count > 0 else None


def begin(handle: Any, render_id: str, owner: Any = ...) -> _Attempt | None:
    """Identify the target before sending. Never hold the lock over dispatch."""
    try:
        with _try_lock(handle) as acquired:
            live = getattr(handle, "_cancel_admissions", ())
            matches = [r for r in tuple(live) if not r.retired and r.render_id == render_id]
            # Only a direct call by ID can use the unique current admission.
            # A callback with missing evidence must never inherit a new one.
            if owner is not ...:
                request = _owned_request(handle, render_id, owner, matches)
                if request is None:
                    return None
            elif len(matches) == 1:
                request = matches[0]
            else:
                return None
            # Completion marks only this attempt. A stale reply cannot
            # replace a newer attempt or follow an ID into another job.
            request.attempt = None
            if not acquired:
                return None
            attempt = _Attempt(time.monotonic())
            request.attempt = attempt
            return attempt
    except Exception:
        return None


def _age(handle: Any) -> float | None:
    """Age of the oldest send if every live lease has its own evidence."""
    try:
        with _try_lock(handle) as acquired:
            if not acquired:
                return None
            live = tuple(r for r in getattr(handle, "_cancel_admissions", ()) if not r.retired)
            if not live or len({r.render_id for r in live}) != len(live):
                return None
            if Counter(r.generation for r in live) != handle.sample_leases:
                return None
            now = time.monotonic()
            age = 0.0
            for request in live:
                attempt = request.attempt
                if request.retired or attempt is None or not attempt.sent or attempt.started > now:
                    return None
                age = max(age, now - attempt.started)
            return age
    except Exception:
        return None


def still_landing_text(handle: Any) -> str | None:
    age = _age(handle)
    if age is None or age > NAMED_S:
        return None
    return (f"recycle is blocked: the interrupt this driver sent {age:.0f} s "
            "ago has not landed yet in driver tracking. A sample lease is still "
            "live. Retry when the render shows it stopped")


def landing(handle: Any) -> bool:
    age = _age(handle)
    return age is not None and age <= LANDING_S


def wait_for_landing(handle: Any) -> bool:
    """Wait outside the mesh lock, even if another cancel renews the advice."""
    from . import driver_exit

    deadline = time.monotonic() + LANDING_S
    waited = False
    while landing(handle) and not driver_exit.exiting():
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        waited = True
        time.sleep(min(_POLL_S, remaining))
    return waited
