"""Reset can wait for cancelled renders while their sample leases are live.

Cancellation is addressed to a render ID. The driver also needs the exact
admission of that request: a later sample can have the same setup and ID.
A successful send records driver intent, not a Worker acknowledgement or
proof of completion. Reset always rechecks active work under the mesh lock.
"""
from __future__ import annotations

import time
from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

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

    def bind(self, lease: Any) -> None:
        from .mesh_lease import SetupBoundFuture

        if isinstance(lease, SetupBoundFuture) and lease.handle is self.handle:
            lease._cancel_request = self._cancel_request

    def __call__(self) -> None:
        cancel(self.handle, self._cancel_request.render_id, self)


def admit_locked(lease: Any, render_id: Any) -> None:
    """Publish only a registered admission. The table never owns a future."""
    if type(render_id) is not str or not render_id:
        return
    request = getattr(lease, "_cancel_request", None)
    if request is None or request.render_id != render_id or request.generation is not None:
        request = lease._cancel_request = _Admission(render_id)
    request.generation = lease.generation
    live = getattr(lease.handle, "_cancel_admissions", None)
    if live is None:
        live = lease.handle._cancel_admissions = set()
    live.add(request)


def retire_locked(lease: Any) -> None:
    request = getattr(lease, "_cancel_request", None)
    if request is None:
        return
    live = getattr(lease.handle, "_cancel_admissions", None)
    if live is not None:
        try:
            live.discard(request)
        except BaseException as exc:
            # An interrupted discard can be retried without affecting any
            # other lease. Losing advisory bookkeeping cannot block close.
            live.discard(request)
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


def begin(handle: Any, render_id: str, owner: Any = ...) -> _Attempt | None:
    """Identify the target before sending. Never hold the lock over dispatch."""
    try:
        with _try_lock(handle) as acquired:
            live = getattr(handle, "_cancel_admissions", ())
            matches = [r for r in tuple(live) if not r.retired and r.render_id == render_id]
            # Only a direct call by ID can use the unique current admission.
            # A callback with missing evidence must never inherit a new one.
            if owner is not ...:
                request = getattr(owner, "_cancel_request", None)
                if (request is None or request.render_id != render_id or request.retired
                        or any(other is not request for other in matches)):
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
