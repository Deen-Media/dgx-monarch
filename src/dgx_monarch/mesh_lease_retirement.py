"""Retirement, finalization, and the durable owner handoff of one sample lease."""
from __future__ import annotations

from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from typing import Any

from . import cancel_landing
from .log import get_logger
from .transfer_utils import prefer_error, raise_with_distinct_cause, reconcile_error
from .transfer_utils import safe_note as _safe_note

log = get_logger("dgx_monarch.mesh_lease")  # SetupBoundFuture's channel: these are its methods


def _safe_error(primary: BaseException, *args: Any) -> None:
    try:
        log.error(*args)
    except BaseException as exc:
        _safe_note(primary, "cleanup logging also failed", exc)


@dataclass
class _RetirementPlan:
    state: str
    finalizers: list[Any]
    abandoned: bool = False
    retired: bool = False
    deferred: BaseException | None = None
    deferred_deliberate: bool = False
    detached: bool = False


@dataclass(eq=False)
class _Dispatch:
    render_id: str | None
    generation: int
    handle: Any

    def require_live(self, lease) -> None:
        cancel_landing.require_live_locked(lease, self.render_id, self.generation)
        if not lease._enqueue_started or lease._delivery_claim.get(None) is not self:
            raise RuntimeError("sample lost dispatch ownership")

    def confirm(self, lease, future) -> None:
        self.require_live(lease)
        if future is None or lease.future is not future:
            raise RuntimeError("sample dispatch lost its bound future")


def dispatching(lease) -> bool:
    return isinstance(lease._delivery_claim.get(None), _Dispatch)


def deferring(lease) -> bool:
    return dispatching(lease) or getattr(lease._delivery_claim.get(None), "_defer_delivery", False)


def handle_of(lease):
    return lease._registration[0] if lease._registration is not None else lease.handle


def bind_locked(lease, future) -> None:
    if future is None:
        raise RuntimeError("sample dispatch returned no future")
    owner = lease._delivery_claim.get(None)
    if isinstance(owner, _Dispatch):
        owner.require_live(lease)
    if lease._terminal_state() is not None or lease.future is not None:
        raise RuntimeError("sample authority cannot accept a future")
    lease.future = future


@contextmanager
def dispatch_window(lease, render_id, handle, setup_token):
    """Defer reentrant callbacks to abandonment outside the dispatch lock."""
    generation = setup_token.generation
    if (lease.handle is not handle or lease.generation != generation or lease._registered
            or lease._terminal_state() is not None or lease.future is not None):
        raise RuntimeError("sample dispatch needs fresh authority on this mesh")
    owner = _Dispatch(render_id, generation, handle)
    prepared = lease._cancel_request
    primary = None
    try:
        if lease._delivery_claim.setdefault(None, owner) is not owner:
            raise RuntimeError("sample authority already has a delivery owner")
        yield owner
        owner.require_live(lease)
    except BaseException as exc:
        primary = exc
        try:
            if lease._delivery_claim.get(None) is owner:
                # A registration can fail before the actual admission is pinned.
                if (lease._registered and lease._cancel_admission is None
                        and prepared is not None and prepared.generation is None):
                    prepared.retired = True
                if lease._terminal_state() is not None:
                    lease.future = None
                    if lease._enqueue_started and lease._retirement_plan is not None:
                        lease._retirement_plan.state = "abandoned"
        except BaseException as cleanup:
            _safe_note(primary, "sample dispatch unwinding failed", cleanup)
        raise
    finally:
        try:
            _drop_claim(lease, owner)
        except BaseException as cleanup:
            try:
                _drop_claim(lease, owner)
            except BaseException as retry:
                _safe_note(cleanup, "dispatch claim cleanup retry failed", retry)
            if primary is None:
                raise
            _safe_note(primary, "dispatch claim cleanup failed", cleanup)


def retire(self, state: str) -> None:
    first_error: BaseException | None = None
    error_cause: BaseException | None = None
    try:
        self._retire_and_drain_once(state)
    except BaseException as exc:
        first_error = exc
        try:
            self._retire_and_drain_once(state)
        except BaseException as retry_exc:
            first_error, error_cause = reconcile_error(
                first_error, retry_exc, "sample retirement retry failed")
            _safe_error(first_error,
                        "sample retirement failed twice: %r; retry: %r",
                        exc, retry_exc)
    if first_error is not None:
        raise_with_distinct_cause(first_error, error_cause)


def retire_once(self, state: str) -> None:
    with handle_of(self).lock:
        if self.state != "active" or self.retire_to is not None:
            return
        if self._enqueue_started and dispatching(self):
            state = "abandoned"
        if self._reader_tokens:
            self.retire_to = state
            return
        self._finalize_locked(state)


def finalize_locked(self, state: str) -> None:
    applied_plan: _RetirementPlan | None = None
    try:
        if self._retirement_plan is None:
            self._retirement_plan = self._build_retirement_plan_locked(state)
        applied_plan = self._retirement_plan
        self._apply_retirement_plan_locked()
    except BaseException as primary:
        try:
            if self._retirement_plan is None:
                if applied_plan is None:
                    self._retirement_plan = self._build_retirement_plan_locked(state)
                else:
                    raise
            self._apply_retirement_plan_locked()
        except BaseException as retry:
            winner, cause = reconcile_error(primary, retry, "retirement retry failed")
            raise_with_distinct_cause(winner, cause)
        raise


def build_retirement_plan_locked(self, state: str) -> _RetirementPlan:
    return _RetirementPlan(state, list(self.finalizers))


def _account_locked(self, plan: _RetirementPlan) -> None:
    # Another sample can arrive or retire between attempts. Recompute
    # each outstanding change under the lock. On interruption, inspect
    # the store before giving that lock back to any other sample.
    handle, generation = self._registration or (self.handle, self.generation)
    if self._enqueue_started and dispatching(self):
        plan.state = "abandoned"
    if plan.state == "abandoned" and self._enqueue_started and not plan.abandoned:
        abandoned = handle.abandoned_sample_leases
        target = int(abandoned.get(generation, 0)) + 1
        try:
            abandoned[generation] = target
            plan.abandoned = True
        finally:
            if abandoned.get(generation) == target:
                plan.abandoned = True
    if plan.retired or not self._registered:
        return
    leases = handle.sample_leases
    target = max(0, int(leases.get(generation, 0)) - 1)
    last = not target and not any(int(v) for g, v in leases.items() if g != generation)
    plan.deferred = getattr(handle, "deferred_supervision_error", None) if last else None
    plan.deferred_deliberate = plan.deferred is not None and bool(
        getattr(handle, "_deferred_eviction_deliberate", False))
    try:
        if target:
            leases[generation] = target
        else:
            leases.pop(generation, None)
        plan.retired = True
    finally:
        if leases.get(generation, 0) == target:
            plan.retired = True


def _detach_locked(handle, plan: _RetirementPlan) -> None:
    if plan.deferred is None:
        return
    if not plan.detached:
        if handle.deferred_supervision_error is None or (
                handle.deferred_supervision_error is plan.deferred
                and any(handle.sample_leases.values())):
            # Another last owner already took this error, or a new lease
            # now holds it. We were interrupted before detaching it.
            plan.deferred = None
            plan.deferred_deliberate = False
            return
        if handle.deferred_supervision_error is not plan.deferred:
            return
        try:
            handle.deferred_supervision_error = None
            plan.detached = True
        finally:
            if handle.deferred_supervision_error is None:
                plan.detached = True
    if (plan.deferred_deliberate and handle.deferred_supervision_error is None
            and getattr(handle, "_deferred_eviction_deliberate", False)):
        handle._deferred_eviction_deliberate = False


def apply_retirement_plan_locked(self) -> None:
    plan = self._retirement_plan
    if plan is None:
        return
    try:
        _account_locked(self, plan)
    finally:
        if plan.retired:
            request = self._cancel_admission
            if request is not None:
                # A later request can reuse this ID even if removal of
                # the old entry is interrupted after its lease retired.
                request.retired = True
            cancel_landing.retire_locked(self)
    _detach_locked(handle_of(self), plan)
    self.state = plan.state
    self.retire_to = None
    self._pending_completion = (plan.deferred, plan.finalizers)
    self._pending_deliberate = plan.deferred_deliberate
    self.finalizers = []
    self._registered = False
    self._retirement_plan = None


@contextmanager
def timed_window(handle: Any, timeout: float):
    """Only a caller that got the lifecycle lock can take recovery work."""
    lock = handle.lock
    depth = getattr(lock, "_recursion_count", getattr(lock, "_is_owned", lambda: 0))
    before = depth()
    acquired = None
    with ExitStack() as after_unlock:
        try:
            acquired = lock.acquire(timeout=timeout)
            if acquired:
                after_unlock.enter_context(recovery_window(handle))
            yield acquired
        finally:
            # An interruption may fall before or after a nested acquire.
            if acquired or (acquired is None and depth() > before):
                try:
                    lock.release()
                except BaseException:
                    if depth() > before:
                        lock.release()
                    raise


@contextmanager
def recovery_window(owner: Any):
    """Let publication and helper waits finish before collecting old reads.

    A timed lifecycle wait publishes after acquisition, before any helper
    starts. Setup and publication enter before their lock. Nested scopes
    share the inbox and withdraw after release. Whichever removes a request
    owns its delivery.
    """
    state = getattr(owner, "__dict__", None)
    if state is None:
        yield
        return
    active, inbox = state.setdefault("_read_recovery", (set(), {}))
    ticket = object()
    primary: BaseException | None = None
    try:
        active.add(ticket)
        yield
    except BaseException as exc:
        primary = exc
    finally:
        for _attempt in range(2):
            try:
                active.discard(ticket)
                if not active and inbox:
                    _drain_inbox(inbox)
                break
            except BaseException as exc:
                primary = prefer_error(primary, exc, "read cleanup handoff failed")
    if primary is not None:
        raise primary


def _drain_inbox(inbox) -> None:
    from . import reconcile_running

    error: BaseException | None = None
    with reconcile_running.caller_does_not_wait():
        for key, lease in tuple(inbox.items()):
            try:
                if inbox.pop(key, None) is not None:
                    recover(lease, key)
            except BaseException as exc:
                error = prefer_error(error, exc, "deferred read cleanup failed")
                # The pop may have taken effect. Retry from the snapshot,
                # checking the key and any new owner all over again.
                try:
                    inbox.pop(key, None)
                    recover(lease, key)
                except BaseException as retry:
                    error = prefer_error(error, retry, "deferred read cleanup retry failed")
    if error is not None:
        raise error


def _hand_over(owner, lease, retired_key) -> bool:
    window = getattr(owner, "_read_recovery", None)
    if window is None:
        return False
    active, inbox = window
    # Publish before checking. If the last scope has already left, take
    # this request back unless the departing scope already took it.
    inbox[retired_key] = lease
    return bool(active) or inbox.pop(retired_key, None) is None


def recover(lease, key: object) -> None:
    live = key in lease._reader_tokens
    if not live and not needs_recovery(lease):
        return
    if _hand_over(lease, lease, key) or _hand_over(handle_of(lease), lease, key):
        return
    if live:
        lease.end_read(key)
    else:
        with recovery_window(lease):
            drain_finalization(lease, retired_key=key)


def needs_recovery(self) -> bool:
    return (not self._reader_tokens and (
        self.retire_to is not None or self._retirement_plan is not None
        or self._pending_completion is not None))


def _drop_claim(self, owner: object) -> None:
    if self._delivery_claim.get(None) is owner:
        del self._delivery_claim[None]


def drain_finalization(self, *, retired_key: object | None = None) -> None:
    """Complete one durable terminal handoff, retrying one interruption."""
    owner = object()
    try:
        if retired_key is not None:
            # Shutdown may hold the handle lock while waiting for this
            # collector. Claim atomically before touching that lock, then
            # recheck in case the previous owner finished in the meantime.
            if self._delivery_claim.setdefault(None, owner) is not owner or not needs_recovery(self):
                return
            self._end_read_token(retired_key)
        with handle_of(self).lock:
            self._apply_retirement_plan_locked()
            completion = self._pending_completion
            if completion is None or self._delivery_claim.setdefault(None, owner) is not owner:
                return
        _deliver(self, completion, owner)
    finally:
        # The claim spans callbacks and retries. A nested drain must never
        # clear the outer claim. A failed delivery leaves the ticket intact.
        try:
            _drop_claim(self, owner)
        except BaseException:
            # An interruption can land on either side of the store. Another
            # drain may already have acquired a new claim after the store.
            _drop_claim(self, owner)
            raise


def _deliver(self, completion, owner: object) -> None:
    first_error: BaseException | None = None
    for _attempt in range(2):
        try:
            deferred, callbacks = completion
            batch = list(callbacks)
            error: BaseException | None = None
            try:
                self._complete_finalization(deferred, batch)
            except BaseException as exc:
                error = exc
            delivered = len(batch)
            while True:
                # add_finalizer can append even after the last callback
                # returns. Observe the tail and retire under the same lock.
                with handle_of(self).lock:
                    if self._pending_completion is not completion:
                        break
                    if delivered == len(callbacks):
                        if error is None:
                            self._pending_completion = None
                        elif _attempt == 1:
                            _drop_claim(self, owner)
                        break
                    batch = callbacks[delivered:]
                try:
                    self._run_finalizers(batch)
                except BaseException as exc:
                    error = prefer_error(error, exc, "late sample finalizer failed")
                delivered += len(batch)
            if error is not None:
                raise error
        except BaseException as exc:
            if first_error is None:
                if self._pending_completion is not completion:
                    raise
                first_error = exc
                continue
            prior = first_error
            first_error, cause = reconcile_error(
                first_error, exc, "sample lease completion retry failed")
            _safe_error(first_error,
                        "sample lease completion failed twice: %r; retry: %r",
                        prior, exc)
            raise_with_distinct_cause(first_error, cause)
        if first_error is not None:
            raise first_error
        return


def complete_finalization(self, deferred: BaseException | None,
                          finalizers: list[Any]) -> None:
    strongest: BaseException | None = None
    try:
        self._resume_deferred_supervision(deferred)
    except BaseException as exc:
        strongest = exc
    try:
        self._run_finalizers(finalizers)
    except BaseException as exc:
        strongest = prefer_error(strongest, exc, "sample finalizer cleanup failed")
    if strongest is not None:
        raise strongest


def run_finalizers(finalizers: list[Any]) -> None:
    strongest: BaseException | None = None
    for callback in finalizers:
        for attempt in range(2):
            try:
                callback()
            except BaseException as exc:
                strongest = prefer_error(
                    strongest, exc, "sample lease finalizer failed")
                if attempt == 0:
                    continue
                _safe_error(
                    strongest, "sample lease finalizer failed twice: %r; retry: %r",
                    strongest, exc)
            break
    if strongest is not None:
        raise strongest


def resume_deferred_supervision(self, exc: BaseException | None) -> None:
    if exc is None:
        return
    from .mesh_helpers import (
        mark_defunct_deliberate,
        mark_defunct_on_supervision_failure,
    )

    # A deliberate eviction must resume through the route that made it. The
    # supervision classifier reaches no verdict on a driver-side eviction, so
    # sending one there leaves the handle defunct with no terminal outcome:
    # every later attach and every recycle refuses until ComfyUI restarts.
    if self._pending_deliberate:
        mark_defunct_deliberate(handle_of(self), exc)
        return
    mark_defunct_on_supervision_failure(handle_of(self), exc)
