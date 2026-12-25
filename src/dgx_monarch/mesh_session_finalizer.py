"""Separate setup lease registration from delivery after the last registration lock."""
from __future__ import annotations

from typing import Any

from . import mesh_lease_retirement as _retirement
from .error_utils import prefer_error, raise_with_distinct_cause


class Delivery:
    """The registering caller owns immediate work. The lease owns pending work."""

    def __init__(self) -> None:
        self.run_now = False
        self.drain_pending = False

    def terminal(self, pending: tuple[BaseException | None, list[Any]] | None, callback: Any) -> None:
        if pending is None:
            self.run_now = True
        elif not any(existing is callback for existing in pending[1]):
            self.drain_pending = True
            pending[1].append(callback)
        elif type(callback) is SessionFinalizer:
            # A lost drain entry can leave this exact hold already registered.
            # The lease's delivery claim arbitrates with an active drain.
            self.drain_pending = True

    def finish(self, lease: Any, callback: Any) -> None:
        if self.run_now:
            lease._run_finalizers([callback])
        if self.drain_pending:
            with _retirement.recovery_window(lease):
                lease._drain_finalization()


class _RegistrationClaim:
    """Defer reentrant lease delivery while a guarded registration holds the lock."""

    _defer_delivery = True


class SessionFinalizer:
    """Keep one callback identity through registration, proof and recovery."""

    def __init__(self, session: Any, hold: object) -> None:
        self.session = session
        self.hold = hold
        self.delivery: Delivery | None = None

    def __call__(self) -> None:
        # Retirement can also reenter after the live callback was appended.
        delivery = self.delivery
        if delivery is not None:
            delivery.run_now = True
            return
        self.session._finish_hold(self.hold)

    def register(self, lease: Any, guard: Any) -> None:
        if not guard:
            lease.add_finalizer(self)
            return
        delivery = Delivery()
        claim = _RegistrationClaim()
        primary = None
        try:
            with guard.hold(_retirement.handle_of(lease).lock):
                try:
                    # Claim before add_finalizer so any reentrant retirement while the
                    # registration guard holds the mesh lock defers every callback
                    # until after unlock without disturbing an active drain claim.
                    lease._delivery_claim.setdefault(None, claim)
                    self.delivery = delivery
                    lease.add_finalizer(self)
                finally:
                    # A later delivery on another thread must see a normal
                    # callback as soon as the guard releases the mesh lock.
                    self.delivery = None
        except BaseException as exc:
            # Cover an interruption at the end of the guarded registration.
            self.delivery = None
            primary = exc
            raise
        finally:
            # A lost registration return, interrupted setdefault, or interrupted
            # unlock can still leave our claim or a pending batch to deliver.
            try:
                owned = False
                try:
                    owned = lease._delivery_claim.get(None) is claim
                    if owned:
                        _retirement._drop_claim(lease, claim)
                except BaseException:
                    owned = owned or lease._delivery_claim.get(None) is claim
                    _retirement._drop_claim(lease, claim)
                    raise
                if owned and (lease._pending_completion is not None or lease._retirement_plan is not None):
                    delivery.drain_pending = True
                delivery.finish(lease, self)
            except BaseException as cleanup:
                if primary is None:
                    raise
                winner = prefer_error(primary, cleanup, "session finalizer delivery failed")
                if winner is not primary:
                    raise_with_distinct_cause(winner, primary)
