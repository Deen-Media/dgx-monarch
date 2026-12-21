"""Coordinate FSDP ModelStore transitions before any in-place weight write or reload.

Every rank in a multi-rank FSDP fleet enters ``ModelStore.ensure(..., fsdp_launch=True)``
in lockstep for the same slot. One 1-word ``int32`` MIN all-reduce aligns all ranks
across reuse (2), verified in-place swap (1), fresh load/reload (0), refusal (-1),
and cancellation (-2) before any rank mutates live weights or enters a solo FSDP
reload collective.
"""
from __future__ import annotations

import threading
from collections.abc import Iterator
from contextlib import contextmanager

from ..log import get_logger
from . import partial_load_guard

log = get_logger(__name__)

PLAN_CANCELLED = partial_load_guard.CANCELLED
PLAN_REFUSE = partial_load_guard.PREPARE_FAILED
PLAN_RELOAD = 0
PLAN_SWAP = 1
PLAN_REUSE = 2

# Render lifetime: thread-local active FSDP load coordinator cleared when the ModelStore.ensure scope exits.
_ACTIVE_PLAN = threading.local()


class CoordinatedReload(Exception):
    """Raised before swap writes when a peer requires a coordinated fresh reload."""


class FsdpLoadCoordinator:
    """One-shot coordinator for a single ``ModelStore.ensure`` call under FSDP."""

    def __init__(self, active: bool) -> None:
        self.active = bool(active)
        self.voted = False
        self.failed = False
        self._vote_error: BaseException | None = None
        self.verdict: int | None = None

    def __enter__(self) -> FsdpLoadCoordinator:
        return self

    def __exit__(self, _exc_type, exc: BaseException | None, _tb) -> None:
        if exc is not None:
            self.vote_failure(exc)

    def vote(self, local_plan: int) -> int:
        if not self.active:
            return local_plan
        if self.failed:
            if self._vote_error is not None:
                raise self._vote_error
            raise RuntimeError("FSDP load plan collective failed")
        if self.voted:
            if self.verdict is None:
                raise RuntimeError("FSDP load plan vote incomplete")
            return self.verdict
        self.voted = True
        try:
            self.verdict = partial_load_guard.fsdp_plan_verdict(local_plan)
        except BaseException as exc:
            self.failed = True
            self._vote_error = exc
            raise
        return self.verdict

    def require_proceed(self, local_plan: int) -> int:
        verdict = self.vote(local_plan)
        if verdict == PLAN_CANCELLED:
            partial_load_guard.raise_cancelled()
        if verdict == PLAN_REFUSE:
            partial_load_guard.raise_peer_failed()
        return verdict

    def before_swap_write(self) -> None:
        verdict = self.require_proceed(PLAN_SWAP)
        if verdict == PLAN_RELOAD:
            raise CoordinatedReload(
                "a peer rank requires a coordinated FSDP reload before swap writes"
            )

    def swap_committed(self) -> bool:
        return self.active and self.voted and not self.failed and self.verdict is not None and self.verdict >= PLAN_SWAP

    def nonterminal_vote_completed(self) -> bool:
        """True when this coordinator crossed a nonterminal collective vote (reload/swap/reuse)."""
        return (
            self.active
            and self.voted
            and not self.failed
            and self.verdict is not None
            and self.verdict >= PLAN_RELOAD
        )

    def must_propagate(self) -> bool:
        """True when swap fallback to fresh reload is prohibited (committed swap or failed collective)."""
        return self.active and (self.failed or self.swap_committed())

    def vote_failure(self, exc: BaseException) -> None:
        if not self.active or self.voted or self.failed:
            return
        from ..error_utils import (
            failure_summary,
            raise_with_distinct_cause,
            reconcile_error,
            safe_call,
        )
        from .sampling import RenderCancelledError

        plan = PLAN_CANCELLED if isinstance(exc, RenderCancelledError) else PLAN_REFUSE
        try:
            self.vote(plan)
        except BaseException as vote_error:
            safe_call(
                log.warning,
                "FSDP load plan failure vote did not cross (%s); peers may wait on group timeout",
                failure_summary(vote_error),
            )
            strongest, cause = reconcile_error(
                exc, vote_error, "FSDP load plan failure vote failed")
            if strongest is not exc:
                raise_with_distinct_cause(strongest, cause)


@contextmanager
def coordinator_scope(active: bool) -> Iterator[FsdpLoadCoordinator]:
    """Bind one-shot FSDP coordinator ownership across wrapper preflights and ModelStore.ensure.

    Nested scopes reuse the enclosing active coordinator so a preflight or load-path
    exception emits at most one failure/cancel vote at the owning scope boundary.
    """
    existing = getattr(_ACTIVE_PLAN, "current", None)
    if active and isinstance(existing, FsdpLoadCoordinator) and existing.active:
        yield existing
        return
    plan = FsdpLoadCoordinator(active)
    previous = existing
    _ACTIVE_PLAN.current = plan if active else previous
    try:
        with plan:
            yield plan
    finally:
        _ACTIVE_PLAN.current = previous


def vote_unentered_failure(active: bool, exc: BaseException) -> None:
    """Emit one FSDP failure/cancel vote when a rank fails before entering a peer's ensure collective."""
    if not active:
        return
    FsdpLoadCoordinator(True).vote_failure(exc)
