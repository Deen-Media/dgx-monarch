"""Recover an implicit sample lease if dispatch cannot return it to the caller."""
from __future__ import annotations

from .error_utils import safe_note
from .mesh_lease import SetupBoundFuture


def abandon_unreturned(lease: SetupBoundFuture | None, supplied: SetupBoundFuture | None,
                       primary: BaseException) -> None:
    """A caller with prepared authority still owns it on a close interruption.

    Otherwise the public wrapper is the last owner. Dispatch may already
    have retired the lease, or its one-shot close may have failed after a
    successful send. Use normal reader deferral and marked-send accounting.
    """
    if supplied is not None or lease is None:
        return
    # The cleanup call itself can be interrupted before entering the lease.
    for _attempt in range(2):
        try:
            if lease._registered or lease._pending_completion is not None:
                lease.abandon_after_dispatch(primary)
            return
        except BaseException as cleanup:
            safe_note(primary, "unreturned sample lease cleanup failed", cleanup)
