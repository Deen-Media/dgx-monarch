"""Agree on opt-in resident checks after compile recovery and before sampling."""
from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager

from ..error_utils import raise_with_distinct_cause, reconcile_error
from . import partial_load_guard


@contextmanager
def agreement(participating: bool) -> Iterator[None]:
    """Cross one result for the whole request, including a split residency.

    The driver requests evidence on the same wire for every rank. A local
    failure, or a slot that cannot produce combined proof, cannot opt out.
    """
    if not participating:
        yield
        return

    from .sampling import RenderCancelledError

    try:
        yield
    except BaseException as primary:
        value = (partial_load_guard.CANCELLED if isinstance(primary, RenderCancelledError)
                 else partial_load_guard.PREPARE_FAILED)
        try:
            partial_load_guard.adoption_verdict(value)
        except BaseException as secondary:
            strongest, cause = reconcile_error(primary, secondary, "adoption vote also failed")
            raise_with_distinct_cause(strongest, cause)
        raise

    # Keep the exchange and peer refusals outside the local failure handler.
    verdict = partial_load_guard.adoption_verdict(1)
    if verdict == partial_load_guard.CANCELLED:
        partial_load_guard.raise_cancelled()
    if verdict != 1:
        partial_load_guard.raise_peer_failed()
