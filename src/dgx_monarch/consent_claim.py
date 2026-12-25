"""Reserve an invitation for one accept without locking out card refreshes."""
from __future__ import annotations

import threading
from collections.abc import Iterator
from contextlib import contextmanager

from . import consent_pending

_LOCK = threading.Lock()
_CLAIMED: set[str] = set()


@contextmanager
def claim(key: str, pending_id: str, prompt_id: str | None) -> Iterator[consent_pending.PendingConsent | None]:
    """Keep competing clicks out across audit and commit, even if the card refreshes."""
    with _LOCK:
        available = key not in _CLAIMED
        if available:
            _CLAIMED.add(key)
    if not available:
        yield None
        return
    try:
        yield consent_pending.peek_pending(key, pending_id, prompt_id)
    finally:
        with _LOCK:
            _CLAIMED.remove(key)
