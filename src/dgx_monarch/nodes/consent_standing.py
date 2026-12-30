"""The standing auto-rescue toggle behind ``POST /dgxm/consent`` (``action: auto_rescue``).

Turning it on is a grant: its audit row comes first, and a row not written or
not durable changes nothing. Turning it off is a revoke, the safe direction, as
for one consent (``consent_routes._revoke``): the setting goes off first and its
revoke row follows as best it can, so after a failure the ledger can show a
standing grant that nothing honours, never a bypass in force that it calls
revoked. A 200 whose user must know something carries it in ``notice``.
Within one ComfyUI process, changes take turns under one lock; two processes
sharing one cache directory are not serialized. Split from ``consent_routes``
for its line limit.
"""
from __future__ import annotations

import threading
import time
from typing import Any

from .. import consent_pending, consent_store
from ..gate_audit_vocab import revoke_row_words, unsynced_words
from ..gate_ledger_withdrawal import NAME_NOT_DURABLE
from ..log import get_logger

log = get_logger(__name__)

STANDING_KIND = "auto-rescue-standing"
STANDING_COMBO = "standing"
STANDING_REASON = ("Capacity rescue is allowed without asking: when stock residency cannot fit a "
                   "checkpoint, it is loaded slab-resident instead. Every rescue still compares a sample "
                   "of each tensor with the checkpoint, and the gate ledger records each combination it "
                   "rescues.")

# One change at a time across its row and its memo write, so an ON and an OFF
# that overlap cannot leave the bypass on behind a revoke row. Lock order: the
# route takes and releases consent_routes._RATE_LOCK before it runs a change,
# and nothing takes that lock while holding this one. The wait is bounded well
# inside the route's own 20 s (consent_routes._ACTION_TIMEOUT_S), and by the
# route's deadline, so a change whose route gave up while it waited never acts.
# An ON checks the deadline again between its row and its memo, with the same
# margin, and bounds the memo thread and file locks to the route deadline. An
# OFF posted meanwhile waits its turn without a memo deadline so turning rescue
# off still stands if the request timed out waiting on the memo lock.
_LOCK = threading.Lock()
_LOCK_WAIT_S = 5.0
_DEADLINE_MARGIN_S = 1.0


def _row(value: bool, source: str) -> str | None:
    """The standing decision's own audit row, apart from each later rescue's."""
    from . import consent_routes  # its record_waiver, as tests replace it

    return consent_routes.record_waiver(
        action="grant" if value else "revoke", kind=STANDING_KIND, target_guard=None,
        consent_id=consent_pending.new_consent_id(), consent_source=source, reason=STANDING_REASON,
        combo_key=STANDING_COMBO, artifacts="0" * 64, memo_context={"scope": "standing"},
        capability_context=None, unet_name="(every checkpoint)",
        file_identity="(standing authorization, no checkpoint)", loras=0,
        revoked_by="user" if not value else None)


def _save(value: bool, deadline: float | None = None) -> tuple[bool, str | None]:
    """Write the toggle: (whether it now reads ``value``, the store's error or None).

    A pre-replace ``ConsentStoreError`` (including timeout) always reports
    ``False``. Only ``MemoSyncError`` (raised after ``os.replace`` landed)
    re-checks for torn/undecodable bytes; if the replaced file is intact or
    temporarily unreadable after commit, the replacement stands.
    """
    try:
        with consent_store.write_deadline(deadline if value else None):
            consent_store.set_auto_rescue(value)
    except consent_store.MemoSyncError as exc:
        try:
            now = consent_store.read_strict()["auto_rescue"] is True
        except consent_store.MemoUndecodableError:
            now = False
        except consent_store.ConsentStoreError:
            return True, str(exc)
        return now is value, str(exc)
    except consent_store.ConsentStoreError as exc:
        return False, str(exc)
    return True, None


def _late(deadline: float | None, margin: float = 0.0) -> bool:
    return deadline is not None and time.monotonic() > deadline - margin


def _change(value: bool, source: str, deadline: float | None) -> tuple[int, dict[str, Any]]:
    if value:
        standing = _row(True, source)  # a grant is refused unless its row is durable
        if standing is None:
            return 503, {"ok": False, "detail": (
                "the standing authorization could not be recorded in the identity-gate ledger, so the toggle "
                "did not change. The ComfyUI log says why; check that the ComfyUI output directory is there and writable")}
        if standing == NAME_NOT_DURABLE:
            return 503, {"ok": False, "detail": unsynced_words(
                "the standing authorization's row", " and the toggle did not change")}
        # The row can wait on the ledger's lock past the route's answer: an ON
        # the user was told timed out must not turn rescue on afterwards.
        if _late(deadline, _DEADLINE_MARGIN_S):
            log.warning("auto-rescue on capacity was not turned on from the %s: its request ran out of time "
                        "by the time its grant row was written, so the toggle did not change, and the ledger shows "
                        "a standing grant that nothing honours, the safe direction", source)
            return 503, {"ok": False, "detail": "the request ran out of time, so the toggle did not change"}
    took, unsaved = _save(value, deadline)
    if not took:
        return 503, {"ok": False, "detail": f"the toggle could not be saved and did not change: {unsaved}"}
    told = [] if unsaved is None else [
        f"The toggle is {'on' if value else 'off'} now, but its saved setting may not survive a power cut "
        f"({unsaved}); check the disk that holds the consent memo."]
    if not value and (row := _row(False, source)) in (None, NAME_NOT_DURABLE):
        told = (told or ["The toggle is off."]) + [
            revoke_row_words("the standing authorization", in_ledger=row == NAME_NOT_DURABLE)]
    # Enabling clears open eligible cards; later rescues still write per-load
    # rows. Class K is never eligible. Disabling revokes nothing.
    cleared = consent_pending.clear_auto_eligible() if value else 0
    log.info("auto-rescue on capacity set to %s from the %s (%d card(s) cleared)", value, source, cleared)
    return 200, {"ok": True, "auto_rescue": value, "cleared": cleared, **({"notice": " ".join(told)} if told else {})}


def toggle(value: object, source: str = "panel", deadline: float | None = None) -> tuple[int, dict[str, Any]]:
    """Set the standing toggle from the panel (Studio has no control for it).

    ``deadline`` is the route's own, on ``time.monotonic``."""
    if not isinstance(value, bool):
        return 400, {"ok": False, "detail": "auto_rescue needs a boolean value"}
    wait = _LOCK_WAIT_S if deadline is None else min(
        _LOCK_WAIT_S, deadline - time.monotonic() - _DEADLINE_MARGIN_S)
    if wait <= 0:  # the route has given up, or is about to: its answer already went out
        return 503, {"ok": False, "detail": "the request ran out of time before it started, so nothing was changed"}
    if not _LOCK.acquire(timeout=wait):
        return 503, {"ok": False, "detail": ("another change to this setting is under way, so nothing was "
                                             "changed; try again in a moment")}
    try:
        status, payload = _change(value, source, deadline)
    finally:
        _LOCK.release()
    if status == 200 and _late(deadline):  # an OFF stands (the safe direction); the route answered already
        log.warning("auto-rescue on capacity set to %s from the %s after its request timed out; the change "
                    "stands%s", value, source, f". {payload['notice']}" if "notice" in payload else "")
    return status, payload
