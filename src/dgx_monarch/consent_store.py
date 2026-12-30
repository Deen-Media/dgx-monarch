"""Persist consent memos and the standing auto-rescue toggle.

A memo authorizes one bypass for an exact checkpoint identity and narrow
context. A panel or Studio accept persists one. A capacity grant from the
standing auto-rescue toggle or an environment variable produces the same
record, held in process memory and never written here (:func:`headless_memo`),
so its authority ends with the process and every reader sees one memo shape.
The append-only gate ledger records evidence; it cannot authorize a bypass
because revoked grants remain in its history.

Memo keys bind ``dev:ino:size:mtime_ns:ctime_ns`` so replacement and same-size
rewrites invalidate consent. Residency context binds combination and loader
dtype; accuracy context binds combination, topology, world and, for Sol-Attn, the
exact kernels. Full trust context is audit data only: including worker policy would
invalidate a rescue when it changes the residency it authorizes (docs/DESIGN.md 5.9).

Mutations raise ``ConsentStoreError`` on persistence failure so the endpoint
can report HTTP 503. A memo the OS will not let them read is such a failure,
named with its file and the step that clears it. A memo read whole whose bytes
are not a memo holds no grant anyone can honor: the next mutation keeps it as
``<memo>.corrupt-<n>``, logs at ERROR and starts empty, which drops every grant
and so fails safe. Readers treat either as holding no grant and log it once.
The files are private (0600). A directory this module has to make is 0700; one
that exists keeps the mode it has.
Consent never overrides quarantine or converts INCONCLUSIVE to PASS.
"""
from __future__ import annotations

import hashlib
import json
import os
import secrets
import sys
import threading
import time
from collections.abc import Callable, Sequence
from typing import Any

from . import consent_memo_file as memo_file
from . import consent_stack_identity as stack_id
from .consent_memo_file import ConsentStoreError as ConsentStoreError
from .consent_memo_file import MemoSyncError as MemoSyncError
from .consent_memo_file import MemoTimeoutError as MemoTimeoutError
from .consent_memo_file import MemoUndecodableError as MemoUndecodableError
from .consent_memo_file import write_deadline as write_deadline
from .consent_record import ConsentRecord as ConsentRecord
from .log import get_logger

log = get_logger(__name__)

# Fixed path beside family_memo.json, using the same cross-process lock.
# Authorization storage is not operator-relocatable; tests patch this constant.
MEMO_PATH = os.path.expanduser("~/.cache/dgx-monarch/consent_memo.json")
# v2 carries the complete current/legacy artifact join used by API quarantine.
SCHEMA = 2
# FIFO by first insertion: the key granted first is dropped first, and a
# re-grant of a live key keeps that key's place.
CONSENT_LIMIT = 128
# A memo whose checkpoint changed can never match again; drop it once its grant
# is also older than this. Age counts from the grant, not from the file
# change, because nothing watches the file.
STALE_PRUNE_S = 30 * 24 * 3600

_LOCK = threading.Lock()

# Process lifetime, never persisted, bounded like the memo file: one headless
# memo per (memo key, source), so its consent id stays one value across the
# WAIVER row, the certificate row and every dispatch that cites it.
_HEADLESS: dict[tuple[str, str], ConsentRecord] = {}


def file_identity(path: str) -> str:
    """Return file identity that detects replacement and same-size rewrites.

    Tests pin this spelling to ``actor/store_family.file_identity``. Importing
    that module would load torch and Monarch through ``actor.__init__``; this
    driver-side module must remain dependency-light.
    """
    st = os.stat(path)
    return (
        f"{st.st_dev}:{st.st_ino}:{st.st_size}:"
        f"{st.st_mtime_ns}:{st.st_ctime_ns}"
    )


def canonical_context(context: dict[str, Any]) -> str:
    """Serialize finite JSON-native context or fail closed.

    Same rule as the ledger's canonicalizer, copied in four lines rather than
    imported from a private ledger name: a memo key that silently changed
    shape would revoke every consent on the box.
    """
    serialized = json.dumps(
        context, sort_keys=True, separators=(",", ":"), allow_nan=False)
    if json.loads(serialized) != context:
        raise TypeError("consent context must contain only JSON-native values")
    return serialized


def memo_key(kind: str, path: str, context: dict[str, Any],
             lora_paths: Sequence[str] = ()) -> str:
    """Opaque key for one (kind, file identities, narrow context) authorization."""
    return identity_key(
        kind, file_identity(path), context, stack_id.stack_identities(lora_paths, file_identity))


def identity_key(kind: str, identity: str, context: dict[str, Any],
                 lora_identities: Sequence[str] = ()) -> str:
    """Bind the exact file snapshot(s) that the caller inspected."""
    tail = "\x00" + "\x00".join(lora_identities) if lora_identities else ""
    payload = f"{kind}\x00{identity}\x00{canonical_context(context)}{tail}"
    return hashlib.sha256(payload.encode()).hexdigest()[:32]


def record_key(record: ConsentRecord) -> str:
    return identity_key(record.kind, record.file_identity, record.memo_context, record.lora_identities)


def _bound(key: str, raw: object) -> ConsentRecord | None:
    from .consent_kinds import consent_context

    record = ConsentRecord.from_json(raw)
    if (record is None or not record.combo_key
            or record.memo_context.get("combo_key") != record.combo_key
            or len(record.lora_paths) != record.loras
            or len(record.lora_identities) != record.loras):
        return None
    try:
        consent_context(record.kind, **record.memo_context)
        return record if record_key(record) == key else None
    except (TypeError, ValueError, RecursionError):
        return None


def _empty() -> dict[str, Any]:
    return {"schema": SCHEMA, "auto_rescue": False, "auto_clear": False, "consents": {}}


def _decode(raw: object) -> dict[str, Any]:
    """Coerce one decoded file into the in-memory shape, or start over.

    A file whose ``schema`` is absent or not :data:`SCHEMA` is unreadable and
    is replaced on the next write. There is no migration path: consents are
    cheap to re-grant, and a wrong-shaped authorization must never be honored.
    """
    if not isinstance(raw, dict):
        return _empty()
    if raw.get("schema") != SCHEMA:
        seen = (memo_file.file_state(MEMO_PATH), str(raw.get("schema")))
        if _REPORTED["schema"] != seen:
            _REPORTED["schema"] = seen
            log.warning(
                "consent memo %s has schema %r, not %d, so it is ignored; the next write replaces it. "
                "Grant every consent again, and turn the Auto-allow capacity rescue toggle back on if it was on",
                MEMO_PATH, raw.get("schema"), SCHEMA)
        return _empty()
    consents = raw.get("consents")
    return {
        "schema": SCHEMA,
        "auto_rescue": raw.get("auto_rescue") is True,
        "auto_clear": raw.get("auto_clear") is True,  # newer than schema 2: absent is off
        "consents": dict(consents) if isinstance(consents, dict) else {},
    }


# The problem a read-only caller last reported, the file state it was seen on and the
# state of a memo of another schema, so a memo that stays unusable is reported once
# rather than on every lookup.
_REPORTED: dict[str, Any] = {"seen": None, "text": None, "schema": None}


def _load_strict() -> dict[str, Any]:
    """The memo as stored; a missing file is empty. Raises as ``memo_file.load_object`` does."""
    raw = memo_file.load_object(MEMO_PATH, SCHEMA)
    return _empty() if raw is None else _decode(raw)


def _read_unlocked() -> dict[str, Any]:
    """Read the memo for lookup. A memo that cannot be read or decoded holds no grant
    here; the problem is logged at ERROR once per file state and kept for ``memo_problem``."""
    try:
        memo = _load_strict()
    except ConsentStoreError as exc:
        seen = (memo_file.file_state(MEMO_PATH), str(exc))
        if _REPORTED["seen"] != seen:
            _REPORTED["seen"] = seen
            log.error("%s; it holds no grant until it is fixed, and the next grant, revoke or "
                      "toggle %s", exc,
                      "sets it aside and starts an empty memo"
                      if isinstance(exc, MemoUndecodableError) else "is refused")
        _REPORTED["text"] = str(exc)
        return _empty()
    _REPORTED["seen"] = _REPORTED["text"] = None
    return memo


def read() -> dict[str, Any]:
    """The whole memo file. A read failure degrades to empty, never to a grant."""
    memo_file.acquire_thread_lock(_LOCK, memo_file.current_deadline(), MEMO_PATH)
    try:
        return _read_unlocked()
    finally:
        _LOCK.release()


def read_strict() -> dict[str, Any]:
    """The whole memo file, or ``ConsentStoreError`` (``MemoUndecodableError`` for bad bytes)."""
    with _LOCK:
        return _load_strict()


def memo_problem() -> str | None:
    """Why the last read found no memo it could use, or None when it read cleanly."""
    with _LOCK:
        return _REPORTED["text"]


def _set_aside_undecodable(reason: MemoUndecodableError) -> None:
    """Keep undecodable bytes beside the memo and start empty. Caller holds both locks."""
    aside = memo_file.set_aside(MEMO_PATH)
    _REPORTED["seen"] = _REPORTED["text"] = None
    log.error("%s; moved it to %s and started an empty memo, so every earlier grant is gone: "
              "grant each consent again, and turn the standing toggles back on if they were on",
              reason, aside)
    memo_file.fsync_parent(MEMO_PATH)  # after the line: where the bytes went is said even if this fails


def _prune(memo: dict[str, Any]) -> None:
    consents = memo["consents"]
    now = time.time()
    for key, raw in list(consents.items()):
        record = ConsentRecord.from_json(raw)
        if record is None:
            consents.pop(key, None)
            continue
        if now - record.granted_epoch < STALE_PRUNE_S:
            continue
        if not stack_id.current_stack_matches(
            record.path, record.file_identity, record.lora_paths, record.lora_identities, file_identity):
            consents.pop(key, None)
    while len(consents) > CONSENT_LIMIT:
        consents.pop(next(iter(consents)))


def _mutate(apply: Callable[[dict[str, Any]], bool]) -> None:
    """Read, modify and durably replace the memo, or raise ConsentStoreError."""
    deadline = memo_file.current_deadline()
    if memo_file.deadline_exceeded(deadline):
        raise MemoTimeoutError(f"consent memo {MEMO_PATH!r} timed out before writing")
    try:
        os.makedirs(os.path.dirname(MEMO_PATH), mode=0o700, exist_ok=True)
        memo_file.acquire_thread_lock(_LOCK, deadline, MEMO_PATH)
        try:
            lock_fd = -1
            try:
                try:
                    import fcntl
                except ImportError:
                    fcntl = None  # type: ignore[assignment]
                if fcntl is not None:
                    lock_fd = os.open(f"{MEMO_PATH}.lock", os.O_CREAT | os.O_RDWR, 0o600)
                    memo_file.acquire_file_lock(fcntl, lock_fd, deadline, MEMO_PATH)
                try:
                    memo = _load_strict()
                except MemoUndecodableError as exc:
                    # Read whole and not a memo: drop all grants and keep the bytes aside.
                    _set_aside_undecodable(exc)
                    memo = _empty()
                if not apply(memo):
                    return
                _prune(memo)
                if memo_file.deadline_exceeded(deadline):
                    raise MemoTimeoutError(f"consent memo {MEMO_PATH!r} timed out before writing")
                memo_file.write_atomic(MEMO_PATH, memo)
            finally:
                if lock_fd >= 0:
                    active_exc = sys.exc_info()[0]
                    try:
                        os.close(lock_fd)
                    except OSError as close_exc:
                        if active_exc is None:
                            raise
                        log.warning("consent memo lock close failed after error: %s", close_exc)
        finally:
            _LOCK.release()
    except ConsentStoreError:
        raise  # an unreadable memo: its text already names the file and the step
    except (OSError, TypeError, ValueError) as exc:
        raise ConsentStoreError(f"consent memo {MEMO_PATH!r} could not be written: {exc}") from exc


def lookup(kind: str, path: str, context: dict[str, Any], *,
           lora_paths: Sequence[str] = ()) -> ConsentRecord | None:
    """The live authorization for this exact (kind, files, context), or None."""
    try:
        rows = read()["consents"]
        key = memo_key(kind, path, context, lora_paths)
    except MemoTimeoutError:
        raise
    except (OSError, TypeError, ValueError, RecursionError):
        return None
    return _bound(key, rows.get(key))


class GrantChanged(Exception):
    """The authorization changed while the caller was acting on it."""


def new_revision() -> str:
    """Distinguish grants even when an identical refusal reuses its audit ID."""
    return secrets.token_hex(16)


def grant(record: ConsentRecord, key: str) -> ConsentRecord | None:
    """Persist a grant. A versioned accept leaves a concurrent winner intact."""
    existing: ConsentRecord | None = None

    def apply(memo: dict[str, Any]) -> bool:
        nonlocal existing
        raw = record.as_json()
        if record.grant_revision is not None:
            if (_bound(key, raw) is None or not stack_id.current_stack_matches(
                    record.path, record.file_identity, record.lora_paths,
                    record.lora_identities, file_identity)):
                raise GrantChanged
            existing = _bound(key, memo["consents"].get(key))
            if existing is not None:
                return False
        else:
            # A direct write replaces the row, even for callers predating revisions.
            if ConsentRecord.from_json(raw) is None:
                raise ValueError("invalid consent record")
            raw["grant_revision"] = new_revision()
        memo["consents"][key] = raw
        return True

    _mutate(apply)
    return existing


def revoke(key: str) -> bool:
    """Delete one authorization. False when it was already absent."""
    return remove_grant(key)[0]


def remove_grant(
    key: str, *, expected: tuple[str, str | None] | None = None,
) -> tuple[bool, ConsentRecord | None]:
    """Compare and remove once. A key-only request can also clear a malformed row."""
    removed = False
    record: ConsentRecord | None = None

    def apply(memo: dict[str, Any]) -> bool:
        nonlocal removed, record
        rows = memo["consents"]
        if key not in rows:
            return False
        record = _bound(key, rows[key])
        if expected is not None and (record is None or (record.id, record.grant_revision) != expected):
            raise GrantChanged
        del rows[key]
        removed = True
        return True

    try:
        _mutate(apply)
    except MemoSyncError as exc:
        exc.outcome = (removed, record)
        raise
    return removed, record


def revoke_where(match: Callable[[str, ConsentRecord], bool]) -> list[tuple[str, ConsentRecord]]:
    """Delete every authorization ``match`` selects, in one write, and return them.

    The selection reads the memo under the same locks as the write, so a memo that
    cannot be read raises ``ConsentStoreError`` instead of selecting nothing, and an
    undecodable one is set aside (every grant in it is then gone).
    """
    removed: list[tuple[str, ConsentRecord]] = []

    def apply(memo: dict[str, Any]) -> bool:
        for key, raw in list(memo["consents"].items()):
            record = ConsentRecord.from_json(raw)
            if record is not None and match(key, record):
                memo["consents"].pop(key)
                removed.append((key, record))
        return bool(removed)

    try:
        _mutate(apply)
    except MemoSyncError as exc:
        exc.outcome = removed
        raise
    return removed


def list_active(memo: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    """Display rows for the panel's active list, in memo order (oldest first).

    No absolute path and no raw file identity crosses the wire: a row carries
    the artifact name and the opaque key, matching the repo's rule that an
    unauthenticated payload field carries the minimum.
    """
    rows: list[dict[str, Any]] = []
    snapshot = read() if memo is None else memo
    for key, raw in snapshot["consents"].items():
        record = _bound(key, raw)
        if record is None:
            continue
        rows.append({
            "id": record.id, **record.revision_fields(), "key": key,
            "kind": record.kind, "class": record.waiver_class,
            "artifact": record.artifact, "granted_at": record.granted_at,
            "consent_source": record.consent_source,
            # Expose narrow context fields that distinguish grants for one checkpoint:
            # topology/world/kernel for accuracy or loader dtype for residency.
            "context": {name: str(value) for name, value in (record.memo_context or {}).items()
                        if name != "combo_key"},
            "stale": not stack_id.current_stack_matches(
                record.path, record.file_identity, record.lora_paths,
                record.lora_identities, file_identity),
        })
    return rows


def headless_memo(kind: str, path: str, context: dict[str, Any], *, source: str,
                  target_guard: str, waiver_class: str, reason: str,
                  lora_paths: Sequence[str] = ()) -> ConsentRecord:
    """The process memo a headless source grants for this exact question."""
    from .gate_audit_vocab import new_consent_id, waiver_key

    ordered_loras = tuple(str(lp) for lp in lora_paths)
    identity = file_identity(path)
    lora_ids = stack_id.stack_identities(ordered_loras, file_identity)
    slot = (identity_key(kind, identity, context, lora_ids), source)
    with _LOCK:
        record = _HEADLESS.get(slot)
    if record is not None and record.file_identity == identity and record.lora_identities == lora_ids:
        return record
    from .gate_artifacts import UNRESOLVED_SIGNATURES
    from .gate_ledger import artifact_set_signature, artifact_signature

    signatures = [artifact_signature(path), *(artifact_signature(lp) for lp in ordered_loras)]
    if (any(sig in UNRESOLVED_SIGNATURES for sig in signatures)
            or not stack_id.current_stack_matches(path, identity, ordered_loras, lora_ids, file_identity)):
        raise OSError(f"{os.path.basename(path)} has no stable artifact identity")
    artifacts = artifact_set_signature(signatures)
    combo = str(context.get("combo_key", "") or "")
    with _LOCK:
        record = _HEADLESS.get(slot)
        if record is not None and record.file_identity == identity and record.lora_identities == lora_ids:
            return record
        record = ConsentRecord(
            id=new_consent_id(), grant_revision=new_revision(), kind=kind, target_guard=target_guard,
            waiver_class=waiver_class, artifact=os.path.basename(path), path=path,
            file_identity=identity, memo_context=dict(context),
            granted_at=time.strftime("%Y-%m-%d %H:%M:%S"), granted_epoch=time.time(),
            consent_source=source, reason=reason, ledger_key=waiver_key(kind, combo),
            combo_key=combo or None, artifacts=artifacts.current,
            artifacts_legacy=artifacts.legacy, artifacts_legacy_complete=artifacts.legacy_complete,
            unet_name=os.path.basename(path), loras=len(ordered_loras),
            lora_paths=ordered_loras, lora_identities=lora_ids)
        _HEADLESS[slot] = record
        while len(_HEADLESS) > CONSENT_LIMIT:
            _HEADLESS.pop(next(iter(_HEADLESS)))
        return record


def forget_headless() -> None:
    """Drop every process memo (driver teardown, tests)."""
    with _LOCK:
        _HEADLESS.clear()


def standing(flag: str) -> bool:
    """``auto_rescue``, or ``auto_clear``, Always clear and retry (old_model.py)."""
    return read()[flag] is True


def set_standing(flag: str, value: bool) -> None:
    """Write one standing toggle. Raises ConsentStoreError when it did not land."""
    wanted = bool(value)

    def apply(memo: dict[str, Any]) -> bool:
        changed = memo[flag] is not wanted
        memo[flag] = wanted
        return changed

    _mutate(apply)


def auto_rescue() -> bool:
    return standing("auto_rescue")


def set_auto_rescue(value: bool) -> None:
    set_standing("auto_rescue", value)
