"""Driver endpoints for consent cards and standing rescue.

``GET /dgxm/consents`` returns pending and active consent state (no mesh RPC or
durable writes). Its rows hold basenames and opaque keys only; ``memo_problem``
names the whole path of a consent memo that cannot be read. ``POST /dgxm/consent``
handles accept, dismiss, revoke, auto_rescue, and auto_clear using the recycle
CSRF boundary. Acceptance writes the permanent audit row before the memo;
revocation changes the memo first and records its row best-effort.
"""
from __future__ import annotations

import json
import threading
import time
from typing import Any

from .. import consent_pending, consent_store
from ..consent_claim import claim
from ..consent_record import usable_consent_id
from ..gate_audit_vocab import revoke_row_words, unsynced_words
from ..gate_ledger_withdrawal import NAME_NOT_DURABLE
from ..log import get_logger
from . import consent_standing, old_model_clear, routes
from .consent_ledger_row import record_waiver as record_waiver
from .consent_standing import STANDING_KIND as STANDING_KIND  # re-exported for callers of this module

log = get_logger(__name__)

ACTION = "consent"
MAX_BODY_BYTES = 8192
# Bound ledger writes without refusing normal panel clicks.
RATE_LIMIT_N = 10
RATE_LIMIT_WINDOW_S = 10.0
# Keep bounded filesystem work off the event loop.
_READ_TIMEOUT_S = 5.0
_ACTION_TIMEOUT_S = 20.0
# The ledger refuses a longer reason (gate_audit_vocab.check_text).
REASON_MAX_CHARS = 400
BODY_SOURCES = ("panel", "studio")  # a body's "source"; absent means the panel. A tuple never raises on a list.

# Process lifetime: one token bucket limits writes to the shared ledger.
_RATE: dict[str, float] = {"tokens": float(RATE_LIMIT_N), "t": 0.0}
_RATE_LOCK = threading.Lock()


def _rate_limit_ok(now: float | None = None) -> bool:
    """Monotonic token bucket, process-wide, POSTs only."""
    stamp = time.monotonic() if now is None else now
    with _RATE_LOCK:
        last = _RATE["t"] or stamp
        refill = (stamp - last) * (RATE_LIMIT_N / RATE_LIMIT_WINDOW_S)
        _RATE["tokens"] = min(float(RATE_LIMIT_N), _RATE["tokens"] + max(0.0, refill))
        _RATE["t"] = stamp
        if _RATE["tokens"] < 1.0:
            return False
        _RATE["tokens"] -= 1.0
        return True


def _asks(item: Any) -> Any:
    """A card's or memo's query, and the scoped one an ``unknown`` is asked again under.

    The pair the raising site read (``consent_quarantine.offer_decisions``), so
    a card offered on a load's scope is listed and accepted on that scope, and
    the memo its accept wrote is listed on that scope too.
    """
    from .consent_quarantine import capacity_query

    args = (item.kind, item.combo_key, item.artifacts, item.artifacts_legacy,
            item.artifacts_legacy_complete)
    query = capacity_query(*args, item.capability_context)
    fallback = (capacity_query(*args, item.scope)
                if query is not None and item.capability_context is None
                and item.scope is not None else None)
    return query, fallback


def _live_rows(memo: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Project rows against one quarantine snapshot without mutating state.

    A card or memo whose first read is unknown takes one more scan, under its scope.
    """
    from .consent_quarantine import offer_decisions

    rows: list[tuple[dict[str, Any], Any, bool]] = []
    for card in consent_pending.pending_cards():
        entry = consent_pending.peek_pending(str(card["key"]), str(card["id"]))
        if entry is not None:
            rows.append((card, _asks(entry.descriptor), True))
    for row in consent_store.list_active(memo):
        record = consent_store.ConsentRecord.from_json(memo["consents"].get(row["key"]))
        if record is not None:
            rows.append((row, _asks(record), False))
    asked = [asks for _row, asks, _pending in rows if asks[0] is not None]
    decided = iter(offer_decisions(asked))
    pending_rows: list[dict[str, Any]] = []
    active_rows: list[dict[str, Any]] = []
    for row, asks, is_card in rows:
        if asks[0] is not None and next(decided).state != "clear":
            continue
        if is_card:
            pending_rows.append(row)
            continue
        spec = consent_pending.KIND_SPECS.get(str(row.get("kind", "")))
        row["style"] = spec.style if spec is not None else "capacity"
        active_rows.append(row)
    return pending_rows, active_rows


def consent_state() -> dict[str, Any]:
    """Return cards, active consents, toggle state, and the kind table."""
    memo = consent_store.read()
    pending, active = _live_rows(memo)
    return {
        "t": time.time(),
        "schema": consent_store.SCHEMA,
        "auto_rescue": memo["auto_rescue"] is True,
        "auto_rescue_env": consent_pending.auto_rescue_env(),
        "auto_clear": memo["auto_clear"] is True, "auto_clear_env": old_model_clear.always_env(),
        "pending": pending,
        "active": active,
        # Why the memo read as holding no grant (unreadable or undecodable), or None.
        "memo_problem": consent_store.memo_problem(),
        "kinds": {
            spec.kind: {
                "class": spec.refusal_class,
                "style": spec.style,
                "auto_eligible": spec.auto_eligible,
                "wired": spec.wired,
            }
            for spec in consent_pending.KIND_SPECS.values()
        },
    }


def _reason_for(spec: consent_pending.KindSpec, numbers: str | None) -> str:
    """Return the card's reason, dropping numbers before truncating meaning."""
    if numbers:
        candidate = f"{spec.risk} Measured: {numbers}."
        if len(candidate) <= REASON_MAX_CHARS:
            return candidate
    return spec.risk[:REASON_MAX_CHARS]


def _stamp_for(spec: consent_pending.KindSpec) -> str | None:
    """Return the shared class-K waiver stamp used by rows and render metadata."""
    from .. import accuracy_waiver

    return accuracy_waiver.stamp_text(spec.kind)


def _consent_payload(record: consent_store.ConsentRecord, key: str) -> dict[str, Any]:
    return {
        "id": record.id,
        **record.revision_fields(),
        "key": key,
        "kind": record.kind,
        "class": record.waiver_class,
        "artifact": record.artifact,
        "granted_at": record.granted_at,
        "consent_source": record.consent_source,
    }


def _accept(key: str, pending_id: str, source: str = "panel",
            prompt_id: str | None = None, deadline: float | None = None) -> tuple[int, dict[str, Any]]:
    if deadline is not None and time.monotonic() >= deadline:
        return 503, {"ok": False, "detail": "the request ran out of time, so the consent was not saved"}
    with claim(key, pending_id, prompt_id) as entry:
        if entry is None or entry.key != key or not usable_consent_id(entry.consent_id):
            return 409, {"ok": False, "detail": "no pending consent available for that request; refresh the panel"}
        try:
            with consent_store.write_deadline(deadline):
                return _save(entry, source, deadline)
        except consent_store.GrantChanged:
            consent_pending.take_pending(key, pending_id, expected=entry)
            return 409, {"ok": False,
                         "detail": "the checkpoint or a LoRA file is missing, changed or on a disk mounted again since this question was asked; queue the render again"}
        except OSError as exc:
            return 503, {"ok": False, "detail": f"consent could not be saved: {exc}"}


def _blocked(entry: consent_pending.PendingConsent,
             existing: consent_store.ConsentRecord | None) -> str | None:
    from .consent_quarantine import offer_decisions

    asks = _asks(entry.descriptor)
    if asks[0] is None:
        return None
    decision = offer_decisions([asks])[0]
    if decision.state == "fail":
        consent_pending.take_pending(entry.key, entry.id, expected=entry)
        if existing is not None:
            try:
                revoke_memo_key(entry.key, expected=existing)
            except consent_store.ConsentStoreError as exc:
                log.error("an identity-gate FAIL for %s could not revoke its consent: %s",
                          existing.artifact, exc)
    return None if decision.state == "clear" else decision.reason


def _save(entry: consent_pending.PendingConsent, source: str,
          deadline: float | None = None) -> tuple[int, dict[str, Any]]:
    desc, key = entry.descriptor, entry.key
    spec = consent_pending.KIND_SPECS[desc.kind]
    existing = (consent_store.lookup(desc.kind, desc.path, desc.memo_context, lora_paths=desc.lora_paths)
                if desc.lora_paths else consent_store.lookup(desc.kind, desc.path, desc.memo_context))
    blocked = _blocked(entry, existing)
    if blocked is not None:
        return 409, {"ok": False, "detail": blocked}
    try:
        identity = consent_store.file_identity(desc.path)
        lora_ids = tuple(consent_store.file_identity(lp) for lp in desc.lora_paths)
    except OSError as exc:  # one of the card's own files, not the memo that holds the consents
        raise consent_store.GrantChanged from exc
    if (desc.memo_context.get("combo_key") != desc.combo_key
            or len(desc.lora_paths) != desc.loras
            or consent_store.identity_key(desc.kind, identity, desc.memo_context, lora_ids) != key
            or (desc.file_identity is not None and desc.file_identity != identity)
            or (desc.lora_identities and desc.lora_identities != lora_ids)
            or (existing is not None and consent_store.record_key(existing) != key)):
        raise consent_store.GrantChanged
    if existing is not None:
        consent_pending.take_pending(key, entry.id, expected=entry)
        return 200, {"ok": True, "already": True, "consent": _consent_payload(existing, key)}
    if deadline is not None and time.monotonic() >= deadline:
        return 503, {"ok": False, "detail": "the request ran out of time, so the consent was not saved"}

    consent_id = entry.consent_id
    reason = _reason_for(spec, desc.numbers)
    ledger_key = record_waiver(
        action="grant", kind=desc.kind, target_guard=desc.target_guard, consent_id=consent_id,
        consent_source=source, reason=reason, combo_key=desc.combo_key, artifacts=desc.artifacts,
        memo_context=dict(desc.memo_context), capability_context=desc.capability_context,
        unet_name=desc.unet_name or desc.artifact, file_identity=identity, loras=desc.loras,
        stamp=_stamp_for(spec),
    )
    if ledger_key == NAME_NOT_DURABLE:  # refused all the same: no consent outlives its row
        return 503, {"ok": False, "detail": unsynced_words(
            "the waiver's row", " and the consent was not saved") + ", then click again"}
    if ledger_key is None:
        return 503, {"ok": False,
                     "detail": ("the waiver could not be recorded in the identity-gate ledger, "
                                "so the consent was not saved. The ComfyUI log says why; check that the "
                                "ComfyUI output directory is there and writable, then click again")}
    if deadline is not None and time.monotonic() >= deadline:
        log.warning("consent %s for %s was not saved from the %s: its request ran out of time "
                    "by the time its grant row was written", desc.kind, desc.artifact, source)
        return 503, {"ok": False, "detail": "the request ran out of time, so the consent was not saved"}
    record = consent_store.ConsentRecord(
        id=consent_id, grant_revision=consent_store.new_revision(), kind=desc.kind,
        target_guard=desc.target_guard, waiver_class=spec.refusal_class, artifact=desc.artifact,
        path=desc.path, file_identity=identity, memo_context=dict(desc.memo_context),
        granted_at=time.strftime("%Y-%m-%d %H:%M:%S"), granted_epoch=time.time(),
        consent_source=source, reason=reason, ledger_key=ledger_key, combo_key=desc.combo_key,
        artifacts=desc.artifacts, artifacts_legacy=desc.artifacts_legacy,
        artifacts_legacy_complete=desc.artifacts_legacy_complete,
        capability_context=desc.capability_context, unet_name=desc.unet_name or desc.artifact,
        loras=desc.loras, scope=desc.scope,
        lora_paths=desc.lora_paths, lora_identities=lora_ids,
    )
    # A FAIL may have arrived during audit; never remove a concurrent grant we did not inspect.
    blocked = _blocked(entry, None)
    if blocked is not None:
        return 409, {"ok": False, "detail": blocked}
    if deadline is not None and time.monotonic() >= deadline:
        return 503, {"ok": False, "detail": "the request ran out of time, so the consent was not saved"}
    sync_notice: str | None = None
    try:
        winner = consent_store.grant(record, key)
    except consent_store.MemoSyncError as exc:
        winner = None
        sync_notice = (f"The consent is saved and active, but its file may not survive a power cut "
                       f"({exc}); check the disk that holds the consent memo.")
    consent_pending.take_pending(key, entry.id, expected=entry)
    if winner is not None:
        return 200, {"ok": True, "already": True, "consent": _consent_payload(winner, key)}
    if deadline is not None and time.monotonic() >= deadline:
        log.warning("consent %s for %s committed from the %s after its request timed out; the grant stands%s",
                    desc.kind, desc.artifact, source, f". {sync_notice}" if sync_notice else "")
    return 200, {"ok": True, "consent": _consent_payload(record, key),
                 "ledger": {"recorded": True, "key": ledger_key},
                 **({"notice": sync_notice} if sync_notice else {})}


def _audit_revoke(record: consent_store.ConsentRecord, revoked_by: str) -> str | None:
    """The permanent row for a revoke whose memo removal already landed; ``record_waiver``'s answer."""
    spec = consent_pending.KIND_SPECS.get(record.kind)
    return record_waiver(
        action="revoke",
        kind=record.kind,
        target_guard=record.target_guard or None,
        consent_id=record.id,
        consent_source=record.consent_source,
        reason=record.reason,
        combo_key=record.combo_key or "",
        artifacts=record.artifacts or "",
        memo_context=dict(record.memo_context),
        capability_context=record.capability_context,
        unet_name=record.unet_name or record.artifact,
        file_identity=record.file_identity,
        loras=record.loras,
        revoked_by=revoked_by,
        stamp=_stamp_for(spec) if spec is not None else None,
    )


def _revoke(key: str, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
    try:
        expected: tuple[str, str | None] | None = None
        if "grant_revision" in body:
            identifier, revision = body.get("id"), body.get("grant_revision")
            if not usable_consent_id(identifier) or not isinstance(revision, str) or not revision:
                raise consent_store.GrantChanged
            expected = (identifier, revision)
        elif "id" in body:
            identifier = body.get("id")
            if usable_consent_id(identifier):
                expected = (identifier, None)
            elif not (isinstance(identifier, str) and identifier.startswith("c-")):
                raise consent_store.GrantChanged
        removed, record = consent_store.remove_grant(key, expected=expected)
        sync_notice = None
    except consent_store.MemoSyncError as exc:
        removed, record = exc.outcome
        sync_notice = (f"The consent is revoked, but its saved file may not survive a power cut "
                       f"({exc}); check the disk that holds the consent memo.")
    except consent_store.GrantChanged:
        return 409, {"ok": False, "detail": "the consent changed; refresh the panel before revoking it"}
    except consent_store.ConsentStoreError as exc:
        return 503, {"ok": False, "detail": f"consent could not be revoked: {exc}"}
    notices = [sync_notice] if sync_notice else []
    if record is not None:
        row = _audit_revoke(record, "user")
        if row is None or row == NAME_NOT_DURABLE:
            notices.append(("" if notices else "The consent is revoked. ") + revoke_row_words(
                "it", in_ledger=row == NAME_NOT_DURABLE))
    return 200, {"ok": True, "already": not removed, **({"notice": " ".join(notices)} if notices else {})}


def revoke_memo_key(key: str, *,
                    expected: consent_pending.ConsentGrant | consent_store.ConsentRecord | None = None) -> bool:
    """Revoke one memo with a gate_fail audit row. False when absent or replaced.

    Raises ``ConsentStoreError`` when the memo cannot be read, rather than reading
    it as holding nothing: the grant would come back live once the quarantine lifts.
    """
    if isinstance(expected, consent_pending.ConsentGrant) and expected.key != key:
        return False
    if isinstance(expected, consent_store.ConsentRecord) and consent_store.record_key(expected) != key:
        return False
    identity = (expected.id, expected.grant_revision) if expected is not None else None
    try:
        with consent_store.write_deadline(None):
            _, record = consent_store.remove_grant(key, expected=identity)
    except consent_store.MemoSyncError as exc:
        _, record = exc.outcome
        log.error("revoked consent %s landed on disk but parent sync failed: %s", key, exc)
    except consent_store.GrantChanged:
        return False
    if record is None:
        return False
    _audit_revoke(record, "gate_fail")
    return True


def revoke_for_gate_fail(unet_name: object) -> int:
    """Revoke every rescue consent invalidated by an identity-gate FAIL.

    Match checkpoint name across narrow memo contexts, in one locked read and write
    of the memo. A memo that cannot be read raises ``ConsentStoreError`` to the
    caller, which logs it at ERROR; one whose bytes do not decode is set aside, which
    drops every grant in it. Neither weakens the quarantine the caller applied.
    """
    if not isinstance(unet_name, str) or not unet_name:
        return 0
    try:
        with consent_store.write_deadline(None):
            removed = consent_store.revoke_where(
                lambda _key, record: record.waiver_class == "C" and unet_name in (record.unet_name, record.artifact))
    except consent_store.MemoSyncError as exc:
        removed = exc.outcome
        log.error("gate-fail consent revocation for %s landed on disk but parent sync failed: %s",
                  unet_name, exc)
    for _key, record in removed:
        _audit_revoke(record, "gate_fail")
    return len(removed)


def handle_action(body: dict[str, Any], deadline: float | None = None) -> tuple[int, dict[str, Any]]:
    """One POST, resolved synchronously off the event loop; ``source`` names the caller's interface.

    ``deadline`` (``time.monotonic``) is when the route stops waiting for the answer."""
    action, source = body.get("action"), body.get("source", "panel")
    if source not in BODY_SOURCES:
        return 400, {"ok": False, "detail": "consent source must be panel or studio"}
    if action == "auto_rescue":
        return consent_standing.toggle(body.get("value"), source, deadline)
    if action == "auto_clear":
        return old_model_clear.set_always(body.get("value"), source, deadline=deadline)
    key, pending_id = body.get("key"), body.get("id")
    if not isinstance(key, str) or not key:
        return 400, {"ok": False, "detail": "consent action needs a key"}
    if action == "revoke":
        return _revoke(key, body)
    if not isinstance(pending_id, str) or not pending_id:
        return 400, {"ok": False, "detail": "consent action needs the pending id"}
    # An automatic client names the prompt it queued; the panel and Studio act on a
    # person's click and name none. A named prompt must be the one the card holds.
    prompt_id = body.get("prompt_id")
    if prompt_id is not None and (not isinstance(prompt_id, str) or not prompt_id):
        return 400, {"ok": False, "detail": "a consent prompt_id must be a non-empty string"}
    if action in ("accept", "dismiss") and prompt_id is not None:
        card = consent_pending.peek_pending(key, pending_id)
        if card is not None and card.prompt_id is None:
            return 409, {"ok": False, "detail": (
                "this consent card names no prompt (it was raised where the driver could not tell "
                "which prompt asked), so a request that names one cannot answer it; nothing was "
                "changed, and the card stays for the panel")}
        if card is not None and card.prompt_id != prompt_id:
            return 409, {"ok": False, "detail": (
                "this consent card now belongs to another prompt that asked the same question, "
                "so nothing was changed; the card stays for that prompt")}
    if action == "accept" and old_model_clear.is_clear_card(key, pending_id):
        return old_model_clear.accept(key, pending_id, body, source, deadline=deadline)
    if action == "accept":
        return _accept(key, pending_id, source, prompt_id, deadline=deadline)
    if action == "dismiss":
        # Dismissal removes only the invitation and writes no consent.
        try:
            dismissed = consent_pending.take_pending(key, pending_id, prompt_id, dismiss=True) is not None
        except consent_pending.PromptChanged:
            return 409, {"ok": False, "detail": "the prompt changed before dismissal. The card stays pending"}
        return 200, {"ok": True, "dismissed": dismissed}
    return 400, {"ok": False, "detail": f"unknown consent action {action!r}"}


def register(app: Any, web: Any) -> None:
    """Attach the consent routes to the same PromptServer route table."""

    @app.routes.get("/dgxm/consents")
    async def dgxm_consents(_request):
        try:
            payload = await routes._await_bounded(consent_state, _READ_TIMEOUT_S)
        except TimeoutError:
            return web.json_response(
                {"t": time.time(), "pending": [], "active": [],
                 "consent_error": "TimeoutError"},
                status=503)
        return web.json_response(routes._json_payload(payload))  # strict JSON, as every route

    @app.routes.post("/dgxm/consent")
    async def dgxm_consent(request):
        allowed, detail = routes._action_request_allowed(
            request.headers, request.scheme, ACTION)
        if not allowed:
            log.warning("%s", detail)  # the reply's own words
            raise web.HTTPForbidden(text=detail)
        if not _rate_limit_ok():
            return web.json_response(
                {"ok": False, "detail": "too many consent actions; try again in a moment"},
                status=429)
        length = request.content_length
        if length is not None and length > MAX_BODY_BYTES:
            return web.json_response(
                {"ok": False, "detail": "consent request body too large"}, status=413)
        buf = bytearray()
        while True:
            chunk = await request.content.read(MAX_BODY_BYTES + 1 - len(buf))
            if not chunk:
                break
            buf.extend(chunk)
            if len(buf) > MAX_BODY_BYTES:
                return web.json_response(
                    {"ok": False, "detail": "consent request body too large"}, status=413)
        try:
            body = json.loads(bytes(buf) or b"{}")
        except (ValueError, RecursionError):
            return web.json_response(
                {"ok": False, "detail": "consent request body is not JSON"}, status=400)
        if not isinstance(body, dict):
            return web.json_response(
                {"ok": False, "detail": "consent request body is not an object"}, status=400)
        # Clear and retry runs the recycle route's teardown, so it gets its deadline.
        clears = body.get("action") == "accept" and old_model_clear.is_clear_card(
            body.get("key"), body.get("id"))
        bound = routes._RECYCLE_TIMEOUT_S if clears else _ACTION_TIMEOUT_S
        deadline = time.monotonic() + bound
        try:
            status, payload = await routes._await_bounded(lambda: handle_action(body, deadline), bound)
        except TimeoutError:
            return web.json_response(
                {"ok": False, "detail": "consent action timed out server-side; see driver log"},
                status=503)
        return web.json_response(routes._json_payload(payload), status=status)

    log.info("consent routes registered: /dgxm/consents /dgxm/consent")
