"""Consent kinds, volatile pending invitations, and panel cards.

Comfy cannot pause an active render, so a consent point fails with a typed
refusal while the driver publishes a card. Python defines the complete card;
the browser only renders it. Pending invitations remain process-local and are
never persisted. Durable grants live in the memo; the ledger records audit
evidence.

Resolution checks an exact memo, then an eligible standing auto-rescue, then
the kind-specific environment fallback. A capacity grant from either headless
source is the same memo record a panel accept persists, held for the process
(``consent_store.headless_memo``); a class-K environment grant stays a fresh
grant per dispatch. The bypass site still writes the required audit row.
"""
from __future__ import annotations

import os
import secrets
import threading
import time
from collections import OrderedDict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, fields, replace
from typing import Any

from . import accuracy_waiver, consent_publication, consent_store
from .consent_descriptor import KIND_CLEAR_RETRY
from .consent_kinds import KIND_SPECS, KindSpec, consent_context, numbers_from_measured
from .consent_publication import PromptChanged as PromptChanged
from .consent_publication import card as _card
from .consent_record import CONSENT_ID_HEX as CONSENT_ID_HEX
from .consent_record import usable_consent_id as _usable_consent_id
from .gate_audit_vocab import CONSENT_SOURCES, check_guard, new_consent_id
from .log import get_logger
from .raising_prompt import raising_prompt_id

# Refusal sites use one import. Only refusal.refusal writes the user-facing action sentence.
__all__ = [
    "KIND_SPECS", "ConsentDescriptor", "ConsentGrant", "KindSpec", "PendingConsent",
    "consent_context", "describe", "grant_from_wire", "grant_wire",
    "pending_cards", "register_pending", "resolve",
]

log = get_logger(__name__)

PENDING_LIMIT = 32
PENDING_TTL_S = 30 * 60.0
AUTO_RESCUE_ENV = "DGXM_AUTO_RESCUE"
_TRUTHY = frozenset({"1", "true", "yes", "on"})


@dataclass(frozen=True, slots=True)
class ConsentDescriptor:
    """Consent data shared by the refusal, panel endpoint, and audit row.

    ``capability_context`` records the full trust context. ``memo_context`` is
    the kind's narrow context used by the memo key (``consent_store``).
    ``scope`` is the load capability the raising site read quarantine under
    (:func:`load_scope`); the panel asks an unknown again under it, as that site
    did, and the memo an accept writes keeps it so the panel lists that consent
    on the same evidence. It never reaches a ledger row.
    """

    kind: str
    path: str
    memo_context: dict[str, Any]
    combo_key: str
    artifacts: str
    artifacts_legacy: str | None = None
    artifacts_legacy_complete: bool = False
    artifact: str = ""
    target_guard: str = ""
    capability_context: dict[str, Any] | None = None
    file_identity: str | None = None
    unet_name: str | None = None
    loras: int = 0
    numbers: str | None = None
    consent_id: str = ""
    scope: dict[str, Any] | None = None
    # This card's own sentence, beside the kind's fixed risk text.
    detail: str | None = None
    lora_paths: tuple[str, ...] = ()
    lora_identities: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class ConsentGrant:
    """A live authorization a bypass site may use.

    ``key`` identifies its memo and is empty for standing or environment grants.
    Callers derive audit keys from the combination being waived.
    """

    id: str
    kind: str
    consent_source: str
    key: str
    reason: str
    capability_context: dict[str, Any] | None = None
    grant_revision: str | None = None
    file_identity: str | None = None
    kernel: str | None = None
    lora_identities: tuple[str, ...] = ()


@dataclass(slots=True)
class PendingConsent:
    """One invitation, keyed by memo key to deduplicate repeated queues.

    ``consent_id`` is minted with the refusal so the card, memo, and audit rows
    share one identifier.
    """

    id: str
    key: str
    descriptor: ConsentDescriptor
    consent_id: str = field(default_factory=new_consent_id)
    occurrences: int = 1
    first_seen: float = field(default_factory=time.time)
    seen_at: float = field(default_factory=time.time)
    # What an action kind's card acts on (nodes/old_model_clear.py). It lives on
    # the entry, so dismissal, expiry and the card limit drop it with the card.
    binding: Any = None
    prompt_id: str | None = None


_PENDING: OrderedDict[str, PendingConsent] = OrderedDict()
_CHECKING: dict[str, consent_publication.Candidate] = {}
_PENDING_LOCK = threading.Lock()
_DESCRIPTOR_FIELDS: tuple[str, ...] = tuple(f.name for f in fields(ConsentDescriptor))


def _truthy(value: str | None) -> bool:
    return str(value or "").strip().lower() in _TRUTHY


def describe(source: object) -> ConsentDescriptor:
    """Normalize a descriptor object or mapping to the local wire shape."""
    if isinstance(source, ConsentDescriptor):
        descriptor = source
    else:
        raw: Mapping[str, Any] = source if isinstance(source, Mapping) else {
            name: getattr(source, name) for name in _DESCRIPTOR_FIELDS if hasattr(source, name)
        }
        get = raw.get
        descriptor = ConsentDescriptor(
            kind=str(get("kind", "")),
            path=str(get("path", "")),
            memo_context=dict(get("memo_context", {}) or {}),
            combo_key=str(get("combo_key", "") or ""),
            artifacts=str(get("artifacts", "") or ""),
            artifacts_legacy=_optional_str(get("artifacts_legacy", None)),
            artifacts_legacy_complete=get("artifacts_legacy_complete", False) is True,
            artifact=str(get("artifact", "") or ""),
            target_guard=str(get("target_guard", "") or ""),
            capability_context=get("capability_context", None),
            file_identity=get("file_identity", None),
            unet_name=get("unet_name", None),
            loras=int(get("loras", 0) or 0),
            numbers=get("numbers", None),
            consent_id=_optional_str(get("consent_id", "")) or "",
            scope=get("scope", None), detail=_optional_str(get("detail", None)),
            lora_paths=tuple(str(p) for p in (get("lora_paths", ()) or ())),
            lora_identities=tuple(str(i) for i in (get("lora_identities", ()) or ())),
        )
    spec = KIND_SPECS.get(descriptor.kind)
    if spec is None:
        raise ValueError(f"unknown consent kind {descriptor.kind!r}")
    # Cards and permanent rows validate against the same guard vocabulary. An
    # action kind writes no row and authorizes no memo (KindSpec.action).
    guard = (descriptor.target_guard or spec.default_guard if spec.action
             else check_guard(spec.kind, descriptor.target_guard or spec.default_guard) or "")
    unjoinable = not spec.action and (not descriptor.combo_key or not descriptor.artifacts)
    if not descriptor.path or unjoinable:
        # A card without joinable audit identity cannot authorize a memo.
        raise ValueError("a consent descriptor needs path, combo_key and artifacts")
    artifact = descriptor.artifact or os.path.basename(descriptor.path)
    return ConsentDescriptor(
        kind=descriptor.kind, path=descriptor.path,
        memo_context=consent_context(descriptor.kind, **descriptor.memo_context),
        combo_key=descriptor.combo_key, artifacts=descriptor.artifacts,
        artifacts_legacy=descriptor.artifacts_legacy,
        artifacts_legacy_complete=descriptor.artifacts_legacy_complete,
        artifact=artifact, target_guard=guard,
        capability_context=(dict(descriptor.capability_context)
                            if isinstance(descriptor.capability_context, dict) else None),
        file_identity=descriptor.file_identity, unet_name=descriptor.unet_name or artifact,
        loras=descriptor.loras, numbers=descriptor.numbers, consent_id=descriptor.consent_id,
        scope=dict(descriptor.scope) if isinstance(descriptor.scope, dict) else None,
        detail=descriptor.detail,
        lora_paths=tuple(str(p) for p in descriptor.lora_paths),
        lora_identities=tuple(str(i) for i in descriptor.lora_identities))


def load_scope(worker_args: Mapping[str, Any] | None) -> dict[str, Any] | None:
    """The capability a slab rescue of this policy runs under: the load, slab-resident.

    The shape a consented load's certificate row records. ``None`` when the
    args are absent or carry a value the ledger cannot canonicalize.
    """
    if not isinstance(worker_args, Mapping):
        return None
    scope = {"worker_args": {**dict(worker_args), "slab_weights": True}}
    try:
        consent_store.canonical_context(scope)
    except (TypeError, ValueError, RecursionError):
        return None
    return scope


def descriptor_from_refusal(
    refusal: object,
    *,
    path: str,
    combo_key: str,
    artifacts: str,
    artifacts_legacy: str | None = None,
    artifacts_legacy_complete: bool = False,
    memo_context: dict[str, Any],
    capability_context: dict[str, Any] | None = None,
    loras: int = 0,
    scope: dict[str, Any] | None = None,
    file_identity: str | None = None, lora_paths: Sequence[str] = (),
    lora_identities: Sequence[str] = (),
) -> ConsentDescriptor:
    """Combine worker refusal evidence with driver-held artifact identity."""
    get = (refusal.get if isinstance(refusal, Mapping)
           else lambda name, default=None: getattr(refusal, name, default))
    kind = str(get("kind", "") or "")
    measured = get("measured", None)
    guard = ""
    probe = measured.get("probe") if isinstance(measured, Mapping) else None
    if isinstance(probe, str) and kind in KIND_SPECS:
        try:
            guard = check_guard(kind, probe) or ""
        except ValueError:
            guard = ""
    return describe(ConsentDescriptor(
        kind=kind, path=path, memo_context=memo_context, combo_key=combo_key,
        artifacts=artifacts, artifacts_legacy=artifacts_legacy,
        artifacts_legacy_complete=artifacts_legacy_complete,
        artifact=str(get("unet_name", "") or "") or os.path.basename(path),
        target_guard=guard, capability_context=capability_context, file_identity=file_identity,
        unet_name=str(get("unet_name", "") or "") or None, loras=loras,
        numbers=numbers_from_measured(measured if isinstance(measured, Mapping) else None),
        consent_id=_optional_str(get("consent_id", "")) or "", scope=scope,
        lora_paths=tuple(str(p) for p in lora_paths),
        lora_identities=tuple(str(i) for i in lora_identities),
    ))


def _optional_str(value: object) -> str | None:
    return value if isinstance(value, str) and value else None


def _expire(now: float, *, contest: str | None = None) -> None:
    consent_publication.settle(_PENDING, _CHECKING, now, PENDING_TTL_S, PENDING_LIMIT, contest=contest)


def _remove_pending(key: str) -> PendingConsent | None:
    """Under the registry lock, remove only the version just matched."""
    matched = _PENDING.get(key)
    if matched is None:
        return None
    _expire(time.time(), contest=key)
    return _PENDING.pop(key) if _PENDING.get(key) is matched else None


def register_pending(descriptor: object, *, clear_binding: tuple[Any, Any] | None = None,
                     clear_current: Callable[[], bool] | None = None) -> dict[str, object] | None:
    """Publish a refusal card without allowing bookkeeping to mask the refusal."""
    try:
        desc = describe(descriptor)
        spec = KIND_SPECS[desc.kind]
        if not spec.wired:
            log.debug("consent kind %s is not wired in this release; no card raised", desc.kind)
            return None
        key = consent_store.memo_key(desc.kind, desc.path, desc.memo_context, desc.lora_paths)
        ckpt_id = consent_store.file_identity(desc.path)
        lora_ids = tuple(consent_store.file_identity(lp) for lp in desc.lora_paths)
        if (key != consent_store.identity_key(desc.kind, ckpt_id, desc.memo_context, lora_ids)
                or (desc.file_identity is not None and desc.file_identity != ckpt_id)
                or (desc.lora_identities and desc.lora_identities != lora_ids)
                or len(desc.lora_paths) != desc.loras):
            return None
        desc = replace(desc, file_identity=ckpt_id, lora_identities=lora_ids)
        prompt_id = raising_prompt_id()
        check = clear_current if desc.kind == KIND_CLEAR_RETRY else None
        if check is not None and not check():
            return None
        entry = PendingConsent(
            id="p-" + secrets.token_hex(6), key=key, descriptor=desc, prompt_id=prompt_id,
            binding=clear_binding if desc.kind == KIND_CLEAR_RETRY else None,
        )
        if _usable_consent_id(desc.consent_id):
            entry.consent_id = desc.consent_id
        candidate = None
        try:
            with _PENDING_LOCK:
                now = time.time()
                _expire(now, contest=key)
                entry = consent_publication.version(entry, _PENDING.get(key), now)
                if check is None:
                    _PENDING[key] = entry
                    consent_publication.trim(_PENDING, _CHECKING, PENDING_LIMIT)
                else:
                    if len(_CHECKING) >= PENDING_LIMIT:
                        return None
                    candidate = consent_publication.Candidate(entry)
                    signal = candidate.arm()
                    _CHECKING[key] = candidate
            receipt = _card(entry)
            if candidate is None:
                return receipt
            # Readers can cross a validation. Check again outside the lock
            # only for a missed signal on this exact reservation. Under
            # sustained contention return no new card.
            for remaining in (2, 1, 0):
                if check is None or not check():
                    return None
                signal.append(time.time())
                with _PENDING_LOCK:
                    _expire(time.time())
                    if _CHECKING.get(key) is not candidate:
                        candidate = None
                        receipt["seen_at"] = entry.seen_at
                        return receipt if _PENDING.get(key) is entry else None
                    if remaining:
                        signal = candidate.arm()
            return None
        finally:
            if candidate is not None:
                with _PENDING_LOCK:
                    if _CHECKING.get(key) is candidate:
                        _expire(time.time(), contest=key)
    except Exception as exc:  # registration never masks the refusal it accompanies
        log.warning("pending consent not registered (%r)", exc)
        return None


def pending_cards() -> list[dict[str, Any]]:
    """Every live card, oldest first."""
    with _PENDING_LOCK:
        _expire(time.time())
        entries = list(_PENDING.values())
    return [_card(entry) for entry in entries]


def pending_count() -> int:
    with _PENDING_LOCK:
        _expire(time.time())
        return len(_PENDING)


def peek_pending(key: str, pending_id: str, prompt_id: str | None = None) -> PendingConsent | None:
    """Return the matching invitation without removing it.

    Validation and persistence occur before removal so a failed grant remains
    retryable. A ``prompt_id`` matches only a card the same prompt raised last.
    """
    with _PENDING_LOCK:
        _expire(time.time())
        entry = _PENDING.get(key)
        return entry if entry is not None and entry.id == pending_id and prompt_id in (
            None, entry.prompt_id) else None


def take_pending(key: str, pending_id: str, prompt_id: str | None = None, *,
                 dismiss: bool = False, expected: PendingConsent | None = None) -> PendingConsent | None:
    """Remove and return the invitation matching key, identifier and, when named, prompt."""
    with _PENDING_LOCK:
        _expire(time.time())
        entry = _PENDING.get(key)
        if entry is None or entry.id != pending_id or (expected is not None and entry is not expected):
            return None
        removed = _remove_pending(key) if prompt_id in (None, entry.prompt_id) else None
        if removed is None and dismiss and prompt_id is not None:
            consent_publication.check_dismissal(_PENDING.get(key), pending_id)
        return removed


def clear_retry_cards() -> int:
    """Answer all open clear questions in one registry operation."""
    with _PENDING_LOCK:
        _expire(time.time())
        keys = [key for key, entry in _PENDING.items() if entry.descriptor.kind == KIND_CLEAR_RETRY]
        removed = [_remove_pending(key) for key in keys]
    return sum(entry is not None for entry in removed)


def clear_auto_eligible() -> int:
    """Drop the cards a standing auto-rescue toggle just answered."""
    with _PENDING_LOCK:
        _expire(time.time())
        cleared = [key for key, entry in _PENDING.items()
                   if KIND_SPECS[entry.descriptor.kind].auto_eligible]
        return sum(_remove_pending(key) is not None for key in cleared)


def clear_all() -> None:
    """Drop every live invitation (driver teardown, tests)."""
    with _PENDING_LOCK:
        _CHECKING.clear()
        _PENDING.clear()


def auto_rescue_env() -> bool:
    """Headless standing authorization, the environment mirror of the toggle."""
    return _truthy(os.environ.get(AUTO_RESCUE_ENV))


def _env_grants(spec: KindSpec) -> bool:
    raw = os.environ.get(spec.env_var)
    if raw is None:
        return False
    if spec.refusal_class != "K":
        return _truthy(raw)
    # Known-wrong math requires the kind or guard name, never a bare truthy flag.
    # The warning runs whether or not this kind matched: one variable carries
    # every wired kind, so a value can grant one and still name a token nothing
    # in this build can read.
    accuracy_waiver.warn_unreadable_env(spec, raw)
    return accuracy_waiver.env_grants_kind(spec, raw)


def resolve(*, kind: str, path: str, context: dict[str, Any],
            lora_paths: Sequence[str] = ()) -> ConsentGrant | None:
    """Resolve a memo, eligible standing grant, or environment fallback."""
    spec = KIND_SPECS.get(kind)
    if spec is None:
        return None
    try:
        validated = consent_context(kind, **context)
        record = (consent_store.lookup(kind, path, validated, lora_paths=lora_paths)
                  if lora_paths else consent_store.lookup(kind, path, validated))
        if record is not None:
            return _granted(record, consent_store.record_key(record))
        source = ("auto_rescue" if spec.auto_eligible
                  and (consent_store.auto_rescue() or auto_rescue_env())
                  else "env" if _env_grants(spec) else None)
        if source is None:
            return None
        if spec.refusal_class != "C":
            return _minted(spec, source, kernel=validated.get("kernel"))
        return _granted(consent_store.headless_memo(
            kind, path, validated, source=source, target_guard=spec.default_guard,
            waiver_class=spec.refusal_class, reason=spec.risk, lora_paths=lora_paths), "")
    except Exception as exc:  # a store fault degrades to "ask", never to a grant
        log.warning("consent lookup failed, so nothing is granted (%r)", exc)
    return None


def _granted(record: consent_store.ConsentRecord, key: str) -> ConsentGrant | None:
    """The live grant one memo record carries, persisted or headless."""
    if not _usable_consent_id(record.id) or record.consent_source not in CONSENT_SOURCES:
        return None
    raw_kernel = record.memo_context.get("kernel")
    return ConsentGrant(
        id=record.id, kind=record.kind, consent_source=record.consent_source, key=key,
        reason=record.reason, grant_revision=record.grant_revision,
        file_identity=record.file_identity,
        kernel=raw_kernel if isinstance(raw_kernel, str) and raw_kernel else None,
        lora_identities=record.lora_identities,
        capability_context=(dict(record.capability_context)
                            if record.capability_context is not None else None))


def _minted(spec: KindSpec, source: str, *, kernel: object = None) -> ConsentGrant:
    """A class-K environment grant: no memo behind it, a fresh id per dispatch."""
    return ConsentGrant(
        id=new_consent_id(), kind=spec.kind, consent_source=source, key="", reason=spec.risk,
        kernel=kernel if isinstance(kernel, str) and kernel else None,
    )


def grant_wire(grant: ConsentGrant) -> dict[str, str]:
    """The private request key the driver stamps for the worker side."""
    wire = {"id": grant.id, "kind": grant.kind, "consent_source": grant.consent_source}
    if grant.kernel:
        wire["kernel"] = grant.kernel
    return wire


def grant_from_wire(payload: object) -> ConsentGrant | None:
    """Read a grant across driver-worker version skew; unknown or unscoped fields fail closed."""
    if not isinstance(payload, Mapping):
        return None
    kind, consent_id = payload.get("kind"), payload.get("id")
    spec = KIND_SPECS.get(kind) if isinstance(kind, str) else None
    if spec is None or spec.action or not _usable_consent_id(consent_id):
        return None
    source = payload.get("consent_source", None if spec.refusal_class == "K" else "unknown")
    if not isinstance(source, str) or ("consent_source" in payload and source not in CONSENT_SOURCES):
        return None
    raw_kernel = payload.get("kernel")
    if "kernel" in spec.context_fields and (not isinstance(raw_kernel, str) or not raw_kernel):
        return None
    return ConsentGrant(
        id=consent_id, kind=spec.kind, consent_source=source, key="", reason=spec.risk,
        kernel=raw_kernel if isinstance(raw_kernel, str) and raw_kernel else None)
