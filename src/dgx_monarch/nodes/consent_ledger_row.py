"""The permanent WAIVER row of a consent grant, revoke or standing toggle: a grant writes it first, a revoke last.

``consent_routes`` re-exports :func:`record_waiver` and calls it by that name, so
a caller (and a test) that replaces ``consent_routes.record_waiver`` reaches
every route; the other writers import it from ``consent_routes`` at call time.
"""
from __future__ import annotations

from typing import Any

from ..gate_ledger_withdrawal import NAME_NOT_DURABLE
from ..log import get_logger

log = get_logger(__name__)


def record_waiver(
    *,
    action: str,
    kind: str,
    target_guard: str | None,
    consent_id: str,
    consent_source: str,
    reason: str,
    combo_key: str,
    artifacts: str,
    memo_context: dict[str, Any],
    capability_context: dict[str, Any] | None,
    unet_name: str,
    file_identity: str,
    loras: int,
    revoked_by: str | None = None,
    stamp: str | None = None,
    run_id: str | None = None,
) -> str | None:
    """Append a permanent WAIVER row and return its key on success, else None.

    ``NAME_NOT_DURABLE`` when the row is in the ledger but its directory did not
    sync. A grant so answered is refused, as on None: only a key grants.

    The ledger's builder validates row structure and derives the waiver class.
    Audit namespaces and discriminated contexts keep waiver rows from granting
    or displacing gate authority.
    """
    try:
        import folder_paths

        from .. import gate_audit
        from ..gate_audit_vocab import WaiverNotAuditedError, waiver_key
        from ..gate_ledger import GateLedger, comfy_commit
    except ImportError as exc:
        log.error("consent waiver not recorded (%r); the consent was not saved", exc)
        return None
    fields: dict[str, Any] = {
        "combo_key": combo_key, "waiver_kind": kind, "target_guard": target_guard,
        "consent_id": consent_id, "consent_source": consent_source, "memo_context": memo_context,
        "capability_context": capability_context, "file_identity": file_identity,
        "unet_name": unet_name, "loras": loras, "reason": reason,
    }
    if revoked_by is not None:
        fields["revoked_by"] = revoked_by
    if stamp is not None:
        fields["stamp"] = stamp
    if run_id is not None:
        # A use row binds the waiver stamp to the render that produced it.
        fields["run_id"] = run_id
    try:
        ledger = GateLedger(folder_paths.get_output_directory())
        commit = comfy_commit()
        if action == "grant":
            # A grant is refused unless its audit row is durable.
            gate_audit.record_waiver_grant(ledger, artifacts, commit, **fields)
        elif (took := gate_audit.record_waiver(ledger, artifacts, commit, action=action, **fields)) is not True:
            return NAME_NOT_DURABLE if took == NAME_NOT_DURABLE else None
    except (OSError, TypeError, ValueError, WaiverNotAuditedError) as exc:
        # A persistence or schema error refuses a grant; so does a row not durable.
        log.error("consent waiver row rejected (%r)", exc)
        return NAME_NOT_DURABLE if getattr(exc, "row_in_ledger", False) else None
    return waiver_key(kind, combo_key)
