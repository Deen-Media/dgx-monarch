"""One persisted consent authorization and its JSON form.

``consent_store`` keeps these in the memo file and re-exports the class as
``consent_store.ConsentRecord``. A row that is not structurally sound rebuilds
as None, so a malformed row reads as absent: missing evidence never grants.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, TypeGuard

from .gate_audit_vocab import CONSENT_SOURCES, KIND_CLASS, check_guard, check_hex

CONSENT_ID_HEX = 32


def usable_consent_id(value: object) -> TypeGuard[str]:
    """Use the permanent audit row's vocabulary for every grant."""
    try:
        check_hex(value, "consent_id", CONSENT_ID_HEX)
    except ValueError:
        return False
    return True


@dataclass(frozen=True, slots=True)
class ConsentRecord:
    """One persisted authorization; ``list_active`` derives the panel's row."""

    id: str
    kind: str
    target_guard: str
    waiver_class: str
    artifact: str
    path: str
    file_identity: str
    memo_context: dict[str, Any]
    granted_at: str
    granted_epoch: float
    consent_source: str
    reason: str
    ledger_key: str
    combo_key: str | None = None
    artifacts: str | None = None
    artifacts_legacy: str | None = None
    artifacts_legacy_complete: bool = False
    capability_context: dict[str, Any] | None = None
    unet_name: str | None = None
    loras: int = 0
    scope: dict[str, Any] | None = None
    grant_revision: str | None = None
    lora_paths: tuple[str, ...] = ()
    lora_identities: tuple[str, ...] = ()

    def revision_fields(self) -> dict[str, str]:
        """Only older grants omit the revision, including on the wire."""
        return {} if self.grant_revision is None else {"grant_revision": self.grant_revision}

    def as_json(self) -> dict[str, Any]:
        epoch = _as_finite_float(self.granted_epoch)
        if epoch is None:
            raise ValueError("consent grant epoch must be finite")
        return {
            "id": self.id,
            **self.revision_fields(),
            "kind": self.kind,
            "target_guard": self.target_guard,
            "waiver_class": self.waiver_class,
            "artifact": self.artifact,
            "path": self.path,
            "file_identity": self.file_identity,
            "memo_context": dict(self.memo_context),
            "granted_at": self.granted_at,
            "granted_epoch": epoch,
            "consent_source": self.consent_source,
            "reason": self.reason,
            "ledger_key": self.ledger_key,
            "combo_key": self.combo_key,
            "artifacts": self.artifacts,
            "artifacts_legacy": self.artifacts_legacy,
            "artifacts_legacy_complete": self.artifacts_legacy_complete,
            "capability_context": self.capability_context,
            "unet_name": self.unet_name,
            "loras": int(self.loras),
            "scope": self.scope,
            **({"lora_paths": list(self.lora_paths), "lora_identities": list(self.lora_identities)}
               if self.lora_paths or self.lora_identities else {}),
        }

    @classmethod
    def from_json(cls, raw: object) -> ConsentRecord | None:
        """Rebuild a record, or None when the row is not structurally sound.

        A malformed row is treated as absent. Missing evidence never grants.
        """
        if not isinstance(raw, dict):
            return None
        required = ("id", "kind", "target_guard", "waiver_class", "artifact",
                    "path", "file_identity", "granted_at", "consent_source",
                    "reason", "ledger_key")
        if not all(isinstance(raw.get(name), str) for name in required):
            return None
        revision = raw.get("grant_revision")
        if "grant_revision" in raw and (not isinstance(revision, str) or not revision):
            return None
        if (not usable_consent_id(raw["id"]) or raw["consent_source"] not in CONSENT_SOURCES
                or KIND_CLASS.get(raw["kind"]) != raw["waiver_class"]):
            return None
        try:
            check_guard(raw["kind"], raw["target_guard"])
        except ValueError:
            return None
        if (raw.get("waiver_class") == "C"
                and (not all(isinstance(raw.get(name), str) and raw[name]
                             for name in ("combo_key", "artifacts", "artifacts_legacy"))
                     or not isinstance(raw.get("artifacts_legacy_complete"), bool))):
            return None
        context = raw.get("memo_context")
        capability = raw.get("capability_context")
        scope = raw.get("scope")
        loras = raw.get("loras", 0)
        lora_count = int(loras) if isinstance(loras, int) and not isinstance(loras, bool) else 0
        raw_lora_paths = raw.get("lora_paths")
        raw_lora_ids = raw.get("lora_identities")
        if ("lora_paths" in raw) != ("lora_identities" in raw):
            return None
        lora_paths: tuple[str, ...] = ()
        lora_identities: tuple[str, ...] = ()
        if raw_lora_paths is not None:
            if (not isinstance(raw_lora_paths, list) or not isinstance(raw_lora_ids, list)
                    or len(raw_lora_paths) != len(raw_lora_ids)
                    or not all(isinstance(v, str) and v for v in raw_lora_paths)
                    or not all(isinstance(v, str) and v for v in raw_lora_ids)):
                return None
            lora_paths = tuple(raw_lora_paths)
            lora_identities = tuple(raw_lora_ids)
        epoch = _as_finite_float(raw.get("granted_epoch"))
        if epoch is None or not isinstance(context, dict):
            return None
        return cls(
            id=str(raw["id"]),
            grant_revision=revision,
            kind=str(raw["kind"]),
            target_guard=str(raw["target_guard"]),
            waiver_class=str(raw["waiver_class"]),
            artifact=str(raw["artifact"]),
            path=str(raw["path"]),
            file_identity=str(raw["file_identity"]),
            memo_context=dict(context),
            granted_at=str(raw["granted_at"]),
            granted_epoch=epoch,
            consent_source=str(raw["consent_source"]),
            reason=str(raw["reason"]),
            ledger_key=str(raw["ledger_key"]),
            combo_key=_as_optional_str(raw.get("combo_key")),
            artifacts=_as_optional_str(raw.get("artifacts")),
            artifacts_legacy=_as_optional_str(raw.get("artifacts_legacy")),
            artifacts_legacy_complete=raw.get("artifacts_legacy_complete") is True,
            capability_context=dict(capability) if isinstance(capability, dict) else None,
            unet_name=_as_optional_str(raw.get("unet_name")),
            loras=lora_count,
            scope=dict(scope) if isinstance(scope, dict) else None,
            lora_paths=lora_paths,
            lora_identities=lora_identities,
        )


def _as_finite_float(value: object) -> float | None:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return None
    try:
        parsed = float(value)
    except (OverflowError, ValueError):
        return None
    return parsed if math.isfinite(parsed) else None


def _as_optional_str(value: object) -> str | None:
    return value if isinstance(value, str) else None
