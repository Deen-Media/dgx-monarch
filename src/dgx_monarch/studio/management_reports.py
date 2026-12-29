"""Structured local reports without forwarding arbitrary command output."""
from __future__ import annotations

import json
from typing import Any

from ..cli import gate_repair
from ..cli.receipt_sanitize import names_secret, sanitize_model_name, sanitize_note
from ..gate_audit import trust_rows
from ..gate_contexts import context_label, latest_by_context
from ..gate_ledger import GateLedger
from .contracts import StudioError, digest
from .management_config import absolute
from .operation_receipts import last_check

# The rows of one report. A longer list is cut, so a caller whose rows can be more says which it keeps.
ROW_LIMIT = 4096


# The product's own field names that read as a host's: two of a gate row, and one of the readiness report.
_OWN_FIELDS = frozenset({"dgx_monarch", "dgx_source", "worker_service"})


def safe_report(value: Any, depth: int = 0) -> Any:
    """Bound report shape and use the existing disclosure-safe note sanitizer."""
    if depth > 10:
        return "[truncated]"
    if isinstance(value, str):
        return sanitize_note(value) if value else value  # an empty field hides nothing
    if value is None or type(value) in {bool, int, float}:
        return value
    if isinstance(value, list):
        return [safe_report(item, depth + 1) for item in value[:ROW_LIMIT]]
    if isinstance(value, dict):
        return {key if key in _OWN_FIELDS else sanitize_note(str(key)):
                "[secret redacted]" if item and isinstance(item, str) and names_secret(str(key))
                else sanitize_model_name(item) if key == "model" and item and isinstance(item, str)
                else safe_report(item, depth + 1) for key, item in list(value.items())[:256]}
    return None


def fp8_setting(value: Any) -> dict[str, str] | None:
    """Status's FP8 matrix multiply setting, kept only in the exact words fp8_compute writes.

    Its source names "[worker_args]", which the note sanitizer would redact as
    a host, so the setting is matched against its known words instead.
    """
    from ..fp8_compute import DEFAULT_SOURCE, MODES, WORKER_ARG_SOURCE

    if not isinstance(value, dict) or set(value) != {"value", "source"}:
        return None
    mode, source = value["value"], value["source"]
    if (isinstance(mode, str) and isinstance(source, str)
            and mode in MODES and source in {DEFAULT_SOURCE, WORKER_ARG_SOURCE}):
        return {"value": mode, "source": source}
    return None


def command_report(action: str, retained: bytes) -> dict[str, Any] | None:
    if action not in {"status", "doctor"}:
        return None
    try:
        value = json.loads(retained)
    except (ValueError, UnicodeDecodeError):
        return None
    if not isinstance(value, dict):
        return None
    keys = {"hosts", "mesh", "readiness"} if action == "status" else {"checks", "summary", "readiness"}
    report = safe_report({key: value[key] for key in keys if key in value})
    setting = fp8_setting(value.get("fp8_matrix_mult")) if action == "status" else None
    return {**report, "fp8_matrix_mult": setting} if setting is not None else report


def newest(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """The newest of these rows, which come oldest first, and how many older ones the report leaves out."""
    return {"rows": safe_report(rows[-ROW_LIMIT:]), "omitted_rows": max(0, len(rows) - ROW_LIMIT)}


def gate_plan(action: str, parameters: dict[str, Any]) -> dict[str, Any]:
    ledger = GateLedger(str(absolute(parameters["report_dir"])))
    entries, damage = ledger.entries_with_integrity()
    if action == "gate.inspect":  # one row per combination and context, where its verdict holds
        latest = [{**entry, "context": context_label(context)} for (_key, context), entry
                  in latest_by_context(trust_rows(ledger.entries())).items()]
        return {**newest(latest), "damage_line": damage, "ledger_digest": digest(entries)}
    orphans, inert = gate_repair.find_orphans(entries)
    return {**newest([{"line": line, "entry": row, "contexts": contexts} for line, row, contexts in orphans]),
            "inert_rows": inert, "damage_line": damage, "ledger_digest": digest(entries),
            "scope": "Append only INCONCLUSIVE terminal rows; never authorize a previously refused context."}


def gate_execute(action: str, parameters: dict[str, Any], reviewed: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    with last_check():
        current = gate_plan(action, parameters)
    if action == "gate.repair.apply":
        if current != reviewed:
            raise StudioError("gate_changed", "Gate ledger changed since review; prepare another repair.", 409)
        code = gate_repair.repair(str(absolute(parameters["report_dir"])), apply=True)
        return ("succeeded" if code == 0 else "unknown", {"source": "gate_ledger", "exit_code": code,
                "before": reviewed, "after": gate_plan(action, parameters)})
    return "succeeded", {"source": "gate_ledger", "report": current}
