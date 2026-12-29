"""Versioned wire rules shared by the companion and its compiled client."""
from __future__ import annotations

import hashlib
import json
import math
import re
import time
import unicodedata
import uuid
from typing import Any

from . import SCHEMA_VERSION

MAX_BODY_BYTES = 4 * 1024 * 1024
# /object_info carries every installed node schema and grows with each
# ComfyUI release, so it has its own budget instead of the 4 MiB body cap.
OBJECT_INFO_BYTES = 16 * 1024 * 1024
MAX_EVENT_BYTES = 65536
EVENT_LIMIT = 4096
EVENT_BYTE_LIMIT = 8 * 1024 * 1024
RECORD_LIMIT = 2000
# "lost": the driver holds the prompt in neither its queue nor its history after a queue
# deletion that could not say whether it removed anything. Whether the prompt ran first is not
# known: a bounded history can drop a finished prompt before Studio looks.
TERMINAL_STATES = frozenset({"succeeded", "failed", "cancelled", "lost"})
RECORD_KINDS = frozenset({"projects", "presets", "styles", "sessions", "workflows", "experiments"})


def check_cursor(times: list[Any], identity: Any) -> None:
    """Raise ValueError, TypeError or OverflowError for a cursor's keys that SQLite could not take as they are."""
    if not isinstance(identity, str) or not all(math.isfinite(value) for value in times):
        raise ValueError("not a stored key")
    identity.encode()  # a lone surrogate has no UTF-8 form
    if any(type(value) is int and not -2**63 <= value < 2**63 for value in times):
        raise ValueError("past SQLite's largest integer")


CUT = "... (cut)"
# A check that fails by itself says nothing by its code, so ComfyUI's own reason goes with it. The
# words of every other code stay with the driver: they repeat values and paths, and the code is enough.
REASON_CODES = frozenset({"exception_during_inner_validation", "exception_during_validation"})
REASON_CHARACTERS = 240


def cut_text(text: str, limit: int) -> str:
    """At most ``limit`` characters; a text that lost its end says so."""
    return text if len(text) <= limit else text[:limit - len(CUT)] + CUT


def clean_text(value: Any, limit: int) -> str | None:
    """Bounded text with control and format characters removed."""
    if isinstance(value, bool) or not isinstance(value, (str, int)):
        return None
    text = "".join(" " if unicodedata.category(char)[0] == "C" else char for char in str(value))
    return " ".join(text.split())[:limit] or None


def fault_reason(error: dict[str, Any]) -> dict[str, str | None]:
    """ComfyUI's own reason for a check that failed by itself, or nothing for any other fault."""
    code = error.get("type")
    if not isinstance(code, str) or code not in REASON_CODES:
        return {}
    extra = error.get("extra_info")
    said = (extra.get("exception_message") if isinstance(extra, dict) else None) or error.get("details")
    return {"reason": cut_text(clean_text(said, len(said)) or "", REASON_CHARACTERS) or None} if isinstance(said, str) else {}


class StudioError(ValueError):
    """A bounded, client-readable refusal with an HTTP status.

    A driver refusal also carries the driver's own HTTP status and a bounded,
    cleaned detail; every other refusal leaves both as None. ``upstream_omitted``
    counts the refused inputs that the detail's bound left out.
    """

    upstream_status: int | None = None
    upstream_detail: Any = None
    upstream_omitted: int = 0

    def __init__(self, code: str, message: str, status: int = 400):
        super().__init__(message)
        self.code, self.status = code, status


def timestamp() -> float:
    return time.time()


def identifier() -> str:
    return str(uuid.uuid4())


def canonical(value: Any) -> str:
    try:
        return json.dumps(value, sort_keys=True, ensure_ascii=True, separators=(",", ":"), allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise StudioError("invalid_json", "Only finite JSON values are accepted.") from exc


def browser_json(value: Any) -> bytes:
    """The compact UTF-8 JSON the browser's JSON.stringify writes: only a lone surrogate stays escaped.

    Some floats take fewer bytes here than in the browser: 1e-05 for its
    0.00001, 1e+16 for its 10000000000000000.
    """
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"),
                      allow_nan=False).encode("utf-8", "backslashreplace")


def digest(value: Any) -> str:
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def object_value(value: Any, name: str = "request") -> dict[str, Any]:
    if not isinstance(value, dict) or any(not isinstance(key, str) for key in value):
        raise StudioError("invalid_object", f"{name} must be a JSON object.")
    canonical(value)
    return value


def bounded_key(value: Any, name: str = "idempotency_key") -> str:
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9_.:-]{1,128}", value):
        raise StudioError("invalid_key", f"{name} must contain 1-128 letters, digits, '.', '_', ':' or '-'.")
    return value


def finite(value: int | float) -> bool:
    """Whether a number is finite as a float; an integer too large for one is not, and never raises."""
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def finite_number(value: Any, name: str, low: float, high: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not finite(value):
        raise StudioError("invalid_number", f"{name} must be finite.")
    if not low <= value <= high:
        raise StudioError("invalid_number", f"{name} must be between {low} and {high}.")
    return float(value)


def schema_document() -> dict[str, Any]:
    """Publish record identities and preservation policy, without promising determinism."""
    return {
        "schema_version": SCHEMA_VERSION,
        "compatibility": "Exact major version; unknown metadata is retained in durable records.",
        "records": {
            "capabilities": ["schema_version", "operations", "limits", "instance_id"],
            "generation_draft": ["workflow", "values", "styles", "lora_stack", "seed_policy"],
            "submission": ["requested", "effective", "prompt", "workflow", "workflow_digest", "versions", "parent_artifact_ids"],
            "job": ["id", "state", "submission", "prompt_id", "created_at", "updated_at"],
            "artifact": ["id", "job_id", "kind", "filename", "metadata", "created_at"],
            "catalog_entry": ["id", "name", "kind", "compatibility"],
            "workflow_binding": ["id", "source_identity", "graph_id", "node_id", "schema", "resolved"],
            "telemetry": ["sample", "observed_at", "state"],
            "operation": ["id", "action", "parameters", "digest", "state", "receipt"],
            **{kind: ["id", "revision", "data"] for kind in sorted(RECORD_KINDS)},
            "event": ["cursor", "kind", "entity_id", "worker_id", "server_time", "data"],
        },
        "limits": {"request_bytes": MAX_BODY_BYTES, "event_count": EVENT_LIMIT,
                   "event_bytes": EVENT_BYTE_LIMIT, "event_max_bytes": MAX_EVENT_BYTES,
                   "list_page": 200, "grid_cells": 1024,
                   "console_lines": 400, "console_bytes": 131072,
                   "chart_samples": 240, "chart_seconds": 3600, "thumbnail_bytes": 33554432,
                   "history_page_bytes": 8388608, "record_window_bytes": 8388608,
                   "preview_bytes": MAX_BODY_BYTES, "grid_preview_bytes": 33554432,
                   "object_info_bytes": OBJECT_INFO_BYTES},
        "replay": "Cursors are durable. A reset response requires a fresh snapshot before applying later events.",
        "reproduction": "Reconstructs configuration; hardware and kernel determinism are not guaranteed.",
    }
