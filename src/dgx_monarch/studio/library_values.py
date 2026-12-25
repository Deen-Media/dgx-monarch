"""Compare portable JSON values and validate project membership."""
from __future__ import annotations

from typing import Any

from .contracts import StudioError, bounded_key
from .store import Store


def record_values(record: dict[str, Any], *, data: dict[str, Any] | None = None) -> dict[str, Any]:
    """Keep portable fields separate from data, even when their names overlap."""
    extensions = {key: value for key, value in record.items() if key not in {"id", "revision", "data"}}
    return {"data": record["data"] if data is None else data, "extensions": extensions}


def same_json(left: Any, right: Any) -> bool:
    """JSON has one numeric type, but true and false are never numbers."""
    if isinstance(left, dict):
        if not isinstance(right, dict) or left.keys() != right.keys():
            return False
        for key, value in left.items():
            if not same_json(value, right[key]):
                return False
        return True
    if isinstance(left, list):
        if not isinstance(right, list) or len(left) != len(right):
            return False
        for a, b in zip(left, right, strict=True):
            if not same_json(a, b):
                return False
        return True
    if isinstance(left, bool) or isinstance(right, bool):
        return left is right
    return bool(left == right)


def optional_project_id(value: Any) -> str | None:
    """A draft with no project can omit the field, send null or send an empty string."""
    if value is None or value == "":
        return value
    return bounded_key(value, "project id")


def require_projects(store: Store, members: list[str]) -> None:
    """Refuse to file a record, an output or a new job under a project the library does not have."""
    with store.lock:
        for project in members:
            if store.db.execute("SELECT 1 FROM objects WHERE kind='projects' AND id=?", (project,)).fetchone() is None:
                raise StudioError("not_found", f"Project {project} is not in this library. Choose a listed project, or none.", 404)


def _mentions(value: Any, project: str) -> bool:
    """Even a malformed list naming the requested project needs validation."""
    pending = [value]
    while pending:
        item = pending.pop()
        if isinstance(item, list):
            pending.extend(item)
        elif isinstance(item, dict):
            if project in item:
                return True
            pending.extend(item.values())
        elif item == project:
            return True
    return False


def project_ids(data: dict[str, Any], *, requested: str | None = None) -> list[str]:
    """Validate every member on writes, and every candidate row on a filtered export."""
    values = data.get("project_ids")
    if values is None:
        legacy = data.get("project_id")
        draft = data.get("draft")
        if (legacy is None or legacy == "") and isinstance(draft, dict):
            legacy = draft.get("project_id")
        values = [] if legacy is None or legacy == "" else [legacy]
    # A malformed old job must not prevent exporting another project.
    # If the row names this project, validate the entire membership as usual.
    if requested is not None and not _mentions(values, requested):
        return []
    if not isinstance(values, list) or len(values) > 64 or any(not isinstance(value, str) for value in values):
        raise StudioError("project_membership", "Project membership must be an array of up to 64 project IDs.")
    return list(dict.fromkeys(bounded_key(value, "project id") for value in values))
