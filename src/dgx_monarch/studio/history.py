"""Bounded, durable keyset pagination for jobs and generated or uploaded media."""
from __future__ import annotations

import base64
import json
import math
from typing import Any

from .contracts import StudioError, canonical, check_cursor, digest
from .store import JOB_INPUT, Store
from .wire_records import PAGE_BYTES, decode_row, projection


def _page(store: Store, kind: str, query: dict[str, Any]) -> dict[str, Any]:
    allowed = {"limit", "cursor", "sort", "q", "operation", "project_id", "model", "status", "kind",
               "after", "before", "width", "height", "intermediate", "job_id"}
    if set(query) - allowed:
        raise StudioError("history_filter", "Unknown history filter.")
    try:
        limit = int(query.get("limit", 50))
    except (TypeError, ValueError) as exc:
        raise StudioError("history_limit", "Page size must be 1-200.") from exc
    if not 1 <= limit <= 200:
        raise StudioError("history_limit", "Page size must be 1-200.")
    order = query.get("sort", "newest")
    if order not in {"newest", "oldest"}:
        raise StudioError("history_sort", "Sort must be newest or oldest.")
    fingerprint = digest({key: val for key, val in query.items() if key not in {"cursor", "limit"}})
    clauses = ["kind=?"]
    params: list[Any] = [kind]
    created = "COALESCE(json_extract(document,'$.created_at'),0)"
    fields = {"project_id": "$.project_id", "operation": "$.operation", "status": "$.status",
              "kind": "$.kind", "job_id": "$.job_id", "width": "$.metadata.width", "height": "$.metadata.height"}
    if kind == "jobs":
        # job_id names the job itself, so a client can read one job's summary by its identity.
        fields.update(project_id="$.submission.project_id", operation="$.submission.requested.operation",
                      status="$.state", job_id="$.id")
    if kind == "artifacts":
        clauses.append(f"NOT ({JOB_INPUT})")
    for key, path in fields.items():
        if query.get(key) not in (None, ""):
            value = str(query[key])
            if len(value) > 256:
                raise StudioError("history_filter", "Filter value is too long.")
            if key == "project_id" and kind == "artifacts":
                clauses.append("(EXISTS (SELECT 1 FROM json_each(json_extract(document,'$.project_ids')) WHERE value=?) "
                               "OR (json_extract(document,'$.project_ids') IS NULL AND json_extract(document,'$.project_id')=?))")
                params.extend([value, value])
            else:
                clauses.append(f"CAST(json_extract(document,'{path}') AS TEXT)=?")
                params.append(value)
    for key, operator in (("after", ">="), ("before", "<=")):
        if query.get(key) not in (None, ""):
            try:
                bound = float(query[key])
            except (TypeError, ValueError) as exc:
                raise StudioError("history_date", "Date bounds must be Unix timestamps.") from exc
            if not math.isfinite(bound):
                raise StudioError("history_date", "Date bounds must be finite.")
            clauses.append(f"{created}{operator}?")
            params.append(bound)
    if query.get("intermediate") not in (None, ""):
        if str(query["intermediate"]).lower() not in {"true", "false"}:
            raise StudioError("history_filter", "Intermediate filter must be true or false.")
        clauses.append("COALESCE(json_extract(document,'$.intermediate'),0)=?")
        params.append(int(str(query["intermediate"]).lower() == "true"))
    for key in ("q", "model"):
        if query.get(key):
            value = str(query[key])
            if len(value) > 512:
                raise StudioError("history_filter", "Search is too long.")
            path = "$.search_text" if key == "q" else "$.model_ids"
            if kind == "jobs":
                path = "$.submission" if key == "q" else "$.submission.model_identities"
            if path != "$.search_text":
                # An object or an array extracts as the JSON text the store wrote, where quotes,
                # backslashes and letters outside ASCII are escaped, so the value is escaped alike.
                value = canonical(value)[1:-1]
            clauses.append(f"instr(lower(COALESCE(json_extract(document,'{path}'),'')),lower(?))>0")
            params.append(value)
    direction, op = ("DESC", "<") if order == "newest" else ("ASC", ">")
    # The outputs one driver history entry lists share a created_at. Under newest, artifacts
    # list equal times as the snapshot does, last stored first and then by identity ascending,
    # so both name the same final output of a job; oldest reverses that. Jobs keep identity
    # alone: progress rewrites a running job, and a key that moves would skip or repeat it.
    stored = kind == "artifacts"
    if stored:
        reverse, back = ("ASC", ">") if order == "newest" else ("DESC", "<")
        ties, after = f"updated {direction},id {reverse}", f"(updated{op}? OR (updated=? AND id{back}?))"
    else:
        ties, after = f"id {direction}", f"id{op}?"
    if query.get("cursor"):
        try:
            encoded = query["cursor"]
            if not isinstance(encoded, str) or len(encoded) > 2048:
                raise ValueError
            cursor = json.loads(base64.urlsafe_b64decode(encoded))
            if cursor["filter"] != fingerprint:
                raise ValueError
            check_cursor([cursor["time"], *([cursor["updated"]] if stored else [])], cursor["id"])
        except (ValueError, TypeError, KeyError, OverflowError) as exc:
            raise StudioError("history_cursor", "Invalid cursor or changed filters; restart pagination.") from exc
        clauses.append(f"({created}{op}? OR ({created}=? AND {after}))")
        params.extend([cursor["time"], cursor["time"], *((cursor["updated"], cursor["updated"]) if stored else ()),
                       cursor["id"]])
    with store.lock:
        # All SQL fragments are constants selected above; user values are bound parameters.
        rows = store.db.execute(f"SELECT {projection(kind)},{created},id,updated FROM objects "  # noqa: S608
                                f"WHERE {' AND '.join(clauses)} ORDER BY {created} {direction},{ties} LIMIT ?",
                                [*params, limit + 1])
        items: list[dict[str, Any]] = []
        byte_count = 4096  # Response envelope and cursor.
        more = False
        # The cursor names the key SQLite sorted by: list projections re-render
        # created_at at 15 significant digits, and even a stored value can parse
        # an ulp apart, so a key read back from a row would repeat or skip one.
        # updated is a REAL column, so its value reads back exactly.
        boundary: tuple[Any, str, float] = (0, "", 0.0)
        for row in rows:
            item = decode_row(kind, row[0])
            size = len(canonical(item).encode()) + 1
            if len(items) == limit or byte_count + size > PAGE_BYTES:
                if not items:
                    raise StudioError("history_size", "One history record exceeds the 8 MiB page budget.", 413)
                more = True
                break
            items.append(item)
            boundary = (row[1], row[2], row[3])
            byte_count += size
    next_cursor = None
    if more:
        resume = {"filter": fingerprint, "time": boundary[0], "id": boundary[1]}
        if stored:
            resume["updated"] = boundary[2]
        next_cursor = base64.urlsafe_b64encode(canonical(resume).encode()).decode()
    return {"items": items, "next_cursor": next_cursor}


def page_artifacts(store: Store, query: dict[str, Any]) -> dict[str, Any]:
    return _page(store, "artifacts", query)


def page_jobs(store: Store, query: dict[str, Any]) -> dict[str, Any]:
    return _page(store, "jobs", query)


def page_grids(store: Store, query: dict[str, Any]) -> dict[str, Any]:
    from .grid_views import live_view

    if set(query) - {"limit", "cursor", "sort"}:
        raise StudioError("history_filter", "Unknown grid history filter.")
    result = _page(store, "grid_runs", query)
    items: list[dict[str, Any]] = []
    for value in result["items"]:
        live = live_view(store, value)
        items.append({key: live[key] for key in ("id", "created_at", "updated_at", "state", "summary")} |
                     {"cell_count": len(live["cells"])})
    return {**result, "items": items}
